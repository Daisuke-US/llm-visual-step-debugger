// Finding a direction (difference of group means), on small random-weight models of both architectures: the
// direction equals the hand-computed mean difference, the scores match their definitions, a sentence of a group lands
// where its own projection says, and the hand-offs to Steering and Trajectory use the same numbers.
// Run: npm run test:direction
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32 } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { bestBlock, findDirections, handoff, placeRow, separation, sideOf, testSentence } from '../src/engine/direction'
import { vectorFromMeans, steerSweep } from '../src/engine/steering'
import { trajectories } from '../src/engine/trajectory'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m }
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }

let seed = 5
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

function gpt2(): Weights {
  const d = 128
  const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < 3; l++) {
    t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  return new Weights(t)
}

function llama(): Weights {
  const d = 64, hd = 16, nH = 4, nKv = 2, ff = 96
  const t: Tensor[] = [T('embed_tokens.weight', [V, d]), T('norm.weight', [d])]
  for (let l = 0; l < 3; l++) {
    const P = (s: string) => `layers.${l}.${s}`
    t.push(T(P('input_layernorm.weight'), [d]), T(P('self_attn.q_proj.weight'), [nH * hd, d]), T(P('self_attn.k_proj.weight'), [nKv * hd, d]),
      T(P('self_attn.v_proj.weight'), [nKv * hd, d]), T(P('self_attn.o_proj.weight'), [d, nH * hd]), T(P('post_attention_layernorm.weight'), [d]),
      T(P('mlp.gate_proj.weight'), [ff, d]), T(P('mlp.up_proj.weight'), [ff, d]), T(P('mlp.down_proj.weight'), [d, ff]))
  }
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 128 })
}

const START = 399
const ctl = { cancelled: false }
const greedy = { temperature: 0, topK: 0, topP: 1 }

/** Residual rows entering every block (0 … nLayer) of [START, ...ids]: last token or mean over the tokens. */
function rows(w: Weights, ids: number[], pool: 'last' | 'mean'): Float32Array[] {
  const m = createModel(w)
  const g = m.forward([START, ...ids], 0, greedy, mulberry32(0))
  for (let r = g.next(); !r.done; r = g.next()) { /* run */ }
  const out: Float32Array[] = []
  for (let l = 0; l <= m.cfg.nLayer; l++) {
    const R = m.residualRows(l)
    if (pool === 'last') { out.push(Float32Array.from(R.row(ids.length))); continue }
    const v = new Float32Array(m.cfg.nEmbd)
    for (let i = 1; i <= ids.length; i++) R.row(i).forEach((x, k) => { v[k] += x / ids.length })
    out.push(v)
  }
  return out
}

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nLayer } = w.config
  // group A sentences share a token (10) at the end, group B another (20): some boundary separates them
  const A = [[5, 6, 10], [7, 8, 9, 10], [11, 10], [3, 4, 10]]
  const B = [[5, 6, 20], [7, 8, 9, 20], [11, 20], [3, 4, 20], [12, 13, 20]]
  for (const pool of ['last', 'mean'] as const) {
    const r = await findDirections(w, { a: A, b: B, pool }, ctl, START)
    check(`${pool}: one boundary per block and one after the last`, r.blocks.length === nLayer + 1 && r.blocks.every((b, l) => b.layer === l))
    const RA = A.map(s => rows(w, s, pool)), RB = B.map(s => rows(w, s, pool))
    let worst = 0, worstU = 0, worstP = 0, worstS = 0
    for (let l = 0; l <= nLayer; l++) {
      const bl = r.blocks[l]
      const d = bl.meanA.length
      const ma = new Float32Array(d), mb = new Float32Array(d)
      RA.forEach(x => x[l].forEach((v, k) => { ma[k] += v / RA.length }))
      RB.forEach(x => x[l].forEach((v, k) => { mb[k] += v / RB.length }))
      const diff = ma.map((v, k) => v - mb[k])
      const gap = Math.sqrt(dot(diff, diff))
      worst = Math.max(worst, maxDiff(bl.meanA, ma), maxDiff(bl.meanB, mb), Math.abs(bl.gap - gap) / Math.max(1, gap))
      worstU = Math.max(worstU, maxDiff(bl.u, diff.map(v => v / gap)))
      // projections: dot with u minus the midpoint; the group averages sit at ±gap/2
      const pa = RA.map(x => dot(x[l], bl.u) - bl.mid), pb = RB.map(x => dot(x[l], bl.u) - bl.mid)
      worstP = Math.max(worstP, maxDiff(pa, bl.projA), maxDiff(pb, bl.projB),
        Math.abs(pa.reduce((s, v) => s + v, 0) / pa.length - gap / 2), Math.abs(pb.reduce((s, v) => s + v, 0) / pb.length + gap / 2))
      const sc = separation(bl.projA, bl.projB)
      worstS = Math.max(worstS, sc === bl.score ? 0 : Math.abs(sc - bl.score))
      // the first 3D coordinate is the projection itself
      worstP = Math.max(worstP, maxDiff(bl.xyz.map(p => p[0]), [...bl.projA, ...bl.projB]))
    }
    check(`${pool}: direction = mean(A) − mean(B) at every boundary`, worst < 1e-4, `max diff ${worst.toExponential(2)}`)
    check(`${pool}: unit direction`, worstU < 1e-5, `max diff ${worstU.toExponential(2)}`)
    check(`${pool}: projections, and the group averages at ±gap/2`, worstP < 1e-3, `max diff ${worstP.toExponential(2)}`)
    check(`${pool}: score = separation of the projections`, worstS < 1e-6)
    const bl = r.blocks[r.best]
    const acc = (bl.projA.filter(v => v > 0).length + bl.projB.filter(v => v < 0).length) / (A.length + B.length)
    check(`${pool}: accuracy = share on their own side`, Math.abs(acc - bl.acc) < 1e-9 && bl.heldOut >= 0 && bl.heldOut <= 1)
    check(`${pool}: best boundary = highest score among the boundaries that can be steered`, r.best < nLayer && r.blocks.slice(1, nLayer).every(b => b.score <= r.blocks[r.best].score || r.best === 0) && r.best === bestBlock(r.blocks))
    // a sentence of group A tested on its own lands where its own projection says
    const t = await testSentence(w, r, A[1], ctl, START)
    const ok = r.blocks.every((b, l) => Math.abs(t.side[l] - b.projA[1] / (b.gap / 2)) < 1e-3 && maxDiff(t.xyz[l], b.xyz[1]) < 1e-3)
    check(`${pool}: a group sentence tested again lands on its own point`, ok)
    check(`${pool}: placeRow of the A centre is +1, of the B centre −1`, r.blocks.every(b => Math.abs(placeRow(b, b.meanA).side - 1) < 1e-4 && Math.abs(placeRow(b, b.meanB).side + 1) < 1e-4))
  }

  // held-out accuracy by hand at one boundary
  {
    const r = await findDirections(w, { a: A, b: B, pool: 'last' }, ctl, START)
    const l = 1
    const RA = A.map(s => rows(w, s, 'last')[l]), RB = B.map(s => rows(w, s, 'last')[l])
    const mean = (x: Float32Array[]) => { const m = new Float32Array(x[0].length); x.forEach(r => r.forEach((v, k) => { m[k] += v / x.length })); return m }
    let right = 0
    const judge = (x: Float32Array, own: Float32Array[], other: Float32Array[], sign: number) => {
      const mo = mean(own.filter(r => r !== x)), mt = mean(other)
      const dir = sign > 0 ? mo.map((v, k) => v - mt[k]) : mt.map((v, k) => v - mo[k])
      const midp = mo.map((v, k) => (v + mt[k]) / 2)
      if (Math.sign(dot(x, dir) - dot(midp, dir)) === sign) right++
    }
    RA.forEach(x => judge(x, RA, RB, 1))
    RB.forEach(x => judge(x, RB, RA, -1))
    check('held-out accuracy = each sentence judged by the direction of the others', Math.abs(right / (A.length + B.length) - r.blocks[l].heldOut) < 1e-9, `${right}/${A.length + B.length} vs ${r.blocks[l].heldOut}`)
  }

  check('bestBlock never picks the boundary after the last block', bestBlock([{ score: 1 }, { score: 2 }, { score: 9 }]) === 1 && bestBlock([{ score: 3 }, { score: 2 }, { score: 1 }]) === 0)

  // groups too small
  let threw = false
  try { await findDirections(w, { a: [[1, 2]], b: B, pool: 'last' }, ctl, START) } catch { threw = true }
  check('fewer than 2 sentences in a group is refused', threw)

  // hand-off to Steering: the vector is mean(A) − mean(B) of the boundary, and it steers
  const r = await findDirections(w, { a: A, b: B, pool: 'mean' }, ctl, START)
  const h = handoff(r, 1, 'P', 'N')
  const vec = vectorFromMeans(w, h.layer, h.meanA, h.meanB, h.residNorm)
  check('steering vector from the hand-off = meanA − meanB of that boundary', vec.layer === 1 && maxDiff(vec.vector, r.blocks[1].meanA.map((v, k) => v - r.blocks[1].meanB[k])) < 1e-6 && Math.abs(vec.norm - r.blocks[1].gap) < 1e-4)
  check('hand-off label names both groups and their sizes', h.label === `P − N (${A.length} + ${B.length})`)
  const sw = await steerSweep(w, [5, 6, 7], { ...greedy, maxNewTokens: 4, seed: 1, repetitionPenalty: 1 }, vec, [0, 8], ctl)
  check('steering with it changes the text or its probabilities', sw.runs.length === 2 && (sw.runs[0].ids.join() !== sw.runs[1].ids.join() || maxDiff(sw.runs[0].probs[0], sw.runs[1].probs[0]) > 1e-6))

  // hand-off to Trajectory: point colours = side on each boundary's direction; arrow ends = the centres projected
  for (const normalized of [false, true]) {
    const tr = await trajectories(w, { prompts: [[5, 6, 10], [5, 6, 20]], which: 'last', normalized }, ctl, h)
    check(`trajectory (${normalized ? 'normalised' : 'raw'}): one side per point`, !!tr.dir && tr.dir.side.length === tr.points.length)
    const m = createModel(w)
    const g = m.forward([5, 6, 10], 0, greedy, mulberry32(0))
    for (let x = g.next(); !x.done; x = g.next()) { /* run */ }
    const okSide = tr.points.filter(p => p.prompt === 0).every(p => Math.abs(tr.dir!.side[tr.points.indexOf(p)] - sideOf(h, p.layer, m.residualRows(p.layer).row(p.pos))) < 1e-4)
    check(`trajectory (${normalized ? 'normalised' : 'raw'}): sides match sideOf`, okSide)
    const t0 = await trajectories(w, { prompts: [[5, 6, 10], [5, 6, 20]], which: 'last', normalized }, ctl)
    check(`trajectory (${normalized ? 'normalised' : 'raw'}): the overlay leaves the points as they were`, t0.dir === null && t0.points.every((p, i) => maxDiff(p.xyz, tr.points[i].xyz) < 1e-6))
    check(`trajectory (${normalized ? 'normalised' : 'raw'}): arrow ends are finite and apart`, tr.dir!.a.every(Number.isFinite) && maxDiff(tr.dir!.a, tr.dir!.b) > 1e-6)
  }
}

await suite('GPT-2 (random weights)', gpt2())
await suite('Llama / SmolLM2 (random weights)', llama())
console.log(failures ? `\n${failures} failed` : '\nall direction checks passed')
if (failures) process.exit(1)
