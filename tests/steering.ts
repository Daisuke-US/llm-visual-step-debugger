// Steering (adding a direction to the residual stream), on small random-weight models of both architectures.
// Run: npm run test:steering
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, type Step, type LanguageModel } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { Ablation } from '../src/engine/ablation'
import { generate, readText } from '../src/engine/compare'
import { steeringVector, steerPlane, steerSweep, steerScores, sweepScales, vecNorm } from '../src/engine/steering'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m }

let seed = 11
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

const prompt = [11, 42, 7, 300, 5]
const greedy = { temperature: 0, topK: 0, topP: 1 }
const START = 399, PAD = 220 % V
const ctl = { cancelled: false }

function run(m: LanguageModel, toks = prompt): Step[] {
  const steps: Step[] = []
  const g = m.forward(toks, 0, greedy, mulberry32(1))
  for (let r = g.next(); !r.done; r = g.next()) steps.push({ ...r.value, data: Float32Array.from(r.value.data) })
  return steps
}
const find = (steps: Step[], l: number, kind: Step['kind']) => steps.find(s => s.layer === l && s.kind === kind)!

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const d = w.config.nEmbd
  const base = run(createModel(w))
  const v = Float32Array.from({ length: d }, (_, k) => Math.sin(k))

  // steering at block 1: block 0's output gets +3v at every position but the first
  const st = run(createModel(w, Ablation.none, { layer: 1, vector: v, scale: 3 }))
  const r0 = find(st, 0, 'resid2'), b0 = find(base, 0, 'resid2')
  let add = 0
  for (let i = 1; i < prompt.length; i++) add = Math.max(add, maxDiff(r0.data.subarray(i * d, (i + 1) * d), b0.data.subarray(i * d, (i + 1) * d).map((x, k) => x + 3 * v[k])))
  check('steer at block 1: rows 1… of the residual entering block 1 = unmodified + 3·v', add < 1e-5, `max diff ${add}`)
  check('steer at block 1: the first position is not changed', maxDiff(r0.data.subarray(0, d), b0.data.subarray(0, d)) === 0)
  check('steer at block 1: everything before it is unchanged', maxDiff(find(st, 0, 'mlp_proj').data, find(base, 0, 'mlp_proj').data) === 0)
  check('steer at block 1: the step is marked', JSON.stringify(r0.steered) === JSON.stringify({ scale: 3, enters: 1 }) && st.filter(s => s.steered).length === 1)
  check('steer at block 1: the output changes', maxDiff(find(st, -1, 'logits').data, find(base, -1, 'logits').data) > 1e-4)
  const e0 = find(run(createModel(w, Ablation.none, { layer: 0, vector: v, scale: -1 })), -1, 'embed')
  check('steer at block 0: the embedding rows 1… get −v', maxDiff(e0.data.subarray(d, 2 * d), find(base, -1, 'embed').data.subarray(d, 2 * d).map((x, k) => x - v[k])) < 1e-6 && e0.steered?.enters === 0)
  check('scale 0 = unmodified', maxDiff(find(run(createModel(w, Ablation.none, { layer: 1, vector: v, scale: 0 })), -1, 'logits').data, find(base, -1, 'logits').data) === 0)

  // token by token = one pass, with steering (generated tokens are steered too)
  const steer = { layer: 2, vector: v, scale: 2 }
  const gen = { ...greedy, maxNewTokens: 6, seed: 3 }
  const out = await generate(w, prompt, gen, Ablation.none, ctl, 'x', steer)
  const read = await readText(w, prompt, out.ids, Ablation.none, ctl, steer)
  const dd = Math.max(...out.probs.map((p, i) => maxDiff(p, read[i])))
  check('steered: generating token by token = reading the text in one pass', dd < 1e-5, `max diff ${dd.toExponential(2)}`)

  // the vector: mean of the rows (without the start token) of A minus that of B
  const A = [5, 6, 7], B = [8, 9]
  const vec = await steeringVector(w, 2, A, B, ctl, START, PAD)
  const mean = (ids: number[]) => {
    const m = createModel(w); run(m, [START, ...ids])
    const rows = m.residualRows(2), out = new Float32Array(d)
    for (let i = 1; i <= ids.length; i++) rows.row(i).forEach((x, k) => { out[k] += x / ids.length })
    return out
  }
  const ma = mean(A), mb = mean(B)
  check('vector = mean(A) − mean(B), without the start token', maxDiff(vec.vector, ma.map((x, k) => x - mb[k])) < 1e-5)
  check('vector norm', Math.abs(vec.norm - vecNorm(vec.vector)) < 1e-6 && vec.norm > 0)
  check('5 tokens raised and lowered, in order', vec.up.length === 5 && vec.down.length === 5 && vec.up[0].v >= vec.up[4].v && vec.down[0].v <= vec.down[4].v && vec.up[0].v > vec.down[0].v)
  const padded = await steeringVector(w, 2, A, [], ctl, START, PAD)
  const mp = mean([PAD, PAD, PAD])
  check('empty B = as many space tokens as A', padded.bPadded && JSON.stringify(padded.b) === JSON.stringify([PAD, PAD, PAD]) && maxDiff(padded.vector, ma.map((x, k) => x - mp[k])) < 1e-5)
  check('residual norm is positive', vec.residNorm > 0)

  // the sweep: the scale 0 run is the unmodified model, other scales differ
  const res = await steerSweep(w, prompt, { ...gen, temperature: 0.8, topK: 0, topP: 1 }, vec, sweepScales(6), ctl)
  check('sweep scales', JSON.stringify(res.runs.map(r => r.scale)) === JSON.stringify([-6, -3, 0, 3, 6]))
  const plain = await generate(w, prompt, { ...gen, temperature: 0.8, topK: 0, topP: 1 }, Ablation.none, ctl)
  check('sweep: scale 0 = unmodified run (same seed)', JSON.stringify(res.runs[2].ids) === JSON.stringify(plain.ids))
  const sc = await steerScores(w, prompt, res.runs[2], vec, 6, ctl)
  check('scores: one per token of the unmodified text', sc.length === res.runs[2].ids.length && sc.some(s => s.kl > 1e-4))
  const sc0 = await steerScores(w, prompt, res.runs[2], vec, 0, ctl)
  check('scores at scale 0: KL ≈ 0', sc0.every(s => s.kl < 1e-6))

  // the 2D picture: A, B and A − B keep their true lengths; the prompt row is the unsteered residual at its last token
  check('mean rows of A and B', maxDiff(vec.meanA, ma) < 1e-5 && maxDiff(vec.meanB, mb) < 1e-5)
  const pm = createModel(w); run(pm, prompt)
  check('prompt row = residual entering the block at the last token', !!res.promptRow && maxDiff(res.promptRow, pm.residualRows(2).row(prompt.length - 1)) < 1e-6)
  const pl = steerPlane(vec, res.promptRow)
  const rel = (x: number, y: number) => Math.abs(x - y) / Math.max(1, Math.abs(y))
  const dist = (x: Float32Array, y: Float32Array) => vecNorm(x.map((v, k) => v - y[k]))
  check('plane: A − B is horizontal with the vector\'s length', rel(pl.a[0] - pl.b[0], vec.norm) < 1e-6 && pl.a[1] === 0 && pl.b[1] === 0)
  const P = pl.prompt!
  check('plane: true distances from the prompt to A and to B', rel(Math.hypot(P[0] - pl.a[0], P[1]), dist(res.promptRow!, ma)) < 1e-4 && rel(Math.hypot(P[0] - pl.b[0], P[1]), dist(res.promptRow!, mb)) < 1e-4)
  check('plane: no prompt row for a one-token prompt', (await steerSweep(w, [prompt[0]], { ...gen, maxNewTokens: 1 }, vec, [0], ctl)).promptRow === null)
}

await suite('GPT-2 shape (3 blocks)', gpt2())
await suite('Llama shape (3 blocks, GQA)', llama())
check('sweepScales(8, false)', JSON.stringify(sweepScales(8, false)) === '[0,8]')

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1) }
console.log('\nall steering checks passed')
