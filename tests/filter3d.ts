// The data behind the 3D Filter view (tower of cloths and Focus), on small random-weight models of both architectures.
// Run: npm run test:filter3d
import { Weights, type Tensor } from '../src/engine/weights'
import { Session } from '../src/engine/session'
import { buildTower, buildFocus, gridOf, reduceGrid, clipRange, topK, headMean } from '../src/engine/filter3d'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const close = (a: number, b: number, tol = 1e-5) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b))

let seed = 11
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

function gpt2(): Weights {
  const d = 128
  const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < 2; l++) {
    t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  return new Weights(t)
}

function llama(): Weights {
  const d = 64, hd = 16, nH = 4, nKv = 2, ff = 96
  const t: Tensor[] = [T('embed_tokens.weight', [V, d]), T('norm.weight', [d])]
  for (let l = 0; l < 2; l++) {
    const P = (s: string) => `layers.${l}.${s}`
    t.push(T(P('input_layernorm.weight'), [d]), T(P('self_attn.q_proj.weight'), [nH * hd, d]), T(P('self_attn.k_proj.weight'), [nKv * hd, d]),
      T(P('self_attn.v_proj.weight'), [nKv * hd, d]), T(P('self_attn.o_proj.weight'), [d, nH * hd]), T(P('post_attention_layernorm.weight'), [d]),
      T(P('mlp.gate_proj.weight'), [ff, d]), T(P('mlp.up_proj.weight'), [ff, d]), T(P('mlp.down_proj.weight'), [d, ff]))
  }
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 128 })
}

const prompt = [11, 42, 7, 300, 5]
const settings = { maxNewTokens: 3, temperature: 0, topK: 0, topP: 1, seed: 1 }

/** Step until the current op is (layer, kind) of the current token. */
function stepTo(s: Session, layer: number, kind: string) {
  for (let i = 0; i < 2000; i++) { s.stepInto(); const c = s.current; if (c && c.layer === layer && c.kind === kind) return }
  throw new Error(`never reached ${layer}:${kind}`)
}


function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const s = new Session(w, prompt, settings)
  const nL = s.model.cfg.nLayer
  const t0 = buildTower(s)
  check('before the first step: every sheet pending, no candidates', t0.sheets.length === nL + 2 && t0.sheets.every(x => x.state === 'pending' && !x.grid) && t0.candidates === null)

  stepTo(s, -1, 'embed')
  let t = buildTower(s)
  check('embed: Embedding is current with the token rows', t.sheets[0].state === 'current' && t.sheets[0].grid?.rows === prompt.length && t.dropAt === 0)

  stepTo(s, 0, 'softmax')
  t = buildTower(s)
  check('attention op on the tower: mean over heads, T × T', t.sheets[1].grid?.rows === prompt.length && t.sheets[1].grid?.cols === prompt.length)
  const f = buildFocus(s, 1)
  const H = s.current!.shape[0], Tn = s.current!.shape[1]
  check('Focus shows one head of the attention op', f.sheet === 0 && f.layers[f.layers.length - 1].grid!.data[Tn * Tn - 1] === s.current!.data[1 * Tn * Tn + Tn * Tn - 1] && H > 1)
  check('Focus keeps at most 4 ops of the block', f.layers.length === 4 && f.layers.every(l => l.step.layer === 0))

  stepTo(s, 0, 'ln2')
  t = buildTower(s)
  const b0 = t.sheets[1]
  check('block 0 ln2: block 0 current, shows the current op', b0.state === 'current' && b0.op === 'ln2' && b0.grid?.colsFull === s.current!.shape[1])
  check('Embedding done, later blocks pending', t.sheets[0].state === 'done' && t.sheets.slice(2).every(x => x.state === 'pending' && !x.grid))
  // the cloth keeps the column with the largest |value| of each bin
  const st = s.current!
  const C = st.shape[1], g = b0.grid!
  const r = g.rows - 1, row = st.data.subarray((st.shape[0] - 1) * C, st.shape[0] * C)
  let ok = true
  for (let c = 0; c < g.cols; c++) {
    const c0 = Math.floor((c * C) / g.cols), c1 = Math.max(c0 + 1, Math.floor(((c + 1) * C) / g.cols))
    let mx = 0; for (let k = c0; k < c1; k++) mx = Math.max(mx, Math.abs(row[k]))
    if (Math.abs(Math.abs(g.data[r * g.cols + c]) - mx) > 1e-7) ok = false
  }
  check('downsampled columns keep the largest |value|', ok)

  stepTo(s, 1, 'ln1')
  t = buildTower(s)
  check('next block: block 0 done and shows its output (resid2)', t.sheets[1].state === 'done' && t.sheets[1].op === 'resid2' && t.sheets[2].state === 'current' && t.dropAt === 2)
  check('Focus follows to the next block', buildFocus(s, 'avg').sheet === 1)
  {
    // route: the spot of a finished block is the token read most (mean of the heads) and the dimension changed most
    const sp = t.sheets[1].spot, se = t.sheets[0].spot
    const out = s.steps.find(x => x.layer === 0 && x.kind === 'resid2')!, inp = s.steps.find(x => x.kind === 'embed')!
    const sm = s.steps.find(x => x.layer === 0 && x.kind === 'softmax')!
    const Tr = out.shape[0], Cr = out.shape[1]
    let dim = 0, best = 0
    for (let k = 0; k < Cr; k++) { const v = out.data[(Tr - 1) * Cr + k] - inp.data[(Tr - 1) * Cr + k]; if (Math.abs(v) > Math.abs(best)) { best = v; dim = k } }
    const [, Ts, T2] = sm.shape, mean = headMean(sm)
    let tok = 0, w = -Infinity
    for (let k = 0; k < T2; k++) if (mean[(Ts - 1) * T2 + k] > w) { w = mean[(Ts - 1) * T2 + k]; tok = k }
    check('route: block spot = dimension changed most', !!sp && sp.dim === dim && close(sp.value, best))
    check('route: block spot = token read most (mean of heads)', !!sp && sp.token === tok && close(sp.weight!, w) && tok <= Tr - 1)
    check('route: Embedding spot is the new token itself', !!se && se.weight === null && se.token === Tr - 1)
    check('route: no spot on the current or pending sheets', t.sheets.slice(2).every(x => !x.spot))
  }
  s.back()
  check('Back returns the drop to block 0', buildTower(s).sheets[1].state === 'current' && buildTower(s).dropAt === 1)

  stepTo(s, -1, 'probs')
  t = buildTower(s)
  check('probs: Final norm current, top-5 candidates sorted', t.sheets[nL + 1].state === 'current' && t.sheets[nL + 1].op === 'ln_f' && t.candidates!.length > 0 && t.candidates!.every((c, i, a) => i === 0 || a[i - 1].p >= c.p) && t.chosen === null)
  stepTo(s, -1, 'sample')
  t = buildTower(s)
  check('sample: chosen token is the generated one', t.chosen === s.generated[0].id && t.candidates!.some(c => c.id === t.chosen))
  check('candidates: top 5, plus the chosen one when it is not among them', t.candidates!.length === (t.candidates!.slice(0, 5).some(c => c.id === t.chosen) ? 5 : 6))
  stepTo(s, -1, 'embed')
  t = buildTower(s)
  check('next token: the tower starts again from the top', t.sheets[0].state === 'current' && t.sheets.slice(1).every(x => x.state === 'pending') && t.candidates === null && t.sheets[0].grid!.rowsFull === prompt.length + 1)
}

suite('GPT-2 (random weights)', gpt2())
suite('Llama / SmolLM2 (random weights)', llama())

console.log('\nhelpers')
const big = Float32Array.from({ length: 60 * 10 }, (_, i) => (i % 10 === 3 ? 100 : 1))
const g = reduceGrid(big, 60, 10, 48, 5)
check('reduceGrid keeps the newest rows', g.rows === 48 && g.firstRow === 12 && g.rowsFull === 60)
check('reduceGrid keeps the outlier column', g.data[1] === 100 && g.data[0] === 1)
check('clipRange is the 99th percentile', clipRange(Float32Array.from({ length: 1000 }, (_, i) => i)) === 990)
const pk = reduceGrid(Float32Array.of(1, 2, 3, 4, 5, 6, 0.5, -9, 0.1, 0.2, 3, 0.3), 2, 6, 4, 3)
check('peak of the newest token: exact column and its merged column', pk.peak.full === 1 && pk.peak.value === -9 && pk.peak.col === 0)
const pk2 = reduceGrid(Float32Array.of(0, 0, 0, 0, 0, 7), 1, 6, 4, 4)
check('peak in the last merged column', pk2.peak.full === 5 && pk2.peak.col === 3)
{
  const att = { kind: 'attn_scores', shape: [1, 2, 3], data: Float32Array.of(1, -Infinity, -Infinity, -9, 2, -Infinity) } as never
  const ga = gridOf(att, 48, 96, 0)!
  check('attention peak = the largest score the newest token can see', ga.keys === true && ga.peak.full === 1 && ga.peak.value === 2)
}
check('masked (−∞) values become 0', reduceGrid(Float32Array.of(-Infinity, 2), 1, 2, 4, 4).data[0] === 0)
check('topK picks the largest, sorted', topK([0.1, 0.5, 0.2, 0.15], 2).map(c => c.id).join() === '1,2')
check('headMean ignores −∞', headMean({ shape: [2, 1, 2], data: Float32Array.of(1, -Infinity, 3, -Infinity) } as never).join() === '2,0')

console.log(failures ? `\n${failures} FAILED` : '\nall passed')
process.exit(failures ? 1 : 0)
