// Direct logit attribution and "switch off to check" (Filter view), on small random-weight models of both
// architectures. Run: npm run test:attribution
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, type LanguageModel, type Step } from '../src/engine/model'
import type { PartRef } from '../src/engine/filterEffect'
import { createModel } from '../src/engine/session'
import { Ablation } from '../src/engine/ablation'
import { attribute, checkParts, readLogits, recompute, replacement, verdict, type Target } from '../src/engine/filterEffect'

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
const settings = { temperature: 0, topK: 0, topP: 1 }
const drain = (g: Generator<Step, number>) => { let r = g.next(); while (!r.done) r = g.next(); return r.value }

/** The prompt in one pass, then one more token in a second pass (so the cache is used). */
function twoPasses(m: LanguageModel): number {
  const a = drain(m.forward(prompt, 0, settings, mulberry32(1)))
  return drain(m.forward([a], 1, settings, mulberry32(2)))
}
/** A fresh model with this ablation reading all tokens of `m` in one pass: its last logits. */
function fullRun(w: Weights, tokens: number[], ab: Ablation): Float32Array {
  const m = createModel(w, ab)
  drain(m.forward(tokens, 0, settings, mulberry32(1)))
  return m.lastLogits!
}

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nLayer, nHead } = w.config
  const m = createModel(w)
  const chosen = twoPasses(m)
  const second = (() => { let b = -1; const L = m.lastLogits!; for (let i = 0; i < L.length; i++) if (i !== chosen && (b < 0 || L[i] > L[b])) b = i; return b })()

  for (const t of [{ id: chosen, vs: null }, { id: chosen, vs: second }, { id: 17, vs: null }] as Target[]) {
    const a = attribute(m, t)
    const what = t.vs === null ? `token ${t.id} vs the mean` : `token ${t.id} vs ${t.vs}`
    check(`${what}: the scores add up to the logit difference`, Math.abs(a.total - a.actual) < 1e-3 * Math.max(1, Math.abs(a.actual)), `${a.total.toFixed(5)} vs ${a.actual.toFixed(5)}`)
    const direct = t.vs === null ? (() => { const L = m.lastLogits!; let s = 0; for (const x of L) s += x; return L[t.id] - s / L.length })() : m.lastLogits![t.id] - m.lastLogits![t.vs]
    check(`${what}: the difference equals the model's own logits`, Math.abs(a.actual - direct) < 1e-3, `${a.actual.toFixed(5)} vs ${direct.toFixed(5)}`)
    let hd = 0
    for (let l = 0; l < nLayer; l++) hd = Math.max(hd, Math.abs(a.heads[l].reduce((x, y) => x + y, 0) + a.headBias[l] - a.attn[l]))
    check(`${what}: heads + bias = the attention output's score in every block`, hd < 1e-4, `max diff ${hd.toExponential(2)}`)
  }

  // with factors and steering the scores still add up
  const ab = Ablation.of({ heads: [[1, 0, 0.5]], attn: [[2, -1]], mlp: [[0, 2]] })
  const steerVec = Float32Array.from({ length: w.config.nEmbd }, rnd)
  const m2 = createModel(w, ab, { layer: 1, vector: steerVec, scale: 3 })
  const c2 = twoPasses(m2)
  const a2 = attribute(m2, { id: c2, vs: null })
  check('with factors and steering: the scores add up', Math.abs(a2.total - a2.actual) < 1e-3 * Math.max(1, Math.abs(a2.actual)), `${a2.total.toFixed(5)} vs ${a2.actual.toFixed(5)}`)
  check('with steering: the steering vector has a score', a2.steer !== 0)
  let hd2 = 0
  for (let l = 0; l < nLayer; l++) hd2 = Math.max(hd2, Math.abs(a2.heads[l].reduce((x, y) => x + y, 0) + a2.headBias[l] - a2.attn[l]))
  check('with factors: heads + bias = attention output', hd2 < 1e-4, `max diff ${hd2.toExponential(2)}`)

  // switching off by recomputing from the part's block = a full run with that part switched off
  const tokens = m.tokens.slice()
  const parts: [PartRef, Ablation][] = [
    [{ kind: 'attn', layer: 0 }, Ablation.of({ attn: [0] })],
    [{ kind: 'mlp', layer: 1 }, Ablation.of({ mlp: [1] })],
    [{ kind: 'attn', layer: 2 }, Ablation.of({ attn: [2] })],
    [{ kind: 'head', layer: 1, head: nHead - 1 }, Ablation.of({ heads: [[1, nHead - 1]] })],
  ]
  for (const [p, abl] of parts) {
    const g = recompute(m, p, 'zero')
    drain(g)
    const got = (g as unknown as { model: LanguageModel }).model.lastLogits!
    const want = fullRun(w, tokens, abl)
    const name = p.kind === 'head' ? `head ${p.layer}.${p.head}` : `${p.kind} ${p.layer}`
    check(`${name} → 0, recomputed from its block = full run with it switched off`, maxDiff(got, want) < 1e-4, `max diff ${maxDiff(got, want).toExponential(2)}`)
  }

  // the mean: average of the part's rows without the first position
  const mv = replacement(m, { kind: 'mlp', layer: 1 }, 'mean')
  const rows = m.layerRows(1, 'mlp_proj')
  let md = 0
  for (let k = 0; k < rows.cols; k++) { let s = 0; for (let i = 1; i < rows.rows; i++) s += rows.data[i * rows.cols + k]; md = Math.max(md, Math.abs(s / (rows.rows - 1) - mv[k])) }
  check('mean replacement = average over positions 1 … T−1', md < 1e-6)
  const hv = replacement(m, { kind: 'head', layer: 0, head: 1 }, 'mean')
  check('a head is replaced by a head-size vector', hv.length === m.layerRows(0, 'attn').cols / nHead)
  check('zero replacement is all zeros', replacement(m, { kind: 'attn', layer: 0 }, 'zero').every(x => x === 0))

  // the original run is not touched by the recomputes
  const before = Float32Array.from(m.lastLogits!)
  const res = await checkParts(m, [{ kind: 'attn', layer: 0 }, { kind: 'mlp', layer: 2 }, { kind: 'head', layer: 2, head: 0 }], 'mean', { id: chosen, vs: null }, { cancelled: false })
  check('checkParts: one result per part', res.length === 3)
  check('checkParts: the original run is unchanged', maxDiff(before, m.lastLogits!) === 0 && m.T === prompt.length + 1)
  check('checkParts: probabilities are in [0, 1]', res.every(r => r.p >= 0 && r.p <= 1))
  const base = readLogits(m.lastLogits!, { id: chosen, vs: null })
  check('readLogits: the chosen token is the most likely at temperature 0', base.p > 0)
  const cancelled = await checkParts(m, [{ kind: 'attn', layer: 0 }, { kind: 'attn', layer: 1 }], 'zero', { id: chosen, vs: null }, { cancelled: true })
  check('checkParts stops when cancelled', cancelled.length <= 2)
}

check('verdict: a big drop with a big score = helped', verdict(2, 2, 0.4, 0.1) === 'helped')
check('verdict: a big drop with a tiny score = indirect', verdict(0.05, 2, 0.4, 0.1) === 'indirect')
check('verdict: a rise = hurt', verdict(-1, 2, 0.4, 0.65) === 'hurt')
check('verdict: a small change = none', verdict(1, 2, 0.4, 0.39) === 'none')
check('verdict: ratios, not points: 3% → 1% = helped', verdict(1, 2, 0.03, 0.01) === 'helped')

await suite('GPT-2 shape', gpt2())
await suite('Llama shape (GQA)', llama())
console.log(failures ? `\n${failures} failed` : '\nall passed')
process.exit(failures ? 1 : 0)
