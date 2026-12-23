// Experiments on pinned neurons (3D Neural net view): holding neurons at 0 or their mean, and reading two prompts,
// on small random-weight models of both architectures.
// Run: npm run test:neuronprobe
import { Weights, type Tensor } from '../src/engine/weights'
import { Ablation } from '../src/engine/ablation'
import { createModel } from '../src/engine/session'
import { mulberry32, softmaxInPlace } from '../src/engine/model'
import { ablateNeurons, compareNeurons, pinStats } from '../src/engine/neuronProbe'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const close = (a: number, b: number, tol = 1e-5) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b))

let seed = 7
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

function gpt2(): Weights {
  const d = 64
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

const ctl = { cancelled: false }
const textA = [11, 42, 7, 300, 5, 19]
const textB = [3, 99, 250]

function probsOf(w: Weights, toks: number[], abl = Ablation.none): Float32Array {
  const m = createModel(w, abl)
  const g = m.forward(toks, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0))
  while (!g.next().done) { /* run */ }
  const p = Float32Array.from(m.lastLogits!); softmaxInPlace(p); return p
}

async function suite(name: string, w: Weights, llamaArch: boolean) {
  console.log(`\n${name}`)
  const nInner = w.config.nInner
  const pins = [{ layer: 0, neuron: 3 }, { layer: 1, neuron: 10 }, { layer: 1, neuron: 11 }]

  const none = await ablateNeurons(w, textA, [], 'zero', Ablation.none, null, ctl)
  check('no pins: both distributions are the same (KL 0)', none.kl < 1e-9 && none.rows.every(r => r.pBase === r.pAbl))

  const z = await ablateNeurons(w, textA, pins, 'zero', Ablation.none, null, ctl)
  const base = probsOf(w, textA)
  check('unmodified probabilities match a plain run', z.rows.every(r => close(r.pBase, base[r.id])))
  check('zero: every pin held at 0', z.held.every(h => h === 0))
  check('zero: the next-token distribution changes', z.kl > 0, `KL ${z.kl.toExponential(2)}`)
  check('rows sorted by unmodified probability', z.rows.every((r, i) => i === 0 || z.rows[i - 1].pBase >= r.pBase))

  // the patched model really holds the neurons: compare with values read back
  const c = await compareNeurons(w, textA, textB, pins, Ablation.none, null, ctl)
  check('lastBefore = value at the last token of a plain read', z.lastBefore.every((v, i) => close(v, c.a.values[i][textA.length - 1])))
  const mm = await ablateNeurons(w, textA, pins, 'mean', Ablation.none, null, ctl)
  check('mean: held value = mean over the text', mm.held.every((h, i) => close(h, c.a.values[i].reduce((s, x) => s + x, 0) / textA.length)))
  check('mean and zero give different results', mm.kl !== z.kl)

  // all neurons of a block at 0: the MLP adds nothing (Llama has no bias, so it equals switching the MLP off)
  if (llamaArch) {
    const all = Array.from({ length: nInner }, (_, n) => ({ layer: 1, neuron: n }))
    const r = await ablateNeurons(w, textA, all, 'zero', Ablation.none, null, ctl)
    const off = probsOf(w, textA, Ablation.none.toggleMlp(1))
    check('all neurons of block 1 at 0 = MLP of block 1 switched off', r.rows.every(x => close(x.pAbl, off[x.id], 1e-4)))
  }

  // the run's own ablation is kept in both models
  const ab = Ablation.none.toggleHead(0, 1)
  const za = await ablateNeurons(w, textA, pins, 'zero', ab, null, ctl)
  const baseAb = probsOf(w, textA, ab)
  check("the run's ablation is used for the unmodified side too", za.rows.every(r => close(r.pBase, baseAb[r.id])))

  check('compare: one value per token of each prompt', c.a.values.every(v => v.length === textA.length) && c.b.values.every(v => v.length === textB.length))
  check('compare: the prompts give different values', c.a.values[0][0] !== c.b.values[0][0])
  const st = pinStats(Float32Array.from([0.1, -2, 0.5]))
  check('pinStats: last, mean, peak by |value|', st.last === 0.5 && close(st.mean, -1.4 / 3) && st.peak === -2 && st.peakAt === 1)
}

await suite('GPT-2 (random weights)', gpt2(), false)
await suite('Llama / SmolLM2 (random weights)', llama(), true)
console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed')
process.exit(failures ? 1 : 0)
