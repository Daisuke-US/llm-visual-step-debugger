// Ablation (switching parts off) and the Experiment page's comparison, on small random-weight models of both
// architectures. Run: npm run test:ablation
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, type Step, type LanguageModel } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { Ablation } from '../src/engine/ablation'
import { compare, generate, readText, kl } from '../src/engine/compare'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m }
const allZero = (a: ArrayLike<number>) => { for (let i = 0; i < a.length; i++) if (a[i] !== 0) return false; return true }

let seed = 7
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

// GPT-2 shape: 2 blocks, 128 dims = 2 heads of 64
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

// Llama shape: 2 blocks, 64 dims, 4 query heads of 16 sharing 2 key/value heads, MLP 96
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
const settings = { temperature: 0, topK: 0, topP: 1 }

/** All steps of one forward pass over the prompt. */
function run(m: LanguageModel): Step[] {
  const steps: Step[] = []
  const g = m.forward(prompt, 0, settings, mulberry32(1))
  for (let r = g.next(); !r.done; r = g.next()) steps.push({ ...r.value, data: Float32Array.from(r.value.data) })
  return steps
}
const find = (steps: Step[], l: number, kind: Step['kind']) => steps.find(s => s.layer === l && s.kind === kind)!

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nHead, headDim: hd, nEmbd: d } = w.config
  const llamaArch = w.config.arch === 'llama'
  const base = run(createModel(w))
  check('no ablation: no op is marked as switched off', base.every(s => !s.off))

  // one head off: its columns of the weighted sum are 0, the other heads' columns are unchanged
  const oneHead = run(createModel(w, Ablation.of({ heads: [[1, 1]] })))
  const a0 = find(base, 1, 'attn'), a1 = find(oneHead, 1, 'attn')
  const W = nHead * hd
  let zeroed = true, kept = 0
  for (let i = 0; i < prompt.length; i++) {
    if (!allZero(a1.data.subarray(i * W + hd, i * W + 2 * hd))) zeroed = false
    kept = Math.max(kept, maxDiff(a1.data.subarray(i * W, i * W + hd), a0.data.subarray(i * W, i * W + hd)))
  }
  check('head 1.1 off: its columns of the weighted sum are 0', zeroed)
  check('head 1.1 off: the other heads of the block are unchanged', kept === 0, `max diff ${kept}`)
  check('head 1.1 off: the step says which head', JSON.stringify(a1.off) === JSON.stringify({ heads: [1], scales: [0] }))
  check('head 1.1 off: block 0 is unchanged', maxDiff(find(oneHead, 0, 'resid2').data, find(base, 0, 'resid2').data) === 0)
  check('head 1.1 off: the scores and softmax are still computed', maxDiff(find(oneHead, 1, 'softmax').data, find(base, 1, 'softmax').data) === 0)
  check('head 1.1 off: the output changes', maxDiff(find(oneHead, -1, 'logits').data, find(base, -1, 'logits').data) > 1e-6)

  // every head of block 0 off: the output projection is just its bias (GPT-2) or 0 (Llama, no bias)
  const allHeads = run(createModel(w, Ablation.of({ heads: Array.from({ length: nHead }, (_, h) => [0, h] as [number, number]) })))
  const proj = find(allHeads, 0, 'attn_proj').data
  const bias = llamaArch ? new Float32Array(d) : w.get('h.0.attn.c_proj.bias').data
  let bdiff = 0
  for (let i = 0; i < prompt.length; i++) bdiff = Math.max(bdiff, maxDiff(proj.subarray(i * d, (i + 1) * d), bias))
  check(`all heads of block 0 off: output projection = ${llamaArch ? '0' : 'its bias'}`, bdiff < 1e-6, `max diff ${bdiff}`)

  // attention of block 0 off: resid1 equals the block's input
  const attnOff = run(createModel(w, Ablation.of({ attn: [0] })))
  check('attention of block 0 off: output projection is 0', allZero(find(attnOff, 0, 'attn_proj').data))
  check('attention of block 0 off: residual after attention = embedding', maxDiff(find(attnOff, 0, 'resid1').data, find(attnOff, -1, 'embed').data) === 0)
  check('attention of block 0 off: the step is marked', find(attnOff, 0, 'attn_proj').off?.all === true)

  // MLP of block 1 off: resid2 equals resid1
  const mlpOff = run(createModel(w, Ablation.of({ mlp: [1] })))
  check('MLP of block 1 off: MLP output is 0', allZero(find(mlpOff, 1, 'mlp_proj').data))
  check('MLP of block 1 off: residual after MLP = residual after attention', maxDiff(find(mlpOff, 1, 'resid2').data, find(mlpOff, 1, 'resid1').data) === 0)
  check('MLP of block 1 off: block 0 is unchanged', maxDiff(find(mlpOff, 0, 'resid2').data, find(base, 0, 'resid2').data) === 0)

  // factors other than 0: a head's columns, a whole attention output and an MLP output are multiplied
  const half = run(createModel(w, Ablation.of({ heads: [[1, 1, 0.5]] })))
  const ah = find(half, 1, 'attn')
  let hs = 0, others = 0
  for (let i = 0; i < prompt.length; i++) {
    hs = Math.max(hs, maxDiff(ah.data.subarray(i * W + hd, i * W + 2 * hd), a0.data.subarray(i * W + hd, i * W + 2 * hd).map(x => x * 0.5)))
    others = Math.max(others, maxDiff(ah.data.subarray(i * W, i * W + hd), a0.data.subarray(i * W, i * W + hd)))
  }
  check('head 1.1 ×0.5: its columns are halved', hs < 1e-6, `max diff ${hs}`)
  check('head 1.1 ×0.5: the other heads are unchanged', others === 0)
  check('head 1.1 ×0.5: the step says which head and factor', JSON.stringify(ah.off) === JSON.stringify({ heads: [1], scales: [0.5] }))
  const one = run(createModel(w, Ablation.of({ heads: [[1, 1, 1]], mlp: [[0, 1]] })))
  check('factor 1 = unchanged (and not marked)', maxDiff(find(one, -1, 'logits').data, find(base, -1, 'logits').data) === 0 && one.every(s => !s.off))
  const dbl = run(createModel(w, Ablation.of({ mlp: [[1, 2]] })))
  check('MLP of block 1 ×2: output doubled', maxDiff(find(dbl, 1, 'mlp_proj').data, find(base, 1, 'mlp_proj').data.map(x => x * 2)) < 1e-5)
  const neg = run(createModel(w, Ablation.of({ attn: [[0, -1]] })))
  check('MLP of block 1 ×2: the step is marked with its factor', JSON.stringify(find(dbl, 1, 'mlp_proj').off) === JSON.stringify({ all: true, scale: 2 }))
  check('attention of block 0 ×−1: output negated', maxDiff(find(neg, 0, 'attn_proj').data, find(base, 0, 'attn_proj').data.map(x => -x)) < 1e-6)
  const ab2 = Ablation.of({ heads: [[0, 0, 0.5]], mlp: [[1, -1]] })
  const out2 = await generate(w, prompt, { ...settings, maxNewTokens: 5, seed: 3 }, ab2, { cancelled: false })
  const read2 = await readText(w, prompt, out2.ids, ab2, { cancelled: false })
  const dd2 = Math.max(...out2.probs.map((p, i) => maxDiff(p, read2[i])))
  check('with factors: generating token by token = reading the text in one pass', dd2 < 1e-5, `max diff ${dd2.toExponential(2)}`)

  // the cache: with an ablation, generating token by token gives the same distributions as reading the text in one pass
  const gen = { ...settings, maxNewTokens: 6, seed: 3 }
  const ab = Ablation.of({ heads: [[0, 0]], mlp: [1] })
  const out = await generate(w, prompt, gen, ab, { cancelled: false })
  const read = await readText(w, prompt, out.ids, ab, { cancelled: false })
  const dd = Math.max(...out.probs.map((p, i) => maxDiff(p, read[i])))
  check('generating token by token = reading the text in one pass (with parts off)', dd < 1e-5, `max diff ${dd.toExponential(2)}`)

  // the comparison
  const same = await compare(w, prompt, gen, Ablation.none, { cancelled: false })
  check('comparing with nothing switched off: same text', same.divergeAt === -1)
  check('comparing with nothing switched off: KL ≈ 0 everywhere', same.scores.every(s => s.kl < 1e-6))
  const diff = await compare(w, prompt, gen, Ablation.of({ attn: [0, 1], mlp: [0, 1] }), { cancelled: false })
  check('comparing with everything switched off: the distributions differ', diff.scores.some(s => s.kl > 1e-3))
  check('comparison: one score per token of the unmodified text', diff.scores.length === diff.base.ids.length)
  check('comparison: pBase is the unmodified model\'s probability of its own token', diff.scores.every((s, i) => s.pBase === diff.base.probs[i][s.target]))
  let cancelled = false
  try { await compare(w, prompt, { ...gen, maxNewTokens: 30 }, ab, { cancelled: true }) } catch (e) { cancelled = (e as Error).message === 'Cancelled' }
  check('comparison can be cancelled', cancelled)
}

await suite('GPT-2 shape (2 blocks, 2 heads)', gpt2())
await suite('Llama shape (2 blocks, 4 query heads, 2 key/value heads)', llama())

console.log('\nAblation object')
const a = Ablation.none.toggleHead(9, 6).toggleHead(9, 9).toggleMlp(5)
check('summary', a.summary() === 'heads 9.6, 9.9 · MLP of block 5', a.summary())
check('toggle twice = off again', a.toggleHead(9, 6).toggleHead(9, 6).equals(a))
check('headsIn and countIn', JSON.stringify(a.headsIn(9)) === '[6,9]' && a.countIn(9) === 2 && a.countIn(5) === 1)
const parsed = Ablation.parse({ heads: [[9, 6], [12, 0], [0, 12], ['x', 1]], attn: [3, 40], mlp: [-1, 11] }, 12, 12)
check('parse drops parts outside the model', JSON.stringify(parsed.toJSON()) === JSON.stringify({ heads: [[9, 6]], attn: [3], mlp: [11] }), JSON.stringify(parsed.toJSON()))
check('parse of garbage = nothing switched off', Ablation.parse('nope', 12, 12).empty && Ablation.parse(null, 12, 12).empty)
check('JSON round trip', Ablation.parse(JSON.parse(JSON.stringify(a.toJSON())), 12, 12).equals(a))
const f = Ablation.none.toggleHead(9, 6, 0.5).toggleHead(9, 9).toggleMlp(5, 2).toggleAttn(3, -1)
check('summary with factors', f.summary() === 'heads 9.6 ×0.5, 9.9 off · attention of block 3 ×−1 · MLP of block 5 ×2', f.summary())
check('JSON keeps old form for parts switched off', JSON.stringify(f.toJSON()) === JSON.stringify({ heads: [[9, 6, 0.5], [9, 9]], attn: [[3, -1]], mlp: [[5, 2]] }), JSON.stringify(f.toJSON()))
check('JSON round trip with factors', Ablation.parse(JSON.parse(JSON.stringify(f.toJSON())), 12, 12).equals(f))
check('same factor twice = unchanged again', f.toggleHead(9, 6, 0.5).head(9, 6) === false && f.toggleMlp(5, 2).mlp(5) === false)
check('another factor replaces the first', f.toggleHead(9, 6, 2).headScale(9, 6) === 2 && f.toggleHead(9, 6, 0).headOff(9, 6))
check('factor 1 is not stored', Ablation.none.toggleHead(1, 1, 1).empty && Ablation.of({ heads: [[1, 1, 1]], mlp: [[2, 1]] }).empty)
check('factors are clamped to −5 … 5', Ablation.none.toggleHead(0, 0, 40).headScale(0, 0) === 5 && Ablation.none.toggleMlp(0, -9).mlpScale(0) === -5)
check('offHeadsIn lists only factor 0', JSON.stringify(f.offHeadsIn(9)) === '[9]' && JSON.stringify(f.headsIn(9)) === '[6,9]')
check('onlyOff', a.onlyOff && !f.onlyOff)
check('parse drops bad factors', Ablation.parse({ heads: [[1, 1, 'x'], [1, 2, 0.5]], mlp: [[1, null], [2, 3]] }, 12, 12).summary() === 'head 1.2 ×0.5 · MLP of block 2 ×3')
check('KL of identical distributions is 0', kl(Float32Array.of(0.5, 0.5), Float32Array.of(0.5, 0.5)) === 0)

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1) }
console.log('\nall ablation checks passed')
