// The four studies of the Experiment page (attribution, induction, occlusion, trajectories) on small random-weight
// models of both architectures. Run: npm run test:studies
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, softmaxInPlace } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { attribute } from '../src/engine/attribution'
import { inductionTest, randomTokens } from '../src/engine/induction'
import { occludeAll } from '../src/engine/occlusion'
import { trajectories, principalAxes } from '../src/engine/trajectory'
import { rankOf, scorePositions } from '../src/engine/compare'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m }

let seed = 23
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400
const NL = 3

function gpt2(): Weights {
  const d = 128
  const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < NL; l++) {
    t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  return new Weights(t)
}
function llama(): Weights {
  const d = 64, hd = 16, nH = 4, nKv = 2, ff = 96
  const t: Tensor[] = [T('embed_tokens.weight', [V, d]), T('norm.weight', [d])]
  for (let l = 0; l < NL; l++) {
    const P = (s: string) => `layers.${l}.${s}`
    t.push(T(P('input_layernorm.weight'), [d]), T(P('self_attn.q_proj.weight'), [nH * hd, d]), T(P('self_attn.k_proj.weight'), [nKv * hd, d]),
      T(P('self_attn.v_proj.weight'), [nKv * hd, d]), T(P('self_attn.o_proj.weight'), [d, nH * hd]), T(P('post_attention_layernorm.weight'), [d]),
      T(P('mlp.gate_proj.weight'), [ff, d]), T(P('mlp.up_proj.weight'), [ff, d]), T(P('mlp.down_proj.weight'), [d, ff]))
  }
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 128 })
}

const prompt = [11, 42, 7, 300, 5, 9, 120]
const greedy = { temperature: 0, topK: 0, topP: 1 }
const ctl = { cancelled: false }
async function fresh(w: Weights, toks: number[]) {
  const m = createModel(w)
  const g = m.forward(toks, 0, greedy, mulberry32(0))
  for (let r = g.next(); !r.done; r = g.next()) { /* run */ }
  return m
}

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nLayer, nHead, nEmbd: d } = w.config

  // attribution: the shares add up to the actual logit, and to the logit difference
  const a1 = await attribute(w, { tokens: prompt, answer: null, other: null }, ctl)
  check('attribution: shares add up to the logit', Math.abs(a1.total - a1.actual) < 1e-3 * Math.max(1, Math.abs(a1.actual)), `${a1.total.toFixed(4)} vs ${a1.actual.toFixed(4)}`)
  check('attribution: one share per head and block', a1.heads.length === nLayer && a1.heads.every(r => r.length === nHead) && a1.mlp.length === nLayer)
  const a2 = await attribute(w, { tokens: prompt, answer: 17, other: 23 }, ctl)
  check('attribution: shares add up to the logit difference', Math.abs(a2.total - a2.actual) < 1e-3 * Math.max(1, Math.abs(a2.actual)), `${a2.total.toFixed(4)} vs ${a2.actual.toFixed(4)}`)
  // a head's share equals the change of the logit difference when only its direct path is removed: check additivity
  // of the head outputs instead: Σ heads + bias = the attention output that the model computed
  {
    const m = await fresh(w, prompt)
    const pos = m.T - 1, sum = new Float32Array(d)
    for (let h = 0; h < nHead; h++) m.addHeadOutput(1, h, pos, sum)
    const b = m.attnOutBias(1)
    if (b) for (let j = 0; j < d; j++) sum[j] += b[j]
    // attention output = resid1 − resid0 of block 1
    const r0 = m.residualRows(1).row(pos)
    const steps: number[] = []
    const g = createModel(w).forward(prompt, 0, greedy, mulberry32(0))
    let ap: Float32Array | null = null
    for (let r = g.next(); !r.done; r = g.next()) if (r.value.kind === 'attn_proj' && r.value.layer === 1) ap = Float32Array.from(r.value.data.subarray(pos * d, (pos + 1) * d))
    let diff = 0
    for (let j = 0; j < d; j++) diff = Math.max(diff, Math.abs(sum[j] - ap![j]))
    void r0; void steps
    check('attribution: head outputs + bias = attention output', diff < 1e-4, diff.toExponential(1))
  }

  // induction: lengths and ranges
  const ind = await inductionTest(w, { length: 8, seed: 3 }, 0, ctl)
  check('induction: input is bos + the sequence twice', ind.tokens.length === 17 && ind.tokens.slice(1, 9).join() === ind.tokens.slice(9).join())
  check('induction: one loss per predicted token', ind.loss.length === 15 && ind.loss.every(x => Number.isFinite(x) && x >= 0))
  check('induction: scores are shares of attention', ind.induction.flat().every(x => x >= 0 && x <= 1 + 1e-6) && ind.prevToken.flat().every(x => x >= 0 && x <= 1 + 1e-6))
  {
    // the loss at one position matches the softmax of a fresh run
    const m = await fresh(w, ind.tokens.slice(0, 5))
    const p = Float32Array.from(m.lastLogits!); softmaxInPlace(p)
    const want = -Math.log(p[ind.tokens[5]])
    check('induction: loss = −log p of the next token', Math.abs(ind.loss[3] - want) < 1e-3, `${ind.loss[3].toFixed(4)} vs ${want.toFixed(4)}`)
  }
  const rt = randomTokens(400, 20, 1)
  check('induction: random tokens are distinct and in range', new Set(rt).size === 20 && rt.every(t => t >= 40 && t < 360))

  // occlusion: the fast run (prefix copied) equals a fresh run of the occluded prompt
  for (const mode of ['replace', 'remove'] as const) {
    const oc = await occludeAll(w, { tokens: prompt, positions: [0, 3, 6], answer: null, mode, filler: 220 % 400 }, ctl)
    let worst = 0
    for (const c of oc.cells) {
      const toks = mode === 'replace' ? prompt.map((t, k) => (k === c.pos ? 220 % 400 : t)) : prompt.filter((_, k) => k !== c.pos)
      const m = await fresh(w, toks)
      const p = Float32Array.from(m.lastLogits!); softmaxInPlace(p)
      worst = Math.max(worst, Math.abs(p[oc.answer] - c.p))
    }
    check(`occlusion (${mode}): fast runs = fresh runs`, worst < 1e-5, worst.toExponential(1))
  }
  {
    const oc = await occludeAll(w, { tokens: prompt, positions: [3], answer: null, mode: 'replace', filler: 220 % 400 }, ctl)
    const ch = oc.cells[0].change!
    check('occlusion: change map has every block boundary and position', ch.length === nLayer + 1 && ch.every(r => r.length === prompt.length))
    check('occlusion: positions before the occluded one do not change', ch.every(r => r[0] === 0 && r[1] === 0 && r[2] === 0))
    check('occlusion: the occluded position changes', ch[0][3] > 0)
  }

  // trajectories
  const tr = await trajectories(w, { prompts: [prompt, [11, 42, 8, 300]], which: 'last', normalized: true }, ctl)
  check('trajectory: one point per block boundary and prompt', tr.points.length === 2 * (nLayer + 1))
  check('trajectory: explained shares are in 0…1 and add up to at most 1', tr.explained.every(x => x >= 0 && x <= 1 + 1e-6) && tr.explained.reduce((a, b) => a + b, 0) <= 1 + 1e-4, tr.explained.map(x => x.toFixed(3)).join(' '))
  check('trajectory: logit lens on every point of the last tokens', tr.points.every(p => p.lens !== null))
  {
    // the lens after the last block reads the same logits as the model's own next-token prediction
    const m = await fresh(w, prompt)
    const ll = m.lastLogits!
    let top = 0
    for (let i = 1; i < ll.length; i++) if (ll[i] > ll[top]) top = i
    const last = tr.points.find(p => p.prompt === 0 && p.layer === nLayer)!
    check('trajectory: lens after the last block = the model\'s top next token', last.lens?.id === top, `${last.lens?.id} vs ${top}`)
  }
  const ta = await trajectories(w, { prompts: [prompt], which: 'all', normalized: false }, ctl)
  check('trajectory (all tokens): points for every token', ta.points.length === prompt.length * (nLayer + 1))
  check('trajectory (all tokens): lens only on the last token', ta.points.filter(p => p.lens).length === nLayer + 1)
}

// PCA on known data: points along x (variance 4) and y (variance 1) in 3D
{
  const n = 200, d = 3, X = new Float32Array(n * d)
  const r = mulberry32(5)
  for (let i = 0; i < n; i++) { X[i * d] = (r.next() - 0.5) * 2 * Math.sqrt(12); X[i * d + 1] = (r.next() - 0.5) * Math.sqrt(12); X[i * d + 2] = 0 }
  for (let j = 0; j < d; j++) { let m = 0; for (let i = 0; i < n; i++) m += X[i * d + j]; m /= n; for (let i = 0; i < n; i++) X[i * d + j] -= m }
  const { axes, vars } = principalAxes(X, n, d, 2)
  check('PCA: first axis is x', Math.abs(Math.abs(axes[0][0]) - 1) < 1e-3, axes[0].join(' '))
  check('PCA: second axis is y', Math.abs(Math.abs(axes[1][1]) - 1) < 1e-3, axes[1].join(' '))
  check('PCA: variances in order', vars[0] > vars[1] && vars[1] > 0, vars.map(v => v.toFixed(2)).join(' '))
}

// same-token ranks of the per-position comparison (CR005): whole vocabulary, ties share a rank
{
  const p = Float32Array.from([0.1, 0.4, 0.2, 0.2, 0.1]), q = Float32Array.from([0.5, 0.1, 0.1, 0.2, 0.1])
  check('rankOf: top token is 1', rankOf(p, 1) === 1)
  check('rankOf: ties share a rank', rankOf(p, 2) === 2 && rankOf(p, 3) === 2 && rankOf(p, 0) === 4 && rankOf(p, 4) === 4)
  const [s] = scorePositions({ ids: [1], probs: [p] }, [q])
  check('scorePositions: target ranks', s.rankBase === 1 && s.rankAbl === 3, `${s.rankBase} ${s.rankAbl}`)
  check('scorePositions: other side of the top 5', s.baseTop[0].id === 1 && s.baseTop[0].otherP === q[1] && s.baseTop[0].otherRank === 3
    && s.ablTop[0].id === 0 && s.ablTop[0].otherP === p[0] && s.ablTop[0].otherRank === 4)
}

await suite('GPT-2 shape (3 blocks)', gpt2())
await suite('Llama shape (3 blocks, GQA)', llama())

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1) }
console.log('\nall study checks passed')
