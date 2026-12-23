// Head knockout and attention sink on small random-weight models of both architectures. Run: npm run test:headko
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, softmaxInPlace, type LanguageModel } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { Ablation } from '../src/engine/ablation'
import { knockoutAll, knockoutSource, knockoutSites, rankParts } from '../src/engine/headKnockout'
import { firstTokenShare, sinkStudy } from '../src/engine/attnSink'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}

let seed = 31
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

const toks = [11, 42, 7, 300, 5, 9, 17]
const greedy = { temperature: 0, topK: 0, topP: 1 }
const ctl = { cancelled: false }

function run(m: LanguageModel, t: number[]) {
  const g = m.forward(t, 0, greedy, mulberry32(1))
  for (let r = g.next(); !r.done; r = g.next()) { /* drive */ }
  return m
}
const probsOf = (m: LanguageModel) => { const p = Float32Array.from(m.lastLogits!); softmaxInPlace(p); return p }

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nLayer, nHead } = w.config
  const ans = 5, oth = 9

  // zero knockout = factor 0 on the "switch off" tab, for every part
  const zero = await knockoutAll(w, { tokens: toks, answer: ans, other: oth, mode: 'zero' }, ctl)
  check('runs = heads + 2 per block', zero.runs === nLayer * nHead + 2 * nLayer && zero.total === zero.runs, `${zero.runs}`)
  let worst = 0
  for (let l = 0; l < nLayer; l++) {
    for (let h = 0; h < nHead; h++) {
      const m = run(createModel(w, Ablation.of({ heads: [[l, h]] })), toks)
      worst = Math.max(worst, Math.abs(m.lastLogits![ans] - m.lastLogits![oth] - zero.heads[l][h]!.metric))
    }
    const a = run(createModel(w, Ablation.of({ attn: [l] })), toks), mm = run(createModel(w, Ablation.of({ mlp: [l] })), toks)
    worst = Math.max(worst, Math.abs(a.lastLogits![ans] - a.lastLogits![oth] - zero.attn[l]!.metric), Math.abs(mm.lastLogits![ans] - mm.lastLogits![oth] - zero.mlp[l]!.metric))
  }
  check('zero knockout matches switching the part off (factor 0)', worst < 1e-4, `max diff ${worst.toExponential(2)}`)
  const base = run(createModel(w), toks)
  check('base metric is the logit difference of the unmodified run', Math.abs(zero.base.metric - (base.lastLogits![ans] - base.lastLogits![oth])) < 1e-5)
  check('probability of the answer in the base run', Math.abs(zero.base.p - probsOf(base)[ans]) < 1e-6)

  // mean knockout: resuming from the base run gives the same as running every block
  const mean = await knockoutAll(w, { tokens: toks, answer: ans, other: null, mode: 'mean' }, ctl)
  const src = knockoutSource(base, 'mean')
  let worstMean = 0
  for (const site of knockoutSites(nLayer, nHead)) {
    const m = createModel(w)
    m.patch = { site, src }
    run(m, toks)
    const cell = site.kind === 'head' ? mean.heads[site.layer][site.head] : site.kind === 'attn' ? mean.attn[site.layer] : mean.mlp[site.layer]
    worstMean = Math.max(worstMean, Math.abs(m.lastLogits![ans] - cell!.metric))
  }
  check('mean knockout with resume = without', worstMean < 1e-4, worstMean.toExponential(2))
  // the mean source holds the column means of the unmodified run
  const rows = base.layerRows(1, 'mlp_proj'), mr = src.layerRows(1, 'mlp_proj')
  let col0 = 0
  for (let i = 0; i < rows.rows; i++) col0 += rows.row(i)[0]
  check('mean row = mean over positions', Math.abs(col0 / rows.rows - mr.row(3)[0]) < 1e-6 && mr.rows === toks.length)
  check('mean knockout changes something', mean.heads.flat().some(c => Math.abs(c!.metric - mean.base.metric) > 1e-6))
  const ranked = rankParts(mean, true)
  check('ranking has every part, largest change first', ranked.length === zero.runs && Math.abs(ranked[0].dm) >= Math.abs(ranked[ranked.length - 1].dm))
  // cancelling stops the run
  const stop = { cancelled: false }
  let threw = false
  try { await knockoutAll(w, { tokens: toks, answer: null, other: null, mode: 'zero' }, stop, r => { if (r.runs === 2) stop.cancelled = true }) } catch { threw = true }
  check('cancel stops the knockout', threw)

  // attention sink: hiding the first token
  const hid = createModel(w)
  hid.hideFirst = true
  run(hid, toks)
  let w0 = 0, sumErr = 0
  for (let l = 0; l < nLayer; l++) for (const rowsH of hid.attnProbs(l)) for (let i = 0; i < toks.length; i++) {
    let s = 0
    for (let j = 0; j <= i; j++) s += rowsH[i][j]
    sumErr = Math.max(sumErr, Math.abs(s - 1))
    if (i > 0) w0 = Math.max(w0, rowsH[i][0])
  }
  check('hidden first token: no weight on position 0 after the first query', w0 === 0)
  check('hidden first token: rows still sum to 1', sumErr < 1e-5, sumErr.toExponential(2))
  const share = firstTokenShare(base)
  let manual = 0
  for (let i = 1; i < toks.length; i++) manual += base.attnProbs(1)[nHead - 1][i][0]
  check('first-token share = mean over queries 1..T−1', Math.abs(share[1][nHead - 1] - manual / (toks.length - 1)) < 1e-6)
  const sk = await sinkStudy(w, { tokens: toks, answer: ans, bos: 3 }, ctl)
  check('sink: three runs', sk.runs.length === 3 && sk.runs.every(r => r.p !== null))
  check('sink: as-is run = unmodified probability', Math.abs(sk.runs[0].p! - probsOf(base)[ans]) < 1e-6)
  const pre = run(createModel(w), [3, ...toks]), hp = probsOf(hid)
  check('sink: prepend run', Math.abs(sk.runs[1].p! - probsOf(pre)[ans]) < 1e-6)
  check('sink: hidden run', Math.abs(sk.runs[2].p! - hp[ans]) < 1e-6)
  check('sink: norms at every boundary', sk.normFirst.length === nLayer + 1 && sk.normOthers.every(Number.isFinite))
  const same = await sinkStudy(w, { tokens: [3, ...toks], answer: ans, bos: 3 }, ctl)
  check('sink: no prepend when the prompt already starts with it', same.runs[1].p === null)
}

await suite('GPT-2 shape', gpt2())
await suite('Llama shape (grouped-query attention)', llama())
console.log(failures ? `\n${failures} failed` : '\nall passed')
if (failures) process.exit(1)
