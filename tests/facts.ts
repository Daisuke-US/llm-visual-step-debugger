// Factual recall (causal tracing) and position on small random-weight models of both architectures.
// Run: npm run test:facts
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, softmaxInPlace } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { traceFacts, noiseFor, embeddingSigma, windowOf, restored, findSpan, type TraceSettings } from '../src/engine/facts'
import { attribute } from '../src/engine/attribution'
import { decode, showToken } from '../src/engine/tokenizer'
import { en } from '../src/ui/i18n/en'
import { ja } from '../src/ui/i18n/ja'
import { reportRows, toCsv, type Ctx } from '../src/ui/expExport'
import { factReport, posReport } from '../src/ui/factPosExport'
import { wordAtPositions, wordOrder, wordPrompt, cleanPositions, wpeShape, positionAngles, ropePairs } from '../src/engine/position'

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

const pAns = (m: { lastLogits: Float32Array | null }, a: number) => { const p = Float32Array.from(m.lastLogits!); softmaxInPlace(p); return p[a] }

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nLayer, nEmbd: d } = w.config
  const close = (a: number, b: number, tol = 2e-5) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b))

  // ---- causal tracing ----
  const s: TraceSettings = { tokens: prompt, subject: [1, 3], answer: null, samples: 2, window: 3, noise: 3, seed: 1 }
  const r = await traceFacts(w, s, ['resid', 'mlp', 'attn'], ctl)
  const clean = await fresh(w, prompt)
  check('trace: clean probability = a plain run', close(r.pClean, pAns(clean, r.answer)))
  check('trace: every cell filled', (['resid', 'mlp', 'attn'] as const).every(k => r.grid[k]!.every(row => row.every(v => v !== null))))
  check('trace: runs = 3 kinds × tokens from the subject on × blocks × samples', r.runs === 3 * (prompt.length - s.subject[0]) * nLayer * s.samples, String(r.runs))
  // restoring the last token after the last block gives the clean output back
  check('trace: last token after the last block restores everything', close(r.grid.resid![prompt.length - 1][nLayer - 1]!, r.pClean), `${r.grid.resid![prompt.length - 1][nLayer - 1]} vs ${r.pClean}`)
  check('trace: share there is 1', close(restored(r, r.grid.resid![prompt.length - 1][nLayer - 1]!), 1, 1e-3))
  // before the subject nothing is noised: restoring there changes nothing
  check('trace: a token before the subject restores nothing', r.grid.resid![0].every(v => close(v!, r.pCorrupt)) && r.grid.mlp![0].every(v => close(v!, r.pCorrupt)))
  // the corrupted probability: mean over samples of a plain noised run
  let pc = 0
  for (let k = 0; k < s.samples; k++) { const m = createModel(w); m.embedNoise = noiseFor(s, k, d, embeddingSigma(w)); const g = m.forward(prompt, 0, greedy, mulberry32(0)); for (let x = g.next(); !x.done; x = g.next()) { /* run */ } ; pc += pAns(m, r.answer) / s.samples }
  check('trace: corrupted probability = mean of plain noised runs', close(pc, r.pCorrupt))
  check('trace: the noise changes the answer', Math.abs(r.pClean - r.pCorrupt) > 1e-6, `${r.pClean} ${r.pCorrupt}`)
  // a fast cell (copied blocks and positions) = the same restore computed from scratch
  for (const [kind, pos, l] of [['mlp', 2, 1], ['attn', 4, 0], ['resid', 2, 1], ['mlp', 6, nLayer - 1]] as const) {
    const [lo, hi] = kind === 'resid' ? [l, l] : windowOf(l, s.window, nLayer)
    let sum = 0
    for (let k = 0; k < s.samples; k++) {
      const m = createModel(w)
      m.embedNoise = noiseFor(s, k, d, embeddingSigma(w))
      m.patch = { site: kind === 'resid' ? { kind, layer: l + 1, pos } : { kind, layer: lo, pos }, src: clean, upTo: hi }
      const g = m.forward(prompt, 0, greedy, mulberry32(0))
      for (let x = g.next(); !x.done; x = g.next()) { /* run */ }
      sum += pAns(m, r.answer)
    }
    check(`trace: ${kind} at #${pos} block ${l} (window ${lo}…${hi}) = computed from scratch`, close(r.grid[kind]![pos][l]!, sum / s.samples), `${r.grid[kind]![pos][l]} vs ${sum / s.samples}`)
  }
  // zero noise: nothing to restore
  const z = await traceFacts(w, { ...s, noise: 0 }, ['mlp'], ctl)
  check('trace: without noise the corrupted run is the clean run', close(z.pClean, z.pCorrupt))
  check('trace: without noise the share is undefined', Number.isNaN(restored(z, z.grid.mlp![3][0]!)))
  // adding a kind later keeps the others
  const r1 = await traceFacts(w, s, ['mlp'], ctl)
  const r2 = await traceFacts(w, s, ['attn'], ctl, r1)
  check('trace: a kind added later keeps the kinds run before', r2.grid.mlp === r1.grid.mlp && r2.grid.attn !== null && r2.grid.resid === null)
  check('trace: window edges', windowOf(0, 3, nLayer).join() === `0,1` && windowOf(nLayer - 1, 3, nLayer).join() === `${nLayer - 2},${nLayer - 1}` && windowOf(1, 1, nLayer).join() === '1,1')

  // ---- position ----
  const wp = await wordAtPositions(w, { word: [42], filler: [5, 9, 120], positions: [2, 5, 9] }, ctl)
  check('position: the word is the last token of each prompt', wp.prompts.every((p, i) => p.length === wp.settings.positions[i] + 1 && p[p.length - 1] === 42))
  check('position: the first position compared with itself is 1 everywhere', wp.cos[0].every(v => close(v, 1, 1e-5)))
  if (w.config.arch === 'gpt2') check('position (GPT-2): the embedding differs by position (position embedding)', wp.cos[1][0] < 0.9999, wp.cos[1][0].toFixed(5))
  else check('position (Llama): the embedding is the same at every position (RoPE is inside attention)', wp.cos.every(r => close(r[0], 1, 1e-5)))
  check('position: later blocks differ', wp.cos[2].slice(1).some(v => v < 0.9999))
  check('position: prompt repeats the filler', wordPrompt({ word: [1], filler: [7, 8] }, 5).join() === '7,8,7,8,7,1')
  check('position: positions cleaned', cleanPositions([8, 2, 2, -1, 200, 3.7], 1, 64).join() === '2,3,8')
  const wo = await wordOrder(w, { a: prompt, b: [...prompt].reverse() }, ctl)
  check('order: same tokens detected', wo.sameTokens)
  check('order: one value per block boundary', wo.cos.length === nLayer + 1)
  const same = await wordOrder(w, { a: prompt, b: prompt }, ctl)
  check('order: a prompt compared with itself is 1 everywhere', same.cos.every(v => close(v, 1, 1e-5)) && same.topA[0].id === same.topB[0].id)
  // CSV reports (the four blocks of the export, in two languages)
  for (const [lang, t] of [['en', en], ['ja', ja]] as const) {
    const c: Ctx = { w: t.csv, tabs: t.exp.tabs, tok: { decode, show: showToken }, model: 'test', at: new Date(2026, 11, 12, 9, 0, 0), ablationText: () => '' }
    const attr = await attribute(w, { tokens: prompt, answer: r.answer, other: null }, ctl)
    const fr = factReport(r, attr, c, t.fact.csv, t.fact.kinds, nLayer)
    const cells = prompt.length * nLayer * 3
    check(`fact CSV (${lang}): one row per cell of every map`, fr.tables[0].rows.length === cells, `${fr.tables[0].rows.length} vs ${cells}`)
    check(`fact CSV (${lang}): direct share per block`, fr.tables[1].rows.length === nLayer)
    check(`fact CSV (${lang}): a best place per map`, fr.output.filter(([k]) => k.startsWith(t.fact.csv.bestOf(''))).length === 0 && fr.output.length === 4 + 3)
    const rows = reportRows(fr, t.csv, t.exp.tabs.fact)
    check(`fact CSV (${lang}): writes`, toCsv(rows).startsWith('\ufeff') && rows.some(x => x[0] === `${t.csv.block4}: ${t.fact.csv.tTrace}`))
    const pr = posReport(wp, wo, c, t.pos.csv)!
    check(`position CSV (${lang}): a row per position and block boundary`, pr.tables[0].rows.length === wp.settings.positions.length * (nLayer + 1))
    check(`position CSV (${lang}): order tables`, pr.tables[2].rows.length === nLayer + 1 && pr.tables[3].rows.length === 5)
    check(`position CSV (${lang}): either half alone`, posReport(wp, null, c, t.pos.csv)!.tables.length === 2 && posReport(null, wo, c, t.pos.csv)!.tables.length === 2 && posReport(null, null, c, t.pos.csv) === null)
  }
  if (w.config.arch === 'gpt2') {
    const sh = wpeShape(w)!
    check('wpe: one point per position', sh.xyz.length === w.get('wpe.weight').shape[0])
    check('wpe: explained shares add up to at most 1', sh.explained.reduce((a, b) => a + b, 0) <= 1 + 1e-4 && sh.explained.every(x => x > 0))
  } else {
    check('wpe: none in Llama', wpeShape(w) === null)
    const pa = positionAngles(w, ropePairs(w.config.headDim), 10)
    check('rope: pair 0 turns by one radian per token', close(pa[0].angles[1], 1) && close(pa[0].period, 2 * Math.PI))
    check('rope: later pairs turn more slowly', pa[1].period > pa[0].period && pa[2].period > pa[1].period)
  }
}

// subject search in decoded tokens
{
  const words = ['The', ' Eiff', 'el', ' Tower', ' is']
  const dec = (ids: number[]) => ids.map(i => words[i]).join('')
  check('span: Eiffel Tower = tokens 1…3', findSpan([0, 1, 2, 3, 4], 'Eiffel Tower', dec)?.join() === '1,4')
  check('span: Tower = token 3', findSpan([0, 1, 2, 3, 4], ' Tower', dec)?.join() === '3,4')
  check('span: missing text', findSpan([0, 1, 2, 3, 4], 'Paris', dec) === null)
}

await suite('GPT-2 shape (3 blocks)', gpt2())
await suite('Llama shape (3 blocks, GQA)', llama())

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1) }
console.log('\nall fact and position checks passed')
