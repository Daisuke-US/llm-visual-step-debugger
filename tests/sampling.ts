// Sampling and tokenization studies of the Experiment page, on small random-weight models of both architectures.
// Run: npm run test:sampling
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { Weights, type Tensor } from '../src/engine/weights'
import { softmaxInPlace } from '../src/engine/model'
import { generate } from '../src/engine/compare'
import { Ablation } from '../src/engine/ablation'
import { atTemperature, buildTree, distinct2, groupOutputs, sampleAll } from '../src/engine/sampling'
import { byteMap, runSplit, runVariants, unusualTokens, variantLines } from '../src/engine/tokenization'
import { decode, encode, GPT2_TOKENIZER, setTokenizer, showToken, tokenizerFromJson } from '../src/engine/tokenizer'
import { en } from '../src/ui/i18n/en'
import { reportRows, toCsv } from '../src/ui/expExport'
import { sampleReport, tokensReport } from '../src/ui/sampExport'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}

let seed = 31
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 520
const NL = 2

function gpt2(): Weights {
  const d = 64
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

const ctl = { cancelled: false }
const prompt = [11, 42, 7, 300, 5]

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const columns = [
    { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1 },
    { temperature: 1.2, topK: 0, topP: 0.9, repetitionPenalty: 1.3 },
    { temperature: 2, topK: 5, topP: 1, repetitionPenalty: 1 },
  ]
  const s = { prompt, columns, runs: 8, length: 6 }
  const r = await sampleAll(w, s, ctl)
  check('one result per column', r.columns.length === 3)

  // every run is exactly what the Debugger's generation code writes with that setting and seed
  let same = true
  for (const c of r.columns) for (const run of c.runs.slice(0, 4)) {
    const g = await generate(w, prompt, { ...c.col, maxNewTokens: s.length, seed: run.seed }, Ablation.none, ctl)
    if (g.ids.join() !== run.ids.join()) same = false
  }
  check('runs match a full generation with the same setting and seed', same)

  const greedy = r.columns[0]
  check('greedy column: every run is the same text', greedy.groups.length === 1 && greedy.groups[0].count === s.runs)
  check('greedy column: seeds 1 … runs', greedy.runs.map(x => x.seed).join() === Array.from({ length: s.runs }, (_, i) => i + 1).join())

  const hot = r.columns[2]
  const drawn = [...hot.firstCounts.values()].reduce((a, b) => a + b, 0)
  check('first-token counts add up to the runs', drawn === s.runs)
  const kept = new Set(hot.first.ids.slice(0, hot.first.kept))
  check('top-k: only kept tokens are drawn first', [...hot.firstCounts.keys()].every(id => kept.has(id)), `kept ${hot.first.kept}`)
  check('top-k 5 keeps 5', hot.first.kept === 5)
  const sumP = hot.first.probs.reduce((a, b) => a + b, 0)
  check('first distribution sums to 1', Math.abs(sumP - 1) < 1e-5, sumP.toFixed(6))
  check('hot column has more than one text', hot.groups.length > 1, `${hot.groups.length}`)
  check('tree root counts every run', hot.tree.count === s.runs && hot.tree.children.reduce((a, c) => a + c.count, 0) === s.runs)
  check('groups count every run', hot.groups.reduce((a, g) => a + g.count, 0) === s.runs)

  // CSV report: every run is a row of the runs table
  const ctx = { w: en.csv, tabs: en.exp.tabs, tok: { decode, show: showToken }, model: 'test', at: new Date(2026, 11, 12), ablationText: () => '' }
  const rep = sampleReport(r, ctx)
  check('sampling CSV: one row per run', rep.tables[0].rows.length === 3 * s.runs)
  check('sampling CSV: drawn counts add up per setting', rep.tables[1].rows.filter(x => x[0] === 'C').reduce((a, x) => a + (x[7] as number), 0) === s.runs)
  check('sampling CSV renders', toCsv(reportRows(rep, en.csv, en.exp.tabs.sample)).includes(en.csv.tSampRuns))

  // the logits kept for the slider are the prompt's
  const p1 = atTemperature(r.logits, 1, [0, 1, 2])
  const sm = Float32Array.from(r.logits)
  softmaxInPlace(sm)
  check('slider at temperature 1 = softmax', Math.abs(p1.probs[0] - sm[0]) < 1e-6 && Math.abs(p1.probs[2] - sm[2]) < 1e-6)
  const ids = Array.from(r.logits.keys()).sort((a, b) => r.logits[b] - r.logits[a]).slice(0, 4)
  const p0 = atTemperature(r.logits, 0, ids)
  check('slider at temperature 0 = all on the top token', p0.probs[0] === 1 && p0.rest === 0)
  const ph = atTemperature(r.logits, 1.8, ids), pl = atTemperature(r.logits, 0.3, ids)
  check('lower temperature gives the top token more', pl.probs[0] > p1.probs[ids.indexOf(0)] || pl.probs[0] > ph.probs[0])
  check('probabilities + rest = 1', Math.abs(ph.probs.reduce((a, b) => a + b, 0) + ph.rest - 1) < 1e-5)

  // a column with the same settings reuses the runs
  const twin = await sampleAll(w, { ...s, columns: [columns[1], columns[1]] }, ctl)
  check('identical columns give identical runs', twin.columns[0].runs.map(x => x.ids.join()).join('|') === twin.columns[1].runs.map(x => x.ids.join()).join('|'))

  // tokenization runs (tiny tokenizer: ids fit the random model's vocabulary)
  const v = await runVariants(w, ['ab cd', 'ab  cd', 'AB CD'], 'x', ctl)
  check('one row per line', v.rows.length === 3)
  check('each row has 5 top tokens and an answer probability', v.rows.every(x => x.top.length === 5 && x.pAnswer !== null && x.pAnswer >= 0 && x.pAnswer <= 1))
  const same0 = await runSplit(w, { text: 'ab cd', mode: 'mine', part: '', answerText: '' }, ctl)
  check('no | marks: unusual = usual and KL 0', same0.unusual.join() === same0.usual.join() && same0.kl < 1e-9)
  const ch = await runSplit(w, { text: 'hello world', mode: 'char', part: 'world', answerText: '' }, ctl)
  check('character cut spells the same text', decode(ch.unusual) === decode(ch.usual))
  check('character cut makes more tokens', ch.unusual.length > ch.usual.length, `${ch.usual.length} → ${ch.unusual.length}`)
  const trep = tokensReport(v, ch, ctx)!
  check('tokenization CSV: one row per line and per byte', trep.tables[0].rows.length === 3 && trep.tables[1].rows.length === v.rows.reduce((a, x) => a + new TextEncoder().encode(x.text).length, 0))
  check('tokenization CSV without results is null', tokensReport(null, null, ctx) === null)
  check('only the part is marked as cut', ch.cut.filter(Boolean).length === [...' world'.trim()].length)
}

async function main() {
  // pure helpers
  check('distinct-2 of repeated pairs', distinct2([[1, 2, 1, 2], [1, 2]]) === 2 / 4)
  check('distinct-2 of nothing', distinct2([[1], []]) === null)
  const runs = [{ seed: 1, ids: [1, 2], finish: 'limit' as const }, { seed: 2, ids: [1, 3], finish: 'limit' as const }, { seed: 3, ids: [1, 2], finish: 'limit' as const }]
  const g = groupOutputs(runs)
  check('groups: most frequent first, with their seeds', g.length === 2 && g[0].count === 2 && g[0].seeds.join() === '1,3')
  const tree = buildTree(runs)
  check('tree: one first token, two branches', tree.children.length === 1 && tree.children[0].count === 3 && tree.children[0].children.length === 2 && tree.children[0].children[0].id === 2)
  check('variant lines keep spaces, drop empty lines', variantLines('a \n\n b\r\n').join('|') === 'a | b')

  // GPT-2 tokenizer: bytes of tokens
  setTokenizer(GPT2_TOKENIZER)
  const jp = byteMap(encode('東京は'))
  check('東京は is 3 characters, 9 bytes', jp.chars.length === 3 && jp.cells.length === 9)
  check('some tokens hold part of a character', jp.tokens.some(t => t.partial))
  const en = byteMap(encode('Hello world'))
  check('ASCII: no partial tokens', en.tokens.every(t => !t.partial) && en.cells.length === 11)
  const byteCut = unusualTokens({ text: 'Paris is', mode: 'byte', part: 'Paris', answerText: '' })
  check('byte cut: one token per byte of the part', byteCut.cut.filter(Boolean).length === 5 && decode(byteCut.ids) === 'Paris is')
  const jpBytes = unusualTokens({ text: '東京', mode: 'byte', part: '', answerText: '' })
  check('byte cut of 東京: 6 tokens that spell it', jpBytes.ids.length === 6 && decode(jpBytes.ids) === '東京')
  const mine = unusualTokens({ text: 'The Eif|fel', mode: 'mine', part: '', answerText: '' })
  check('my cuts: the usual tokens are those of the text without |', mine.usual.join() === encode('The Eiffel').join() && decode(mine.ids) === 'The Eiffel')

  const tiny = tokenizerFromJson('tiny', readFileSync(join(import.meta.dirname, 'data/tiny-tokenizer.json'), 'utf8'))
  setTokenizer(tiny)
  const tm = byteMap(encode('héllo'))
  check('tiny tokenizer: bytes of héllo', tm.cells.length === 6 && tm.chars.length === 5)
  await suite('GPT-2 shape', gpt2())
  await suite('Llama shape', llama())
  console.log(failures ? `\n${failures} check(s) failed` : '\nall sampling checks passed')
  if (failures) process.exit(1)
}
void main()
