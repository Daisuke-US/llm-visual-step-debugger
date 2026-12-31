// CSV export of the Experiment page: every tab's report on a small random-weight GPT-2, the four blocks, the cell
// escaping, the per-row counts of the internals tables, and the experiment log. Run: npm run test:export
import { Weights, type Tensor } from '../src/engine/weights'
import { Ablation } from '../src/engine/ablation'
import { compare, distsOf, rankOf } from '../src/engine/compare'
import { computeLabel, conditionsText } from '../src/ui/conditions'
import { rankIn, pctTrack } from '../src/ui/track'
import { steeringVector, steerSweep, steerScores } from '../src/engine/steering'
import { patchAll } from '../src/engine/patching'
import { attribute } from '../src/engine/attribution'
import { inductionTest } from '../src/engine/induction'
import { occludeAll } from '../src/engine/occlusion'
import { trajectories } from '../src/engine/trajectory'
import { knockoutAll } from '../src/engine/headKnockout'
import { sinkStudy } from '../src/engine/attnSink'
import { findDirections, testSentence } from '../src/engine/direction'
import { decode, showToken } from '../src/engine/tokenizer'
import { en } from '../src/ui/i18n/en'
import { ja } from '../src/ui/i18n/ja'
import {
  attrReport, dirReport, fileName, inductReport, koReport, sinkReport, logHeader, logRow, num, occlReport, offReport, patchReport, reportRows, stamp, steerReport, toCsv, toTsv, trajReport,
  type Ctx, type Report,
} from '../src/ui/expExport'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}

let seed = 31
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400, NL = 3, d = 64
const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
for (let l = 0; l < NL; l++) {
  t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
    T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
    T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
}
const w = new Weights(t)
const { nLayer, nHead } = w.config
const ctl = { cancelled: false }
const prompt = [11, 42, 7, 300, 5, 9]
const gen = { temperature: 0, topK: 0, topP: 1, maxNewTokens: 4, seed: 3 }
const at = new Date(2026, 11, 11, 15, 4, 5)
const ctx = (dict = en): Ctx => ({ w: dict.csv, tabs: dict.exp.tabs, tok: { decode, show: showToken }, model: 'GPT-2 small', at, ablationText: () => 'heads off' })

/** CSV text back to rows (quotes, doubled quotes and newlines inside quotes). */
function parseCsv(s: string): string[][] {
  const rows: string[][] = []
  let row: string[] = [], cell = '', q = false
  for (let i = 0; i < s.length; i++) {
    const c = s[i]
    if (q) {
      if (c === '"' && s[i + 1] === '"') { cell += '"'; i++ } else if (c === '"') q = false; else cell += c
    } else if (c === '"') q = true
    else if (c === ',') { row.push(cell); cell = '' }
    else if (c === '\r' && s[i + 1] === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; i++ }
    else cell += c
  }
  return rows
}

/** The four blocks are there, in order, and each internals table has its header and the expected number of rows. */
function checkReport(name: string, r: Report, tableRows: number[]) {
  const rows = reportRows(r, en.csv, en.exp.tabs[r.tab])
  const csv = toCsv(rows)
  check(`${name}: starts with a byte order mark`, csv.charCodeAt(0) === 0xfeff)
  const back = parseCsv(csv.slice(1))
  check(`${name}: CSV reads back to the same rows`, back.length === rows.length && back.every((row, i) => row.length === Math.max(1, rows[i].length)))
  const firsts = back.map(r => r[0])
  const pos = [en.csv.block1, en.csv.block2, en.csv.block3].map(b => firsts.indexOf(b))
  check(`${name}: blocks 1-3 in order`, pos.every((p, i) => p >= 0 && (i === 0 || p > pos[i - 1])), pos.join())
  check(`${name}: date, model and experiment in block 1`, back[pos[0] + 2][1] === '2026-12-11 15:04:05' && back[pos[0] + 3][1] === 'GPT-2 small' && back[pos[0] + 4][1] === en.exp.tabs[r.tab])
  check(`${name}: change summary in block 2`, back[pos[1] + 2][0] === en.csv.summary && back[pos[1] + 2][1] === r.change)
  check(`${name}: ${r.tables.length} internals table(s)`, r.tables.length === tableRows.length)
  r.tables.forEach((tb, i) => {
    const start = firsts.indexOf(`${en.csv.block4}: ${tb.title}`)
    check(`${name}: table "${tb.title}" has ${tableRows[i]} rows`, start > pos[2] && tb.rows.length === tableRows[i], String(tb.rows.length))
    check(`${name}: table "${tb.title}" rows match its header`, tb.rows.every(x => x.length === tb.columns.length))
    check(`${name}: table "${tb.title}" has numbers as numbers`, tb.rows.some(x => x.some(c => typeof c === 'number')))
  })
  const lr = logRow(r, en.exp.tabs[r.tab])
  check(`${name}: log row matches the log header`, lr.length === logHeader(en.csv).length && lr[0] === '2026-12-11 15:04:05' && lr[2] === en.exp.tabs[r.tab])
}

// ---------- formatting ----------
check('num: 6 significant digits', num(0.123456789) === 0.123457 && num(1234567.8) === 1234570 && num(NaN) === null && num(Infinity) === null)
check('stamp: local time', stamp(at) === '2026-12-11 15:04:05')
check('file name', fileName('attr', 'GPT-2 small', at) === 'lsd_attr_GPT-2-small_20261211-150405.csv', fileName('attr', 'GPT-2 small', at))
{
  const rows = [['a,b', 'say "hi"', 'two\nlines', '=SUM(A1)', '-1', '+x', '@x', ' Mary', 0.5, null, -2]]
  const csv = toCsv(rows)
  check('CSV: commas, quotes and newlines are quoted', csv.includes('"a,b"') && csv.includes('"say ""hi"""') && csv.includes('"two\nlines"'))
  check('CSV: text that looks like a formula gets an apostrophe', csv.includes(",'=SUM(A1),'-1,'+x,'@x,"))
  check('CSV: leading spaces kept, numbers and empty cells as they are', csv.includes(', Mary,0.5,,-2\r\n'))
  const tsv = toTsv(rows)
  check('TSV: tab separated, same escaping', tsv.startsWith('a,b\t"say ""hi"""\t"two\nlines"\t\'=SUM(A1)') && !tsv.startsWith('﻿'))
}

// ---------- one report per tab ----------
async function main() {
  const ab = Ablation.of({ heads: [[1, 0], [2, 1, 0.5]], mlp: [0] })
  const cr = await compare(w, prompt, gen, ab, ctl)
  const off = offReport(cr, ctx())
  checkReport('off', off, [cr.scores.length])
  check('off: every changed part listed with its factor', off.changeItems.length === 3 && off.changeItems.some(([k, v]) => k === en.csv.headName(2, 1) && v === '×0.5') && off.changeItems.some(([k, v]) => k === en.csv.mlpName(0) && v === '×0'))
  check('off: both outputs are the decoded texts', off.base === decode(cr.base.ids) && off.changed === decode(cr.abl.ids))

  const vec = await steeringVector(w, 1, [17, 18], [19], ctl, 399, 220)
  const sw = await steerSweep(w, prompt, gen, vec, [-2, 0, 2], ctl)
  const sc = new Map([[2, await steerScores(w, prompt, sw.runs[1], vec, 2, ctl)]])
  const st = steerReport(sw, { a: 'Love', b: 'Hate' }, sc, ctx())
  const genRows = sw.runs.reduce((a, r) => a + r.ids.length, 0)
  checkReport('steer', st, [genRows, sc.get(2)!.length, vec.up.length + vec.down.length])
  check('steer: one output per strength', st.output.length === 3 && st.changed === decode(sw.runs[2].ids))

  // CR010: full distributions are kept beside the scores, and the tracked rank matches the score's rank
  const dd = distsOf(cr.scores)
  check('track: full distributions kept for both runs', !!dd && dd.base.length === cr.scores.length && dd.other.length === cr.scores.length && dd.other[0].length === w.config.nVocab)
  check('track: rank of the target in the changed run = rankAbl', !!dd && cr.scores.every((s, i) => rankIn(dd.other[i], s.target) === s.rankAbl && rankOf(dd.base[i], s.target) === s.rankBase))
  check('track: steering scores keep their distributions too', !!distsOf(sc.get(2)!))
  check('track: tiny probabilities show as <0.01%, not 0', pctTrack(0.00004) === '<0.01%' && pctTrack(0) === '0%' && pctTrack(0.4749) === '47.5%' && pctTrack(0.0123) === '1.23%')
  check('track: exports stay as they were (no arrays in the scores)', !Object.values(cr.scores[0]).some(v => v instanceof Float32Array))

  // CR009: conditions text, English keys, prompt left out on request
  const info = { heading: '実験条件', app: { version: '1.1.0', branch: 'main', commit: 'abc1234', date: '2027-01-20' }, model: 'GPT-2 small', format: null, compute: 'CPU', deviceSetting: null,
    experiment: en.exp.tabs.steer, tab: 'steer', fromResult: true, includeInput: true } as const
  const keys = { tokens: en.csv.tokens, tokenIds: en.csv.tokenIds, tokenCount: en.csv.tokenCount }
  const condA = conditionsText({ ...info }, st, [], keys)
  check('conditions: heading in the UI language, English keys', condA.startsWith('# 実験条件\n') && condA.includes('\nmodel: GPT-2 small\n') && condA.includes('\ncommit: abc1234 (main)\n') && condA.includes(`\n${en.csv.textA}: Love\n`))
  check('conditions: block and strengths of the steering run', condA.includes(`\n${en.csv.block}: 1\n`) && condA.includes(`\n${en.csv.strengths}: -2, 0, 2\n`))
  check('conditions: prompt text included by default', condA.includes(`\n${en.csv.prompt}: `) && condA.includes(`: ${en.csv.tokenIds}: `))
  const condB = conditionsText({ ...info, includeInput: false }, st, [], keys)
  check('conditions: without input, prompt text and tokens left out, count kept', !condB.includes(`\n${en.csv.prompt}: ${decode(prompt)}`) && !condB.includes(`: ${en.csv.tokenIds}: `) && condB.includes(`${en.csv.tokenCount}: ${prompt.length}`))
  check('conditions: compute says where the result ran', computeLabel('gpu') === 'GPU' && computeLabel('fallback') === 'CPU (the GPU failed)' && computeLabel('cpu') === 'CPU' && computeLabel(undefined) === 'CPU')
  const condC = conditionsText({ ...info, fromResult: false }, null, [[en.csv.temperature, 0.7]], keys)
  check('conditions: no result says so and lists the settings now', condC.includes('conditions_of: current settings (no result yet)') && condC.includes(`${en.csv.temperature}: 0.7`))

  const clean = [11, 42, 7, 300, 5, 9], corrupt = [11, 43, 7, 300, 5, 9]
  const pr = await patchAll(w, { clean, corrupt, cleanAnswer: 7, corruptAnswer: 9, direction: 'restore', resid: true, heads: true, parts: true, lastOnly: false }, ctl)
  const cells = pr.resid.flat().filter(Boolean).length + pr.heads.flat().filter(Boolean).length + pr.attn.filter(Boolean).length + pr.mlp.filter(Boolean).length
  const pa = patchReport(pr, ctx())
  checkReport('patch', pa, [cells])
  check('patch: both prompts in the input', pa.input.some(([k]) => k === en.csv.clean) && pa.input.some(([k]) => k === en.csv.corrupt))

  const ar = await attribute(w, { tokens: prompt, answer: 17, other: 23 }, ctl)
  const att = attrReport(ar, ctx())
  checkReport('attr', att, [1 + nLayer * (nHead + 2) + 3])
  const parts = att.tables[0].rows
  const sum = parts.slice(0, -2).reduce((a, x) => a + (x[3] as number), 0)
  check('attr: the parts in the table add up to the actual value', Math.abs(sum - ar.actual) < 1e-3 * Math.max(1, Math.abs(ar.actual)), `${sum} vs ${ar.actual}`)

  const ind = await inductionTest(w, { length: 6, seed: 2 }, 0, ctl)
  const indOff = await inductionTest(w, { length: 6, seed: 2 }, 0, ctl, Ablation.of({ heads: [[1, 1]] }))
  const ir = inductReport(ind, { r: indOff, head: { layer: 1, head: 1 } }, ctx())
  checkReport('induct', ir, [nLayer * nHead, ind.loss.length])
  check('induct: loss with the head off filled in', ir.tables[1].rows.every(x => typeof x[5] === 'number') && ir.change.includes(en.csv.headName(1, 1)))
  check("induct: copies numbered 1 and 2, positions follow the input", ir.tables[1].rows.every(x => x[1] === ind.tokens[x[0] as number]) && ir.tables[1].rows.filter(x => x[3] === 1).length === 5 && ir.tables[1].rows.filter(x => x[3] === 2).length === 6)
  const irNoOff = inductReport(ind, null, ctx())
  check('induct: without a second run the column is empty', irNoOff.tables[1].rows.every(x => x[5] === null) && irNoOff.change === en.csv.noChange)

  const oc = await occludeAll(w, { tokens: prompt, positions: [1, 2, 3], answer: null, mode: 'replace', filler: 220 }, ctl)
  const or = occlReport(oc, ctx())
  checkReport('occl', or, [3, 3 * (nLayer + 1) * prompt.length])
  const ocr = await occludeAll(w, { tokens: prompt, positions: [1, 2], answer: null, mode: 'remove', filler: 220 }, ctl)
  checkReport('occl remove', occlReport(ocr, ctx()), [2])

  const tr = await trajectories(w, { prompts: [prompt, [11, 43, 7]], which: 'last', normalized: true }, ctl)
  const trr = trajReport(tr, ctx())
  checkReport('traj', trr, [tr.points.length])
  check('traj: predictions of both prompts', trr.output.length === 2 && trr.base !== '' && trr.changed !== '')

  const ko = await knockoutAll(w, { tokens: prompt, answer: null, other: 9, mode: 'zero' }, ctl)
  const kor = koReport(ko, null, ctx())
  checkReport('headko', kor, [nLayer * nHead + 2 * nLayer])
  check('headko: largest drop named', kor.key !== '' && kor.output.some(([k, v]) => k === en.csv.biggestDrop && typeof v === 'string'))
  const koAttr = await attribute(w, { tokens: prompt, answer: ko.answer, other: ko.other }, ctl)
  const kor2 = reportRows(koReport(ko, koAttr, ctx()), en.csv, en.exp.tabs.headko)
  const hdr = kor2.findIndex(r => r[0] === en.csv.cKind)
  check('headko: direct share column filled after the attribution run', hdr > 0 && kor2[hdr + 1][9] !== null && kor2[hdr + 1][9] !== '')
  const sk = await sinkStudy(w, { tokens: prompt, answer: null, bos: 3 }, ctl)
  const skr = sinkReport(sk, ctx())
  checkReport('sink', skr, [nLayer * nHead, 3, nLayer + 1])

  const dr = await findDirections(w, { a: [[5, 6, 7], [8, 9], [10, 11, 12]], b: [[20, 21], [22, 23, 24], [25, 26]], pool: 'last' }, ctl, 1)
  const drr = dirReport(dr, null, { a: 'pos', b: 'neg' }, dr.best, ctx())
  checkReport('dir', drr, [nLayer + 1, 6 * (nLayer + 1)])
  check('dir: clearest boundary named', drr.key !== '' && drr.output.some(([k, v]) => k === en.csv.dirBest && typeof v === 'string'))
  const dt = await testSentence(w, dr, [5, 6, 30], ctl, 1)
  const drt = dirReport(dr, dt, { a: 'pos', b: 'neg' }, dr.best, ctx())
  checkReport('dir + new sentence', drt, [nLayer + 1, 6 * (nLayer + 1), nLayer + 1])

  // the same report in Japanese: block titles and columns follow the dictionary
  const jr = reportRows(offReport(cr, ctx(ja)), ja.csv, ja.exp.tabs.off)
  check('ja: block titles and columns in Japanese', jr.some(r => r[0] === '[1] 入力') && jr.some(r => r[0] === ja.csv.cStep))

  console.log(failures ? `\n${failures} check(s) failed` : '\nall export checks passed')
  if (failures) process.exit(1)
}
void main()
