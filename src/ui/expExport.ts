// Experiment results as text for spreadsheets (Excel, LibreOffice, Google Sheets).
//
// A report holds one run of one Experiment tab in four blocks: the input, what was changed for the experiment,
// what the model produced, and the internals measured on the way (long tables: one value per row, so they can be
// filtered or turned into a pivot table). It is written as CSV (UTF-8 with a byte order mark, so Excel reads
// non-ASCII text correctly) or as tab-separated text for pasting. The experiment log keeps one short row per run.
import type { Dict } from './i18n'
import type { ExpTab } from './experiment'
import type { GenSettings } from '../engine/session'
import type { CompareResult, PosScore } from '../engine/compare'
import type { SteerResult } from '../engine/steering'
import type { PatchCell, PatchResult } from '../engine/patching'
import type { AttribResult } from '../engine/attribution'
import type { InductionResult } from '../engine/induction'
import type { OccludeResult } from '../engine/occlusion'
import type { TrajResult } from '../engine/trajectory'
import type { PatchSite } from '../engine/model'
import type { KnockoutResult, KoCell } from '../engine/headKnockout'
import type { SinkResult } from '../engine/attnSink'
import type { DirResult, DirTest } from '../engine/direction'

export type Cell = string | number | null
export interface Table { title: string; columns: string[]; rows: Cell[][] }

export interface Report {
  tab: ExpTab
  at: Date
  model: string
  /** the prompt as text (for the log) */
  prompt: string
  /** block 1: prompts, tokens and settings (label, value) */
  input: [string, Cell][]
  /** block 2: what was changed for the experiment; `change` is the one-line summary */
  change: string
  changeItems: [string, Cell][]
  /** block 3: what the model produced; `base` / `changed` are the two outputs the log compares */
  output: [string, Cell][]
  base: string
  changed: string
  /** the main number of the run, as text, for the log */
  key: string
  /** block 4: the internals */
  tables: Table[]
}

export type LogRow = [string, string, string, string, string, string, string, string]

/** Token text tools; the UI passes the active tokenizer's (tests can pass their own). */
export interface Tok {
  decode: (ids: number[]) => string
  show: (id: number) => string
}

type W = Dict['csv']
type Tabs = Dict['exp']['tabs']

// ---------- formatting ----------

/** Numbers with 6 significant digits (no exponent for ordinary values); NaN and infinities become empty cells. */
export function num(v: number): number | null {
  if (!Number.isFinite(v)) return null
  return Number(v.toPrecision(6))
}

/** Local date and time, "2026-12-11 15:04:05" (Excel reads it as a date). */
export function stamp(d: Date): string {
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

/** File name: lsd_<tab>_<model>_<YYYYMMDD-HHMMSS>.csv */
export function fileName(kind: string, model: string, d: Date): string {
  const p = (n: number) => String(n).padStart(2, '0')
  const safe = model.replace(/[^A-Za-z0-9.-]+/g, '-')
  return `lsd_${kind}_${safe}_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.csv`
}

/**
 * A text cell made safe for spreadsheets: a text that starts with = + - @ (or a tab / carriage return) would be read
 * as a formula, so it gets a leading apostrophe. Numbers are written as they are.
 */
function textCell(s: string): string {
  return /^[=+\-@\t\r]/.test(s) ? "'" + s : s
}

function csvCell(c: Cell): string {
  if (c === null) return ''
  if (typeof c === 'number') return String(c)
  const s = textCell(c)
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s
}

function tsvCell(c: Cell): string {
  if (c === null) return ''
  if (typeof c === 'number') return String(c)
  const s = textCell(c)
  return /["\t\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s
}

/** Rows of a report in order: four titled blocks, a blank line between them. */
export function reportRows(r: Report, w: W, tabName: string): Cell[][] {
  const kv = (items: [string, Cell][]) => items.map(([k, v]) => [k, v] as Cell[])
  const rows: Cell[][] = []
  rows.push([w.block1], [w.item, w.value], [w.time, stamp(r.at)], [w.model, r.model], [w.experiment, tabName], ...kv(r.input), [])
  rows.push([w.block2], [w.item, w.value], [w.summary, r.change], ...kv(r.changeItems), [])
  rows.push([w.block3], [w.item, w.value], ...kv(r.output), [])
  r.tables.forEach((t, i) => {
    if (i > 0) rows.push([])
    rows.push([`${w.block4}: ${t.title}`], t.columns, ...t.rows)
  })
  return rows
}

export function toCsv(rows: Cell[][]): string {
  return '﻿' + rows.map(r => r.map(csvCell).join(',')).join('\r\n') + '\r\n'
}

export function toTsv(rows: Cell[][]): string {
  return rows.map(r => r.map(tsvCell).join('\t')).join('\r\n') + '\r\n'
}

export function logHeader(w: W): string[] {
  return [w.time, w.model, w.experiment, w.prompt, w.summary, w.outBase, w.outChanged, w.keyResult]
}

export function logRow(r: Report, tabName: string): LogRow {
  return [stamp(r.at), r.model, tabName, r.prompt, r.change, r.base, r.changed, r.key]
}

// ---------- shared pieces ----------

export function settingsItems(s: GenSettings, w: W): [string, Cell][] {
  return [
    [w.temperature, num(s.temperature)], [w.topK, s.topK || null], [w.topP, num(s.topP)], [w.seed, s.seed], [w.maxNew, s.maxNewTokens],
  ]
}

export function promptItems(label: string, ids: number[], tok: Tok, w: W): [string, Cell][] {
  return [[label, tok.decode(ids)], [`${label}: ${w.tokens}`, ids.map(tok.show).join(' | ')], [`${label}: ${w.tokenIds}`, ids.join(' ')], [`${label}: ${w.tokenCount}`, ids.length]]
}

const top1 = (top: { id: number; p: number }[], tok: Tok): Cell[] => (top[0] ? [tok.show(top[0].id), num(top[0].p)] : [null, null])
export const topText = (top: { id: number; p: number }[], tok: Tok) => top.slice(0, 3).map(x => `${tok.show(x.id)} ${(x.p * 100).toFixed(1)}%`).join(', ')

export function scoreRows(scores: PosScore[], tok: Tok, lead: Cell[] = []): Cell[][] {
  return scores.map((s, i) => [...lead, i + 1, s.target, tok.show(s.target), num(s.pBase), num(s.pAbl), num(s.pAbl - s.pBase), num(s.kl), ...top1(s.baseTop, tok), ...top1(s.ablTop, tok)])
}

// ---------- one builder per tab ----------

export interface Ctx { w: W; tabs: Tabs; tok: Tok; model: string; at: Date; ablationText: (full: boolean) => string }

export function offReport(r: CompareResult, c: Ctx): Report {
  const { w, tok } = c
  const j = r.ablation.toJSON()
  const items: [string, Cell][] = []
  for (const h of j.heads) items.push([w.headName(h[0], h[1]), '×' + (h[2] ?? 0)])
  for (const a of j.attn) { const [l, s] = typeof a === 'number' ? [a, 0] : a; items.push([w.attnName(l), '×' + s]) }
  for (const m of j.mlp) { const [l, s] = typeof m === 'number' ? [m, 0] : m; items.push([w.mlpName(l), '×' + s]) }
  const meanKL = r.scores.reduce((a, s) => a + s.kl, 0) / (r.scores.length || 1)
  const base = tok.decode(r.base.ids), changed = tok.decode(r.abl.ids)
  return {
    tab: 'off', at: c.at, model: c.model, prompt: tok.decode(r.prompt),
    input: [...promptItems(w.prompt, r.prompt, tok, w), ...settingsItems(r.settings, w)],
    change: c.ablationText(true),
    changeItems: items,
    output: [[w.outBase, base], [w.outChanged, changed], [w.firstDiff, r.divergeAt < 0 ? w.none : r.divergeAt + 1], [w.meanKL, num(meanKL)]],
    base, changed,
    key: `${w.meanKL} ${meanKL.toFixed(4)}`,
    tables: [{
      title: w.tPerToken,
      columns: [w.cStep, w.cTokenId, w.cToken, w.cPBase, w.cPChanged, w.cPDiff, w.cKL, w.cTopBase, w.cTopBaseP, w.cTopChanged, w.cTopChangedP],
      rows: scoreRows(r.scores, tok),
    }],
  }
}

export function steerReport(r: SteerResult, text: { a: string; b: string }, scores: Map<number, PosScore[]>, c: Ctx): Report {
  const { w, tok } = c
  const v = r.vec
  const base = r.runs.find(x => x.scale === 0)
  const strongest = r.runs.reduce((b, x) => (Math.abs(x.scale) > Math.abs(b.scale) || (Math.abs(x.scale) === Math.abs(b.scale) && x.scale > b.scale) ? x : b), r.runs[0])
  const gen: Cell[][] = []
  for (const run of r.runs) run.ids.forEach((id, i) => gen.push([num(run.scale), i + 1, id, tok.show(id), num(run.probs[i]?.[id] ?? NaN)]))
  const cmp: Cell[][] = []
  for (const [i, s] of [...scores.entries()].sort((a, b) => a[0] - b[0])) cmp.push(...scoreRows(s, tok, [num(r.runs[i].scale)]))
  const dir: Cell[][] = [...v.up.map(x => [w.up, x.id, tok.show(x.id), num(x.v)]), ...v.down.map(x => [w.down, x.id, tok.show(x.id), num(x.v)])]
  const bText = v.bPadded ? w.spaces : text.b
  const tables: Table[] = [
    { title: w.tSteerGen, columns: [w.cStrength, w.cStep, w.cTokenId, w.cToken, w.cP], rows: gen },
  ]
  if (cmp.length) tables.push({ title: w.tSteerCmp, columns: [w.cStrength, w.cStep, w.cTokenId, w.cToken, w.cPBase, w.cPChanged, w.cPDiff, w.cKL, w.cTopBase, w.cTopBaseP, w.cTopChanged, w.cTopChangedP], rows: cmp })
  tables.push({ title: w.tSteerDir, columns: [w.cDirection, w.cTokenId, w.cToken, w.cLogit], rows: dir })
  return {
    tab: 'steer', at: c.at, model: c.model, prompt: tok.decode(r.prompt),
    input: [...promptItems(w.prompt, r.prompt, tok, w), ...settingsItems(r.settings, w)],
    change: w.steerSummary(text.a, bText, v.layer, r.runs.map(x => x.scale).join(', ')),
    changeItems: [[w.textA, text.a], [w.textB, bText], [w.block, v.layer], [w.strengths, r.runs.map(x => x.scale).join(', ')], [w.vecNorm, num(v.norm)], [w.residNorm, num(v.residNorm)]],
    output: r.runs.map(x => [w.outStrength(x.scale), tok.decode(x.ids)] as [string, Cell]),
    base: base ? tok.decode(base.ids) : '', changed: tok.decode(strongest.ids),
    key: w.strengthKey(strongest.scale),
    tables,
  }
}

function siteCells(s: PatchSite, w: W, tokens: number[], tok: Tok): Cell[] {
  const pos = s.pos
  const kind = s.kind === 'resid' ? w.kResid : s.kind === 'head' ? w.kHead : s.kind === 'attn' ? w.kAttn : w.kMlp
  return [kind, s.layer, s.kind === 'head' ? s.head : null, pos === null ? w.allPos : pos, pos === null ? null : tok.show(tokens[pos])]
}

export function patchReport(r: PatchResult, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const restore = s.direction === 'restore'
  const into = restore ? s.corrupt : s.clean
  const cells: PatchCell[] = []
  r.resid.forEach(row => row.forEach(x => { if (x) cells.push(x) }))
  r.heads.forEach(row => row.forEach(x => { if (x) cells.push(x) }))
  r.attn.forEach(x => { if (x) cells.push(x) })
  r.mlp.forEach(x => { if (x) cells.push(x) })
  let best: PatchCell | null = null
  for (const x of cells) if (Number.isFinite(x.share) && (!best || x.share > best.share)) best = x
  const tried = [s.resid && w.kResid, s.heads && w.kHead, s.parts && `${w.kAttn}, ${w.kMlp}`].filter(Boolean).join(', ')
  const run = (name: string, x: PatchResult['clean']): [string, Cell][] => [[`${name}: ${w.cLD}`, num(x.ld)], [`${name}: ${w.cPClean}`, num(x.pClean)], [`${name}: ${w.cPCorrupt}`, num(x.pCorrupt)], [`${name}: ${w.top3}`, topText(x.top, tok)]]
  const bestText = best ? `${siteCells(best.site, w, into, tok).filter(x => x !== null && x !== '').join(' ')}` : ''
  return {
    tab: 'patch', at: c.at, model: c.model, prompt: `${tok.decode(s.clean)} / ${tok.decode(s.corrupt)}`,
    input: [...promptItems(w.clean, s.clean, tok, w), ...promptItems(w.corrupt, s.corrupt, tok, w), [w.ansClean, tok.show(r.answers.clean)], [w.ansCorrupt, tok.show(r.answers.corrupt)]],
    change: restore ? w.patchRestore : w.patchBreak,
    changeItems: [[w.direction, restore ? w.restore : w.break], [w.tried, tried], [w.lastOnly, s.lastOnly ? w.yes : w.no], [w.firstDiffPos, r.firstDiff], [w.runs, r.runs]],
    output: [...run(w.clean, r.clean), ...run(w.corrupt, r.corrupt), [w.bestPlace, bestText], [w.bestShare, best ? num(best.share) : null]],
    base: tok.show(r.clean.top[0]?.id ?? r.answers.clean), changed: tok.show(r.corrupt.top[0]?.id ?? r.answers.corrupt),
    key: best ? `${w.bestPlace}: ${bestText} (${w.cShare} ${best.share.toFixed(3)})` : '',
    tables: [{
      title: w.tPatch,
      columns: [w.cKind, w.cBlock, w.cHead, w.cPos, w.cToken, w.cLD, w.cShare, w.cPClean, w.cPCorrupt, w.cTop1, w.cTop1P],
      rows: cells.map(x => [...siteCells(x.site, w, into, tok), num(x.ld), num(x.share), num(x.pClean), num(x.pCorrupt), ...top1(x.top, tok)]),
    }],
  }
}

export function attrReport(r: AttribResult, c: Ctx): Report {
  const { w, tok } = c
  const rows: Cell[][] = [[w.kEmbed, null, null, num(r.embed)]]
  r.heads.forEach((row, l) => {
    row.forEach((v, h) => rows.push([w.kHead, l, h, num(v)]))
    rows.push([w.kAttnBias, l, null, num(r.attnBias[l])])
    rows.push([w.kMlp, l, null, num(r.mlp[l])])
  })
  rows.push([w.kNormBias, null, null, num(r.normBias)], [w.kTotal, null, null, num(r.total)], [w.kActual, null, null, num(r.actual)])
  let best = { name: '', v: -Infinity }
  r.heads.forEach((row, l) => row.forEach((v, h) => { if (v > best.v) best = { name: w.headName(l, h), v } }))
  r.mlp.forEach((v, l) => { if (v > best.v) best = { name: w.mlpName(l), v } })
  const ans = tok.show(r.answer)
  const what = r.other === null ? w.logitOf(ans) : w.logitDiff(ans, tok.show(r.other))
  const top = topText(r.top, tok)
  return {
    tab: 'attr', at: c.at, model: c.model, prompt: tok.decode(r.settings.tokens),
    input: [...promptItems(w.prompt, r.settings.tokens, tok, w), [w.answer, ans], [w.otherAnswer, r.other === null ? w.none : tok.show(r.other)]],
    change: w.noChange,
    changeItems: [[w.measured, what]],
    output: [[w.top3, top], [w.pAnswer, num(r.pAnswer)], ...(r.other === null ? [] : [[w.pOther, num(r.pOther)] as [string, Cell]]), [w.actual, num(r.actual)], [w.sumParts, num(r.total)]],
    base: tok.show(r.top[0]?.id ?? r.answer), changed: '',
    key: `${w.biggestPart}: ${best.name} (${best.v.toFixed(3)})`,
    tables: [{ title: w.tAttr(what), columns: [w.cKind, w.cBlock, w.cHead, w.cValue], rows }],
  }
}

export function inductReport(r: InductionResult, off: { r: InductionResult; head: { layer: number; head: number } } | null, c: Ctx): Report {
  const { w, tok } = c
  const n = r.settings.length
  const heads: Cell[][] = []
  let best = { l: 0, h: 0, v: -Infinity }
  r.induction.forEach((row, l) => row.forEach((v, h) => {
    heads.push([l, h, num(v), num(r.prevToken[l][h])])
    if (v > best.v) best = { l, h, v }
  }))
  const offLoss = off && off.r.tokens.join() === r.tokens.join() ? off.r.loss : null
  // loss[i] is the loss of predicting the token at position start + i + 1
  const pos: Cell[][] = r.loss.map((v, i) => {
    const p = r.start + i + 1
    const copy = p < r.start ? null : p < r.start + n ? 1 : 2
    return [p, r.tokens[p], tok.show(r.tokens[p]), copy, num(v), offLoss ? num(offLoss[i]) : null]
  })
  const outs: [string, Cell][] = [[w.meanFirst, num(r.meanFirst)], [w.meanSecond, num(r.meanSecond)]]
  if (off && offLoss) outs.push([`${w.meanFirst} (${w.headName(off.head.layer, off.head.head)} ×0)`, num(off.r.meanFirst)], [`${w.meanSecond} (${w.headName(off.head.layer, off.head.head)} ×0)`, num(off.r.meanSecond)])
  outs.push([w.bestHead, w.headName(best.l, best.h)], [w.bestScore, num(best.v)])
  return {
    tab: 'induct', at: c.at, model: c.model, prompt: w.randomSeq(n, r.settings.seed),
    input: [[w.seqLen, n], [w.seed, r.settings.seed], [`${w.tokens}`, r.tokens.map(tok.show).join(' | ')], [w.tokenIds, r.tokens.join(' ')]],
    change: off && offLoss ? w.headOff(w.headName(off.head.layer, off.head.head)) : w.noChange,
    changeItems: off && offLoss ? [[w.switchedOff, w.headName(off.head.layer, off.head.head)]] : [],
    output: outs,
    base: `${w.meanSecond} ${r.meanSecond.toFixed(3)}`, changed: off && offLoss ? `${w.meanSecond} ${off.r.meanSecond.toFixed(3)}` : '',
    key: `${w.bestHead}: ${w.headName(best.l, best.h)} (${best.v.toFixed(3)})`,
    tables: [
      { title: w.tInductHeads, columns: [w.cBlock, w.cHead, w.cInduction, w.cPrevToken], rows: heads },
      { title: w.tInductLoss, columns: [w.cPos, w.cTokenId, w.cToken, w.cCopy, w.cLoss, w.cLossOff], rows: pos },
    ],
  }
}

export function occlReport(r: OccludeResult, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const t = s.tokens
  const rows: Cell[][] = r.cells.map(x => [x.pos, t[x.pos], tok.show(t[x.pos]), num(x.p), num(x.p - r.p), num(x.logit), num(x.logit - r.logit), ...top1(x.top, tok)])
  const tables: Table[] = [{ title: w.tOccl, columns: [w.cPos, w.cTokenId, w.cToken, w.cPAnswer, w.cPDiff, w.cLogit, w.cLogitDiff, w.cTop1, w.cTop1P], rows }]
  const ch: Cell[][] = []
  for (const x of r.cells) if (x.change) x.change.forEach((row, l) => row.forEach((v, p) => ch.push([x.pos, tok.show(t[x.pos]), l === 0 ? w.embedRow : w.afterBlock(l - 1), p, tok.show(t[p]), num(v)])))
  if (ch.length) tables.push({ title: w.tOcclChange, columns: [w.cOccluded, w.cOccludedToken, w.cLayer, w.cPos, w.cToken, w.cChange], rows: ch })
  let worst = r.cells[0]
  for (const x of r.cells) if (x.p < worst.p) worst = x
  return {
    tab: 'occl', at: c.at, model: c.model, prompt: tok.decode(t),
    input: [...promptItems(w.prompt, t, tok, w), [w.answer, tok.show(r.answer)]],
    change: s.mode === 'replace' ? w.occReplace(tok.show(s.filler)) : w.occRemove,
    changeItems: [[w.mode, s.mode === 'replace' ? w.replace : w.remove], ...(s.mode === 'replace' ? [[w.filler, tok.show(s.filler)] as [string, Cell]] : []), [w.positionsTried, s.positions.join(' ')]],
    output: [[w.top3, topText(r.top, tok)], [w.pAnswer, num(r.p)], [w.logitAnswer, num(r.logit)]],
    base: tok.show(r.top[0]?.id ?? r.answer), changed: worst ? tok.show(worst.top[0]?.id ?? r.answer) : '',
    key: worst ? w.mostImportant(worst.pos, tok.show(t[worst.pos]), (worst.p - r.p).toFixed(4)) : '',
    tables,
  }
}

export function trajReport(r: TrajResult, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const name = (i: number) => (i === 0 ? 'A' : 'B')
  const rows: Cell[][] = r.points.map(pt => {
    const id = s.prompts[pt.prompt][pt.pos]
    return [name(pt.prompt), pt.pos, id, tok.show(id), pt.layer === 0 ? w.embedRow : w.afterBlock(pt.layer - 1), num(pt.xyz[0]), num(pt.xyz[1]), num(pt.xyz[2]), num(pt.turn), pt.lens ? tok.show(pt.lens.id) : null, pt.lens ? num(pt.lens.p) : null]
  })
  /** logit lens at the last layer of each prompt's last token = the model's prediction */
  const final = s.prompts.map((p, i) => {
    let last: (typeof r.points)[number] | null = null
    for (const pt of r.points) if (pt.prompt === i && pt.pos === p.length - 1 && pt.lens && (!last || pt.layer > last.layer)) last = pt
    return last?.lens ? `${tok.show(last.lens.id)} ${(last.lens.p * 100).toFixed(1)}%` : ''
  })
  const input: [string, Cell][] = []
  s.prompts.forEach((p, i) => input.push(...promptItems(`${w.prompt} ${name(i)}`, p, tok, w)))
  return {
    tab: 'traj', at: c.at, model: c.model, prompt: s.prompts.map(p => tok.decode(p)).join(' / '),
    input,
    change: w.noChange,
    changeItems: [[w.which, s.which === 'last' ? w.lastToken : w.allTokens], [w.normalized, s.normalized ? w.yes : w.no], [w.explained, r.explained.map(x => (x * 100).toFixed(1) + '%').join(', ')]],
    output: final.map((f, i) => [`${w.prompt} ${name(i)}: ${w.prediction}`, f] as [string, Cell]),
    base: final[0] ?? '', changed: final[1] ?? '',
    key: `${w.explained}: ${r.explained.map(x => (x * 100).toFixed(1) + '%').join(', ')}`,
    tables: [{ title: w.tTraj, columns: [w.cPrompt, w.cPos, w.cTokenId, w.cToken, w.cLayer, 'x', 'y', 'z', w.cTurn, w.cLens, w.cLensP], rows }],
  }
}

export function koReport(r: KnockoutResult, attr: AttribResult | null, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const ans = tok.show(r.answer)
  const what = r.other === null ? w.logitOf(ans) : w.logitDiff(ans, tok.show(r.other))
  const direct = attr && attr.answer === r.answer && attr.other === r.other && attr.settings.tokens.join() === s.tokens.join() ? attr : null
  const rows: Cell[][] = []
  let worst: { name: string; d: number } | null = null
  const add = (kind: string, name: string, l: number, h: number | null, x: KoCell | null, d: number | null) => {
    if (!x) return
    rows.push([kind, l, h, num(x.p), num(x.p - r.base.p), num(x.metric), num(x.metric - r.base.metric), tok.show(x.top.id), num(x.top.p), d === null ? null : num(d)])
    const key = r.other === null ? x.p - r.base.p : x.metric - r.base.metric
    if (!worst || key < worst.d) worst = { name, d: key }
  }
  r.heads.forEach((row, l) => {
    row.forEach((x, h) => add(w.kHead, w.headName(l, h), l, h, x, direct ? direct.heads[l][h] : null))
    add(w.kAttn, w.attnName(l), l, null, r.attn[l], direct ? direct.heads[l].reduce((a, b) => a + b, 0) + direct.attnBias[l] : null)
    add(w.kMlp, w.mlpName(l), l, null, r.mlp[l], direct ? direct.mlp[l] : null)
  })
  const wst = worst as { name: string; d: number } | null
  const top = topText(r.baseTop, tok)
  return {
    tab: 'headko', at: c.at, model: c.model, prompt: tok.decode(s.tokens),
    input: [...promptItems(w.prompt, s.tokens, tok, w), [w.answer, ans], [w.otherAnswer, r.other === null ? w.none : tok.show(r.other)]],
    change: s.mode === 'zero' ? w.koZero : w.koMean,
    changeItems: [[w.mode, s.mode === 'zero' ? w.koZeroWord : w.koMeanWord], [w.measured, what], [w.runs, r.runs]],
    output: [[w.top3, top], [w.pAnswer, num(r.base.p)], ...(r.other === null ? [] : [[w.pOther, num(r.base.pOther)] as [string, Cell]]), [w.actual, num(r.base.metric)], [w.biggestDrop, wst ? wst.name : null]],
    base: tok.show(r.baseTop[0]?.id ?? r.answer), changed: '',
    key: wst ? w.biggestDropKey(wst.name, wst.d.toFixed(4)) : '',
    tables: [{
      title: w.tKo(what),
      columns: [w.cKind, w.cBlock, w.cHead, w.cPAnswer, w.cPDiff, w.cMetric, w.cMetricDiff, w.cTop1, w.cTop1P, w.cDirect],
      rows,
    }],
  }
}

export function sinkReport(r: SinkResult, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const ans = tok.show(r.answer)
  const share: Cell[][] = []
  r.share.forEach((row, l) => row.forEach((v, h) => share.push([l, h, num(v)])))
  const name = (v: string) => (v === 'asis' ? w.sinkAsis : v === 'prepend' ? w.sinkPrepend : w.sinkHide)
  const runs: Cell[][] = r.runs.map(x => [name(x.variant), x.p === null ? null : num(x.p), x.top[0] ? tok.show(x.top[0].id) : null, x.top[0] ? num(x.top[0].p) : null, x.sinkMean === null ? null : num(x.sinkMean)])
  const norms: Cell[][] = r.normFirst.map((f, l) => [l === 0 ? w.embedRow : w.afterBlock(l - 1), num(f), num(r.normOthers[l]), Number.isFinite(r.normOthers[l]) && r.normOthers[l] > 0 ? num(f / r.normOthers[l]) : null])
  const asis = r.runs.find(x => x.variant === 'asis'), hide = r.runs.find(x => x.variant === 'hide')
  return {
    tab: 'sink', at: c.at, model: c.model, prompt: tok.decode(s.tokens),
    input: [...promptItems(w.prompt, s.tokens, tok, w), [w.answer, ans]],
    change: w.sinkChange,
    changeItems: [[w.sinkPrepend, s.bos === null ? w.none : tok.show(s.bos)], [w.sinkHide, w.yes]],
    output: r.runs.map(x => [`${name(x.variant)}: ${w.pAnswer}`, x.p === null ? null : num(x.p)] as [string, Cell]),
    base: asis?.top[0] ? tok.show(asis.top[0].id) : '', changed: hide?.top[0] ? tok.show(hide.top[0].id) : '',
    key: w.sinkKey(asis?.sinkMean != null ? (asis.sinkMean * 100).toFixed(1) + '%' : '', hide?.p != null && asis?.p != null ? ((hide.p - asis.p) * 100).toFixed(1) : ''),
    tables: [
      { title: w.tSinkShare, columns: [w.cBlock, w.cHead, w.cShareFirst], rows: share },
      { title: w.tSinkRuns, columns: [w.cRun, w.cPAnswer, w.cTop1, w.cTop1P, w.cSinkMean], rows: runs },
      { title: w.tSinkNorm, columns: [w.cLayer, w.cNormFirst, w.cNormOthers, w.cRatio], rows: norms },
    ],
  }
}

export function dirReport(r: DirResult, test: DirTest | null, names: { a: string; b: string }, sel: number, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const at = (l: number) => (l === 0 ? w.embedRow : w.afterBlock(l - 1))
  const pct = (x: number) => (x * 100).toFixed(1) + '%'
  const score = (x: number) => (Number.isFinite(x) ? x.toFixed(2) : '∞')
  const words = (xs: { id: number }[]) => xs.slice(0, 5).map(x => tok.show(x.id)).join(' ')
  const sentences = [...s.a.map(ids => [names.a, ids] as const), ...s.b.map(ids => [names.b, ids] as const)]
  const blocks: Cell[][] = r.blocks.map(b => [at(b.layer), num(b.score), num(b.acc), num(b.heldOut), num(b.gap), num(b.residNorm), words(b.up), words(b.down)])
  const points: Cell[][] = []
  for (const b of r.blocks) {
    const proj = [...b.projA, ...b.projB]
    const half = b.gap / 2
    sentences.forEach(([g, ids], i) => {
      const xyz = b.xyz[i]
      points.push([at(b.layer), g, i < s.a.length ? i : i - s.a.length, tok.decode(ids), num(proj[i]), half > 0 ? num(proj[i] / half) : null, num(xyz[0]), num(xyz[1]), num(xyz[2])])
    })
  }
  const best = r.blocks[r.best]
  const chosen = r.blocks[sel] ?? best
  const tables: Table[] = [
    { title: w.tDirBlocks, columns: [w.cLayer, w.cScore, w.cAcc, w.cHeldOut, w.cGap, w.cResidNorm, w.cRaises, w.cLowers], rows: blocks },
    { title: w.tDirPoints, columns: [w.cLayer, w.cGroup, w.cPos, w.cSentence, w.cProj, w.cSide, 'x', 'y', 'z'], rows: points },
  ]
  if (test) tables.push({ title: w.tDirTest, columns: [w.cLayer, w.cSide, 'x', 'y', 'z'], rows: r.blocks.map((b, l) => [at(b.layer), num(test.side[l]), num(test.xyz[l][0]), num(test.xyz[l][1]), num(test.xyz[l][2])]) })
  const output: [string, Cell][] = [
    [w.dirBest, at(best.layer)], [w.dirScore, num(best.score)], [w.dirHeldOut, num(best.heldOut)],
  ]
  if (test) output.push([w.dirTest, tok.decode(test.ids)], [w.dirTestSide(at(chosen.layer)), num(test.side[chosen.layer])])
  return {
    tab: 'dir', at: c.at, model: c.model,
    prompt: `${names.a}: ${s.a.map(ids => tok.decode(ids)).join(' | ')} / ${names.b}: ${s.b.map(ids => tok.decode(ids)).join(' | ')}`,
    input: [
      [w.dirCount(names.a), s.a.length], [w.dirCount(names.b), s.b.length],
      [w.dirPool, s.pool === 'last' ? w.dirPoolLast : w.dirPoolMean],
      ...sentences.map(([g, ids], i) => [`${w.dirGroup(g)} ${i < s.a.length ? i + 1 : i - s.a.length + 1}`, tok.decode(ids)] as [string, Cell]),
    ],
    change: w.noChange,
    changeItems: [],
    output,
    base: names.a, changed: names.b,
    key: w.dirKey(at(best.layer), score(best.score), pct(best.heldOut)),
    tables,
  }
}
