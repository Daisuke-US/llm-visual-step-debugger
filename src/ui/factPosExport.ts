// CSV reports of the Factual recall and Position tabs, in the same four blocks as the other tabs (expExport.ts).
// Their own words (column names, labels) are in the tabs' dictionaries (fact.csv, pos.csv).
import { restored, windowOf, TRACE_KINDS, type TraceResult } from '../engine/facts'
import type { AttribResult } from '../engine/attribution'
import type { OrderResult, WordPosResult } from '../engine/position'
import type { Dict } from './i18n'
import { num, promptItems, topText, type Cell, type Ctx, type Report, type Table } from './expExport'

type FW = Dict['fact']['csv']
type PW = Dict['pos']['csv']

export function factReport(r: TraceResult, attr: AttribResult | null, c: Ctx, fw: FW, kinds: Dict['fact']['kinds'], nLayer: number): Report {
  const { w, tok } = c
  const s = r.settings
  const t = s.tokens
  const subj = tok.decode(t.slice(s.subject[0], s.subject[1])).trim()
  const done = TRACE_KINDS.filter(k => r.grid[k])
  const rows: Cell[][] = []
  const best: [string, Cell][] = []
  for (const k of done) {
    let top: { pos: number; l: number; p: number } | null = null
    r.grid[k]!.forEach((row, pos) => row.forEach((p, l) => {
      if (p === null) return
      const [lo, hi] = k === 'resid' ? [l, l] : windowOf(l, s.window, nLayer)
      rows.push([kinds[k], l, lo, hi, pos, t[pos], tok.show(t[pos]), pos >= s.subject[0] && pos < s.subject[1] ? w.yes : w.no, num(p), num(restored(r, p))])
      if (!top || p > top.p) top = { pos, l, p }
    }))
    const b = top as { pos: number; l: number; p: number } | null
    if (b) best.push([fw.bestOf(kinds[k]), fw.cell(b.l, b.pos, tok.show(t[b.pos]), (restored(r, b.p) * 100).toFixed(1))])
  }
  const tables: Table[] = [{
    title: fw.tTrace,
    columns: [fw.cKind, w.cBlock, fw.cFrom, fw.cTo, w.cPos, w.cTokenId, w.cToken, fw.cSubject, w.cPAnswer, fw.cBack],
    rows,
  }]
  if (attr) tables.push({ title: fw.tDirect, columns: [w.cBlock, fw.cDirect], rows: attr.mlp.map((v, l) => [l, num(v)]) })
  const key = best.find(([k]) => k === fw.bestOf(kinds.mlp)) ?? best[0]
  return {
    tab: 'fact', at: c.at, model: c.model, prompt: tok.decode(t),
    input: [...promptItems(w.prompt, t, tok, w), [fw.subject, subj], [fw.subjectPos, `${s.subject[0]}–${s.subject[1] - 1}`], [w.answer, tok.show(r.answer)]],
    change: fw.summary(subj, s.noise, num(s.noise * r.sigma) ?? 0),
    changeItems: [[fw.noiseSd, num(s.noise * r.sigma)], [fw.noiseK, s.noise], [fw.samples, s.samples], [w.seed, s.seed], [fw.window, s.window], [fw.kindsRun, done.map(k => kinds[k]).join(', ')], [w.runs, r.runs]],
    output: [[fw.pClean, num(r.pClean)], [fw.pNoised, num(r.pCorrupt)], [fw.topClean, topText(r.cleanTop, tok)], [fw.topNoised, topText(r.corruptTop, tok)], ...best],
    base: tok.show(r.cleanTop[0]?.id ?? r.answer), changed: tok.show(r.corruptTop[0]?.id ?? r.answer),
    key: key ? `${key[0]}: ${key[1]}` : '',
    tables,
  }
}

export function posReport(a: WordPosResult | null, b: OrderResult | null, c: Ctx, pw: PW): Report | null {
  if (!a && !b) return null
  const { w, tok } = c
  const input: [string, Cell][] = []
  const output: [string, Cell][] = []
  const tables: Table[] = []
  const at = (l: number) => (l === 0 ? w.embedRow : w.afterBlock(l - 1))
  if (a) {
    const s = a.settings
    input.push([pw.word, tok.decode(s.word)], [`${pw.word}: ${w.tokens}`, s.word.map(tok.show).join(' | ')], [pw.filler, tok.decode(s.filler)], [pw.positions, s.positions.join(' ')])
    a.cos.forEach((row, i) => output.push([pw.cosAt(s.positions[i]), num(row[row.length - 1])]))
    const rows: Cell[][] = []
    a.cos.forEach((row, i) => row.forEach((v, l) => rows.push([s.positions[i], a.prompts[i].length, at(l), num(v), num(a.norms[i][l])])))
    tables.push({ title: pw.tWord(tok.decode(s.word), s.positions[0]), columns: [pw.cPosition, w.tokenCount, w.cLayer, pw.cCos, pw.cNorm], rows })
    tables.push({ title: pw.tNext, columns: [pw.cPosition, w.cTop1, w.cTop1P], rows: a.next.map((x, i) => [s.positions[i], x[0] ? tok.show(x[0].id) : null, x[0] ? num(x[0].p) : null]) })
  }
  if (b) {
    input.push(...promptItems(`${w.prompt} A`, b.settings.a, tok, w), ...promptItems(`${w.prompt} B`, b.settings.b, tok, w))
    output.push([`A: ${w.top3}`, topText(b.topA, tok)], [`B: ${w.top3}`, topText(b.topB, tok)], [pw.sameTokens, b.sameTokens ? w.yes : w.no], [pw.cosLast, num(b.cos[b.cos.length - 1])])
    tables.push({ title: pw.tOrderCos, columns: [w.cLayer, pw.cCos], rows: b.cos.map((v, l) => [at(l), num(v)]) })
    tables.push({ title: pw.tOrderTop, columns: [pw.cRank, `A: ${w.cToken}`, 'A: p', `B: ${w.cToken}`, 'B: p'], rows: b.topA.map((x, i) => [i + 1, tok.show(x.id), num(x.p), tok.show(b.topB[i].id), num(b.topB[i].p)]) })
  }
  const lastA = a ? a.cos[a.cos.length - 1] : null
  return {
    tab: 'pos', at: c.at, model: c.model, prompt: [a ? tok.decode(a.settings.word) : '', b ? `${tok.decode(b.settings.a)} / ${tok.decode(b.settings.b)}` : ''].filter(Boolean).join(' · '),
    input,
    change: pw.summary,
    changeItems: a ? [[pw.positions, a.settings.positions.join(' ')]] : [],
    output,
    base: b ? tok.show(b.topA[0].id) : '', changed: b ? tok.show(b.topB[0].id) : '',
    key: [lastA ? `${pw.cosAt(a!.settings.positions[a!.settings.positions.length - 1])} ${lastA[lastA.length - 1].toFixed(3)}` : '', b ? `${pw.cosLast} ${b.cos[b.cos.length - 1].toFixed(3)}` : ''].filter(Boolean).join(' · '),
    tables,
  }
}
