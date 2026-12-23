// CSV reports of the Sampling and Tokenization tabs, in the same four blocks as the other tabs (expExport.ts).
import type { SampleColumn, SamplingResult } from '../engine/sampling'
import type { SplitResult, VariantsResult } from '../engine/tokenization'
import { byteMap } from '../engine/tokenization'
import { num, promptItems, topText, type Cell, type Ctx, type Report, type Table } from './expExport'

const colName = (i: number) => String.fromCharCode(65 + i)

function colText(c: SampleColumn, w: Ctx['w']): string {
  return w.sampSetting(c.temperature, c.topK, c.topP, c.repetitionPenalty)
}

export function sampleReport(r: SamplingResult, c: Ctx): Report {
  const { w, tok } = c
  const s = r.settings
  const runs: Cell[][] = []
  const first: Cell[][] = []
  const groups: Cell[][] = []
  r.columns.forEach((col, i) => {
    const name = colName(i)
    for (const x of col.runs) runs.push([name, x.seed, tok.decode(x.ids), x.ids.length, w.finish[x.finish], x.ids.map(tok.show).join(' | '), x.ids.join(' ')])
    col.first.ids.forEach((id, k) => {
      const drawn = col.firstCounts.get(id) ?? 0
      if (k >= 20 && !drawn) return
      first.push([name, k + 1, id, tok.show(id), num(col.first.rawProbs[k]), num(col.first.probs[k]), k < col.first.kept ? w.yes : w.no, drawn, num(drawn / (col.runs.length || 1))])
    })
    col.groups.forEach((g, k) => groups.push([name, k + 1, g.count, tok.decode(g.ids), g.seeds.join(' ')]))
  })
  const top = (i: number) => (r.columns[i]?.groups[0] ? tok.decode(r.columns[i].groups[0].ids) : '')
  const d2 = (i: number) => r.columns[i]?.distinct2
  const tables: Table[] = [
    { title: w.tSampRuns, columns: [w.cSetting, w.seed, w.cText, w.cLength, w.cFinish, w.cTokens, w.cTokenIds], rows: runs },
    { title: w.tSampFirst, columns: [w.cSetting, w.cRank, w.cTokenId, w.cToken, w.cPModel, w.cPSampling, w.cKept, w.cDrawn, w.cDrawnShare], rows: first },
    { title: w.tSampGroups, columns: [w.cSetting, w.cRank, w.cCount, w.cText, w.cSeeds], rows: groups },
  ]
  return {
    tab: 'sample', at: c.at, model: c.model, prompt: tok.decode(s.prompt),
    input: [
      ...promptItems(w.prompt, s.prompt, tok, w),
      ...s.columns.map((x, i) => [w.settingName(colName(i)), colText(x, w)] as [string, Cell]),
      [w.runsPer, s.runs], [w.maxNew, s.length], [w.seeds, `1 … ${s.runs}`],
    ],
    change: w.sampSummary(s.columns.length, s.runs),
    changeItems: s.columns.map((x, i) => [w.settingName(colName(i)), colText(x, w)] as [string, Cell]),
    output: r.columns.flatMap((x, i) => [
      [`${colName(i)}: ${w.distinctTexts}`, x.groups.length],
      [`${colName(i)}: ${w.meanLength}`, num(x.meanLength)],
      [`${colName(i)}: distinct-2`, x.distinct2 === null ? null : num(x.distinct2)],
      [`${colName(i)}: ${w.mostCommon}`, top(i)],
    ] as [string, Cell][]),
    base: top(0), changed: top(r.columns.length - 1),
    key: r.columns.map((_, i) => `${colName(i)} distinct-2 ${d2(i) === null || d2(i) === undefined ? '—' : d2(i)!.toFixed(3)}`).join(' · '),
    tables,
  }
}

export function tokensReport(v: VariantsResult | null, sp: SplitResult | null, c: Ctx): Report | null {
  if (!v && !sp) return null
  const { w, tok } = c
  const tables: Table[] = []
  const input: [string, Cell][] = []
  const output: [string, Cell][] = []
  const changeItems: [string, Cell][] = []
  if (v) {
    v.rows.forEach((x, i) => input.push([`${w.line} ${i + 1}`, x.text]))
    input.push([w.answer, v.answerText || w.none])
    v.rows.forEach((x, i) => output.push([`${w.line} ${i + 1}: ${w.top3}`, topText(x.top, tok)]))
    tables.push({
      title: w.tTokLines,
      columns: [w.line, w.cText, w.tokenCount, w.cTokens, w.cTokenIds, w.cTop1, w.cTop1P, w.cTop2, w.cTop2P, w.cTop3, w.cTop3P, w.cAnswerToken, w.pAnswer],
      rows: v.rows.map((x, i) => [i + 1, x.text, x.ids.length, x.ids.map(tok.show).join(' | '), x.ids.join(' '),
        ...[0, 1, 2].flatMap(k => (x.top[k] ? [tok.show(x.top[k].id), num(x.top[k].p)] : [null, null])),
        x.answer === null ? null : tok.show(x.answer), x.pAnswer === null ? null : num(x.pAnswer)]),
    })
    const bytes: Cell[][] = []
    v.rows.forEach((x, i) => {
      const m = byteMap(x.ids)
      m.cells.forEach((b, k) => {
        const t = m.tokens[b.token]
        bytes.push([i + 1, k + 1, b.byte.toString(16).toUpperCase().padStart(2, '0'), m.chars[b.char].text, b.token + 1, t.id, t.partial ? null : tok.show(t.id), t.partial ? w.yes : w.no])
      })
    })
    tables.push({ title: w.tTokBytes, columns: [w.line, w.cByte, w.cByteHex, w.cChar, w.cTokenNo, w.cTokenId, w.cToken, w.cPartial], rows: bytes })
  }
  if (sp) {
    const s = sp.settings
    changeItems.push([w.splitText, s.text], [w.splitMode, w.splitModes[s.mode]], [w.splitPart, s.part || w.wholeText], [w.answer, s.answerText || w.none])
    output.push([w.usualTokens, sp.usual.map(tok.show).join(' | ')], [w.unusualTokens, sp.unusual.map(tok.show).join(' | ')], [`KL`, num(sp.kl)])
    if (sp.answer !== null) output.push([`${w.pAnswer} (${w.usual})`, num(sp.a.probs[sp.answer])], [`${w.pAnswer} (${w.unusual})`, num(sp.b.probs[sp.answer])])
    tables.push({
      title: w.tTokSplit,
      columns: [w.cRank, `${w.cToken} (${w.usual})`, `${w.cP} (${w.usual})`, `${w.cToken} (${w.unusual})`, `${w.cP} (${w.unusual})`],
      rows: sp.a.top.map((x, k) => [k + 1, tok.show(x.id), num(x.p), sp.b.top[k] ? tok.show(sp.b.top[k].id) : null, sp.b.top[k] ? num(sp.b.top[k].p) : null]),
    })
  }
  const first = v?.rows[0]
  return {
    tab: 'tokens', at: c.at, model: c.model, prompt: v ? v.rows.map(x => x.text).join(' / ') : sp!.settings.text,
    input,
    change: sp ? w.splitSummary(w.splitModes[sp.settings.mode]) : w.noChange,
    changeItems,
    output,
    base: sp ? tok.show(sp.a.top[0].id) : first ? tok.show(first.top[0].id) : '',
    changed: sp ? tok.show(sp.b.top[0].id) : '',
    key: sp ? `KL ${sp.kl.toFixed(4)}` : v ? w.tokCounts(v.rows.map(x => x.ids.length).join(', ')) : '',
    tables,
  }
}
