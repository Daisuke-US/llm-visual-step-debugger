// CSV report of the Distillation tab, in the same four blocks as the other tabs (expExport.ts).
// Its own words (column names, labels) are in the tab's dictionary (dist.csv).
import { addedIds, softmaxT, type DistillState, type Sentence } from '../engine/distill'
import type { Dict } from './i18n'
import { num, promptItems, type Cell, type Ctx, type Report, type Table } from './expExport'

type DW = Dict['dist']['csv']

const dist = (ids: number[], p: number[], show: (id: number) => string) => ids.map((id, k) => `${show(id)} ${(p[k] * 100).toFixed(1)}%`).join(', ')

export function distillReport(s: DistillState, c: Ctx, dw: DW, sent: Sentence | null = null): Report {
  const { w, tok } = c
  const { cand, settings } = s
  const pa = softmaxT(s.a, 1)
  const pb = softmaxT(s.b, 1)
  const last = s.history[s.history.length - 1]
  const tables: Table[] = [
    {
      title: dw.tCandidates,
      columns: [w.cRank, w.cTokenId, w.cToken, dw.cTeacherLogit, dw.cPFull, dw.cPInside, dw.cPInsideT, dw.cLogitA, dw.cPA, dw.cLogitB, dw.cPB],
      rows: cand.ids.map((id, k) => [k + 1, id, tok.show(id), num(cand.logits[k]), num(cand.pFull[k]), num(cand.q[k]), num(s.qT[k]), num(s.a[k]), num(pa[k]), num(s.b[k]), num(pb[k])]),
    },
    {
      title: dw.tHistory,
      columns: [dw.cStep, dw.cStudent, dw.cLoss, dw.cKl],
      rows: s.history.flatMap(r => [[r.step, 'A', num(r.lossA), num(r.klA)], [r.step, 'B', num(r.lossB), num(r.klB)]] as Cell[][]),
    },
  ]
  // one row per word added with "next word": how it was learned, and by whom
  if (sent) tables.push({
    title: dw.tWords,
    columns: [dw.cWord, w.cTokenId, w.cToken, dw.cStudent, dw.cWordP, dw.cWordRank, dw.cPFull, dw.updates, dw.k, dw.temperature, dw.lr, dw.klA, dw.klB],
    rows: sent.words.map((x, i) => {
      const { cand: xc, settings: xs, history, step } = x.state
      const h = history[history.length - 1]
      return [i + 1, x.id, tok.show(x.id), x.who.toUpperCase(), num(x.p), x.rank + 1, num(xc.pFull[x.rank]), step, xc.ids.length, num(xs.temperature), num(xs.lr), num(h.klA), num(h.klB)]
    }),
  })
  return {
    tab: 'distill', at: c.at, model: c.model, prompt: tok.decode(s.teacher.prompt),
    input: [
      ...promptItems(w.prompt, s.teacher.prompt, tok, w),
      [dw.teacher, c.model], [dw.k, cand.ids.length], [dw.temperature, num(settings.temperature)], [dw.lr, num(settings.lr)], [dw.init, num(settings.init)],
      [dw.optimizer, dw.sgd], [dw.candidates, cand.ids.map(tok.show).join(' | ')], [dw.teacherTop1, tok.show(cand.ids[0])],
    ],
    change: dw.summary(s.step),
    changeItems: [[dw.studentA, dw.aRule], [dw.studentB, dw.bRule(num(settings.temperature) ?? settings.temperature)], [dw.updates, s.step]],
    output: [
      ...(sent ? [[dw.addedText, tok.decode(addedIds(sent.words))] as [string, Cell]] : []),
      [dw.inside, num(cand.inside)], [dw.outside, num(cand.outside)],
      [dw.distTeacher, dist(cand.ids, cand.q, tok.show)], [dw.distA, dist(cand.ids, pa, tok.show)], [dw.distB, dist(cand.ids, pb, tok.show)],
      [dw.klA, num(last.klA)], [dw.klB, num(last.klB)], [dw.lossA, num(last.lossA)], [dw.lossB, num(last.lossB)],
    ],
    base: dist(cand.ids, pa, tok.show), changed: dist(cand.ids, pb, tok.show),
    key: `KL A ${last.klA.toFixed(4)} · KL B ${last.klB.toFixed(4)} · ${dw.updates} ${s.step}`,
    tables,
  }
}
