// Experiment page, "Distillation" tab (knowledge distillation, level 1): the loaded model is the teacher, read once
// on the prompt; two students that only hold one logit per candidate learn from it, A from the teacher's top-1 only,
// B from the teacher's whole distribution inside the candidates. See engine/distill.ts for the maths.
import { useEffect, useMemo, useSyncExternalStore } from 'react'
import { showToken } from '../engine/tokenizer'
import { chatRoles } from '../engine/chat'
import { DISTILL_INIT, DISTILL_K, DISTILL_LR, DISTILL_MAX_STEPS, DISTILL_T, sentenceEnd, sentenceIds, sentenceText, softmaxT, wordOf, type DistillState, type HistoryRow, type Sentence, type Student } from '../engine/distill'
import type { ExperimentStore } from './experiment'
import { useT } from './i18n'
import { pct, PromptBox, ResultPane, type OpenDebugger, type PromptState } from './ExperimentView'
import { Bar } from './StudyViews'
import type { ModelDef } from '../engine/models'

type TabProps = { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }

/** Colours of the teacher and the two students, the same in the bars and the curves. */
export const DIST_COLORS = { teacher: '#c9d1e0', a: '#ff9f5a', b: '#4cc3ff' }

/** Example prompts: the animal list of the Codex study S53, and S45 where GPT-2's top-1 is wrong (Tokyo). */
const EXAMPLES = ['List: red dog blue cat red', 'The capital of France is Tokyo. The capital of France is']

const kl4 = (v: number) => v.toFixed(4)
/** a share with two decimals (pct would round 99.8% to 100%) */
const pct2 = (v: number) => (v * 100).toFixed(2) + '%'

/** The prompt with the added words of the sentence, as long as the prompt box still holds that sentence. */
function withSentence(p: PromptState, s: Sentence | null): { p: PromptState; sent: Sentence | null } {
  if (!s || s.chat !== p.useChat || (s.chat ? p.tokens.join() !== s.base.join() : p.text !== sentenceText(s))) return { p, sent: null }
  const tokens = sentenceIds(s)
  return { p: { ...p, tokens, roles: s.chat ? chatRoles(tokens) : null }, sent: s }
}

export function DistillTab({ store, model, p: box, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const td = t.dist
  const { opts, dist: s, distTeacher: teacher } = store
  const { p, sent } = withSentence(box, store.distSent)
  const stale = !!teacher && teacher.prompt.join() !== p.tokens.join()
  const running = store.running

  // write the added words into the prompt box, unless the text was edited meanwhile
  const { distText } = store
  useEffect(() => {
    if (!distText) return
    store.distText = null
    if (box.text === distText.from) box.setText(distText.to)
  }, [distText]) // eslint-disable-line react-hooks/exhaustive-deps

  // auto: one update per frame while on; leaving the tab pauses it
  useEffect(() => {
    if (!store.distAuto) return
    let id = 0
    const tick = () => { store.distStep(1); if (store.distAuto) id = requestAnimationFrame(tick) }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [store.distAuto, store])
  useEffect(() => () => store.setDistAuto(false), [store])

  const example = (x: string) => () => { p.setText(x); if (model.chat) p.setMode('raw') }
  const greedy = { ...p.settings, temperature: 0, maxNewTokens: Math.min(p.settings.maxNewTokens, 10) }
  const num = (id: string, v: number, r: { min: number; max: number }, step: number, set: (n: number) => void, title: string) => (
    <input id={id} type="number" min={r.min} max={r.max} step={step} value={v} title={title} style={{ width: 72, padding: '2px 6px' }}
      onChange={e => { const n = +e.target.value; if (Number.isFinite(n) && e.target.value !== '') set(n) }} />
  )
  const cur = store.distSettings()
  // what the teacher does with the examples is only known for GPT-2
  const notes = model.id === 'gpt2' ? td.exampleNotes : td.exampleNotesOther
  const changed = cur.k !== opts.distK || cur.temperature !== opts.distT || cur.lr !== opts.distLr || cur.init !== opts.distInit
  return (
    <>
      <Bar store={store} run={() => store.runDistTeacher(p.tokens, !!sent)} canRun={!p.empty} runLabel={td.run} runTitle={td.runTitle}
        openWhy={p.empty ? t.exp.openNeedPrompt : null} onOpen={() => { const ids = teacher?.prompt ?? p.tokens; onOpenDebugger(ids, greedy, ids.join() === p.tokens.join() ? p.roles : null, null) }}
        done={teacher && !running ? td.done((teacher.ms / 1000).toFixed(1)) : ''}>
        {/* what the two words stand for on this page, next to the button that uses them */}
        <div className="distdef" id="distDef">
          <p><b>{td.def.teacher}</b> = <b>{td.def.isModel}</b> <span>({model.name})</span></p>
          <p><b>{td.def.student}</b> = <b>{td.def.isVector}</b> <span>({td.def.numbers(cur.k)})</span></p>
          <small>{td.def.note}</small>
        </div>
      </Bar>
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          {/* above the prompt: with the chat template the prompt box is long and would push it out of view */}
          <SentencePanel store={store} sent={sent} text={p.text} chat={p.useChat} />
          <PromptBox model={model} p={p} noSettings>
            <p className="h" style={{ marginTop: 6 }}>{t.exp.example}</p>
            {EXAMPLES.map((x, i) => <button key={x} className="sample" title={notes[i]} onClick={example(x)}>“{x}”</button>)}
            <p className="muted small" style={{ margin: '4px 0 0' }}>{notes[1]}</p>
          </PromptBox>
          <div className="pn">
            <p className="h">{td.settingsTitle}<span>{td.settingsHint}</span></p>
            <div className="distset">
              <label className="muted" title={td.kTitle}>{td.k}</label>
              {num('distK', opts.distK, DISTILL_K, 1, n => store.setDistOpts({ distK: n }), td.kTitle)}
              <label className="muted" title={td.tempTitle}>{td.temp}</label>
              {num('distT', opts.distT, DISTILL_T, 0.5, n => store.setDistOpts({ distT: n }), td.tempTitle)}
              <label className="muted" title={td.lrTitle}>{td.lr}</label>
              {num('distLr', opts.distLr, DISTILL_LR, 0.1, n => store.setDistOpts({ distLr: n }), td.lrTitle)}
              <label className="muted" title={td.initTitle}>{td.init}</label>
              {num('distInit', opts.distInit, DISTILL_INIT, 0.5, n => store.setDistOpts({ distInit: n }), td.initTitle)}
            </div>
            {changed && <p className="warn">{td.clamped(cur.k, cur.temperature, cur.lr, cur.init)}</p>}
            <button className="bt" style={{ marginTop: 8 }} onClick={() => store.setDistOpts({ distK: DISTILL_K.def, distT: DISTILL_T.def, distLr: DISTILL_LR.def, distInit: DISTILL_INIT.def })}>{td.defaults}</button>
            <p className="muted small" style={{ margin: '8px 0 0' }}>{td.tempNote}</p>
          </div>
          <div className="pn"><details className="how" open><summary>{t.study.howTitle}</summary><p className="muted small">{td.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="distill" stale={stale} has={!!s}>
          <p className="runnote" id="distLimit">{td.limit}</p>
          {stale && !running && <p className="warn" style={{ margin: 0 }}>{td.stale}</p>}
          {s ? <DistillResult store={store} s={s} sent={sent} next={stale ? null : who => store.distNext(who, p.text, p.useChat)} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{td.wait()}</div></div>}
        </ResultPane>
      </div>
    </>
  )
}

type Next = ((who: Student) => void) | null

/** The distilled sentence: the text at the start, then the words added by A (orange) and B (blue). */
function SentencePanel({ store, sent, text, chat }: { store: ExperimentStore; sent: Sentence | null; text: string; chat: boolean }) {
  const ts = useT().dist.sent
  const words = sent?.words ?? []
  const end = sent && sentenceEnd(sent)
  const off = store.running || !words.length
  return (
    <div className="pn distsent" id="distSent">
      <p className="h">{ts.title}<span>{ts.count(words.length)}</span></p>
      <p className="disttext">
        <span>{sent ? sent.baseText : text}</span>{chat && <em>{ts.answer}</em>}
        {words.map((w, i) => (
          <b key={i} className={w.who} title={ts.wordTitle(w.who.toUpperCase(), pct(w.p), w.rank + 1, w.state.step)}><small>{w.who.toUpperCase()}</small>{showToken(w.id)}</b>
        ))}
      </p>
      {end && <p className="distend" role="status">{end === 'stop' ? ts.endStop : ts.endMark}</p>}
      <p className="muted small" style={{ margin: '6px 0 0' }}>{words.length ? ts.legend : ts.empty}</p>
      <div className="diststeps" style={{ marginTop: 8 }}>
        <button className="bt" id="distBack" disabled={off} title={ts.backTitle} onClick={() => store.distBack()}>{ts.back}</button>
        <button className="bt" id="distBackAll" disabled={off} title={ts.restartTitle} onClick={() => store.distBack(true)}>{ts.restart}</button>
      </div>
    </div>
  )
}

/** The buttons that add a student's word to the sentence, with what each one does (null `next`: the prompt was changed). */
function NextWord({ store, s, sent, next }: { store: ExperimentStore; s: DistillState; sent: Sentence | null; next: Next }) {
  const ts = useT().dist.sent
  const stop = !!sent && sentenceEnd(sent) === 'stop'
  const full = s.teacher.prompt.length >= store.weights.config.nCtx
  const a = wordOf(s, 'a')
  const learned = s.step > 0
  const off = store.running || !next || stop || full
  return (
    <div className="distnextbox" id="distNext">
      <p className="h">{ts.nextHead}</p>
      <div className="diststeps">
        <button className="bt distnext a" id="distNextA" disabled={off || !a} title={learned ? ts.nextATitle : ts.needUpdate} onClick={() => next?.('a')}>{ts.nextA(a ? showToken(a.id) : null)}</button>
        <button className="bt distnext b" id="distNextB" disabled={off || !learned} title={learned ? ts.nextBTitle : ts.needUpdate} onClick={() => next?.('b')}>{ts.nextB}</button>
      </div>
      {stop && <p className="distend">{ts.endStop}</p>}
      {full && !stop && <p className="warn">{ts.full}</p>}
      <ul className="distrules" id="distRules">
        <li className="a">{ts.ruleA}</li>
        <li className="b">{ts.ruleB(s.cand.ids.length)}</li>
      </ul>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{!learned && <b>{ts.needUpdate} </b>}{ts.fresh}</p>
    </div>
  )
}

function DistillResult({ store, s, sent, next }: { store: ExperimentStore; s: DistillState; sent: Sentence | null; next: Next }) {
  const td = useT().dist
  const last = s.history[s.history.length - 1]
  const maxed = s.step >= DISTILL_MAX_STEPS
  const busy = store.running
  return (
    <>
      <div className="pn">
        <p className="h">{td.trainTitle}<span id="distSteps">{td.steps(s.step)}</span></p>
        <div className="diststeps">
          <button className="bt" id="distStep1" disabled={busy || maxed} onClick={() => store.distStep(1)}>{td.step(1)}</button>
          <button className="bt" disabled={busy || maxed} onClick={() => store.distStep(10)}>{td.step(10)}</button>
          <button className="bt" disabled={busy || maxed} onClick={() => store.distStep(100)}>{td.step(100)}</button>
          {store.distAuto
            ? <button className="bt on" id="distAuto" onClick={() => store.setDistAuto(false)}>{td.pause}</button>
            : <button className="bt" id="distAuto" disabled={busy || maxed} title={td.autoTitle} onClick={() => store.setDistAuto(true)}>{td.auto}</button>}
          <button className="bt" id="distReset" disabled={busy} title={td.resetTitle} onClick={() => store.distReset()}>{td.reset}</button>
        </div>
        <p className="small" style={{ margin: '8px 0 0' }} id="distNow">{td.now(kl4(last.klA), kl4(last.klB))} · {last.klA < last.klB - 1e-12 ? td.closer('A') : last.klB < last.klA - 1e-12 ? td.closer('B') : td.closerBoth}</p>
        {maxed && <p className="muted small" style={{ margin: '4px 0 0' }}>{td.maxed(DISTILL_MAX_STEPS)}</p>}
        <NextWord store={store} s={s} sent={sent} next={next} />
      </div>
      <DistBars s={s} />
      <Curve rows={s.history} title={td.klTitle} hint={td.klHint} get={r => [r.klA, r.klB]} id="distKl" />
      <Curve rows={s.history} title={td.lossTitle} hint={td.lossHint(s.settings.temperature)} get={r => [r.lossA, r.lossB]} id="distLoss" />
    </>
  )
}

/** One row per candidate: the teacher's bar, then student A's and student B's (all inside the candidates). */
function DistBars({ s }: { s: DistillState }) {
  const td = useT().dist
  const pa = useMemo(() => softmaxT(s.a, 1), [s.a])
  const pb = useMemo(() => softmaxT(s.b, 1), [s.b])
  const t1 = s.settings.temperature !== 1
  const bar = (v: number, c: string) => (
    <span className="distbar"><span><i style={{ width: `${v * 100}%`, background: c }} /></span><em>{pct(v)}</em></span>
  )
  return (
    <div className="pn">
      <p className="h">{td.barsTitle}<span>{td.barsHint}</span></p>
      <div className="distleg">
        <span><i style={{ background: DIST_COLORS.teacher }} />{td.teacher}</span>
        <span><i style={{ background: DIST_COLORS.a }} /><b>{td.studentA}</b> {td.aLearns}</span>
        <span><i style={{ background: DIST_COLORS.b }} /><b>{td.studentB}</b> {td.bLearns}</span>
      </div>
      <div className="distbars" id="distBars">
        {s.cand.ids.map((id, k) => (
          <div key={id} className="distrow">
            <div className="disttk">
              <b>{showToken(id)}</b>
              {k === 0 && <span className="disttop1">{td.top1Mark}</span>}
              <small title={td.fullTitle}>{td.fullP(pct(s.cand.pFull[k]))}</small>
            </div>
            <div className="diststack">
              {bar(s.cand.q[k], DIST_COLORS.teacher)}
              {bar(pa[k], DIST_COLORS.a)}
              {bar(pb[k], DIST_COLORS.b)}
            </div>
          </div>
        ))}
      </div>
      <p className="small" style={{ margin: '8px 0 0' }} id="distOutside">{td.outside(pct2(s.cand.outside), s.cand.ids.length, pct2(s.cand.inside))}</p>
      {t1 && <p className="muted small" style={{ margin: '4px 0 0' }}>{td.atT(s.settings.temperature, s.qT.map(pct).join(' / '))}</p>}
    </div>
  )
}

/** A small line chart of students A and B over the updates (SVG, at most ~400 points per line). */
function Curve({ rows, title, hint, get, id }: { rows: HistoryRow[]; title: string; hint: string; get: (r: HistoryRow) => [number, number]; id: string }) {
  const td = useT().dist
  const W = 560, H = 150, L = 46, R = 10, T = 10, B = 22
  const n = rows.length - 1
  const pts = useMemo(() => {
    const every = Math.max(1, Math.ceil(rows.length / 400))
    const pick = rows.filter((_, i) => i % every === 0 || i === rows.length - 1)
    return pick.map(r => ({ step: r.step, v: get(r) }))
  }, [rows, rows.length]) // eslint-disable-line react-hooks/exhaustive-deps
  const max = Math.max(1e-9, ...pts.flatMap(x => x.v.filter(Number.isFinite)))
  const x = (step: number) => L + (n > 0 ? (step / n) * (W - L - R) : 0)
  const y = (v: number) => T + (1 - Math.min(v, max) / max) * (H - T - B)
  const line = (k: 0 | 1) => pts.map((q, i) => `${i ? 'L' : 'M'}${x(q.step).toFixed(1)},${y(q.v[k]).toFixed(1)}`).join('')
  const lastV = get(rows[rows.length - 1])
  return (
    <div className="pn">
      <p className="h">{title}<span>{hint}</span></p>
      <svg className="distcurve" id={id} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: A ${kl4(lastV[0])}, B ${kl4(lastV[1])}`}>
        <line x1={L} y1={H - B} x2={W - R} y2={H - B} className="ax" />
        <line x1={L} y1={T} x2={L} y2={H - B} className="ax" />
        <text x={L - 4} y={T + 8} textAnchor="end">{max >= 10 ? max.toFixed(1) : max.toFixed(3)}</text>
        <text x={L - 4} y={H - B} textAnchor="end">0</text>
        <text x={L} y={H - 6}>0</text>
        <text x={W - R} y={H - 6} textAnchor="end">{td.axis(n)}</text>
        {n > 0 && <>
          <path d={line(0)} fill="none" stroke={DIST_COLORS.a} strokeWidth={2} />
          <path d={line(1)} fill="none" stroke={DIST_COLORS.b} strokeWidth={2} />
        </>}
        {n === 0 && <>
          <circle cx={x(0)} cy={y(lastV[0])} r={3} fill={DIST_COLORS.a} />
          <circle cx={x(0) + 6} cy={y(lastV[1])} r={3} fill={DIST_COLORS.b} />
        </>}
      </svg>
      <p className="muted small" style={{ margin: '4px 0 0' }}>
        <span style={{ color: DIST_COLORS.a }}>■</span> {td.studentA} {kl4(lastV[0])} · <span style={{ color: DIST_COLORS.b }}>■</span> {td.studentB} {kl4(lastV[1])}
      </p>
    </div>
  )
}
