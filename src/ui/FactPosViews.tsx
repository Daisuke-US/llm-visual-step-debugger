// Two tabs of the Experiment page: Factual recall (causal tracing, engine/facts.ts) and Position (engine/position.ts).
// Like the other studies, each shows its result as numbers (maps, tables) and as a 3D view (three/factPosScenes.ts).
import { useMemo, useRef, useSyncExternalStore } from 'react'
import { Info } from './Info'
import { decode, encode, showToken } from '../engine/tokenizer'
import type { ModelDef } from '../engine/models'
import { findSpan, restored, sameTrace, traceRuns, windowOf, TRACE_KINDS, type TraceKind, type TraceResult, type TraceSettings } from '../engine/facts'
import { cleanPositions, positionAngles, ropePairs, wpeShape, type OrderResult, type WordPosResult } from '../engine/position'
import type { ExperimentStore } from './experiment'
import { useT } from './i18n'
import { pct, PromptBox, ResultPane, type OpenDebugger, type PromptState } from './ExperimentView'
import { Bar, Study3D, usePick } from './StudyViews'
import { RopeScene, TraceScene, WpeScene, type RopeData, type TraceData, type WpeData } from './three/factPosScenes'
import { answerToken } from './answerToken'

type TabProps = { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }

const debugSettings = (p: PromptState) => ({ ...p.settings, temperature: 0, maxNewTokens: Math.min(p.settings.maxNewTokens, 10) })

/**
 * Examples of the Factual recall tab: prompt, subject, answer, per model. Checked on the real models with PyTorch
 * (scripts/reference.py prints p(answer), its rank and the traced maps): each model gives the answer as its top token,
 * and the noise lowers it to below 3 %. GPT-2 small: Bill Gates 0.83, Steve Jobs 0.69, Tiger Woods 0.62, iPhone 0.40.
 * SmolLM2: Eiffel Tower 0.97, Japan 0.81, Tiger Woods 0.68, Mount Fuji 0.57.
 */
type FactExample = { text: string; subject: string; answer: string }
export const FACT_EXAMPLES: Record<'gpt2' | 'smollm2', FactExample[]> = {
  gpt2: [
    { text: 'Bill Gates was the founder of', subject: 'Bill Gates', answer: ' Microsoft' },
    { text: 'Steve Jobs was the founder of', subject: 'Steve Jobs', answer: ' Apple' },
    { text: 'Tiger Woods plays the sport of', subject: 'Tiger Woods', answer: ' golf' },
    { text: 'The iPhone is made by', subject: 'iPhone', answer: ' Apple' },
  ],
  smollm2: [
    { text: 'The Eiffel Tower is located in the city of', subject: 'Eiffel Tower', answer: ' Paris' },
    { text: 'The capital of Japan is the city of', subject: 'Japan', answer: ' Tokyo' },
    { text: 'Tiger Woods plays the sport of', subject: 'Tiger Woods', answer: ' golf' },
    { text: 'Mount Fuji is located in the country of', subject: 'Mount Fuji', answer: ' Japan' },
  ],
}
export const factExamples = (id: string): FactExample[] => (id === 'gpt2' ? FACT_EXAMPLES.gpt2 : FACT_EXAMPLES.smollm2)

/** Examples of the word-order test: the same words in two orders. */
export const ORDER_EXAMPLES: [string, string][] = [
  ['Mary gave John a book. The book now belongs to', 'John gave Mary a book. The book now belongs to'],
  ['The dog bit the man. The one who got hurt was the', 'The man bit the dog. The one who got hurt was the'],
  ['The cat chased the mouse. The animal that ran away was the', 'The mouse chased the cat. The animal that ran away was the'],
]

/** Colour of a share of the answer restored: dark → yellow → red (the same scale as the 3D terrain). */
function shareBg(v: number | null): string {
  if (v === null) return '#161c28'
  if (!Number.isFinite(v) || v <= 0.01) return '#26314a'
  const t = Math.min(1, v)
  const mix = (a: number[], b: number[], u: number) => a.map((x, i) => Math.round(x + (b[i] - x) * u))
  const c = t < 0.5 ? mix([59, 77, 122], [255, 191, 60], t / 0.5) : mix([255, 191, 60], [255, 90, 79], (t - 0.5) / 0.5)
  return `rgb(${c.join(',')})`
}

/** Colour of a cosine similarity (1 = bright blue, 0 or less = dark). */
const cosBg = (v: number) => `rgba(76,141,255,${Number.isFinite(v) ? Math.max(0.04, Math.min(1, v)) ** 2 : 0})`

// ---------- Factual recall ----------

/** The prompt's tokens as chips; press and drag (or shift-click) to pick the subject. */
function SubjectPicker({ tokens, span, onPick }: { tokens: number[]; span: [number, number] | null; onPick: (a: number, b: number) => void }) {
  const tf = useT().fact
  const drag = useRef<number | null>(null)
  const anchor = useRef<number | null>(null)
  const set = (a: number, b: number) => onPick(Math.min(a, b), Math.max(a, b) + 1)
  return (
    <div className="chips subjpick" role="group" aria-label={tf.subjectPick} onPointerLeave={() => { drag.current = null }} onPointerUp={() => { drag.current = null }}>
      {tokens.map((id, i) => {
        const on = !!span && i >= span[0] && i < span[1]
        return (
          <button key={i} className={'chip' + (on ? ' subj' : '')} aria-pressed={on} title={tf.subjectChip}
            onPointerDown={e => {
              e.preventDefault()
              if (e.shiftKey && anchor.current !== null) { set(anchor.current, i); return }
              anchor.current = i; drag.current = i; set(i, i)
            }}
            onPointerEnter={() => { if (drag.current !== null) set(drag.current, i) }}
            onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (e.shiftKey && anchor.current !== null) set(anchor.current, i); else { anchor.current = i; set(i, i) } } }}>
            <b>{showToken(id)}</b><small>{i}</small>
          </button>
        )
      })}
    </div>
  )
}

export function FactTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const tf = t.fact
  const ts = t.study
  const { opts, fact: r } = store
  const nLayer = store.weights.config.nLayer
  const span = useMemo(() => findSpan(p.tokens, opts.factSubject, decode), [p.tokens, opts.factSubject])
  const ans = answerToken(opts.factAnswer, p.text, p.useChat)
  const settings: TraceSettings | null = span && { tokens: p.tokens, subject: span, answer: ans, samples: opts.factSamples, window: opts.factWindow, noise: 3, seed: 1 }
  const stale = !!r && (!settings || !sameTrace(r.settings, settings))
  const kind = opts.factKind
  const kindDone = !!r && !stale && !!r.grid[kind]
  const runs = settings ? traceRuns(settings, nLayer) : 0
  const example = (x: FactExample) => () => { p.setText(x.text); if (model.chat) p.setMode('raw'); store.setOpts({ factSubject: x.subject, factAnswer: x.answer }) }
  const pick = usePick((pos: number, layer: number) => store.pickFact({ pos, layer }))
  const labels = useMemo(() => (r ? r.settings.tokens.map(showToken) : []), [r])
  const grid = r?.grid[kind] ?? null
  const data = useMemo<TraceData | null>(() => {
    if (!r || !grid) return null
    const share = grid.map(row => row.map(v => (v === null ? NaN : restored(r, v))))
    return {
      key: `${r.settings.tokens.join()}|${kind}|${r.settings.subject.join()}`, labels, share, subject: r.settings.subject, sel: store.factSel,
      tip: (pos, layer) => { const v = grid[pos]?.[layer]; return `${tf.cellName(kind, layer, windowOf(layer, r.settings.window, nLayer), labels[pos], pos)}${v !== null && v !== undefined ? ` · p ${pct(v)} · ${tf.back(Math.round(restored(r, v) * 100))}` : ''}` },
    }
  }, [r, grid, r?.runs, kind, store.factSel, labels, tf, nLayer]) // eslint-disable-line react-hooks/exhaustive-deps
  const setNum = (k: 'factSamples', min: number, max: number) => (
    <input id={k} type="number" min={min} max={max} value={opts[k]} style={{ width: 60, padding: '2px 6px' }}
      onChange={e => store.setOpts({ [k]: Math.min(max, Math.max(0, Math.trunc(+e.target.value) || 0)) })} onBlur={() => { if (opts[k] < min) store.setOpts({ [k]: min }) }} />
  )
  return (
    <>
      <Bar store={store} run={() => settings && store.runFact(settings, kind)} canRun={!!settings && !p.empty && opts.factSamples >= 1} runLabel={tf.run(tf.kinds[kind])}
        runTitle={tf.runTitle(runs)} openWhy={p.empty ? t.exp.openNeedPrompt : null} onOpen={() => onOpenDebugger(p.tokens, debugSettings(p), p.roles, null)}
        done={r && !stale ? ts.doneRuns(r.runs, (r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings noChips>
            <p className="h" style={{ marginTop: 6 }}>{tf.subject}<span>{tf.subjectHint}</span></p>
            <SubjectPicker tokens={p.tokens} span={span} onPick={(a, b) => store.setOpts({ factSubject: decode(p.tokens.slice(a, b)) })} />
            <p className="muted small" style={{ margin: '4px 0 0' }}>{span ? tf.subjectIs(decode(p.tokens.slice(span[0], span[1])).trim(), span[0], span[1] - 1) : tf.subjectNone}</p>
            <div className="ansrow" style={{ marginTop: 8 }}>
              <label>{tf.answer}<input id="factAnswer" value={opts.factAnswer} placeholder={ts.auto} spellCheck={false} onChange={e => store.setOpts({ factAnswer: e.target.value })} /><span className="mn">{ans !== null ? showToken(ans) : ''}</span></label>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}<span>{tf.exampleHint}</span></p>
            {factExamples(model.id).map(x => <button key={x.text} className="sample" onClick={example(x)}>“{x.text}” → “{x.answer}”</button>)}
          </PromptBox>
          <div className="pn">
            <p className="h">{tf.setup}</p>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
              <label className="muted" title={tf.samplesTitle}>{tf.samples} {setNum('factSamples', 1, 10)}</label>
              <span className="muted" title={tf.windowTitle}>{tf.window}</span>
              <span className="modes" role="radiogroup" aria-label={tf.window} style={{ margin: 0 }}>
                {[1, 3].map(w => <button key={w} role="radio" aria-checked={opts.factWindow === w} className={'bt' + (opts.factWindow === w ? ' on' : '')} title={tf.windowTitle} onClick={() => store.setOpts({ factWindow: w })}>{tf.windowN(w)}</button>)}
              </span>
            </div>
            <p className="muted small" style={{ margin: '8px 0 0' }}>{tf.runsLine(p.tokens.length - (span?.[0] ?? 0), nLayer, opts.factSamples, runs)}</p>
          </div>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{tf.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="fact" stale={!!stale} has={!!r} live>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <FactResult store={store} r={r} kindDone={kindDone || store.running} labels={labels} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tf.wait()}</div></div>}
          <Study3D make={h => new TraceScene(h, hit => { if (hit) pick(hit.pos, hit.head ?? 0) })} data={data} title={tf.title3d(tf.kinds[kind])} hint={tf.hint3d} />
        </ResultPane>
      </div>
    </>
  )
}

function FactResult({ store, r, kindDone, labels }: { store: ExperimentStore; r: TraceResult; kindDone: boolean; labels: string[] }) {
  const tf = useT().fact
  const ts = useT().study
  const kind = store.opts.factKind
  const g = r.grid[kind]
  const L = store.weights.config.nLayer
  const [s0, s1] = r.settings.subject
  const a = showToken(r.answer)
  const sel = store.factSel
  const selP = sel && g ? g[sel.pos]?.[sel.layer] ?? null : null
  const lastSubj = s1 - 1
  // direct share of each MLP (logit attribution) next to the MLP restore at the last subject token
  const attr = store.factAttr && store.factAttr.settings.tokens.join() === r.settings.tokens.join() && store.factAttr.answer === r.answer ? store.factAttr : null
  const mlpRow = r.grid.mlp?.[lastSubj] ?? null
  const maxAttr = attr ? Math.max(1e-9, ...attr.mlp.map(Math.abs)) : 1
  return (
    <>
      <div className="pn">
        <p className="h">{tf.title(a)}<span>{tf.probLine(pct(r.pClean), pct(r.pCorrupt), r.settings.samples)}</span></p>
        {r.pClean - r.pCorrupt < 0.02 && <p className="warn small" style={{ margin: '0 0 8px' }}>{tf.weak}</p>}
        <div className="modes" role="radiogroup" aria-label={tf.kindLabel} style={{ marginBottom: 8 }}>
          {TRACE_KINDS.map((k: TraceKind) => (
            <button key={k} role="radio" aria-checked={kind === k} className={'bt' + (kind === k ? ' on' : '')} title={tf.kindTitles[k]} onClick={() => store.setOpts({ factKind: k })}>
              {r.grid[k] ? '✓ ' : ''}{tf.kinds[k]}
            </button>
          ))}
        </div>
        {g && kindDone ? <>
          <div className="pmap factmap" style={{ gridTemplateColumns: `minmax(60px, 120px) repeat(${L}, minmax(14px, 1fr))` }}>
            <span />
            {Array.from({ length: L }, (_, l) => <i key={l}>{l}</i>)}
            {g.map((row, pos) => [
              <i key={'t' + pos} className={'ftok' + (pos >= s0 && pos < s1 ? ' subj' : '')} title={`#${pos}`}>{labels[pos]}{pos >= s0 && pos < s1 ? '*' : ''}</i>,
              ...row.map((v, l) => (
                <button key={pos + '.' + l} className={'pc' + (v === null ? ' wait' : '') + (sel?.pos === pos && sel.layer === l ? ' sel' : '')} disabled={v === null}
                  style={{ background: shareBg(v === null ? null : restored(r, v)) }}
                  title={v === null ? '' : `${tf.cellName(kind, l, windowOf(l, r.settings.window, L), labels[pos], pos)} · p ${pct(v)} · ${tf.back(Math.round(restored(r, v) * 100))}`}
                  onClick={() => store.pickFact({ pos, layer: l })} />
              )),
            ])}
          </div>
          <div className="pscale"><span>0%</span><i style={{ background: 'linear-gradient(90deg, #26314a, #3b4d7a, #ffbf3c, #ff5a4f)' }} /><span>{tf.allBack}</span></div>
          <p className="muted small" style={{ margin: '6px 0 0' }}>{tf.mapNote(kind === 'resid' ? 1 : r.settings.window)}</p>
        </> : <p className="muted">{tf.notRun(tf.kinds[kind])}</p>}
        {sel && selP !== null && <>
          <p className="h" style={{ marginTop: 10 }}>{ts.picked(tf.cellName(kind, sel.layer, windowOf(sel.layer, r.settings.window, L), labels[sel.pos] ?? '', sel.pos))}</p>
          <p style={{ margin: 0 }}><b>p {pct(selP)}</b> <span className="muted small">{tf.back(Math.round(restored(r, selP) * 100))}</span></p>
        </>}
      </div>
      <div className="pn">
        <p className="h">{tf.cmpTitle}<span>{tf.cmpHint(labels[lastSubj] ?? '')}</span></p>
        <div className="factcmp" style={{ gridTemplateColumns: `minmax(90px, 160px) repeat(${L}, minmax(12px, 1fr))` }}>
          <span />
          {Array.from({ length: L }, (_, l) => <i key={l}>{l}</i>)}
          <span className="lab">{tf.cmpRestore}</span>
          {Array.from({ length: L }, (_, l) => { const v = mlpRow?.[l]; const sh = v === null || v === undefined ? NaN : restored(r, v); return <span key={'r' + l} className="bar" title={Number.isFinite(sh) ? tf.back(Math.round(sh * 100)) : ''}><i style={{ height: `${Number.isFinite(sh) ? Math.max(2, Math.min(100, sh * 100)) : 0}%`, background: '#ffbf3c' }} /></span> })}
          <span className="lab">{tf.cmpDirect}</span>
          {Array.from({ length: L }, (_, l) => { const v = attr?.mlp[l]; return <span key={'d' + l} className="bar" title={v !== undefined ? `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}` : ''}><i style={{ height: `${v !== undefined ? Math.max(2, (Math.abs(v) / maxAttr) * 100) : 0}%`, background: v !== undefined && v < 0 ? '#ff5a4f' : '#4c8dff' }} /></span> })}
        </div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{mlpRow ? tf.cmpNote : tf.cmpNeedMlp}</p>
      </div>
    </>
  )
}

// ---------- Position ----------

/** Positions typed as "2, 8, 16". */
export const parsePositions = (s: string) => s.split(/[^\d]+/).filter(Boolean).map(Number)

export function PosTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const tp = t.pos
  const ts = t.study
  const { opts, posWord: rw, posOrder: ro } = store
  const cfg = store.weights.config
  const word = useMemo(() => encode(opts.posWord), [opts.posWord])
  const filler = useMemo(() => encode(opts.posFiller), [opts.posFiller])
  const positions = useMemo(() => cleanPositions(parsePositions(opts.posList), Math.max(1, word.length), cfg.nCtx), [opts.posList, word.length, cfg.nCtx])
  const ta = useMemo(() => encode(opts.posA), [opts.posA]), tb = useMemo(() => encode(opts.posB), [opts.posB])
  const sA = { word, filler, positions }, sB = { a: ta, b: tb }
  const stale = (!!rw && JSON.stringify(rw.settings) !== JSON.stringify(sA)) || (!!ro && JSON.stringify(ro.settings) !== JSON.stringify(sB))
  const canRun = word.length > 0 && filler.length > 0 && positions.length >= 2 && ta.length > 0 && tb.length > 0
  const isGpt2 = cfg.arch === 'gpt2'
  const marks = rw ? rw.settings.positions.map(x => x + rw.settings.word.length - 1) : positions.map(x => x + Math.max(1, word.length) - 1)
  const pickW = usePick((i: number) => { const k = rw?.settings.positions.findIndex(x => x + rw.settings.word.length - 1 === i) ?? -1; if (k >= 0) store.pickPos(k) })
  const wpe = useMemo<WpeData | null>(() => {
    if (!isGpt2) return null
    const sh = wpeShape(store.weights)
    if (!sh) return null
    return {
      key: 'wpe', xyz: sh.xyz, marks, axis: a => `PC${a}`, posLabel: x => `#${x}`,
      tip: x => tp.wpeTip(x, Math.round(sh.explained.reduce((a, b) => a + b, 0) * 100)),
    }
  }, [isGpt2, store.weights, marks.join(), tp]) // eslint-disable-line react-hooks/exhaustive-deps
  const rope = useMemo<RopeData | null>(() => {
    if (isGpt2) return null
    const count = 256
    const pairs = positionAngles(store.weights, ropePairs(cfg.headDim), count)
    return {
      key: 'rope', marks: marks.filter(x => x < count), posLabel: x => `#${x}`,
      pairs: pairs.map(x => ({ title: tp.ropePair(x.pair, x.period), angles: x.angles })),
      tip: (k, x) => tp.ropeTip(pairs[k].pair, x, Math.round(((pairs[k].angles[x] * 180) / Math.PI) % 360)),
    }
  }, [isGpt2, store.weights, cfg.headDim, marks.join(), tp]) // eslint-disable-line react-hooks/exhaustive-deps
  const openPrompt = rw && store.posSel !== null ? rw.prompts[store.posSel] : ta
  return (
    <>
      <Bar store={store} run={() => store.runPos(sA, sB)} canRun={canRun} runLabel={tp.run} runTitle={tp.runTitle(positions.length + 2)}
        openWhy={!openPrompt.length ? t.exp.openNeedPrompt : null} onOpen={() => onOpenDebugger(openPrompt, debugSettings(p), null, null)}
        done={rw && ro ? ts.doneRuns(rw.prompts.length + 2, ((rw.ms + ro.ms) / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{tp.aTitle}<span>{tp.aHint}</span></p>
            <div className="ansrow">
              <label>{tp.word}<input id="posWord" value={opts.posWord} spellCheck={false} onChange={e => store.setOpts({ posWord: e.target.value })} /><span className="mn">{word.map(showToken).join('·')}</span></label>
              <label>{tp.positions}<input id="posList" value={opts.posList} spellCheck={false} onChange={e => store.setOpts({ posList: e.target.value })} /><span className="mn">{positions.length}</span></label>
            </div>
            <p className="h" style={{ marginTop: 8 }}>{tp.filler}<span>{tp.fillerHint(filler.length)}</span></p>
            <textarea id="posFiller" className="expprompt small" value={opts.posFiller} spellCheck={false} onChange={e => store.setOpts({ posFiller: e.target.value })} />
            <button className="sample" onClick={() => store.setOpts({ posFiller: ' the' })}>{tp.fillerThe}</button>
            <button className="sample" onClick={() => store.setOpts({ posFiller: ' The weather was nice, so we walked along the river and talked about many things before dinner.' })}>{tp.fillerText}</button>
            {positions.length < 2 && <p className="warn small" style={{ margin: '4px 0 0' }}>{tp.needTwo(cfg.nCtx)}</p>}
          </div>
          <div className="pn">
            <p className="h">{tp.bTitle}<span>{tp.bHint}</span></p>
            <label className="muted small" htmlFor="posA">A</label>
            <textarea id="posA" className="expprompt small" value={opts.posA} spellCheck={false} onChange={e => store.setOpts({ posA: e.target.value })} />
            <label className="muted small" htmlFor="posB">B</label>
            <textarea id="posB" className="expprompt small" value={opts.posB} spellCheck={false} onChange={e => store.setOpts({ posB: e.target.value })} />
            <p className="h" style={{ marginTop: 6 }}>{t.exp.example}</p>
            {ORDER_EXAMPLES.map(([a, b]) => <button key={a} className="sample" onClick={() => store.setOpts({ posA: a, posB: b })}>“{a}” / “{b}”</button>)}
            {model.chat && <p className="muted small" style={{ margin: '4px 0 0' }}>{tp.rawNote}</p>}
          </div>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{tp.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="pos" stale={!!stale} has={!!rw}>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {rw ? <WordPosView store={store} r={rw} isGpt2={isGpt2} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tp.wait()}</div></div>}
          {ro && <OrderView r={ro} nLayer={cfg.nLayer} />}
          {isGpt2
            ? <Study3D make={h => new WpeScene(h, hit => { if (hit) pickW(hit.pos) })} data={wpe} title={tp.wpeTitle} hint={tp.wpeHint(Math.round((wpeShape(store.weights)?.explained.reduce((a, b) => a + b, 0) ?? 0) * 100))} note={tp.wpeNote} />
            : <Study3D make={h => new RopeScene(h, () => { /* tooltips only */ })} data={rope} title={tp.ropeTitle} hint={tp.ropeHint(cfg.ropeTheta)} note={tp.ropeNote} />}
        </ResultPane>
      </div>
    </>
  )
}

function WordPosView({ store, r, isGpt2 }: { store: ExperimentStore; r: WordPosResult; isGpt2: boolean }) {
  const tp = useT().pos
  const L1 = r.cos[0]?.length ?? 0
  const nums = L1 <= 16
  const w = r.settings.word.map(showToken).join('')
  return (
    <div className="pn">
      <p className="h">{tp.aResult(w, r.settings.positions[0])} <Info k="cosine" /><span>{tp.aResultHint}</span></p>
      <div className="scrollx">
        <div className="pmap posmap" style={{ gridTemplateColumns: `52px repeat(${L1}, minmax(${nums ? 30 : 14}px, 1fr)) minmax(70px, auto)` }}>
          <span />
          {Array.from({ length: L1 }, (_, l) => <i key={l}>{l === 0 ? tp.emb : `B${l - 1}`}</i>)}
          <i>{tp.next}</i>
          {r.cos.map((row, i) => [
            <button key={'p' + i} className={'posrow' + (store.posSel === i ? ' on' : '')} onClick={() => store.pickPos(i)} title={tp.rowTitle(r.settings.positions[i])}>#{r.settings.positions[i]}</button>,
            ...row.map((v, l) => <span key={i + '.' + l} className={'pcell' + (store.posSel === i ? ' on' : '')} style={{ background: cosBg(v) }} title={`#${r.settings.positions[i]} · ${l === 0 ? tp.emb : `B${l - 1}`} · cos ${v.toFixed(3)} · |x| ${r.norms[i][l].toFixed(1)}`}>{nums ? v.toFixed(2) : ''}</span>),
            <span key={'n' + i} className="pnext">{r.next[i][0] ? `${showToken(r.next[i][0].id)} ${pct(r.next[i][0].p)}` : ''}</span>,
          ])}
        </div>
      </div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{isGpt2 ? tp.aNoteGpt2 : tp.aNoteRope}</p>
      {store.posSel !== null && r.prompts[store.posSel] && <p className="muted small mono" style={{ margin: '6px 0 0', whiteSpace: 'pre-wrap' }}>{tp.promptOf(r.settings.positions[store.posSel])} “{decode(r.prompts[store.posSel])}”</p>}
    </div>
  )
}

function OrderView({ r, nLayer }: { r: OrderResult; nLayer: number }) {
  const tp = useT().pos
  const W = 600, H = 110
  const n = r.cos.length
  const lo = Math.min(0, ...r.cos.filter(Number.isFinite))
  const y = (v: number) => H - 8 - ((v - lo) / (1 - lo || 1)) * (H - 16)
  const path = r.cos.map((v, i) => `${i ? 'L' : 'M'}${(i / Math.max(1, n - 1)) * W},${y(Number.isFinite(v) ? v : 0)}`).join('')
  const firstApart = r.cos.findIndex(v => v < 0.99)
  return (
    <div className="pmaps2">
      <div className="pn">
        <p className="h">{tp.bResult}<span>{r.sameTokens ? tp.sameWords : tp.notSameWords}</span></p>
        <table className="t5"><thead><tr><th>#</th><th>A</th><th className="n">p</th><th>B</th><th className="n">p</th></tr></thead><tbody>
          {r.topA.map((x, i) => <tr key={i}><td>{i + 1}</td><td>{showToken(x.id)}</td><td className="n">{pct(x.p)}</td><td>{showToken(r.topB[i].id)}</td><td className="n">{pct(r.topB[i].p)}</td></tr>)}
        </tbody></table>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{tp.cross(showToken(r.topA[0].id), pct(r.cross[0]), showToken(r.topB[0].id), pct(r.cross[1]))}</p>
      </div>
      <div className="pn">
        <p className="h">{tp.cosTitle}</p>
        <svg className="losschart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={tp.cosTitle} style={{ height: 110 }}>
          <line x1={0} x2={W} y1={y(1)} y2={y(1)} stroke="#3a4660" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
          <path d={path} fill="none" stroke="#4c8dff" strokeWidth={2} vectorEffect="non-scaling-stroke" />
        </svg>
        <div className="lossaxis"><span>{tp.emb}</span><span style={{ textAlign: 'right' }}>B{nLayer - 1}</span></div>
        <p className="muted small" style={{ margin: '4px 0 0' }}>{tp.cosNote(r.cos[n - 1].toFixed(3), firstApart < 0 ? null : firstApart === 0 ? tp.emb : `B${firstApart - 1}`)}</p>
      </div>
    </div>
  )
}
