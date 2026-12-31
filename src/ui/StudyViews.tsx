// The four study tabs of the Experiment page: logit attribution, induction heads, input importance (occlusion) and
// residual-stream trajectories. Each tab shows its result twice: as exact numbers (heat maps, tables) and as a 3D
// view of the same numbers (studyScenes.ts). Picking in either one picks in both.
import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import { decodeToken, encode, showToken, stopIds } from '../engine/tokenizer'
import type { ModelDef } from '../engine/models'
import { topParts, type AttribResult } from '../engine/attribution'
import type { InductionResult } from '../engine/induction'
import type { OccludeResult } from '../engine/occlusion'
import type { TrajResult } from '../engine/trajectory'
import type { ExperimentStore } from './experiment'
import { useT } from './i18n'
import { IOI_PROMPT, pct, PromptBox, ResultPane, RunProgress, type OpenDebugger, type PromptState } from './ExperimentView'
import { AttribScene, InductScene, OcclScene, TrajScene, type AttribData, type InductData, type OcclData, type TrajData } from './three/studyScenes'
import type { Hit } from './three/scene3d'
import { log } from '../log'
import { answerToken } from './answerToken'

export const EIFFEL = 'The Eiffel Tower is in the city of'

export type TabProps = { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }

export const sgn = (v: number, d = 2) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`
/** A change in percentage points, with more decimals when it is small. */
export const pts = (v: number) => sgn(v, Math.abs(v) >= 1 ? 1 : Math.abs(v) >= 0.01 ? 2 : 3)
/** Blue for positive, red for negative (relative to max). */
export function signBg(v: number, max: number) {
  const a = max > 0 ? Math.min(1, Math.sqrt(Math.abs(v) / max)) : 0
  return v >= 0 ? `rgba(76,141,255,${0.06 + 0.94 * a})` : `rgba(255,90,79,${0.06 + 0.94 * a})`
}
export const yellowBg = (v: number, max: number) => `rgba(255,191,60,${0.05 + 0.95 * (max > 0 ? Math.sqrt(Math.max(0, v) / max) : 0)})`
export const debugSettings = (p: PromptState) => ({ ...p.settings, temperature: 0, maxNewTokens: Math.min(p.settings.maxNewTokens, 10) })

// ---------- shared pieces ----------

/** Run / cancel, Open in Debugger, status and progress. */
export function Bar({ store, run, canRun, runLabel, runTitle, openWhy, onOpen, done, children }: {
  store: ExperimentStore; run: () => void; canRun: boolean; runLabel: string; runTitle: string; openWhy: string | null; onOpen: () => void; done: string; children?: ReactNode
}) {
  const t = useT()
  const ts = t.study
  return (
    <div className="toolbar">
      {store.running
        ? <button className="bt p" onClick={() => store.cancel()}>{t.exp.cancel}</button>
        : <button className="bt p" disabled={!canRun} onClick={run} title={runTitle}>{runLabel}</button>}
      <span className="sep" />
      <span title={openWhy ?? ts.openTitle}><button className="bt dbgbtn" disabled={!!openWhy || store.running} onClick={onOpen}>{t.exp.openDebugger}</button></span>
      {children}
      <span className="status">{store.running ? <>{t.engine(store.phase)}{store.total > 1 ? ` ${Math.min(store.done + 1, store.total)} / ${store.total}` : ''}…</> : done}</span>
      <RunProgress store={store} />
    </div>
  )
}

/** A 3D panel: creates the scene once, then hands it each new data. */
export function Study3D<D, S extends { update(d: D): void; dispose(): void; frameAll(): void; setDrag(m: 'rotate' | 'move'): void }>({ make, data, title, hint, note }: {
  make: (host: HTMLElement, onPick: (h: Hit | null) => void) => S; data: D | null; title: string; hint: string; note?: string
}) {
  const ts = useT().study
  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<S | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (!host.current) return
    // left-drag moves, right-drag turns: the same as the other 3D screens
    try { scene.current = make(host.current, () => { /* set per update through the data's own callbacks */ }); scene.current.setDrag('move') } catch (e) { log.error('experiment', 'WebGL is not available, the 3D view cannot be drawn', e); setFailed(true) }
    return () => { scene.current?.dispose(); scene.current = null }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (data && scene.current) scene.current.update(data) }, [data])
  return (
    <div className="pn study3d-pn">
      <p className="h">{title}<span>{hint}</span></p>
      <div className="study3d">
        <div ref={host} className="study3d-host" />
        {failed && <p className="muted small study3d-msg">{ts.noWebgl}</p>}
        {!data && !failed && <p className="muted small study3d-msg">{ts.empty3d}</p>}
        {data && !failed && <button className="bt study3d-reset" onClick={() => scene.current?.frameAll()}>{ts.resetView}</button>}
      </div>
      {note && <p className="small study3d-note">{note}</p>}
      <p className="muted small" style={{ margin: '6px 0 0' }}>{ts.dragHelp}</p>
    </div>
  )
}

/** The scenes report picks through a callback that must see the latest store; keep it in a ref. */
export function usePick<T extends unknown[]>(fn: (...a: T) => void) {
  const r = useRef(fn)
  r.current = fn
  return useRef((...a: T) => r.current(...a)).current
}

/** Blocks × heads heat map (+ an optional MLP column), cells are buttons. */
export function HeadMap({ values, mlp, color, sel, onPick, cellTitle }: {
  values: number[][]; mlp?: number[]; color: (v: number) => string; sel: { layer: number; head: number } | null
  onPick: (layer: number, head: number) => void; cellTitle: (layer: number, head: number, v: number) => string
}) {
  const L = values.length, H = values[0]?.length ?? 0
  return (
    <div className="pmap" style={{ gridTemplateColumns: `34px repeat(${H}, minmax(14px, 1fr))${mlp ? ' 6px 30px' : ''}` }}>
      <span />
      {Array.from({ length: H }, (_, h) => <i key={h}>{h}</i>)}
      {mlp && <><span /><i>MLP</i></>}
      {Array.from({ length: L }, (_, l) => [
        <i key={'l' + l}>B{l}</i>,
        ...Array.from({ length: H }, (_, h) => (
          <button key={`${l}.${h}`} className={'pc' + (sel?.layer === l && sel.head === h ? ' sel' : '')} style={{ background: color(values[l][h]) }}
            title={cellTitle(l, h, values[l][h])} onClick={() => onPick(l, h)} />
        )),
        ...(mlp ? [<span key={'s' + l} />, <button key={'m' + l} className={'pc' + (sel?.layer === l && sel.head === -1 ? ' sel' : '')} style={{ background: color(mlp[l]) }}
          title={cellTitle(l, -1, mlp[l])} onClick={() => onPick(l, -1)} />] : []),
      ])}
    </div>
  )
}

// ---------- 1. Logit attribution ----------

export function AttrTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.study
  const ta = ts.attr
  const { opts, attr: r } = store
  const ans = answerToken(opts.attrAnswer, p.text, p.useChat), oth = answerToken(opts.attrOther, p.text, p.useChat)
  const settings = { tokens: p.tokens, answer: ans, other: oth }
  const stale = r && JSON.stringify(r.settings) !== JSON.stringify(settings)
  const example = (text: string, answer: string, other: string) => () => { p.setText(text); if (model.chat) p.setMode('raw'); store.setOpts({ attrAnswer: answer, attrOther: other }) }
  const pick = usePick((layer: number, head: number) => store.pickAttr({ layer, head }))
  const data = useMemo<AttribData | null>(() => r && {
    key: `${r.ms}`, heads: r.heads, mlp: r.mlp, sel: store.attrSel,
    tip: (l, h) => `${h < 0 ? ta.mlpName(l) : ta.headName(l, h)} · ${sgn(h < 0 ? r.mlp[l] : r.heads[l][h])}`,
  }, [r, store.attrSel, ta]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <Bar store={store} run={() => store.runAttr(settings)} canRun={!p.empty} runLabel={ta.run} runTitle={ta.runTitle}
        openWhy={p.empty ? t.exp.openNeedPrompt : null} onOpen={() => onOpenDebugger(p.tokens, debugSettings(p), p.roles, null)}
        done={r ? ts.doneIn((r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings>
            <p className="h" style={{ marginTop: 6 }}>{ta.answers}<span>{ta.answersHint}</span></p>
            <div className="ansrow">
              <label>{ta.answer}<input id="attrAnswer" value={opts.attrAnswer} placeholder={ts.auto} spellCheck={false} onChange={e => store.setOpts({ attrAnswer: e.target.value })} /><span className="mn">{ans !== null ? showToken(ans) : ''}</span></label>
              <label>{ta.other}<input id="attrOther" value={opts.attrOther} placeholder={ta.none} spellCheck={false} onChange={e => store.setOpts({ attrOther: e.target.value })} /><span className="mn">{oth !== null ? showToken(oth) : ''}</span></label>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            <button className="sample" onClick={example(IOI_PROMPT, ' Mary', ' John')} title={ta.exampleNote}>“{IOI_PROMPT}” → “ Mary” − “ John”</button>
            <button className="sample" onClick={example(EIFFEL, ' Paris', ' Rome')}>“{EIFFEL}” → “ Paris” − “ Rome”</button>
            {model.id !== 'gpt2' && <p className="muted small" style={{ margin: '4px 0 0' }}>{ts.exampleOther}</p>}
          </PromptBox>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{ta.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="attr" stale={!!stale} has={!!r}>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <AttrResult store={store} r={r} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{ta.wait()}</div></div>}
          <Study3D make={h => new AttribScene(h, hit => { if (hit) pick(hit.pos, hit.head ?? -1) })} data={data} title={ta.title3d} hint={ta.hint3d} />
        </ResultPane>
      </div>
    </>
  )
}

function AttrResult({ store, r }: { store: ExperimentStore; r: AttribResult }) {
  const ts = useT().study
  const ta = ts.attr
  const max = Math.max(...r.heads.flat().map(Math.abs), ...r.mlp.map(Math.abs))
  const a = showToken(r.answer), o = r.other !== null ? showToken(r.other) : null
  const sel = store.attrSel
  const selV = sel ? (sel.head < 0 ? r.mlp[sel.layer] : r.heads[sel.layer]?.[sel.head]) : undefined
  const other = r.normBias + r.attnBias.reduce((x, y) => x + y, 0)
  return (
    <div className="pmaps2">
      <div className="pn">
        <p className="h">{o ? ta.titleDiff(a, o) : ta.titleLogit(a)}<span>{ta.sumLine(r.actual.toFixed(2), r.total.toFixed(2))}</span></p>
        <HeadMap values={r.heads} mlp={r.mlp} color={v => signBg(v, max)} sel={sel} onPick={(layer, head) => store.pickAttr({ layer, head })}
          cellTitle={(l, h, v) => `${h < 0 ? ta.mlpName(l) : ta.headName(l, h)}: ${sgn(v)}`} />
        <div className="leg" style={{ marginTop: 8 }}><span><i style={{ background: '#4c8dff' }} />{ta.legendUp(a)}</span><span><i style={{ background: '#ff5a4f' }} />{ta.legendDown(a)}</span></div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{ta.restLine(sgn(r.embed), sgn(other))}</p>
      </div>
      <div className="pn">
        <p className="h">{ta.topTitle}</p>
        <table className="t5"><tbody>
          {topParts(r, 8).map(x => (
            <tr key={`${x.kind}${x.layer}.${x.head}`} style={{ cursor: x.kind === 'head' || x.kind === 'mlp' ? 'pointer' : undefined }}
              onClick={() => { if (x.kind === 'head' || x.kind === 'mlp') store.pickAttr({ layer: x.layer, head: x.head }) }}>
              <td>{x.kind === 'head' ? ta.headName(x.layer, x.head) : x.kind === 'mlp' ? ta.mlpName(x.layer) : x.kind === 'embed' ? ta.embedName : ta.otherName}</td>
              <td className={'n ' + (x.v >= 0 ? 'up' : 'dn')}>{sgn(x.v)}</td>
            </tr>
          ))}
        </tbody></table>
        <p className="h" style={{ marginTop: 10 }}>{ta.probs}</p>
        <table className="t5"><tbody>
          <tr><td>p({a})</td><td className="n">{pct(r.pAnswer)}</td></tr>
          {o && <tr><td>p({o})</td><td className="n">{pct(r.pOther)}</td></tr>}
        </tbody></table>
        {sel && selV !== undefined && <>
          <p className="h" style={{ marginTop: 10 }}>{ts.picked(sel.head < 0 ? ta.mlpName(sel.layer) : ta.headName(sel.layer, sel.head))}</p>
          <p style={{ margin: '0 0 6px' }}><b className={selV >= 0 ? 'up' : 'dn'}>{sgn(selV)}</b> <span className="muted small">{ta.shareOf(r.total !== 0 ? Math.round((selV / r.total) * 100) : 0)}</span></p>
          {sel.head >= 0 && <button className="bt bt-wrap" onClick={() => store.switchOffHead(sel.layer, sel.head)} title={ts.offTitle}>{ts.switchOff}</button>}
        </>}
      </div>
    </div>
  )
}

// ---------- 2. Induction heads ----------

export function bosId(): number | null {
  return stopIds().find(id => decodeToken(id) === '<|endoftext|>') ?? null
}

export function InductTab({ store, model, onOpenDebugger, p }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.study
  const ti = ts.ind
  const { opts, induct: r, indSel: sel } = store
  const stale = r && (r.settings.length !== opts.indLen || r.settings.seed !== opts.indSeed)
  const pickHead = usePick((layer: number, head: number) => store.pickInduct({ layer, head }))
  const pickPos = usePick((pos: number) => store.pickInductPos(store.indPos === pos ? null : pos))
  const labels = useMemo(() => (r ? r.tokens.map(showToken) : []), [r])
  const data = useMemo<InductData | null>(() => {
    if (!r || !sel) return null
    const rows = r.model.attnProbs(sel.layer)[sel.head]
    return {
      key: `${r.ms}`, labels, start: r.start, n: (r.tokens.length - r.start) / 2, rows, scores: r.induction, sel, selPos: store.indPos,
      tip: (hit: Hit) => hit.pos < 0 ? `${ti.headName(-1 - hit.pos, hit.head ?? 0)} · ${ti.scoreTip(pct(r.induction[-1 - hit.pos][hit.head ?? 0]))}` : `#${hit.pos} “${labels[hit.pos]}”`,
    }
  }, [r, sel, store.indPos, labels, ti])
  const onPick3d = (hit: Hit | null) => { if (!hit) return; if (hit.pos < 0) pickHead(-1 - hit.pos, hit.head ?? 0); else pickPos(hit.pos) }
  const num = (k: 'indLen' | 'indSeed', min: number, max: number) => (
    <input id={k} type="number" min={min} max={max} value={opts[k]} style={{ width: 70, padding: '2px 6px' }}
      onChange={e => store.setOpts({ [k]: Math.min(max, Math.max(0, Math.trunc(+e.target.value) || 0)) })} onBlur={() => { if (opts[k] < min) store.setOpts({ [k]: min }) }} />
  )
  const maxLen = Math.floor((store.weights.config.nCtx - 1) / 2)
  return (
    <>
      <Bar store={store} run={() => store.runInduct(bosId())} canRun runLabel={ti.run} runTitle={ti.runTitle}
        openWhy={!r ? ti.openNeedRun : null} onOpen={() => r && onOpenDebugger(r.tokens, debugSettings(p), null, null)}
        done={r ? ts.doneIn((r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{ti.setup}</p>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
              <label className="muted">{ti.length} {num('indLen', 4, Math.min(200, maxLen))}</label>
              <label className="muted">{ti.seed} {num('indSeed', 0, 99999)}</label>
            </div>
            <p className="muted small" style={{ margin: '8px 0 0' }}>{ti.setupHint(opts.indLen * 2 + (bosId() !== null ? 1 : 0))}</p>
            {model.id !== 'gpt2' && <p className="muted small" style={{ margin: '4px 0 0' }}>{ti.otherModel}</p>}
          </div>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{ti.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="induct" stale={!!stale} has={!!r}>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <InductResult store={store} r={r} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{ti.wait()}</div></div>}
          <Study3D make={h => new InductScene(h, onPick3d)} data={data} title={ti.title3d} hint={ti.hint3d} note={ti.note3d} />
        </ResultPane>
      </div>
    </>
  )
}

function LossChart({ r, off }: { r: InductionResult; off: InductionResult | null }) {
  const ti = useT().study.ind
  const n = r.loss.length
  const mx = Math.max(...r.loss, ...(off?.loss ?? []), 1)
  const W = 600, H = 130
  const path = (a: number[]) => a.map((v, i) => `${i ? 'L' : 'M'}${(i / Math.max(1, n - 1)) * W},${H - (v / mx) * (H - 8)}`).join('')
  const half = ((r.tokens.length - r.start) / 2 - 1) / Math.max(1, n - 1) * W
  return (
    <div>
      <svg className="losschart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={ti.lossTitle}>
        <line x1={half} y1={0} x2={half} y2={H} stroke="#ffbf3c" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
        {off && <path d={path(off.loss)} fill="none" stroke="#ff5a4f" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
        <path d={path(r.loss)} fill="none" stroke="#4c8dff" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="lossaxis"><span>{ti.firstCopy}</span><span>{ti.secondCopy}</span></div>
    </div>
  )
}

function InductResult({ store, r }: { store: ExperimentStore; r: InductionResult }) {
  const ts = useT().study
  const ti = ts.ind
  const sel = store.indSel
  const off = store.inductOff && store.inductOff.r.settings.seed === r.settings.seed && store.inductOff.r.settings.length === r.settings.length ? store.inductOff : null
  // scores are shares of attention (0 … 1): one fixed scale, so maps of different runs compare
  const maxI = 1, maxP = 1
  return (
    <>
      <div className="pn">
        <p className="h">{ti.lossTitle}<span>{ti.lossLine(r.meanFirst.toFixed(2), r.meanSecond.toFixed(2))}</span></p>
        <LossChart r={r} off={off?.r ?? null} />
        <div className="leg"><span><i style={{ background: '#4c8dff' }} />{ti.lossAll}</span>{off && <span><i style={{ background: '#ff5a4f' }} />{ti.lossOff(ti.headName(off.head.layer, off.head.head), off.r.meanSecond.toFixed(2))}</span>}</div>
      </div>
      <div className="pmaps2">
        <div className="pn">
          <p className="h">{ti.indTitle}<span>{ti.indHint}</span></p>
          <HeadMap values={r.induction} color={v => yellowBg(v, maxI)} sel={sel} onPick={(layer, head) => store.pickInduct({ layer, head })}
            cellTitle={(l, h, v) => `${ti.headName(l, h)}: ${pct(v)}`} />
          <p className="h" style={{ marginTop: 10 }}>{ti.prevTitle}<span>{ti.prevHint}</span></p>
          <HeadMap values={r.prevToken} color={v => yellowBg(v, maxP)} sel={sel} onPick={(layer, head) => store.pickInduct({ layer, head })}
            cellTitle={(l, h, v) => `${ti.headName(l, h)}: ${pct(v)}`} />
        </div>
        <div className="pn">
          <p className="h">{ti.topTitle}</p>
          <table className="t5"><thead><tr><th>{ti.head}</th><th className="n">{ti.indCol}</th><th className="n">{ti.prevCol}</th></tr></thead><tbody>
            {r.induction.flatMap((row, l) => row.map((v, h) => ({ l, h, v }))).sort((a, b) => b.v - a.v).slice(0, 6).map(x => (
              <tr key={`${x.l}.${x.h}`} style={{ cursor: 'pointer' }} className={sel?.layer === x.l && sel.head === x.h ? 'on' : ''} onClick={() => store.pickInduct({ layer: x.l, head: x.h })}>
                <td>{ti.headName(x.l, x.h)}</td><td className="n">{pct(x.v)}</td><td className="n">{pct(r.prevToken[x.l][x.h])}</td>
              </tr>
            ))}
          </tbody></table>
          {sel && <>
            <p className="h" style={{ marginTop: 10 }}>{ts.picked(ti.headName(sel.layer, sel.head))}</p>
            <p className="muted small" style={{ margin: '0 0 6px' }}>{ti.pickedLine(pct(r.induction[sel.layer][sel.head]), pct(r.prevToken[sel.layer][sel.head]))}</p>
            <button className="bt bt-wrap" disabled={store.running} onClick={() => store.runInduct(bosId(), sel)} title={ti.offRunTitle}>{ti.offRun}</button>
          </>}
        </div>
      </div>
    </>
  )
}

// ---------- 3. Input importance (occlusion) ----------

export function OcclTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.study
  const to = ts.occ
  const { opts, occl: r } = store
  const ans = answerToken(opts.occAnswer, p.text, p.useChat)
  const positions = useMemo(() => p.tokens.map((_, i) => i).filter(i => !p.roles || p.roles[i] === 'user'), [p.tokens, p.roles])
  const filler = useMemo(() => encode(' ')[0] ?? 0, [p.tokens]) // eslint-disable-line react-hooks/exhaustive-deps
  const settings = { tokens: p.tokens, positions, answer: ans, mode: opts.occMode, filler }
  const stale = r && JSON.stringify(r.settings) !== JSON.stringify(settings)
  const pick = usePick((pos: number) => { if (store.occl?.cells.some(c => c.pos === pos)) store.pickOccl(pos) })
  const labels = useMemo(() => (r ? r.settings.tokens.map(showToken) : []), [r])
  const cell = r && store.occSel !== null ? r.cells.find(c => c.pos === store.occSel) : undefined
  const maxChange = useMemo(() => {
    let m = 0
    if (r) for (const c of r.cells) if (c.change) for (const row of c.change) for (let i = 0; i < row.length; i++) if (i !== c.pos) m = Math.max(m, row[i])
    return m
  }, [r, r?.cells.length]) // eslint-disable-line react-hooks/exhaustive-deps
  const data = useMemo<OcclData | null>(() => r && cell && cell.change ? {
    key: `${r.settings.tokens.join()}|${r.settings.mode}`, labels, change: cell.change, occluded: cell.pos, max: maxChange,
    tip: (l, pos) => `${to.cellTip(l === 0 ? to.embedRow : `B${l - 1}`, pos, labels[pos])} · ${(cell.change![l][pos] * 100).toFixed(1)}%`,
  } : null, [r, cell, labels, maxChange, to])
  const example = () => { p.setText(EIFFEL); if (model.chat) p.setMode('raw'); store.setOpts({ occAnswer: '' }) }
  return (
    <>
      <Bar store={store} run={() => store.runOccl(settings)} canRun={!p.empty && positions.length > 0} runLabel={to.run} runTitle={to.runTitle}
        openWhy={!r ? to.openNeedRun : store.occSel === null ? to.pick : null}
        onOpen={() => {
          if (!r || store.occSel === null) return
          const pos = store.occSel
          const toks = r.settings.mode === 'replace' ? r.settings.tokens.map((x, i) => (i === pos ? r.settings.filler : x)) : r.settings.tokens.filter((_, i) => i !== pos)
          onOpenDebugger(toks, debugSettings(p), null, null)
        }}
        done={r ? ts.doneRuns(r.cells.length, (r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings>
            <p className="h" style={{ marginTop: 6 }}>{to.mode}</p>
            <div className="modes" role="radiogroup" aria-label={to.mode}>
              <button className={'bt' + (opts.occMode === 'replace' ? ' on' : '')} role="radio" aria-checked={opts.occMode === 'replace'} title={to.replaceTitle} onClick={() => store.setOpts({ occMode: 'replace' })}>{to.replace}</button>
              <button className={'bt' + (opts.occMode === 'remove' ? ' on' : '')} role="radio" aria-checked={opts.occMode === 'remove'} title={to.removeTitle} onClick={() => store.setOpts({ occMode: 'remove' })}>{to.remove}</button>
            </div>
            <div className="ansrow" style={{ marginTop: 8 }}>
              <label>{to.answer}<input id="occAnswer" value={opts.occAnswer} placeholder={ts.auto} spellCheck={false} onChange={e => store.setOpts({ occAnswer: e.target.value })} /><span className="mn">{ans !== null ? showToken(ans) : ''}</span></label>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            <button className="sample" onClick={example}>“The Eiffel Tower is in the city of”</button>
            {p.roles && <p className="muted small" style={{ margin: '4px 0 0' }}>{to.chatNote}</p>}
          </PromptBox>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{to.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="occl" stale={!!stale} has={!!r} live>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <OcclResult store={store} r={r} labels={labels} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{to.wait()}</div></div>}
          {r && r.settings.mode === 'remove'
            ? <div className="pn"><p className="muted small" style={{ margin: 0 }}>{to.removeNo3d}</p></div>
            : <Study3D make={h => new OcclScene(h, hit => { if (hit) pick(hit.pos) })} data={data} title={to.title3d(cell ? labels[cell.pos] : '')} hint={to.hint3d} />}
        </ResultPane>
      </div>
    </>
  )
}

function OcclResult({ store, r, labels }: { store: ExperimentStore; r: OccludeResult; labels: string[] }) {
  const ts = useT().study
  const to = ts.occ
  const a = showToken(r.answer)
  const maxDrop = Math.max(1e-9, ...r.cells.map(c => Math.abs(r.p - c.p)))
  const sel = r.cells.find(c => c.pos === store.occSel)
  return (
    <div className="pmaps2">
      <div className="pn">
        <p className="h">{to.title(a)}<span>{to.baseLine(pct(r.p))}</span></p>
        <div className="occchips">
          {labels.map((lb, i) => {
            const c = r.cells.find(x => x.pos === i)
            const d = c ? c.p - r.p : 0
            const st = c ? { background: d <= 0 ? `rgba(255,90,79,${0.08 + 0.85 * Math.sqrt(-d / maxDrop)})` : `rgba(76,141,255,${0.08 + 0.85 * Math.sqrt(d / maxDrop)})` } : undefined
            return (
              <button key={i} className={'occ' + (c ? '' : ' skip') + (store.occSel === i ? ' sel' : '')} style={st} disabled={!c} onClick={() => store.pickOccl(i)}
                title={c ? to.chipTitle(lb, pct(c.p), pts(d * 100)) : to.notTried}>
                <b>{lb}</b>{c && <small>{pts(d * 100)}</small>}
              </button>
            )
          })}
        </div>
        <div className="leg" style={{ marginTop: 6 }}><span><i style={{ background: '#ff5a4f' }} />{to.legendDown(a)}</span><span><i style={{ background: '#4c8dff' }} />{to.legendUp(a)}</span></div>
      </div>
      <div className="pn">
        <p className="h">{to.rankTitle}</p>
        <table className="t5"><thead><tr><th>{to.colToken}</th><th className="n">p({a})</th><th className="n">{to.colDiff}</th></tr></thead><tbody>
          {[...r.cells].sort((x, y) => x.p - y.p).slice(0, 8).map(c => (
            <tr key={c.pos} style={{ cursor: 'pointer' }} className={store.occSel === c.pos ? 'on' : ''} onClick={() => store.pickOccl(c.pos)}>
              <td>#{c.pos} {labels[c.pos]}</td><td className="n">{pct(c.p)}</td><td className={'n ' + (c.p < r.p ? 'dn' : 'up')}>{pts((c.p - r.p) * 100)}</td>
            </tr>
          ))}
        </tbody></table>
        {sel && <>
          <p className="h" style={{ marginTop: 10 }}>{ts.picked(`#${sel.pos} ${labels[sel.pos]}`)}</p>
          <table className="t5"><tbody>{sel.top.map(x => <tr key={x.id}><td>{showToken(x.id)}</td><td className="n">{pct(x.p)}</td></tr>)}</tbody></table>
        </>}
      </div>
    </div>
  )
}

// ---------- 4. Residual-stream trajectories ----------

const PATH_COLORS = ['#4c8dff', '#ff5a4f']

export function TrajTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.study
  const tt = ts.traj
  const { opts, traj: r } = store
  const tokB = useMemo(() => (opts.trajB.trim() ? p.toTokens(opts.trajB) : []), [opts.trajB, p.useChat]) // eslint-disable-line react-hooks/exhaustive-deps
  const prompts = opts.trajWhich === 'all' || !tokB.length ? [p.tokens] : [p.tokens, tokB]
  const settings = { prompts, which: opts.trajWhich, normalized: opts.trajNorm }
  const dir = store.trajDir
  // the overlay counts as a setting: a run without it (or with another one) is stale
  const stale = r && (JSON.stringify(r.settings) !== JSON.stringify(settings) || (r.dir?.label ?? null) !== (dir?.label ?? null) || (r.dir?.layer ?? null) !== (dir?.layer ?? null))
  const pick = usePick((i: number | null) => store.pickTraj(i))
  const data = useMemo<TrajData | null>(() => {
    if (!r) return null
    const groups = new Map<string, number[]>()
    r.points.forEach((pt, i) => { const k = `${pt.prompt}:${pt.pos}`; if (!groups.has(k)) groups.set(k, []); groups.get(k)!.push(i) })
    const all = r.settings.which === 'all'
    const T = r.settings.prompts[0].length
    const paths = [...groups.entries()].map(([k, pts]) => {
      const [pr, pos] = k.split(':').map(Number)
      const color = all ? `hsl(${210 - 200 * (T > 1 ? pos / (T - 1) : 1)}, 80%, 62%)` : PATH_COLORS[pr]
      return { pts, color, label: all ? showToken(r.settings.prompts[0][pos]) : pr === 0 ? 'A' : 'B' }
    })
    // labels in order of importance (the scene skips one that would overlap an earlier one): the end of each
    // path, then the first point of each run of the same top token along its path
    const marks = new Map<number, string>()
    for (const { pts } of paths) { const i = pts[pts.length - 1], pt = r.points[i]; if (pt?.lens) marks.set(i, showToken(pt.lens.id)) }
    // (not on the embedding: the lens there only echoes the input token through the tied embedding)
    for (const { pts } of paths) pts.forEach((i, s) => {
      const id = r.points[i].lens?.id, prev = s > 0 ? r.points[pts[s - 1]].lens?.id : undefined
      if (s > 0 && id !== undefined && id !== prev && !marks.has(i)) marks.set(i, showToken(id))
    })
    return {
      key: `${r.ms}`, paths, xyz: r.points.map(pt => pt.xyz), marks, start: tt.start, end: tt.end, sel: store.trajSel,
      dir: r.dir ? { a: r.dir.a, b: r.dir.b, nameA: r.dir.nameA, nameB: r.dir.nameB, side: r.dir.side } : null,
      tip: i => { const pt = r.points[i]; return `${pt.prompt ? 'B' : 'A'} #${pt.pos} · ${pt.layer === 0 ? tt.embed : tt.after(pt.layer - 1)}${pt.lens ? ` · ${showToken(pt.lens.id)} ${pct(pt.lens.p)}` : ''}` },
    }
  }, [r, store.trajSel, tt])
  const example = () => { p.setText('The capital of France is'); if (model.chat) p.setMode('raw'); store.setOpts({ trajB: 'The capital of Japan is', trajWhich: 'last' }) }
  return (
    <>
      <Bar store={store} run={() => store.runTraj(settings)} canRun={!p.empty} runLabel={tt.run} runTitle={tt.runTitle}
        openWhy={p.empty ? t.exp.openNeedPrompt : null} onOpen={() => onOpenDebugger(p.tokens, debugSettings(p), p.roles, null)}
        done={r ? ts.doneIn((r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings title={tt.promptA}>
            <p className="h" style={{ marginTop: 6 }}>{tt.promptB}<span>{tt.promptBHint}</span></p>
            <textarea id="trajB" className="expprompt small" value={opts.trajB} spellCheck={false} disabled={opts.trajWhich === 'all'} onChange={e => store.setOpts({ trajB: e.target.value })} />
            <p className="h">{tt.which}</p>
            <div className="modes" role="radiogroup" aria-label={tt.which}>
              <button className={'bt' + (opts.trajWhich === 'last' ? ' on' : '')} role="radio" aria-checked={opts.trajWhich === 'last'} onClick={() => store.setOpts({ trajWhich: 'last' })}>{tt.last}</button>
              <button className={'bt' + (opts.trajWhich === 'all' ? ' on' : '')} role="radio" aria-checked={opts.trajWhich === 'all'} title={tt.allTitle} onClick={() => store.setOpts({ trajWhich: 'all' })}>{tt.all}</button>
            </div>
            <button className={'bt' + (opts.trajNorm ? ' on' : '')} style={{ marginTop: 6 }} aria-pressed={opts.trajNorm} title={tt.normTitle} onClick={() => store.setOpts({ trajNorm: !opts.trajNorm })}>{opts.trajNorm ? '✓ ' : ''}{tt.norm}</button>
            {dir && (
              <div className="steerdir" id="trajDir" style={{ marginTop: 10 }}>
                <p className="h">{tt.dirTitle}<span>{tt.dirHint}</span></p>
                <p style={{ margin: '0 0 6px' }}><b>{dir.label}</b> · {dir.layer === 0 ? tt.embed : tt.after(dir.layer - 1)}</p>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button className="bt" disabled={store.running} onClick={() => store.setOpts({ tab: 'dir' })}>{t.steer.dirBack}</button>
                  <button className="bt" disabled={store.running} onClick={() => store.clearTrajDir()}>{tt.dirClear}</button>
                </div>
              </div>
            )}
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            <button className="sample" onClick={example}>“The capital of France is” / “… Japan is”</button>
          </PromptBox>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{tt.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="traj" stale={!!stale} has={!!r}>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <TrajResultView store={store} r={r} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tt.wait()}</div></div>}
          <Study3D make={h => new TrajScene(h, hit => pick(hit ? hit.pos : null))} data={data} title={tt.title3d} hint={tt.hint3d(r ? r.explained.map(x => Math.round(x * 100)).join(' / ') : '—')} note={r?.dir ? `${tt.note3d} ${tt.dirNote(r.dir.nameA, r.dir.nameB)}` : tt.note3d} />
        </ResultPane>
      </div>
    </>
  )
}

function TrajResultView({ store, r }: { store: ExperimentStore; r: TrajResult }) {
  const tt = useT().study.traj
  const lastOf = (pr: number) => r.settings.prompts[pr].length - 1
  const cols = r.settings.which === 'all' ? [0] : r.settings.prompts.map((_, i) => i)
  const nL = store.weights.config.nLayer
  const rows = Array.from({ length: nL + 1 }, (_, l) => l)
  const at = (pr: number, l: number) => r.points.findIndex(pt => pt.prompt === pr && pt.pos === lastOf(pr) && pt.layer === l)
  return (
    <div className="pn">
      <p className="h">{tt.tableTitle}<span>{tt.explained(r.explained.map(x => Math.round(x * 100)).join(' / '))}</span></p>
      <div className="scrollx">
        <table className="t5 trajlens">
          <thead><tr><th>{tt.colLayer}</th>{cols.map(pr => <th key={pr} colSpan={2} style={{ color: r.settings.which === 'all' ? undefined : PATH_COLORS[pr] }}>{cols.length > 1 ? (pr === 0 ? 'A' : 'B') : ''} {tt.colLens}</th>)}<th className="n">{tt.colTurn}</th></tr></thead>
          <tbody>
            {rows.map(l => (
              <tr key={l}>
                <td>{l === 0 ? tt.embed : tt.after(l - 1)}</td>
                {cols.map(pr => {
                  const i = at(pr, l), pt = r.points[i]
                  return [
                    <td key={'t' + pr} className={store.trajSel === i ? 'tg' : ''} style={{ cursor: 'pointer' }} onClick={() => store.pickTraj(i)}>{pt?.lens ? showToken(pt.lens.id) : ''}</td>,
                    <td key={'p' + pr} className="n">{pt?.lens ? pct(pt.lens.p) : ''}</td>,
                  ]
                })}
                <td className="n">{(() => { const pt = r.points[at(0, l)]; return pt && Number.isFinite(pt.turn) ? pt.turn.toFixed(2) : '—' })()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{tt.turnNote}</p>
    </div>
  )
}
