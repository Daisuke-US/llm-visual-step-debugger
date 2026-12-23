// Filter view: which parts ("filters") made the output word.
// - EffectSide: the switch "Colour by effect" and what the scores are measured against (left panel).
// - EffectCard: the parts that pushed the word up or down most, and the check that the scores add up (right panel).
// - EffectTable (③ Breakdown): blocks × heads table of scores, and below it the "switch off to check" table.
// - PartCard: the part picked in the table (right panel), with the tokens a head read most.
import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import type { Session } from '../engine/session'
import { showToken } from '../engine/tokenizer'
import { checkParts, ranked, readLogits, scoreOf, verdict, NEGLIGIBLE, type Attribution, type CheckControl, type CheckResult, type OffMode, type PartRef, type Target, type Verdict } from '../engine/filterEffect'
import { useT } from './i18n'
import { log } from '../log'

export const UP = '#2fc47a'
export const DOWN = '#b07cff'

/** "+2.4", "−1.3", "±0.0" (one decimal; two below 1 so small models still show something). */
export function signed(v: number): string {
  const a = Math.abs(v)
  const s = a >= 1 ? a.toFixed(1) : a.toFixed(2)
  if (Number(s) === 0) return '±' + s
  return (v > 0 ? '+' : '−') + s
}

/** Background of a score cell: green (pushed up) or violet (pushed down), stronger with |score| / max; faint grey when negligible. */
export function effColor(v: number, max: number): { bg: string; fg: string } {
  const r = Math.min(1, Math.abs(v) / (max || 1))
  if (r < NEGLIGIBLE) return { bg: 'rgba(120,130,150,0.10)', fg: '#6b7485' }
  const c = v > 0 ? '47,196,122' : '176,124,255'
  const a = 0.18 + 0.72 * r
  return { bg: `rgba(${c},${a.toFixed(2)})`, fg: a > 0.55 ? '#0b0e14' : '#e6e9ef' }
}

export function partName(p: PartRef, t: ReturnType<typeof useT>): string {
  const e = t.filter.eff
  return p.kind === 'head' ? e.headName(p.layer, p.head) : p.kind === 'attn' ? e.attnName(p.layer) : e.mlpName(p.layer)
}

/** A probability in percent with enough digits for small values: "41.3%", "0.21%", "<0.01%". */
export function pct(p: number): string {
  const v = p * 100
  if (v >= 1) return v.toFixed(1) + '%'
  if (v >= 0.01) return v.toFixed(2) + '%'
  return v > 0 ? '<0.01%' : '0%'
}

const ratio = (a: number, b: number) => { const r = a / Math.max(b, 1e-12); return r >= 10 ? r.toFixed(0) : r >= 0.1 ? r.toFixed(2) : r.toFixed(3) }

const key = (p: PartRef) => p.kind === 'head' ? `h${p.layer}.${p.head}` : `${p.kind}${p.layer}`

interface SideProps {
  on: boolean
  setOn: (b: boolean) => void
  vsSecond: boolean
  setVsSecond: (b: boolean) => void
  target: number | null
  second: number | null
}

export function EffectSide({ on, setOn, vsSecond, setVsSecond, target, second }: SideProps) {
  const t = useT()
  const e = t.filter.eff
  return <>
    <p className="h">{e.title}</p>
    <label className="kv3d-tog"><span>{e.colour}</span><input type="checkbox" checked={on} onChange={ev => setOn(ev.target.checked)} /></label>
    <p className="muted small">{e.against}</p>
    <div className="eff-seg">
      <button className={!vsSecond ? 'on' : ''} onClick={() => setVsSecond(false)}>{e.word(target === null ? '…' : showToken(target))}</button>
      <button className={vsSecond ? 'on' : ''} disabled={second === null} onClick={() => setVsSecond(true)}>{e.vs(second === null ? '…' : showToken(second))}</button>
    </div>
    <div className="eff-legend">
      <span><i style={{ background: UP }} />{e.up}</span>
      <span><i style={{ background: DOWN }} />{e.down}</span>
      <span><i style={{ background: '#3a4150' }} />{e.none}</span>
    </div>
    <p className="muted small">{e.help}</p>
  </>
}

function Bar({ v, max }: { v: number; max: number }) {
  return <span className="eff-bar"><i style={{ width: `${Math.min(100, (Math.abs(v) / (max || 1)) * 100)}%`, background: v > 0 ? UP : DOWN }} /></span>
}

/** Right panel: the parts that pushed the word up and down most. */
export function EffectCard({ attr, waiting, onCheck, onTable }: { attr: Attribution | null; waiting: boolean; onCheck: () => void; onTable: () => void }) {
  const t = useT()
  const e = t.filter.eff
  if (!attr) return <div className="pn kv3d-card"><p className="h">{e.cardTitle('')}</p><p className="muted">{waiting ? e.wait : e.offHint}</p></div>
  const r = ranked(attr)
  const ups = r.filter(x => x.score > 0).slice(0, 5)
  const downs = r.filter(x => x.score < 0).reverse().slice(0, 3)
  const ok = Math.abs(attr.total - attr.actual) < 1e-2 * Math.max(1, Math.abs(attr.actual))
  const row = (x: { part: PartRef; score: number }) => (
    <div key={key(x.part)} className="eff-rk"><b className="mn">{partName(x.part, t)}</b><Bar v={x.score} max={attr.max} /><span className="mn" style={{ color: x.score > 0 ? UP : DOWN }}>{signed(x.score)}</span></div>
  )
  const tg = attr.target
  return (
    <div className="pn kv3d-card">
      <p className="h">{e.cardTitle(tg.vs === null ? `“${showToken(tg.id)}”` : `“${showToken(tg.id)}” − “${showToken(tg.vs)}”`)}</p>
      <p className="eff-sub">{e.pushedUp}</p>
      {ups.length ? ups.map(row) : <p className="muted small">–</p>}
      <p className="eff-sub">{e.pushedDown}</p>
      {downs.length ? downs.map(row) : <p className="muted small">–</p>}
      <div className="eff-sum mn" title={e.sumTitle}>{e.sum(signed(attr.total), signed(attr.actual))}{ok ? ' ✓' : ' ✗'}</div>
      {(attr.embed !== 0 || attr.steer !== 0 || attr.constant !== 0) && <p className="muted small">{e.rest(signed(attr.embed), attr.steer !== 0 ? signed(attr.steer) : null, attr.constant !== 0 ? signed(attr.constant) : null)}</p>}
      <button className="bt p eff-wide" onClick={onCheck}>{e.check}</button>
      <button className="lnk eff-lnk" onClick={onTable}>{e.toTable}</button>
    </div>
  )
}

export interface CheckState {
  /** identifies the run, token and target the results belong to */
  id: string
  mode: OffMode
  base: { p: number; diff: number }
  results: CheckResult[]
  running: boolean
  done: number
  total: number
  ms: number
}

type Scope = 'blocks' | 'block-heads' | 'all-heads'
type SortKey = 'part' | 'dla' | 'p' | 'change' | 'verdict'

/** ③ Breakdown: the blocks × heads table and the "switch off to check" table. */
export function EffectTable({ session, attr, sel, onSel, check, setCheck, checkId, autoRun, onAutoRun }: {
  session: Session; attr: Attribution | null; sel: PartRef | null; onSel: (p: PartRef) => void
  check: CheckState | null; setCheck: (c: CheckState | null | ((c: CheckState | null) => CheckState | null)) => void; checkId: string
  autoRun: PartRef[] | null; onAutoRun: () => void
}) {
  const t = useT()
  const e = t.filter.eff
  const m = session.model
  const { nLayer, nHead } = m.cfg
  const [scope, setScope] = useState<Scope>('blocks')
  const [mode, setMode] = useState<OffMode>('zero')
  const [sort, setSort] = useState<{ k: SortKey; desc: boolean }>({ k: 'change', desc: false })
  const ctl = useRef<{ cancelled: boolean } | null>(null)
  useEffect(() => () => { if (ctl.current) ctl.current.cancelled = true }, [])
  // a new token or target: stop a check that is still running
  useEffect(() => { if (ctl.current && check && check.id !== checkId) ctl.current.cancelled = true }, [checkId]) // eslint-disable-line react-hooks/exhaustive-deps

  const selBlock = sel?.layer ?? nLayer - 1
  const partsOf = (s: Scope): PartRef[] => {
    if (s === 'blocks') { const a: PartRef[] = []; for (let l = 0; l < nLayer; l++) a.push({ kind: 'attn', layer: l }, { kind: 'mlp', layer: l }); return a }
    if (s === 'block-heads') return Array.from({ length: nHead }, (_, h) => ({ kind: 'head', layer: selBlock, head: h }) as PartRef)
    const a: PartRef[] = []
    for (let l = 0; l < nLayer; l++) for (let h = 0; h < nHead; h++) a.push({ kind: 'head', layer: l, head: h })
    return a
  }

  const run = async (parts: PartRef[], add = false) => {
    if (!attr || !m.lastLogits) return
    if (ctl.current) ctl.current.cancelled = true
    const t0 = performance.now()
    const c: CheckControl = { cancelled: false, onProgress: (done, total) => setCheck(s => s && s.id === checkId ? { ...s, done, total, ms: performance.now() - t0 } : s) }
    ctl.current = c
    const target: Target = attr.target
    const base = readLogits(m.lastLogits, target)
    const keep = add && check && check.id === checkId && check.mode === mode ? check.results.filter(r => !parts.some(p => key(p) === key(r.part))) : []
    setCheck({ id: checkId, mode, base, results: keep, running: true, done: 0, total: parts.length, ms: 0 })
    log.info('filter', `Checking ${parts.length} part(s) by replacing them with ${mode === 'zero' ? '0' : 'their mean'}`)
    try {
      const res = await checkParts(m, parts, mode, target, c)
      if (c.cancelled) { setCheck(s => s && s.id === checkId ? { ...s, running: false } : s); return }
      setCheck(s => s && s.id === checkId ? { ...s, results: [...keep, ...res], running: false, ms: performance.now() - t0 } : s)
      log.info('filter', `Check done: ${res.length} part(s) in ${((performance.now() - t0) / 1000).toFixed(1)} s`)
    } catch (err) {
      log.error('filter', 'Check failed', err)
      setCheck(s => s && s.id === checkId ? { ...s, running: false } : s)
    } finally { if (ctl.current === c) ctl.current = null }
  }
  // "switch this off to check" from the part card or the effect card
  useEffect(() => { if (autoRun && attr) { onAutoRun(); run(autoRun, autoRun.length === 1) } }, [autoRun, attr]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!attr) return <div className="eff-table"><p className="muted">{e.wait}</p></div>

  const cell = (p: PartRef, max: number) => {
    const v = scoreOf(attr, p)
    const c = effColor(v, max)
    const on = sel && key(sel) === key(p)
    return <button key={key(p)} className={'eff-cell' + (on ? ' sel' : '')} style={{ background: c.bg, color: c.fg }} onClick={() => onSel(p)}
      title={`${partName(p, t)} · ${signed(v)}`}>{Math.abs(v) / (max || 1) >= NEGLIGIBLE ? signed(v) : ''}</button>
  }
  let hmax = 0
  for (const hs of attr.heads) for (const v of hs) hmax = Math.max(hmax, Math.abs(v))
  const cols = `minmax(34px, auto) repeat(${nHead}, minmax(0, 1fr)) 6px minmax(44px, 1fr) minmax(44px, 1fr)`
  const cur = check && check.id === checkId ? check : null
  const tg = attr.target

  const verdictOf = (r: CheckResult): Verdict => verdict(scoreOf(attr, r.part), r.part.kind === 'head' ? hmax : attr.max, cur!.base.p, r.p)
  const order: Record<Verdict, number> = { helped: 0, indirect: 1, hurt: 2, none: 3 }
  const rows = cur ? [...cur.results].sort((a, b) => {
    const s = sort.k === 'part' ? (a.part.layer - b.part.layer) || (a.part.kind < b.part.kind ? -1 : 1)
      : sort.k === 'dla' ? scoreOf(attr, a.part) - scoreOf(attr, b.part)
      : sort.k === 'p' ? a.p - b.p
      : sort.k === 'change' ? (a.p - cur.base.p) - (b.p - cur.base.p)
      : order[verdictOf(a)] - order[verdictOf(b)]
    return sort.desc ? -s : s
  }) : []
  const th = (k: SortKey, label: string) => <th><button className="eff-sort" onClick={() => setSort(s => ({ k, desc: s.k === k ? !s.desc : k === 'dla' }))}>{label}{sort.k === k ? (sort.desc ? ' ▼' : ' ▲') : ''}</button></th>
  const vClass: Record<Verdict, string> = { helped: 'up', hurt: 'down', indirect: 'ind', none: 'none' }

  return (
    <div className="eff-table">
      <div className="pn">
        <p className="h eff-h"><span>{e.tableTitle(tg.vs === null ? `“${showToken(tg.id)}”` : `“${showToken(tg.id)}” − “${showToken(tg.vs)}”`)}</span><span className="muted">{e.tableLegend}</span></p>
        <div className="eff-grid" style={{ gridTemplateColumns: cols }}>
          <i />{Array.from({ length: nHead }, (_, h) => <i key={h}>H{h}</i>)}<i /><i>{e.attnSum}</i><i>MLP</i>
          {Array.from({ length: nLayer }, (_, l) => <Fragment key={l}>
            <i>B{l}</i>
            {Array.from({ length: nHead }, (_, h) => cell({ kind: 'head', layer: l, head: h }, hmax))}
            <i />
            {cell({ kind: 'attn', layer: l }, attr.max)}
            {cell({ kind: 'mlp', layer: l }, attr.max)}
          </Fragment>)}
        </div>
        <p className="muted small">{e.tableNote(attr.headBias.some(b => b !== 0))}</p>
      </div>

      <div className="pn">
        <p className="h eff-h"><span>{e.checkTitle(`“${showToken(tg.id)}”`)}</span><span className="muted">{e.checkNote}</span></p>
        <div className="eff-tools">
          <span className="eff-lbl">{e.parts}</span>
          <div className="eff-seg row">
            <button className={scope === 'blocks' ? 'on' : ''} onClick={() => setScope('blocks')}>{e.scopeBlocks(2 * nLayer)}</button>
            <button className={scope === 'block-heads' ? 'on' : ''} onClick={() => setScope('block-heads')}>{e.scopeBlockHeads(selBlock, nHead)}</button>
            <button className={scope === 'all-heads' ? 'on' : ''} onClick={() => setScope('all-heads')}>{e.scopeAllHeads(nLayer * nHead)}</button>
          </div>
          <span className="eff-lbl">{e.replaceBy}</span>
          <div className="eff-seg row">
            <button className={mode === 'zero' ? 'on' : ''} onClick={() => setMode('zero')} title={e.zeroTitle}>{e.zero}</button>
            <button className={mode === 'mean' ? 'on' : ''} onClick={() => setMode('mean')} title={e.meanTitle}>{e.mean}</button>
          </div>
          {cur?.running
            ? <button className="bt" onClick={() => { if (ctl.current) ctl.current.cancelled = true }}>{e.cancel}</button>
            : <button className="bt p" onClick={() => run(partsOf(scope))}>{e.run}</button>}
        </div>
        {cur && <div className="eff-prog"><span><i style={{ width: `${cur.total ? (cur.done / cur.total) * 100 : 0}%` }} /></span>
          <span className="mn muted">{e.progress(cur.done, cur.total, (cur.ms / 1000).toFixed(1), cur.mode === 'zero' ? e.zero : e.mean)}</span></div>}
        {cur && cur.results.length > 0
          ? <div className="eff-scroll"><table className="eff-res">
            <thead><tr>{th('part', e.colPart)}{th('dla', e.colDla)}{th('p', e.colP(`“${showToken(tg.id)}”`))}{th('change', e.colChange)}{th('verdict', e.colVerdict)}</tr></thead>
            <tbody>{rows.map(r => {
              const v = scoreOf(attr, r.part)
              const dp = (r.p - cur.base.p) * 100
              const vd = verdictOf(r)
              return <tr key={key(r.part)} className={sel && key(sel) === key(r.part) ? 'sel' : ''} onClick={() => onSel(r.part)}>
                <td className="mn">{partName(r.part, t)}</td>
                <td><Bar v={v} max={r.part.kind === 'head' ? hmax : attr.max} /> <span className="mn" style={{ color: v > 0 ? UP : DOWN }}>{signed(v)}</span></td>
                <td className="mn">{pct(cur.base.p)} → <b>{pct(r.p)}</b></td>
                <td className="mn" style={{ color: vd === 'helped' || vd === 'indirect' ? '#ff8a80' : vd === 'hurt' ? UP : '#8b95a5' }}>{dp >= 0 ? '+' : '−'}{Math.abs(dp) >= 0.1 ? Math.abs(dp).toFixed(1) : Math.abs(dp).toFixed(2)} <span className="muted">(×{ratio(r.p, cur.base.p)})</span></td>
                <td><span className={'eff-chip ' + vClass[vd]}>{e.verdicts[vd]}</span></td>
              </tr>
            })}</tbody></table></div>
          : <p className="muted small">{e.checkEmpty}</p>}
        <p className="muted small">{e.verdictHelp}</p>
      </div>
    </div>
  )
}

/** Right panel in ③ Breakdown: the picked part. */
export function PartCard({ session, attr, sel, check, checkId, onCheck }: { session: Session; attr: Attribution | null; sel: PartRef | null; check: CheckState | null; checkId: string; onCheck: (p: PartRef) => void }) {
  const t = useT()
  const e = t.filter.eff
  const m = session.model
  const read = useMemo(() => {
    if (!sel || sel.kind !== 'head') return null
    const T = m.T
    const row = m.attnProbs(sel.layer)[sel.head]?.[T - 1]
    if (!row) return null
    const idx = Array.from({ length: T }, (_, i) => i).sort((a, b) => row[b] - row[a]).slice(0, 3)
    return idx.map(i => ({ pos: i, tok: showToken(m.tokens[i]), w: row[i] }))
  }, [sel, m, session.version]) // eslint-disable-line react-hooks/exhaustive-deps
  if (!attr || !sel) return <div className="pn kv3d-card"><p className="h">{e.picked}</p><p className="muted">{e.pickHint}</p></div>
  const v = scoreOf(attr, sel)
  const r = ranked(attr)
  const rank = sel.kind === 'head' ? null : r.findIndex(x => key(x.part) === key(sel)) + 1
  const res = check && check.id === checkId ? check.results.find(x => key(x.part) === key(sel)) : undefined
  return (
    <div className="pn kv3d-card">
      <p className="h">{e.picked}</p>
      <div className="kv"><b>{e.part}</b><span className="mn">{partName(sel, t)}</span></div>
      <div className="kv"><b>{e.direct}</b><span className="mn" style={{ color: v > 0 ? UP : v < 0 ? DOWN : undefined }}>{signed(v)}{rank ? ` (${e.rank(rank)})` : ''}</span></div>
      {read && <>
        <p className="eff-sub">{e.readMost}</p>
        {read.map(x => <div key={x.pos} className="eff-rk"><b className="mn">“{x.tok}”</b><span className="eff-bar"><i style={{ width: `${x.w * 100}%`, background: 'var(--R)' }} /></span><span className="mn">{x.w.toFixed(2)}</span></div>)}
      </>}
      <button className="bt p eff-wide" disabled={check?.running} onClick={() => onCheck(sel)}>{e.checkThis}</button>
      {res && check && <div className="eff-res1 mn">{e.offResult(`“${showToken(attr.target.id)}”`, pct(check.base.p), pct(res.p))}</div>}
    </div>
  )
}
