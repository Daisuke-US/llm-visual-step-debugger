import { useEffect, useMemo, useRef, useState } from 'react'
import type { Weights } from '../engine/weights'
import { Heatmap, fmt, robustRange } from './Heatmap'
import type { Session } from '../engine/session'
import { useSession } from './App'
import { opInfo } from './opinfo'
import { log } from '../log'
import { useT } from './i18n'

const QKV_MARKS = [768, 1536]
const QKV_LABELS = ['Q', 'K', 'V']
/** wait this long after the last step before switching the shown weight (key repeat / fast stepping) */
const FOLLOW_DELAY_MS = 200

function readFollow() {
  try { return localStorage.getItem('lsd.weightsFollow') !== 'off' } catch { return true }
}
import { dataRef } from './dataRef'


/**
 * `cell`: the element to select when the page opens (another page linked to it, e.g. a neuron's weights from the
 * 3D Neural net view). While the debugger stays on the same op, following the debugger does not replace it.
 */
export function WeightsView({ weights, focus, setFocus, session, cell }: { weights: Weights; focus: string; setFocus: (n: string) => void; session: Session | null; cell?: { r: number; c: number } | null }) {
  useSession(session)
  const t = useT()
  const tw = t.wts
  const [follow, setFollowState] = useState(readFollow)
  const setFollow = (on: boolean) => {
    setFollowState(on)
    try { localStorage.setItem('lsd.weightsFollow', on ? 'on' : 'off') } catch { /* ignore */ }
    log.info('weights-view', `Follow debugger ${on ? 'on' : 'off'}`)
  }
  const step = session?.current
  const opWeights = useMemo(() => (step ? step.params.filter(n => weights.tensors.has(n)) : []), [step, weights])
  // ops without weights (softmax, GELU, residual add, …) show the weight of the latest op before them that had one
  const target = useMemo(() => {
    if (!session || !step) return undefined
    for (let i = session.cursor; i >= 0; i--) {
      const ps = session.steps[i]?.params.filter(n => weights.tensors.has(n)) ?? []
      const w = ps.find(n => n.endsWith('.weight')) ?? ps[0]
      if (w) return w
    }
    return undefined
  }, [session, step, weights])
  const running = !!session?.running
  // the debugger's op weight when the page was opened with a linked cell
  const openedAt = useRef(target)
  // Switch the shown weight only when stepping has paused for a moment, only if it changed,
  // and only while the tab is visible. Ops without weights (softmax, GELU, …) keep the last one.
  useEffect(() => {
    if (!follow || !target || running || target === focus) return
    if (cell && target === openedAt.current) return
    const id = setTimeout(() => {
      if ((listRef.current?.ownerDocument ?? document).hidden) return
      log.debug('weights-view', `Following op weight ${target}`)
      setFocus(target)
      setSel({ r: 0, c: 0 })
    }, FOLLOW_DELAY_MS)
    return () => clearTimeout(id)
  }, [follow, target, running, focus, setFocus, cell])

  const [q, setQ] = useState('')
  const listRef = useRef<HTMLDivElement>(null)
  // keep the picked row in sight by scrolling the list only: scrollIntoView would also move the page in a narrow window
  useEffect(() => {
    const list = listRef.current, row = list?.querySelector('.row.on')
    if (!list || !row) return
    const a = list.getBoundingClientRect(), b = row.getBoundingClientRect()
    if (b.top < a.top) list.scrollTop -= a.top - b.top
    else if (b.bottom > a.bottom) list.scrollTop += b.bottom - a.bottom
  }, [focus])
  const [sel, setSel] = useState(() => cell ?? { r: 0, c: 0 })
  const [zoom, setZoom] = useState(false)
  const tn = weights.tensors.get(focus) ?? weights.list()[0]
  const rows = tn.shape.length === 2 ? tn.shape[0] : 1
  const cols = tn.shape.length === 2 ? tn.shape[1] : tn.shape[0]
  const r = Math.min(sel.r, rows - 1), c = Math.min(sel.c, cols - 1)

  const st = useMemo(() => {
    const a = tn.data
    let s = 0, s2 = 0, mn = Infinity, mx = -Infinity
    for (let i = 0; i < a.length; i++) { const v = a[i]; s += v; s2 += v * v; if (v < mn) mn = v; if (v > mx) mx = v }
    const mean = s / a.length
    const bins = new Array(48).fill(0)
    const lo = mn, hi = mx, w = (hi - lo) / 48 || 1
    for (let i = 0; i < a.length; i++) bins[Math.min(47, Math.floor((a[i] - lo) / w))]++
    return { mean, std: Math.sqrt(Math.max(0, s2 / a.length - mean * mean)), min: mn, max: mx, bins, lo, w }
  }, [tn])
  const range = useMemo(() => robustRange(tn.data, 0, tn.data.length, false), [tn])

  const Z = 48
  const win = useMemo(() => {
    const r0 = Math.max(0, Math.min(rows - Z, r - Z / 2)), c0 = Math.max(0, Math.min(cols - Z, c - Z / 2))
    const zr = Math.min(Z, rows), zc = Math.min(Z, cols)
    const d = new Float32Array(zr * zc)
    for (let i = 0; i < zr; i++) d.set(tn.data.subarray((r0 + i) * cols + c0, (r0 + i) * cols + c0 + zc), i * zc)
    return { d, r0, c0, zr, zc }
  }, [tn, r, c, rows, cols])

  const names = weights.list().map(x => x.name).filter(n => n.toLowerCase().includes(q.toLowerCase()))
  const role = tw.roles.find(([re]) => re.test(tn.name))?.[1] ?? ''
  const bmax = Math.max(...st.bins)

  // 9 × 8 value table around the selection
  const tr0 = Math.max(0, Math.min(rows - 9, r - 4)), tc0 = Math.max(0, Math.min(cols - 8, c - 3))
  const tRows = Array.from({ length: Math.min(9, rows) }, (_, i) => tr0 + i)
  const tCols = Array.from({ length: Math.min(8, cols) }, (_, j) => tc0 + j)

  return (
    <div className={'wtspage' + (step ? ' withop' : '')}>
      <div className="toolbar">
        <b className="mn">{tn.name}</b><span className="muted">[{tn.shape.join(', ')}] · {tw.values(tn.data.length.toLocaleString())}</span>
        <span className="sep" />
        <button className={'bt' + (!zoom ? ' on' : '')} onClick={() => setZoom(false)}>{tw.whole}</button>
        <button className={'bt' + (zoom ? ' on' : '')} onClick={() => setZoom(true)} disabled={rows < 2}>{tw.zoom}</button>
        <span className="sep" />
        <label className={'bt' + (follow ? ' on' : '')} style={{ cursor: 'pointer' }} title={tw.followTitle}>
          <input id="weightsFollow" type="checkbox" checked={follow} onChange={e => setFollow(e.target.checked)} style={{ margin: 0 }} />
          {tw.follow}
        </label>
        <span className="muted">{tw.selected} <b style={{ color: 'var(--at)' }}>[{r}, {c}]</b> = <b style={{ color: 'var(--at)' }}>{fmt(tn.data[r * cols + c], 6)}</b></span>
      </div>
      {step && (
        <div className="toolbar" style={{ paddingBlock: 5 }}>
          <span className="muted">{tw.currentOp} <b style={{ color: 'var(--at)' }}>{step.layer >= 0 ? `${t.dbg.block} ${step.layer} · ` : ''}{opInfo(step.kind, session!.model.arch.id).title}</b> {tw.uses}</span>
          {opWeights.length
            ? opWeights.map(n => <button key={n} className={'bt' + (n === tn.name ? ' on' : '')} style={{ minHeight: 26, padding: '2px 8px', fontSize: 12 }} onClick={() => { setFocus(n); setSel({ r: 0, c: 0 }) }}>{n} [{weights.get(n).shape.join('×')}]</button>)
            : <span className="muted">{tw.noWeights}{follow && target ? <>{tw.showingLast}<b style={{ color: 'var(--at)' }}>{target}</b></> : ''}</span>}
        </div>
      )}
      <div className="wts">
        <div className="pn plist" ref={listRef}>
          <p className="h">{tw.parameters}<span>{tw.tensors(weights.list().length)}</span></p>
          <input value={q} onChange={e => setQ(e.target.value)} placeholder={tw.filter(weights.config.arch === 'llama' ? 'layers.5.mlp' : 'h.5.mlp')} style={{ width: '100%', marginBottom: 8 }} />
          {names.map(n => (
            <div key={n} className={'row' + (n === tn.name ? ' on' : '')} onClick={() => { setFocus(n); setSel({ r: 0, c: 0 }) }}>
              <span title={n}>{n.replace(/\.weight$/, '')}</span><span>{weights.get(n).shape.join('×')}</span>
            </div>
          ))}
        </div>
        <div className="pn wmap">
          <p className="h" style={{ margin: 0 }}>{zoom ? tw.zoomTitle(win.r0, win.r0 + win.zr - 1, win.c0, win.c0 + win.zc - 1) : rows > 600 || cols > 1200 ? tw.squeezed : tw.heatmap}<span>{tw.scale(range.toFixed(3))}</span></p>
          <div>
            {zoom
              ? <Heatmap data={dataRef(win.d)} rows={win.zr} cols={win.zc} range={range} height={520} selected={{ r: r - win.r0, c: c - win.c0 }} onSelect={(rr, cc) => setSel({ r: win.r0 + rr, c: win.c0 + cc })} />
              : <Heatmap data={dataRef(tn.data)} rows={rows} cols={cols} range={range} height={rows === 1 ? 60 : 520} selected={{ r, c }} onSelect={(rr, cc) => setSel({ r: rr, c: cc })}
                colMarks={/c_attn\.weight$/.test(tn.name) ? QKV_MARKS : undefined} colMarkLabels={/c_attn\.weight$/.test(tn.name) ? QKV_LABELS : undefined} />}
          </div>
          <div className="muted small">{tw.clickNote}</div>
        </div>
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{tw.distribution}<span>{tw.values(tn.data.length.toLocaleString())}</span></p>
            <div className="hist">{st.bins.map((b, i) => <i key={i} title={`${fmt(st.lo + i * st.w, 3)} … ${fmt(st.lo + (i + 1) * st.w, 3)}: ${b}`} style={{ height: `${Math.max(b ? 2 : 0, (100 * b) / bmax)}%`, background: st.lo + (i + 0.5) * st.w < 0 ? 'var(--B)' : 'var(--R)' }} />)}</div>
            <div className="grid2 mn small muted" style={{ marginTop: 6 }}>
              <span>mean {fmt(st.mean, 4)}</span><span>std {fmt(st.std, 4)}</span><span>min {fmt(st.min, 4)}</span><span>max {fmt(st.max, 4)}</span>
            </div>
          </div>
          <div className="pn" style={{ overflowX: 'auto' }}>
            <p className="h">{tw.around}</p>
            <table className="vt">
              <thead><tr><th />{tCols.map(j => <th key={j}>{j}</th>)}</tr></thead>
              <tbody>
                {tRows.map(i => (
                  <tr key={i}><th>{rows > 1 ? i : ''}</th>{tCols.map(j => {
                    const v = tn.data[i * cols + j]
                    const a = Math.min(1, Math.abs(v) / range)
                    return <td key={j} className={i === r && j === c ? 'on' : ''} onClick={() => setSel({ r: i, c: j })} style={{ cursor: 'pointer', background: `color-mix(in srgb, ${v < 0 ? 'var(--B)' : 'var(--R)'} ${Math.round(a * 70)}%, transparent)` }}>{fmt(v, 4)}</td>
                  })}</tr>
                ))}
              </tbody>
            </table>
          </div>
          {role && <div className="explain"><b>{tw.whatMatrix}</b><br />{role}</div>}
        </div>
      </div>
    </div>
  )
}
