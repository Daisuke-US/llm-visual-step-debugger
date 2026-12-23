// 2D views of one attention step on the 3D page, every cached token on one screen:
// - Arcs: tokens on a position axis, arcs from the query to every key (weight), bars for weight and value share.
// - Heatmap: rows = heads of this block (or blocks for one head), columns = cached tokens.
// - Text: the context as text, each token tinted by the weight, with the top keys ranked.
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { decodeToken, isSpecial } from '../engine/tokenizer'
import { topIndices } from '../engine/attn2d'
import { useT } from './i18n'
import { winOf } from './win'

/** Width and height of an element, kept up to date. */
function useSize<T extends HTMLElement>(): [React.RefObject<T | null>, number, number] {
  const ref = useRef<T>(null)
  const [size, setSize] = useState<[number, number]>([0, 0])
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new (winOf(el).ResizeObserver)(() => setSize([el.clientWidth, el.clientHeight]))
    ro.observe(el)
    setSize([el.clientWidth, el.clientHeight])
    return () => ro.disconnect()
  }, [])
  return [ref, size[0], size[1]]
}

const pct = (x: number) => `${(x * 100).toFixed(x >= 0.1 ? 0 : x >= 0.01 ? 1 : 2)}%`

// ---------------------------------------------------------------- Arcs

export interface ArcsOpts { allArcs: boolean; showShare: boolean; hideSmall: boolean; labelTop: boolean }

export function ArcsView({ labels, weights, shares, query, selPos, onPick, opts }: {
  labels: string[]; weights: Float32Array; shares: Float32Array | null; query: number; selPos: number | null; onPick: (pos: number) => void; opts: ArcsOpts
}) {
  const t2 = useT().a2d
  const [ref, W, H] = useSize<HTMLDivElement>()
  const n = query + 1
  const max = Math.max(...weights.subarray(0, n), 1e-9)
  const order = useMemo(() => topIndices(weights, n), [weights, n])
  const rank = useMemo(() => { const r = new Int32Array(n); order.forEach((j, i) => { r[j] = i + 1 }); return r }, [order, n])
  if (W < 120 || H < 120) return <div className="a2d-fill" ref={ref} />
  const padL = 12, padR = 22
  const pitch = (W - padL - padR) / n
  const X = (j: number) => padL + pitch * (j + 0.5)
  const showLabels = pitch >= 8.5
  const labelH = showLabels ? Math.min(110, Math.max(...labels.slice(0, n).map(l => l.length)) * 6.6 + 8) : 18
  const barH = Math.max(40, Math.min(110, H * 0.16))
  const base = Math.max(120, H - labelH - barH - 14)
  const arcMax = base - 70
  const qx = X(query)
  const top = opts.labelTop ? order.filter(j => j !== query).slice(0, 8) : []
  const draw = order.filter(j => j !== query && (opts.allArcs || rank[j] <= 8) && (!opts.hideSmall || weights[j] >= 0.01)).reverse()
  const hgt = (j: number) => Math.min(arcMax, (qx - X(j)) * 0.55 + 8)
  return (
    <div className="a2d-fill" ref={ref}>
      <svg width={W} height={H} className="a2d-svg">
        <text x={4} y={14} className="a2d-cap">{t2.capWeight}{shares && opts.showShare ? t2.capShare : ''}</text>
        {draw.map(j => {
          const a = weights[j] / max, x = X(j), h = hgt(j) * 1.3
          return <path key={j} d={`M${qx},${base} C${qx},${base - h} ${x},${base - h} ${x},${base}`} fill="none"
            stroke={a > 0.15 ? '#ffbf3c' : '#4c8dff'} strokeOpacity={Math.max(0.07, Math.min(1, a * 1.1))} strokeWidth={0.6 + a * 6} />
        })}
        <line x1={0} x2={W} y1={base} y2={base} stroke="#262d39" />
        {Array.from({ length: n }, (_, j) => {
          const x = X(j), h = (weights[j] / max) * barH, v = shares ? (shares[j] / Math.max(...shares, 1e-9)) * barH : 0
          const bw = Math.max(1, pitch * (opts.showShare && shares ? 0.38 : 0.7))
          return <g key={j}>
            <rect x={opts.showShare && shares ? x - bw - pitch * 0.02 : x - bw / 2} y={base + 3} width={bw} height={h + 0.5} fill="#ff5a4f" />
            {opts.showShare && shares && <rect x={x + pitch * 0.02} y={base + 3} width={bw} height={v + 0.5} fill="#2fc47a" />}
          </g>
        })}
        {top.map((j, r) => (
          <text key={j} x={X(j)} y={base - 14 - (r % 4) * 15} textAnchor={X(j) < 80 ? 'start' : X(j) > W - 80 ? 'end' : 'middle'} className="a2d-top">
            <tspan className="y">{r + 1}</tspan> {labels[j]} {pct(weights[j])}
          </text>
        ))}
        <circle cx={qx} cy={base} r={6} fill="#ffbf3c" />
        <text x={qx - 9} y={base - 10} textAnchor="end" className="a2d-q">Q</text>
        {showLabels && labels.slice(0, n).map((l, j) => (
          <text key={j} transform={`translate(${X(j) + 3.5},${base + barH + 10}) rotate(90)`} className={'a2d-lab' + (j === query ? ' q' : j === selPos ? ' sel' : weights[j] / max > 0.25 ? ' hot' : '')}>{l}</text>
        ))}
        {!showLabels && <text x={W - padR} y={base + barH + 18} textAnchor="end" className="a2d-cap">{t2.tooMany(n)}</text>}
        {selPos !== null && selPos <= query && <rect x={X(selPos) - Math.max(pitch, 4) / 2} y={base + 1} width={Math.max(pitch, 4)} height={H - base - 2} fill="none" stroke="#fff" strokeDasharray="3 2" />}
        {Array.from({ length: n }, (_, j) => (
          <rect key={j} x={X(j) - pitch / 2} y={20} width={pitch} height={H - 20} fill="transparent" style={{ cursor: 'pointer' }} onClick={() => onPick(j)}>
            <title>{t2.colTitle(j, labels[j], weights[j].toFixed(4), rank[j], shares ? pct(shares[j]) : null)}</title>
          </rect>
        ))}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- Heatmap

export type HeatRows = 'heads' | 'blocks'
export type HeatScale = 'row' | 'shared' | 'log'
export interface HeatOpts { rows: HeatRows; scale: HeatScale; hideSink: boolean; top3: boolean }

const STOPS = [[15, 18, 24], [29, 44, 77], [76, 141, 255], [255, 191, 60], [255, 248, 220]]
function ramp(v: number): string {
  const p = Math.min(0.999, Math.max(0, v)) * 4, i = Math.floor(p), f = p - i
  const c = STOPS[i].map((x, k) => Math.round(x + (STOPS[i + 1][k] - x) * f))
  return `rgb(${c[0]},${c[1]},${c[2]})`
}

export function HeatmapView({ labels, rows, rowNames, selRow, offRows, query, selPos, onPick, opts }: {
  labels: string[]; rows: (Float32Array | null)[]; rowNames: string[]; selRow: number; offRows: number[]; query: number; selPos: number | null
  onPick: (pos: number, row: number) => void; opts: HeatOpts
}) {
  const t2 = useT().a2d
  const [ref, W, H] = useSize<HTMLDivElement>()
  const canvas = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<{ x: number; y: number; row: number; pos: number } | null>(null)
  const n = query + 1
  const lx = 52, rx = 8
  const ready = W >= 120
  const showLabels = ready && (W - lx - rx) / n >= 8.5
  const labelH = showLabels ? Math.min(110, Math.max(...labels.slice(0, n).map(l => l.length)) * 6.6 + 8) : 20
  const gridH = Math.max(60, H - labelH - 10)
  const ch = Math.min(34, gridH / rows.length)
  const cw = Math.max(0.1, (W - lx - rx) / n)
  const from = opts.hideSink ? 1 : 0
  const shared = useMemo(() => { let m = 1e-9; for (const r of rows) if (r) for (let j = from; j < n; j++) m = Math.max(m, r[j]); return m }, [rows, n, from])
  const val = (r: Float32Array, rowMax: number, j: number) => {
    const x = r[j]
    if (opts.scale === 'log') return Math.max(0, (Math.log10(Math.max(x, 1e-4)) + 4) / 4)
    return Math.sqrt(x / (opts.scale === 'shared' ? shared : rowMax))
  }
  useEffect(() => {
    const c = canvas.current
    if (!c || !ready) return
    const dpr = winOf(c).devicePixelRatio || 1
    c.width = Math.round(W * dpr); c.height = Math.round(rows.length * ch * dpr)
    const g = c.getContext('2d')!
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    g.clearRect(0, 0, W, rows.length * ch)
    rows.forEach((r, ri) => {
      const y = ri * ch
      if (!r) { g.fillStyle = '#121721'; g.fillRect(lx, y, cw * n, ch - 1); return }
      let rowMax = 1e-9
      for (let j = from; j < n; j++) rowMax = Math.max(rowMax, r[j])
      for (let j = 0; j < n; j++) {
        g.fillStyle = j < from ? '#1b212b' : ramp(val(r, rowMax, j))
        g.fillRect(lx + j * cw, y, Math.max(1, cw - (cw > 4 ? 0.6 : 0)), ch - 1)
      }
      if (opts.top3) {
        g.fillStyle = '#0f1218'
        for (const j of topIndices(r, n).filter(j => j >= from).slice(0, 3)) { g.beginPath(); g.arc(lx + j * cw + cw / 2, y + ch / 2, Math.min(2.2, cw / 2.5), 0, 7); g.fill() }
      }
    })
  }, [rows, W, ch, cw, n, from, opts.scale, opts.top3, shared]) // eslint-disable-line react-hooks/exhaustive-deps
  const at = (e: React.MouseEvent) => {
    const b = (e.currentTarget as HTMLElement).getBoundingClientRect()
    const x = e.clientX - b.left, y = e.clientY - b.top
    const pos = Math.floor((x - lx) / cw), row = Math.floor(y / ch)
    return pos >= 0 && pos < n && row >= 0 && row < rows.length ? { x, y, pos, row } : null
  }
  const gh = rows.length * ch
  return (
    <div className="a2d-fill" ref={ref}>
      <div className="a2d-heat" style={{ height: gh }} onMouseMove={e => setHover(at(e))} onMouseLeave={() => setHover(null)}
        onClick={e => { const h = at(e); if (h && rows[h.row]) onPick(h.pos, h.row) }}>
        <canvas ref={canvas} style={{ width: W, height: gh }} />
        <svg width={W} height={gh} className="a2d-over">
          {rowNames.map((nm, ri) => (
            <text key={ri} x={lx - 8} y={ri * ch + ch / 2 + 4} textAnchor="end" className={'a2d-row' + (ri === selRow ? ' on' : '') + (offRows.includes(ri) ? ' off' : '')}>{nm}</text>
          ))}
          {rows.map((r, ri) => !r && <text key={ri} x={lx + 8} y={ri * ch + ch / 2 + 4} className="a2d-cap">{t2.notYet}</text>)}
          {selRow >= 0 && <rect x={lx - 2} y={selRow * ch - 1} width={cw * n + 3} height={ch + 1} fill="none" stroke="#ff5a4f" strokeWidth={1.5} />}
          {selPos !== null && selPos <= query && <line x1={lx + selPos * cw + cw / 2} x2={lx + selPos * cw + cw / 2} y1={0} y2={gh} stroke="#ffffff66" strokeDasharray="2 3" />}
          {selPos !== null && selRow >= 0 && selPos <= query && <rect x={lx + selPos * cw - 1.5} y={selRow * ch - 1} width={cw + 2.4} height={ch + 1} fill="none" stroke="#fff" strokeWidth={2} />}
        </svg>
        {hover && rows[hover.row] && (
          <div className="a2d-tip" style={{ left: Math.min(hover.x + 14, W - 220), top: hover.y + 14 }}>
            {rowNames[hover.row]} × “{labels[hover.pos]}” · pos {hover.pos}<br />{t2.weight} {rows[hover.row]![hover.pos].toFixed(4)}
          </div>
        )}
      </div>
      <svg width={W} height={labelH} className="a2d-svg">
        {showLabels ? labels.slice(0, n).map((l, j) => (
          <text key={j} transform={`translate(${lx + j * cw + cw / 2 + 3.5},6) rotate(90)`} className={'a2d-lab' + (j === query ? ' q' : j === selPos ? ' sel' : '')}>{l}</text>
        )) : <text x={W - rx} y={14} textAnchor="end" className="a2d-cap">{t2.tooManyCell(n)}</text>}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- Text

export interface TextOpts { ranks: boolean; spaces: boolean; percent: boolean }

export function TextView({ ids, labels, weights, query, selPos, onPick, opts }: {
  ids: number[]; labels: string[]; weights: Float32Array; query: number; selPos: number | null; onPick: (pos: number) => void; opts: TextOpts
}) {
  const t2 = useT().a2d
  const n = query + 1
  const max = Math.max(...weights.subarray(0, n), 1e-9)
  const top5 = useMemo(() => topIndices(weights, n).filter(j => j !== query).slice(0, 5), [weights, n, query])
  const small = n > 400
  return (
    <div className={'a2d-text' + (small ? ' small' : '')}>
      {Array.from({ length: n }, (_, j) => {
        const id = ids[j]
        const special = isSpecial(id)
        const raw = special || opts.spaces ? labels[j] : decodeToken(id)
        const a = Math.pow(weights[j] / max, 0.6)
        const r = top5.indexOf(j)
        const lead = !special && !opts.spaces ? raw.match(/^[ \n\t]*/)![0] : ''
        const body = raw.slice(lead.length)
        const breaks = lead.split('\n').length - 1
        const spaces = lead.replace(/\n/g, '')
        const trailBreaks = !special && !opts.spaces ? (body.match(/\n/g) ?? []).length : 0
        const shown = body.replace(/\n/g, '')
        const mark = opts.percent ? (weights[j] >= 0.01 ? pct(weights[j]) : null) : opts.ranks && r >= 0 ? String(r + 1) : null
        return (
          <span key={j}>
            {Array.from({ length: breaks }, (_, k) => <br key={k} />)}
            {spaces}
            <span className={'a2d-w' + (j === query ? ' q' : '') + (j === selPos ? ' sel' : '') + (special ? ' sp' : '') + (a > 0.45 ? ' hot' : '')}
              style={j === query ? undefined : { background: `rgba(255,191,60,${(a * 0.85).toFixed(3)})` }}
              title={t2.wordTitle(j, labels[j], weights[j].toFixed(4))} onClick={() => onPick(j)}>
              {shown || (special ? labels[j] : ' ')}{mark && <sup>{mark}</sup>}
            </span>
            {Array.from({ length: trailBreaks }, (_, k) => <br key={'t' + k} />)}
          </span>
        )
      })}
      <span className="a2d-next">?</span>
    </div>
  )
}

/** Top keys of the head, with bars. */
export function Ranking({ labels, weights, query, selPos, onPick }: { labels: string[]; weights: Float32Array; query: number; selPos: number | null; onPick: (pos: number) => void }) {
  const t2 = useT().a2d
  const n = query + 1
  const top = topIndices(weights, n, 10)
  const max = weights[top[0]] || 1e-9
  const top5 = topIndices(weights, n, 5).reduce((a, j) => a + weights[j], 0)
  return (
    <div className="a2d-rank">
      {top.map((j, i) => (
        <button key={j} className={j === selPos ? 'on' : ''} onClick={() => onPick(j)}>
          <span className="mn muted">{i + 1}</span>
          <span><span className="mn">{labels[j]} <span className="muted">#{j}</span></span><i style={{ width: `${(weights[j] / max) * 100}%` }} /></span>
          <span className="mn">{(weights[j] * 100).toFixed(1)}%</span>
        </button>
      ))}
      <p className="muted small">{t2.top5((top5 * 100).toFixed(0))}</p>
    </div>
  )
}
