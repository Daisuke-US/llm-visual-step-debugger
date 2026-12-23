import { useEffect, useMemo, useRef, useState } from 'react'
import type { DataRef } from './dataRef'
import { winOf } from './win'

export type Scale = 'diverging' | 'sequential'

interface Props {
  /** the values, wrapped with dataRef() — never pass a raw Float32Array as a prop */
  data: DataRef
  rows: number
  cols: number
  /** offset of the matrix inside `data` */
  offset?: number
  rowLabels?: string[]
  height?: number
  scale?: Scale
  /** symmetric range for diverging, max for sequential; computed if omitted */
  range?: number
  /** columns at which to draw separators (e.g. head boundaries) */
  colMarks?: number[]
  colMarkLabels?: string[]
  selected?: { r: number; c: number } | null
  onSelect?: (r: number, c: number) => void
  showValues?: boolean
  maskNegInf?: boolean
  labelWidth?: number
  /** rows before this index were reused from the cache (computed for earlier tokens): drawn grey */
  cachedRows?: number
}

const BG: [number, number, number] = [21, 26, 34]
const NEG: [number, number, number] = [76, 141, 255]
const POS: [number, number, number] = [255, 90, 79]
const SEQ: [number, number, number] = [255, 90, 79]
const NEW_LINE = '#2fc47a'

/** grey version of a colour, a little darker, for rows reused from the cache */
function dim(c: number[]): number[] {
  const g = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
  return [g * 0.6 + BG[0] * 0.4, g * 0.6 + BG[1] * 0.4, g * 0.6 + BG[2] * 0.4]
}

function mix(a: number[], b: number[], t: number) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/** robust range: 99th percentile of |values| from a sample */
export function robustRange(data: Float32Array, offset: number, n: number, sequential: boolean): number {
  const step = Math.max(1, Math.floor(n / 20000))
  const s: number[] = []
  for (let i = 0; i < n; i += step) {
    const v = data[offset + i]
    if (Number.isFinite(v)) s.push(sequential ? v : Math.abs(v))
  }
  if (!s.length) return 1
  s.sort((a, b) => a - b)
  return s[Math.min(s.length - 1, Math.floor(s.length * 0.99))] || s[s.length - 1] || 1
}

export function fmt(v: number, digits = 4) {
  if (v === -Infinity) return '−∞'
  if (!Number.isFinite(v)) return String(v)
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(2).replace('-', '−')
  return v.toFixed(digits).replace('-', '−')
}

export function Heatmap(p: Props) {
  const { rows, cols, offset = 0, scale = 'diverging', height = 300, maskNegInf } = p
  const cachedRows = Math.min(rows, Math.max(0, p.cachedRows ?? 0))
  const data = p.data.array
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [width, setWidth] = useState(600)
  const [hover, setHover] = useState<{ r: number; c: number; x: number; y: number } | null>(null)
  const [labelHover, setLabelHover] = useState(-1)
  const labelW = p.rowLabels ? (p.labelWidth ?? 76) : 0
  const topH = p.colMarkLabels ? 16 : 0

  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new (winOf(el).ResizeObserver)(() => setWidth(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const range = useMemo(() => p.range ?? robustRange(data, offset, rows * cols, scale === 'sequential'), [p.range, data, offset, rows, cols, scale])

  // primitive keys so a new array/object with the same content does not trigger a redraw
  const marksKey = p.colMarks?.join(',') ?? ''
  const selR = p.selected?.r ?? -1, selC = p.selected?.c ?? -1
  const plotW = Math.max(10, width - labelW)
  const plotH = Math.max(10, height - topH)
  const cellW = plotW / cols
  const cellH = plotH / rows

  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const dpr = winOf(c).devicePixelRatio || 1
    const W = Math.max(1, Math.floor(plotW * dpr)), H = Math.max(1, Math.floor(plotH * dpr))
    c.width = W; c.height = H
    c.style.width = plotW + 'px'; c.style.height = plotH + 'px'
    const ctx = c.getContext('2d')!
    const img = ctx.createImageData(W, H)
    const px = img.data
    // pixel → matrix cell(s); when several cells fall on one pixel, keep the largest |value|
    const colsPerPx = cols / W, rowsPerPx = rows / H
    const colStart = new Int32Array(W + 1), rowStart = new Int32Array(H + 1)
    for (let x = 0; x <= W; x++) colStart[x] = Math.min(cols, Math.floor(x * colsPerPx))
    for (let y = 0; y <= H; y++) rowStart[y] = Math.min(rows, Math.floor(y * rowsPerPx))
    const rowVals = new Float32Array(W)
    for (let y = 0; y < H; y++) {
      const r0 = rowStart[y], r1 = Math.max(r0 + 1, rowStart[y + 1])
      if (y > 0 && r0 === rowStart[y - 1] && r1 === Math.max(rowStart[y - 1] + 1, rowStart[y])) {
        px.copyWithin(y * W * 4, (y - 1) * W * 4, y * W * 4)
        continue
      }
      for (let x = 0; x < W; x++) {
        const c0 = colStart[x], c1 = Math.max(c0 + 1, colStart[x + 1])
        let best = 0, bestAbs = -1
        for (let r = r0; r < r1; r++) {
          const base = offset + r * cols
          for (let cc = c0; cc < c1; cc++) {
            const v = data[base + cc]
            const a = v === -Infinity ? -0.5 : Math.abs(v)
            if (a > bestAbs) { bestAbs = a; best = v }
          }
        }
        rowVals[x] = best
      }
      const grey = r0 < cachedRows
      for (let x = 0; x < W; x++) {
        const v = rowVals[x]
        let col: number[]
        if (v === -Infinity || (maskNegInf && !Number.isFinite(v))) col = [27, 33, 43]
        else if (scale === 'sequential') col = mix(BG, SEQ, Math.min(1, Math.sqrt(Math.max(0, v) / range)))
        else col = mix(BG, v < 0 ? NEG : POS, Math.min(1, Math.abs(v) / range))
        if (grey) col = dim(col)
        const o = (y * W + x) * 4
        px[o] = col[0]; px[o + 1] = col[1]; px[o + 2] = col[2]; px[o + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
    // separators
    if (p.colMarks) {
      ctx.fillStyle = 'rgba(230,233,239,0.55)'
      for (const m of p.colMarks) ctx.fillRect(Math.round((m / cols) * W), 0, Math.max(1, dpr), H)
    }
    // boundary between rows reused from the cache and rows computed in this pass
    if (cachedRows > 0) {
      ctx.fillStyle = NEW_LINE
      ctx.fillRect(0, Math.round((cachedRows / rows) * H) - Math.round(dpr), W, Math.max(2, Math.round(2 * dpr)))
    }
    if (p.selected && p.selected.r < rows) {
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 2 * dpr
      const sel = p.selected
      if (cellW * dpr >= 3) ctx.strokeRect(sel.c * cellW * dpr, sel.r * cellH * dpr, Math.max(2, cellW * dpr), cellH * dpr)
      else ctx.strokeRect(0, sel.r * cellH * dpr, W, cellH * dpr)
    }
  }, [data, offset, rows, cols, plotW, plotH, range, scale, marksKey, selR, selC, maskNegInf, cellW, cellH, cachedRows]) // eslint-disable-line react-hooks/exhaustive-deps

  const locate = (e: React.MouseEvent) => {
    const rect = (e.currentTarget as HTMLElement).getBoundingClientRect()
    const x = e.clientX - rect.left, y = e.clientY - rect.top
    const c = Math.min(cols - 1, Math.max(0, Math.floor(x / cellW)))
    const r = Math.min(rows - 1, Math.max(0, Math.floor(y / cellH)))
    return { r, c, x, y }
  }

  const showVals = p.showValues && cellW >= 30 && cellH >= 18
  const hv = hover ? data[offset + hover.r * cols + hover.c] : 0

  return (
    <div ref={wrap} className="hm" style={{ height }}>
      {p.colMarkLabels && (
        <div className="hm-top" style={{ marginLeft: labelW, height: topH }}>
          {p.colMarkLabels.map((l, i) => {
            const marks = [0, ...(p.colMarks ?? []), cols]
            const a = marks[i], b = marks[i + 1] ?? cols
            return <span key={i} style={{ left: `${(a / cols) * 100}%`, width: `${((b - a) / cols) * 100}%` }}>{l}</span>
          })}
        </div>
      )}
      <div style={{ display: 'flex' }}>
        {p.rowLabels && (
          <RowLabels labels={p.rowLabels} rows={rows} cellH={cellH} width={labelW} height={plotH} cachedRows={cachedRows}
            selected={p.selected?.r ?? -1} hovered={hover?.r ?? labelHover}
            onHover={setLabelHover} onSelect={r => p.onSelect?.(r, p.selected?.c ?? 0)} />
        )}
        <div style={{ position: 'relative', width: plotW, height: plotH, cursor: 'crosshair' }}
          onMouseMove={e => setHover(locate(e))}
          onMouseLeave={() => setHover(null)}
          onClick={e => { const l = locate(e); p.onSelect?.(l.r, l.c) }}>
          <canvas ref={canvas} />
          {showVals && (
            <div className="hm-vals">
              {Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => {
                const v = data[offset + r * cols + c]
                if (v === -Infinity) return null
                return <span key={r * cols + c} className={r < cachedRows ? 'cached' : undefined} style={{ left: c * cellW, top: r * cellH, width: cellW, height: cellH, lineHeight: `${cellH}px` }}>{scale === 'sequential' ? v.toFixed(2).replace(/^0/, '') : v.toFixed(1)}</span>
              }))}
            </div>
          )}
          {hover && (
            <div className="tip" style={{ left: Math.min(hover.x + 12, plotW - 150), top: hover.y + 14 }}>
              [{hover.r}, {hover.c}] = <b>{fmt(hv)}</b>{hover.r < cachedRows ? ' · cached' : cachedRows > 0 ? ' · new' : ''}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

/**
 * A row label. A trailing row number ("token 12") is kept whole: only the token text is cut
 * with an ellipsis when the label is too wide.
 */
function LabelText({ text }: { text: string }) {
  const m = /^([\s\S]*) (\d+)$/.exec(text)
  if (!m) return <span className="t">{text}</span>
  return <><span className="t">{m[1]}</span><span className="n">{m[2]}</span></>
}

/** height (px) one label needs so that neighbouring labels do not overlap */
const LABEL_H = 12

/** smallest "round" stride (1, 2, 5, 10, 20, 50, …) that is at least `min` */
function niceStride(min: number) {
  for (let m = 1; ; m *= 10) for (const k of [1, 2, 5]) if (k * m >= min) return k * m
}

interface RowLabelProps {
  labels: string[]
  rows: number
  cellH: number
  width: number
  height: number
  cachedRows: number
  selected: number
  hovered: number
  onHover: (r: number) => void
  onSelect: (r: number) => void
}

/**
 * Token labels to the left of a heatmap. When every row is tall enough, each row gets its label.
 * When rows are too thin (long prompts), only every Nth row is labelled (N chosen so labels do not
 * overlap), plus the selected row and the row under the mouse, which are drawn on top.
 */
function RowLabels(p: RowLabelProps) {
  const { rows, cellH, cachedRows } = p
  const rowAt = (e: React.MouseEvent) => {
    const y = e.clientY - (e.currentTarget as HTMLElement).getBoundingClientRect().top
    return Math.min(rows - 1, Math.max(0, Math.floor(y / cellH)))
  }
  const handlers = {
    onMouseMove: (e: React.MouseEvent) => p.onHover(rowAt(e)),
    onMouseLeave: () => p.onHover(-1),
    onClick: (e: React.MouseEvent) => p.onSelect(rowAt(e)),
  }

  if (cellH >= 8) {
    return (
      <div className="hm-labels" style={{ width: p.width, height: p.height }} {...handlers}>
        {p.labels.slice(0, rows).map((l, i) => (
          <div key={i} style={{ height: cellH, lineHeight: `${cellH}px`, fontSize: Math.min(12, Math.max(8, cellH - 2)) }}
            className={(p.selected === i ? 'on' : i === p.hovered ? 'hov' : '') + (i < cachedRows ? ' cached' : '')}><LabelText text={l} /></div>
        ))}
      </div>
    )
  }

  const stride = niceStride(Math.ceil(LABEL_H / cellH))
  const top = (i: number) => Math.min(p.height - LABEL_H, Math.max(0, (i + 0.5) * cellH - LABEL_H / 2))
  const focus = [p.selected, p.hovered].filter((r, k, a) => r >= 0 && r < rows && a.indexOf(r) === k)
  // keep the labels clear of each other: skip a stride label that would touch the previous one
  // (labels at the edges are pushed inwards) or that a focused label would cover
  const shown: number[] = []
  for (let i = 0, last = -Infinity; i < rows; i += stride) {
    const t = top(i)
    if (t - last < LABEL_H || focus.some(f => Math.abs(t - top(f)) < LABEL_H)) continue
    shown.push(i)
    last = t
  }
  const label = (i: number, cls: string) => (
    <div key={cls + i} className={'sparse ' + cls + (i < cachedRows ? ' cached' : '')}
      style={{ top: top(i), height: LABEL_H, lineHeight: `${LABEL_H}px` }}>
      <LabelText text={p.labels[i]} />
    </div>
  )
  return (
    <div className="hm-labels sparse" style={{ width: p.width, height: p.height }} {...handlers}>
      {shown.map(i => label(i, ''))}
      {p.hovered >= 0 && p.hovered < rows && p.hovered !== p.selected && label(p.hovered, 'hov')}
      {p.selected >= 0 && p.selected < rows && label(p.selected, 'on')}
    </div>
  )
}
