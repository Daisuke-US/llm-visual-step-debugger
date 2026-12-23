// Data behind the 3D "Filter" view: the forward pass of one token drawn as a stack of cloths (one per block),
// with the current op's values on the block being computed, and the ops of that block one by one in Focus.
// Everything comes from the steps the session already recorded for the current token: nothing is recomputed.
// No drawing here, so it can be tested.

import type { OpKind, Step } from './model'
import type { Session } from './session'

/** A cloth: a [rows × cols] grid of values, already reduced for drawing. */
export interface Grid {
  rows: number
  cols: number
  /** row-major, rows × cols */
  data: Float32Array
  /** height scale: values beyond ±range are clipped (99th percentile of |values|) */
  range: number
  /** first token (row) shown; earlier rows were left out */
  firstRow: number
  /** columns of the original tensor; each drawn column stands for ⌈colsFull / cols⌉ of them */
  colsFull: number
  /** rows of the original tensor */
  rowsFull: number
  /** where the newest token reacts most: the largest |value| of the last row (drawn column, original column, value) */
  peak: { col: number; full: number; value: number }
  /** columns are cached tokens (attention), not dimensions */
  keys?: boolean
}

export type SheetState = 'done' | 'current' | 'pending'

/**
 * Where the drop passed on a finished sheet: the spot where the newest token reacted most.
 * - token: the token it read most in that block (attention weights, mean of the heads); the newest token itself
 *   on Embedding and Final norm
 * - dim: the dimension that sheet changed most for the newest token (block output minus block input; on Embedding
 *   and Final norm, the largest |value| of the output)
 */
export interface Spot {
  /** token (row of the full tensor) */
  token: number
  /** attention weight of that token (mean of the heads), null on Embedding and Final norm */
  weight: number | null
  /** dimension (column of the full tensor) */
  dim: number
  /** the change (or value) at that dimension */
  value: number
}

export interface Sheet {
  /** -1 = Embedding, 0..nLayer-1 = blocks, nLayer = Final norm */
  layer: number
  /** where the drop passed (finished sheets only) */
  spot?: Spot
  label: string
  state: SheetState
  /** the op whose values are shown (the block output for finished blocks) */
  op: OpKind | null
  grid: Grid | null
}

export interface Candidate { id: number; p: number }

export interface Tower {
  sheets: Sheet[]
  /** index into sheets of the sheet the drop is on */
  dropAt: number
  /** next-token candidates once the probabilities are computed (top 5) */
  candidates: Candidate[] | null
  /** chosen token once sampled */
  chosen: number | null
}

export const TOWER_ROWS = 48
export const TOWER_COLS = 96
export const FOCUS_ROWS = 48
export const FOCUS_COLS = 192

/** 99th percentile of |v| over finite values (sampled for big arrays). */
export function clipRange(a: Float32Array): number {
  const step = Math.max(1, Math.floor(a.length / 20000))
  const s: number[] = []
  for (let i = 0; i < a.length; i += step) { const v = a[i]; if (Number.isFinite(v)) s.push(Math.abs(v)) }
  if (!s.length) return 1
  s.sort((x, y) => x - y)
  return s[Math.min(s.length - 1, Math.floor(s.length * 0.99))] || s[s.length - 1] || 1
}

/**
 * Reduce a row-major [rowsFull × colsFull] matrix to at most maxRows × maxCols: keep the last maxRows rows
 * (the newest tokens), and merge neighbouring columns keeping the value with the largest |v| (so outliers
 * stay visible). Non-finite values (masked attention scores) become 0.
 */
export function reduceGrid(src: Float32Array, rowsFull: number, colsFull: number, maxRows: number, maxCols: number, offset = 0): Grid {
  const rows = Math.min(rowsFull, maxRows)
  const firstRow = rowsFull - rows
  const cols = Math.min(colsFull, maxCols)
  const data = new Float32Array(rows * cols)
  for (let r = 0; r < rows; r++) {
    const base = offset + (firstRow + r) * colsFull
    for (let c = 0; c < cols; c++) {
      const c0 = Math.floor((c * colsFull) / cols), c1 = Math.max(c0 + 1, Math.floor(((c + 1) * colsFull) / cols))
      let best = 0
      for (let k = c0; k < c1; k++) { const v = src[base + k]; if (Number.isFinite(v) && Math.abs(v) > Math.abs(best)) best = v }
      data[r * cols + c] = best
    }
  }
  // the peak of the newest token, found in the full row (not the merged one) so the original column is exact
  const peak = { col: 0, full: 0, value: 0 }
  const lastBase = offset + (rowsFull - 1) * colsFull
  for (let k = 0; k < colsFull; k++) {
    const v = src[lastBase + k]
    if (Number.isFinite(v) && Math.abs(v) > Math.abs(peak.value)) { peak.full = k; peak.value = v }
  }
  for (let c = 0; c < cols; c++) if (Math.floor(((c + 1) * colsFull) / cols) > peak.full) { peak.col = c; break }
  return { rows, cols, data, range: clipRange(data), firstRow, colsFull, rowsFull, peak }
}

/** Is this step a [T, C] matrix (one row per token)? */
export function isRowOp(s: Step) { return s.shape.length === 2 }
/** Is this step attention weights or scores [H, T, T]? */
export function isAttnOp(s: Step) { return s.shape.length === 3 }

/** Mean over heads of an [H, T, T] tensor, masked entries (−∞) counted as 0. */
export function headMean(s: Step): Float32Array {
  const [H, T, T2] = s.shape
  const out = new Float32Array(T * T2)
  for (let h = 0; h < H; h++) {
    const o = h * T * T2
    for (let i = 0; i < T * T2; i++) { const v = s.data[o + i]; if (Number.isFinite(v)) out[i] += v / H }
  }
  return out
}

/** The grid of a step, as drawn on a cloth. Attention: one head (or the mean of all heads with head = 'avg'). */
export function gridOf(s: Step, maxRows: number, maxCols: number, head: number | 'avg' = 'avg'): Grid | null {
  if (isRowOp(s)) return reduceGrid(s.data, s.shape[0], s.shape[1], maxRows, maxCols)
  if (isAttnOp(s)) {
    const [H, T, T2] = s.shape
    const h = Math.max(0, Math.min(H - 1, head === 'avg' ? 0 : head))
    const src = head === 'avg' ? headMean(s) : s.data
    const off = head === 'avg' ? 0 : h * T * T2
    const g = reduceGrid(src, T, T2, maxRows, maxCols, off)
    g.keys = true
    // attention: the key the newest token reads most is the largest score / weight (a big negative score
    // means "ignore"), among the keys it can see (masked −∞ and, in the mean, 0 are skipped)
    const base = off + (T - 1) * T2
    let best = -Infinity, at = 0
    for (let k = 0; k < T2; k++) { const v = src[base + k]; if (Number.isFinite(v) && v !== 0 && v > best) { best = v; at = k } }
    if (best > -Infinity) {
      g.peak = { col: 0, full: at, value: best }
      for (let c = 0; c < g.cols; c++) if (Math.floor(((c + 1) * T2) / g.cols) > at) { g.peak.col = c; break }
    }
    return g
  }
  return null
}

/** Top candidates of a probabilities vector. */
export function topK(p: ArrayLike<number>, k: number): Candidate[] {
  const best: Candidate[] = []
  for (let i = 0; i < p.length; i++) {
    const v = p[i]
    if (best.length < k || v > best[best.length - 1].p) {
      best.push({ id: i, p: v })
      best.sort((a, b) => b.p - a.p)
      if (best.length > k) best.pop()
    }
  }
  return best
}

/** Steps of the current token up to the debugger's cursor. */
function stepsSoFar(session: Session): Step[] {
  return session.cursor < 0 ? [] : session.steps.slice(0, session.cursor + 1)
}

/** Which sheet an op belongs to: -1 Embedding, a block, or nLayer for the final ops. */
export function sheetOf(s: Step, nLayer: number): number {
  if (s.kind === 'embed') return -1
  return s.layer >= 0 ? s.layer : nLayer
}

/** The whole tower at the session's current step. */
export function buildTower(session: Session, maxRows = TOWER_ROWS, maxCols = TOWER_COLS): Tower {
  const nLayer = session.model.cfg.nLayer
  const steps = stepsSoFar(session)
  const cur = steps[steps.length - 1] ?? null
  const curSheet = cur ? sheetOf(cur, nLayer) : -1
  const sheets: Sheet[] = []
  for (let l = -1; l <= nLayer; l++) {
    const label = l < 0 ? 'Embedding' : l === nLayer ? 'Final norm' : `Block ${l}`
    const outKind: OpKind = l < 0 ? 'embed' : l === nLayer ? 'ln_f' : 'resid2'
    const out = steps.find(s => sheetOf(s, nLayer) === l && s.kind === outKind)
    let state: SheetState = !cur ? 'pending' : l < curSheet ? 'done' : l === curSheet ? 'current' : 'pending'
    // the final sheet stays "current" through logits / probs / sample; a finished block whose output is the current op is current
    let shown: Step | undefined = state === 'done' ? out : state === 'current' ? (l === nLayer ? out ?? cur! : cur!) : undefined
    if (state === 'current' && shown && !isRowOp(shown) && !isAttnOp(shown)) shown = out
    if (state === 'done' && !out) state = 'pending'
    sheets.push({ layer: l, label, state, op: shown?.kind ?? null, grid: shown ? gridOf(shown, maxRows, maxCols) : null })
  }
  const probsStep = steps.find(s => s.kind === 'probs' || s.kind === 'sample')
  const sample = steps.find(s => s.kind === 'sample')
  const chosen = sample?.sample?.chosen ?? null
  let candidates: Candidate[] | null = null
  if (probsStep) {
    const info = probsStep.sample
    candidates = info?.ids.length ? info.ids.slice(0, 5).map((id, i) => ({ id, p: info.probs[i] })) : topK(probsStep.data, 5)
    // a sampled token outside the top 5 is added at the end, so the drop that falls is always shown
    if (chosen !== null && !candidates.some(c => c.id === chosen)) {
      const k = info ? info.ids.indexOf(chosen) : -1
      candidates.push({ id: chosen, p: k >= 0 ? info!.probs[k] : probsStep.data[chosen] })
    }
  }
  // the route of the drop through the finished sheets
  const lastRow = (st: Step) => { const C = st.shape[1]; return st.data.subarray((st.shape[0] - 1) * C, st.shape[0] * C) }
  const outOf = (l: number) => steps.find(s => sheetOf(s, nLayer) === l && s.kind === (l < 0 ? 'embed' : l === nLayer ? 'ln_f' : 'resid2'))
  sheets.forEach((sh, i) => {
    if (sh.state !== 'done') return
    const out = outOf(sh.layer)
    if (!out || !isRowOp(out)) return
    const T = out.shape[0], o = lastRow(out)
    const inp = sh.layer >= 0 && sh.layer < nLayer ? outOf(sh.layer - 1) : undefined
    const prev = inp && isRowOp(inp) && inp.shape[1] === out.shape[1] ? lastRow(inp) : null
    let dim = 0, value = 0
    for (let k = 0; k < o.length; k++) {
      const v = prev ? o[k] - prev[k] : o[k]
      if (Number.isFinite(v) && Math.abs(v) > Math.abs(value)) { dim = k; value = v }
    }
    let token = T - 1, weight: number | null = null
    const sm = sh.layer >= 0 && sh.layer < nLayer ? steps.find(s => s.layer === sh.layer && s.kind === 'softmax') : undefined
    if (sm && isAttnOp(sm)) {
      const [, Ts, T2] = sm.shape
      const mean = headMean(sm)
      let best = -Infinity
      for (let k = 0; k < T2; k++) { const v = mean[(Ts - 1) * T2 + k]; if (v > best) { best = v; token = k } }
      weight = best
    }
    sh.spot = { token, weight, dim, value }
  })
  return { sheets, dropAt: cur ? curSheet + 1 : 0, candidates, chosen }
}

export interface FocusLayer {
  step: Step
  grid: Grid | null
}

/** Focus: the ops of the current block (or Embedding / the final ops) up to the cursor, newest last (at most `keep`). */
export function buildFocus(session: Session, head: number | 'avg', keep = 4, maxRows = FOCUS_ROWS, maxCols = FOCUS_COLS): { sheet: number; layers: FocusLayer[] } {
  const nLayer = session.model.cfg.nLayer
  const steps = stepsSoFar(session)
  const cur = steps[steps.length - 1]
  if (!cur) return { sheet: -1, layers: [] }
  const sheet = sheetOf(cur, nLayer)
  const mine = steps.filter(s => sheetOf(s, nLayer) === sheet).slice(-keep)
  return { sheet, layers: mine.map(s => ({ step: s, grid: gridOf(s, maxRows, maxCols, head) })) }
}
