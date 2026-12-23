// The "draw bar" of the Debugger's Probabilities / Sampling view: the 0–100% band split into one share per kept
// candidate (in the order the sampler walks them), so the random draw r can be seen landing in one share.
// Only values the run already used are read (SampleInfo); nothing is drawn again.
import type { SampleInfo } from '../engine/model'

export interface DrawSegment {
  /** candidate rank (0-based) of a single candidate; -1 for a merged "other" segment */
  rank: number
  /** token id of a single candidate; -1 for a merged segment */
  id: number
  /** how many candidates the segment holds (1 for a single candidate) */
  count: number
  /** start and end of the share on the 0–1 band (cumulative probability before and after it) */
  start: number
  end: number
  chosen: boolean
}

export interface DrawBar {
  segments: DrawSegment[]
  /** the draw r (only on the Sampling op with a temperature above 0) */
  draw?: number
  /** index into segments of the chosen candidate (only with a draw) */
  chosenSeg?: number
}

/** Candidates shown one by one before the rest are merged into "other" (only when more than this many are kept). */
export const DRAW_BAR_SINGLES = 20

/** Builds the band from a SampleInfo. `final` = the Sampling op (the draw is known); otherwise the Probabilities op. */
export function drawBar(info: SampleInfo, final: boolean): DrawBar {
  const n = Math.min(info.kept, info.ids.length)
  const starts: number[] = []
  let acc = 0
  for (let i = 0; i < n; i++) { starts.push(acc); acc += info.probs[i] }
  const withDraw = final && info.temperature > 0 && info.draw !== undefined
  const chosenRank = withDraw ? info.ids.indexOf(info.chosen!) : -1
  const single = (i: number): DrawSegment => ({ rank: i, id: info.ids[i], count: 1, start: starts[i], end: starts[i] + info.probs[i], chosen: i === chosenRank })
  const segments: DrawSegment[] = []
  if (n <= DRAW_BAR_SINGLES) {
    for (let i = 0; i < n; i++) segments.push(single(i))
  } else {
    // the first ones stay single; the rest is merged, except the chosen candidate, which keeps its own place and width
    const singles = DRAW_BAR_SINGLES - 1
    for (let i = 0; i < singles; i++) segments.push(single(i))
    const merge = (a: number, b: number) => { if (b > a) segments.push({ rank: -1, id: -1, count: b - a, start: starts[a], end: starts[b - 1] + info.probs[b - 1], chosen: false }) }
    if (chosenRank >= singles) {
      merge(singles, chosenRank)
      segments.push(single(chosenRank))
      merge(chosenRank + 1, n)
    } else merge(singles, n)
  }
  const out: DrawBar = { segments }
  if (withDraw) {
    out.draw = info.draw
    const k = segments.findIndex(s => s.chosen)
    if (k >= 0) out.chosenSeg = k
  }
  return out
}

/** A band position as a percentage, with two decimals by default, as in "58.93%". */
export const bandPct = (v: number, digits = 2) => (Math.min(1, Math.max(0, v)) * 100).toFixed(digits) + '%'

/** Decimals needed so both ends of a share read differently (2 for most shares; more only for a very narrow one, up to 8). */
export function bandDigits(start: number, end: number): number {
  let d = 2
  while (d < 8 && bandPct(start, d) === bandPct(end, d)) d++
  return d
}

/** A share's width (probability) as a percentage: two decimals, or three significant digits when that would read 0.00%. */
export const widthPct = (p: number) => (p * 100 >= 0.005 ? (p * 100).toFixed(2) : (p * 100).toPrecision(3)) + '%'
