// Finding a direction (Experiment page): two groups of sentences that differ in one way (positive / negative, past /
// present, …) each run through the model. At every block boundary, each sentence gives one row of the residual stream
// (its last token, or the average over its tokens). The direction of the boundary is the difference of the group
// means, mean(A) − mean(B) (the "difference of means" or "mass-mean" probe).
//
// How well it separates the groups: every sentence is projected onto the unit direction. The separation score is the
// gap between the groups' average projections divided by their spread (pooled standard deviation), like Cohen's d.
// The held-out accuracy leaves each sentence out in turn, builds the direction from the others, and checks on which
// side of the midpoint the left-out sentence falls: it tells whether the direction also works on sentences it was not
// made from.
//
// Each boundary also gets a 3D picture: the horizontal axis is the direction itself (0 = the midpoint between the
// groups), the other two are the two main directions (principal components) of what is left once the direction is
// taken out. The direction can go to the Steering tab (added at the same boundary, which is the residual stream
// entering that block) and to the Trajectory tab (drawn over the paths).

import { mulberry32, topIndices, unembed } from './model'
import { createModel } from './session'
import { eot } from './tokenizer'
import type { Weights } from './weights'
import { drive, Cancelled, type Control } from './compare'
import { principalAxes } from './trajectory'

export type DirPool = 'last' | 'mean'

export interface DirSettings {
  /** sentences of each group, as token ids (without the start token) */
  a: number[][]
  b: number[][]
  /** the row of a sentence: its last token, or the average over its tokens */
  pool: DirPool
}

export interface DirBlock {
  /** block boundary: the residual stream entering block `layer` (layer = nLayer: after the last block) */
  layer: number
  meanA: Float32Array
  meanB: Float32Array
  /** unit direction (meanA − meanB) / gap */
  u: Float32Array
  /** length of meanA − meanB */
  gap: number
  /** projection of the midpoint of the two means onto u */
  mid: number
  /** projection of every sentence onto u, minus mid (A then B, in input order) */
  projA: number[]
  projB: number[]
  /** (mean proj A − mean proj B) / pooled standard deviation */
  score: number
  /** share of sentences on their own group's side of the midpoint */
  acc: number
  /** the same, each sentence judged by a direction made without it */
  heldOut: number
  /** average length of the rows: the scale of the residual stream at this boundary */
  residNorm: number
  /** 3D coordinates of every sentence (A then B): [projection − mid, PC1, PC2 of the rest] */
  xyz: [number, number, number][]
  /** centre of all rows and the two other axes, to place a new sentence in the same picture */
  centre: Float32Array
  pcs: Float32Array[]
  /** tokens whose output logit the direction raises and lowers most (direction times the output matrix, no final norm) */
  up: { id: number; v: number }[]
  down: { id: number; v: number }[]
}

export interface DirResult {
  settings: DirSettings
  /** one per boundary, 0 … nLayer */
  blocks: DirBlock[]
  /** the boundary with the highest separation score */
  best: number
  ms: number
}

export interface DirTest {
  ids: number[]
  /** per boundary: where the sentence falls, −1 = B's centre, 0 = midpoint, +1 = A's centre */
  side: number[]
  /** per boundary: its point in the 3D picture */
  xyz: [number, number, number][]
}

const greedy = { temperature: 0, topK: 0, topP: 1 }
const tick = () => new Promise(r => setTimeout(r, 0))

/** Rows of one sentence at every boundary 0 … nLayer (with `start` in front, which is never part of a row). */
async function sentenceRows(weights: Weights, ids: number[], pool: DirPool, ctl: Control, start: number): Promise<Float32Array[]> {
  const m = createModel(weights)
  const all = [start, ...ids]
  await drive(m.forward(all, 0, greedy, mulberry32(0)), ctl)
  const { nLayer, nEmbd: d } = m.cfg
  const out: Float32Array[] = []
  for (let l = 0; l <= nLayer; l++) {
    const rows = m.residualRows(l)
    if (pool === 'last') { out.push(Float32Array.from(rows.row(all.length - 1))); continue }
    const v = new Float32Array(d)
    for (let i = 1; i < all.length; i++) { const r = rows.row(i); for (let k = 0; k < d; k++) v[k] += r[k] / ids.length }
    out.push(v)
  }
  return out
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s }
const norm = (a: ArrayLike<number>) => Math.sqrt(dot(a, a))

function meanOf(rows: Float32Array[], d: number): Float32Array {
  const m = new Float32Array(d)
  for (const r of rows) for (let k = 0; k < d; k++) m[k] += r[k] / rows.length
  return m
}

const avg = (v: number[]) => v.reduce((a, b) => a + b, 0) / (v.length || 1)
const variance = (v: number[]) => { const m = avg(v); return v.length > 1 ? v.reduce((a, b) => a + (b - m) * (b - m), 0) / (v.length - 1) : 0 }

/** Separation score: gap between the averages over the pooled standard deviation (Infinity when nothing spreads). */
export function separation(pa: number[], pb: number[]): number {
  const gap = avg(pa) - avg(pb)
  const sd = Math.sqrt((variance(pa) + variance(pb)) / 2)
  return sd > 1e-9 ? gap / sd : gap > 0 ? Infinity : 0
}

/** Direction, scores and picture of one boundary from the rows of both groups. */
export function blockOf(layer: number, A: Float32Array[], B: Float32Array[], out: Float32Array | null, nVocab: number): DirBlock {
  const d = A[0].length
  const meanA = meanOf(A, d), meanB = meanOf(B, d)
  const diff = new Float32Array(d)
  for (let k = 0; k < d; k++) diff[k] = meanA[k] - meanB[k]
  const gap = norm(diff)
  const u = new Float32Array(d)
  if (gap > 0) for (let k = 0; k < d; k++) u[k] = diff[k] / gap
  const mid = (dot(meanA, u) + dot(meanB, u)) / 2
  const projA = A.map(r => dot(r, u) - mid), projB = B.map(r => dot(r, u) - mid)
  const acc = (projA.filter(x => x > 0).length + projB.filter(x => x < 0).length) / (A.length + B.length)
  // held out: the means without the sentence, a direction from them, and the sentence's side of their midpoint
  let right = 0
  const judge = (r: Float32Array, own: Float32Array[], ownMean: Float32Array, other: Float32Array, sign: number) => {
    if (own.length < 2) return
    const n = own.length
    let pr = 0, pm = 0, nn = 0
    for (let k = 0; k < d; k++) {
      const m = (n * ownMean[k] - r[k]) / (n - 1)
      const dk = sign > 0 ? m - other[k] : other[k] - m
      pr += r[k] * dk; pm += ((m + other[k]) / 2) * dk; nn += dk * dk
    }
    if (nn > 0 && Math.sign(pr - pm) === sign) right++
  }
  for (const r of A) judge(r, A, meanA, meanB, 1)
  for (const r of B) judge(r, B, meanB, meanA, -1)
  const heldOut = right / (A.length + B.length)
  const residNorm = avg([...A, ...B].map(norm))
  // picture: centre all rows, take the direction out, two main directions of the rest
  const all = [...A, ...B]
  const centre = meanOf(all, d)
  const n = all.length
  const C = new Float32Array(n * d)
  all.forEach((r, i) => {
    let s = 0
    for (let k = 0; k < d; k++) s += (r[k] - centre[k]) * u[k]
    for (let k = 0; k < d; k++) C[i * d + k] = r[k] - centre[k] - s * u[k]
  })
  const pcs = n > 1 ? principalAxes(C, n, d, 2).axes : [new Float32Array(d), new Float32Array(d)]
  const xyz = all.map((_, i) => {
    const row = C.subarray(i * d, (i + 1) * d)
    return [i < A.length ? projA[i] : projB[i - A.length], dot(row, pcs[0]), dot(row, pcs[1])] as [number, number, number]
  })
  let up: DirBlock['up'] = [], down: DirBlock['down'] = []
  if (out) {
    const lg = new Float32Array(nVocab)
    unembed(diff, out, nVocab, d, lg)
    up = topIndices(lg, 5).map(id => ({ id, v: lg[id] }))
    down = topIndices(lg.map(x => -x), 5).map(id => ({ id, v: lg[id] }))
  }
  return { layer, meanA, meanB, u, gap, mid, projA, projB, score: separation(projA, projB), acc, heldOut, residNorm, xyz, centre, pcs, up, down }
}

/**
 * The boundary picked first: the highest score among the ones the Steering tab can use (0 … last − 1, the residual
 * stream entering a block), the embedding only if no later one does as well. The boundary after the last block is
 * shown too but not picked, since nothing could be added there.
 */
export function bestBlock(blocks: { score: number }[]): number {
  const n = blocks.length > 2 ? blocks.length - 1 : blocks.length
  let best = 0
  for (let l = 1; l < n; l++) if (blocks[l].score > blocks[best].score || (best === 0 && blocks[l].score >= blocks[0].score)) best = l
  return best
}

/** Run every sentence of both groups and build the direction at every boundary. */
export async function findDirections(weights: Weights, s: DirSettings, ctl: Control, start = eot()): Promise<DirResult> {
  const t0 = performance.now()
  const a = s.a.filter(x => x.length), b = s.b.filter(x => x.length)
  if (a.length < 2 || b.length < 2) throw new Error('Each group needs at least 2 sentences')
  const rowsA: Float32Array[][] = [], rowsB: Float32Array[][] = []
  const total = a.length + b.length
  for (let i = 0; i < total; i++) {
    ctl.onProgress?.('Running the sentences', i, total)
    const r = await sentenceRows(weights, i < a.length ? a[i] : b[i - a.length], s.pool, ctl, start)
    ;(i < a.length ? rowsA : rowsB).push(r)
  }
  const { nLayer, nVocab } = weights.config
  const out = createModel(weights).outputMatrix()
  const blocks: DirBlock[] = []
  for (let l = 0; l <= nLayer; l++) {
    ctl.onProgress?.('Comparing the groups', l, nLayer + 1)
    blocks.push(blockOf(l, rowsA.map(r => r[l]), rowsB.map(r => r[l]), out, nVocab))
    await tick()
    if (ctl.cancelled) throw new Cancelled()
  }
  return { settings: { ...s, a, b }, blocks, best: bestBlock(blocks), ms: performance.now() - t0 }
}

/** Where a row falls: −1 = B's centre, +1 = A's centre, and its point in the 3D picture. */
export function placeRow(bl: DirBlock, row: Float32Array): { side: number; xyz: [number, number, number] } {
  const p = dot(row, bl.u) - bl.mid
  const d = row.length
  const c = new Float32Array(d)
  let s = 0
  for (let k = 0; k < d; k++) { c[k] = row[k] - bl.centre[k]; s += c[k] * bl.u[k] }
  for (let k = 0; k < d; k++) c[k] -= s * bl.u[k]
  return { side: bl.gap > 0 ? p / (bl.gap / 2) : 0, xyz: [p, dot(c, bl.pcs[0]), dot(c, bl.pcs[1])] }
}

/** A new sentence (not in either group): its side of every boundary's direction. */
export async function testSentence(weights: Weights, r: DirResult, ids: number[], ctl: Control, start = eot()): Promise<DirTest> {
  if (!ids.length) throw new Error('The sentence is empty')
  ctl.onProgress?.('Running the new sentence', 0, 1)
  const rows = await sentenceRows(weights, ids, r.settings.pool, ctl, start)
  const placed = r.blocks.map(bl => placeRow(bl, rows[bl.layer]))
  return { ids, side: placed.map(x => x.side), xyz: placed.map(x => x.xyz) }
}

/** What the Steering and Trajectory tabs get: the direction of one boundary (and, for the paths, every boundary's). */
export interface DirHandoff {
  /** e.g. “Positive − Negative (8 + 8)” */
  label: string
  nameA: string
  nameB: string
  layer: number
  meanA: Float32Array
  meanB: Float32Array
  residNorm: number
  /** per boundary: unit direction, midpoint and half the gap, to colour any row by its side */
  sides: { u: Float32Array; mid: number; half: number }[]
}

export function handoff(r: DirResult, layer: number, nameA: string, nameB: string): DirHandoff {
  const bl = r.blocks[layer]
  return {
    label: `${nameA} − ${nameB} (${r.settings.a.length} + ${r.settings.b.length})`, nameA, nameB, layer,
    meanA: bl.meanA, meanB: bl.meanB, residNorm: bl.residNorm,
    sides: r.blocks.map(b => ({ u: b.u, mid: b.mid, half: b.gap / 2 })),
  }
}

/** Side of a row on a handed-off boundary (−1 = B's centre, +1 = A's centre). */
export function sideOf(h: DirHandoff, layer: number, row: ArrayLike<number>): number {
  const s = h.sides[layer]
  if (!s || s.half <= 0) return 0
  return (dot(row, s.u) - s.mid) / s.half
}
