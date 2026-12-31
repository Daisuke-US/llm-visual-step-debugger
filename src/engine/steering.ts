// Steering (activation addition, Turner et al. 2023): a direction in the residual stream, made from two prompts, is
// added at one block while the model generates.
//
// 1. Vector: prompts A and B each run with the end-of-text token in front (as a start-of-text token). At the residual
//    stream entering block `layer`, the rows of each prompt are averaged, leaving out that first token (its values are
//    far larger than the others in GPT-2 and would dominate the mean). vector = mean(A) − mean(B). When B is empty,
//    it is as many space tokens as A has tokens (the padding of the original method).
// 2. Steered run: scale × vector is added to the residual stream entering `layer`, at every position but the first,
//    for the prompt and for every generated token (model.ts, steerIf).
//
// Runs with several scales share the prompt, the settings and the seed, so any difference comes from the steering.

import { mulberry32, topIndices, unembed, type Steer } from './model'
import { createModel, type GenSettings } from './session'
import { encode, eot } from './tokenizer'
import type { Weights } from './weights'
import { Ablation } from './ablation'
import { Cancelled, generate, jobDevice, readText, scorePositions, type Control, type JobDevice, type PosScore, type RunOut } from './compare'

export interface SteerVector {
  layer: number
  /** token ids of A and B (without the start token); B is the space padding when the user left it empty */
  a: number[]
  b: number[]
  bPadded: boolean
  vector: Float32Array
  /** length (L2 norm) of the vector */
  norm: number
  /** mean length of the residual stream rows entering `layer` (A and B, without the start token): the scale of the stream it is added to */
  residNorm: number
  /** the mean residual rows of A and B themselves (vector = meanA − meanB) */
  meanA: Float32Array
  meanB: Float32Array
  /** tokens whose output logit the vector raises and lowers most (vector times the output matrix, no final norm) */
  up: { id: number; v: number }[]
  down: { id: number; v: number }[]
}

export interface SteerRun extends RunOut { scale: number }

export interface SteerResult {
  prompt: number[]
  settings: GenSettings
  vec: SteerVector
  /** one run per scale, in the order of `scales`; the scale 0 run is the unmodified model */
  runs: SteerRun[]
  /** the unsteered residual stream entering `vec.layer` at the prompt's last token (null for a one-token prompt, whose only position is never steered) */
  promptRow: Float32Array | null
  ms: number
  /** where the passes were computed (missing in results made before this was recorded) */
  device?: JobDevice
}

/** The scales of a sweep: −max, −max/2, 0, max/2, max (or just 0 and max). */
export function sweepScales(max: number, five = true): number[] {
  const m = Math.abs(max)
  if (!five) return [0, max]
  return m === 0 ? [0] : [-m, -m / 2, 0, m / 2, m]
}

const tick = () => new Promise(r => setTimeout(r, 0))

/** Mean of the residual rows entering `layer` (rows 1 … end) of `[start, ...ids]`, and the mean row length. */
async function meanRow(weights: Weights, ids: number[], layer: number, ctl: Control, start: number): Promise<{ mean: Float32Array; len: number }> {
  const m = createModel(weights)
  const all = [start, ...ids]
  const g = m.forward(all, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0))
  let n = 0
  for (let r = g.next(); !r.done; r = g.next()) if (++n % 8 === 0) { await tick(); if (ctl.cancelled) throw new Cancelled() }
  const d = m.cfg.nEmbd
  const rows = m.residualRows(layer)
  const mean = new Float32Array(d)
  let len = 0
  for (let i = 1; i < all.length; i++) {
    const r = rows.row(i)
    let s = 0
    for (let k = 0; k < d; k++) { mean[k] += r[k] / ids.length; s += r[k] * r[k] }
    len += Math.sqrt(s) / ids.length
  }
  return { mean, len }
}

export const vecNorm = (v: Float32Array) => { let s = 0; for (const x of v) s += x * x; return Math.sqrt(s) }

/**
 * Build the steering vector A − B at the residual stream entering block `layer`. A must have at least one token.
 * `start` is the token put in front of both (end-of-text), `pad` the token that fills an empty B (a space).
 */
export async function steeringVector(weights: Weights, layer: number, a: number[], b: number[], ctl: Control,
  start = eot(), pad = encode(' ')[0]): Promise<SteerVector> {
  if (!a.length) throw new Error('Direction A is empty')
  const bPadded = b.length === 0
  if (bPadded) b = Array(a.length).fill(pad)
  const A = await meanRow(weights, a, layer, ctl, start)
  const B = await meanRow(weights, b, layer, ctl, start)
  return { ...vectorFromMeans(weights, layer, A.mean, B.mean, (A.len + B.len) / 2), a, b, bPadded }
}

/**
 * A steering vector from two mean rows that were found another way (the Direction tab's sentence groups): the same
 * vector A − B, its length and the tokens it raises and lowers. `a` and `b` are left empty.
 */
export function vectorFromMeans(weights: Weights, layer: number, meanA: Float32Array, meanB: Float32Array, residNorm: number): SteerVector {
  const d = meanA.length
  const vector = new Float32Array(d)
  for (let k = 0; k < d; k++) vector[k] = meanA[k] - meanB[k]
  const nVocab = weights.config.nVocab
  const out = createModel(weights).outputMatrix()
  const lg = new Float32Array(nVocab)
  unembed(vector, out, nVocab, d, lg)
  const up = topIndices(lg, 5).map(id => ({ id, v: lg[id] }))
  const neg = lg.map(x => -x)
  const down = topIndices(neg, 5).map(id => ({ id, v: lg[id] }))
  return { layer, a: [], b: [], bPadded: false, vector, norm: vecNorm(vector), residNorm, meanA, meanB, up, down }
}

export const steerOf = (vec: SteerVector, scale: number): Steer | null => (scale === 0 ? null : { layer: vec.layer, vector: vec.vector, scale })

/** Generate from `prompt` once per scale with the same settings and seed. */
export async function steerSweep(weights: Weights, prompt: number[], settings: GenSettings, vec: SteerVector, scales: number[], ctl: Control): Promise<SteerResult> {
  const t0 = performance.now()
  const runs: SteerRun[] = []
  let promptRow: Float32Array | null = null
  if (prompt.length > 1) {
    const m = createModel(weights)
    const g = m.forward(prompt, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0))
    let n = 0
    for (let r = g.next(); !r.done; r = g.next()) if (++n % 8 === 0) { await tick(); if (ctl.cancelled) throw new Cancelled() }
    promptRow = Float32Array.from(m.residualRows(vec.layer).row(prompt.length - 1))
  }
  for (const scale of scales) {
    const out = await generate(weights, prompt, settings, Ablation.none, ctl, `Generating with strength ${scale}`, steerOf(vec, scale))
    runs.push({ ...out, scale })
  }
  return { prompt, settings, vec, runs, promptRow, ms: performance.now() - t0, device: jobDevice(ctl) }
}

/** The steered model reads the unmodified (scale 0) text: probability of each of its tokens and KL, per position. */
export async function steerScores(weights: Weights, prompt: number[], base: RunOut, vec: SteerVector, scale: number, ctl: Control): Promise<PosScore[]> {
  const read = await readText(weights, prompt, base.ids, Ablation.none, ctl, steerOf(vec, scale))
  return scorePositions(base, read)
}

/**
 * A 2D picture of the steering vector: the flat plane through three points of the residual stream, the mean rows of
 * A and B and the prompt's row. The midpoint of A and B is the centre, the horizontal axis is the direction A − B and
 * the vertical one the rest of the way to the prompt, so every distance between the three points is true. Adding
 * s × (A − B) moves the prompt exactly s × |A − B| to the right, so the steered points lie in the same plane.
 */
export function steerPlane(vec: SteerVector, row: Float32Array | null) {
  const d = vec.vector.length, h = vec.norm / 2
  if (!row) return { a: [h, 0] as [number, number], b: [-h, 0] as [number, number], prompt: null, step: vec.norm }
  let q1 = 0
  const q = new Float32Array(d)
  for (let k = 0; k < d; k++) { q[k] = row[k] - (vec.meanA[k] + vec.meanB[k]) / 2; q1 += q[k] * vec.vector[k] / (vec.norm || 1) }
  for (let k = 0; k < d; k++) q[k] -= q1 * vec.vector[k] / (vec.norm || 1)
  return { a: [h, 0] as [number, number], b: [-h, 0] as [number, number], prompt: [q1, vecNorm(q)] as [number, number], step: vec.norm }
}
