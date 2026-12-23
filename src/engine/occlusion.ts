// Input importance by occlusion (Experiment page; also called erasure, Li et al. 2016, "Understanding Neural
// Networks through Representation Erasure"). Each token of the prompt in turn is replaced by a space (or removed),
// the prompt runs again, and the drop in the answer's probability says how much the answer depended on that token.
// No gradients are needed: only forward passes.
//
// With "replace", the occluded run has the same positions as the original, so the residual stream of both can be
// compared at every block and position: the change map shows the effect starting at the occluded position and
// spreading to later positions as it goes up the blocks (attention only looks back, so earlier positions never
// change).
//
// Speed: positions before the occluded one are identical to the original run, so they are copied (copyPrefix).

import { mulberry32, softmaxInPlace, topIndices, type LanguageModel } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { drive, type Control } from './compare'

export type OccludeMode = 'replace' | 'remove'

export interface OccludeSettings {
  tokens: number[]
  /** positions to try (others, such as chat template tokens, are left alone) */
  positions: number[]
  /** the answer; null = the most likely next token of the original prompt */
  answer: number | null
  mode: OccludeMode
  /** token put in place of the occluded one (replace mode) */
  filler: number
}

export interface OccludeCell {
  pos: number
  /** probability and logit of the answer, and the most likely token, with this token occluded */
  p: number
  logit: number
  top: { id: number; p: number }[]
  /** replace mode: relative change of the residual stream, [block 0 … nLayer][position] (|x' − x| / |x|) */
  change: Float32Array[] | null
}

export interface OccludeResult {
  settings: OccludeSettings
  answer: number
  p: number
  logit: number
  top: { id: number; p: number }[]
  cells: OccludeCell[]
  ms: number
}

const greedy = { temperature: 0, topK: 0, topP: 1 }

function summary(m: LanguageModel, answer: number) {
  const lg = m.lastLogits!
  const p = Float32Array.from(lg)
  softmaxInPlace(p)
  return { p: p[answer], logit: lg[answer], top: topIndices(p, 3).map(id => ({ id, p: p[id] })) }
}

function changeMap(a: LanguageModel, b: LanguageModel): Float32Array[] {
  const { nLayer } = a.cfg
  const out: Float32Array[] = []
  for (let l = 0; l <= nLayer; l++) {
    const ra = a.residualRows(l), rb = b.residualRows(l)
    const row = new Float32Array(ra.rows)
    for (let p = 0; p < ra.rows; p++) {
      const x = ra.row(p), y = rb.row(p)
      let dn = 0, xn = 0
      for (let j = 0; j < x.length; j++) { const t = y[j] - x[j]; dn += t * t; xn += x[j] * x[j] }
      row[p] = Math.sqrt(dn) / Math.max(1e-6, Math.sqrt(xn))
    }
    out.push(row)
  }
  return out
}

export async function occludeAll(weights: Weights, s: OccludeSettings, ctl: Control, onCell?: (r: OccludeResult) => void): Promise<OccludeResult> {
  const t0 = performance.now()
  const T = s.tokens.length
  if (!T) throw new Error('The prompt is empty')
  ctl.onProgress?.('Occluding tokens', 0, s.positions.length + 1)
  const base = createModel(weights)
  await drive(base.forward(s.tokens, 0, greedy, mulberry32(0)), ctl)
  const p0 = Float32Array.from(base.lastLogits!)
  softmaxInPlace(p0)
  const answer = s.answer ?? topIndices(p0, 1)[0]
  const r: OccludeResult = { settings: s, answer, ...summary(base, answer), cells: [], ms: 0 }
  for (let i = 0; i < s.positions.length; i++) {
    const pos = s.positions[i]
    ctl.onProgress?.('Occluding tokens', i + 1, s.positions.length + 1)
    const toks = s.mode === 'replace' ? s.tokens.map((t, k) => (k === pos ? s.filler : t)) : s.tokens.filter((_, k) => k !== pos)
    if (!toks.length) continue
    const m = createModel(weights)
    const q = Math.min(pos, toks.length - 1)
    m.copyPrefix(base, q)
    await drive(m.forward(toks.slice(q), 0, greedy, mulberry32(0)), ctl)
    r.cells.push({ pos, ...summary(m, answer), change: s.mode === 'replace' ? changeMap(base, m) : null })
    r.ms = performance.now() - t0
    onCell?.(r)
  }
  r.ms = performance.now() - t0
  return r
}
