// Data behind the 2D attention views of the 3D page (Arcs, Heatmap, Text): ranking, the share of each
// cached value in a head's output, and one attention row per block. No drawing here, so it can be tested.

import type { LanguageModel } from './model'
import type { Session } from './session'
import { attentionRow, type HeadPick } from './kv3d'

/** Positions 0..n-1 sorted by weight, highest first (ties: earlier position first), at most k. */
export function topIndices(w: ArrayLike<number>, n: number, k = n): number[] {
  const idx = Array.from({ length: Math.min(n, w.length) }, (_, i) => i)
  idx.sort((a, b) => w[b] - w[a] || a - b)
  return idx.slice(0, k)
}

/**
 * How much of the head's output comes from each cached value: w_j · |V_j| normalised to sum to 1
 * (|V_j| = length of the value vector). A large weight on a short value adds little to the output.
 */
export function valueShares(m: LanguageModel, layer: number, head: number, query: number, weights: Float32Array): Float32Array {
  const g = m.kvHeadOf(head)
  const s = new Float32Array(query + 1)
  let total = 0
  for (let j = 0; j <= query; j++) {
    const kv = m.kvAt(layer, j, g)
    if (!kv) break
    let n2 = 0
    for (let t = 0; t < kv.v.length; t++) n2 += kv.v[t] * kv.v[t]
    s[j] = weights[j] * Math.sqrt(n2)
    total += s[j]
  }
  if (total > 0) for (let j = 0; j <= query; j++) s[j] /= total
  return s
}

/**
 * The attention row of `query` in every block, for one head or the mean of the heads switched on.
 * null for a block that has not computed this query yet (later blocks while the token is in progress).
 */
export function blockRows(session: Session, head: HeadPick, query: number): (Float32Array | null)[] {
  const m = session.model
  return Array.from({ length: m.cfg.nLayer }, (_, l) => {
    if (!m.attnProbs(l)[0]?.[query]) return null
    return attentionRow(m, l, head, query, session.ablation.offHeadsIn(l))?.weights ?? null
  })
}
