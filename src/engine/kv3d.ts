// Data behind the 3D page: which attention row to show at the debugger's current step, and the
// numbers of the meters (context window, KV memory, key reads). No drawing here, so it can be tested.

import type { LanguageModel } from './model'
import type { ModelConfig } from './weights'
import { opIndex, type Session } from './session'
import { editCovers } from './formulaOps'

/** 'avg' = mean over the heads that are switched on */
export type HeadPick = number | 'avg'

export interface AttnSnapshot {
  layer: number
  head: HeadPick
  /** position of the query (the token that reads the cache); keys are positions 0..query */
  query: number
  /** attention weights over positions 0..query (softmax output, sums to 1) */
  weights: Float32Array
  /** scores before softmax over positions 0..query (single head only) */
  scores: Float32Array | null
  /**
   * true: the current token has not reached this block's softmax yet at the debugger's step,
   * so the row shown is the previous token's (already in the cache)
   */
  stale: boolean
  /** first position computed in the same pass as the query; earlier ones were reused from the cache */
  newFrom: number
  /** heads of this block that are switched off (Experiment page) */
  offHeads: number[]
}

/** Has the current token computed block `layer`'s softmax at the session's current step? */
export function softmaxDone(session: Session, layer: number): boolean {
  const s = session.current
  if (!s) return false
  const m = session.model
  return s.index >= opIndex(m.cfg.nLayer, layer, 'softmax', m.arch)
}

/** Attention row of `query` for one head or the mean of the heads switched on; null if not computed. */
export function attentionRow(m: LanguageModel, layer: number, head: HeadPick, query: number, offHeads: number[] = []): { weights: Float32Array; scores: Float32Array | null } | null {
  const probs = m.attnProbs(layer)
  if (!probs.length || !probs[0][query]) return null
  const n = query + 1
  if (head !== 'avg') {
    const w = probs[head][query].slice(0, n)
    const sc = m.attnScores(layer)[head]?.[query]
    return { weights: w, scores: sc ? sc.slice(0, n) : null }
  }
  const heads = probs.map((_, h) => h).filter(h => !offHeads.includes(h))
  const use = heads.length ? heads : probs.map((_, h) => h)
  const w = new Float32Array(n)
  for (const h of use) { const r = probs[h][query]; for (let j = 0; j < n; j++) w[j] += r[j] }
  for (let j = 0; j < n; j++) w[j] /= use.length
  return { weights: w, scores: null }
}

/** Which query row the 3D views show for block `layer` at the debugger's current step. */
export interface RowAt {
  query: number
  /** the current token has not reached this block's softmax yet: the row is the previous token's */
  stale: boolean
  /** first position computed in the same pass as the query */
  newFrom: number
  offHeads: number[]
}

/**
 * The row to draw for block `layer` at the debugger's current step: the newest position once this
 * token's softmax of that block has run, otherwise the previous token's row (marked stale).
 * null when nothing is cached yet (the prompt's own pass before this block's softmax).
 */
export function rowAt(session: Session, layer: number): RowAt | null {
  const m = session.model
  const T = m.T
  if (!T || !session.current) return null
  const offHeads = session.ablation.offHeadsIn(layer)
  const passStart = m.newFromFor(T)
  if (softmaxDone(session, layer)) {
    if (!m.attnProbs(layer)[0]?.[T - 1]) return null
    return { query: T - 1, stale: false, newFrom: passStart, offHeads }
  }
  if (passStart === 0) return null
  const query = passStart - 1
  if (!m.attnProbs(layer)[0]?.[query]) return null
  return { query, stale: true, newFrom: m.newFromFor(query + 1), offHeads }
}

export function snapshot(session: Session, layer: number, head: HeadPick): AttnSnapshot | null {
  const r = rowAt(session, layer)
  if (!r) return null
  const row = attentionRow(session.model, layer, head, r.query, r.offHeads)
  if (!row) return null
  return { layer, head, ...r, ...row }
}

/** Attention rows of every head of block `layer` for `query` (each over positions 0..query). */
export function headRows(m: LanguageModel, layer: number, query: number): Float32Array[] {
  return m.attnProbs(layer).map(r => r[query].slice(0, query + 1))
}

/**
 * The head's output for the query: the attention-weighted sum of the cached values, Σ_j w_j · V_j
 * (headDim numbers). This is what the head adds before the output projection (unless it is switched off).
 */
export function mixValues(m: LanguageModel, layer: number, head: number, query: number, weights: Float32Array): Float32Array {
  const g = m.kvHeadOf(head)
  const out = new Float32Array(m.cfg.headDim)
  for (let j = 0; j <= query; j++) {
    const kv = m.kvAt(layer, j, g)
    if (!kv) break
    const w = weights[j]
    for (let t = 0; t < out.length; t++) out[t] += w * kv.v[t]
  }
  return out
}

/**
 * The standard attention formula for one weight, step by step, with the run's own numbers ("Show calculation"):
 * q·k → ÷ √d_k = score → exp(score − shift) → sum over the row → weight. The dot product is recomputed from the cached
 * query and key in double precision and checked against the score the model stored; the exponentials and their sum
 * are computed in double precision from the stored scores, and the weight is checked against the model's softmax.
 */
export interface AttnCalc {
  /** q·k (keys after RoPE in Llama) */
  dot: number
  dk: number
  /** dot / √d_k */
  scaled: number
  /** the score the model stored (what softmax read) */
  score: number
  /** subtracted from every score of the row before exp (0, or the row's largest score when the scores are large) */
  shift: number
  /** exp(score − shift) of this position */
  exp: number
  /** Σ exp(score_j − shift) over every position the query can read (0..query) */
  sum: number
  /** number of positions in the sum */
  n: number
  /** exp / sum */
  weight: number
  /** the weight the model computed */
  modelWeight: number
  /** key/value head read by this query head (grouped-query attention) and whether the model shares key heads */
  kvHead: number
  gqa: boolean
  /** the query and key are taken after RoPE (Llama) */
  rope: boolean
}
/** Why the standard formula would not explain the numbers shown, so no calculation is shown. */
export type CalcBlock = 'avg' | 'stale' | 'notComputed' | 'edited'

/** Above this largest score, the exponentials are shown with the row's largest score subtracted (exp(30) ≈ 1e13). */
export const CALC_SHIFT_ABOVE = 30

export function attnCalc(session: Session, layer: number, head: number | 'avg', query: number, pos: number, stale: boolean): AttnCalc | { blocked: CalcBlock } {
  if (head === 'avg') return { blocked: 'avg' }
  if (stale) return { blocked: 'stale' }
  const m = session.model
  // an edited Scores or Softmax formula changes what the weights are made of
  if (editCovers(m.edits, 'scores', layer) || editCovers(m.edits, 'softmax', layer) || m.hideFirst) return { blocked: 'edited' }
  const g = m.kvHeadOf(head)
  const q = m.queryAt(layer, query, head)
  const kv = m.kvAt(layer, pos, g)
  const row = m.attnScores(layer)[head]?.[query]
  const pr = m.attnProbs(layer)[head]?.[query]
  if (pos > query || !q || !kv || !row || !pr) return { blocked: 'notComputed' }
  const dk = q.length
  let dot = 0
  for (let t = 0; t < dk; t++) dot += q[t] * kv.k[t]
  let max = -Infinity
  for (let j = 0; j <= query; j++) if (row[j] > max) max = row[j]
  const shift = max > CALC_SHIFT_ABOVE ? max : 0
  let sum = 0
  for (let j = 0; j <= query; j++) sum += Math.exp(row[j] - shift)
  const exp = Math.exp(row[pos] - shift)
  return {
    dot, dk, scaled: dot / Math.sqrt(dk), score: row[pos], shift, exp, sum, n: query + 1, weight: exp / sum, modelWeight: pr[pos],
    kvHead: g, gqa: m.cfg.nKvHead < m.cfg.nHead, rope: m.arch.id === 'llama',
  }
}

/** Bytes of K and V kept per token: every block stores one key and one value per key/value head (float32). */
export function kvBytesPerToken(cfg: ModelConfig): number {
  return 2 * cfg.nLayer * cfg.nKvHead * cfg.headDim * 4
}

/** Dot products q·k computed for one new token when the context holds `contextTokens` tokens. */
export function keyReads(cfg: ModelConfig, contextTokens: number): number {
  return contextTokens * cfg.nHead * cfg.nLayer
}

export type ContextLevel = 'ok' | 'warn' | 'full'
/** Colour level of the context-window meter: amber from 80 %, red from 95 %. */
export function contextLevel(used: number, max: number): ContextLevel {
  const f = used / max
  return f >= 0.95 ? 'full' : f >= 0.8 ? 'warn' : 'ok'
}

export function formatBytes(b: number): string {
  if (b < 1024) return `${b} B`
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(b < 10 * 1024 ? 1 : 0)} KB`
  if (b < 1024 ** 3) return `${(b / 1024 ** 2).toFixed(b < 10 * 1024 ** 2 ? 2 : 1)} MB`
  return `${(b / 1024 ** 3).toFixed(2)} GB`
}
