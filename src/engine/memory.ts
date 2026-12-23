// What this tab's memory holds, for the machine monitor: the model weights, the key/value cache, and the other
// intermediate results the debugger keeps so that every step can be shown again (all layers' outputs for every
// token, attention scores and probabilities, the steps of the current token, the baseline of an experiment).
// Sizes come from the arrays themselves, so they are exact and work in every browser. An array shared by
// several places (a view of another array) is counted once.

import type { Weights } from './weights'
import type { Session } from './session'
import { Rows } from './model'

export interface AppMemory {
  /** parameters of the loaded model */
  weights: number
  /** keys and values of every token seen so far, in every block (the part of the cache that attention reads) */
  kv: number
  /** every other intermediate result kept for the debugger */
  kept: number
}

/** Bytes of the weights (counted once per underlying buffer). */
export function weightBytes(w: Weights): number {
  const seen = new Set<ArrayBufferLike>()
  let n = 0
  for (const t of w.tensors.values()) {
    if (seen.has(t.data.buffer)) continue
    seen.add(t.data.buffer)
    n += t.data.buffer.byteLength
  }
  return n
}

/** Adds the bytes of every Float32Array reachable from `x` (plain objects, arrays, Rows), skipping buffers already seen. */
function walk(x: unknown, seen: Set<ArrayBufferLike>, depth: number): number {
  if (!x || typeof x !== 'object' || depth > 4) return 0
  if (x instanceof Float32Array || x instanceof Int32Array || x instanceof Uint8Array) {
    if (seen.has(x.buffer)) return 0
    seen.add(x.buffer)
    return x.buffer.byteLength
  }
  if (x instanceof Rows) return walk(x.data, seen, depth + 1)
  if (Array.isArray(x)) {
    let n = 0
    for (const v of x) n += walk(v, seen, depth + 1)
    return n
  }
  // plain objects only (a layer's cache, a GPU pass's results): not class instances such as Weights or Ablation
  const proto = Object.getPrototypeOf(x)
  if (proto !== Object.prototype && proto !== null) return 0
  let n = 0
  for (const v of Object.values(x)) n += walk(v, seen, depth + 1)
  return n
}

export function appMemory(w: Weights | null, session: Session | null): AppMemory {
  const weights = w ? weightBytes(w) : 0
  if (!session) return { weights, kv: 0, kept: 0 }
  const seen = new Set<ArrayBufferLike>()
  // weight buffers are not intermediate results (the model may keep views of them)
  for (const t of (session.model.w as Weights).tensors.values()) seen.add(t.data.buffer)
  const m = session.model as unknown as Record<string, unknown>
  let all = 0
  for (const [k, v] of Object.entries(m)) if (k !== 'w') all += walk(v, seen, 0)
  for (const s of session.steps) all += walk(s.data, seen, 0)
  if (session.baseline) all += walk(session.baseline.probs, seen, 0)
  const { nLayer, nKvHead, headDim } = session.model.cfg
  const kv = Math.min(all, session.model.T * nLayer * 2 * nKvHead * headDim * 4)
  return { weights, kv, kept: all - kv }
}
