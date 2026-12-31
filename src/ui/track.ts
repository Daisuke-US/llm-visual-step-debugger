// State shared by the comparison views (CR010, CR002, CR012), kept outside React so it survives tab and page changes:
//
// - the tracked token: one token followed at every position in the Experiment comparisons (switch parts off,
//   steering) and at every depth in the Analysis logit lens, with its probability and its rank over the whole
//   vocabulary, even when it is far outside the top 5;
// - the held result: one comparison kept in memory (never saved) so the next result can be compared with it.
//
// Both belong to one model (token ids differ between vocabularies): when another model is loaded they are released,
// and the held result says so once.

import { useSyncExternalStore } from 'react'
import { encode } from '../engine/tokenizer'
import type { PosScore } from '../engine/compare'

export interface Tracked { id: number; modelId: string }

export interface Held {
  modelId: string
  /** the tab that made it ('off' or 'steer') */
  tab: string
  /** short description of the change, e.g. "2 heads off" */
  label: string
  /** prompt tokens of the run, to say when the next result read another text */
  prompt: number[]
  scores: PosScore[]
  /** the changed run's full distribution at each position (temperature 1), when kept */
  dists: Float32Array[] | null
}

let tracked: Tracked | null = null
let held: Held | null = null
/** set when the held result was released because another model was loaded; cleared when it is next shown */
let releasedByModel = false
let version = 0
const listeners = new Set<() => void>()
const notify = () => { version++; for (const fn of listeners) fn() }
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } }
const getVersion = () => version

/** Re-renders the component when the tracked token or the held result changes. */
export function useTrack(): number { return useSyncExternalStore(subscribe, getVersion, getVersion) }

/** The tracked token for this model, or null. */
export function trackedId(modelId: string): number | null {
  return tracked && tracked.modelId === modelId ? tracked.id : null
}

export function setTracked(id: number | null, modelId: string) {
  tracked = id === null ? null : { id, modelId }
  notify()
}

/** The held result for this model, or null. */
export function heldFor(modelId: string): Held | null {
  return held && held.modelId === modelId ? held : null
}

export function hold(h: Held) { held = h; releasedByModel = false; notify() }
export function releaseHeld() { held = null; releasedByModel = false; notify() }

/** Call when a model is loaded: drops what belongs to another model. */
export function syncModel(modelId: string) {
  let changed = false
  if (tracked && tracked.modelId !== modelId) { tracked = null; changed = true }
  if (held && held.modelId !== modelId) { held = null; releasedByModel = true; changed = true }
  if (changed) notify()
}

/** True once after the held result was released by a model change (the view shows a note). */
export function wasReleasedByModel(): boolean { return releasedByModel }
export function clearReleasedNote() { if (releasedByModel) { releasedByModel = false; notify() } }

/**
 * Parses what the user typed in a "token to track" box. Text is encoded as it is, leading spaces included
 * (" Tokyo" and "Tokyo" are different tokens); "#123" or "id:123" picks a token by its id.
 * Returns the token id, or an error key: 'empty', 'many' (the text is more than one token, with the count) or 'range'.
 */
export function parseTrack(input: string, nVocab: number): { id: number } | { error: 'empty' | 'range' } | { error: 'many'; n: number } {
  if (input === '') return { error: 'empty' }
  const m = /^\s*(?:#|id:\s*)(\d+)\s*$/i.exec(input)
  if (m) {
    const id = Number(m[1])
    return id >= 0 && id < nVocab ? { id } : { error: 'range' }
  }
  const ids = encode(input)
  if (ids.length === 0) return { error: 'empty' }
  if (ids.length > 1) return { error: 'many', n: ids.length }
  return { id: ids[0] }
}

/** Rank of token `id` over a whole distribution: 1 + the number of tokens with a higher probability (as in CR005). */
export function rankIn(p: ArrayLike<number>, id: number): number {
  const x = p[id]
  let n = 1
  for (let i = 0; i < p.length; i++) if (p[i] > x) n++
  return n
}

/** A probability for the tracking views: below 0.01% it shows "<0.01%" (the rank next to it tells how far down it is). */
export function pctTrack(p: number): string {
  if (!(p >= 0.0001)) return p > 0 ? '<0.01%' : '0%'
  return (p >= 0.995 ? (p * 100).toFixed(0) : p >= 0.1 ? (p * 100).toFixed(1) : (p * 100).toFixed(2)) + '%'
}
