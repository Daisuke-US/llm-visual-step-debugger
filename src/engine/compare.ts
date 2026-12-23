// Comparison of the unmodified model with a run that has parts switched off (Experiment page).
//
// 1. Free generation: both models generate from the same prompt with the same settings and seed.
// 2. Same text: the ablated model reads the text the unmodified model wrote, in one pass, and at every position we
//    compare the probability each model gives to the unmodified model's token, and the KL divergence of the two
//    distributions. This measures the effect at each position even after the free texts differ.
//
// Both models share the weights; only the per-run caches are new. The work is split into slices so the page stays
// responsive, and can be cancelled.

import { mulberry32, softmaxInPlace, topIndices, unembed, type Step, type Steer } from './model'
import { createModel, type Baseline, type GenSettings } from './session'
import { stopIds, decodeToken } from './tokenizer'
import type { Weights } from './weights'
import { Ablation } from './ablation'

export interface Control {
  cancelled: boolean
  onProgress?: (phase: string, done: number, total: number) => void
}

export class Cancelled extends Error { constructor() { super('Cancelled') } }

/** A generated text and, for each token, the full distribution at temperature 1. */
export interface RunOut extends Baseline {
  finishReason: string
  ms: number
}

export interface PosScore {
  /** the unmodified model's token at this position */
  target: number
  /** its probability in the unmodified model and in the ablated model (temperature 1) */
  pBase: number
  pAbl: number
  /** KL(unmodified ‖ ablated) of the full distributions, in nats */
  kl: number
  /** rank of the target over the whole vocabulary in each run (1 + number of tokens with a higher probability) */
  rankBase?: number
  rankAbl?: number
  baseTop: TopEntry[]
  ablTop: TopEntry[]
}

/** One of the top 5 tokens of a run, with the same token's probability and rank in the other run. */
export interface TopEntry {
  id: number
  p: number
  /** missing in results made before these were recorded */
  otherP?: number
  otherRank?: number
}

export interface CompareResult {
  prompt: number[]
  settings: GenSettings
  ablation: Ablation
  base: RunOut
  abl: RunOut
  /** one entry per token of the unmodified model's text */
  scores: PosScore[]
  /** first generated token where the two free texts differ, or -1 */
  divergeAt: number
  ms: number
}

const SLICE_MS = 30
const tick = () => new Promise(r => setTimeout(r, 0))

/** Run a forward pass to its end, yielding to the browser every few milliseconds. */
export async function drive<T>(gen: Generator<Step, T>, ctl: Control): Promise<T> {
  let t = performance.now()
  for (;;) {
    const r = gen.next()
    if (r.done) return r.value
    if (performance.now() - t > SLICE_MS) {
      await tick()
      if (ctl.cancelled) throw new Cancelled()
      t = performance.now()
    }
  }
}

/** Generate up to settings.maxNewTokens tokens; stops at a stop token or the context limit. `steer` adds a steering vector. */
export async function generate(weights: Weights, prompt: number[], settings: GenSettings, ablation: Ablation, ctl: Control, phase = 'Generating', steer: Steer | null = null): Promise<RunOut> {
  const t0 = performance.now()
  const model = createModel(weights, ablation, steer)
  const rng = mulberry32(settings.seed)
  const stops = stopIds()
  const ids: number[] = [], probs: Float32Array[] = []
  let finishReason = `Reached the ${settings.maxNewTokens}-token limit`
  while (ids.length < settings.maxNewTokens) {
    const feed = ids.length === 0 ? prompt : [ids[ids.length - 1]]
    if (model.T + feed.length > model.cfg.nCtx) { finishReason = 'Context limit reached'; break }
    ctl.onProgress?.(phase, ids.length, settings.maxNewTokens)
    const id = await drive(model.forward(feed, ids.length, settings, rng), ctl)
    const p = Float32Array.from(model.lastLogits!)
    softmaxInPlace(p)
    ids.push(id)
    probs.push(p)
    if (stops.includes(id)) { finishReason = `Stop token ${decodeToken(id)}`; break }
  }
  return { ids, probs, finishReason, ms: performance.now() - t0 }
}

/**
 * Feed `prompt + text` (all but the last token of text) to a model in one pass and return, for each token of `text`,
 * the model's distribution over that position (temperature 1).
 */
export async function readText(weights: Weights, prompt: number[], text: number[], ablation: Ablation, ctl: Control, steer: Steer | null = null): Promise<Float32Array[]> {
  if (!text.length) return []
  const model = createModel(weights, ablation, steer)
  const all = [...prompt, ...text.slice(0, -1)]
  if (all.length > model.cfg.nCtx) throw new Error(`Context limit (${model.cfg.nCtx} tokens) reached`)
  await drive(model.forward(all, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)
  const { nEmbd: d, nVocab, nLayer } = model.cfg
  const x = model.residualRows(nLayer)
  const h = new Float32Array(d)
  const out: Float32Array[] = []
  for (let i = 0; i < text.length; i++) {
    model.finalNorm(x.row(prompt.length - 1 + i), 1, h)
    const p = new Float32Array(nVocab)
    unembed(h, model.outputMatrix(), nVocab, d, p)
    softmaxInPlace(p)
    out.push(p)
    if (i % 4 === 3) { await tick(); if (ctl.cancelled) throw new Cancelled() }
  }
  return out
}

/** KL(p ‖ q) in nats; q is floored so a token the ablated model rules out does not give infinity. */
export function kl(p: Float32Array, q: Float32Array): number {
  let s = 0
  for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12))
  return Math.max(0, s)
}

/** Rank of token `id` in distribution p over the whole vocabulary: 1 + the number of tokens with a higher probability (ties share a rank). */
export function rankOf(p: Float32Array, id: number): number {
  const x = p[id]
  let n = 1
  for (let i = 0; i < p.length; i++) if (p[i] > x) n++
  return n
}

/** Top k of `p`, each with its probability and rank in `other`. */
const top = (p: Float32Array, other: Float32Array, k = 5): TopEntry[] =>
  topIndices(p, k).map(id => ({ id, p: p[id], otherP: other[id], otherRank: rankOf(other, id) }))

export function scorePositions(base: RunOut, ablRead: Float32Array[]): PosScore[] {
  return base.ids.map((target, i) => {
    const pb = base.probs[i], pa = ablRead[i]
    return {
      target, pBase: pb[target], pAbl: pa[target], kl: kl(pb, pa), rankBase: rankOf(pb, target), rankAbl: rankOf(pa, target),
      baseTop: top(pb, pa), ablTop: top(pa, pb),
    }
  })
}

export function firstDifference(a: number[], b: number[]): number {
  const n = Math.max(a.length, b.length)
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i
  return -1
}

/** The whole comparison: unmodified run, ablated run, then the ablated model reading the unmodified text. */
export async function compare(weights: Weights, prompt: number[], settings: GenSettings, ablation: Ablation, ctl: Control, base?: RunOut): Promise<CompareResult> {
  const t0 = performance.now()
  base ??= await generate(weights, prompt, settings, Ablation.none, ctl, 'Unmodified model')
  const abl = await generate(weights, prompt, settings, ablation, ctl, 'Model with parts switched off')
  ctl.onProgress?.('Reading the unmodified text with parts switched off', 0, 1)
  const read = await readText(weights, prompt, base.ids, ablation, ctl)
  return { prompt, settings, ablation, base, abl, scores: scorePositions(base, read), divergeAt: firstDifference(base.ids, abl.ids), ms: performance.now() - t0 }
}
