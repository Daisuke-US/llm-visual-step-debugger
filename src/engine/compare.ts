// Comparison of the unmodified model with a run that has parts switched off (Experiment page).
//
// 1. Free generation: both models generate from the same prompt with the same settings and seed.
// 2. Same text: the ablated model reads the text the unmodified model wrote, in one pass, and at every position we
//    compare the probability each model gives to the unmodified model's token, and the KL divergence of the two
//    distributions. This measures the effect at each position even after the free texts differ.
//
// Both models share the weights; only the per-run caches are new. The work is split into slices so the page stays
// responsive, and can be cancelled. When the job's Control asks for the GPU, every forward pass of generate() and
// readText() is computed on the GPU first (like a Debugger run on the GPU); after a GPU error the job goes on with
// the CPU.

import { mulberry32, softmaxInPlace, topIndices, unembed, type LanguageModel, type Step, type Steer } from './model'
import { createModel, type Baseline, type GenSettings } from './session'
import { stopIds, decodeToken } from './tokenizer'
import type { Weights } from './weights'
import { Ablation } from './ablation'
import { createGpuRun, gpuSupports, gpuWeightsFor } from './gpu/runtime'
import type { GpuRun } from './gpu/run'
import { deviceStore } from './gpu/device'
import { log } from '../log'

export interface Control {
  cancelled: boolean
  onProgress?: (phase: string, done: number, total: number) => void
  /** set when the user picked the GPU: generate() and readText() then compute their passes on the GPU */
  gpu?: GpuUse
}

/** GPU use of one job: passes computed on the GPU, and the error that sent the rest of the job to the CPU ('' if none). */
export interface GpuUse {
  passes: number
  error: string
}

/** Where a job's passes were computed: 'gpu', 'cpu', or 'fallback' (the GPU was picked but failed, so the CPU finished it). */
export type JobDevice = 'gpu' | 'cpu' | 'fallback'

export const jobDevice = (ctl: Control): JobDevice => (!ctl.gpu ? 'cpu' : ctl.gpu.error ? 'fallback' : ctl.gpu.passes > 0 ? 'gpu' : 'cpu')

/**
 * Computes the next pass of `model` (tokens `feed` at its positions T, T+1, …) on the GPU and leaves the results for
 * its forward(), when the job uses the GPU. `slot` holds this model's GPU run (its own KV cache). On an error the
 * job goes on with the CPU.
 */
async function gpuPass(model: LanguageModel, feed: number[], ablation: Ablation, steer: Steer | null, ctl: Control, slot: { run: GpuRun | null }) {
  const g = ctl.gpu
  if (!g || g.error || !gpuSupports(model.w)) return
  try {
    slot.run ??= createGpuRun(await gpuWeightsFor(model.w))
    model.gpuPass = await slot.run.pass(model.embedRows(feed), model.T, feed.length, ablation, steer)
    g.passes++
  } catch (e) {
    model.gpuPass = null
    g.error = e instanceof Error ? e.message : String(e)
    slot.run?.dispose()
    slot.run = null
    log.error('gpu', 'GPU pass failed: this Experiment job goes on with the CPU', e)
    deviceStore.reportRunError(g.error)
  }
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
  /** where the passes were computed (missing in results made before this was recorded) */
  device?: JobDevice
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
  const slot = { run: null as GpuRun | null }
  let finishReason = `Reached the ${settings.maxNewTokens}-token limit`
  try {
    while (ids.length < settings.maxNewTokens) {
      const feed = ids.length === 0 ? prompt : [ids[ids.length - 1]]
      if (model.T + feed.length > model.cfg.nCtx) { finishReason = 'Context limit reached'; break }
      ctl.onProgress?.(phase, ids.length, settings.maxNewTokens)
      await gpuPass(model, feed, ablation, steer, ctl, slot)
      if (ctl.cancelled) throw new Cancelled()
      const id = await drive(model.forward(feed, ids.length, settings, rng), ctl)
      const p = Float32Array.from(model.lastLogits!)
      softmaxInPlace(p)
      ids.push(id)
      probs.push(p)
      if (stops.includes(id)) { finishReason = `Stop token ${decodeToken(id)}`; break }
    }
  } finally {
    slot.run?.dispose()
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
  const slot = { run: null as GpuRun | null }
  try {
    await gpuPass(model, all, ablation, steer, ctl, slot)
  } finally {
    slot.run?.dispose()
  }
  if (ctl.cancelled) throw new Cancelled()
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

/** Full distributions behind a list of scores (kept out of the objects so exports and logs stay small). */
const distMap = new WeakMap<PosScore[], { base: Float32Array[]; other: Float32Array[] }>()

/** Keep the full distributions of scores made elsewhere (scorePositions does it for its own). */
export function keepDists(scores: PosScore[], base: Float32Array[], other: Float32Array[]) { distMap.set(scores, { base, other }) }

/** The unmodified run's and the changed run's full distribution at each position (temperature 1), for scores made by scorePositions. */
export function distsOf(scores: PosScore[]): { base: Float32Array[]; other: Float32Array[] } | null {
  return distMap.get(scores) ?? null
}

export function scorePositions(base: RunOut, ablRead: Float32Array[]): PosScore[] {
  const out = scoreList(base, ablRead)
  distMap.set(out, { base: base.probs, other: ablRead })
  return out
}

function scoreList(base: RunOut, ablRead: Float32Array[]): PosScore[] {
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
  return { prompt, settings, ablation, base, abl, scores: scorePositions(base, read), divergeAt: firstDifference(base.ids, abl.ids), ms: performance.now() - t0, device: jobDevice(ctl) }
}
