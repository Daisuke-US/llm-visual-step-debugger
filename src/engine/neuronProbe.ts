// Experiments on the neurons pinned in the 3D Neural net view.
//
// 1. Ablation: hold the pinned MLP neurons at 0, or at their mean over the text, at every position, and compare the
//    next-token probabilities with those of the same model without the change.
// 2. Prompt comparison: read a second prompt and compare the pinned neurons' values on both texts.
//
// Both use fresh models on the CPU that share the weights with the run (only their caches are new), with the run's own
// ablation and steering, so the numbers match what the debugger shows. The passes are cut into slices so the page
// stays responsive, and can be cancelled.

import { mulberry32, softmaxInPlace, topIndices, type LanguageModel, type NeuronValue, type Steer, type Step } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { Ablation } from './ablation'
import { kl, Cancelled, type Control } from './compare'

export interface NeuronRef { layer: number; neuron: number }
export type AblateMode = 'zero' | 'mean'

const SLICE_MS = 30
const tick = () => new Promise(r => setTimeout(r, 0))

async function drive<T>(gen: Generator<Step, T>, ctl: Control): Promise<T> {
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

/** Read `tokens` in one pass with a fresh model and return it (its caches hold every activation). */
async function readAll(weights: Weights, tokens: number[], ablation: Ablation, steer: Steer | null, patch: Map<number, NeuronValue[]> | null, ctl: Control): Promise<LanguageModel> {
  const model = createModel(weights, ablation, steer)
  model.neuronPatch = patch
  if (!tokens.length) throw new Error('No tokens to read')
  if (tokens.length > model.cfg.nCtx) throw new Error(`Context limit (${model.cfg.nCtx} tokens) reached`)
  await drive(model.forward(tokens, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)
  return model
}

/** The next-token distribution (temperature 1) after the last token the model read. */
function nextProbs(model: LanguageModel): Float32Array {
  const p = Float32Array.from(model.lastLogits!)
  softmaxInPlace(p)
  return p
}

/** Values of each neuron at every position of the text the model read. */
function valuesOf(model: LanguageModel, pins: readonly NeuronRef[]): Float32Array[] {
  const T = model.T
  return pins.map(({ layer, neuron }) => {
    const acts = model.mlpActs(layer), C = acts.cols
    const out = new Float32Array(T)
    for (let i = 0; i < T; i++) out[i] = acts.data[i * C + neuron]
    return out
  })
}

const mean = (a: Float32Array) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0)

export interface ProbRow { id: number; pBase: number; pAbl: number }

export interface AblateResult {
  mode: AblateMode
  pins: NeuronRef[]
  /** the value each pin was held at (0, or its mean over the text) and its value at the last position before */
  held: number[]
  lastBefore: number[]
  /** the tokens read (the last one is the one whose next token is predicted) */
  tokens: number[]
  /** the top tokens of either model, by the unmodified model's probability, then the changed one's */
  rows: ProbRow[]
  /** top token of each model */
  topBase: number
  topAbl: number
  /** KL(unmodified ‖ changed) of the two next-token distributions, in nats */
  kl: number
  ms: number
}

/**
 * Hold the pinned neurons at 0 or at their mean over `tokens` (every position) and compare the next-token
 * probabilities after the last token with the unmodified model's.
 */
export async function ablateNeurons(weights: Weights, tokens: number[], pins: readonly NeuronRef[], mode: AblateMode, ablation: Ablation, steer: Steer | null, ctl: Control, k = 8): Promise<AblateResult> {
  const t0 = performance.now()
  ctl.onProgress?.('base', 0, 2)
  const base = await readAll(weights, tokens, ablation, steer, null, ctl)
  const vals = valuesOf(base, pins)
  const held = vals.map(v => (mode === 'zero' ? 0 : mean(v)))
  const patch = new Map<number, NeuronValue[]>()
  pins.forEach((p, i) => { const l = patch.get(p.layer) ?? []; l.push({ neuron: p.neuron, value: held[i] }); patch.set(p.layer, l) })
  ctl.onProgress?.('ablated', 1, 2)
  const pb = nextProbs(base)
  const abl = await readAll(weights, tokens, ablation, steer, patch, ctl)
  const pa = nextProbs(abl)
  const ids = [...new Set([...topIndices(pb, k), ...topIndices(pa, k)])]
  const rows = ids.map(id => ({ id, pBase: pb[id], pAbl: pa[id] })).sort((a, b) => b.pBase - a.pBase || b.pAbl - a.pAbl)
  return {
    mode, pins: [...pins], held, lastBefore: vals.map(v => v[v.length - 1]), tokens: [...tokens], rows,
    topBase: topIndices(pb, 1)[0], topAbl: topIndices(pa, 1)[0], kl: kl(pb, pa), ms: performance.now() - t0,
  }
}

export interface PromptValues {
  tokens: number[]
  /** for each pin, its value at every position */
  values: Float32Array[]
}

export interface CompareNeuronsResult {
  pins: NeuronRef[]
  a: PromptValues
  b: PromptValues
  ms: number
}

/** Read both texts and return the pinned neurons' values at every position of each. */
export async function compareNeurons(weights: Weights, a: number[], b: number[], pins: readonly NeuronRef[], ablation: Ablation, steer: Steer | null, ctl: Control): Promise<CompareNeuronsResult> {
  const t0 = performance.now()
  ctl.onProgress?.('a', 0, 2)
  const ma = await readAll(weights, a, ablation, steer, null, ctl)
  const va = valuesOf(ma, pins)
  ctl.onProgress?.('b', 1, 2)
  const mb = await readAll(weights, b, ablation, steer, null, ctl)
  return { pins: [...pins], a: { tokens: [...a], values: va }, b: { tokens: [...b], values: valuesOf(mb, pins) }, ms: performance.now() - t0 }
}

/** Summary of one pin on one text: value at the last token, mean, and the largest |value| with its position. */
export function pinStats(v: Float32Array): { last: number; mean: number; peak: number; peakAt: number } {
  let peakAt = 0
  for (let i = 1; i < v.length; i++) if (Math.abs(v[i]) > Math.abs(v[peakAt])) peakAt = i
  return { last: v[v.length - 1] ?? 0, mean: mean(v), peak: v[peakAt] ?? 0, peakAt }
}
