// Keeps the weights of one model on the GPU at a time and hands them to the runs that use the GPU.

import type { Weights } from '../weights'
import { gpuDevice, deviceStore } from './device'
import { GpuWeights, type GpuRun } from './run'
import { Gpt2GpuRun } from './gpt2'
import { LlamaGpuRun } from './llama'
import { log } from '../../log'
import { gpuMemory } from './memory'

/** Architectures that can run on the GPU (all the app loads: GPT-2 and Llama-style models such as SmolLM2). */
export const gpuSupports = (w: Weights) => w.config.arch === 'gpt2' || w.config.arch === 'llama'

/** A new run (its own KV cache) on weights already on the GPU. */
export function createGpuRun(gw: GpuWeights): GpuRun {
  return gw.weights.config.arch === 'llama' ? new LlamaGpuRun(gw) : new Gpt2GpuRun(gw)
}

let current: { weights: Weights; gw: Promise<GpuWeights> } | null = null

/** The weights on the GPU, uploading them first if needed (the previous model's GPU copy is released). */
export function gpuWeightsFor(w: Weights): Promise<GpuWeights> {
  if (current?.weights === w) return current.gw
  releaseGpuWeights()
  let entry: { weights: Weights; gw: Promise<GpuWeights> } | undefined
  const gw = (async () => {
    const dev = await gpuDevice()
    if (!dev) {
      const st = deviceStore.state()
      throw new Error(st.kind === 'unavailable' ? st.reason : 'No GPU')
    }
    const t0 = performance.now()
    const g = new GpuWeights(dev, w)
    await g.ready()
    if (current === entry) gpuMemory.setWeights(g.bytes)
    log.info('gpu', `Weights uploaded to the GPU: ${(g.bytes / 1e6).toFixed(0)} MB in ${Math.round(performance.now() - t0)} ms`)
    return g
  })()
  entry = { weights: w, gw }
  current = entry
  // a failed upload is not kept, so the next run tries again
  gw.catch(() => { if (current === entry) current = null })
  return gw
}

/** Frees the GPU copy of the weights (other than `keep`). */
export function releaseGpuWeights(keep?: Weights | null) {
  if (!current || current.weights === keep) return
  const old = current.gw
  current = null
  gpuMemory.setWeights(0)
  old.then(g => { g.destroy(); log.debug('gpu', 'GPU copy of the weights released') }, () => {})
}
