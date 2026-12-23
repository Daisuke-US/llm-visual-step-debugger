// Runs the same forward pass on the CPU and on the GPU and compares every op's result (Settings page and tests).

import type { Weights } from '../weights'
import { mulberry32, type OpKind, type Step } from '../model'
import { createModel } from '../session'
import { createGpuRun, gpuWeightsFor } from './runtime'

export interface OpDiff {
  kind: OpKind
  /** block with the largest difference for this kind of op (-1 outside blocks) */
  layer: number
  /** largest difference relative to the largest CPU value (at least 1) */
  diff: number
}

export interface GpuCheck {
  tokens: number
  ops: OpDiff[]
  worst: OpDiff
  cpuMs: number
  gpuMs: number
  cpuToken: number
  gpuToken: number
}

/** Differences up to this are rounding (the GPU adds numbers in another order); more means wrong results. */
export const GPU_TOLERANCE = 1e-3

function relDiff(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) return Infinity
  let m = 0, scale = 1
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i]
    if (x === y) continue // also equal infinities (masked attention scores)
    if (!Number.isFinite(x) || !Number.isFinite(y)) return Infinity
    m = Math.max(m, Math.abs(x - y))
    scale = Math.max(scale, Math.abs(x))
  }
  return m / scale
}

function runAll(gen: Generator<Step, number>): { steps: Step[]; token: number } {
  const steps: Step[] = []
  let r = gen.next()
  while (!r.done) { steps.push(r.value); r = gen.next() }
  return { steps, token: r.value }
}

/** Greedy pass over `tokens` on both devices. */
export async function compareCpuGpu(weights: Weights, tokens: number[]): Promise<GpuCheck> {
  const greedy = { temperature: 0, topK: 0, topP: 1 }
  const cpuModel = createModel(weights)
  let t0 = performance.now()
  const cpu = runAll(cpuModel.forward(tokens, 0, greedy, mulberry32(1)))
  const cpuMs = performance.now() - t0

  const gpuModel = createModel(weights)
  const run = createGpuRun(await gpuWeightsFor(weights))
  try {
    t0 = performance.now()
    gpuModel.gpuPass = await run.pass(gpuModel.embedRows(tokens), 0, tokens.length, gpuModel.ablation)
    const gpuMs = performance.now() - t0
    const gpu = runAll(gpuModel.forward(tokens, 0, greedy, mulberry32(1)))

    const byKind = new Map<OpKind, OpDiff>()
    cpu.steps.forEach((s, i) => {
      if (s.kind === 'probs' || s.kind === 'sample') return // sampling runs on the CPU in both
      const diff = relDiff(s.data, gpu.steps[i].data)
      const had = byKind.get(s.kind)
      if (!had || diff > had.diff) byKind.set(s.kind, { kind: s.kind, layer: s.layer, diff })
    })
    const ops = [...byKind.values()]
    const worst = ops.reduce((a, b) => (b.diff > a.diff ? b : a))
    return { tokens: tokens.length, ops, worst, cpuMs, gpuMs, cpuToken: cpu.token, gpuToken: gpu.token }
  } finally {
    run.dispose()
  }
}
