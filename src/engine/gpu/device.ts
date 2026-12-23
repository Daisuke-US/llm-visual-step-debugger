// The compute device the user picked (CPU or GPU through WebGPU), the GPU found by the browser, and the one GPU
// device the app shares. The choice is kept in localStorage ('lsd.device'); CPU is the default because its results
// are the ones checked against PyTorch in CI.

import { log } from '../../log'
import { trackGpuMemory } from './memory'

export type DeviceChoice = 'cpu' | 'gpu'

export interface GpuInfo {
  vendor: string
  architecture: string
  description: string
}

export type GpuState =
  | { kind: 'unchecked' }
  | { kind: 'checking' }
  | { kind: 'ready'; info: GpuInfo }
  /** no WebGPU in this browser, no adapter, or the device could not be created */
  | { kind: 'unavailable'; reason: string }

const KEY = 'lsd.device'

function savedChoice(): DeviceChoice {
  try { return localStorage.getItem(KEY) === 'gpu' ? 'gpu' : 'cpu' } catch { return 'cpu' }
}

let choice: DeviceChoice = typeof localStorage === 'undefined' ? 'cpu' : savedChoice()
let state: GpuState = { kind: 'unchecked' }
/** the last error of a GPU run in this tab (cleared when the user picks GPU again) */
let runError = ''
let device: Promise<GPUDevice | null> | null = null
const listeners = new Set<() => void>()
let version = 0

function changed() {
  version++
  listeners.forEach(l => l())
}

/** Readable name of an adapter, e.g. "nvidia · ampere". */
export function gpuName(info: GpuInfo): string {
  const parts = [info.vendor, info.architecture].filter(Boolean)
  return info.description || parts.join(' · ') || 'GPU'
}

/**
 * The shared GPU device, created on first use. Asks for the largest buffers the adapter allows: GPT-2's token
 * embedding alone is 154 MB, more than WebGPU's default per-buffer limit of 128 MB.
 */
export function gpuDevice(): Promise<GPUDevice | null> {
  if (device) return device
  device = (async () => {
    state = { kind: 'checking' }
    changed()
    try {
      if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU is not available in this browser')
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (!adapter) throw new Error('The browser found no GPU it can use for WebGPU')
      const a = adapter.info
      const info: GpuInfo = { vendor: a?.vendor ?? '', architecture: a?.architecture ?? '', description: a?.description ?? '' }
      const dev = await adapter.requestDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
          maxBufferSize: adapter.limits.maxBufferSize,
          maxStorageBuffersPerShaderStage: Math.min(8, adapter.limits.maxStorageBuffersPerShaderStage),
        },
      })
      trackGpuMemory(dev)
      dev.lost.then(l => {
        log.error('gpu', `GPU device lost: ${l.message || l.reason}`)
        device = null
        state = { kind: 'unavailable', reason: `GPU device lost: ${l.message || l.reason}` }
        changed()
      })
      dev.addEventListener('uncapturederror', e => log.error('gpu', `WebGPU error: ${(e as GPUUncapturedErrorEvent).error.message}`))
      state = { kind: 'ready', info }
      log.info('gpu', `GPU ready: ${gpuName(info)}`, { ...info, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize })
      changed()
      return dev
    } catch (e) {
      const reason = e instanceof Error ? e.message : String(e)
      log.warn('gpu', `GPU not available: ${reason}`)
      state = { kind: 'unavailable', reason }
      changed()
      return null
    }
  })()
  return device
}

export const deviceStore = {
  choice: () => choice,
  state: () => state,
  runError: () => runError,
  setChoice(c: DeviceChoice) {
    if (c === choice) return
    choice = c
    try { localStorage.setItem(KEY, c) } catch { /* no storage */ }
    log.info('gpu', `Compute device set to ${c === 'gpu' ? 'GPU (WebGPU)' : 'CPU (JavaScript)'}`)
    if (c === 'gpu') { runError = ''; gpuDevice() }
    changed()
  },
  /** A GPU run failed: the run went on with the CPU. */
  reportRunError(msg: string) {
    runError = msg
    changed()
  },
  subscribe(l: () => void) { listeners.add(l); return () => { listeners.delete(l) } },
  version: () => version,
}
