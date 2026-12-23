// Machine monitor: one reading per second, the last 60 kept. Whole-machine CPU, memory and GPU come from the local
// server (GET /__perf, see server/perf.ts). Without it (a hosted copy such as GitHub Pages) only what the browser
// can tell is shown: the CPU pressure level (Chrome and Edge), a rounded memory size, the JS heap, and the times
// the page was frozen by long tasks.
import { useSyncExternalStore } from 'react'
import { heapMB } from '../log'

export const HISTORY = 60

export interface GpuAdapter { name: string; util: number; memUsed: number; memTotal: number }

/** One reading. Fields are missing when nothing could be read. */
export interface Sample {
  t: number
  /** whole machine, % */
  cpu?: number
  cores?: number[]
  memUsed?: number
  memTotal?: number
  /** busiest GPU (the one with the most video memory in use) */
  gpu?: GpuAdapter
  /** JS heap in use, bytes (Chrome and Edge) */
  heap?: number
  /** the browser's CPU pressure level, when the local server is not there */
  pressure?: Pressure
  /** ms the page was frozen by long tasks during the last second */
  frozenMs: number
}

export type Pressure = 'nominal' | 'fair' | 'serious' | 'critical'

export type ServerState = 'checking' | 'yes' | 'no'

interface State {
  samples: Sample[]
  server: ServerState
  cpuModel: string
  platform: string
  /** why there is no GPU reading ('' while it starts or when there is one) */
  gpuReason: string
  /** the browser reports long tasks (Chrome and Edge) */
  longTasks: boolean
}

let state: State = { samples: [], server: 'checking', cpuModel: '', platform: '', gpuReason: '', longTasks: false }
const listeners = new Set<() => void>()
let timer: ReturnType<typeof setTimeout> | null = null
let frozen = 0
let pressure: Pressure | undefined

function set(s: Partial<State>) {
  state = { ...state, ...s }
  listeners.forEach(l => l())
}

interface Reply {
  platform: string
  cpu: { model: string; total: number; cores: number[] }
  mem: { total: number; used: number }
  gpu: { source: string; adapters: GpuAdapter[] } | { source: 'none'; reason: string }
}

async function readServer(): Promise<Reply | null> {
  try {
    const r = await fetch('__perf', { cache: 'no-store' })
    // a hosted copy answers with its index.html (or 404)
    if (!r.ok || !(r.headers.get('content-type') ?? '').includes('json')) return null
    return await r.json() as Reply
  } catch { return null }
}

/** The adapter to show: the one with the most video memory in use (the card doing the work on a laptop with two). */
export function mainAdapter(list: GpuAdapter[]): GpuAdapter | undefined {
  return [...list].sort((a, b) => b.memUsed - a.memUsed || b.util - a.util)[0]
}

async function tick() {
  timer = null
  const s: Sample = { t: Date.now(), frozenMs: frozen }
  frozen = 0
  const h = heapMB()
  if (h) s.heap = h.usedMB * 1048576
  if (state.server !== 'no') {
    const r = await readServer()
    if (r) {
      s.cpu = r.cpu.total
      s.cores = r.cpu.cores
      s.memUsed = r.mem.used
      s.memTotal = r.mem.total
      if ('adapters' in r.gpu) s.gpu = mainAdapter(r.gpu.adapters)
      const gpuReason = r.gpu.source === 'none' && 'reason' in r.gpu && r.gpu.reason !== 'starting' ? r.gpu.reason : ''
      if (state.server !== 'yes' || state.cpuModel !== r.cpu.model || state.gpuReason !== gpuReason) set({ server: 'yes', cpuModel: r.cpu.model, platform: r.platform, gpuReason })
    } else if (state.server === 'checking') {
      set({ server: 'no' })
      startPressure()
    }
  }
  if (state.server === 'no') {
    s.pressure = pressure
    const dm = (navigator as Navigator & { deviceMemory?: number }).deviceMemory
    if (dm) s.memTotal = dm * 1073741824
  }
  set({ samples: [...state.samples.slice(-(HISTORY - 1)), s] })
  schedule()
}

function schedule() {
  if (timer || !listeners.size) return
  // a hidden tab is not read (the browser slows its timers anyway)
  timer = setTimeout(() => { if (document.hidden) { timer = null; schedule() } else void tick() }, 1000)
}

let observing = false
function observeLongTasks() {
  if (observing || typeof PerformanceObserver === 'undefined') return
  observing = true
  if (!PerformanceObserver.supportedEntryTypes?.includes('longtask')) return
  new PerformanceObserver(list => { for (const e of list.getEntries()) frozen += e.duration }).observe({ type: 'longtask', buffered: false })
  set({ longTasks: true })
}

function startPressure() {
  const PO = (globalThis as unknown as { PressureObserver?: new (cb: (r: { state: Pressure }[]) => void) => { observe(src: string, o?: object): Promise<void> } }).PressureObserver
  if (!PO) return
  try {
    new PO(records => { const last = records[records.length - 1]; if (last) pressure = last.state }).observe('cpu', { sampleInterval: 1000 }).catch(() => {})
  } catch { /* not allowed here */ }
}

function subscribe(fn: () => void) {
  listeners.add(fn)
  observeLongTasks()
  if (!state.samples.length && !timer) void tick()
  else schedule()
  return () => { listeners.delete(fn) }
}

const get = () => state

/** The readings so far; the component re-renders every second. Reading starts with the first user. */
export function usePerf(): State {
  return useSyncExternalStore(subscribe, get, get)
}

/** "1.4 GB", "512 MB" */
export function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1073741824).toFixed(1)} GB`
  if (b >= 1e6) return `${Math.round(b / 1048576)} MB`
  return `${Math.max(0, Math.round(b / 1024))} KB`
}

/** "11.2/32" in GB, for the top bar */
export function fmtGB(b: number, digits = 1): string {
  return (b / 1073741824).toFixed(digits)
}
