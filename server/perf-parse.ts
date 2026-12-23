// Pure helpers of the machine monitor (server/perf.ts): no Node APIs, so tests can run them on any machine.

/** CPU time counters of one core, as Node's os.cpus()[i].times gives them (ms since boot). */
export interface CpuTimes { user: number; nice: number; sys: number; idle: number; irq: number }

/** Busy share (0–100) of each core between two readings of os.cpus(), and of the whole CPU. */
export function cpuUsage(prev: CpuTimes[], next: CpuTimes[]): { total: number; cores: number[] } {
  let busyAll = 0, allAll = 0
  const cores = next.map((n, i) => {
    const p = prev[i]
    if (!p) return 0
    const idle = n.idle - p.idle
    const all = (n.user - p.user) + (n.nice - p.nice) + (n.sys - p.sys) + (n.irq - p.irq) + idle
    busyAll += all - idle
    allAll += all
    return all > 0 ? clampPct(100 * (all - idle) / all) : 0
  })
  return { total: allAll > 0 ? clampPct(100 * busyAll / allAll) : 0, cores }
}

const clampPct = (x: number) => Math.max(0, Math.min(100, x))

/** MemAvailable from /proc/meminfo (Linux), in bytes; null if missing. */
export function memAvailableLinux(meminfo: string): number | null {
  const m = /^MemAvailable:\s+(\d+)\s*kB/m.exec(meminfo)
  return m ? Number(m[1]) * 1024 : null
}

export interface GpuAdapter {
  name: string
  /** busiest engine type (3D, Compute, Copy, …) in %, the number Windows Task Manager shows */
  util: number
  /** dedicated video memory in use / installed, bytes (0 = unknown) */
  memUsed: number
  memTotal: number
}

/**
 * Windows GPU counters (the ones Task Manager uses), read through WMI:
 * engines: Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine, Name like
 *   "pid_1234_luid_0x00000000_0x0000C3A5_phys_0_eng_0_engtype_3D", UtilizationPercentage per process and engine;
 * memory: …_GPUAdapterMemory, Name like "luid_0x00000000_0x0000C3A5_phys_0", DedicatedUsage in bytes;
 * adapters: names and installed memory from the registry (HardwareInformation.qwMemorySize).
 * Per adapter, the use of each engine type is summed over processes and the busiest type is the adapter's use.
 * The registry does not say which LUID is which card, so names and sizes are matched by order of memory: the adapter
 * with the most dedicated memory in use gets the card with the most installed memory (a laptop's discrete GPU),
 * and so on.
 */
export function windowsGpu(
  engines: { Name: string; UtilizationPercentage: number }[],
  memory: { Name: string; DedicatedUsage: number }[],
  cards: { name: string; bytes: number }[],
): GpuAdapter[] {
  const byLuid = new Map<string, { types: Map<string, number>; memUsed: number }>()
  const get = (luid: string) => {
    let a = byLuid.get(luid)
    if (!a) byLuid.set(luid, a = { types: new Map(), memUsed: 0 })
    return a
  }
  for (const e of engines) {
    const m = /luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+.*engtype_(.+)$/i.exec(e.Name)
    if (!m) continue
    const a = get(m[1].toLowerCase())
    // "Compute_0" and "Compute_1" are separate engines, each with its own use: they are kept apart
    a.types.set(m[2], (a.types.get(m[2]) ?? 0) + (Number(e.UtilizationPercentage) || 0))
  }
  for (const r of memory) {
    const m = /luid_(0x[0-9a-f]+_0x[0-9a-f]+)/i.exec(r.Name)
    if (!m) continue
    get(m[1].toLowerCase()).memUsed += Number(r.DedicatedUsage) || 0
  }
  const list = [...byLuid.values()]
    .map(a => ({ util: clampPct(Math.max(0, ...a.types.values())), memUsed: a.memUsed, seen: a.types.size > 0 }))
    .filter(a => a.seen || a.memUsed > 0)
    .sort((x, y) => y.memUsed - x.memUsed)
  const named = cards.filter(c => c.name).sort((x, y) => y.bytes - x.bytes)
  return list.map((a, i) => ({ name: named[i]?.name ?? '', util: a.util, memUsed: a.memUsed, memTotal: named[i]?.bytes ?? 0 }))
}

/** Lines of `nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits` (MiB). */
export function nvidiaSmi(text: string): GpuAdapter[] {
  const out: GpuAdapter[] = []
  for (const line of text.split(/\r?\n/)) {
    const f = line.split(',').map(s => s.trim())
    if (f.length < 4 || !f[0]) continue
    const n = (s: string) => (Number.isFinite(Number(s)) ? Number(s) : 0)
    out.push({ name: f[0], util: clampPct(n(f[1])), memUsed: n(f[2]) * 1048576, memTotal: n(f[3]) * 1048576 })
  }
  return out
}
