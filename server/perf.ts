// Local-server endpoint GET /__perf: what the machine is doing, for the monitor in the app's top bar. A browser cannot read
// the whole machine's CPU, memory or GPU use, but the local server (Node, on the same PC; npm start or npm run dev) can:
//   CPU     os.cpus() time counters, per core
//   memory  os.totalmem() / os.freemem() (Linux: MemAvailable)
//   GPU     Windows: the counters Task Manager uses (any GPU maker), read by one PowerShell process that keeps running;
//           elsewhere: nvidia-smi if there is one. Otherwise no GPU numbers.
// The helpers start with the first request and stop when the app stops asking (tab closed) for 15 s.
// A hosted copy (GitHub Pages) has no such endpoint: the app then shows what the browser alone can measure.
import type { Plugin, ViteDevServer, PreviewServer } from 'vite'

/** What the local-server plugins need from either the dev server (npm run dev) or the preview server (npm start). */
export type LocalServer = ViteDevServer | PreviewServer
import { cpus, totalmem, freemem, platform } from 'node:os'
import { readFileSync } from 'node:fs'
import { spawn, type ChildProcess } from 'node:child_process'
import { cpuUsage, memAvailableLinux, windowsGpu, nvidiaSmi, type CpuTimes, type GpuAdapter } from './perf-parse'

export interface PerfReply {
  platform: string
  cpu: { model: string; total: number; cores: number[] }
  mem: { total: number; used: number }
  gpu: { source: 'windows' | 'nvidia-smi'; adapters: GpuAdapter[] } | { source: 'none'; reason: string }
}

const IDLE_MS = 15_000

// One PowerShell loop: adapter names once (registry), then every second the GPU engine and memory counters (WMI classes
// have English names on every Windows language, unlike Get-Counter paths), as one JSON line.
const WINDOWS_SCRIPT = `
$ErrorActionPreference = 'SilentlyContinue'
$cls = 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}'
$cards = @(Get-ChildItem $cls | ForEach-Object { $p = Get-ItemProperty $_.PSPath; if ($p.DriverDesc) { @{ name = [string]$p.DriverDesc; bytes = [double]($p.'HardwareInformation.qwMemorySize') } } })
while ($true) {
  $e = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine | Select-Object Name, UtilizationPercentage)
  $m = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Select-Object Name, DedicatedUsage)
  [Console]::Out.WriteLine((@{ engines = $e; memory = $m; cards = $cards } | ConvertTo-Json -Compress -Depth 3))
  [Console]::Out.Flush()
  Start-Sleep -Milliseconds 1000
}
`

class GpuReader {
  private child: ChildProcess | null = null
  private latest: GpuAdapter[] | null = null
  private failed = ''
  readonly source: 'windows' | 'nvidia-smi' = platform() === 'win32' ? 'windows' : 'nvidia-smi'

  start() {
    if (this.child || this.failed) return
    const child = this.source === 'windows'
      ? spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', Buffer.from(WINDOWS_SCRIPT, 'utf16le').toString('base64')], { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] })
      : spawn('nvidia-smi', ['--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits', '-l', '1'], { stdio: ['ignore', 'pipe', 'ignore'] })
    this.child = child
    let buf = ''
    child.stdout?.setEncoding('utf8')
    child.stdout?.on('data', (s: string) => {
      buf += s
      if (this.source === 'nvidia-smi') {
        // one line per GPU, every second: keep the last complete block
        const lines = buf.split('\n')
        buf = lines.pop() ?? ''
        const got = nvidiaSmi(lines.join('\n'))
        if (got.length) this.latest = got
        return
      }
      let i
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim()
        buf = buf.slice(i + 1)
        if (!line) continue
        try {
          const j = JSON.parse(line) as { engines?: unknown; memory?: unknown; cards?: unknown }
          const arr = <T>(x: unknown): T[] => (Array.isArray(x) ? x : x ? [x] : []) as T[]
          this.latest = windowsGpu(arr(j.engines), arr(j.memory), arr(j.cards))
        } catch { /* a cut line: wait for the next */ }
      }
    })
    child.on('error', e => { this.failed = (e as NodeJS.ErrnoException).code === 'ENOENT' ? `${this.source === 'windows' ? 'powershell.exe' : 'nvidia-smi'} not found` : e.message })
    child.on('exit', () => {
      if (this.child !== child) return // stopped on purpose
      this.child = null
      // nvidia-smi exits at once when there is no NVIDIA driver
      if (!this.latest && !this.failed) this.failed = this.source === 'windows' ? 'GPU counters could not be read' : 'nvidia-smi found no GPU'
    })
  }

  stop() {
    const c = this.child
    this.child = null
    this.latest = null
    c?.kill()
  }

  read(): PerfReply['gpu'] {
    if (this.latest) return { source: this.source, adapters: this.latest }
    return { source: 'none', reason: this.failed || 'starting' }
  }
}

export function perfMonitor(): Plugin {
  const setup = (server: LocalServer) => {
    const gpu = new GpuReader()
    let prev: CpuTimes[] = cpus().map(c => c.times)
    let prevAt = Date.now()
    let last = { total: 0, cores: prev.map(() => 0) }
    let lastHit = 0
    const idle = setInterval(() => { if (Date.now() - lastHit > IDLE_MS) gpu.stop() }, 5000)
    server.httpServer?.once('close', () => { clearInterval(idle); gpu.stop() })

    server.middlewares.use('/__perf', (_req, res) => {
      lastHit = Date.now()
      gpu.start()
      const c = cpus()
      // a reading less than 0.3 s after the last one is too short to be meaningful: repeat the last value
      if (lastHit - prevAt >= 300) {
        const next = c.map(x => x.times)
        last = cpuUsage(prev, next)
        prev = next
        prevAt = lastHit
      }
      const total = totalmem()
      let avail = freemem()
      if (platform() === 'linux') {
        try { avail = memAvailableLinux(readFileSync('/proc/meminfo', 'utf8')) ?? avail } catch { /* keep freemem */ }
      }
      const reply: PerfReply = {
        platform: platform(),
        cpu: { model: c[0]?.model.trim() ?? '', ...last },
        mem: { total, used: total - avail },
        gpu: gpu.read(),
      }
      res.setHeader('content-type', 'application/json')
      res.setHeader('cache-control', 'no-store')
      res.end(JSON.stringify(reply))
    })
  }
  return {
    name: 'llm-step-debugger-perf',
    configureServer: setup,
    configurePreviewServer: setup,
  }
}
