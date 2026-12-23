// Application log: kept in memory (Logs page), printed to the console, and — while running with
// `npm start` or `npm run dev` — sent to the local server, which appends it to logs/app-YYYY-MM-DD.log.

export type Level = 'debug' | 'info' | 'warn' | 'error'
export interface LogEntry { time: string; level: Level; cat: string; msg: string; data?: unknown }

const ORDER: Record<Level, number> = { debug: 0, info: 1, warn: 2, error: 3 }
const MAX = 5000
const entries: LogEntry[] = []
let pending: LogEntry[] = []
const listeners = new Set<() => void>()
let version = 0
const hasWindow = typeof window !== 'undefined'
const isTest = !hasWindow

function readLevel(): Level {
  try { const v = localStorage.getItem('lsd.logLevel'); if (v && v in ORDER) return v as Level } catch { /* no storage */ }
  return 'info'
}
let minLevel: Level = hasWindow ? readLevel() : 'warn'

/** Local time with offset, e.g. 2026-12-05T22:01:02.123+09:00 */
export function localTime(d = new Date()): string {
  const p = (n: number, w = 2) => String(n).padStart(w, '0')
  const off = -d.getTimezoneOffset()
  const sign = off >= 0 ? '+' : '-'
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}.${p(d.getMilliseconds(), 3)}${sign}${p(Math.floor(Math.abs(off) / 60))}:${p(Math.abs(off) % 60)}`
}

export function formatEntry(e: LogEntry): string {
  let data = ''
  if (e.data !== undefined) {
    try { data = ' ' + JSON.stringify(e.data) } catch { data = ' [unserialisable data]' }
  }
  return `${e.time} ${e.level.toUpperCase().padEnd(5)} [${e.cat}] ${e.msg}${data}`
}

function write(level: Level, cat: string, msg: string, data?: unknown) {
  if (ORDER[level] < ORDER[minLevel]) return
  if (data instanceof Error) data = { name: data.name, message: data.message, stack: data.stack }
  const e: LogEntry = { time: localTime(), level, cat, msg, data }
  entries.push(e)
  if (entries.length > MAX) entries.splice(0, entries.length - MAX)
  pending.push(e)
  version++
  if (!isTest || level === 'error' || level === 'warn') {
    const line = formatEntry(e)
    if (level === 'error') console.error(line)
    else if (level === 'warn') console.warn(line)
    else if (level === 'info') console.info(line)
    else console.debug(line)
  }
  for (const l of listeners) l()
}

export const log = {
  debug: (cat: string, msg: string, data?: unknown) => write('debug', cat, msg, data),
  info: (cat: string, msg: string, data?: unknown) => write('info', cat, msg, data),
  warn: (cat: string, msg: string, data?: unknown) => write('warn', cat, msg, data),
  error: (cat: string, msg: string, data?: unknown) => write('error', cat, msg, data),
}

export const logStore = {
  entries: () => entries,
  subscribe: (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } },
  version: () => version,
  level: () => minLevel,
  setLevel(l: Level) {
    minLevel = l
    try { localStorage.setItem('lsd.logLevel', l) } catch { /* ignore */ }
    write('info', 'log', `Log level set to ${l}`)
  },
  clear() { entries.length = 0; version++; for (const l of listeners) l() },
  text: () => entries.map(formatEntry).join('\n'),
}

// ---- send to the dev server (logs/app-YYYY-MM-DD.log) ----
// only the local server (npm start or npm run dev on this PC) has /__log; a hosted copy such as GitHub Pages keeps logs in the tab
let serverOk = typeof location !== 'undefined' && /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname)
async function flush() {
  if (!pending.length || !serverOk) { pending = []; return }
  const batch = pending
  pending = []
  try {
    const res = await fetch('/__log', { method: 'POST', headers: { 'content-type': 'text/plain' }, body: batch.map(formatEntry).join('\n') + '\n' })
    if (!res.ok) serverOk = false // e.g. a production build without the dev server
  } catch { serverOk = false }
}

/** JavaScript heap use in MB (Chrome/Edge only), or undefined */
export function heapMB(): { usedMB: number; totalMB: number; limitMB: number } | undefined {
  const m = (globalThis.performance as Performance & { memory?: { usedJSHeapSize: number; totalJSHeapSize: number; jsHeapSizeLimit: number } })?.memory
  if (!m) return undefined
  const mb = (b: number) => Math.round(b / 1048576)
  return { usedMB: mb(m.usedJSHeapSize), totalMB: mb(m.totalJSHeapSize), limitMB: mb(m.jsHeapSizeLimit) }
}

let lastMem = { used: 0, time: 0 }
/** Logs memory every 30 s when it changed by more than 5 %, and at least every 5 minutes. */
function logMemory() {
  const m = heapMB()
  if (!m) return
  const now = Date.now()
  const changed = Math.abs(m.usedMB - lastMem.used) > lastMem.used * 0.05
  if (!changed && now - lastMem.time < 300_000) return
  lastMem = { used: m.usedMB, time: now }
  const level: Level = m.usedMB > m.limitMB * 0.8 ? 'warn' : 'info'
  write(level, 'memory', `JS heap ${m.usedMB} MB used of ${m.limitMB} MB limit`, m)
}

export function startLogging() {
  if (!hasWindow) return
  setInterval(flush, 2000)
  setInterval(logMemory, 30_000)
  setTimeout(logMemory, 5000)
  window.addEventListener('pagehide', () => {
    if (pending.length && serverOk) navigator.sendBeacon('/__log', pending.map(formatEntry).join('\n') + '\n')
    pending = []
  })
  window.addEventListener('error', e => log.error('window', e.message || 'Uncaught error', e.error ?? { file: e.filename, line: e.lineno }))
  window.addEventListener('unhandledrejection', e => log.error('window', 'Unhandled promise rejection', e.reason))
  const nav = navigator as Navigator & { deviceMemory?: number; gpu?: unknown }
  log.info('app', 'Started', {
    url: location.href,
    userAgent: navigator.userAgent,
    cpuThreads: navigator.hardwareConcurrency,
    deviceMemoryGB: nav.deviceMemory,
    webgpu: !!nav.gpu,
    screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
    logLevel: minLevel,
    memory: heapMB(),
  })
}
