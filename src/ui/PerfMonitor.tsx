// Machine monitor, on every page: PerfMeter is the small CPU / memory / GPU readout at the right of the debug bar, and PerfDrawer the
// panel it opens on the right with the graphs of the last 60 seconds and what the app itself holds in memory.
import { useEffect, useState, type ReactNode } from 'react'
import type { Session } from '../engine/session'
import type { Weights } from '../engine/weights'
import { appMemory, type AppMemory } from '../engine/memory'
import { gpuMemory } from '../engine/gpu/memory'
import { deviceStore, gpuName } from '../engine/gpu/device'
import { usePerf, fmtBytes, fmtGB, HISTORY, type Sample } from './perf'
import { useSession } from './App'
import { useT } from './i18n'

const C_CPU = '#58a6ff', C_MEM = '#3fb950', C_GPU = '#d2a8ff'
const C_W = '#d29922', C_KV = '#f778ba', C_KEPT = '#58a6ff', C_HEAP = '#6b7486'

/** Line of the last 60 readings; values 0–max. Missing readings leave a gap. */
function Spark({ values, max, color, w, h, fill }: { values: (number | undefined)[]; max: number; color: string; w: number; h: number; fill?: boolean }) {
  const step = w / (HISTORY - 1)
  const x0 = w - (values.length - 1) * step
  const segs: string[][] = [[]]
  values.forEach((v, i) => {
    if (v === undefined || !Number.isFinite(v)) { if (segs[segs.length - 1].length) segs.push([]); return }
    const y = h - 1 - (Math.min(v, max) / max) * (h - 2)
    segs[segs.length - 1].push(`${(x0 + i * step).toFixed(1)},${y.toFixed(1)}`)
  })
  return (
    <svg className="spark" width={w} height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
      {fill && <line x1={0} x2={w} y1={h / 2} y2={h / 2} className="mid" />}
      {segs.filter(s => s.length).map((s, i) => <polyline key={i} points={s.join(' ')} fill="none" stroke={color} strokeWidth={1.5} strokeLinejoin="round" />)}
    </svg>
  )
}

/** Memory the app holds, re-measured every 2 s while shown. */
function useAppMemory(w: Weights | null, session: Session | null, on: boolean): AppMemory | null {
  const [m, setM] = useState<AppMemory | null>(null)
  useEffect(() => {
    if (!on) return
    const read = () => setM(appMemory(w, session))
    read()
    const id = setInterval(read, 2000)
    return () => clearInterval(id)
  }, [w, session, on])
  return m
}

const last = (s: Sample[]) => s[s.length - 1]
const appTotal = (m: AppMemory) => m.weights + m.kv + m.kept

interface MeterProps { open: boolean; onToggle: () => void; weights: Weights | null; session: Session | null }

export function PerfMeter({ open, onToggle, weights, session }: MeterProps) {
  const t = useT().perf
  const p = usePerf()
  const s = last(p.samples)
  const noServer = p.server === 'no'
  const mem = useAppMemory(weights, session, noServer)
  const gpuApp = gpuMemory.total()
  return (
    <button className={'perfm' + (open ? ' on' : '')} title={t.meterTitle} onClick={onToggle} aria-expanded={open}>
      <span className="pm">
        <span className="pl">{t.cpu}</span>
        {noServer
          ? <b>{s?.pressure ? t.pressureLevels[s.pressure] : '–'}</b>
          : <><Spark values={p.samples.map(x => x.cpu)} max={100} color={C_CPU} w={30} h={14} /><b>{s?.cpu !== undefined ? `${Math.round(s.cpu)}%` : '–'}</b></>}
      </span>
      <span className="pm">
        <span className="pl">{noServer ? t.tab : t.mem}</span>
        <b>{noServer
          ? (mem ? fmtBytes(appTotal(mem) + (s?.heap ?? 0)) : '–')
          : s?.memUsed !== undefined && s.memTotal ? `${fmtGB(s.memUsed)}/${fmtGB(s.memTotal, 0)} GB` : '–'}</b>
      </span>
      <span className="pm">
        <span className="pl">{t.gpu}</span>
        {s?.gpu
          ? <><Spark values={p.samples.map(x => x.gpu?.util)} max={100} color={C_GPU} w={30} h={14} /><b>{Math.round(s.gpu.util)}%</b></>
          : <b>{gpuApp ? fmtBytes(gpuApp) : '–'}</b>}
      </span>
    </button>
  )
}

interface DrawerProps { onClose: () => void; weights: Weights | null; session: Session | null }

export function PerfDrawer({ onClose, weights, session }: DrawerProps) {
  const t = useT().perf
  const p = usePerf()
  useSession(session)
  const s = last(p.samples)
  const mem = useAppMemory(weights, session, true)
  const noServer = p.server === 'no'
  return (
    <aside className="perfd" aria-label={t.title}>
      <div className="pd-h">
        <h3>{t.title}</h3>
        <span className="muted">{t.window}</span>
        <button className="pd-x" title={t.close} onClick={onClose}>✕</button>
      </div>
      {noServer && <div className="pd-note">{t.noServer}</div>}
      <CpuCard samples={p.samples} s={s} noServer={noServer} model={p.cpuModel} />
      <MemCard samples={p.samples} s={s} noServer={noServer} mem={mem} />
      <GpuCard samples={p.samples} s={s} noServer={noServer} reason={p.gpuReason} />
      <SpeedCard session={session} samples={p.samples} longTasks={p.longTasks} />
    </aside>
  )
}

function Card({ title, value, children }: { title: string; value?: string; children?: ReactNode }) {
  return (
    <section className="pd-card">
      <div className="pd-t"><span>{title}</span>{value !== undefined && <b>{value}</b>}</div>
      {children}
    </section>
  )
}

function CpuCard({ samples, s, noServer, model }: { samples: Sample[]; s?: Sample; noServer: boolean; model: string }) {
  const t = useT().perf
  if (noServer) {
    const levels = ['nominal', 'fair', 'serious', 'critical'] as const
    return (
      <Card title={t.pressure} value={s?.pressure ? t.pressureLevels[s.pressure] : '–'}>
        {s?.pressure
          ? <div className="pd-levels">{levels.map(l => <span key={l} className={'lv ' + l + (l === s.pressure ? ' on' : '')}>{t.pressureLevels[l]}</span>)}</div>
          : <div className="pd-src">{t.noPressure}</div>}
      </Card>
    )
  }
  const cores = s?.cores ?? []
  const busiest = cores.length ? cores.indexOf(Math.max(...cores)) : -1
  return (
    <Card title={t.cpuMachine} value={s?.cpu !== undefined ? `${Math.round(s.cpu)}%` : '–'}>
      <div className="pd-chart"><Spark values={samples.map(x => x.cpu)} max={100} color={C_CPU} w={320} h={52} fill /></div>
      {cores.length > 0 && <>
        <div className="pd-sub">{t.cores(cores.length)}</div>
        <div className="pd-cores">{cores.map((c, i) => <i key={i} className={i === busiest && c > 50 ? 'hot' : ''} style={{ height: `${Math.max(4, c)}%` }} title={`${i}: ${Math.round(c)}%`} />)}</div>
      </>}
      <div className="pd-src">{model && <>{model}<br /></>}{t.cpuNote}</div>
    </Card>
  )
}

function MemCard({ samples, s, noServer, mem }: { samples: Sample[]; s?: Sample; noServer: boolean; mem: AppMemory | null }) {
  const t = useT().perf
  const heap = s?.heap
  const parts = mem ? [
    { label: t.weights, v: mem.weights, c: C_W },
    { label: t.kv, v: mem.kv, c: C_KV },
    { label: t.kept, v: mem.kept, c: C_KEPT },
    ...(heap !== undefined ? [{ label: t.heap, v: heap, c: C_HEAP }] : []),
  ] : []
  const tab = parts.reduce((a, x) => a + x.v, 0)
  const scale = Math.max(tab, 1)
  return (
    <Card title={noServer ? t.memTab : t.memMachine} value={noServer ? fmtBytes(tab) : s?.memUsed !== undefined && s.memTotal ? `${fmtGB(s.memUsed)} / ${fmtGB(s.memTotal, 0)} GB` : '–'}>
      {!noServer && <>
        <div className="pd-bar"><i style={{ width: `${s?.memUsed && s.memTotal ? 100 * s.memUsed / s.memTotal : 0}%`, background: C_MEM }} /></div>
        <div className="pd-chart"><Spark values={samples.map(x => x.memUsed !== undefined && x.memTotal ? 100 * x.memUsed / x.memTotal : undefined)} max={100} color={C_MEM} w={320} h={30} /></div>
        <div className="pd-t pd-t2"><span>{t.memTab}</span><b>{fmtBytes(tab)}</b></div>
      </>}
      {noServer && s?.memTotal && <div className="pd-src">{t.memApprox(Math.round(s.memTotal / 1073741824))}</div>}
      <div className="pd-bar">{parts.map(x => <i key={x.label} style={{ width: `${100 * x.v / scale}%`, background: x.c }} title={`${x.label} ${fmtBytes(x.v)}`} />)}</div>
      <div className="pd-leg">{parts.map(x => <span key={x.label}><i style={{ background: x.c }} />{x.label} {fmtBytes(x.v)}</span>)}</div>
      <div className="pd-src">{t.memTabNote}</div>
    </Card>
  )
}

function GpuCard({ samples, s, noServer, reason }: { samples: Sample[]; s?: Sample; noServer: boolean; reason: string }) {
  const t = useT().perf
  const st = deviceStore.state()
  const webgpu = st.kind === 'ready' ? gpuName(st.info) : ''
  const g = s?.gpu
  const app = gpuMemory.total(), appW = gpuMemory.weights()
  return (
    <Card title={g?.name ? `${t.gpu} (${g.name})` : t.gpu} value={g ? `${Math.round(g.util)}%` : undefined}>
      {g && <>
        <div className="pd-chart"><Spark values={samples.map(x => x.gpu?.util)} max={100} color={C_GPU} w={320} h={44} fill /></div>
        <div className="pd-t pd-t2"><span>{t.vram}</span><b>{g.memTotal ? `${fmtGB(g.memUsed)} / ${fmtGB(g.memTotal, 0)} GB` : fmtBytes(g.memUsed)}</b></div>
        {g.memTotal > 0 && <div className="pd-bar"><i style={{ width: `${100 * g.memUsed / g.memTotal}%`, background: C_GPU }} /></div>}
      </>}
      {!g && <div className="pd-src">{noServer ? t.gpuNoServer : reason ? t.gpuNone(reason) : t.gpuStarting}</div>}
      {app > 0 && <div className="pd-src">{t.gpuApp(fmtBytes(appW), fmtBytes(Math.max(0, app - appW)))}</div>}
      {webgpu && <div className="pd-src">{t.gpuWebgpu(webgpu)}</div>}
    </Card>
  )
}

function SpeedCard({ session, samples, longTasks }: { session: Session | null; samples: Sample[]; longTasks: boolean }) {
  const t = useT().perf
  const ms = session?.tokenMs ?? []
  const recent = ms.slice(-10)
  const avg = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : 0
  const shown = ms.slice(-HISTORY)
  const max = Math.max(1, ...shown)
  const gpuMs = session?.steps[0]?.gpu?.passMs
  const frozen = samples.reduce((a, x) => a + x.frozenMs, 0)
  return (
    <Card title={t.speed} value={avg ? t.tokPerSec((1000 / avg).toFixed(1)) : undefined}>
      {ms.length === 0
        ? <div className="pd-src">{t.noTokens}</div>
        : <>
          <div className="pd-sub">{t.perToken}</div>
          <div className="pd-toks">{shown.map((v, i) => <i key={i} style={{ height: `${Math.max(3, 100 * v / max)}%` }} title={`#${ms.length - shown.length + i + 1}: ${v.toFixed(1)} ms`} />)}</div>
          <div className="pd-src">{t.lastToken(ms[ms.length - 1].toFixed(1))}{gpuMs !== undefined && <> · {t.gpuPass(gpuMs.toFixed(1))}</>} · {t.speedNote}</div>
        </>}
      {longTasks && <div className="pd-src">{t.frozen((frozen / 1000).toFixed(1))}</div>}
    </Card>
  )
}
