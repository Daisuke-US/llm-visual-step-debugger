import { useCallback, useEffect, useState, useSyncExternalStore } from 'react'
import { MODEL_LIST, hfUrl, localUrl, type ModelDef, type ModelId } from '../engine/models'
import { CACHE_NAME, cachedSize, clearModelCache, clearWeightCache } from '../engine/weights'
import { sourceStore, type SourceKind } from '../engine/sources'
import { log } from '../log'
import { useT } from './i18n'
import { LangSwitch } from './LangSwitch'
import { SafetyBadge, unregisteredReason } from './Safety'
import type { Weights } from '../engine/weights'
import { deviceStore, gpuDevice, gpuName, type DeviceChoice } from '../engine/gpu/device'
import { gpuSupports } from '../engine/gpu/runtime'
import { compareCpuGpu, GPU_TOLERANCE, type GpuCheck } from '../engine/gpu/check'
import { encode, showToken } from '../engine/tokenizer'
import { opInfo } from './opinfo'

const mb = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e3).toFixed(1)} KB`)

/** Where public/models is on disk; only the local server (`npm start` or `npm run dev`) can tell (null on a hosted copy). */
interface DiskPaths { modelsDir: string; sep: string }

interface FileState {
  /** null: not found; undefined: not checked yet */
  local?: number | null
  cache?: number | null
}

async function localSize(url: string): Promise<number | null> {
  try {
    const head = await fetch(url, { method: 'HEAD', cache: 'no-store' })
    const type = head.headers.get('content-type') || ''
    if (!head.ok || type.includes('text/html')) return null
    return Number(head.headers.get('content-length') || 0)
  } catch { return null }
}

function Copy({ text }: { text: string }) {
  const ts = useT().settings
  const [done, setDone] = useState(false)
  return (
    <button className="bt sm" title={ts.copy} onClick={async () => {
      try { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500) } catch { /* no clipboard */ }
    }}>{done ? ts.copied : ts.copy}</button>
  )
}

function PathLine({ label, value }: { label: string; value: string }) {
  return (
    <div className="pathline">
      <span className="muted">{label}</span>
      <code>{value}</code>
      <Copy text={value} />
    </div>
  )
}

/** Text the CPU/GPU comparison runs on (a short prompt, encoded with the loaded model's tokenizer). */
const CHECK_TEXT = 'The quick brown fox jumps over the lazy dog. Once upon a time'

/** CPU or GPU, what the browser found, the warning about graphics cards, and the CPU/GPU comparison. */
function DevicePanel({ weights }: { weights: Weights | null }) {
  useSyncExternalStore(deviceStore.subscribe, deviceStore.version)
  const td = useT().settings.device
  const choice = deviceStore.choice()
  const st = deviceStore.state()
  const [check, setCheck] = useState<GpuCheck | null>(null)
  const [checking, setChecking] = useState(false)
  const [failed, setFailed] = useState('')
  const canCompare = !!weights && gpuSupports(weights)

  const pick = (c: DeviceChoice) => deviceStore.setChoice(c)
  const compare = async () => {
    if (!weights) return
    setChecking(true); setCheck(null); setFailed('')
    try {
      const r = await compareCpuGpu(weights, encode(CHECK_TEXT))
      log.info('gpu', `CPU/GPU comparison: largest difference ${r.worst.diff.toExponential(2)} (${r.worst.kind}${r.worst.layer >= 0 ? `, block ${r.worst.layer}` : ''})`, { cpuMs: Math.round(r.cpuMs), gpuMs: Math.round(r.gpuMs), cpuToken: r.cpuToken, gpuToken: r.gpuToken })
      setCheck(r)
    } catch (e) {
      log.error('gpu', 'CPU/GPU comparison failed', e)
      setFailed(e instanceof Error ? e.message : String(e))
    }
    setChecking(false)
  }

  const status = st.kind === 'ready' ? <span>{td.ready(gpuName(st.info))}</span>
    : st.kind === 'checking' ? td.checking
      : st.kind === 'unavailable' ? td.unavailable(st.reason)
        : td.unchecked
  const ok = check ? check.worst.diff <= GPU_TOLERANCE : false
  return (
    <div className="pn">
      <p className="h">{td.title}<span>{td.hint}</span></p>
      <div className="devpick" role="radiogroup" aria-label={td.title}>
        <label><input type="radio" name="device" checked={choice === 'cpu'} onChange={() => pick('cpu')} /><b>{td.cpu}</b><span className="muted">{td.cpuNote}</span></label>
        <label><input type="radio" name="device" checked={choice === 'gpu'} onChange={() => pick('gpu')} /><b>{td.gpu}</b><span className="muted">{td.gpuNote}</span></label>
      </div>
      {choice === 'gpu' && <p className={'devstatus small' + (st.kind === 'unavailable' ? ' bad' : '')}>{status}</p>}
      {choice === 'gpu' && deviceStore.runError() && <p className="devstatus small bad">{td.runError(deviceStore.runError())}</p>}
      <p className="muted small" style={{ margin: '4px 0' }}>{td.scope}<br />{td.applies}</p>
      <p className="warn">{td.caution()}</p>
      <div className="devcheck">
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <button className="bt" disabled={checking || !canCompare} onClick={() => { if (deviceStore.state().kind === 'unchecked') gpuDevice(); compare() }}>{checking ? td.comparing : td.compare}</button>
          {!canCompare && <span className="muted small">{td.needModel}</span>}
        </div>
        {failed && <p className="devstatus small bad">{td.failed(failed)}</p>}
        {check && (
          <>
            <div className="small"><span className={ok ? 'ok' : 'bad'}>{ok ? td.ok : td.bad}</span></div>
            <div className="small muted">
              {td.result(check.tokens, check.cpuMs.toFixed(0), check.gpuMs.toFixed(0))} · {check.cpuToken === check.gpuToken ? td.sameToken(JSON.stringify(showToken(check.cpuToken))) : td.diffToken(JSON.stringify(showToken(check.cpuToken)), JSON.stringify(showToken(check.gpuToken)))}
            </div>
            <table>
              <thead><tr><th>{td.colOp}</th><th>{td.colBlock}</th><th>{td.colDiff}</th></tr></thead>
              <tbody>
                {check.ops.map(o => (
                  <tr key={o.kind}>
                    <td>{opInfo(o.kind, weights?.config.arch ?? 'gpt2').title}</td>
                    <td>{o.layer >= 0 ? o.layer : '–'}</td>
                    <td className={'num' + (o.diff > GPU_TOLERANCE ? ' bad' : '')}>{o.diff.toExponential(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  )
}

export function SettingsView({ currentModel, loaded, weights }: { currentModel: ModelId; loaded: boolean; weights: Weights | null }) {
  useSyncExternalStore(sourceStore.subscribe, sourceStore.version)
  const t = useT()
  const ts = t.settings
  const [disk, setDisk] = useState<DiskPaths | null | undefined>(undefined)
  const [files, setFiles] = useState<Record<string, FileState>>({})
  const [usage, setUsage] = useState<{ usage: number; quota: number } | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    const next: Record<string, FileState> = {}
    await Promise.all(MODEL_LIST.flatMap(m => m.files.map(async f => {
      next[`${m.id}/${f}`] = { local: await localSize(localUrl(m, f)), cache: await cachedSize(m, f) }
    })))
    setFiles(next)
    try {
      const e = await navigator.storage?.estimate?.()
      setUsage(e ? { usage: e.usage ?? 0, quota: e.quota ?? 0 } : null)
    } catch { setUsage(null) }
  }, [])

  useEffect(() => {
    fetch('/__model-paths')
      .then(r => (r.ok && (r.headers.get('content-type') || '').includes('json') ? r.json() as Promise<DiskPaths> : null))
      .then(d => setDisk(d), () => setDisk(null))
    refresh()
  }, [refresh])

  const run = async (what: string, f: () => Promise<void>) => {
    setBusy(true)
    log.info('settings', what)
    await f()
    await refresh()
    setBusy(false)
  }

  const diskPath = (m: ModelDef, f: string) => (disk ? [disk.modelsDir, m.dir, f].join(disk.sep) : null)

  return (
    <div className="settingsPage">
      <div className="pn">
        <p className="h">{t.lang.label}<span>{t.lang.title}</span></p>
        <LangSwitch />
      </div>
      <DevicePanel weights={weights} />
      <div className="pn">
        <p className="h">{ts.whereTitle}<span>{ts.whereHint}</span></p>
        <ol className="order">
          <li>{ts.order1()}</li>
          <li>{ts.order2(CACHE_NAME)}</li>
          <li>{ts.order3()}</li>
        </ol>
        <p className="muted small">
          {disk === undefined ? ts.checkingDev : disk ? ts.dev() : ts.notDev()}
        </p>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <span>{ts.storage}<b>{usage ? mb(usage.usage) : '—'}</b>{usage && usage.quota ? <span className="muted">{ts.allowed(mb(usage.quota))}</span> : null}</span>
          <button className="bt" disabled={busy} onClick={() => run('Clear the whole browser cache', clearWeightCache)}>{ts.clearAll}</button>
          <button className="bt" disabled={busy} onClick={() => run('Re-check model files', async () => {})}>{ts.recheck}</button>
        </div>
      </div>

      {MODEL_LIST.map(m => {
        const inUse = m.id === currentModel && loaded
        return (
          <div key={m.id} className={'pn' + (inUse ? ' inuse' : '')}>
            <p className="h">
              <span className="mname">{m.name}{inUse && <span className="badge">{ts.inUse}</span>}<span className="muted"> · {m.repo}</span></span>
              <button className="bt" disabled={busy} onClick={() => run(`Remove ${m.name} from the browser cache`, () => clearModelCache(m))}>{ts.remove}</button>
            </p>
            <PathLine label={ts.version} value={m.revision} />
            {m.files.map(f => {
              const used = sourceStore.get(m.id, f)
              const st = files[`${m.id}/${f}`] ?? {}
              const served = new URL(localUrl(m, f), location.href).href
              const dpath = diskPath(m, f)
              const row = (kind: SourceKind, n: number, title: string, status: string, lines: [string, string][]) => (
                <div className={'srcrow' + (used?.kind === kind ? ' used' : '')}>
                  <span className="step">{n}</span>
                  <div>
                    <div><b>{title}</b> <span className="muted">· {status}</span>{used?.kind === kind && <span className="badge">{ts.used}</span>}</div>
                    {lines.map(([l, v]) => <PathLine key={l} label={l} value={v} />)}
                  </div>
                </div>
              )
              const found = (n: number | null | undefined, yes: string, no: string) => (n === undefined ? ts.checking : n === null ? no : `${yes}${n ? ' · ' + mb(n) : ''}`)
              return (
                <div key={f} className="fileblock">
                  <div className="fname">
                    <code>{f}</code>
                    <span className="muted small">
                      {used ? ts.readFrom(<b>{t.sources[used.kind]}</b>, `${mb(used.bytes)} · ${used.time.slice(0, 19).replace('T', ' ')} · ${used.ms} ms`) : ts.notRead}
                    </span>
                  </div>
                  {used && (
                    <div className="safetyrow">
                      <div><SafetyBadge checks={[used.check]} /> <span className="muted small">{used.check.status === 'verified' ? t.safety.matches : unregisteredReason(t.safety, used.check)}</span></div>
                      {used.check.sha256 && <PathLine label="SHA-256" value={used.check.sha256} />}
                      {f === 'model.safetensors' && <div className="muted small">{t.safety.structureOk} · {used.check.status === 'verified' ? t.safety.numbersKnown : t.safety.numbersOk}</div>}
                    </div>
                  )}
                  {used?.kind === 'picked' && (
                    <div className="srcrow used">
                      <span className="step">–</span>
                      <div>
                        <div><b>{ts.chosenOnHome}</b><span className="badge">{ts.used}</span></div>
                        <PathLine label={ts.name} value={used.url} />
                        <div className="muted small">{ts.nameOnly}</div>
                      </div>
                    </div>
                  )}
                  {row('local', 1, ts.localFile, found(st.local, ts.found, ts.notFound), dpath ? [[ts.path, dpath], ['URL', served]] : [['URL', served]])}
                  {row('cache', 2, ts.browserCache, found(st.cache, ts.cached, ts.notCached), [[ts.key, hfUrl(m, f)]])}
                  {row('hf', 3, ts.hf, ts.hfOnly, [['URL', hfUrl(m, f)]])}
                </div>
              )
            })}
          </div>
        )
      })}
    </div>
  )
}
