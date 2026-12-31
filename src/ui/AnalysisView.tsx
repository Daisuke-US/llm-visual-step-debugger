import { useEffect, useMemo, useRef, useState } from 'react'
import type { Session } from '../engine/session'
import { topIndices } from '../engine/model'
import { showToken } from '../engine/tokenizer'
import { TokText } from './SpecialToken'
import { chipClass } from './TokenChips'
import { Heatmap } from './Heatmap'
import { dataRef } from './dataRef'
import { useSession } from './App'
import { log } from '../log'
import { KV_COLORS } from './opinfo'
import { useT } from './i18n'
import { MiniNetwork } from './MiniNetwork'
import { TrackBtn, TrackInput } from './CompareTools'
import { pctTrack, rankIn, trackedId, useTrack } from './track'

type Cell = { ids: number[]; probs: number[] }

export function AnalysisView({ session, openNetwork, modelId = '' }: { session: Session | null; openNetwork?: () => void; modelId?: string }) {
  useSession(session)
  const ta = useT().ana
  const [tab, setTab] = useState<'lens' | 'heads' | 'neurons'>('lens')
  if (!session) return <div className="empty"><div><b>{ta.noSession}</b><p>{ta.startFirst}</p></div></div>
  return (
    <div style={{ display: 'grid', gridTemplateRows: 'auto minmax(0,1fr)', height: '100%' }}>
      <div className="toolbar">
        <button className={'bt' + (tab === 'lens' ? ' on' : '')} onClick={() => setTab('lens')}>{ta.lens}</button>
        <button className={'bt' + (tab === 'heads' ? ' on' : '')} onClick={() => setTab('heads')}>{ta.heads}</button>
        <button className={'bt' + (tab === 'neurons' ? ' on' : '')} onClick={() => setTab('neurons')}>{ta.neurons}</button>
      </div>
      <div style={{ padding: 10, overflow: 'auto' }}>
        {tab === 'lens' && <LogitLens session={session} openNetwork={openNetwork} modelId={modelId} />}
        {tab === 'heads' && <Heads session={session} />}
        {tab === 'neurons' && <Neurons session={session} openNetwork={openNetwork} />}
      </div>
    </div>
  )
}

function LogitLens({ session, openNetwork, modelId }: { session: Session; openNetwork?: () => void; modelId: string }) {
  useTrack()
  const t = useT()
  const ta = t.ana
  const tk = t.track
  const m = session.model
  const nL = m.cfg.nLayer
  const avail = m.residualRows(nL).rows // positions that went through every block
  const [cols, setCols] = useState(10)
  const positions = useMemo(() => { const n = Math.min(cols, avail); return Array.from({ length: n }, (_, i) => avail - n + i) }, [avail, cols])
  // Cells already computed are kept: a position's residual never changes once computed (the
  // model reuses it from its cache), so only the newest column has to be scored.
  const store = useRef<{ model: typeof m; cells: Map<string, Cell>; trk?: Map<string, { p: number; rank: number }> }>({ model: m, cells: new Map() })
  if (store.current.model !== m) store.current = { model: m, cells: new Map() }
  const [, setTick] = useState(0)
  const cells = store.current.cells
  const [busy, setBusy] = useState(false)
  const [lastRun, setLastRun] = useState<{ computed: number; reused: number } | null>(null)
  const cancel = useRef(false)

  const compute = async () => {
    cancel.current = false
    const todo = positions.filter(p => !cells.has(`${nL}:${p}`))
    const reused = positions.length - todo.length
    if (!todo.length) { setLastRun({ computed: 0, reused }); return }
    setBusy(true)
    const t0 = performance.now()
    for (const p of todo) {
      for (let l = 0; l <= nL; l++) {
        if (cancel.current) break
        cells.set(`${l}:${p}`, m.logitLens(l, p, 5))
      }
      setTick(t => t + 1)
      await new Promise(r => setTimeout(r, 0))
    }
    setBusy(false)
    setLastRun({ computed: todo.length, reused })
    log.debug('analysis', 'Logit lens computed', { newColumns: todo.length, reusedColumns: reused, layers: nL + 1, ms: Math.round(performance.now() - t0) })
  }
  useEffect(() => { if (avail) compute(); return () => { cancel.current = true } }, [avail, cols]) // eslint-disable-line react-hooks/exhaustive-deps

  // columns computed in the latest pass (the newest token); earlier ones come from the cache
  const newFrom = m.newFromFor(avail)

  // CR002: one token tracked at every depth. Its probability and rank (over the whole vocabulary) are computed per
  // cell, for the columns shown, and kept like the cells (keys carry the token id).
  const tid = trackedId(modelId)
  const trk = store.current.trk ?? (store.current.trk = new Map<string, { p: number; rank: number }>())
  const [selCol, setSelCol] = useState<number | null>(null)
  const pickedPos = selCol !== null && positions.includes(selCol) ? selCol : positions[positions.length - 1]
  const trkCancel = useRef(false)
  useEffect(() => {
    if (tid === null || !avail) return
    trkCancel.current = false
    const todo = positions.filter(p => !trk.has(`${tid}:${nL}:${p}`))
    if (!todo.length) return
    void (async () => {
      // the picked column first, so its table fills in at once
      todo.sort((a, b) => (a === pickedPos ? -1 : b === pickedPos ? 1 : b - a))
      for (const p of todo) {
        for (let l = 0; l <= nL; l++) {
          if (trkCancel.current) return
          const d = m.logitLensDist(l, p)
          trk.set(`${tid}:${l}:${p}`, { p: d[tid], rank: rankIn(d, tid) })
        }
        setTick(t => t + 1)
        await new Promise(r => setTimeout(r, 0))
      }
    })()
    return () => { trkCancel.current = true }
  }, [tid, avail, cols, m]) // eslint-disable-line react-hooks/exhaustive-deps

  const [hover, setHover] = useState<string | null>(null)
  if (!avail) return <div className="empty">{ta.needPass}</div>
  const hc = hover ? cells.get(hover) : undefined
  return (
    <div className="ana">
      <div className="pn">
        <p className="h">{ta.lensTitle}<span>{ta.confident}{busy ? ta.computing : lastRun ? ta.lastUpdate(lastRun.computed, lastRun.reused) : ''}</span></p>
        <p className="muted" style={{ marginTop: 0 }}>{ta.lensText(m.arch.id === 'llama' ? 'RMSNorm' : 'LayerNorm')}</p>
        <p className="muted small" style={{ marginTop: 0 }}>{ta.newCached()}</p>
        <div style={{ overflowX: 'auto' }}>
          <table className="lens">
            <thead><tr><th style={{ width: 90, textAlign: 'left' }}>{ta.blockToken}</th>{positions.map(p => <th key={p} className={(p >= newFrom ? 'newcol' : '') + (tid !== null && p === pickedPos ? ' pickcol' : '')} style={{ color: 'var(--at)', cursor: tid !== null ? 'pointer' : undefined }}
              title={tid !== null ? tk.pickColumn : undefined} onClick={() => setSelCol(p)}>{showToken(m.tokens[p])}<span className={'badge ' + (p >= newFrom ? 'new' : 'old')}>{p >= newFrom ? ta.newBadge : ta.cachedBadge}</span></th>)}</tr></thead>
            <tbody>
              {Array.from({ length: nL + 1 }, (_, l) => (
                <tr key={l}>
                  <th style={{ textAlign: 'left' }}>{l === 0 ? ta.embedding : l === nL ? ta.output(nL) : ta.after(l - 1)}</th>
                  {positions.map(p => {
                    const c = cells.get(`${l}:${p}`)
                    const pr = c?.probs[0] ?? 0
                    return (
                      <td key={p} className={p >= newFrom ? 'newcol' : 'cached'} onMouseEnter={() => setHover(`${l}:${p}`)} style={{ background: `color-mix(in srgb, var(--G) ${Math.round(Math.min(1, pr * 1.6) * 100)}%, var(--a1))`, color: pr > 0.35 ? '#0f1218' : 'var(--at)', fontWeight: l === nL ? 700 : 400 }}>
                        {c ? <TokText id={c.ids[0]} noLabel /> : '…'}<small>{c ? (pr * 100).toFixed(0) + '%' : ''}</small>
                        {tid !== null && (() => { const v = trk.get(`${tid}:${l}:${p}`); return v ? <small className="trkrank" title={tk.cellTitle(showToken(tid), pctTrack(v.p), v.rank)}>⌖{v.rank}</small> : null })()}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginTop: 10 }}>
          <span className="muted">{ta.columns}</span>
          {[5, 10, 16].map(n => <button key={n} className={'bt' + (cols === n ? ' on' : '')} onClick={() => setCols(n)}>{n}</button>)}
          <span className="muted small">{ta.slowNote(m.cfg.nVocab.toLocaleString())}</span>
        </div>
      </div>
      <div className="sidecol">
      <div className="pn">
        <p className="h">{ta.top5}</p>
        {hc ? hc.ids.map((id, i) => (
          <div key={id} className="cand" style={{ marginBottom: 3 }}>
            <span className="tok"><TokText id={id} focusable /> <TrackBtn id={id} modelId={modelId} /></span>
            <span className="bar"><i style={{ width: `${100 * hc.probs[i] / hc.probs[0]}%`, background: 'var(--G)' }} /></span>
            <span className="p">{(hc.probs[i] * 100).toFixed(1)}%</span>
          </div>
        )) : <div className="muted">{ta.hover}</div>}
      </div>
      <div className="pn" id="lensTrack">
        <p className="h">{tk.title}<span>{tk.lensHint}</span></p>
        <TrackInput modelId={modelId} nVocab={m.cfg.nVocab} id="lensTrackTok" />
        {tid !== null && (
          <>
            <p className="muted small" style={{ margin: '6px 0 4px' }}>{tk.lensAt(pickedPos, showToken(m.tokens[pickedPos] ?? 0))}</p>
            <table className="t5 trk">
              <thead><tr><th>{tk.depth}</th><th className="n">p</th><th className="n">{tk.colRank}</th></tr></thead>
              <tbody>{Array.from({ length: nL + 1 }, (_, l) => {
                const v = trk.get(`${tid}:${l}:${pickedPos}`)
                return <tr key={l}><td>{l === 0 ? ta.embedding : l === nL ? ta.output(nL) : ta.after(l - 1)} <span className="muted small">({l})</span></td>
                  <td className="n">{v ? pctTrack(v.p) : '…'}</td><td className="n">{v ? tk.rankN(v.rank) : '…'}</td></tr>
              })}</tbody>
            </table>
            <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.lensNote}</p>
          </>
        )}
      </div>
      {session.current && <MiniNetwork session={session} step={session.current} openNetwork={openNetwork} />}
      </div>
    </div>
  )
}

function Heads({ session }: { session: Session }) {
  const ta = useT().ana
  const m = session.model
  const [layer, setLayer, following, follow] = useFollowLayer(session)
  const probs = m.attnProbs(layer)
  const T = probs[0].length
  const H = m.cfg.nHead
  const group = H / m.cfg.nKvHead
  const data = useMemo(() => {
    const d = new Float32Array(H * T * T)
    for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) d.set(probs[h][i].subarray(0, T), (h * T + i) * T)
    return d
  }, [probs, T, H, session.version]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="pn">
      <p className="h">{ta.headsTitle(layer, H, following)}<span>{ta.tokens(T)}</span></p>
      <div style={{ display: 'flex', gap: 3, flexWrap: 'wrap', marginBottom: 10 }}>
        <button className={'bt' + (following ? ' on' : '')} onClick={follow}>{ta.follow}</button>
        {Array.from({ length: m.cfg.nLayer }, (_, l) => <button key={l} className={'bt' + (l === layer && !following ? ' on' : '')} onClick={() => setLayer(l)}>{l}</button>)}
      </div>
      {T === 0 ? <div className="muted">{ta.notRun}</div> : (
        <div className="headgrid">
          {Array.from({ length: H }, (_, h) => (
            <div key={h} className={group > 1 ? 'kvgroup' : undefined} style={group > 1 ? { '--kv': KV_COLORS[Math.floor(h / group) % KV_COLORS.length] } as React.CSSProperties : undefined}>
              <div className="muted small">{ta.head(h)}{group > 1 && ta.readsKv(Math.floor(h / group))}</div>
              <Heatmap data={dataRef(data)} offset={h * T * T} rows={T} cols={T} height={180} scale="sequential" range={1} maskNegInf cachedRows={m.newFromFor(T)} />
            </div>
          ))}
        </div>
      )}
      {m.newFromFor(T) > 0 && <p className="muted small">{ta.greyRows}</p>}
      {group > 1 && <p className="muted small">{ta.gqaNote(group)}</p>}
      <p className="muted small">{ta.patterns}</p>
    </div>
  )
}

function Neurons({ session, openNetwork }: { session: Session; openNetwork?: () => void }) {
  const ta = useT().ana
  const m = session.model
  const roles = session.roles
  const [layer, setLayer, following, follow] = useFollowLayer(session)
  const g = m.mlpActs(layer)
  const nInner = m.cfg.nInner
  const llama = m.arch.id === 'llama'
  const [pos, setPos] = useState(-1)
  const p = pos >= 0 && pos < g.rows ? pos : g.rows - 1
  const row = p >= 0 ? g.row(p) : null
  const top = useMemo(() => (row ? topIndices(row, 20) : []), [row])
  const active = row ? Array.from(row).filter(v => v > 0.5).length : 0
  return (
    <div className="ana">
      <div className="pn">
        <p className="h">{ta.neuronsTitle(layer, llama ? 'SwiGLU' : 'GELU', following)}<span>{row ? ta.above(active, nInner.toLocaleString()) : ''}</span></p>
        <div style={{ display: 'flex', gap: 3, flexWrap: 'wrap', marginBottom: 10 }}>
          <button className={'bt' + (following ? ' on' : '')} onClick={follow}>{ta.follow}</button>
        {Array.from({ length: m.cfg.nLayer }, (_, l) => <button key={l} className={'bt' + (l === layer && !following ? ' on' : '')} onClick={() => setLayer(l)}>{l}</button>)}
        </div>
        {!row ? <div className="muted">{ta.mlpNotRun}</div> : (
          <>
            <Heatmap data={dataRef(g.data)} offset={p * nInner} rows={1} cols={nInner} height={44} scale="diverging" />
            <div className="cand" style={{ marginTop: 10 }}>
              {top.map(i => (
                <Fragment key={i}>
                  <span className="tok">#{i}</span>
                  <span className="bar"><i style={{ width: `${(100 * row[i]) / row[top[0]]}%`, background: 'var(--Y)' }} /></span>
                  <span className="p">{row[i].toFixed(2)}</span>
                </Fragment>
              ))}
            </div>
          </>
        )}
      </div>
      <div className="sidecol">
      <div className="pn">
        <p className="h">{ta.position}</p>
        <div className="chips">
          {m.tokens.slice(0, g.rows).map((t, i) => (
            <button key={i} className={'chip' + chipClass(t, roles?.[i]) + (i === p ? ' sel' : '')} style={{ cursor: 'pointer' }} onClick={() => setPos(i)}><b>{showToken(t)}</b><small>{i}</small></button>
          ))}
        </div>
        <p className="muted small" style={{ marginTop: 10 }}>{llama ? ta.llamaNeuron : ta.gpt2Neuron}</p>
      </div>
      {session.current && <MiniNetwork session={session} step={session.current} openNetwork={openNetwork} />}
      </div>
    </div>
  )
}

function Fragment({ children }: { children: React.ReactNode }) { return <>{children}</> }

/** Block shown on Analysis tabs: follows the debugger until the user picks one. */
function useFollowLayer(session: Session): [number, (l: number) => void, boolean, () => void] {
  const [pinned, setPinned] = useState<number | null>(null)
  const [last, setLast] = useState(0)
  const cur = session.current
  if (cur && cur.layer >= 0 && cur.layer !== last) setLast(cur.layer)
  const layer = pinned ?? (cur && cur.layer >= 0 ? cur.layer : last)
  return [layer, setPinned, pinned === null, () => setPinned(null)]
}
