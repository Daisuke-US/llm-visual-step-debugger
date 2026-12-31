// 3D and 2D pages with seven views of the same attention step, all driven by the real values and synced with the debugger:
// - Attention terrace: every head at once, one lane per head, pillar height = weight; the KV cache as a K/V rail.
// - KV spiral: the computation of one head: the query compared with every key, the values mixed into the output.
// - 2D Arcs / Heatmap / Text: the same step flat, with every cached token on one screen (Attention2D.tsx).
// - Filter (FilterView.tsx): the whole forward pass of a token as a coffee dripper of cloths.
// - Neural net (NetView.tsx): the whole network as a tower, every MLP neuron of the newest token lighting up.
// Loaded only when the page is opened (three.js is not part of the main bundle).
import { useEffect, useMemo, useRef, useState } from 'react'
import { Info } from './Info'
import type { Session } from '../engine/session'
import { showToken } from '../engine/tokenizer'
import { rowAt, softmaxDone, headRows, attentionRow, mixValues, kvBytesPerToken, keyReads, contextLevel, formatBytes, attnCalc, type HeadPick } from '../engine/kv3d'
import { useSession } from './App'
import { valueShares, blockRows } from '../engine/attn2d'
import { ArcsView, HeatmapView, TextView, Ranking, type ArcsOpts, type HeatOpts, type TextOpts } from './Attention2D'
import { TerraceScene } from './three/terraceScene'
import { SpiralScene } from './three/spiralScene'
import type { Hit } from './three/scene3d'
import { log } from '../log'
import { useT } from './i18n'
import FilterView from './FilterView'
import NetView from './NetView'
import { MiniNetwork } from './MiniNetwork'
import { opInfo } from './opinfo'

type View = 'terrace' | 'spiral' | 'filter' | 'net' | 'arcs' | 'heatmap' | 'text'
/** names and one-line descriptions are in the language dictionaries (kv.views) */
const VIEWS: View[] = ['terrace', 'spiral', 'filter', 'net', 'arcs', 'heatmap', 'text']
const is2D = (v: View) => v === 'arcs' || v === 'heatmap' || v === 'text'
type Cam = 'front' | 'side' | 'top'
type Drag = 'move' | 'rotate'
type Dim = '2d' | '3d'
interface Props { session: Session | null; onOpenDebugger: () => void; openNetwork?: () => void; openWeight?: (name: string, cell?: { r: number; c: number }) => void; dim: Dim }

/** The views of one page: the 3D page has the terrace, the spiral and Filter, the 2D page the flat views. */
const viewsOf = (dim: Dim) => VIEWS.filter(x => is2D(x) === (dim === '2d'))
/** A jump between linked 3D views: tower Block n of the Filter view is layer n of the Attention terrace. */
export interface ViewLink { layer: number; pos?: number | null; head?: HeadPick }
const viewKey = (dim: Dim) => (dim === '2d' ? 'lsd.attn2d.view' : 'lsd.kv3d.view')

function savedView(dim: Dim): View {
  const views = viewsOf(dim)
  try { const v = localStorage.getItem(viewKey(dim)); if (views.some(x => x === v)) return v as View } catch { /* no storage */ }
  return views[0]
}

/** What a left-drag does in a view: move by default (the right button rotates), like the Filter and Neural net views. */
function savedDrag(view: View): Drag {
  try { const v = localStorage.getItem(`lsd.kv3d.drag.${view}`); if (v === 'move' || v === 'rotate') return v } catch { /* no storage */ }
  return 'move'
}

export default function KvCache3DView({ session, onOpenDebugger, openNetwork, openWeight, dim }: Props) {
  useSession(session)
  const tk = useT().kv
  const [view, setView] = useState<View>(() => savedView(dim))
  const pick = (v: View) => { setView(v); setLink(null); try { localStorage.setItem(viewKey(dim), v) } catch { /* no storage */ } }
  // the block (and token / head) to open the next view on, set by the links between Filter and the terrace
  const [link, setLink] = useState<ViewLink | null>(null)
  const jump = (v: View, to: ViewLink) => {
    pick(v)
    setLink(to)
    log.debug('kv3d', `linked view: ${v}, Block ${to.layer}`)
  }
  if (!session) return <div className="empty"><div><b>{tk.noSession}</b><p>{tk.startFirst(dim === '2d' ? '2D' : '3D')}</p></div></div>
  return (
    <div className="kv3d-page">
      <div className="toolbar">
        {viewsOf(dim).map(v => <button key={v} className={'bt' + (view === v ? ' on' : '')} onClick={() => pick(v)}>{tk.views[v][0]}</button>)}
        <span className="muted small">{tk.views[view][1]}</span>
      </div>
      {view === 'filter' ? <FilterView session={session} onOpenDebugger={onOpenDebugger} openNetwork={openNetwork} start={link} onShowAttention={to => jump('terrace', to)} />
        : view === 'net' ? <NetView session={session} onOpenDebugger={onOpenDebugger} openNetwork={openNetwork} openWeight={openWeight} />
        : <Kv3D key={view} view={view} session={session} onOpenDebugger={onOpenDebugger} openNetwork={openNetwork}
          start={view === 'terrace' ? link : null} onShowFilter={view === 'terrace' ? to => jump('filter', to) : undefined} />}
    </div>
  )
}

function Kv3D({ view, session, onOpenDebugger, openNetwork, start, onShowFilter }: {
  view: Exclude<View, 'filter' | 'net'>; session: Session; onOpenDebugger: () => void; openNetwork?: () => void
  /** opened from the Filter tower: show this block (and token / head) */
  start?: ViewLink | null
  onShowFilter?: (to: ViewLink) => void
}) {
  const tk = useT().kv
  const m = session.model
  const { nLayer, nHead } = m.cfg
  // opened on a block from the Filter tower: keep following the debugger only if it is the block being computed
  const [sync, setSync] = useState(() => !start || start.layer === (session.current?.layer ?? -1))
  const [manualLayer, setManualLayer] = useState(start?.layer ?? 0)
  const [head, setHead] = useState<HeadPick>(start?.head ?? (view === 'terrace' || view === 'heatmap' ? 'avg' : 0))
  const flat = is2D(view)
  const [pinned, setPinned] = useState(false)
  const [arcs, setArcs] = useState<ArcsOpts>({ allArcs: true, showShare: true, hideSmall: false, labelTop: true })
  const [heat, setHeat] = useState<HeatOpts>({ rows: 'heads', scale: 'row', hideSink: false, top3: true })
  const [text, setText] = useState<TextOpts>({ ranks: true, spaces: false, percent: false })
  const [showAvg, setShowAvg] = useState(true)
  const [showRail, setShowRail] = useState(true)
  const [showFlow, setShowFlow] = useState(true)
  const [hideSmall, setHideSmall] = useState(false)
  const [animate, setAnimate] = useState(true)
  const [cam, setCam] = useState<Cam>('front')
  const [selected, setSelected] = useState<number | null>(start?.pos ?? null)
  const [drag, setDrag] = useState<Drag>(() => savedDrag(view))
  const pickDrag = (d: Drag) => { setDrag(d); try { localStorage.setItem(`lsd.kv3d.drag.${view}`, d) } catch { /* no storage */ } }

  // block followed from the debugger: the current op's block; outside blocks the nearest one
  const step = session.current
  const lastSynced = useRef(0)
  if (step) lastSynced.current = step.layer >= 0 ? step.layer : step.kind === 'embed' ? 0 : nLayer - 1
  const followed = lastSynced.current
  // In the prompt's first pass a block has no attention until its softmax runs (and nothing is cached yet).
  // While following the debugger, show the last block that has it instead of an empty page.
  const shownWhileSynced = useMemo(() => {
    for (let l = followed; l >= 0; l--) if (rowAt(session, l)) return l
    return followed
  }, [session, session.version, followed]) // eslint-disable-line react-hooks/exhaustive-deps
  const layer = sync ? shownWhileSynced : manualLayer
  const behind = sync && layer !== followed

  const r = useMemo(() => rowAt(session, layer), [session, session.version, layer]) // eslint-disable-line react-hooks/exhaustive-deps
  const query = r?.query ?? m.T - 1
  const rows = useMemo(() => (r ? headRows(m, layer, r.query) : null), [r, layer]) // eslint-disable-line react-hooks/exhaustive-deps
  const avg = useMemo(() => (r ? attentionRow(m, layer, 'avg', r.query, r.offHeads)!.weights : null), [r, layer]) // eslint-disable-line react-hooks/exhaustive-deps
  const weights = head === 'avg' ? avg : rows?.[head] ?? null
  const out = useMemo(() => (r && rows && head !== 'avg' ? mixValues(m, layer, head, r.query, rows[head]) : null), [r, rows, head]) // eslint-disable-line react-hooks/exhaustive-deps
  const labels = useMemo(() => m.tokens.slice(0, query + 1).map(showToken), [m.tokens.length, query]) // eslint-disable-line react-hooks/exhaustive-deps
  const shares = useMemo(() => (view === 'arcs' && r && weights && head !== 'avg' ? valueShares(m, layer, head, r.query, weights) : null), [view, r, weights, head, layer]) // eslint-disable-line react-hooks/exhaustive-deps
  const perBlock = useMemo(() => (view === 'heatmap' && heat.rows === 'blocks' && r ? blockRows(session, head, r.query) : null), [view, heat.rows, r, head, session.version]) // eslint-disable-line react-hooks/exhaustive-deps
  const pickPos = (pos: number) => { setSelected(pos); setPinned(true) }
  const sel = selected !== null && selected <= query ? selected : weights && query > 0 ? argmax(weights, query) : null

  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<TerraceScene | SpiralScene | null>(null)
  useEffect(() => {
    if (!host.current || is2D(view)) return
    const onPick = (hit: Hit | null) => {
      if (!hit) return
      setSelected(hit.pos)
      if (hit.head !== undefined) setHead(hit.head < 0 ? 'avg' : hit.head)
    }
    try {
      scene.current = view === 'terrace' ? new TerraceScene(host.current, onPick) : new SpiralScene(host.current, onPick)
      log.debug('kv3d', `3D view created: ${view}`)
    } catch (e) {
      log.error('kv3d', 'WebGL is not available, the 3D view cannot be drawn', e)
    }
    return () => { scene.current?.dispose(); scene.current = null }
  }, [view])
  useEffect(() => { scene.current?.setDrag(drag) }, [view, drag])
  useEffect(() => {
    const s = scene.current
    if (!s || !r || !rows || !avg || !weights) return
    const common = { labels, promptLen: session.prompt.length, query: r.query, stale: r.stale, animate }
    if (s instanceof TerraceScene) s.update({ ...common, rows, avg, offHeads: r.offHeads, selHead: head === 'avg' ? -1 : head, selPos: sel, showAvg, showRail })
    else s.update({ ...common, weights, out, headName: head === 'avg' ? tk.allHeadsName : tk.headName(head), unused: typeof head === 'number' && r.offHeads.includes(head), selPos: sel, showFlow, hideBelow: hideSmall ? 0.01 : 0 })
  }, [r, rows, avg, weights, out, labels, head, sel, showAvg, showRail, showFlow, hideSmall, animate, tk]) // eslint-disable-line react-hooks/exhaustive-deps

  const qTok = labels[query] ?? ''
  const opt = <T,>(o: T, set: (o: T) => void, k: keyof T, label: string) => toggle(label, !!o[k], b => set({ ...o, [k]: b }))
  const seg = <T,>(o: T, set: (o: T) => void, k: keyof T, items: [string, string][]) => (
    <div className="kv3d-heads a2d-seg">{items.map(([v, l]) => <button key={v} className={o[k] === v ? 'on' : ''} onClick={() => set({ ...o, [k]: v })}>{l}</button>)}</div>)
  const toggle = (label: string, v: boolean, set: (b: boolean) => void) => <label className="kv3d-tog"><span>{label}</span><input type="checkbox" checked={v} onChange={e => set(e.target.checked)} /></label>
  return (
    <div className={'kv3d' + (flat ? ' flat' : '')}>
      <aside className="pn kv3d-side">
        <p className="h">{tk.follow}</p>
        {toggle(tk.sync, sync, setSync)}
        <NowLine session={session} />
        <p className="h">{tk.blockLayer}</p>
        <div className="kv3d-row"><span className="mn">{tk.block(layer)}</span><span className="muted">{tk.of(nLayer - 1)}</span></div>
        <input type="range" min={0} max={nLayer - 1} value={layer} className="kv3d-range" onChange={e => { setSync(false); setManualLayer(+e.target.value) }} />
        {onShowFilter && <><button className="lnk kv3d-link" onClick={() => onShowFilter({ layer })}>{tk.toFilter(layer)}</button>
          <p className="muted small">{tk.toFilterHint}</p></>}
        <p className="h">{tk.head}</p>
        <div className="kv3d-heads">
          <button className={head === 'avg' ? 'on' : ''} onClick={() => setHead('avg')} title={tk.avgTitle}>{tk.avg}</button>
          {Array.from({ length: nHead }, (_, h) => (
            <button key={h} className={(head === h ? 'on' : '') + (session.ablation.headOff(layer, h) ? ' off' : '')} onClick={() => setHead(h)}
              title={session.ablation.headOff(layer, h) ? tk.offExp : m.cfg.nKvHead < nHead ? tk.readsKv(m.kvHeadOf(h)) : undefined}>H{h}</button>
          ))}
        </div>
        {(view === 'spiral' || view === 'arcs' || view === 'text') && rows && <HeadList rows={rows} query={query} head={head} setHead={setHead} off={r?.offHeads ?? []} />}
        {view === 'heatmap' && <>
          <p className="h">{tk.rows}</p>{seg(heat, setHeat, 'rows', [['heads', tk.rowsHeads], ['blocks', tk.rowsBlocks]])}
          <p className="h">{tk.scale}</p>{seg(heat, setHeat, 'scale', [['row', tk.perRow], ['shared', tk.shared], ['log', tk.log]])}
        </>}
        <p className="h">{tk.show}</p>
        {view === 'terrace' && <>{toggle(tk.avgLane, showAvg, setShowAvg)}{toggle(tk.rail, showRail, setShowRail)}</>}
        {view === 'spiral' && <>{toggle(tk.flow, showFlow, setShowFlow)}{toggle(tk.hideSmall, hideSmall, setHideSmall)}</>}
        {view === 'arcs' && <>{opt(arcs, setArcs, 'allArcs', tk.allArcs)}{opt(arcs, setArcs, 'showShare', tk.share)}<Info k="valueShare" />{opt(arcs, setArcs, 'hideSmall', tk.hideSmall)}{opt(arcs, setArcs, 'labelTop', tk.labelTop)}</>}
        {view === 'heatmap' && <>{opt(heat, setHeat, 'hideSink', tk.hideSink)}{opt(heat, setHeat, 'top3', tk.top3)}</>}
        {view === 'text' && <>{opt(text, setText, 'ranks', tk.ranks)}{opt(text, setText, 'spaces', tk.spaces)}{opt(text, setText, 'percent', tk.percent)}</>}
        {!flat && toggle(tk.animate, animate, setAnimate)}
        <p className="muted small">{flat
          ? view === 'arcs' ? tk.helpArcs : view === 'heatmap' ? tk.helpHeat : tk.helpText
          : tk.help3d(drag === 'move')}</p>
        {flat && session.current && <div className="kv3d-mininet"><MiniNetwork session={session} step={session.current} openNetwork={openNetwork} /></div>}
      </aside>

      {flat ? <section className="a2d-stage">
        <div className="a2d-title">
          <h2>{view === 'arcs' ? tk.arcsTitle(<em>“{qTok}”</em>) : view === 'heatmap'
            ? tk.heatTitle(heat.rows === 'heads', <em>“{qTok}”</em>)
            : tk.textTitle(<em>“{qTok}”</em>)}</h2>
          <p>{r ? <>{view === 'heatmap' && heat.rows === 'heads' ? tk.blockHeads(layer, nHead) : view === 'heatmap' ? tk.headBlocks(head === 'avg' ? tk.meanHeadsCap : tk.headCap(head), nLayer) : tk.blockHead(layer, head === 'avg' ? tk.meanHeads : tk.headLow(head))}{tk.cachedTokens(query + 1)}{' '}
            {view === 'arcs' ? tk.arcsHint : view === 'heatmap' ? tk.heatHint : tk.textHint}</>
            : tk.notComputed(layer)}</p>
          {r?.stale && <p className="kv3d-note">{tk.stale(layer)} <button className="lnk" onClick={() => session.runTo(layer, 'softmax')}>{tk.runTo(layer)}</button></p>}
          {behind && <p className="kv3d-note">{tk.behind(followed, layer)} <button className="lnk" onClick={() => session.runTo(followed, 'softmax')}>{tk.runTo(followed)}</button></p>}
          {!r && <p className="kv3d-note">{tk.nothingCached} <button className="lnk" onClick={() => session.runTo(layer, 'softmax')}>{tk.runTo(layer)}</button></p>}
          <Stats session={session} query={query} qTok={qTok} />
        </div>
        {r && weights && rows && avg && <div className="a2d-body">
          {view === 'arcs' && <ArcsView labels={labels} weights={weights} shares={shares} query={query} selPos={sel} onPick={pickPos} opts={arcs} />}
          {view === 'heatmap' && (heat.rows === 'heads'
            ? <HeatmapView labels={labels} rows={[avg, ...rows]} rowNames={['Avg', ...rows.map((_, h) => `H${h}`)]} selRow={head === 'avg' ? 0 : head + 1} offRows={r.offHeads.map(h => h + 1)}
              query={query} selPos={sel} opts={heat} onPick={(pos, row) => { setHead(row === 0 ? 'avg' : row - 1); pickPos(pos) }} />
            : perBlock && <HeatmapView labels={labels} rows={perBlock} rowNames={perBlock.map((_, l) => `B${l}`)} selRow={layer} offRows={[]}
              query={query} selPos={sel} opts={heat} onPick={(pos, row) => { setSync(false); setManualLayer(row); pickPos(pos) }} />)}
          {view === 'text' && <div className="a2d-split">
            <TextView ids={m.tokens} labels={labels} weights={weights} query={query} selPos={sel} onPick={pickPos} opts={text} />
            <aside>
              <p className="h">{tk.top10(head === 'avg' ? tk.avgCaps : tk.headCaps(head))}</p>
              <Ranking labels={labels} weights={weights} query={query} selPos={sel} onPick={pickPos} />
              {out && <><p className="h r">{tk.outputOf(head as number)}</p><Vec a={out} pos="#2fc47a" neg="#1b7a4a" /><p className="muted small">{tk.mixed(out.length, query + 1)}</p></>}
            </aside>
          </div>}
          {view === 'arcs' && head === 'avg' && <p className="kv3d-note a2d-float">{tk.pickHeadShare}</p>}
        </div>}
        {view === 'heatmap' && r && <div className="a2d-legend"><span>{tk.weight}</span><span>{tk.low}</span><i /><span>{tk.high}</span>{heat.top3 && <span>{tk.top3Leg}</span>}</div>}
        {pinned && sel !== null && weights && <div className={'a2d-card' + (view === 'text' ? ' l' : '')}>
          <button className="a2d-x" onClick={() => setPinned(false)} title={tk.close}>×</button>
          <Detail session={session} layer={layer} head={head} query={query} pos={sel} weights={weights} out={out} stale={!!r?.stale}
            onOpen={() => { session.runTo(layer, 'softmax'); onOpenDebugger() }} />
        </div>}
      </section> : <section className="kv3d-stage">
        <div className="kv3d-title">
          <div className="kv3d-cam">
            <span className="lbl">{tk.drag}</span>
            {(['move', 'rotate'] as Drag[]).map(d => <button key={d} className={drag === d ? 'on' : ''} onClick={() => pickDrag(d)}
              title={d === 'move' ? tk.moveTitle : tk.rotateTitle}>{d === 'move' ? tk.move : tk.rotate}</button>)}
            <span className="sep" />
            {(['front', 'side', 'top'] as Cam[]).map(v => <button key={v} className={cam === v ? 'on' : ''} onClick={() => { setCam(v); scene.current?.view(v) }}>{tk.cams[v]}</button>)}
          </div>
          {view === 'terrace'
            ? <h2>{tk.terraceTitle(<em>“{qTok}”</em>)}</h2>
            : <h2>{tk.spiralTitle(<em className="y">“{qTok}”</em>)}</h2>}
          <p>{r ? (view === 'terrace'
            ? tk.terraceText(layer, query, <b className="k">K</b>, <b className="v">V</b>)
            : tk.spiralText(layer, head === 'avg' ? tk.meanHeads : tk.headLow(head), s => <b className="y">{s}</b>, s => <b className="k">{s}</b>, s => <b className="v">{s}</b>))
            : tk.notComputed(layer)}</p>
          {r?.stale && <p className="kv3d-note">{tk.stale(layer)} <button className="lnk" onClick={() => session.runTo(layer, 'softmax')}>{tk.runTo(layer)}</button></p>}
          {behind && <p className="kv3d-note">{tk.behind(followed, layer)} <button className="lnk" onClick={() => session.runTo(followed, 'softmax')}>{tk.runTo(followed)}</button></p>}
          {!r && <p className="kv3d-note">{tk.nothingCached} <button className="lnk" onClick={() => session.runTo(layer, 'softmax')}>{tk.runTo(layer)}</button></p>}
          {view === 'spiral' && head === 'avg' && r && <p className="kv3d-note">{tk.pickHeadOut}</p>}
        </div>
        <div className="kv3d-canvas" ref={host} />
        {view === 'spiral' && r && <div className="kv3d-steps"><span><b className="y">1</b>{tk.step1}</span><span><b className="v">2</b>{tk.step2}</span><span><b className="r">3</b>{tk.step3}</span></div>}
      </section>}

      {!flat && <aside className="kv3d-right">
        {session.current && <MiniNetwork session={session} step={session.current} openNetwork={openNetwork} />}
        <Meters session={session} layer={layer} query={query} />
        <Detail session={session} layer={layer} head={head} query={query} pos={sel} weights={weights} out={view === 'spiral' ? out : null} stale={!!r?.stale}
          onOpen={() => { session.runTo(layer, 'softmax'); onOpenDebugger() }} />
      </aside>}
    </div>
  )
}

/** One line of the meters, for the 2D views (which use the full width). */
function Stats({ session, query, qTok }: { session: Session; query: number; qTok: string }) {
  const tk = useT().kv
  const m = session.model, cfg = m.cfg, used = m.T
  const level = contextLevel(used, cfg.nCtx)
  const times = session.tokenMs
  return (
    <div className="a2d-stats">
      <span className={'ctx-' + level}>{tk.context} <b>{used.toLocaleString()}</b> / {cfg.nCtx.toLocaleString()}</span>
      <span>{tk.kvCache} <b>{formatBytes(used * kvBytesPerToken(cfg))}</b></span>
      <span>{tk.keysCompared} <b>{keyReads(cfg, query + 1).toLocaleString()}</b></span>
      <span>{tk.compute} <b>{times.length ? `${Math.round(times[times.length - 1]).toLocaleString()} ms` : '–'}</b></span>
      <span className="q">{tk.query} <b>“{qTok}”</b> {tk.pos} {query}</span>
    </div>
  )
}

function argmax(a: Float32Array, n: number) { let b = 0; for (let i = 1; i < n; i++) if (a[i] > a[b]) b = i; return b }

/** Small multiples: each head's weights over positions (long contexts are binned to the maximum). */
function HeadList({ rows, query, head, setHead, off }: { rows: Float32Array[]; query: number; head: HeadPick; setHead: (h: HeadPick) => void; off: number[] }) {
  const tk = useT().kv
  const n = query + 1, bins = Math.min(n, 60), W = 180, Hh = 18
  return (
    <div className="kv3d-hlist">
      {rows.map((r, h) => {
        const b = new Float32Array(bins)
        for (let j = 0; j < n; j++) { const k = Math.floor((j * bins) / n); b[k] = Math.max(b[k], r[j]) }
        const mx = Math.max(...b, 1e-9)
        return (
          <button key={h} className={(head === h ? 'on' : '') + (off.includes(h) ? ' off' : '')} onClick={() => setHead(h)} title={tk.headTitle(h)}>
            <span className="mn">H{h}</span>
            <svg width={W} height={Hh}>{Array.from(b, (v, k) => <rect key={k} x={(k * W) / bins} y={Hh - (v / mx) * Hh} width={Math.max(1, W / bins - 1)} height={(v / mx) * Hh} fill={k === bins - 1 ? '#ffbf3c' : '#ff6a5c'} opacity={0.35 + 0.65 * (v / mx)} />)}</svg>
          </button>
        )
      })}
    </div>
  )
}

function Meters({ session, layer, query }: { session: Session; layer: number; query: number }) {
  const tk = useT().kv
  const m = session.model
  const cfg = m.cfg
  const used = m.T
  const f = used / cfg.nCtx
  const level = contextLevel(used, cfg.nCtx)
  const ringColor = level === 'full' ? '#ff5a4f' : level === 'warn' ? '#ffbf3c' : '#2fc47a'
  const C = 2 * Math.PI * 27
  const per = kvBytesPerToken(cfg)
  const times = session.tokenMs
  return (
    <>
      <div className={'pn kv3d-card ctx-' + level}>
        <p className="h">{tk.ctxWindow}</p>
        <div className="kv3d-ring">
          <svg width={66} height={66}>
            <circle cx={33} cy={33} r={27} stroke="#262d39" strokeWidth={8} fill="none" />
            <circle cx={33} cy={33} r={27} stroke={ringColor} strokeWidth={8} fill="none" strokeDasharray={`${Math.max(1, f * C)} ${C}`} transform="rotate(-90 33 33)" strokeLinecap="round" />
            <text x={33} y={37} textAnchor="middle" fill="#e6e9ef" fontSize={11} fontWeight={700}>{(f * 100).toFixed(f < 0.1 ? 1 : 0)}%</text>
          </svg>
          <div><div className="v">{used.toLocaleString()}<small>{tk.tokensOf(cfg.nCtx.toLocaleString())}</small></div>
            <div className="cap">{level === 'ok' ? tk.ctxOk : tk.ctxNear(cfg.nCtx.toLocaleString())}</div></div>
        </div>
      </div>
      <div className="pn kv3d-card">
        <p className="h">{tk.kvSize}</p>
        <div className="v">{formatBytes(used * per)}</div>
        <div className="kv3d-blocks">{Array.from({ length: cfg.nLayer }, (_, l) => <i key={l} className={l === layer ? 'on' : ''} title={tk.blockSize(l, formatBytes((used * per) / cfg.nLayer))} />)}</div>
        <div className="cap">{tk.kvCap(cfg.nLayer, formatBytes(per), formatBytes(per * cfg.nCtx))}</div>
      </div>
      <div className="pn kv3d-card">
        <p className="h">{tk.thisToken}</p>
        <div className="kv"><b>{tk.computeTime}</b><span className="mn">{times.length ? `${Math.round(times[times.length - 1]).toLocaleString()} ms` : '–'}</span></div>
        <div className="kv"><b>{tk.keysQk}</b><span className="mn">{keyReads(cfg, query + 1).toLocaleString()}</span></div>
        <div className="kv"><b>{tk.valuesMixed}</b><span className="mn">{keyReads(cfg, query + 1).toLocaleString()} × {cfg.headDim}</span></div>
        <div className="cap">{tk.thisCap(query + 1, cfg.nHead, cfg.nLayer)}</div>
      </div>
    </>
  )
}

function Detail({ session, layer, head, query, pos, weights, out, stale, onOpen }: {
  session: Session; layer: number; head: HeadPick; query: number; pos: number | null; weights: Float32Array | null; out: Float32Array | null; stale: boolean; onOpen: () => void
}) {
  const tk = useT().kv
  const m = session.model
  const [calcOpen, setCalcOpen] = useState(savedCalcOpen)
  const toggleCalc = () => {
    const v = !calcOpen
    setCalcOpen(v)
    try { localStorage.setItem('lsd.kv3d.calc', v ? '1' : '0') } catch { /* no storage */ }
    log.debug('kv3d', `show calculation ${v ? 'on' : 'off'}`)
  }
  if (pos === null || !weights) return <div className="pn kv3d-card"><p className="h">{tk.selected}</p><p className="muted">{tk.clickPillar}</p></div>
  const tok = showToken(m.tokens[pos])
  const w = weights[pos]
  const rank = Array.from(weights.subarray(0, query + 1)).filter(x => x > w).length + 1
  const h = head === 'avg' ? 0 : head
  const g = m.kvHeadOf(h)
  const kv = m.kvAt(layer, pos, g)
  const score = typeof head === 'number' ? m.attnScores(layer)[head]?.[query]?.[pos] : undefined
  const pass = m.computedAt[pos] ?? 0
  const curPass = session.current?.tokenIndex ?? pass
  const perHead = m.attnProbs(layer).map(r => r[query]?.[pos] ?? 0)
  const maxH = Math.max(...perHead, 1e-9)
  const gqa = m.cfg.nKvHead < m.cfg.nHead
  return (
    <div className="pn kv3d-card kv3d-slab">
      <p className="h">{tk.selTitle(head === 'avg' ? tk.avgLaneLabel : `H${head}`, <span className="mn">“{tok}”</span>, pos)}</p>
      <div className="kv"><b>{tk.attnWeight}<Info k="attnWeight" /></b><span className="mn hot">{w.toFixed(3)} ({tk.rank(rank)})</span></div>
      {score !== undefined && <div className="kv"><b>{tk.scoreBefore}</b><span className="mn">{score.toFixed(3)}</span></div>}
      <div className="kv"><b>{tk.cachedSince}</b><span className="mn">{pos < session.prompt.length ? tk.promptPass : tk.tokenN(pass + 1)} · {tk.reused(Math.max(0, curPass - pass))}</span></div>
      <button className="lnk kv3d-calcbtn" onClick={toggleCalc} aria-expanded={calcOpen}>{calcOpen ? tk.calcHide : tk.calcShow}</button>
      {calcOpen && <CalcSteps session={session} layer={layer} head={head} query={query} pos={pos} stale={stale} />}
      {stale && <p className="muted small">{tk.prevWeights}</p>}
      {kv && <>
        <p className="h k">K · {gqa ? tk.kvHead(g) : tk.headN(g)}{m.arch.id === 'llama' ? tk.afterRope : ''} · {kv.k.length}</p>
        <Vec a={kv.k} pos="#4c8dff" neg="#2c5299" />
        <p className="h v">V · {gqa ? tk.kvHead(g) : tk.headN(g)} · {kv.v.length}</p>
        <Vec a={kv.v} pos="#2fc47a" neg="#1b7a4a" />
        {head === 'avg' && <p className="muted small">{tk.head0}</p>}
      </>}
      {out && <><p className="h r">{tk.outputOf(head as number)}</p><Vec a={out} pos="#ff5a4f" neg="#ff9a8f" /></>}
      <p className="h">{tk.allHeadsTok(m.cfg.nHead)}</p>
      <div className="kv3d-hbars">
        {perHead.map((v, i) => <i key={i} title={`H${i}: ${v.toFixed(3)}`} className={(i === head ? 'on' : '') + (session.ablation.headOff(layer, i) ? ' off' : '')} style={{ height: `${(v / maxH) * 38 + 2}px` }} />)}
      </div>
      <div className="kv3d-hlabels mn">{perHead.map((_, i) => <span key={i}>{i}</span>)}</div>
      <button className="lnk" style={{ marginTop: 10, color: 'var(--B)' }} onClick={onOpen}>{tk.openIn(layer)}</button>
    </div>
  )
}

function savedCalcOpen(): boolean {
  try { return localStorage.getItem('lsd.kv3d.calc') === '1' } catch { return false }
}

/** A number of the calculation: 4 significant digits, exponent form when very large or very small. */
function num(x: number): string {
  const a = Math.abs(x)
  if (x === 0) return '0'
  if (a >= 1e5 || a < 1e-4) return x.toExponential(3).replace('-', '−')
  return x.toPrecision(4).replace('-', '−')
}
/** the same number to compare with the model's: equal when they agree to the digits shown */
const agree = (a: number, b: number) => num(a) === num(b) || Math.abs(a - b) <= 1e-6 + 1e-4 * Math.abs(b)

/**
 * "Show calculation": how the selected weight came out of the standard formula, with the run's own numbers. Hidden
 * (with the reason) when that formula would not explain the weight shown: the mean of the heads, the previous token's
 * row, a position not computed yet, or an edited Scores / Softmax formula.
 */
function CalcSteps({ session, layer, head, query, pos, stale }: { session: Session; layer: number; head: HeadPick; query: number; pos: number; stale: boolean }) {
  const tk = useT().kv
  const c = attnCalc(session, layer, head, query, pos, stale)
  if ('blocked' in c) return <p className="muted small kv3d-calc-why">{tk.calcBlocked[c.blocked]}</p>
  const sq = Math.sqrt(c.dk)
  const sqText = Number.isInteger(sq) ? String(sq) : num(sq)
  const ok = (a: number, b: number) => agree(a, b) ? <span className="ok"> ✓</span> : <span className="bad"> ≠</span>
  const e = c.shift ? tk.calcExpShift : tk.calcExp
  return (
    <div className="kv3d-calc">
      <div className="st"><b>①</b><span className="l">{tk.calcDot(c.dk)}</span><span className="mn">{num(c.dot)}</span></div>
      <div className="st"><b>②</b><span className="l">{tk.calcScale(sqText)}</span><span className="mn">{num(c.scaled)}</span>
        <small className="mn">{tk.calcModelScore}{num(c.score)}{ok(c.scaled, c.score)}</small></div>
      <div className="st"><b>③</b><span className="l">{e}</span><span className="mn">{num(c.exp)}</span></div>
      <div className="st"><b>④</b><span className="l">{tk.calcSum(c.n)}</span><span className="mn">{num(c.sum)}</span></div>
      <div className="st"><b>⑤</b><span className="l">{tk.calcWeight(num(c.exp), num(c.sum))}</span><span className="mn hot">{num(c.weight)} = {num(c.weight * 100)}%</span>
        <small className="mn">{tk.calcModelWeight}{num(c.modelWeight)}{ok(c.weight, c.modelWeight)}</small></div>
      {c.shift > 0 && <p className="muted small">{tk.calcShiftNote(num(c.shift))}</p>}
      {c.rope && <p className="muted small">{c.gqa ? tk.calcRopeGqa(head as number, c.kvHead) : tk.calcRope}</p>}
      <p className="muted small">{tk.calcRound}</p>
    </div>
  )
}

function Vec({ a, pos, neg }: { a: Float32Array; pos: string; neg: string }) {
  const max = Math.max(...Array.from(a, Math.abs), 1e-9)
  return (
    <div className="kv3d-vec" title={Array.from(a, x => x.toFixed(3)).join(', ')}>
      {Array.from(a, (x, i) => { const h = (Math.abs(x) / max) * 12 + 1; return <i key={i} style={{ height: `${h}px`, background: x < 0 ? neg : pos, transform: `translateY(${x < 0 ? h / 2 : -h / 2}px)` }} /> })}
    </div>
  )
}

/**
 * Where the Debugger is, and when these views change next: the attention weights only change when a block's
 * Softmax runs, so stepping through LayerNorm, the MLP and the other ops leaves them as they are.
 */
function NowLine({ session }: { session: Session }) {
  const tk = useT().kv
  const step = session.current
  if (!step) return null
  const m = session.model
  const nLayer = m.cfg.nLayer
  const name = (l: number, title: string) => (l >= 0 ? `${tk.block(l)} › ${title}` : title)
  const here = name(step.layer, opInfo(step.kind, m.arch.id).title)
  if (step.kind === 'softmax') return <p className="muted small kv3d-now">{tk.nowSoftmax(here)}</p>
  // the next block whose Softmax has not run yet in this pass (Embedding comes before Block 0)
  const from = step.layer >= 0 ? step.layer : step.kind === 'embed' ? 0 : nLayer
  let next = -1
  for (let l = from; l < nLayer; l++) if (!softmaxDone(session, l)) { next = l; break }
  const softmax = opInfo('softmax', m.arch.id).title
  return <p className="muted small kv3d-now">{tk.nowAt(here, next >= 0 ? name(next, softmax) : tk.nextTokenSoftmax(tk.block(0)))}</p>
}
