// 3D page, Filter view: one token's forward pass as a coffee dripper, synced with the Debugger step by step.
// ① Tower: every block's output as a cloth, the block being computed shows the current op, a drop falls through.
// ② Focus: the ops of the block being computed, one big cloth each, with values on click.
// Only the user switches between Tower and Focus; stepping never changes the view.
import { winOf } from './win'
import { useEffect, useMemo, useRef, useState } from 'react'
import { MiniNetwork } from './MiniNetwork'
import type { Session } from '../engine/session'
import { opAt } from '../engine/session'
import { showToken } from '../engine/tokenizer'
import { buildTower, buildFocus, topK, isAttnOp, FOCUS_ROWS, FOCUS_COLS, type Grid } from '../engine/filter3d'
import { opInfo, GROUP_COLOR } from './opinfo'
import { fmt } from './Heatmap'
import { FilterTowerScene, FOLLOW_MODES, type FollowMode, type RoutePoint } from './three/filterTowerScene'
import { FilterFocusScene, type FocusSheet } from './three/filterFocusScene'
import { colSpan } from './three/filterCloth'
import type { Hit } from './three/scene3d'
import { log } from '../log'
import { useT } from './i18n'
import { attribute, type Attribution, type PartRef, type Target } from '../engine/filterEffect'
import { EffectSide, EffectCard, EffectTable, PartCard, type CheckState } from './FilterEffect'

type Mode = 'tower' | 'focus' | 'one' | 'table'
type Cam = 'front' | 'side' | 'top'
type Drag = 'move' | 'rotate'
/** What a left-drag does: the tower is tall, so it moves by default (like the KV spiral). */
function savedDrag(): Drag {
  try { const v = localStorage.getItem('lsd.kv3d.drag.filter'); if (v === 'move' || v === 'rotate') return v } catch { /* no storage */ }
  return 'move'
}
function savedEffect(): boolean {
  try { return localStorage.getItem('lsd.filter.effect') === '1' } catch { return false }
}
/** A camera view the user locked (Tower), kept across reloads. */
type View = { pos: number[]; target: number[] }
const LOCK_KEY = 'lsd.kv3d.filter.lock'
const AIM_KEY = 'lsd.kv3d.filter.aim'
const MODE_KEY = 'lsd.kv3d.filter.follow'
function savedMode(): FollowMode {
  try { const v = localStorage.getItem(MODE_KEY) as FollowMode | null; if (v && FOLLOW_MODES.includes(v)) return v } catch { /* no storage */ }
  return 'smooth'
}
function savedAim() { try { return localStorage.getItem(AIM_KEY) === '1' } catch { return false } }
function savedLock(): View | null {
  try {
    const v = JSON.parse(localStorage.getItem(LOCK_KEY) ?? 'null')
    if (v && Array.isArray(v.pos) && v.pos.length === 3 && Array.isArray(v.target) && v.target.length === 3 && [...v.pos, ...v.target].every(Number.isFinite)) return v
  } catch { /* no storage or bad value */ }
  return null
}
function saveLock(v: View | null) {
  try { if (v) localStorage.setItem(LOCK_KEY, JSON.stringify(v)); else localStorage.removeItem(LOCK_KEY) } catch { /* no storage */ }
}
interface Props {
  session: Session; onOpenDebugger: () => void; openNetwork?: () => void
  /** opened from the Attention terrace: show this block on the tower */
  start?: { layer: number } | null
  /** opens the Attention terrace on a block (tower Block n = terrace layer n), with a token and a head when known */
  onShowAttention?: (to: { layer: number; pos?: number | null; head?: number | 'avg' }) => void
}

export default function FilterView({ session, onOpenDebugger, openNetwork, start, onShowAttention }: Props) {
  const t = useT()
  const tf = t.filter
  const m = session.model
  const arch = m.arch
  const nLayer = m.cfg.nLayer
  const [mode, setMode] = useState<Mode>('tower')
  const [drag, setDrag] = useState<Drag>(savedDrag)
  const pickDrag = (d: Drag) => { setDrag(d); try { localStorage.setItem('lsd.kv3d.drag.filter', d) } catch { /* no storage */ } }
  const [head, setHead] = useState<number | 'avg'>(0)
  const [shared, setShared] = useState(false)
  const [animate, setAnimate] = useState(true)
  const [trails, setTrails] = useState(true)
  const [locked, setLocked] = useState(() => !!savedLock())
  const [aim, setAim] = useState(savedAim)
  const [cam, setCam] = useState<Cam>('front')
  /** Tower: the camera follows the drop (off once the user moves it, or picks Side / Top) */
  const [following, setFollowing] = useState(true)
  const [followMode, setFollowMode] = useState<FollowMode>(savedMode)
  const [modeMenu, setModeMenu] = useState(false)
  // close the mode menu on a click anywhere else
  useEffect(() => {
    if (!modeMenu) return
    const close = (e: PointerEvent) => { if (!(e.target as HTMLElement | null)?.closest('.kv3d-modewrap')) setModeMenu(false) }
    const doc = winOf(host.current).document
    doc.addEventListener('pointerdown', close)
    return () => doc.removeEventListener('pointerdown', close)
  }, [modeMenu])
  /** cinematic cuts: the shot's block, counted so each cut replays the fade */
  const [cut, setCut] = useState<{ sheet: number; n: number } | null>(null)
  const pickMode = (m: FollowMode) => {
    setModeMenu(false)
    setFollowMode(m)
    try { localStorage.setItem(MODE_KEY, m) } catch { /* no storage */ }
    if (scene.current instanceof FilterTowerScene) { scene.current.setMode(m); setCam('front') }
  }
  const [selTower, setSelTower] = useState<{ sheet: number; row: number; col: number } | null>(null)
  const [selFocus, setSelFocus] = useState<{ step: number; row: number; col: number } | null>(null)
  // ④ One cloth: which tower sheet (0 = Embedding … nLayer + 1 = Final norm) and the picked value on it
  const [oneSheet, setOneSheet] = useState<number | null>(null)
  const [selOne, setSelOne] = useState<{ row: number; col: number } | null>(null)
  // effect of each part on the output word (direct logit attribution)
  const [effect, setEffectRaw] = useState(savedEffect)
  const setEffect = (b: boolean) => { setEffectRaw(b); try { localStorage.setItem('lsd.filter.effect', b ? '1' : '0') } catch { /* no storage */ } }
  const [vsSecond, setVsSecond] = useState(false)
  const [pick, setPick] = useState<{ tok: number; id: number } | null>(null)
  const [selPart, setSelPart] = useState<PartRef | null>(null)
  const [check, setCheck] = useState<CheckState | null>(null)
  const [autoRun, setAutoRun] = useState<PartRef[] | null>(null)
  const runId = useMemo(() => Math.random().toString(36).slice(2), [session])

  const v = session.version
  const step = session.current
  // sheet names come from the engine in English ("Block 3"): shown in the current language
  const tower = useMemo(() => { const tw = buildTower(session); return { ...tw, sheets: tw.sheets.map(s => ({ ...s, label: t.engine(s.label) })) } }, [session, v, t]) // eslint-disable-line react-hooks/exhaustive-deps
  // routes of the tokens seen in this run, by token index, so earlier tokens can leave a faint trail
  const routes = useRef<{ session: Session | null; byToken: Map<number, RoutePoint[]> }>({ session: null, byToken: new Map() })
  if (routes.current.session !== session) routes.current = { session, byToken: new Map() }
  const tokIdx = session.current?.tokenIndex ?? session.generated.length
  const pastRoutes = useMemo(() => {
    const byToken = routes.current.byToken
    const pts: RoutePoint[] = []
    tower.sheets.forEach((s, i) => { if (s.spot) pts.push({ sheet: i, token: s.spot.token, dim: s.spot.dim }) })
    if (session.current) byToken.set(tokIdx, pts)
    return [...byToken.keys()].filter(k => k < tokIdx).sort((a, b) => a - b).slice(-3).map(k => byToken.get(k)!)
  }, [tower, tokIdx]) // eslint-disable-line react-hooks/exhaustive-deps
  const focus = useMemo(() => buildFocus(session, head), [session, v, head]) // eslint-disable-line react-hooks/exhaustive-deps
  const labels = useMemo(() => m.tokens.map(showToken), [m.tokens.length]) // eslint-disable-line react-hooks/exhaustive-deps
  const title = (k: Parameters<typeof opInfo>[0]) => opInfo(k, arch.id).title

  // the output word and the scores: once this token's logits are computed and the Debugger is on the final ops
  const outNow = !!step && (step.kind === 'logits' || step.kind === 'probs' || step.kind === 'sample') && !!m.lastLogits
  const cands = tower.candidates
  const picked = pick && pick.tok === tokIdx ? pick.id : null
  const targetId = outNow ? picked ?? tower.chosen ?? cands?.[0]?.id ?? null : null
  const secondId = targetId === null ? null : cands?.find(c => c.id !== targetId)?.id ?? null
  const target: Target | null = targetId === null ? null : { id: targetId, vs: vsSecond && secondId !== null ? secondId : null }
  const wantAttr = effect || mode === 'table'
  const attr: Attribution | null = useMemo(() => {
    if (!wantAttr || !target) return null
    try { return attribute(m, target) } catch (e) { log.error('filter', 'Direct logit attribution failed', e); return null }
  }, [wantAttr, target?.id, target?.vs, v, m]) // eslint-disable-line react-hooks/exhaustive-deps
  const checkId = `${runId}:${tokIdx}:${target?.id}:${target?.vs}`
  const effects = effect && attr ? { embed: attr.embed, attn: attr.attn, mlp: attr.mlp, steer: attr.steer } : null
  const curSheet = Math.min(tower.dropAt, tower.sheets.length - 1)
  // ④ One cloth: the same sheets as the tower at the Focus resolution, only while that view is open
  const big = useMemo(() => (mode === 'one' ? buildTower(session, FOCUS_ROWS, FOCUS_COLS) : null), [session, v, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const oneAt = oneSheet ?? curSheet
  const oneRaw = big?.sheets[oneAt] ?? null
  const openOne = (i: number) => { setOneSheet(i); setSelOne(null); setMode('one') }
  // the key token picked on a Scores / Softmax cloth in ④ One cloth, handed to the terrace like SELECTED does on the tower
  const oneKeyPos = (() => {
    if (!selOne || !oneRaw?.grid || (oneRaw.op !== 'scores' && oneRaw.op !== 'softmax')) return null
    const [c0, c1] = colSpan(oneRaw.grid, selOne.col)
    return c0 === c1 ? c0 : null
  })()
  const sheetName = (i: number) => tower.sheets[i]?.label ?? ''

  // stop playing animations while the debugger runs many steps at once
  const anim = animate && !session.running

  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<FilterTowerScene | FilterFocusScene | null>(null)
  const pickRef = useRef<(hit: Hit | null) => void>(() => {})
  pickRef.current = (hit: Hit | null) => {
    if (!hit || hit.sheet === undefined) return
    if (mode === 'tower') {
      if (hit.sheet === curSheet && tower.sheets[hit.sheet].state === 'current') { setMode('focus'); setSelTower(null); return }
      setSelTower({ sheet: hit.sheet, row: hit.pos, col: hit.col ?? 0 })
    } else if (mode === 'one') { if (hit.col !== undefined && hit.col >= 0) setSelOne({ row: hit.pos, col: hit.col }) }
    else if (hit.col !== undefined && hit.col >= 0) setSelFocus({ step: step?.index ?? -1, row: hit.pos, col: hit.col })
  }
  useEffect(() => {
    if (!host.current || mode === 'table') return
    const onPick = (hit: Hit | null) => pickRef.current(hit)
    try {
      scene.current = mode === 'tower' ? new FilterTowerScene(host.current, onPick) : new FilterFocusScene(host.current, onPick)
      if (scene.current instanceof FilterTowerScene) {
        const tw = scene.current
        tw.onLockedMove = () => saveLock(tw.getView())
        tw.onFollowChange = on => { setFollowing(on); if (on) setCam('front') }
        setFollowing(true)
        tw.setAim(savedAim())
        tw.setMode(savedMode())
        tw.onCut = sheet => setCut(c => ({ sheet, n: (c?.n ?? 0) + 1 }))
        const v = savedLock()
        if (v) tw.setLocked(true, v)
      }
      log.debug('kv3d', `3D Filter view created: ${mode}`)
    } catch (e) {
      log.error('kv3d', 'WebGL is not available, the 3D view cannot be drawn', e)
    }
    setCam('front')
    return () => { scene.current?.dispose(); scene.current = null }
  }, [mode])
  useEffect(() => { scene.current?.setDrag(drag) }, [mode, drag])
  // the cinematic look (letterbox, fades, captions) while the cinematic camera is following
  const cine = mode === 'tower' && followMode === 'cinema' && following && !locked && animate
  const toggleLock = () => {
    const tw = scene.current instanceof FilterTowerScene ? scene.current : null
    if (!tw) return
    const on = !locked
    setLocked(on)
    if (on) { tw.setLocked(true); saveLock(tw.getView()) } else { saveLock(null); tw.setLocked(false); setCam('front') }
  }
  const toggleAim = () => {
    const on = !aim
    setAim(on)
    try { localStorage.setItem(AIM_KEY, on ? '1' : '0') } catch { /* no storage */ }
    if (scene.current instanceof FilterTowerScene) scene.current.setAim(on)
  }

  // Focus content
  const focusSheets: FocusSheet[] = focus.layers.map(l => ({ title: title(l.step.kind) + (isAttnOp(l.step) ? ` · ${head === 'avg' ? tf.avgOfHeads : tf.headN(head)}` : ''), grid: l.grid, colKind: isAttnOp(l.step) ? 'key' : 'dim' }))
  const oneSheets: FocusSheet[] = oneRaw ? [{ title: `${sheetName(oneAt)}${oneRaw.op ? ' · ' + title(oneRaw.op) : ''}`, grid: oneRaw.grid, colKind: oneRaw.op === 'scores' || oneRaw.op === 'softmax' ? 'key' : 'dim' }] : []
  const finalOp = step && (step.kind === 'logits' || step.kind === 'probs' || step.kind === 'sample') ? step : null
  const bars = useMemo(() => {
    if (!finalOp) return null
    const isProb = finalOp.kind !== 'logits'
    const cands = finalOp.sample?.ids.length && isProb ? finalOp.sample.ids.slice(0, 20).map((id, i) => ({ id, p: finalOp.sample!.probs[i] })) : topK(finalOp.data, 20)
    return { cands, labels: cands.map(c => showToken(c.id)), isProb, chosen: finalOp.sample?.chosen ?? null }
  }, [finalOp]) // eslint-disable-line react-hooks/exhaustive-deps
  const fSel = selFocus && selFocus.step === step?.index ? selFocus : null

  // opened from the Attention terrace on Block n: select that block's cloth and bring the camera to it
  const lookAt = useRef<number | null>(start ? start.layer + 1 : null)
  useEffect(() => {
    const i = lookAt.current
    const g = i !== null ? tower.sheets[i]?.grid : null
    if (i !== null && g) setSelTower({ sheet: i, row: g.firstRow + g.rows - 1, col: g.peak.col })
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const s = scene.current
    if (!s) return
    if (s instanceof FilterTowerScene) {
      const ans = session.answerText.replace(/\s+/g, ' ').trim()
      s.update({
        tower, labels,
        opTitles: tower.sheets.map(x => (x.op ? title(x.op) : null)),
        candLabels: (tower.candidates ?? []).map(c => showToken(c.id)),
        jarText: ans ? (ans.length > 60 ? '…' + ans.slice(-60) : ans) : tf.jarEmpty,
        generated: session.generated.length,
        sharedScale: shared, animate: anim, selected: selTower, pastRoutes: trails ? pastRoutes : [], effects,
      })
      if (lookAt.current !== null) { s.showSheet(lookAt.current); lookAt.current = null }
    } else if (mode === 'one') s.update({ sheets: oneSheets, labels, bars: null, animate: anim, selected: selOne })
    else s.update({ sheets: focusSheets, labels, bars, animate: anim, selected: fSel ? { row: fSel.row, col: fSel.col } : null })
  }, [tower, focus, big, oneAt, labels, bars, shared, anim, trails, pastRoutes, selTower, fSel?.row, fSel?.col, fSel?.step, selOne, mode, attr, effect]) // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (label: string, val: boolean, set: (b: boolean) => void) => <label className="kv3d-tog"><span>{label}</span><input type="checkbox" checked={val} onChange={e => set(e.target.checked)} /></label>
  const tokNo = (step?.tokenIndex ?? session.generated.length) + 1
  const opName = step ? title(step.kind) : ''
  const attnNow = !!step && isAttnOp(step)
  // the block shown in Focus, if it is a transformer block (not Embedding or the final ops)
  const focusLayer = focus.sheet >= 0 && focus.sheet < nLayer ? focus.sheet : -1
  // the block the drop is in on the tower
  const curLayer = tower.sheets[curSheet] && tower.sheets[curSheet].layer >= 0 && tower.sheets[curSheet].layer < nLayer ? tower.sheets[curSheet].layer : -1

  return (
    <div className={"kv3d" + (mode === 'table' ? " tbl" : "")}>
      <aside className="pn kv3d-side">
        <p className="h">{tf.view}</p>
        <div className="kv3d-heads">
          <button className={mode === 'tower' ? 'on' : ''} onClick={() => setMode('tower')}>{tf.tower}</button>
          <button className={mode === 'focus' ? 'on' : ''} onClick={() => setMode('focus')}>{tf.focus}</button>
          <button className={mode === 'table' ? 'on' : ''} onClick={() => setMode('table')}>{tf.eff.table}</button>
          <button className={mode === 'one' ? 'on' : ''} onClick={() => openOne(selTower?.sheet ?? oneSheet ?? curSheet)}>{tf.one}</button>
        </div>
        <p className="muted small">{mode === 'tower' ? tf.towerHelp : mode === 'focus' ? tf.focusHelp : mode === 'one' ? tf.oneHelp : tf.eff.tableHelp}</p>
        <MiniTower tower={tower} cur={curSheet} onPick={() => setMode('tower')} />
        {(mode === 'tower' || mode === 'table') && <EffectSide on={effect} setOn={setEffect} vsSecond={vsSecond} setVsSecond={setVsSecond} target={targetId} second={secondId} />}
        {mode === 'one' && <>
          <p className="h">{tf.oneWhich}</p>
          <div className="kv3d-row"><span className="mn">{sheetName(oneAt)}</span>
            <span className="kv3d-step"><button className="bt" disabled={oneAt <= 0} onClick={() => { setOneSheet(oneAt - 1); setSelOne(null) }}>▲</button>
              <button className="bt" disabled={oneAt >= tower.sheets.length - 1} onClick={() => { setOneSheet(oneAt + 1); setSelOne(null) }}>▼</button></span></div>
          <input type="range" min={0} max={tower.sheets.length - 1} value={oneAt} className="kv3d-range" onChange={e => { setOneSheet(+e.target.value); setSelOne(null) }} />
          {onShowAttention && oneAt >= 1 && oneAt <= nLayer && <button className="lnk kv3d-link" onClick={() => onShowAttention({ layer: oneAt - 1, pos: oneKeyPos })}>{tf.toTerrace(oneAt - 1)}</button>}
        </>}
        {mode === 'focus' && <>
          <p className="h">{tf.headAttn}</p>
          <div className="kv3d-heads">
            <button className={head === 'avg' ? 'on' : ''} onClick={() => setHead('avg')}>{tf.avg}</button>
            {Array.from({ length: m.cfg.nHead }, (_, h) => <button key={h} className={head === h ? 'on' : ''} onClick={() => setHead(h)}>H{h}</button>)}
          </div>
          <p className="muted small">{attnNow ? tf.attnNow : tf.attnLater}</p>
          {onShowAttention && focusLayer >= 0 && <button className="lnk kv3d-link" onClick={() => onShowAttention({ layer: focusLayer, head })}>{tf.toTerrace(focusLayer)}</button>}
        </>}
        {mode !== 'table' && <>
          <p className="h">{tf.show}</p>
          {mode === 'tower' && toggle(tf.sameScale, shared, setShared)}
          {mode === 'tower' && toggle(tf.pastTrails, trails, setTrails)}
          {toggle(tf.animate, animate, setAnimate)}
          <p className="muted small">{tf.help(drag === 'move')}</p>
        </>}
      </aside>

      <section className={'kv3d-stage' + (mode === 'table' ? ' table' : '')}>
        <div className={'kv3d-title' + (cine && mode === 'tower' ? ' cine' : '')}>
          {mode !== 'table' && <div className="kv3d-cam">
            <span className="lbl">{tf.drag}</span>
            {(['move', 'rotate'] as Drag[]).map(d => <button key={d} className={drag === d ? 'on' : ''} onClick={() => pickDrag(d)}
              title={d === 'move' ? tf.moveTitle : tf.rotateTitle}>{d === 'move' ? tf.move : tf.rotate}</button>)}
            <span className="sep" />
            {mode === 'tower' && <button className={'kv3d-lock' + (locked ? ' on' : '')} aria-pressed={locked} onClick={toggleLock} title={locked ? tf.unlockTitle : tf.lockTitle}>{locked ? tf.locked : tf.lock}</button>}
            {mode === 'tower' && locked && <button className={'kv3d-lock' + (aim ? ' on' : '')} aria-pressed={aim} onClick={toggleAim} title={tf.aimTitle}>{tf.aim}</button>}
            {mode === 'tower' && <button disabled={locked} className={following && !locked ? 'on' : ''} aria-pressed={following && !locked} onClick={() => { const tw = scene.current as FilterTowerScene | null; if (!tw) return; setCam('front'); tw.setFollowOn(!tw.isFollowing()) }} title={tf.followTitle}>{tf.follow}</button>}
            {/* a button menu, not a <select>: a focused select would take the arrow keys the Debugger steps with */}
            {mode === 'tower' && <span className="kv3d-modewrap">
              <button className="kv3d-mode" disabled={locked} aria-haspopup="menu" aria-expanded={modeMenu} onClick={() => setModeMenu(v => !v)} title={tf.followModeTitle}>{tf.followModes[followMode]} ▾</button>
              {modeMenu && !locked && <span className="kv3d-modemenu" role="menu">
                {FOLLOW_MODES.map(m => <button key={m} role="menuitemradio" aria-checked={m === followMode} className={m === followMode ? 'on' : ''} onClick={() => pickMode(m)}>
                  <b>{tf.followModes[m]}</b><small>{tf.followModeHelp[m]}</small></button>)}
              </span>}
            </span>}
            {/* in the Tower, Front is the Follow camera, so only Side and Top are offered */}
            {(mode === 'tower' ? ['side', 'top'] as Cam[] : ['front', 'side', 'top'] as Cam[]).map(c => <button key={c} disabled={mode === 'tower' && (locked || following)}
              className={cam === c && !(mode === 'tower' && (locked || following)) ? 'on' : ''} onClick={() => { setCam(c); scene.current?.view(c) }}>{tf.cams[c]}</button>)}
          </div>}
          {mode === 'table'
            ? <h2>{tf.eff.tableHead(tokNo)}</h2>
            : mode === 'tower'
            ? <h2>{tf.towerTitle(tokNo, nLayer)}{effect && attr && <span className="eff-badge">{tf.eff.badge}</span>}</h2>
            : mode === 'one'
            ? <h2><button className="lnk kv3d-back" onClick={() => { setMode('tower'); setSelTower(null) }}>{tf.backTower}</button> {sheetName(oneAt)}{oneRaw?.op && <em className={oneRaw.state === 'current' ? 'y' : ''}> ▸ {title(oneRaw.op)}</em>}</h2>
            : <h2><button className="lnk kv3d-back" onClick={() => setMode('tower')}>{tf.backTower}</button> {sheetName(focus.sheet + 1)} <em className="y">▸ {opName}</em></h2>}
          <p>{mode === 'table'
            ? tf.eff.tableText
            : mode === 'tower'
            ? (effect && attr ? tf.eff.towerText : tf.towerText(s => <b className="y">{s}</b>))
            : mode === 'one' ? tf.oneText
            : tf.focusText(sheetName(focus.sheet + 1), !!finalOp)}</p>
          {mode === 'one' && oneRaw && !oneRaw.grid && <p className="kv3d-note">{tf.onePending}</p>}
          {mode === 'focus' && <OpBar session={session} />}
        </div>
        {mode === 'table'
          ? <EffectTable session={session} attr={attr} sel={selPart} onSel={setSelPart} check={check} setCheck={setCheck} checkId={checkId} autoRun={autoRun} onAutoRun={() => setAutoRun(null)} />
          : <div className="kv3d-canvas" ref={host} />}
        {cine && mode === 'tower' && <div className="kv3d-cine" aria-hidden="true">
          <i className="bar t" /><i className="bar b" /><i className="vig" />
          {cut && <i key={'f' + cut.n} className="fade" />}
          {cut && <div key={'c' + cut.n} className="cap"><small>{tf.scene(cut.sheet)}</small>{sheetName(cut.sheet)}{step && cut.sheet === curSheet ? <em> ▸ {opName}</em> : null}</div>}
        </div>}
      </section>

      <aside className="kv3d-right">
        {mode === 'table' && <PartCard session={session} attr={attr} sel={selPart} check={check} checkId={checkId} onCheck={p => setAutoRun([p])} />}
        {mode === 'tower' && effect && <EffectCard attr={attr} waiting={!outNow} onCheck={() => { setMode('table'); setAutoRun(Array.from({ length: nLayer }, (_, l) => [{ kind: 'attn', layer: l }, { kind: 'mlp', layer: l }] as PartRef[]).flat()) }} onTable={() => setMode('table')} />}
        {mode !== 'table' && step && <MiniNetwork session={session} step={step} openNetwork={openNetwork} />}
        {mode !== 'table' && <Selected session={session} mode={mode} tower={tower} focusSheets={mode === 'one' ? oneSheets : focusSheets}
          sel={mode === 'tower' ? selTower : mode === 'one' ? (selOne ? { sheet: 0, ...selOne } : null) : fSel ? { sheet: focusSheets.length - 1, row: fSel.row, col: fSel.col } : null} labels={labels} title={title}
          onShowAttention={mode === 'tower' ? onShowAttention : undefined} onOpenOne={mode === 'tower' ? openOne : undefined} />}
        <div className="pn kv3d-card">
          <p className="h">{tf.candidates}</p>
          {tower.candidates
            ? tower.candidates.map(c => {
              const row = <><b className={'mn' + (tower.chosen === c.id ? ' hot' : '')}>“{showToken(c.id)}”{tower.chosen === c.id ? ' ✓' : ''}</b><span className="mn">{(c.p * 100).toFixed(1)}%</span></>
              return wantAttr && outNow
                ? <button key={c.id} className={'kv eff-cand' + (targetId === c.id ? ' on' : '')} title={tf.eff.candTitle} onClick={() => setPick({ tok: tokIdx, id: c.id })}>{row}</button>
                : <div key={c.id} className="kv">{row}</div>
            })
            : <p className="muted">{tf.candWait}</p>}
          {wantAttr && outNow && <p className="muted small">{tf.eff.candHint}</p>}
        </div>
        <div className="pn kv3d-card">
          <p className="h">{tf.where}</p>
          <div className="kv"><b>{tf.token}</b><span className="mn">#{tokNo}</span></div>
          <div className="kv"><b>{tf.op}</b><span className="mn">{step ? `${step.index + 1} / ${session.perToken} · ${opName}` : '–'}</span></div>
          <button className="bt kv3d-open" onClick={onOpenDebugger} title={tf.openTitle}>{tf.open}</button>
          {onShowAttention && curLayer >= 0 && <button className="lnk kv3d-link" onClick={() => onShowAttention({ layer: curLayer, head: mode === 'focus' ? head : undefined })}>{tf.toTerrace(curLayer)}</button>}
        </div>
        {mode === 'tower' && <Route tower={tower} labels={labels} />}
      </aside>
    </div>
  )
}

/** Small tower in the side panel: one bar per sheet, the current one in yellow. */
function MiniTower({ tower, cur, onPick }: { tower: ReturnType<typeof buildTower>; cur: number; onPick: () => void }) {
  const tf = useT().filter
  return (
    <button className="kv3d-mini" onClick={onPick} title={tf.backToTower}>
      {tower.sheets.map((s, i) => {
        const last = i === tower.sheets.length - 1
        const name = s.layer < 0 ? 'Emb' : last ? 'Out' : String(s.layer)
        // numbers: the ends, every 5th block and the current one, so the level can be read at a glance
        const show = i === cur || s.layer < 0 || last || s.layer % 5 === 0
        const cls = i === cur ? 'on' : s.state === 'done' ? 'done' : ''
        return <span key={i} className={'row ' + cls} title={s.label}><b>{show ? name : ''}</b><i className={cls} /></span>
      })}
    </button>
  )
}

/** The route of the drop: per finished sheet, the token read most and the dimension changed most. */
function Route({ tower, labels }: { tower: ReturnType<typeof buildTower>; labels: string[] }) {
  const tf = useT().filter
  const rows = tower.sheets.filter(s => s.spot)
  // keep the newest spot in sight
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight }, [rows.length])
  return (
    <div className="pn kv3d-card kv3d-route">
      <p className="h">{tf.route}</p>
      {rows.length
        ? <div className="rows" ref={box}>{rows.map(s => {
            const sp = s.spot!
            return <div key={s.layer} className="r"><b>{s.label}</b>
              <span className="mn t">{sp.weight === null ? tf.routeSelf : `“${(labels[sp.token] ?? '').trim() || '·'}” ${(sp.weight * 100).toFixed(0)}%`}</span>
              <span className="mn d">{tf.routeDim(sp.dim, fmt(sp.value))}</span></div>
          })}</div>
        : <p className="muted">{tf.routeWait}</p>}
      <p className="cap">{tf.routeHelp}</p>
    </div>
  )
}

/** The ops of this token as small coloured cells (embed blue, attention red, MLP yellow, output green). */
function OpBar({ session }: { session: Session }) {
  const block = useT().dbg.block
  const m = session.model
  const at = session.current?.index ?? -1
  return (
    <div className="kv3d-opbar">
      {Array.from({ length: session.perToken }, (_, i) => {
        const o = opAt(m.cfg.nLayer, i, m.arch)
        const info = opInfo(o.kind, m.arch.id)
        return <i key={i} title={`${o.layer >= 0 ? `${block} ${o.layer} · ` : ''}${info.title}`} className={i === at ? 'on' : i > at ? 'later' : ''} style={{ background: GROUP_COLOR[info.group] }} />
      })}
    </div>
  )
}

function Selected({ session, mode, tower, focusSheets, sel, labels, title, onShowAttention, onOpenOne }: {
  session: Session; mode: Mode; tower: ReturnType<typeof buildTower>; focusSheets: FocusSheet[]; sel: { sheet: number; row: number; col: number } | null; labels: string[]
  title: (k: Parameters<typeof opInfo>[0]) => string
  onShowAttention?: Props['onShowAttention']
  onOpenOne?: (sheet: number) => void
}) {
  const tf = useT().filter
  let grid: Grid | null = null, name = '', colKind: 'dim' | 'key' = 'dim'
  if (sel) {
    if (mode === 'tower') { const s = tower.sheets[sel.sheet]; grid = s?.grid ?? null; name = `${s?.label} · ${s?.op ? title(s.op) : ''}`; colKind = s?.op === 'scores' || s?.op === 'softmax' ? 'key' : 'dim' }
    else { const s = focusSheets[sel.sheet]; grid = s?.grid ?? null; name = s?.title ?? ''; colKind = s?.colKind ?? 'dim' }
  }
  const r = sel && grid ? sel.row - grid.firstRow : -1
  if (!sel || !grid || r < 0 || r >= grid.rows) return <div className="pn kv3d-card"><p className="h">{tf.selected}</p><p className="muted">{mode === 'tower' ? tf.clickTower : tf.clickFocus}</p></div>
  const val = grid.data[r * grid.cols + sel.col]
  const nLayer = session.model.cfg.nLayer
  const layerOf = mode === 'tower' ? tower.sheets[sel.sheet]?.layer ?? -1 : -1
  const blockLayer = layerOf >= 0 && layerOf < nLayer ? layerOf : -1
  const [c0, c1] = colSpan(grid, sel.col)
  return (
    <div className="pn kv3d-card">
      <p className="h">{tf.selected}</p>
      <div className="kv"><b>{tf.cloth}</b><span className="mn">{name}</span></div>
      <div className="kv"><b>{tf.token}</b><span className="mn">“{labels[sel.row] ?? ''}” (pos {sel.row})</span></div>
      <div className="kv"><b>{colKind === 'key' ? tf.key : tf.dimension}</b><span className="mn">{colKind === 'key' && c0 === c1 ? `“${labels[c0] ?? ''}” (pos ${c0})` : c0 === c1 ? c0 : tf.largest(c0, c1)}</span></div>
      <div className="kv"><b>{tf.value}</b><span className="mn hot">{fmt(val)}</span></div>
      <p className="muted small">{tf.shape(grid.rowsFull, grid.colsFull, grid.rows, grid.cols)}</p>
      {onOpenOne && <button className="lnk kv3d-link" onClick={() => onOpenOne(sel.sheet)}>{tf.openOne}</button>}
      {onShowAttention && blockLayer >= 0 && <>
        <button className="lnk kv3d-link" onClick={() => onShowAttention({ layer: blockLayer, pos: colKind === 'key' && c0 === c1 ? c0 : null })}>{tf.toTerrace(blockLayer)}</button>
        <p className="muted small">{tf.toTerraceHint}</p>
      </>}
    </div>
  )
}
