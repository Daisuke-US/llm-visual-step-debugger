// 3D page, Neural net view: the whole network as a tower (one floor per block) with every MLP neuron, the residual
// stream and the attention heads of the newest token, lighting up as the debugger steps. Clicking a neuron draws its
// strongest connections (weight × value) and shows where its weights are on the Weights page.
import { winOf } from './win'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'
import { createPortal } from 'react-dom'
import { MiniNetwork } from './MiniNetwork'
import PinLab from './PinLab'
import type { Session } from '../engine/session'
import { showToken } from '../engine/tokenizer'
import { buildNet, neuronLinks, litNeurons, type NeuronLinks } from '../engine/net3d'
import { opInfo } from './opinfo'
import { fmt } from './Heatmap'
import { NetTowerScene, PART_CODE, gridShape } from './three/netTowerScene'
import type { Hit } from './three/scene3d'
import { log } from '../log'
import { useT } from './i18n'
import { usePins, stepNeuron, type PinStep, addPins, makeRoom, removePin, setPins, getPins, samePin, parseCoord, PIN_MAX } from './netPins'

type Cam = 'front' | 'side' | 'top'
type Drag = 'move' | 'rotate'
const LINKS = [8, 16, 32, 64]
/** rows of the Most active neurons card */
const LIT_TOP = 5
/** neurons pinned at once by its "pin the top" button */
const LIT_PIN = 3
/** neurons of each computed block lit up in the tower */
const GLOW_TOP = LIT_TOP

type Sel = { layer: number; neuron: number }
/** Selected neuron of each run and the step it was last shown at, kept while the page is closed. */
const selByRun = new WeakMap<Session, { sel: Sel; step: string }>()
/** Neurons picked in each run, newest first; a reset starts a new run and so an empty list. */
const histByRun = new WeakMap<Session, Sel[]>()
const HIST_MAX = 10
/** Focused block of each model (floors above it hidden), kept while the page is closed. */
const focusByModel = new Map<string, number>()

function saved<T>(key: string, ok: (v: unknown) => boolean, def: T): T {
  try { const raw = localStorage.getItem(key); if (raw !== null) { const v = JSON.parse(raw); if (ok(v)) return v as T } } catch { /* no storage */ }
  return def
}
function store(key: string, v: unknown) { try { localStorage.setItem(key, JSON.stringify(v)) } catch { /* no storage */ } }

interface Props { session: Session; onOpenDebugger: () => void; openNetwork?: () => void; openWeight?: (name: string, cell?: { r: number; c: number }) => void }

export default function NetView({ session, onOpenDebugger, openNetwork, openWeight }: Props) {
  const t = useT()
  const tn = t.net3d
  const m = session.model
  const cfg = m.cfg
  const [drag, setDrag] = useState<Drag>(() => saved('lsd.net3d.drag', v => v === 'move' || v === 'rotate', 'move'))
  const [follow, setFollow] = useState(() => saved('lsd.net3d.follow', v => typeof v === 'boolean', true))
  const [shared, setShared] = useState(() => saved('lsd.net3d.shared', v => typeof v === 'boolean', false))
  const [nLinks, setNLinks] = useState(() => saved('lsd.net3d.links', v => LINKS.includes(v as number), 32))
  const [spacing, setSpacing] = useState(() => saved('lsd.net3d.spacing', v => typeof v === 'number' && v >= 0.5 && v <= 2, 1))
  const [cam, setCam] = useState<Cam>('front')
  // the selected neuron survives leaving the page (e.g. a trip to the Weights page and back) while the debugger
  // stays on the same step; a step taken meanwhile, or a new run, starts with no selection
  const stepKey = `${session.generated.length}:${session.cursor}`
  const [sel, setSelState] = useState<Sel | null>(() => { const k = selByRun.get(session); return k && k.step === stepKey ? k.sel : null })
  const [hist, setHist] = useState<Sel[]>(() => histByRun.get(session) ?? [])
  const setSel = (v: Sel | null, fromHistory = false) => {
    setSelState(v)
    // selecting anything other than the carried pin ends the carrying
    if (!v || !carry.current || !samePin(carry.current, v)) carry.current = null
    if (!v) { selByRun.delete(session); return }
    selByRun.set(session, { sel: v, step: stepKey })
    // a pick from the list itself keeps the list in place, so its entries can be flipped through
    if (fromHistory) return
    // newest first; picking a neuron again moves it to the top instead of adding a duplicate
    const next = [v, ...hist.filter(h => h.layer !== v.layer || h.neuron !== v.neuron)].slice(0, HIST_MAX)
    histByRun.set(session, next); setHist(next)
  }
  const clearHist = () => { histByRun.set(session, []); setHist([]) }
  // pins and the focused block belong to the model (same neuron ids in every run)
  const pinKey = `${m.arch.id}.${cfg.nLayer}x${cfg.nInner}`
  const pins = usePins(pinKey)
  const [focus, setFocusState] = useState<number | null>(() => focusByModel.get(pinKey) ?? null)
  const setFocus = (l: number | null) => { setFocusState(l); if (l === null) focusByModel.delete(pinKey); else focusByModel.set(pinKey, l) }
  // 2D Select: one floor turned to face the camera; Esc goes back to 3D
  const [flat, setFlat] = useState<number | null>(null)
  useEffect(() => {
    const wv = winOf(host.current)
    if (flat === null) return
    const f = (e: KeyboardEvent) => { if (e.key === 'Escape' && !(e.target instanceof HTMLInputElement)) setFlat(null) }
    wv.addEventListener('keydown', f)
    return () => wv.removeEventListener('keydown', f)
  }, [flat])
  const focusRef = useRef(setFocus)
  focusRef.current = (l: number | null) => setFocus(l === focus ? null : l)
  useEffect(() => { setHist(histByRun.get(session) ?? []) }, [session])
  // stepping inside this view keeps the selection: remember the step it now belongs to
  useEffect(() => { if (sel) selByRun.set(session, { sel, step: stepKey }) }, [session, sel, stepKey])
  const set = <T,>(key: string, f: (v: T) => void) => (v: T) => { f(v); store(key, v) }

  const v = session.version
  const step = session.current
  const net = useMemo(() => buildNet(session), [session, v]) // eslint-disable-line react-hooks/exhaustive-deps
  const links = useMemo(() => (sel ? neuronLinks(session, sel.layer, sel.neuron, nLinks) : null), [session, v, sel, nLinks]) // eslint-disable-line react-hooks/exhaustive-deps
  const pinsDrawn = useMemo(() => pins.map(p => ({ layer: p.layer, neuron: p.neuron, color: p.color, links: p.show ? neuronLinks(session, p.layer, p.neuron, nLinks) : null })), [session, v, pins, nLinks]) // eslint-disable-line react-hooks/exhaustive-deps
  const offHeads = useMemo(() => Array.from({ length: cfg.nLayer }, (_, l) => Array.from({ length: cfg.nHead }, (_, h) => session.ablation.head(l, h))), [session, cfg])
  const opTitle = step ? opInfo(step.kind, m.arch.id).title : ''
  const curFloor = net.floors.findIndex(f => f.state === 'current')
  // the block summarised on the right: the one being computed, or the last finished one
  const shownLayer = curFloor >= 0 ? curFloor : (() => { for (let l = cfg.nLayer - 1; l >= 0; l--) if (net.floors[l].mlp) return l; return 0 })()
  // Most active neurons: the block picked in the card, or (null) the block summarised above
  const [litPick, setLitPick] = useState<number | null>(null)
  // neurons a pin action could not pin because the list was full; a notice next to the mouse offers to make room
  const [pinLeft, setPinLeft] = useState<Sel[]>([])
  // where the last pointer press was (viewport), so the notice opens where the pin was tried
  const lastPress = useRef<{ x: number; y: number; t: number } | null>(null)
  const [pinAt, setPinAt] = useState<{ x: number; y: number } | null>(null)
  useEffect(() => {
    const wv = winOf(host.current)
    const down = (e: PointerEvent) => { lastPress.current = { x: e.clientX, y: e.clientY, t: performance.now() } }
    wv.addEventListener('pointerdown', down, true)
    return () => wv.removeEventListener('pointerdown', down, true)
  }, [])
  // light the card's neurons up in the tower; the row under the mouse glows brighter
  const [litGlow, setLitGlow] = useState(() => saved('lsd.net3d.glow', v => typeof v === 'boolean', true))
  const [litHot, setLitHot] = useState<number | null>(null)
  // following: the block being computed once its MLP has run, else the last block whose MLP has (so the list is
  // never empty while the tower already glows below)
  const litAuto = net.floors[shownLayer]?.mlp ? shownLayer : (() => { for (let l = shownLayer - 1; l >= 0; l--) if (net.floors[l].mlp) return l; return shownLayer })()
  const litLayer = litPick !== null && litPick < cfg.nLayer ? litPick : litAuto
  const litMlp = net.floors[litLayer]?.mlp ?? null
  const lit = useMemo(() => (litMlp ? litNeurons(litMlp, 1, LIT_TOP) : null), [litMlp])
  // every computed block lights up its own top neurons in the tower, so the light builds up as the blocks finish
  const glowFloors = useMemo(() => net.floors.flatMap((f, l) => (f.mlp ? [{ layer: l, neurons: litNeurons(f.mlp, 1, GLOW_TOP).top.map(x => x.i) }] : [])), [net])
  const tokNo = (step?.tokenIndex ?? session.generated.length) + 1
  const qTok = showToken(m.tokens[net.pos] ?? 0)

  const host = useRef<HTMLDivElement>(null)
  const scene = useRef<NetTowerScene | null>(null)
  const isPinned = (x: Sel) => pins.some(p => samePin(p, x))
  // the pin the keyboard carries along (see moveRef): the one just placed here, until the selection moves away
  // from it some other way. Pins the selection merely passes over stay where they are.
  const carry = useRef<Sel | null>(null)
  const togglePin = (x: Sel) => {
    if (isPinned(x)) { removePin(pinKey, x); carry.current = null; return }
    tryPins([x])
  }
  /** Pin what fits; what does not goes to the full-list notice, which can remove the oldest pins to make room. */
  const tryPins = (list: Sel[]) => {
    const left = addPins(pinKey, list)
    setPinLeft(left)
    // a mouse action opens the notice at the mouse; a key press (no recent press) opens it over the tower
    const lp = lastPress.current
    setPinAt(lp && performance.now() - lp.t < 1500 ? { x: lp.x, y: lp.y } : null)
    // a single pin just placed travels with Shift+arrows
    carry.current = list.length === 1 && left.length === 0 && getPins(pinKey).some(p => samePin(p, list[0])) ? list[0] : null
  }
  const makeRoomFor = (left: Sel[]) => {
    makeRoom(pinKey, left)
    setPinLeft([])
    if (left.length === 1) carry.current = left[0]
  }
  // right-click menu at the cursor: what was under it (a block, and a neuron when it was one) and where, in the
  // canvas's pixels
  const [menu, setMenu] = useState<{ x: number; y: number; layer: number; neuron: number | null } | null>(null)
  const pickRef = useRef<(hit: Hit | null) => void>(() => {})
  const doubleRef = useRef<(hit: Hit | null) => void>(() => {})
  const menuRef = useRef<(hit: Hit | null, at: { x: number; y: number }) => void>(() => {})
  const selPinRef = useRef<() => void>(() => {})
  // a step redraws the tower under the menu: close it
  useEffect(() => { setMenu(null) }, [session.version])
  /** The MLP neuron of a hit, or null for anything else. */
  const neuronOf = (hit: Hit | null): Sel | null => (hit && hit.sheet !== undefined && hit.sheet >= 0 && hit.col === PART_CODE.mlp ? { layer: hit.sheet, neuron: hit.pos } : null)
  // a double-click pins the neuron (its first click has already selected it), or takes its pin off
  doubleRef.current = hit => {
    const x = neuronOf(hit)
    if (!x) { pickRef.current(hit); return }
    setSel(x)
    togglePin(x)
  }
  menuRef.current = (hit, at) => {
    if (!hit || hit.sheet === undefined || hit.sheet < 0) { setMenu(null); return }
    const x = neuronOf(hit)
    // the menu's neuron is also selected, so its connections and label show while the menu is open
    if (x) setSel(x)
    setMenu({ ...at, layer: hit.sheet, neuron: x ? x.neuron : null })
  }
  selPinRef.current = () => { if (sel) togglePin(sel) }
  pickRef.current = (hit: Hit | null) => {
    setMenu(null)
    if (!hit || hit.sheet === undefined || hit.sheet < 0) return
    const l = hit.sheet, f = net.floors[l]
    if (hit.col === PART_CODE.mlp) { setSel({ layer: l, neuron: hit.pos }); return }
    // a part not computed yet: run the debugger to it
    if (f?.state === 'pending' && !session.running) session.runTo(l, hit.col === PART_CODE.attn ? 'attn' : 'resid2')
  }
  useEffect(() => {
    if (!host.current) return
    try {
      scene.current = new NetTowerScene(host.current, hit => pickRef.current(hit))
      scene.current.onBlockLabel = l => focusRef.current(l)
      scene.current.onFlat = l => setFlat(l)
      scene.current.onDouble = hit => doubleRef.current(hit)
      scene.current.onMenu = (hit, at) => menuRef.current(hit, at)
      scene.current.onSelPin = () => selPinRef.current()
      log.debug('kv3d', '3D Neural net view created')
    } catch (e) {
      log.error('kv3d', 'WebGL is not available, the 3D view cannot be drawn', e)
    }
    return () => { scene.current?.dispose(); scene.current = null }
  }, [])
  useEffect(() => { scene.current?.setDrag(drag) }, [drag])
  useEffect(() => {
    scene.current?.update({
      net, nHead: cfg.nHead, nEmbd: cfg.nEmbd, nInner: cfg.nInner, offHeads, links, shared, spacing, follow, opTitle,
      candLabels: (net.candidates ?? []).map(c => showToken(c.id)), pins: pinsDrawn, focus,
      flatAt: focus ?? sel?.layer ?? null, flat,
      selPin: sel && isPinned(sel) ? 'on' : pins.length >= PIN_MAX ? 'full' : 'off',
      glow: litGlow ? { floors: glowFloors, card: litLayer, hot: litHot === null ? null : { neuron: litHot, rank: lit ? lit.top.findIndex(x => x.i === litHot) + 1 : 0 } } : null,
    })
  }, [net, links, pinsDrawn, pins, focus, sel, flat, litGlow, glowFloors, litLayer, litHot, lit, shared, spacing, follow, opTitle, offHeads, cfg, t]) // eslint-disable-line react-hooks/exhaustive-deps
  // entry being edited in place: 'p:<i>' for a pin, 'h:<i>' for a recent selection
  const [editing, setEditing] = useState<string | null>(null)
  // Shift+arrows (Alt+arrows too) move the selected neuron, and its pin if it has one, to the next neuron on the
  // grid; Shift+PageUp / PageDown to the same neuron one block up or down. Neurons are small in 3D: pin near the
  // target with the mouse, then walk the pin there. Caught before the debugger's arrow keys, which step otherwise.
  const moveRef = useRef<(dir: PinStep) => boolean>(() => false)
  moveRef.current = dir => {
    if (!sel) return false
    const cur = getPins(pinKey)
    // only a pin just placed on the selection travels with it (jumping over other pins); otherwise only the
    // selection moves, and it may stop on a pin, which stays put
    const c = carry.current
    const i = c && samePin(c, sel) ? cur.findIndex(p => samePin(p, sel)) : -1
    const next = stepNeuron(sel, dir, cfg.nLayer, cfg.nInner, gridShape(cfg.nInner)[0], x => i >= 0 && cur.some(p => samePin(p, x)))
    if (!next) return true
    if (i >= 0) { setPins(pinKey, cur.map((q, j) => (j === i ? { ...q, layer: next.layer, neuron: next.neuron } : q))); carry.current = next }
    else carry.current = null
    setSel(next, true)
    return true
  }
  useEffect(() => {
    const wv = winOf(host.current)
    const DIR: Record<string, PinStep> = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down', PageUp: 'blockUp', PageDown: 'blockDown' }
    const f = (e: KeyboardEvent) => {
      const dir = DIR[e.key]
      if (!dir || !(e.shiftKey || e.altKey) || e.ctrlKey || e.metaKey) return
      const tgt = e.target as HTMLElement | null
      if (tgt && (tgt.tagName === 'TEXTAREA' || tgt.tagName === 'SELECT' || tgt.isContentEditable || (tgt.tagName === 'INPUT' && !['checkbox', 'radio', 'range', 'button'].includes((tgt as HTMLInputElement).type)))) return
      // Alt+← / → would also take the browser back or forward, leaving the app: never let it through here
      if (e.altKey) e.preventDefault()
      if (moveRef.current(dir)) { e.preventDefault(); e.stopImmediatePropagation() }
    }
    wv.addEventListener('keydown', f, true)
    return () => wv.removeEventListener('keydown', f, true)
  }, [])
  const editPin = (i: number, x: Sel): string | null => {
    const cur = getPins(pinKey)
    if (cur.some((q, j) => j !== i && samePin(q, x))) return tn.editDup
    setPins(pinKey, cur.map((q, j) => (j === i ? { ...q, layer: x.layer, neuron: x.neuron } : q)))
    setEditing(null); setSel(x, true)
    return null
  }
  const editHist = (i: number, x: Sel): string | null => {
    // the edited entry takes the new neuron; another entry already holding it is dropped
    const next = hist.map((h, j) => (j === i ? x : h)).filter((h, j) => j === i || !samePin(h, x))
    histByRun.set(session, next); setHist(next)
    setEditing(null); setSel(x, true)
    return null
  }
  const editBtn = (id: string) => <button className="lnk kv3d-editbtn" onClick={() => setEditing(id)} title={tn.edit}>✎</button>
  const pinOf = (x: Sel) => pins.find(p => samePin(p, x))
  const pinBtn = (x: Sel, big = false) => {
    const on = isPinned(x), full = !on && pins.length >= PIN_MAX
    return <button className={(big ? 'bt kv3d-tool' : 'lnk kv3d-pinbtn') + (on ? ' on' : '')} onClick={() => togglePin(x)}
      title={on ? tn.unpin : full ? tn.pinFull(PIN_MAX) : tn.pin}>{on ? tn.unpin : tn.pin}</button>
  }

  const toggle = (label: string, val: boolean, setV: (b: boolean) => void) => <label className="kv3d-tog"><span>{label}</span><input type="checkbox" checked={val} onChange={e => setV(e.target.checked)} /></label>
  const points = cfg.nLayer * (cfg.nInner + cfg.nEmbd + cfg.nHead) + cfg.nEmbd

  return (
    <div className="kv3d">
      {/* left: how the tower is drawn, where the debugger is, and finding a neuron by number; the right column is
          kept for the cards about neurons (selection, pins, experiments, most active) */}
      <div className="kv3d-left">
      <aside className="pn kv3d-side">
        <p className="h">{tn.follow}</p>
        {toggle(tn.followCam, follow, set('lsd.net3d.follow', setFollow))}
        <p className="h">{tn.colors}</p>
        {toggle(tn.sameScale, shared, set('lsd.net3d.shared', setShared))}
        <p className="h">{tn.lines}</p>
        <div className="kv3d-heads">{LINKS.map(n => <button key={n} className={nLinks === n ? 'on' : ''} onClick={() => set('lsd.net3d.links', setNLinks)(n)}>{n}</button>)}</div>
        <p className="h">{tn.focus}</p>
        <select className="kv3d-select" value={focus ?? -1} onChange={e => setFocus(+e.target.value < 0 ? null : +e.target.value)}>
          <option value={-1}>{tn.focusAll}</option>
          {Array.from({ length: cfg.nLayer }, (_, l) => <option key={l} value={l}>{tn.focusUpTo(l)}</option>)}
        </select>
        <p className="muted small">{tn.focusHelp}</p>
        <p className="h">{tn.spacing}</p>
        <input type="range" min={0.5} max={2} step={0.25} value={spacing} className="kv3d-range" onChange={e => set('lsd.net3d.spacing', setSpacing)(+e.target.value)} />
        <details className="kv3d-howto">
          <summary>{tn.howTo}</summary>
          <p className="muted small">{tn.help(drag === 'move')}</p>
        </details>
      </aside>
      {step && <MiniNetwork session={session} step={step} openNetwork={openNetwork} />}
      <FindNeuron nLayer={cfg.nLayer} nInner={cfg.nInner} onSelect={x => setSel(x)} onPin={x => tryPins([x])} pinFull={pins.length >= PIN_MAX} />
      </div>

      <section className="kv3d-stage">
        <div className={"kv3d-title" + (flat !== null ? " flat" : "")}>
          <div className="kv3d-cam">
            {flat !== null && <button className="on kv3d-back3d" onClick={() => setFlat(null)}>{tn.flatBack}</button>}
            {flat === null && <>
            <span className="lbl">{t.filter.drag}</span>
            {(['move', 'rotate'] as Drag[]).map(d => <button key={d} className={drag === d ? 'on' : ''} onClick={() => set('lsd.net3d.drag', setDrag)(d)}
              title={d === 'move' ? t.filter.moveTitle : t.filter.rotateTitle}>{d === 'move' ? t.filter.move : t.filter.rotate}</button>)}
            <span className="sep" />
            {(['front', 'side', 'top'] as Cam[]).map(c => <button key={c} className={cam === c ? 'on' : ''} onClick={() => { setCam(c); scene.current?.view(c) }}
              title={c === 'front' ? tn.frontTitle : undefined}>{c === 'front' ? tn.whole : t.filter.cams[c]}</button>)}
            </>}
          </div>
          <h2>{tn.title(<em>“{qTok}”</em>, tokNo)}</h2>
          <p className="net3d-text">{tn.text(cfg.nHead, cfg.nEmbd, cfg.nInner, s => <b className="y">{s}</b>)}</p>
        </div>
        <div className="kv3d-canvas" ref={host} />
        {menu && <NetMenu menu={menu} host={host} onClose={() => setMenu(null)} items={(() => {
          const x = menu.neuron !== null ? { layer: menu.layer, neuron: menu.neuron } : null
          const on = x !== null && isPinned(x), full = !on && pins.length >= PIN_MAX
          const items: MenuItem[] = []
          if (x) items.push({ label: on ? tn.menuUnpin : tn.menuPin, note: full ? tn.pinFull(PIN_MAX) : undefined, run: () => togglePin(x) })
          items.push(focus === menu.layer ? { label: tn.unfocus, run: () => setFocus(null) } : { label: tn.focusThis(menu.layer), run: () => setFocus(menu.layer) })
          items.push(flat === menu.layer ? { label: tn.flatBack, run: () => setFlat(null) } : { label: tn.flatOpen(menu.layer), run: () => setFlat(menu.layer) })
          return items
        })()} title={menu.neuron !== null ? tn.blockNeuron(menu.layer, menu.neuron) : tn.block(menu.layer)} />}
        {pinLeft.some(x => !isPinned(x)) && (() => {
          const left = pinLeft.filter(x => !isPinned(x))
          return <PinFullPop at={pinAt} doc={host.current?.ownerDocument ?? document} onClose={() => setPinLeft([])}>
            <p>{tn.litSkipped(left.length, PIN_MAX)}</p>
            <div><button className="bt" onClick={() => makeRoomFor(left)}>{tn.litMakeRoom(left.length)}</button>
              <button className="lnk" onClick={() => setPinLeft([])}>{tn.litKeep}</button></div>
          </PinFullPop>
        })()}
        <div className="kv3d-legend"><span className="sc"><span>{tn.neg}</span><i /><span>{tn.pos}</span></span><span className="g">{tn.grey}</span></div>
      </section>

      <aside className="kv3d-right">
        <Selected links={links} sel={sel} session={session} onClear={() => setSel(null)} openWeight={openWeight}
          tools={sel && <div className="kv3d-seltools">{pinBtn(sel, true)}
            <button className={'bt kv3d-tool' + (focus === sel.layer ? ' on' : '')} onClick={() => setFocus(focus === sel.layer ? null : sel.layer)}>{focus === sel.layer ? tn.unfocus : tn.focusThis(sel.layer)}</button>
            <button className={'bt kv3d-tool' + (flat === sel.layer ? ' on' : ' flat')} onClick={() => setFlat(flat === sel.layer ? null : sel.layer)}>{flat === sel.layer ? tn.flatBack : tn.flatOpen(sel.layer)}</button>
            <p className="muted small kv3d-keyhint">{tn.keyHint}</p></div>} />
        {pins.length > 0 && <div className="pn kv3d-card">
          <p className="h">{tn.pins(pins.length, PIN_MAX)} <button className="lnk" onClick={() => setPins(pinKey, [])} title={tn.pinsClear}>×</button></p>
          {pins.map((p, i) => {
            const on = sel !== null && samePin(sel, p)
            const val = net.floors[p.layer]?.mlp?.[p.neuron]
            return <div key={`${p.layer}:${p.neuron}`} className="kv kv3d-pinrow">
              <input type="checkbox" checked={p.show} title={tn.pinShow} style={{ accentColor: p.color }}
                onChange={e => setPins(pinKey, getPins(pinKey).map(q => (samePin(q, p) ? { ...q, show: e.target.checked } : q)))} />
              <i className="sw" style={{ background: p.color }} />
              {editing === `p:${i}`
                ? <CoordEdit at={p} nLayer={cfg.nLayer} nInner={cfg.nInner} onApply={x => editPin(i, x)} onCancel={() => setEditing(null)} />
                : <><button className={'lnk mn' + (on ? ' hot' : '')} onClick={() => setSel(p, true)} title={tn.showLinks}>{tn.blockNeuron(p.layer, p.neuron)}</button>{editBtn(`p:${i}`)}
                  <span className="mn val" title={tn.pinValue}>{val === undefined ? '–' : fmt(val)}</span></>}
              <button className="lnk" onClick={() => removePin(pinKey, p)} title={tn.unpin}>×</button>
            </div>
          })}
          <div className="cap">{tn.pinCap}</div>
        </div>}
        <PinLab session={session} pins={pins} />
        {hist.length > 0 && <div className="pn kv3d-card">
          <p className="h">{tn.history} <button className="lnk" onClick={clearHist} title={tn.historyClear}>×</button></p>
          {hist.map((h, k) => {
            const on = sel?.layer === h.layer && sel?.neuron === h.neuron
            const val = net.floors[h.layer]?.mlp?.[h.neuron]
            const pin = pinOf(h)
            return <div key={`${h.layer}:${h.neuron}`} className="kv"><b>{k + 1}{pin && <i className="sw" style={{ background: pin.color }} />}</b>
              {editing === `h:${k}`
                ? <CoordEdit at={h} nLayer={cfg.nLayer} nInner={cfg.nInner} onApply={x => editHist(k, x)} onCancel={() => setEditing(null)} />
                : <span><button className={'lnk mn' + (on ? ' hot' : '')} onClick={() => setSel(h, true)} title={tn.showLinks}>
                  {tn.blockNeuron(h.layer, h.neuron)}{val !== undefined ? ` · ${fmt(val)}` : ''}</button>{editBtn(`h:${k}`)} {pinBtn(h)}</span>}</div>
          })}
          <div className="cap">{tn.historyCap(HIST_MAX)}</div>
        </div>}
        <div className="pn kv3d-card kv3d-lit">
          <p className="h">{tn.litTitle}</p>
          <select className="kv3d-select" value={litPick ?? -1} onChange={e => setLitPick(+e.target.value < 0 ? null : +e.target.value)}>
            <option value={-1}>{tn.litAuto(litAuto)}</option>
            {Array.from({ length: cfg.nLayer }, (_, l) => <option key={l} value={l}>{tn.block(l)}</option>)}
          </select>
          {lit ? <>
            {toggle(tn.litGlow, litGlow, set('lsd.net3d.glow', setLitGlow))}
            <div className="kv"><b>{tn.litCount}</b><span className="mn">{lit.count.toLocaleString()} / {cfg.nInner.toLocaleString()}</span></div>
            {lit.top.map((x, k) => {
              const at = { layer: litLayer, neuron: x.i }, pin = pinOf(at), on = sel !== null && samePin(sel, at)
              return <div key={x.i} className={'kv kv3d-litrow' + (litGlow && litHot === x.i ? ' hot' : '')}
                onMouseEnter={() => setLitHot(x.i)} onMouseLeave={() => setLitHot(h => (h === x.i ? null : h))}><b>{tn.rank(k + 1)}{pin && <i className="sw" style={{ background: pin.color }} />}</b>
                <span><button className={'lnk mn' + (on ? ' hot' : '')} onClick={() => setSel(at)} title={tn.showLinks}>#{x.i} · {fmt(x.v)}</button> {pinBtn(at)}</span></div>
            })}
            {(() => {
              const want = lit.top.slice(0, LIT_PIN).map(x => ({ layer: litLayer, neuron: x.i })).filter(x => !isPinned(x))
              // a full list does not disable the button: it pins what fits and says what did not
              return <button className="bt kv3d-tool kv3d-littop" disabled={want.length === 0}
                title={want.length === 0 ? tn.litPinnedAll(LIT_PIN) : undefined}
                onClick={() => tryPins(want)}>{tn.litPinTop(LIT_PIN)}</button>
            })()}
            <div className="cap">{tn.litCap(LIT_TOP)}</div>
          </> : <p className="muted">{tn.mlpWait}</p>}
        </div>
        <div className="pn kv3d-card">
          <p className="h">{tn.drawn}</p>
          <div className="kv"><b>{tn.points}</b><span className="mn">{points.toLocaleString()}</span></div>
          <div className="kv"><b>{tn.weightsAll}</b><span className="mn">{m.w.totalParams().toLocaleString()}</span></div>
          <div className="kv"><b>{tn.linesDrawn}</b><span className="mn">{links ? `${links.inputs.length} + ${links.outputs.length}` : '0'}</span></div>
          <div className="cap">{tn.drawnCap}</div>
        </div>
        <div className="pn kv3d-card">
          <p className="h">{t.filter.candidates}</p>
          {net.candidates
            ? net.candidates.map(c => <div key={c.id} className="kv"><b className={'mn' + (net.chosen === c.id ? ' hot' : '')}>“{showToken(c.id)}”{net.chosen === c.id ? ' ✓' : ''}</b><span className="mn">{(c.p * 100).toFixed(1)}%</span></div>)
            : <p className="muted">{t.filter.candWait}</p>}
          <button className="bt kv3d-open" onClick={onOpenDebugger} title={t.filter.openTitle}>{t.filter.open}</button>
        </div>
      </aside>
    </div>
  )
}

interface MenuItem { label: string; run: () => void; disabled?: boolean; note?: string }

/**
 * The right-click menu, opened at the cursor and kept inside the canvas. It closes on a choice, a press anywhere
 * else, the wheel, Esc (before Esc leaves 2D Select) and a resize.
 */
function NetMenu({ menu, host, items, title, onClose }: { menu: { x: number; y: number }; host: RefObject<HTMLDivElement | null>; items: MenuItem[]; title: string; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null)
  const [at, setAt] = useState<{ left: number; top: number } | null>(null)
  useLayoutEffect(() => {
    const h = host.current, b = box.current
    if (!h || !b) return
    const W = h.clientWidth, H = h.clientHeight, w = b.offsetWidth, ht = b.offsetHeight
    // open to the right of and below the cursor, flipped where that would leave the canvas
    const left = menu.x + w + 8 > W ? Math.max(4, menu.x - w) : menu.x + 2
    const top = menu.y + ht + 8 > H ? Math.max(4, menu.y - ht) : menu.y + 2
    setAt({ left: left + h.offsetLeft, top: top + h.offsetTop })
    b.querySelector<HTMLButtonElement>('button:not(:disabled)')?.focus({ preventScroll: true })
  }, [menu, host])
  useEffect(() => {
    const wv = winOf(host.current)
    const down = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) onClose() }
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopImmediatePropagation(); onClose() } }
    const close = () => onClose()
    wv.addEventListener('pointerdown', down, true)
    wv.addEventListener('keydown', key, true)
    wv.addEventListener('wheel', close, true)
    wv.addEventListener('resize', close)
    return () => {
      wv.removeEventListener('pointerdown', down, true)
      wv.removeEventListener('keydown', key, true)
      wv.removeEventListener('wheel', close, true)
      wv.removeEventListener('resize', close)
    }
  }, [onClose])
  return (
    <div ref={box} className="kv3d-menu" role="menu" style={at ? { left: at.left, top: at.top } : { left: 0, top: 0, visibility: 'hidden' }}
      onContextMenu={e => e.preventDefault()}>
      <div className="mh">{title}</div>
      {items.map((it, i) => <div key={i}>
        <button type="button" role="menuitem" disabled={it.disabled} onClick={() => { it.run(); onClose() }}>{it.label}</button>
        {it.note && <div className="note">{it.note}</div>}
      </div>)}
    </div>
  )
}

/** The pin-list-full notice: next to the mouse when a click tried to pin (flipped to stay on screen), else over
 *  the tower. Closes on a choice, Esc or a press outside it. */
function PinFullPop({ at, doc, onClose, children }: { at: { x: number; y: number } | null; doc: Document; onClose: () => void; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null)
  useLayoutEffect(() => {
    const b = box.current
    if (!b || !at) { setPos(null); return }
    const bw = winOf(b), W = bw.innerWidth, H = bw.innerHeight, w = b.offsetWidth, h = b.offsetHeight
    const left = at.x + 12 + w > W - 8 ? Math.max(8, at.x - 12 - w) : at.x + 12
    const top = at.y + 12 + h > H - 8 ? Math.max(8, at.y - 12 - h) : at.y + 12
    setPos({ left, top })
    b.querySelector<HTMLButtonElement>('button')?.focus({ preventScroll: true })
  }, [at])
  useEffect(() => {
    const wv = doc.defaultView ?? window
    // listen from the next frame, so the press that opened it does not close it
    let on = false
    const id = wv.requestAnimationFrame(() => { on = true })
    const down = (e: PointerEvent) => { if (on && !box.current?.contains(e.target as Node)) onClose() }
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopImmediatePropagation(); onClose() } }
    wv.addEventListener('pointerdown', down, true)
    wv.addEventListener('keydown', key, true)
    return () => { wv.cancelAnimationFrame(id); wv.removeEventListener('pointerdown', down, true); wv.removeEventListener('keydown', key, true) }
  }, [onClose, doc])
  const style = at ? (pos ? { position: 'fixed' as const, left: pos.left, top: pos.top } : { position: 'fixed' as const, left: 0, top: 0, visibility: 'hidden' as const }) : undefined
  const el = <div ref={box} className={'kv3d-litfull kv3d-pinfull' + (at ? ' atmouse' : '')} role="alertdialog" style={style}>{children}</div>
  // at the mouse it is fixed to the window, outside the stage (which clips and contains its children); in the window
  // the view lives in (a pop-out has its own document)
  return at ? createPortal(el, doc.body) : el
}

/** Select or pin a neuron by its block and number, for neurons hard to reach with the mouse. */
function FindNeuron({ nLayer, nInner, onSelect, onPin, pinFull }: { nLayer: number; nInner: number; onSelect: (x: Sel) => void; onPin: (x: Sel) => void; pinFull: boolean }) {
  const tn = useT().net3d
  const [text, setText] = useState('')
  // an example inside this model's ranges (GPT-2 has 3072 neurons per block, SmolLM2 1536)
  const exB = Math.min(7, nLayer - 1), exN = nInner > 2666 ? 2666 : Math.floor(nInner * 0.78)
  const r = text.trim() ? parseCoord(text, nLayer, nInner) : null
  const ok = r !== null && typeof r === 'object'
  const go = (f: (x: Sel) => void) => { if (r && typeof r === 'object') f(r) }
  return (
    <div className="pn kv3d-card">
      <p className="h">{tn.find}</p>
      <p className="muted small kv3d-findhint">{tn.findHint(exB, exN, nLayer, nInner)}</p>
      <form className="kv3d-find" onSubmit={e => { e.preventDefault(); go(onSelect) }}>
        <input type="text" className="mn" value={text} onChange={e => setText(e.target.value)} placeholder={`${exB} ${exN}`} aria-label={tn.find} />
        <button className="bt" type="submit" disabled={!ok}>{tn.findGo}</button>
        <button className="bt" type="button" disabled={!ok} onClick={() => go(onPin)} title={pinFull ? tn.pinFull(PIN_MAX) : undefined}>{tn.pin}</button>
      </form>
      {r === 'format' && <p className="small kv3d-finderr">{tn.findFormat}</p>}
      {r === 'range' && <p className="small kv3d-finderr">{tn.findRange(nLayer, nInner)}</p>}
    </div>
  )
}

/** In-place editor of an entry's block and number: Enter applies, Esc or leaving the box cancels. */
function CoordEdit({ at, nLayer, nInner, onApply, onCancel }: { at: Sel; nLayer: number; nInner: number; onApply: (x: Sel) => string | null; onCancel: () => void }) {
  const tn = useT().net3d
  const [text, setText] = useState(`${at.layer} ${at.neuron}`)
  const [err, setErr] = useState('')
  const apply = () => {
    const r = parseCoord(text, nLayer, nInner)
    if (r === 'format') { setErr(tn.findFormat); return }
    if (r === 'range') { setErr(tn.findRange(nLayer, nInner)); return }
    const e = onApply(r)
    if (e) setErr(e)
  }
  return (
    <span className="kv3d-coordedit">
      <input type="text" className="mn" autoFocus value={text} onChange={e => { setText(e.target.value); setErr('') }} onBlur={onCancel}
        onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); apply() } else if (e.key === 'Escape') onCancel() }} aria-label={tn.edit} />
      {err && <span className="err">{err}</span>}
    </span>
  )
}

function Selected({ links, sel, session, onClear, openWeight, tools }: { links: NeuronLinks | null; sel: Sel | null; session: Session; onClear: () => void; openWeight?: (name: string, cell?: { r: number; c: number }) => void; tools?: ReactNode }) {
  const tn = useT().net3d
  if (!sel) return <div className="pn kv3d-card"><p className="h">{tn.selected}</p><p className="muted">{tn.clickNeuron}</p><p className="muted small kv3d-keyhint">{tn.keyHint}</p></div>
  const head = <><p className="h">{tn.selected} <button className="lnk" onClick={onClear} title={tn.clear}>×</button></p>{tools}</>
  if (!links) return (
    <div className="pn kv3d-card">{head}
      <div className="kv"><b>{tn.neuron}</b><span className="mn">{tn.blockNeuron(sel.layer, sel.neuron)}</span></div>
      <p className="muted small">{tn.notYet}</p>
      <button className="lnk" onClick={() => { if (!session.running) session.runTo(sel.layer, session.model.arch.neuronOp) }}>{tn.runTo(sel.layer)}</button>
    </div>)
  const gpt2 = session.model.arch.id === 'gpt2'
  const n = sel.neuron
  // the weights page opens on this neuron's row or column, at its strongest connection
  // (GPT-2 c_fc [d, ff] / c_proj [ff, d]; Llama gate_proj [ff, d] / down_proj [d, ff])
  const di = links.inputs[0]?.dim ?? 0, dout = links.outputs[0]?.dim ?? 0
  const inCell = gpt2 ? { r: di, c: n } : { r: n, c: di }
  const outCell = gpt2 ? { r: n, c: dout } : { r: dout, c: n }
  const row = (x: { dim: number; weight: number; value: number; contrib: number }, k: number, inp: boolean) => (
    <div key={k} className="kv"><b className="mn">{tn.dim(x.dim)}</b><span className="mn" title={inp ? tn.inTitle : tn.outTitle}>
      {fmt(x.weight)} × {fmt(x.value)} = <span className={x.contrib >= 0 ? 'hot' : 'cold'}>{fmt(x.contrib)}</span></span></div>)
  return (
    <div className="pn kv3d-card">
      {head}
      <div className="kv"><b>{tn.neuron}</b><span className="mn">{tn.blockNeuron(links.layer, n)}</span></div>
      <div className="kv"><b>{tn.value}</b><span className="mn hot">{links.act === null ? '–' : fmt(links.act)}</span></div>
      {links.pre && <div className="kv"><b>{gpt2 ? tn.preGelu : tn.preGateUp}</b><span className="mn">{links.pre.map(x => fmt(x)).join(' · ')}</span></div>}
      {links.off && <p className="kv3d-note">{tn.mlpOff}</p>}
      <p className="h">{tn.inputs(links.inputs.length)}</p>
      {links.inputs.slice(0, 5).map((x, k) => row(x, k, true))}
      <p className="h">{tn.outputs(links.outputs.length)}</p>
      {links.outputs.length ? links.outputs.slice(0, 5).map((x, k) => row(x, k, false)) : <p className="muted small">{tn.outWait}</p>}
      <div className="cap">{tn.linkCap(gpt2)}</div>
      {openWeight && <>
        <button className="lnk" onClick={() => openWeight(links.inWeight, inCell)}>{tn.openIn(links.inWeight, gpt2 ? `[:, ${n}]` : `[${n}, :]`)}</button><br />
        <button className="lnk" onClick={() => openWeight(links.outWeight, outCell)}>{tn.openIn(links.outWeight, gpt2 ? `[${n}, :]` : `[:, ${n}]`)}</button>
      </>}
    </div>
  )
}
