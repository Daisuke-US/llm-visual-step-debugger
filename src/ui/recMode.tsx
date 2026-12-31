// Recording mode (CR011): a switch in the top bar (and Alt+R) for lessons and screen recording. It only adds classes
// to the app's root element; CSS hides the machine meters, the version / commit / last actions line, the small grey
// helper text and the 3D "what a click does" hints, and the browser's hover tooltips can be suppressed. The model
// name, what is switched off or changed, warnings, errors and the "recalculating" notes stay. Experiments and
// settings are untouched. The choice is kept in this browser.
import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { useT } from './i18n'
import { log } from '../log'

export interface RecState { on: boolean; noTips: boolean; big: boolean }
const KEY = 'lsd.rec'

function load(): RecState {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Partial<RecState> | null
    return { on: !!v?.on, noTips: v?.noTips !== false, big: !!v?.big }
  } catch { return { on: false, noTips: true, big: false } }
}

let state: RecState = load()
const listeners = new Set<() => void>()
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } }
const get = () => state

export function setRec(p: Partial<RecState>) {
  state = { ...state, ...p }
  try { localStorage.setItem(KEY, JSON.stringify(state)) } catch { /* no storage */ }
  if ('on' in p) log.info('ui', `Recording mode: ${state.on ? 'on' : 'off'}`)
  for (const fn of listeners) fn()
}

export function useRec(): RecState { return useSyncExternalStore(subscribe, get, get) }

/** Classes for the app's root element. */
export function recClass(r: RecState): string {
  return r.on ? ' rec' + (r.noTips ? ' rec-notips' : '') + (r.big ? ' rec-big' : '') : ''
}

/**
 * While tooltips are suppressed, a title is moved to data-rec-title as the mouse reaches its element (so the browser
 * has nothing to show), and every moved title is put back when suppression ends. Works per document (pop-outs too).
 */
export function useTooltipSuppression(doc: Document, active: boolean) {
  useEffect(() => {
    if (!active) return
    const hide = (e: Event) => {
      let el = e.target as Element | null
      while (el && el !== doc.documentElement) {
        const t = el.getAttribute('title')
        if (t !== null) { el.setAttribute('data-rec-title', t); el.removeAttribute('title') }
        el = el.parentElement
      }
    }
    doc.addEventListener('mouseover', hide, true)
    doc.addEventListener('focusin', hide, true)
    return () => {
      doc.removeEventListener('mouseover', hide, true)
      doc.removeEventListener('focusin', hide, true)
      doc.querySelectorAll('[data-rec-title]').forEach(el => {
        if (!el.hasAttribute('title')) el.setAttribute('title', el.getAttribute('data-rec-title')!)
        el.removeAttribute('data-rec-title')
      })
    }
  }, [doc, active])
}

/** Alt+R switches recording mode on and off. */
export function useRecKey(win: Window) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey && (e.key === 'r' || e.key === 'R' || e.code === 'KeyR')) { e.preventDefault(); setRec({ on: !state.on }) }
    }
    win.addEventListener('keydown', onKey)
    return () => win.removeEventListener('keydown', onKey)
  }, [win])
}

/** The switch in the top bar, and a small menu (▾) with two options: suppress tooltips, larger numbers. */
export function RecSwitch() {
  const r = useRec()
  const tr = useT().rec
  const [menu, setMenu] = useState(false)
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (!menu) return
    const doc = ref.current?.ownerDocument
    const close = (e: Event) => { if (!ref.current?.contains(e.target as Node)) setMenu(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setMenu(false) }
    doc?.addEventListener('pointerdown', close)
    doc?.addEventListener('keydown', esc)
    return () => { doc?.removeEventListener('pointerdown', close); doc?.removeEventListener('keydown', esc) }
  }, [menu])
  return (
    <span className="recsw" ref={ref}>
      <button className={'bt small-bt recbtn' + (r.on ? ' on' : '')} aria-pressed={r.on} aria-label={tr.label} title={tr.title} onClick={() => setRec({ on: !r.on })}>
        <span className="dot" aria-hidden="true" /><span className="w">{tr.label}</span>
      </button>
      <button className="bt small-bt recmore" aria-expanded={menu} aria-label={tr.options} title={tr.options} onClick={() => setMenu(m => !m)}>▾</button>
      {menu && (
        <span className="recmenu" role="group" aria-label={tr.options}>
          <label title={tr.noTipsTitle}><input type="checkbox" checked={r.noTips} onChange={e => setRec({ noTips: e.target.checked })} />{tr.noTips}</label>
          <label title={tr.bigTitle}><input type="checkbox" checked={r.big} onChange={e => setRec({ big: e.target.checked })} />{tr.big}</label>
          <span className="hint">{tr.optionsNote}</span>
        </span>
      )}
    </span>
  )
}
