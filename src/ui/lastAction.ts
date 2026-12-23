// The user's last actions (clicks, changed values, step keys), shown at the bottom left of every page so a
// screenshot tells what was just done. One document-level listener reads the clicked control's own text,
// so no page has to report its actions. Each action is also written to the log (category 'action').
import { log } from '../log'
import { tr } from './i18n'
import { keyToCommand } from './stepKeys'

export interface Action { time: string; page: string; label: string; count: number }

const KEEP = 10
const MAX_LABEL = 40
let actions: Action[] = []
const listeners = new Set<() => void>()

/** Collapses whitespace and shortens long text, e.g. a button that holds a whole paragraph. */
export function cleanLabel(s: string | null | undefined, max = MAX_LABEL): string {
  const t = (s ?? '').replace(/\s+/g, ' ').trim()
  return t.length > max ? t.slice(0, max - 1) + '…' : t
}

/** Adds an action to the newest-first list; the same action again only raises its count (×2, ×3 …). */
export function pushAction(list: Action[], a: Omit<Action, 'count'>, keep = KEEP): Action[] {
  const top = list[0]
  if (top && top.page === a.page && top.label === a.label) return [{ ...a, count: top.count + 1 }, ...list.slice(1)]
  return [{ ...a, count: 1 }, ...list].slice(0, keep)
}

/** HH:MM:SS in local time */
function clock(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

export function recordAction(label: string) {
  if (!label) return
  const page = cleanLabel(document.querySelector('header.top nav button.on')?.textContent, 24)
  actions = pushAction(actions, { time: clock(), page, label })
  log.info('action', page ? `${page} › ${label}` : label)
  for (const l of listeners) l()
}

export const actionStore = {
  list: () => actions,
  subscribe: (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } },
}

/** Text that names a control: its aria-label, its visible text, its title, or a placeholder. */
function nameOf(el: Element): string {
  // a big button with a heading and a description: its first line is its name
  const lines = ((el as HTMLElement).innerText || el.textContent || '').split('\n').map(s => s.trim()).filter(Boolean)
  // … unless that line is only an icon such as ⏭
  const text = lines[0] && lines[0].length <= 2 && lines[1] ? `${lines[0]} ${lines[1]}` : lines[0]
  return cleanLabel(el.getAttribute('aria-label') || text || el.getAttribute('title') || el.getAttribute('placeholder') || '')
}

/** The label that goes with a form field: <label for>, a wrapping <label>, or the field's own name. */
function fieldName(el: HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement): string {
  const byFor = el.id ? document.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null
  const wrap = el.closest('label')
  let text = el.getAttribute('aria-label') || byFor?.textContent || ''
  if (!text && wrap) {
    // the wrapping label's first piece of text that is not the field itself (a hint often follows it)
    for (const n of Array.from(wrap.childNodes)) {
      if (n instanceof Element && (n === el || n.querySelector('input, select, textarea') || n.matches('input, select, textarea'))) continue
      const s = (n.textContent || '').trim()
      if (s) { text = s; break }
    }
  }
  return cleanLabel(text || el.getAttribute('title') || el.getAttribute('placeholder') || el.name, 30)
}

const CLICKABLE = 'button, a, summary, [role="button"], [role="tab"], [role="menuitem"], [role="option"]'
const FIELD_TYPES_ON_CLICK = new Set(['button', 'submit', 'reset'])

let down: { x: number; y: number } | null = null
function onDown(e: PointerEvent) { down = { x: e.clientX, y: e.clientY } }

function onClick(e: MouseEvent) {
  const t = e.target as Element | null
  if (!t || !(t instanceof Element)) return
  // checkboxes, radios, selects and sliders are reported by their change event, with the new value
  if (t.closest('input, select, textarea, option') && !(t instanceof HTMLInputElement && FIELD_TYPES_ON_CLICK.has(t.type))) return
  if (t.closest('label')?.querySelector('input, select')) return
  const d = tr().bar
  const c = t.closest(CLICKABLE)
  if (c) {
    if ((c as HTMLButtonElement).disabled) return
    const n = nameOf(c)
    recordAction(n ? d.actQuote(n) : d.actClick)
    return
  }
  if (t.closest('canvas')) {
    // a drag that turns or pans a 3D view ends in a click too: only a click that stayed in place counts
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) <= 5) recordAction(d.actCanvas)
    return
  }
  // a chart cell or a row with a tooltip
  const titled = t.closest('[title]')
  if (titled && titled !== document.body) {
    const n = cleanLabel(titled.getAttribute('title'))
    if (n) recordAction(tr().bar.actQuote(n))
  }
}

function onChange(e: Event) {
  const el = e.target
  const d = tr().bar
  if (el instanceof HTMLInputElement) {
    const name = fieldName(el)
    let value: string
    switch (el.type) {
      case 'checkbox': value = el.checked ? d.actOn : d.actOff; break
      case 'radio': value = cleanLabel(el.closest('label')?.textContent || el.value, 24); recordAction(value ? `◉ ${value}` : d.actClick); return
      case 'file': value = cleanLabel(el.files?.[0]?.name, 30); break
      case 'text': case 'search': case 'email': case 'url': case '': value = d.actTyped(el.value.length); break
      default: value = cleanLabel(el.value, 16) // range, number, color …
    }
    recordAction(name ? `${name} → ${value}` : value)
  } else if (el instanceof HTMLSelectElement) {
    const name = fieldName(el)
    const value = cleanLabel(el.selectedOptions[0]?.textContent || el.value, 24)
    recordAction(name ? `${name} → ${value}` : value)
  } else if (el instanceof HTMLTextAreaElement) {
    const name = fieldName(el)
    recordAction(name ? `${name} → ${d.actTyped(el.value.length)}` : d.actTyped(el.value.length))
  }
}

const ARROWS: Record<string, string> = { ArrowLeft: '←', ArrowRight: '→', ArrowUp: '↑', ArrowDown: '↓', Escape: 'Esc' }

function onKey(e: KeyboardEvent) {
  const t = e.target as HTMLElement | null
  const c = keyToCommand({ key: e.key, shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, altKey: e.altKey, metaKey: e.metaKey, targetTag: t?.tagName, targetType: (t as HTMLInputElement | null)?.type })
  if (c) recordAction(tr().bar.actKey((e.shiftKey ? 'Shift+' : '') + (ARROWS[e.key] ?? (e.key.length === 1 ? e.key.toUpperCase() : e.key))))
}

let started = false
/** Starts recording; called once from main.tsx. Capture phase, so it sees clicks a control stops from bubbling. */
export function startActionTracking() {
  if (started || typeof document === 'undefined') return
  started = true
  document.addEventListener('pointerdown', onDown, true)
  document.addEventListener('click', onClick, true)
  document.addEventListener('change', onChange, true)
  document.addEventListener('keydown', onKey, true)
}
