// Pop-out windows: a page of the app shown in its own browser window, next to the main window (on a second monitor,
// for example). The pop-out is an empty same-origin window that the main window's React app renders into through a
// portal, so every window shows the same loaded model and the same run: one step moves all of them, and no model is
// loaded twice. The main window owns the pop-outs: they close when it closes or reloads.
import { useEffect, useSyncExternalStore } from 'react'
import { log } from '../log'

/** Pages that can be popped out. Home, Experiment and Settings start runs or switch models, so they stay in the main window. */
export const POPPABLE = ['debugger', 'network', 'attn2d', 'kv3d', 'weights', 'analysis', 'logs'] as const
export type PopPage = typeof POPPABLE[number]
export const isPoppable = (p: string): p is PopPage => (POPPABLE as readonly string[]).includes(p)

export interface Popout {
  id: number
  page: PopPage
  win: Window
  /** element the page is rendered into */
  root: HTMLElement
}

interface Geom { x: number; y: number; w: number; h: number }
const GEOM_KEY = 'lsd.popout.geom'

function loadGeoms(): Partial<Record<PopPage, Geom>> {
  try { return JSON.parse(localStorage.getItem(GEOM_KEY) || '{}') ?? {} } catch { return {} }
}

/** Remembers where a page's pop-out was, so the next one for that page opens at the same place and size. */
function saveGeom(page: PopPage, w: Window) {
  try {
    if (w.closed || !w.innerWidth) return
    const g = loadGeoms()
    g[page] = { x: w.screenX, y: w.screenY, w: w.innerWidth, h: w.innerHeight }
    localStorage.setItem(GEOM_KEY, JSON.stringify(g))
  } catch { /* no storage */ }
}

/** Where a new pop-out goes: where this page's was last time, else to the right of the main window, cascading. */
function placement(page: PopPage, n: number): Geom {
  const g = loadGeoms()[page]
  if (g && g.w >= 320 && g.h >= 240) return g
  const w = 960, h = 720
  return { x: window.screenX + Math.max(40, window.outerWidth - w / 2) + n * 32, y: window.screenY + 60 + n * 32, w, h }
}

/** Copies the main window's styles (the app's CSS and the web fonts) into a pop-out and keeps them in step. */
function mirrorStyles(win: Window): () => void {
  const head = win.document.head
  const sync = () => {
    head.querySelectorAll('[data-lsd-mirror]').forEach(n => n.remove())
    document.head.querySelectorAll('style, link[rel="stylesheet"], link[rel="preconnect"]').forEach(n => {
      const c = win.document.importNode(n, true) as HTMLElement
      // links get their absolute URL, whatever the pop-out's base URL (no instanceof: the node is from another window)
      if (n.tagName === 'LINK') c.setAttribute('href', (n as HTMLLinkElement).href)
      c.setAttribute('data-lsd-mirror', '')
      head.appendChild(c)
    })
  }
  sync()
  // styles added later (a lazily loaded page, Vite's hot reload during development)
  const mo = new MutationObserver(sync)
  mo.observe(document.head, { childList: true, subtree: true, characterData: true })
  return () => mo.disconnect()
}

class PopoutStore {
  pops: Popout[] = []
  version = 0
  private seq = 0
  private listeners = new Set<() => void>()

  constructor() {
    if (typeof window !== 'undefined') window.addEventListener('pagehide', () => this.closeAll())
  }

  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn) } }
  getVersion = () => this.version
  private notify() { this.version++; for (const fn of this.listeners) fn() }

  /**
   * Opens `page` in a new window. Must be called from a click: browsers block windows opened any other way.
   * Returns false when the browser blocked it.
   */
  open(page: PopPage): boolean {
    const id = ++this.seq
    const g = placement(page, this.pops.length)
    const win = window.open('', `lsd-popout-${id}`, `popup=yes,width=${Math.round(g.w)},height=${Math.round(g.h)},left=${Math.round(g.x)},top=${Math.round(g.y)}`)
    if (!win) { log.warn('popout', `The browser blocked the pop-out window for ${page}`); return false }
    // Some browsers read width/height in other units than innerWidth reports (display scaling, zoom), so a restored
    // window can come back at another size: once it has laid out, correct its inner size to the one asked for.
    win.setTimeout(() => {
      if (win.closed) return
      const dw = Math.round(g.w - win.innerWidth), dh = Math.round(g.h - win.innerHeight)
      if (Math.abs(dw) > 4 || Math.abs(dh) > 4) {
        try { win.resizeBy(dw, dh); log.debug('popout', `Pop-out resized by ${dw} × ${dh} to ${Math.round(g.w)} × ${Math.round(g.h)}`) } catch { /* not allowed */ }
      }
    }, 250)
    const doc = win.document
    doc.open(); doc.write('<!DOCTYPE html><html><head><meta charset="utf-8"><title></title></head><body></body></html>'); doc.close()
    doc.documentElement.lang = document.documentElement.lang
    const icon = document.querySelector('link[rel="icon"]')
    if (icon) doc.head.appendChild(doc.importNode(icon, true))
    const unmirror = mirrorStyles(win)
    const root = doc.createElement('div')
    root.id = 'root'
    doc.body.appendChild(root)
    const pop: Popout = { id, page, win, root }
    let gone = false
    const remove = () => {
      if (gone) return
      gone = true
      clearInterval(poll); clearInterval(keep)
      unmirror()
      saveGeom(page, win)
      this.pops = this.pops.filter(p => p.id !== id)
      log.info('popout', `Pop-out closed: ${page}`)
      this.notify()
    }
    // the user closed it, or reloaded it (which empties it: close it then)
    win.addEventListener('pagehide', () => { saveGeom(page, win); remove(); setTimeout(() => { if (!win.closed) win.close() }, 0) })
    const poll = setInterval(() => { if (win.closed) remove() }, 1000)
    const keep = setInterval(() => saveGeom(page, win), 5000)
    this.pops = [...this.pops, pop]
    log.info('popout', `Pop-out opened: ${page}`)
    this.notify()
    return true
  }

  close(id: number) { this.pops.find(p => p.id === id)?.win.close() }

  closeAll() { for (const p of this.pops) { saveGeom(p.page, p.win); p.win.close() } }
}

export const popouts = new PopoutStore()

export function usePopouts(): Popout[] {
  useSyncExternalStore(popouts.subscribe, popouts.getVersion)
  return popouts.pops
}

/** Keeps a pop-out's title and language in step with the app. */
export function usePopoutDoc(pop: Popout, title: string, lang: string) {
  useEffect(() => { pop.win.document.title = title }, [pop, title])
  useEffect(() => { pop.win.document.documentElement.lang = lang }, [pop, lang])
}

/** Phones and tablets get no pop-out button: they cannot show several windows side by side. */
export const canPopOut = () => typeof window !== 'undefined' && !window.matchMedia?.('(pointer: coarse)').matches
