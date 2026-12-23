// UI language (English, Spanish, Simplified Chinese or Japanese). English is the default; the others are options the user picks, and the choice is
// kept in localStorage ('lsd.lang'). Components read their strings with useT(); code outside React (op explanations, ablation
// summaries) uses tr(), which returns the dictionary of the current language. Switching only re-renders: the loaded
// model and the current run are untouched.
import { useSyncExternalStore } from 'react'
import { en, type Dict } from './en'
import { es } from './es'
import { zh } from './zh'
import { ja } from './ja'

export type Lang = 'en' | 'es' | 'zh' | 'ja'
export type { Dict }

const KEY = 'lsd.lang'
const DICTS: Record<Lang, Dict> = { en, es, zh, ja }
/** Languages in the order of the switch. */
export const LANGS = Object.keys(DICTS) as Lang[]
/** Value of <html lang> (zh-Hans makes browsers pick Simplified Chinese glyphs). */
const HTML_LANG: Record<Lang, string> = { en: 'en', es: 'es', zh: 'zh-Hans', ja: 'ja' }

/** The saved choice, or English (the default, whatever the browser's language). */
export function initialLang(saved: string | null): Lang {
  return (LANGS as string[]).includes(saved ?? '') ? saved as Lang : 'en'
}

function initial(): Lang {
  try { return initialLang(localStorage.getItem(KEY)) } catch { return 'en' }
}

let current: Lang = initial()
const listeners = new Set<() => void>()
if (typeof document !== 'undefined') document.documentElement.lang = HTML_LANG[current]

export const getLang = () => current

export function setLang(l: Lang) {
  if (l === current) return
  current = l
  try { localStorage.setItem(KEY, l) } catch { /* no storage */ }
  if (typeof document !== 'undefined') document.documentElement.lang = HTML_LANG[l]
  for (const fn of listeners) fn()
}

const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } }

/** Current language; the component re-renders when it changes. */
export function useLang(): Lang {
  return useSyncExternalStore(subscribe, getLang, getLang)
}

/** Strings of the current language; the component re-renders when it changes. */
export function useT(): Dict {
  return DICTS[useLang()]
}

/** Strings of the current language, for code outside components. */
export function tr(): Dict {
  return DICTS[current]
}
