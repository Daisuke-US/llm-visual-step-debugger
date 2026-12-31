// Opening the help at one section from anywhere in the app (CR007: the ⓘ next to a value opens its definition).
// A section is named by the number of its level-3 heading in docs/WindowDetail ("0-6") and, optionally, the index of
// a level-4 heading under it: numbers and order are the same in every language, the titles are not.
import { useSyncExternalStore } from 'react'

export interface HelpTarget { num: string; sub: number | null; n: number }

let target: HelpTarget | null = null
const listeners = new Set<() => void>()

export function openHelpAt(num: string, sub: number | null = null) {
  target = { num, sub, n: (target?.n ?? 0) + 1 }
  for (const fn of listeners) fn()
}

const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } }
const get = () => target

/** The last section asked for (a new object each time it is asked, even for the same section). */
export function useHelpTarget(): HelpTarget | null { return useSyncExternalStore(subscribe, get, get) }

/** The measures defined in WindowDetail 0-6, in the order of its level-4 headings. */
export const MEASURES = ['recovery', 'kl', 'entropy', 'logit', 'cosine', 'l2', 'attnWeight', 'valueShare', 'temperature'] as const
export type Measure = typeof MEASURES[number]
export const MEASURES_SECTION = '0-6'
