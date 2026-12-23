// Which chapter of docs/WindowDetail*.md describes each page (kept apart from the panel so tests can check it).
import type { Page } from '../App'

export const PAGE_CHAPTER: Record<Page, number> = {
  home: 2, debugger: 3, network: 4, attn2d: 5, kv3d: 6, weights: 7, analysis: 8, experiment: 9, logs: 10, settings: 11,
}

/** Chapter for the parts every page shares (top bar, context gauge, keys, colors). */
export const COMMON_CHAPTER = 1
