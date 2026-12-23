// Where the help text comes from: the screen specification (docs/WindowDetail*.md) and the user manual
// (docs/MANUAL*.md), in the UI language. Each file is a separate chunk, loaded the first time the help needs it,
// so the app does not grow for people who never open the help.
import type { Lang } from '../i18n'
import { parseDoc, type Doc } from './md'

export type DocKey = 'wd' | 'man'

const LOADERS: Record<DocKey, Record<Lang, () => Promise<{ default: string }>>> = {
  wd: {
    en: () => import('../../../docs/WindowDetail.md?raw'),
    es: () => import('../../../docs/WindowDetail.es.md?raw'),
    zh: () => import('../../../docs/WindowDetail.zh-CN.md?raw'),
    ja: () => import('../../../docs/WindowDetail.ja.md?raw'),
  },
  man: {
    en: () => import('../../../docs/MANUAL.md?raw'),
    es: () => import('../../../docs/MANUAL.es.md?raw'),
    zh: () => import('../../../docs/MANUAL.zh-CN.md?raw'),
    ja: () => import('../../../docs/MANUAL.ja.md?raw'),
  },
}

/** File name of a doc in the repository, shown as the source of the help text. */
export function docFile(key: DocKey, lang: Lang): string {
  const suffix = { en: '', es: '.es', zh: '.zh-CN', ja: '.ja' }[lang]
  return `docs/${key === 'wd' ? 'WindowDetail' : 'MANUAL'}${suffix}.md`
}

const cache = new Map<string, Promise<Doc>>()

export function loadDoc(key: DocKey, lang: Lang): Promise<Doc> {
  const id = key + ':' + lang
  let p = cache.get(id)
  if (!p) {
    p = LOADERS[key][lang]().then(m => parseDoc(m.default))
    p.catch(() => cache.delete(id))
    cache.set(id, p)
  }
  return p
}

// Pictures referenced by the docs (images/xx.png). Only their URLs are bundled; a picture is downloaded when shown.
const IMAGES = import.meta.glob('../../../docs/images/*.png', { query: '?url', import: 'default', eager: true }) as Record<string, string>

export function imageUrl(src: string): string | null {
  const name = src.replace(/^\.\//, '')
  return IMAGES['../../../docs/' + name] ?? null
}

export const REPO_URL = 'https://github.com/Daisuke-US/llm-visual-step-debugger'
