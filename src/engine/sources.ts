// Where each model file was actually read from in this tab (shown on the Settings page).

import type { FileCheck } from './integrity'
import type { ModelId } from './models'

export type SourceKind = 'local' | 'cache' | 'hf' | 'picked'

export const SOURCE_LABEL: Record<SourceKind, string> = {
  local: 'local file (public/models)',
  cache: 'browser cache',
  hf: 'Hugging Face',
  picked: 'file chosen on Home',
}

export interface FileSource {
  model: ModelId
  file: string
  kind: SourceKind
  /** URL that was fetched (local or Hugging Face), or the chosen file's name */
  url: string
  bytes: number
  /** local time the read finished */
  time: string
  ms: number
  /** result of the safety check */
  check: FileCheck
}

const records = new Map<string, FileSource>()
const listeners = new Set<() => void>()
let version = 0

export const sourceStore = {
  record(s: FileSource) {
    records.set(`${s.model}/${s.file}`, s)
    version++
    listeners.forEach(l => l())
  },
  /** Forget what was read for a model, before it is loaded again. */
  clear(model: ModelId) {
    for (const k of [...records.keys()]) if (k.startsWith(model + '/')) records.delete(k)
    version++
    listeners.forEach(l => l())
  },
  get: (model: ModelId, file: string) => records.get(`${model}/${file}`),
  subscribe(l: () => void) { listeners.add(l); return () => { listeners.delete(l) } },
  version: () => version,
}
