// The run conditions kept per model in localStorage: the generation settings and, for a chat model, the prompt format
// and the system message. Home and Experiment write them; the top bar reads them to say what differs from the defaults
// (CR021), so every write that changes something tells the listeners.
import type { GenSettings } from '../engine/session'
import type { ModelDef } from '../engine/models'

export interface ChatState { mode: 'chat' | 'raw'; system: string }

const settingsKey = (m: ModelDef) => 'lsd.settings.' + m.id
const chatKey = (m: ModelDef) => 'lsd.chat.' + m.id

const listeners = new Set<() => void>()
let version = 0
export const savedStore = {
  subscribe: (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } },
  version: () => version,
}

function read<T>(key: string): T | null {
  try { const v = localStorage.getItem(key); return v ? JSON.parse(v) as T : null } catch { return null }
}
function write(key: string, value: unknown) {
  const v = JSON.stringify(value)
  try {
    if (localStorage.getItem(key) === v) return
    localStorage.setItem(key, v)
  } catch { return /* no storage */ }
  version++
  for (const fn of listeners) fn()
}

/** The saved generation settings; a setting that was never saved has the model's default. */
export function readSettings(m: ModelDef): GenSettings {
  // the first versions had one model and one key
  return { ...m.defaults, ...(read<GenSettings>(settingsKey(m)) ?? (m.id === 'gpt2' ? read<GenSettings>('lsd.settings') : null)) }
}
export function writeSettings(m: ModelDef, s: GenSettings) { write(settingsKey(m), s) }

export function defaultChat(m: ModelDef): ChatState { return { mode: 'chat', system: m.chat?.defaultSystem ?? '' } }
export function readChat(m: ModelDef): ChatState {
  const saved = read<Partial<ChatState>>(chatKey(m))
  return { mode: saved?.mode === 'raw' ? 'raw' : 'chat', system: typeof saved?.system === 'string' ? saved.system : defaultChat(m).system }
}
export function writeChat(m: ModelDef, c: ChatState) { write(chatKey(m), { mode: c.mode, system: c.system }) }
