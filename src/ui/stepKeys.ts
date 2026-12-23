// Keyboard shortcuts for stepping. Active on every page that shows the debugger's state
// (Debugger, Network, Analysis), so the view updates live while you step. Pop-out windows install their own.
import { useEffect } from 'react'
import type { Session } from '../engine/session'
import { log } from '../log'

export type StepCommand = 'stepInto' | 'stepOver' | 'stepOut' | 'back' | 'continue' | 'pause' | 'nextToken' | 'auto'

export interface KeyLike { key: string; shiftKey: boolean; ctrlKey?: boolean; altKey?: boolean; metaKey?: boolean; targetTag?: string; targetType?: string }

/** input types that do not take typing or arrow keys, so step keys still work while they have focus */
const NON_TEXT_INPUTS = new Set(['checkbox', 'radio', 'button', 'submit', 'reset', 'file', 'color'])

/** Maps a key press to a debugger command, or null if the key is not a step shortcut. */
export function keyToCommand(e: KeyLike): StepCommand | null {
  const tag = (e.targetTag || '').toUpperCase()
  if (tag === 'TEXTAREA' || tag === 'SELECT') return null
  if (tag === 'INPUT' && !NON_TEXT_INPUTS.has((e.targetType || 'text').toLowerCase())) return null
  if (e.ctrlKey || e.altKey || e.metaKey) return null
  switch (e.key) {
    case 'ArrowRight': return 'stepInto'
    case 'F11': return e.shiftKey ? 'stepOut' : 'stepInto'
    case 'ArrowDown': case 'F10': return 'stepOver'
    case 'ArrowUp': return 'stepOut'
    case 'ArrowLeft': return 'back'
    case 'F8': return 'continue' // not F5, which the browser needs for reload; F8 is DevTools' resume key
    case 'Escape': return 'pause'
    case 'n': case 'N': return 'nextToken'
    case 'a': case 'A': return 'auto'
    default: return null
  }
}

export function runCommand(s: Session, c: StepCommand) {
  switch (c) {
    case 'stepInto': return s.stepInto()
    case 'stepOver': return s.stepOver()
    case 'stepOut': return s.stepOut()
    case 'back': return s.back()
    case 'continue': return s.continue()
    case 'pause': return s.pause()
    case 'nextToken': return s.nextToken()
    case 'auto': return s.toggleAuto()
  }
}

/** Installs the step shortcuts while `enabled` is true, on `target` (the main window or a pop-out window). */
export function useStepKeys(session: Session | null, enabled: boolean, page: string, target: Window | null = window) {
  useEffect(() => {
    if (!session || !enabled || !target) return
    const onKey = (e: KeyboardEvent) => {
      const c = keyToCommand({ key: e.key, shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, altKey: e.altKey, metaKey: e.metaKey, targetTag: (e.target as HTMLElement | null)?.tagName, targetType: (e.target as HTMLInputElement | null)?.type })
      if (!c) return
      e.preventDefault()
      log.debug('keys', `${e.shiftKey ? 'Shift+' : ''}${e.key} → ${c}`, { page })
      runCommand(session, c)
    }
    target.addEventListener('keydown', onKey)
    return () => target.removeEventListener('keydown', onKey)
  }, [session, enabled, page, target])
}
