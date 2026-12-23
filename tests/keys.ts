// Step shortcuts: key → command mapping (used on the Debugger, Network and Analysis pages).
import { keyToCommand, type KeyLike, type StepCommand } from '../src/ui/stepKeys'

const cases: [KeyLike, StepCommand | null][] = [
  [{ key: 'ArrowRight', shiftKey: false }, 'stepInto'],
  [{ key: 'F11', shiftKey: false }, 'stepInto'],
  [{ key: 'ArrowDown', shiftKey: false }, 'stepOver'],
  [{ key: 'F10', shiftKey: false }, 'stepOver'],
  [{ key: 'ArrowUp', shiftKey: false }, 'stepOut'],
  [{ key: 'F11', shiftKey: true }, 'stepOut'],
  [{ key: 'ArrowLeft', shiftKey: false }, 'back'],
  [{ key: 'F8', shiftKey: false }, 'continue'],
  [{ key: 'F5', shiftKey: false }, null], // left to the browser (reload)
  [{ key: 'Escape', shiftKey: false }, 'pause'],
  [{ key: 'n', shiftKey: false }, 'nextToken'],
  [{ key: 'N', shiftKey: true }, 'nextToken'],
  // typing in a text field must not step
  [{ key: 'ArrowRight', shiftKey: false, targetTag: 'INPUT' }, null],
  [{ key: 'n', shiftKey: false, targetTag: 'textarea' }, null],
  [{ key: 'ArrowDown', shiftKey: false, targetTag: 'SELECT' }, null],
  [{ key: 'ArrowRight', shiftKey: false, targetTag: 'INPUT', targetType: 'number' }, null],
  [{ key: 'ArrowRight', shiftKey: false, targetTag: 'INPUT', targetType: 'range' }, null],
  // a focused checkbox (e.g. "Follow debugger") must not swallow the step keys
  [{ key: 'ArrowDown', shiftKey: false, targetTag: 'INPUT', targetType: 'checkbox' }, 'stepOver'],
  // browser shortcuts with modifiers are left alone
  [{ key: 'ArrowLeft', shiftKey: false, altKey: true }, null],
  [{ key: 'F8', shiftKey: false, ctrlKey: true }, null],
  [{ key: 'n', shiftKey: false, ctrlKey: true }, null],
  [{ key: 'a', shiftKey: false }, 'auto'],
  [{ key: 'A', shiftKey: true }, 'auto'],
  [{ key: 'a', shiftKey: false, targetTag: 'INPUT' }, null],
  [{ key: 'x', shiftKey: false }, null],
]

let failures = 0
for (const [k, want] of cases) {
  const got = keyToCommand(k)
  const ok = got === want
  if (!ok) failures++
  const mods = [k.ctrlKey && 'Ctrl', k.altKey && 'Alt', k.shiftKey && 'Shift'].filter(Boolean).join('+')
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${(mods ? mods + '+' : '') + k.key}${k.targetTag ? ' in ' + k.targetTag + (k.targetType ? `[${k.targetType}]` : '') : ''} → ${got ?? 'none'}`)
}
console.log(failures ? `\n${failures} key check(s) failed` : '\nall key checks passed\n')
process.exit(failures ? 1 : 0)
