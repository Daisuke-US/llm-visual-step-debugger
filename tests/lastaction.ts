// Last actions in the status bar: labels are cleaned and shortened, repeats raise a count, and only the newest are kept.
import { cleanLabel, pushAction, type Action } from '../src/ui/lastAction'

let failed = 0
function check(name: string, ok: boolean, detail?: unknown) {
  if (!ok) failed++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok || detail === undefined ? '' : ` (${JSON.stringify(detail)})`}`)
}

check('whitespace is collapsed', cleanLabel('  Run\n   compare  ') === 'Run compare')
check('long text is cut with an ellipsis', cleanLabel('x'.repeat(50), 10) === 'x'.repeat(9) + '…')
check('empty input gives an empty label', cleanLabel(undefined) === '')

let list: Action[] = []
list = pushAction(list, { time: '10:00:00', page: 'Experiment', label: 'Head 9.6 → off' })
list = pushAction(list, { time: '10:00:05', page: 'Experiment', label: '“Compare”' })
list = pushAction(list, { time: '10:00:07', page: 'Experiment', label: '“Compare”' })
check('newest first', list[0].label === '“Compare”' && list[1].label === 'Head 9.6 → off', list)
check('a repeat raises the count and keeps the newest time', list.length === 2 && list[0].count === 2 && list[0].time === '10:00:07', list)
list = pushAction(list, { time: '10:00:09', page: 'Debugger', label: '“Compare”' })
check('the same label on another page is a new action', list.length === 3 && list[0].count === 1)
for (let i = 0; i < 20; i++) list = pushAction(list, { time: '10:01:00', page: 'Home', label: `a${i}` }, 10)
check('only the newest are kept', list.length === 10 && list[0].label === 'a19', list.length)

if (failed) { console.log(`\n${failed} check(s) failed`); process.exit(1) }
console.log('\nall last-action checks passed')
