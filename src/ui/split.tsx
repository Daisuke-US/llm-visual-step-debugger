// Split view: the main area shows up to four pages side by side in one window. It is the way to watch several pages
// at once where pop-out windows are blocked (see popout.tsx). The first pane follows the top navigation; each other
// pane picks its page from a menu. Every pane shows the same run, so one step updates all of them.
import { useSyncExternalStore } from 'react'
import { POPPABLE, type PopPage } from './popout'
import { useT } from './i18n'

export type Layout = 'one' | 'lr' | 'tb' | 'quad'
export const LAYOUTS: Layout[] = ['one', 'lr', 'tb', 'quad']
export const paneCount = (l: Layout) => (l === 'one' ? 1 : l === 'quad' ? 4 : 2)

const KEY = 'lsd.split'
/** pages the extra panes start with */
const DEFAULT_PANES: PopPage[] = ['network', 'attn2d', 'analysis']

interface SplitState { layout: Layout; panes: PopPage[] }

function load(): SplitState {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) || 'null')
    const layout: Layout = LAYOUTS.includes(v?.layout) ? v.layout : 'one'
    const panes = DEFAULT_PANES.map((d, i) => ((POPPABLE as readonly string[]).includes(v?.panes?.[i]) ? v.panes[i] : d))
    return { layout, panes }
  } catch { return { layout: 'one', panes: [...DEFAULT_PANES] } }
}

let state = load()
const listeners = new Set<() => void>()
function set(s: SplitState) {
  state = s
  try { localStorage.setItem(KEY, JSON.stringify(s)) } catch { /* no storage */ }
  for (const fn of listeners) fn()
}
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn) } }

export function useSplit(): SplitState { return useSyncExternalStore(subscribe, () => state) }
export const setLayout = (layout: Layout) => set({ ...state, layout })
/** page of extra pane `i` (0 = the second pane) */
export const setPane = (i: number, page: PopPage) => set({ ...state, panes: state.panes.map((p, j) => (j === i ? page : p)) })

/** Small drawings of the layouts for the switch. */
function Icon({ l }: { l: Layout }) {
  const r = (x: number, y: number, w: number, h: number) => <rect x={x} y={y} width={w} height={h} rx="1.5" />
  return (
    <svg viewBox="0 0 20 14" width="20" height="14" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.4">
      {l === 'one' && r(1, 1, 18, 12)}
      {l === 'lr' && <>{r(1, 1, 8.5, 12)}{r(10.5, 1, 8.5, 12)}</>}
      {l === 'tb' && <>{r(1, 1, 18, 5.5)}{r(1, 7.5, 18, 5.5)}</>}
      {l === 'quad' && <>{r(1, 1, 8.5, 5.5)}{r(10.5, 1, 8.5, 5.5)}{r(1, 7.5, 8.5, 5.5)}{r(10.5, 7.5, 8.5, 5.5)}</>}
    </svg>
  )
}

/** The layout switch in the top bar. Disabled on pages that need the whole window (Home, Experiment, Settings). */
export function LayoutSwitch({ enabled }: { enabled: boolean }) {
  const ts = useT().split
  const { layout } = useSplit()
  return (
    <div className="langsw splitsw" role="group" aria-label={ts.label} title={enabled ? ts.label : ts.notHere}>
      {LAYOUTS.map(l => (
        <button key={l} className={layout === l ? 'on' : ''} disabled={!enabled} onClick={() => setLayout(l)} title={enabled ? ts.layouts[l] : ts.notHere} aria-pressed={layout === l}>
          <Icon l={l} />
        </button>
      ))}
    </div>
  )
}
