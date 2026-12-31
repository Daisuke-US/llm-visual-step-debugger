// Debug bars shown on every page. DebugBar (top): the text so far as tokens, step buttons and the machine monitor.
// DebugStatus (bottom-right of the window): where the debugger is stopped. Kept apart so the
// token strip gets the full width of the top bar.
import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import buildInfo from 'virtual:build-info'
import type { GenSettings, Session } from '../engine/session'
import { showToken } from '../engine/tokenizer'
import type { TokenRole } from '../engine/chat'
import { opInfo, GROUP_COLOR } from './opinfo'
import { useSession } from './App'
import { useT } from './i18n'
import { actionStore, type Action } from './lastAction'
import { editLine, changeWhere } from './FormulaEdit'

/** right: shown at the right end on every page (the machine monitor's readout) */
interface Props { session: Session | null; onOpenDebugger: () => void; showButtons: boolean; goHome: () => void; right?: ReactNode }

export function DebugBar({ session, onOpenDebugger, showButtons, goHome, right }: Props) {
  useSession(session)
  const tb = useT().bar
  const strip = useRef<HTMLDivElement>(null)
  const [showSystem, setShowSystem] = useState(false)
  const toks = session?.tokens ?? []
  // keep the newest token in view
  useEffect(() => {
    const el = strip.current
    if (el) el.scrollLeft = el.scrollWidth
  }, [toks.length])

  if (!session) {
    return (
      <div className="dbar">
        <span className="muted">{tb.noRun}</span>
        <button className="bt small-bt" onClick={goHome}>{tb.startOnHome}</button>
        {right}
      </div>
    )
  }
  const np = session.prompt.length
  const fed = session.model.T // tokens that went into the current pass
  const running = session.running
  const done = session.finished && session.cursor >= session.steps.length - 1
  const sys = systemBlock(session.roles)
  return (
    <div className="dbar">
      <div className="dbar-toks" ref={strip} title={tb.openDebugger}>
        {toks.map((t, i) => {
          if (sys && !showSystem && i >= sys.lo && i <= sys.hi) {
            return i === sys.lo
              ? <button key="sys" className="tk sysfold" onClick={e => { e.stopPropagation(); setShowSystem(true) }} title={tb.showSystem}>{tb.systemFold(sys.hi - sys.lo + 1)}</button>
              : null
          }
          return (
            <span key={i} style={{ display: 'contents' }}>
              {sys && showSystem && i === sys.lo && <button className="tk sysfold on" onClick={e => { e.stopPropagation(); setShowSystem(false) }} title={tb.hideSystem}>{tb.systemOpen}</button>}
              <button className={'tk' + (i >= np ? ' gen' : '') + (i === fed - 1 && !done ? ' cur' : '')} onClick={onOpenDebugger}>{showToken(t)}</button>
            </span>
          )
        })}
        {!session.finished && <button className="tk next" onClick={onOpenDebugger}>?</button>}
      </div>
      {session.autoStep && <AutoBadge session={session} />}
      {showButtons && (
        <div className="dbar-btns">
          {!session.autoStep && <button className="bt small-bt auto-bt" disabled={done} onClick={() => session.startAuto()} title={tb.autoTitle}>{tb.auto}</button>}
          {running
            ? <button className="bt small-bt p" onClick={() => session.pause()} title={tb.pause}>❚❚</button>
            : <button className="bt small-bt p" disabled={done} onClick={() => session.continue()} title={tb.cont}>▶</button>}
          <button className="bt small-bt" disabled={running} onClick={() => session.stepInto()} title={tb.stepInto}>⤵</button>
          <button className="bt small-bt" disabled={running} onClick={() => session.stepOver()} title={tb.stepOver}>⤼</button>
          <button className="bt small-bt" disabled={running} onClick={() => session.stepOut()} title={tb.stepOut}>⤴</button>
          <button className="bt small-bt" disabled={!session.canBack()} onClick={() => session.back()} title={tb.back}>◀</button>
          <button className="bt small-bt" disabled={running} onClick={() => session.nextToken()} title={tb.nextToken}>⏭</button>
        </div>
      )}
      {right}
    </div>
  )
}

/**
 * Token range of the system message in a chat prompt: <|im_start|>system↵ … <|im_end|>↵.
 * Folded into one chip in the top strip so the user's question and the answer stay in view.
 */
export function systemBlock(roles: TokenRole[] | null): { lo: number; hi: number } | null {
  if (!roles) return null
  const first = roles.indexOf('system')
  if (first < 0) return null
  let last = first
  while (last + 1 < roles.length && roles[last + 1] === 'system') last++
  // back over the "system↵" role name to its <|im_start|>
  let lo = first
  while (lo > 0 && roles[lo - 1] === 'format') lo--
  if (lo > 0 && roles[lo - 1] === 'special') lo--
  // forward over <|im_end|> and the line break after it
  let hi = last
  if (hi + 1 < roles.length && roles[hi + 1] === 'special') hi++
  while (hi + 1 < roles.length && roles[hi + 1] === 'format') hi++
  return { lo, hi }
}

/** Shown in the top bar on every page while auto step is on: what it does, a tick bar, and a Stop button. */
export function AutoBadge({ session }: { session: Session }) {
  const tb = useT().bar
  return (
    <div className="autobadge" title={tb.autoOn}>
      <span className="autodot" />
      <b>AUTO</b>
      <span>{tb.autoEvery(session.autoMs / 1000, session.autoCount)}</span>
      <span className="autotick" key={session.autoCount} style={{ animationDuration: session.autoMs + 'ms' }} />
      <button className="bt small-bt" onClick={() => session.stopAuto()} title={tb.stopAuto}>{tb.stop}</button>
    </div>
  )
}

export function DebugStatus({ session, onOpenDebugger, pendingEdits = 0, page }: { session: Session | null; onOpenDebugger: () => void; pendingEdits?: number; page?: string }) {
  useSession(session)
  const t = useT()
  const tb = t.bar
  if (!session) return <footer className="sbar"><div className="sbar-row"><BuildLabel /><LastActions /></div></footer>
  const s = session.current
  const running = session.running
  const done = session.finished && session.cursor >= session.steps.length - 1
  const info = s ? opInfo(s.kind, session.model.arch.id) : null
  const group = info ? info.group : 'embed'
  return (
    <footer className="sbar">
      <div className="sbar-row"><BuildLabel /><LastActions /></div>
      <div className="sbar-row">
      <RunSettings settings={session.settings} />
      {session.edits.length > 0 && <EditedLabel session={session} page={page} />}
      {pendingEdits > 0 && <span className="sbar-edit sbar-pend" title={t.fx.statusPendingTitle}>✎ {t.fx.statusPending(pendingEdits)}</span>}
      <button className="sbar-pos" onClick={onOpenDebugger} title={done ? `${t.engine(session.finishReason)}\n${tb.openAtOp}` : tb.openAtOp}>
        <i style={{ background: GROUP_COLOR[group] }} />
        {done ? <><b>{tb.finished}</b> · {t.engine(session.finishReason)}</>
          : s ? <>{tb.token} <b>#{s.tokenIndex + 1}</b>/{session.settings.maxNewTokens}{s.layer >= 0 && <> · {tb.block} <b>{s.layer}</b></>} · <b>{info!.title}</b> · {tb.op} {s.index + 1}/{session.perToken}</>
            : tb.ready}
        {running && <b className="run">{tb.running}</b>}
        {session.autoStep && <b className="autorun">{tb.autoRun(session.autoMs / 1000)}</b>}
      </button>
      </div>
    </footer>
  )
}

/** Which code is running (branch, commit, its date), on every page, so a screenshot tells the version. */
function BuildLabel() {
  const tb = useT().bar
  const { version, branch, commit, date } = buildInfo
  const text = [version && `v${version}`, branch, commit && `@ ${commit}`, date].filter(Boolean).join(' · ')
  return <span className="sbar-build" title={tb.buildTitle}>{text || tb.buildUnknown}</span>
}

/** The last 3 actions, newest first (older ones dimmed); the last 10 on hover. Lets a screenshot tell what was just done. */
function LastActions() {
  const tb = useT().bar
  const list = useSyncExternalStore(actionStore.subscribe, actionStore.list)
  if (!list.length) return <span className="sbar-act" />
  const one = (a: Action) => `${a.time} ${a.page ? a.page + ' › ' : ''}${a.label}${a.count > 1 ? ` ×${a.count}` : ''}`
  return (
    <span className="sbar-act" title={tb.actTitle + '\n' + list.map(one).join('\n')}>
      <span className="act-new">🖱 {one(list[0])}</span>
      {list.slice(1, 3).map((a, i) => <span key={i} className="act-old"> ← {one(a)}</span>)}
    </span>
  )
}

/** "Modified", how many formulas, and the edited formulas, while this run uses edited formulas (so a screenshot tells it). */
function EditedLabel({ session, page }: { session: Session; page?: string }) {
  const t = useT()
  const lines = session.edits.map(e => editLine(t, session, e))
  const n = lines.length
  const use = t.fx.screenUse[screenUse(page)]
  const last = session.editChanges[session.editChanges.length - 1]
  const from = last ? t.fx.fromHere(changeWhere(t, session, last)) : ''
  return <span className="sbar-edit" title={`${t.fx.statusEdited} (${n}):\n${lines.join('\n')}${from ? '\n' + from : ''}${use ? '\n' + use : ''}${session.cpuForEdit ? '\n' + t.fx.cpuNote : ''}`}>✎ <b>{t.fx.statusEdited}{n > 1 ? ` ×${n}` : ''}</b>{from && <> ({from})</>}{use && <span className={'sbar-use' + (screenUse(page) === 'shown' ? '' : ' no')}> · {use}</span>} {lines.join(' | ')}</span>
}

/** Whether the page shown uses the run's edited formulas (pages that show the run do; Home, Experiment and Weights do not). */
export function screenUse(page?: string): 'shown' | 'home' | 'experiment' | 'weights' | 'other' {
  if (page === 'debugger' || page === 'network' || page === 'attn2d' || page === 'kv3d' || page === 'analysis') return 'shown'
  if (page === 'home' || page === 'experiment' || page === 'weights') return page
  return 'other'
}

/** The generation settings this run was started with (as set on Home), so a screenshot tells them. */
function RunSettings({ settings }: { settings: GenSettings }) {
  const tb = useT().bar
  // missing only for a run whose settings predate the repetition penalty
  const rp: number | undefined = settings.repetitionPenalty
  const parts: [string, number][] = [[tb.setMax, settings.maxNewTokens], [tb.setTemp, settings.temperature], ['Top-k', settings.topK], ['Top-p', settings.topP]]
  if (rp !== undefined) parts.push([tb.setRep, rp])
  parts.push([tb.setSeed, settings.seed])
  const text = parts.map(([k, v]) => `${k} ${v}`).join(' · ')
  return <span className="sbar-set" title={tb.setTitle + '\n' + text}>⚙ {parts.map(([k, v], i) => <span key={k}>{i > 0 && ' · '}{k} <b>{v}</b></span>)}</span>
}
