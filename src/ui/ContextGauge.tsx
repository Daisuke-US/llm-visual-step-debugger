// Context window gauge: a full-width bar under the top bar on every page, like the health bar of a
// fighting game. It shows how much of the model's context window (the most tokens it can read at
// once) the text takes: system message, prompt and generated answer, plus the room the run may still
// use for the tokens it has yet to generate (up to "Max output tokens").
// On Home it previews the run the Start buttons would begin: the prompt being typed, not the last run,
// because every run starts from a fresh context (there is no chat history).
import type { ReactNode } from 'react'
import type { Session } from '../engine/session'
import type { TokenRole } from '../engine/chat'
import { contextLevel } from '../engine/kv3d'
import { useSession } from './App'
import { useT } from './i18n'

/** The run Home would start: its prompt and the output limit. */
export interface Draft { tokens: number; roles: TokenRole[] | null; maxNew: number }

export interface GaugeParts {
  max: number
  system: number
  prompt: number
  generated: number
  /** tokens the run may still add (not yet generated, capped at the window) */
  reserved: number
  used: number
}

const systemCount = (roles: TokenRole[] | null) => (roles ? roles.filter(r => r === 'system').length : 0)

/** Split the context into the gauge's segments. */
export function gaugeParts(session: Session | null, max: number): GaugeParts {
  if (!session) return { max, system: 0, prompt: 0, generated: 0, reserved: 0, used: 0 }
  const np = session.prompt.length
  const system = systemCount(session.promptRoles)
  // the token sampled last is read on the next pass; when the window is full there is no next pass,
  // so the text can be one token longer than the window: count only what fits
  const generated = Math.max(0, Math.min(session.tokens.length, max) - np)
  const used = np + generated
  const left = session.finished ? 0 : Math.max(0, session.settings.maxNewTokens - generated)
  return { max, system, prompt: np - system, generated, reserved: Math.max(0, Math.min(left, max - used)), used }
}

/** Segments of a run that has not started yet. */
export function draftParts(d: Draft, max: number): GaugeParts {
  const system = systemCount(d.roles)
  return { max, system, prompt: d.tokens - system, generated: 0, reserved: Math.max(0, Math.min(d.maxNew, max - d.tokens)), used: d.tokens }
}

export function ContextGauge({ session, max, draft, onReset }: { session: Session | null; max: number; draft: Draft | null; onReset: () => void }) {
  useSession(session)
  const tg = useT().gauge
  const p = draft ? draftParts(draft, max) : gaugeParts(session, max)
  const over = !!draft && p.used > max
  const level = over ? 'full' : contextLevel(p.used, max)
  // over the limit, the bar is drawn to the used length so the parts keep their proportions
  const scale = Math.max(max, p.used)
  const pct = (n: number) => `${(100 * n) / scale}%`
  const f = p.used / max
  const warn = over ? tg.over((p.used - max).toLocaleString()) : level === 'full' ? tg.full : level === 'warn' ? tg.near : ''
  return (
    <div className={'ctxg ctx-' + level + (draft ? ' draft' : '') + (over ? ' over' : '')} title={tg.title(p.system, p.prompt, p.generated, p.reserved, max)}>
      <span className="ctxg-lbl">{tg.label}{draft && <small>{tg.next}</small>}</span>
      <div className="ctxg-bar" role="meter" aria-valuemin={0} aria-valuemax={max} aria-valuenow={Math.min(p.used, max)} aria-label={tg.label}>
        {p.system > 0 && <i className="sys" style={{ width: pct(p.system) }} />}
        <i className="pr" style={{ width: pct(p.prompt) }} />
        <i className="gen" style={{ width: pct(p.generated) }} />
        <i className="rsv" style={{ width: pct(p.reserved) }} />
        {over && <span className="ctxg-limit" style={{ left: pct(max) }} />}
        <span className="ctxg-ticks" />
      </div>
      <span className="ctxg-num"><b>{p.used.toLocaleString()}</b> / {max.toLocaleString()} <span className="pc">{(f * 100).toFixed(f > 0 && f < 0.1 ? 1 : 0)}%</span></span>
      {warn && <span className="ctxg-warn">{warn}</span>}
      {!draft && <button className="bt small-bt ctxg-reset" disabled={!session} onClick={onReset} title={tg.resetTitle}>⟲ {tg.reset}</button>}
      <TokenStatus session={session} draft={draft} />
    </div>
  )
}

/**
 * Fixed-width box at the right end of the gauge row: which token is being computed out of the output limit,
 * the run state, and the block and op (or why the run ended). Its size never changes, so it stays in one
 * place while the run goes on and the text inside changes.
 */
export function TokenStatus({ session, draft }: { session: Session | null; draft: Draft | null }) {
  const t = useT()
  const td = t.dbg
  const tg = t.gauge
  let tag: { cls: string; text: string } | null = null
  let line1: ReactNode
  let line2: ReactNode
  let title = ''
  if (draft) {
    tag = { cls: 'next', text: tg.next }
    line1 = td.tokenOf(<b>—</b>, draft.maxNew)
    line2 = tg.notStarted
  } else if (!session) {
    line1 = <b>—</b>
    line2 = tg.noRun
  } else {
    const step = session.current
    const done = session.finished && !session.running && session.cursor >= session.steps.length - 1
    if (done) tag = { cls: 'done', text: td.finished }
    else if (session.running) tag = { cls: 'run', text: td.running }
    line1 = td.tokenOf(<b>#{(step?.tokenIndex ?? 0) + 1}</b>, session.settings.maxNewTokens)
    if (done) {
      title = t.engine(session.finishReason)
      line2 = title
    } else {
      line2 = step
        ? <>{step.layer >= 0 && <>{td.block} <b>{step.layer}</b> / {session.model.cfg.nLayer} · </>}{td.op} <b>{step.index + 1}</b> / {session.perToken}</>
        : td.pressStep
    }
  }
  return (
    <div className={'ctxg-tok' + (session || draft ? '' : ' idle')} title={title || undefined} aria-live="polite">
      <span className="l1">{tag && <i className={'tag ' + tag.cls}>{tag.text}</i>}<span className="tx">{line1}</span></span>
      <span className="l2">{line2}</span>
    </div>
  )
}
