// 3D page, Neural net view: experiments on the pinned neurons.
// - Switch off: hold the pinned neurons at 0, or at their mean over the text, at every token, and compare the
//   next-token probabilities with the unchanged run (like switching heads off on the Experiment page, but per neuron).
// - Compare prompts: read a second prompt and compare the pinned neurons' values on both texts, token by token.
// The work runs on the CPU in fresh models that share the weights, so the debugger's run is never changed.
import { useEffect, useRef, useState } from 'react'
import type { Session } from '../engine/session'
import { ablateNeurons, compareNeurons, pinStats, type AblateMode, type AblateResult, type CompareNeuronsResult, type NeuronRef } from '../engine/neuronProbe'
import { Cancelled, type Control } from '../engine/compare'
import { encode, decode, showToken } from '../engine/tokenizer'
import { chatTokens } from '../engine/chat'
import { fmt } from './Heatmap'
import { log } from '../log'
import { useT } from './i18n'

export interface LabPin extends NeuronRef { color: string }
type Tab = 'ablate' | 'compare'

/** Last inputs and results per run, kept while the page is closed. */
const memo = new WeakMap<Session, { tab: Tab; mode: AblateMode; textB: string; abl: AblateResult | null; cmp: CompareNeuronsResult | null }>()

/** The tokens the model has read so far in the run (the prompt before the first step). */
function textA(session: Session): number[] {
  const t = session.model.tokens
  return t.length ? [...t] : [...session.prompt]
}

/** A second prompt in the same form as the run's: wrapped in the chat template, with the run's system text, in a chat run. */
function tokensB(session: Session, text: string): number[] {
  const roles = session.promptRoles
  if (!roles) return encode(text)
  const system = decode(session.prompt.filter((_, i) => roles[i] === 'system'))
  return chatTokens({ system, user: text }).ids
}

/** 12.3%, 0.42%, 0.016%: one decimal from 10%, otherwise two significant digits */
const pct = (p: number) => (p >= 0.1 ? (p * 100).toFixed(1) : p > 0 ? (p * 100).toPrecision(2) : '0') + '%'
const pp = (d: number) => (d >= 0 ? '+' : '−') + Math.abs(d * 100).toFixed(Math.abs(d) < 0.01 ? 2 : 1)
/** Short number for narrow table cells (at most 5 characters below 100): 2 decimals, 1 from 10, none from 100; a real minus sign. */
const num = (v: number) => { const a = Math.abs(v); const t = a >= 100 ? a.toFixed(0) : a >= 10 ? a.toFixed(1) : a.toFixed(2); return (v < 0 && +t !== 0 ? '−' : '') + t }
const key = (p: NeuronRef) => `${p.layer}:${p.neuron}`

export default function PinLab({ session, pins }: { session: Session; pins: LabPin[] }) {
  const t = useT()
  const tl = t.pinLab
  const tn = t.net3d
  const saved = memo.get(session)
  const [tab, setTab] = useState<Tab>(saved?.tab ?? 'ablate')
  const [mode, setMode] = useState<AblateMode>(saved?.mode ?? 'zero')
  const [textB, setTextB] = useState(saved?.textB ?? '')
  const [abl, setAbl] = useState<AblateResult | null>(saved?.abl ?? null)
  const [cmp, setCmp] = useState<CompareNeuronsResult | null>(saved?.cmp ?? null)
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const ctl = useRef<Control | null>(null)
  useEffect(() => { memo.set(session, { tab, mode, textB, abl, cmp }) }, [session, tab, mode, textB, abl, cmp])
  useEffect(() => () => { if (ctl.current) ctl.current.cancelled = true }, [])

  const run = async (what: string, f: (c: Control) => Promise<void>) => {
    if (ctl.current) ctl.current.cancelled = true
    const c: Control = { cancelled: false, onProgress: (_p, done, total) => setBusy(tl.working(done + 1, total)) }
    ctl.current = c
    setErr(null); setBusy(tl.working(1, 2))
    try { await f(c) } catch (e) {
      if (e instanceof Cancelled) log.info('net3d', `${what} cancelled`)
      else { log.error('net3d', `${what} failed`, e); setErr(String((e as Error).message ?? e)) }
    } finally { if (ctl.current === c) { ctl.current = null; setBusy(null) } }
  }
  const cancel = () => { if (ctl.current) ctl.current.cancelled = true }

  const doAblate = () => run('Pinned-neuron ablation', async c => {
    const toks = textA(session)
    log.info('net3d', 'Pinned neurons held', { mode, pins: pins.map(key), tokens: toks.length })
    const r = await ablateNeurons(session.model.w, toks, pins, mode, session.ablation, session.steer, c)
    if (!c.cancelled) setAbl(r)
  })
  const doCompare = () => run('Pinned-neuron prompt comparison', async c => {
    const b = tokensB(session, textB)
    if (!b.length) throw new Error(tl.emptyB)
    log.info('net3d', 'Pinned neurons compared on two prompts', { pins: pins.map(key), tokensB: b.length })
    const r = await compareNeurons(session.model.w, textA(session), b, pins, session.ablation, session.steer, c)
    if (!c.cancelled) setCmp(r)
  })

  const colorOf = (p: NeuronRef) => pins.find(q => q.layer === p.layer && q.neuron === p.neuron)?.color ?? '#8a94a6'
  const dot = (p: NeuronRef) => <i className="pl-dot" style={{ background: colorOf(p) }} />
  const label = (p: NeuronRef) => <>{dot(p)}{tn.blockNeuron(p.layer, p.neuron)}</>
  // a result for other pins or another text is kept but marked as out of date
  const sameText = (toks: number[]) => { const a = textA(session); return a.length === toks.length && a.every((x, i) => x === toks[i]) }
  const samePins = (r: { pins: NeuronRef[] }) => r.pins.length === pins.length && r.pins.every((p, i) => key(p) === key(pins[i]))
  const none = pins.length === 0

  return (
    <div className="pn kv3d-card pinlab">
      <p className="h">{tl.title}</p>
      <div className="kv3d-heads pl-tabs" role="tablist">
        {(['ablate', 'compare'] as Tab[]).map(k => <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{tl.tabs[k]}</button>)}
      </div>
      {none && <p className="muted small">{tl.noPins}</p>}

      {tab === 'ablate' && <>
        <p className="muted small">{tl.ablateHelp}</p>
        <div className="kv3d-heads pl-mode">
          {(['zero', 'mean'] as AblateMode[]).map(k => <button key={k} className={mode === k ? 'on' : ''} onClick={() => setMode(k)} title={tl.modeTitle[k]}>{tl.mode[k]}</button>)}
        </div>
        <div className="pl-act">
          <button className="bt" disabled={none || !!busy} onClick={doAblate}>{tl.runAblate(pins.length)}</button>
          {busy && <><span className="muted small">{busy}</span><button className="lnk" onClick={cancel}>{tl.cancel}</button></>}
        </div>
        {err && tab === 'ablate' && <p className="kv3d-note">{err}</p>}
        {abl && <AblateView r={abl} dot={dot} stale={!sameText(abl.tokens) || !samePins(abl) || abl.mode !== mode} />}
      </>}

      {tab === 'compare' && <>
        <p className="muted small">{tl.compareHelp}</p>
        <div className="pl-a"><b>{tl.promptA}</b> <span className="mn" title={decode(textA(session))}>{decode(textA(session).slice(-24))}</span></div>
        <label className="pl-b"><b>{tl.promptB}</b>
          <textarea rows={2} value={textB} placeholder={tl.placeholderB} onChange={e => setTextB(e.target.value)} /></label>
        {session.promptRoles && <p className="muted small">{tl.chatNote}</p>}
        <div className="pl-act">
          <button className="bt" disabled={none || !!busy || !textB.trim()} onClick={doCompare}>{tl.runCompare}</button>
          {busy && <><span className="muted small">{busy}</span><button className="lnk" onClick={cancel}>{tl.cancel}</button></>}
        </div>
        {err && tab === 'compare' && <p className="kv3d-note">{err}</p>}
        {cmp && <CompareView r={cmp} label={label} dot={dot} colorOf={colorOf} stale={!sameText(cmp.a.tokens) || !samePins(cmp)} />}
      </>}
    </div>
  )
}

function AblateView({ r, dot, stale }: { r: AblateResult; dot: (p: NeuronRef) => React.ReactNode; stale: boolean }) {
  const tl = useT().pinLab
  const last = r.tokens[r.tokens.length - 1]
  return <div className="pl-res">
    {stale && <p className="kv3d-note">{tl.stale}</p>}
    <p className="h">{tl.held(r.mode)}</p>
    <table className="pl-tab cmp">
      <thead><tr><th>{tl.neuronShort}</th><th>{tl.before}</th><th>{tl.after}</th></tr></thead>
      <tbody>{r.pins.map((p, i) => <tr key={i}><td className="mn">{dot(p)}{tl.short(p.layer, p.neuron)}</td>
        <td className="mn" title={fmt(r.lastBefore[i])}>{num(r.lastBefore[i])}</td><td className="mn" title={fmt(r.held[i])}>{num(r.held[i])}</td></tr>)}</tbody>
    </table>
    <p className="h"><span>{tl.nextAfter(<em className="mn">“{showToken(last)}”</em>)}</span></p>
    <table className="pl-tab">
      <thead><tr><th>{tl.token}</th><th>{tl.before}</th><th>{tl.after}</th><th>{tl.change}</th></tr></thead>
      <tbody>{r.rows.map(x => {
        const d = x.pAbl - x.pBase
        return <tr key={x.id}>
          <td className="mn">“{showToken(x.id)}”{x.id === r.topBase ? ' ①' : ''}{x.id === r.topAbl && r.topAbl !== r.topBase ? ' ★' : ''}</td>
          <td className="mn">{pct(x.pBase)}</td>
          <td className="mn">{pct(x.pAbl)}</td>
          <td className={'mn ' + (Math.abs(d) < 5e-4 ? 'muted' : d > 0 ? 'hot' : 'cold')}>{pp(d)}</td>
        </tr>
      })}</tbody>
    </table>
    <div className="cap">{tl.ablateCap(r.topAbl !== r.topBase, r.kl.toPrecision(3))}</div>
  </div>
}

function CompareView({ r, label, dot, colorOf, stale }: { r: CompareNeuronsResult; label: (p: NeuronRef) => React.ReactNode; dot: (p: NeuronRef) => React.ReactNode; colorOf: (p: NeuronRef) => string; stale: boolean }) {
  const tl = useT().pinLab
  return <div className="pl-res">
    {stale && <p className="kv3d-note">{tl.stale}</p>}
    <table className="pl-tab cmp">
      <thead><tr><th>{tl.neuronShort}</th><th>A</th><th>B</th><th>B − A</th></tr></thead>
      <tbody>{r.pins.map((p, i) => {
        const a = pinStats(r.a.values[i]), b = pinStats(r.b.values[i]), d = b.last - a.last
        return <tr key={i}><td className="mn">{dot(p)}{tl.short(p.layer, p.neuron)}</td><td className="mn" title={fmt(a.last)}>{num(a.last)}</td><td className="mn" title={fmt(b.last)}>{num(b.last)}</td>
          <td className={'mn ' + (Math.abs(d) < 1e-3 ? 'muted' : d > 0 ? 'hot' : 'cold')} title={fmt(d)}>{num(d)}</td></tr>
      })}</tbody>
    </table>
    <div className="cap">{tl.lastCap}</div>
    {r.pins.map((p, i) => {
      // both strips share one scale per neuron, so their bars can be compared
      const va = r.a.values[i], vb = r.b.values[i]
      let m = 1e-9
      for (const v of [va, vb]) for (const x of v) m = Math.max(m, Math.abs(x))
      return <div key={i} className="pl-pin">
        <p className="h">{label(p)}</p>
        <Strip name="A" toks={r.a.tokens} vals={va} max={m} color={colorOf(p)} />
        <Strip name="B" toks={r.b.tokens} vals={vb} max={m} color={colorOf(p)} />
      </div>
    })}
    <div className="cap">{tl.stripCap}</div>
  </div>
}

/** One bar per token (newest 40): up = positive, down = negative; hover for the token and value; the peak is labelled. */
function Strip({ name, toks, vals, max, color }: { name: string; toks: number[]; vals: Float32Array; max: number; color: string }) {
  const tl = useT().pinLab
  const N = 40, from = Math.max(0, toks.length - N)
  const s = pinStats(vals)
  return <div className="pl-strip">
    <span className="pl-sn">{name}</span>
    <div className="pl-bars">
      {Array.from(vals.slice(from)).map((v, k) => {
        const i = from + k, h = Math.round((Math.abs(v) / max) * 14)
        return <i key={i} title={tl.barTip(i + 1, showToken(toks[i]), fmt(v))} className={v < 0 ? 'neg' : ''}
          style={{ height: `${Math.max(1, h)}px`, background: v < 0 ? undefined : color, outline: i === s.peakAt ? '1px solid #fff' : undefined }} />
      })}
    </div>
    <span className="pl-peak mn" title={tl.peakTitle}>{tl.peak(showToken(toks[s.peakAt]), fmt(s.peak))}</span>
  </div>
}
