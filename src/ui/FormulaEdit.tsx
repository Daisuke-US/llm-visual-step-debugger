// Edited formulas in the Debugger: the formula box with its edit panel, the list of edited formulas (up to MAX_EDITS
// switched on at once) with the texts of the edited and original runs, and the comparison of each step with the
// original model (run in lockstep by the session).
import { useEffect, useMemo, useState } from 'react'
import type { OpKind, Step } from '../engine/model'
import { opAt, type EditChange, type Session } from '../engine/session'
import { cleanInput, parseFormula, FUNC_NAMES, MAX_LENGTH, type FormulaError } from '../engine/formula'
import { blocksScope, editFor, editSpec, entriesApplied, entryInRun, fillPreset, HEAD_OPS, listText, parseIndexList, putEntry, sameScope, refuseOn, MAX_EDITS, type EditEntry, type EditPreset, type EditScope, type EditSpec, type EntryRefusal } from '../engine/formulaOps'
import { showToken } from '../engine/tokenizer'
import { opInfo } from './opinfo'
import { fmt } from './Heatmap'
import { useT } from './i18n'
import { MathFormula } from './MathText'

/** The Debugger's list of edited formulas and the way to run with it. */
export interface FxControl {
  entries: readonly EditEntry[]
  /** change the list without running (the panel shows the change as not applied yet) */
  setEntries: (list: EditEntry[]) => void
  /** start a new run with the switched-on entries of `list`, stopping at `at` (default: the first edited op) */
  run: (list: EditEntry[], at?: { layer: number; kind: OpKind }) => void
  /** use the switched-on entries of `list` in this run from the next computed op, without a new run */
  applyNow: (list: EditEntry[]) => void
  /** id for a new entry */
  nextId: () => number
}

/** Key prefix of an op's variable explanations in the dictionaries (fx.vars). */
function varGroup(kind: OpKind): string {
  if (kind === 'qkv' || kind === 'attn_proj' || kind === 'mlp_fc' || kind === 'gate_up' || kind === 'mlp_proj') return 'lin'
  if (kind === 'ln1' || kind === 'ln2' || kind === 'ln_f') return 'norm'
  return kind
}

/** The edit's formula as shown: left-hand side, expression, closing bracket. */
export const editedFormula = (spec: EditSpec, expr: string) => `${spec.lhs} ${expr}${spec.rhs ? ' ' + spec.rhs : ''}`

export function FormulaBox({ session, step, formula, fx }: { session: Session; step: Step; formula: string; fx?: FxControl }) {
  const tf = useT().fx
  const [open, setOpen] = useState(false)
  const spec = editSpec(step.kind, session.model.arch.id, session.model.cfg)
  // a new step closes the panel only when the op changes
  useEffect(() => { setOpen(false) }, [step.kind, step.layer, session])
  const expr = step.editExpr ?? editFor(session.edits, step.kind, step.layer)?.expr
  const now = editFor(session.edits, step.kind, step.layer)?.expr
  // computed before the last mid-run change, with other formulas than the op has now
  const before = stepBeforeChange(session, step) && (now ?? null) !== (step.edited ? expr ?? null : null)
  return (
    <div className="fxwrap">
      <div className={'fx fxrow' + (step.edited ? ' fxedited' : '')}>
        {step.edited && expr && spec
          ? <span className="fxlines"><s>{formula}</s><span className="fxnew">{editedFormula(spec, expr)}</span></span>
          : <span className="fxlines">{formula}</span>}
        {spec && fx && <button className={'bt fxbt' + (open ? ' on' : '')} disabled={session.running} title={tf.editTitle} onClick={() => setOpen(o => !o)}>{open ? tf.close : tf.edit}</button>}
      </div>
      {before && <div className="fxwarn small">{tf.beforeChange}</div>}
      {open && spec && fx && <EditPanel session={session} step={step} spec={spec} fx={fx} />}
    </div>
  )
}

/** true when `step` was computed before the run's last mid-run change of the formulas */
function stepBeforeChange(session: Session, step: Step): boolean {
  const c = session.editChanges[session.editChanges.length - 1]
  return !!c && (step.tokenIndex < c.tokenIndex || (step.tokenIndex === c.tokenIndex && step.index < c.index))
}

/** Where a mid-run change starts, as shown: "Token #3 · Block 1 · LN 2" (the first op computed with the new formulas). */
export function changeWhere(t: ReturnType<typeof useT>, session: Session, c: EditChange): string {
  const { layer, kind } = opAt(session.model.cfg.nLayer, c.index, session.model.arch)
  return `${t.fx.tokenAt(c.tokenIndex + 1)}${layer >= 0 ? ` · ${t.dbg.block} ${layer}` : ''} · ${opInfo(kind, session.model.arch.id).title}`
}

function EditPanel({ session, step, spec, fx }: { session: Session; step: Step; spec: EditSpec; fx: FxControl }) {
  const t = useT()
  const tf = t.fx
  // the list's entry for this op here (switched on or off), else the run's edit of it
  const cur = editFor(fx.entries, step.kind, step.layer) ?? editFor(session.edits, step.kind, step.layer) ?? null
  const [refusal, setRefusal] = useState<EntryRefusal | null>(null)
  const [text, setText] = useState(cur?.expr ?? spec.def)
  const [removed, setRemoved] = useState('')
  const [cut, setCut] = useState(false)
  const [scope, setScope] = useState<'one' | 'all' | 'list'>(cur?.layer === 'all' ? 'all' : Array.isArray(cur?.layer) ? 'list' : 'one')
  const nLayer = session.model.cfg.nLayer, nHead = session.model.cfg.nHead
  const [blocksText, setBlocksText] = useState(Array.isArray(cur?.layer) ? listText(cur.layer).replace(/–/g, '-') : '')
  const [headsText, setHeadsText] = useState(cur?.heads ? listText(cur.heads).replace(/–/g, '-') : '')
  const perHead = HEAD_OPS.includes(step.kind)
  const blockList = scope === 'list' ? parseIndexList(blocksText, nLayer) : null
  const headList = perHead && headsText.trim() ? parseIndexList(headsText, nHead) : null
  const scopeBad = (scope === 'list' && !blockList) || (perHead && !!headsText.trim() && !headList)
  const heads = headList && headList.length < nHead ? headList : undefined
  // the slider preset being tuned and its values (the sliders show while the text is that preset's expression)
  const [tuned, setTuned] = useState<{ p: EditPreset; values: Record<string, number> } | null>(() => {
    for (const p of spec.presets) {
      if (!p.params || !cur) continue
      const values = presetValues(p, cur.expr)
      if (values) return { p, values }
    }
    return null
  })
  const tuning = tuned && text.trim() === fillPreset(tuned.p, tuned.values) ? tuned : null
  // the reason line of the variant in the box, when its formula looks different from its label
  const why = whyText(tf, spec, text)
  const pick = (p: EditPreset) => {
    const values = Object.fromEntries((p.params ?? []).map(q => [q.name, q.value]))
    setTuned(p.params ? { p, values } : null)
    setText(fillPreset(p, values)); setRemoved(''); setCut(false)
  }
  const slide = (name: string, v: number) => {
    if (!tuning) return
    const values = { ...tuning.values, [name]: v }
    setTuned({ p: tuning.p, values }); setText(fillPreset(tuning.p, values))
  }
  const parsed = useMemo(() => parseFormula(text, spec.vars), [text, spec])
  const group = varGroup(step.kind)
  const isDefault = text.trim() === spec.def
  const at = { layer: step.layer, kind: step.kind }
  // the switched-on entry that changes this op here (back to the original formula switches it off)
  const onHere = fx.entries.find(e => e.on && editFor([e], step.kind, step.layer))
  const backToOriginal = () => {
    setText(spec.def); setRefusal(null)
    fx.run(fx.entries.map(e => (e === onHere ? { ...e, on: false } : e)), at)
  }
  const target = !spec.inBlock ? step.layer : scope === 'all' ? 'all' : scope === 'list' && blockList ? blocksScope(blockList, nLayer) : step.layer
  /**
   * put this formula in the list, switched on; 'run': also run again from the start with the list; 'now': also use the
   * list in this run from the next computed op; 'list': only the list changes
   */
  const apply = (how: 'run' | 'now' | 'list') => {
    if (!parsed.ok || scopeBad) return
    if (isDefault) {
      const off = fx.entries.map(e => (e === onHere ? { ...e, on: false } : e))
      setRefusal(null)
      if (how === 'run') backToOriginal()
      else if (how === 'now') fx.applyNow(off)
      else fx.setEntries(off)
      return
    }
    const r = putEntry(fx.entries, step.kind, target, text, fx.nextId(), heads)
    if (!r.ok) { setRefusal(r.refusal); return }
    setRefusal(null)
    if (how === 'run') fx.run(r.list, at)
    else if (how === 'now') fx.applyNow(r.list)
    else fx.setEntries(r.list)
  }
  // this formula is in the list, switched on, but the run does not use it yet
  const listed = fx.entries.find(e => e.on && e.kind === step.kind && sameScope(e, { layer: target, heads }) && e.expr === text.trim())
  const waiting = !!listed && !entryInRun(listed, session.edits)
  return (
    <div className="fxpanel">
      <div className="fxsec">{tf.presetsLabel}</div>
      <div className="fxchips">
        <button className={'bt fxchip' + (isDefault ? ' on' : '')} onClick={() => { setText(spec.def); setRemoved(''); setCut(false); setRefusal(null) }}>{tf.original}</button>
        {spec.presets.map(p => {
          const on = p.params ? tuning?.p.id === p.id : text.trim() === p.expr
          return <button key={p.id} className={'bt fxchip' + (on ? ' on' : '')} title={presetTitle(tf, spec, p)} onClick={() => pick(p)}>{tf.presets[p.id] ?? p.id}</button>
        })}
      </div>
      {tuning && (
        <div className="fxsliders">
          {tuning.p.params!.map(q => (
            <label key={q.name} className="fxslider">
              <span className="mn">{q.name}</span>
              <input type="range" min={q.min} max={q.max} step={q.step} value={tuning.values[q.name]} aria-label={q.name}
                onChange={e => slide(q.name, Number(e.target.value))} />
              <span className="mn fxsv">{+tuning.values[q.name].toFixed(3)}</span>
            </label>
          ))}
        </div>
      )}
      <div className="fxsec">{tf.writeLabel}</div>
      <div className="fxinput">
        <span className="mn fxlhs">{spec.lhs}</span>
        <input className="mn" aria-label={tf.inputLabel} spellCheck={false} autoComplete="off" value={text}
          onChange={e => { const c = cleanInput(e.target.value); setText(c.text); setRemoved(c.removed); setCut(c.cut) }}
          onKeyDown={e => { if (e.key === 'Enter') apply('run') }} />
        {spec.rhs && <span className="mn fxlhs">{spec.rhs}</span>}
      </div>
      {removed && <div className="fxwarn">{tf.removed(removed)}</div>}
      {cut && <div className="fxwarn">{tf.cut(MAX_LENGTH)}</div>}
      {why && <div className="fxwhy">{why}</div>}
      {parsed.ok ? <div className="fxok">{tf.ready}</div> : <ErrorLine text={text} error={parsed.error} />}
      <div className="fxnames">
        <span className="muted">{tf.namesLabel}</span>
        {spec.vars.map(v => <span key={v} className="fxvar"><code>{v}</code> {tf.vars[`${group}.${v}`] ?? ''}</span>)}
      </div>
      <div className="fxnames"><span className="muted">{tf.funcsLabel}</span><code className="fxfuncs">{FUNC_NAMES.join(' ')} pi</code></div>
      <div className="fxactions">
        {spec.inBlock && (
          <span className="fxscope" role="radiogroup" aria-label={tf.scopeLabel}>
            <span className="muted">{tf.scopeLabel}</span>
            <label><input type="radio" checked={scope === 'one'} onChange={() => setScope('one')} /> {tf.scopeBlock(step.layer)}</label>
            <label><input type="radio" checked={scope === 'all'} onChange={() => setScope('all')} /> {tf.scopeAll}</label>
            <label><input type="radio" checked={scope === 'list'} onChange={() => setScope('list')} /> {tf.scopeList}</label>
            {scope === 'list' && <input className="mn fxlist" aria-label={tf.scopeList} placeholder={tf.scopeListPh} value={blocksText} spellCheck={false} onChange={e => setBlocksText(e.target.value)} />}
          </span>
        )}
        {perHead && (
          <label className="fxscope" title={tf.headsTitle}>
            <span className="muted">{tf.headsLabel}</span>
            <input className="mn fxlist" aria-label={tf.headsLabel} placeholder={tf.headsPh} value={headsText} spellCheck={false} onChange={e => setHeadsText(e.target.value)} />
          </label>
        )}
        <button className="bt p" disabled={!parsed.ok || scopeBad || session.running} onClick={() => apply('run')}>{tf.apply}</button>
        <button className="bt p" disabled={!parsed.ok || scopeBad || !session.canApplyNow} title={session.finished ? tf.finishedNote : tf.applyNowTitle} onClick={() => apply('now')}>{tf.applyNow}</button>
        <button className="bt" disabled={!parsed.ok || scopeBad || session.running} title={tf.addOnlyTitle} onClick={() => apply('list')}>{tf.addOnly}</button>
        <button className="bt" disabled={!onHere || session.running} title={tf.resetTitle} onClick={backToOriginal}>{tf.reset}</button>
      </div>
      {scopeBad && <div className="fxerr">{tf.badList(scope === 'list' && !blockList ? nLayer : nHead)}</div>}
      {waiting && !refusal && <div className="fxwarn">{tf.addedNote}</div>}
      {refusal && <div className="fxerr" role="alert" ref={el => el?.scrollIntoView({ block: 'nearest' })}>{refusalText(t, refusal, session)}</div>}
      <div className="muted small">{tf.note} {tf.inferenceOnly}</div>
    </div>
  )
}

/** Hover text of a variant button: its formula and, when the label's number is not the one in the formula, why. */
export function presetTitle(tf: ReturnType<typeof useT>['fx'], spec: EditSpec, p: EditPreset): string {
  const why = tf.presetWhy[p.id]
  return editedFormula(spec, fillPreset(p)) + (why ? `\n${why}` : '')
}

/**
 * Why the formula `text` of a variant looks different from the variant's label, or undefined when there is nothing to
 * explain. A slider variant counts with any number, and with the name itself (c, the number a What if sweep changes).
 */
export function whyText(tf: ReturnType<typeof useT>['fx'], spec: EditSpec, text: string): string | undefined {
  const s = text.trim()
  const p = spec.presets.find(p => s === p.expr.replace(/[{}]/g, '') || (p.params && presetValues(p, s)))
  return p && tf.presetWhy[p.id]
}

/** The slider values that give `expr` with preset `p`, or null when the expression is not that preset. */
function presetValues(p: EditPreset, expr: string): Record<string, number> | null {
  const names: string[] = []
  const re = p.expr.replace(/[.*+?^$()|[\]\\]/g, '\\$&').replace(/\{([^}]+)\}/g, (_m, n: string) => { names.push(n); return '(-?[0-9.]+)' })
  const m = new RegExp('^' + re + '$').exec(expr.trim())
  if (!m) return null
  return Object.fromEntries(names.map((n, i) => [n, Number(m[i + 1])]))
}

export function ErrorLine({ text, error }: { text: string; error: FormulaError }) {
  const tf = useT().fx
  const e = tf.errors
  let msg: string
  switch (error.code) {
    case 'empty': msg = e.empty(); break
    case 'long': msg = e.long(error.max); break
    case 'char': msg = e.char(error.ch); break
    case 'name': msg = e.name(error.name); break
    case 'arity': msg = e.arity(error.name, error.n); break
    case 'notfunc': msg = e.notfunc(error.name); break
    case 'paren': msg = e.paren(); break
    case 'number': msg = e.number(); break
    case 'big': msg = e.big(); break
    default: msg = e.syntax()
  }
  const pos = 'pos' in error ? error.pos : -1
  return (
    <div className="fxerr">
      {msg}{pos >= 0 && tf.at(pos + 1)}
      {pos >= 0 && text.trim() && <code className="fxerrsrc">{text.slice(0, pos)}<mark>{text.slice(pos, pos + 1) || ' '}</mark>{text.slice(pos + 1)}</code>}
    </div>
  )
}

/** Where an edit applies, as shown: "All blocks", "Block n", "Blocks 0–3, 7" (+ " · heads 0, 2"), or '' outside the blocks. */
export function whereText(t: ReturnType<typeof useT>, layer: EditScope, heads?: readonly number[]): string {
  const w = layer === 'all' ? t.fx.scopeAll : Array.isArray(layer) ? t.fx.scopeBlocks(listText(layer)) : layer >= 0 ? `${t.dbg.block} ${layer}` : ''
  return heads ? `${w} · ${t.fx.scopeHeads(listText(heads))}` : w
}

/** One edit as a line of text: where · op · edited formula (status bar, messages). */
export function editLine(t: ReturnType<typeof useT>, session: Session, e: Pick<EditEntry, 'kind' | 'layer' | 'heads' | 'expr'>): string {
  const spec = editSpec(e.kind, session.model.arch.id, session.model.cfg)
  const where = whereText(t, e.layer, e.heads)
  return `${where}${where ? ' · ' : ''}${opInfo(e.kind, session.model.arch.id).title} · ${spec ? editedFormula(spec, e.expr) : e.expr}`
}

/** Why an entry could not be switched on, as a sentence. */
function refusalText(t: ReturnType<typeof useT>, r: EntryRefusal, session: Session): string {
  return r.code === 'max' ? t.fx.refuseMax(MAX_EDITS) : t.fx.refuseOverlap(editLine(t, session, r.other))
}

/**
 * The list of edited formulas, always in view above the Debugger: how many are on, each entry (switch on/off, edit
 * the formula, delete), changes not applied yet, and the texts of the edited run and of the original model.
 * While no edit is on and the run uses none, it folds to one line so the op panel below gets the height.
 */
export function EditPanelList({ session, fx }: { session: Session; fx: FxControl }) {
  const t = useT()
  const tf = t.fx
  const [errors, setErrors] = useState<Record<number, string>>({})
  const [editing, setEditing] = useState<number | null>(null)
  // the reader opened the folded list; a new run folds it again
  const [open, setOpen] = useState(false)
  useEffect(() => { setOpen(false) }, [session])
  const list = fx.entries
  if (!list.length && !session.edits.length && !session.compared) return null
  const onCount = list.filter(e => e.on).length
  const pending = !entriesApplied(list, session.edits)
  const toggle = (e: EditEntry) => {
    if (!e.on) {
      const r = refuseOn(list, e)
      if (r) { setErrors({ [e.id]: refusalText(t, r, session) }); return }
    }
    setErrors({})
    setOpen(true) // switching the last row off must not fold the list under the pointer
    fx.setEntries(list.map(o => (o.id === e.id ? { ...o, on: !o.on } : o)))
  }
  const remove = (e: EditEntry) => { setErrors({}); setOpen(true); fx.setEntries(list.filter(o => o.id !== e.id)) }
  const save = (e: EditEntry, expr: string) => { setEditing(null); fx.setEntries(list.map(o => (o.id === e.id ? { ...o, expr: expr.trim() } : o))) }
  const allOff = () => { setErrors({}); fx.run(list.map(e => ({ ...e, on: false }))) }
  const canFold = !onCount && !session.edits.length && !session.compared && !session.preparing
  const title = canFold
    ? <button className="foldbt" aria-expanded={open} title={open ? tf.listFold : tf.listOpen} onClick={() => setOpen(o => !o)}><i>{open ? '▾' : '▸'}</i> <b>✎ {tf.listTitle}</b></button>
    : <b>✎ {tf.listTitle}</b>
  if (canFold && !open) return (
    <div className="fxbanner folded">
      <div className="fxbhead">
        {title}
        <span className="fxcount">{tf.listCount(0, MAX_EDITS)}</span>
        <span className="muted small">{tf.noneOn}</span>
      </div>
    </div>
  )
  return (
    <div className="fxbanner">
      <div className="fxbhead">
        {title}
        <span className={'fxcount' + (onCount ? ' on' : '')}>{tf.listCount(onCount, MAX_EDITS)}</span>
        {pending && <span className="fxpending">{tf.pending}</span>}
        <span className="fxbtns">
          <button className="bt p" disabled={!pending || session.running} title={tf.applyAllTitle} onClick={() => { setErrors({}); fx.run([...list]) }}>{tf.applyAll}</button>
          <button className="bt p" disabled={!pending || !session.canApplyNow} title={session.finished ? tf.finishedNote : tf.applyAllNowTitle} onClick={() => { setErrors({}); fx.applyNow([...list]) }}>{tf.applyAllNow}</button>
          <button className="bt" disabled={(!onCount && !session.edits.length) || session.running} title={tf.resetAllTitle} onClick={allOff}>{tf.resetAll}</button>
        </span>
      </div>
      <div className="fxrows">
        {/* two columns (first half left, the rest right), each scrolling sideways when a formula is long */}
        {[list.slice(0, Math.ceil(list.length / 2)), list.slice(Math.ceil(list.length / 2))].map((col, ci) => col.length > 0 && <div key={ci} className="fxcol">
        {col.map(e => {
          const spec = editSpec(e.kind, session.model.arch.id, session.model.cfg)
          const inRun = entryInRun(e, session.edits)
          const changed = e.on !== inRun
          const where = whereText(t, e.layer, e.heads)
          return (
            <div key={e.id} className={'fxitem' + (e.on ? ' on' : '')}><div className="fxline">
              <label className="fxon" title={tf.onTitle}><input type="checkbox" checked={e.on} disabled={session.running} onChange={() => toggle(e)} /> {e.on ? tf.on : tf.off}</label>
              <span className="fxop">{opInfo(e.kind, session.model.arch.id).title}{where && <span className="muted"> · {where}</span>}</span>
              {editing === e.id && spec
                ? <RowEditor spec={spec} expr={e.expr} onSave={x => save(e, x)} onCancel={() => setEditing(null)} />
                : <span className="mn fxchg" title={spec ? `${editedFormula(spec, spec.def)} → ${editedFormula(spec, e.expr)}` : e.expr}>{spec && <><MathFormula className="fxold" lhs={spec.lhs} expr={spec.def} rhs={spec.rhs} /> → </>}{spec ? <MathFormula className="fxnew" lhs={spec.lhs} expr={e.expr} rhs={spec.rhs} /> : e.expr}</span>}
              {changed && <span className="fxpending small">{tf.notApplied}</span>}
              {editing !== e.id && <button className="lnk" disabled={session.running} title={tf.rowEdit} aria-label={tf.rowEdit} onClick={() => setEditing(e.id)}>✎</button>}
              <button className="lnk" disabled={session.running} title={tf.rowDelete} aria-label={tf.rowDelete} onClick={() => remove(e)}>✕</button>
              </div>
              {errors[e.id] && <div className="fxerr fxrowerr" role="alert">{errors[e.id]}</div>}
            </div>
          )
        })}
        </div>)}
      </div>
      {session.preparing && <div className="fxpending small" role="status">{tf.preparing}</div>}
      {session.editChanges.length > 0 && (
        <div className="fxchanges small">
          {session.editChanges.map((c, i) => <div key={i}>⇢ {tf.changeLine(changeWhere(t, session, c), c.count, c.afterGpu)}</div>)}
          <div className="muted">{tf.keptNote}</div>
        </div>
      )}
      {session.compared && <RunTexts session={session} />}
      {list.length > 0 && !session.edits.length && <div className={pending ? 'fxpending small' : 'muted small'}>{pending && onCount ? tf.waitingOn(onCount) : tf.noneOn}</div>}
    </div>
  )
}

/** Edit an entry's formula in its row: Enter keeps it (not applied until the run starts again), Esc cancels. */
function RowEditor({ spec, expr, onSave, onCancel }: { spec: EditSpec; expr: string; onSave: (expr: string) => void; onCancel: () => void }) {
  const tf = useT().fx
  const [text, setText] = useState(expr)
  const parsed = useMemo(() => parseFormula(text, spec.vars), [text, spec])
  const save = () => { if (parsed.ok && text.trim() !== spec.def) onSave(text) }
  return (
    <span className="fxrowedit">
      <span className="mn fxlhs">{spec.lhs}</span>
      <input className="mn" autoFocus aria-label={tf.inputLabel} spellCheck={false} autoComplete="off" value={text}
        onChange={e => setText(cleanInput(e.target.value).text)}
        onKeyDown={e => { if (e.key === 'Enter') save(); else if (e.key === 'Escape') onCancel() }} />
      {spec.rhs && <span className="mn fxlhs">{spec.rhs}</span>}
      <button className="bt" disabled={!parsed.ok || text.trim() === spec.def} onClick={save}>{tf.rowSave}</button>
      <button className="bt" onClick={onCancel}>{tf.rowCancel}</button>
      {!parsed.ok ? <ErrorLine text={text} error={parsed.error} /> : text.trim() === spec.def ? <span className="fxerr">{tf.rowSameAsOriginal}</span> : null}
    </span>
  )
}

/** The texts of the edited run and of the original model, and where they start to differ. */
function RunTexts({ session }: { session: Session }) {
  const tf = useT().fx
  const mine = session.generated.map(g => g.id)
  const orig = session.originalText
  const n = Math.min(mine.length, orig?.ids.length ?? 0)
  let div = -1
  for (let i = 0; i < n; i++) if (mine[i] !== orig!.ids[i]) { div = i; break }
  const text = (ids: number[]) => ids.map((id, i) => <span key={i} className={div >= 0 && i >= div ? 'fxdiv' : undefined}>{showToken(id)}</span>)
  return (
    <>
      <div className="fxtexts mn">
        <div><span className="muted">{tf.editedText}</span><span className="fxtx">{text(mine)}</span></div>
        <div><span className="muted">{tf.originalText}</span><span className="fxtx">{orig ? text(orig.ids) : null}{orig && !orig.done && <span className="muted">{tf.computing}</span>}</span></div>
      </div>
      <div className="muted small">{orig && n > 0 && <>{div >= 0 ? tf.diverges(div + 1) : tf.same} </>}{tf.inferenceOnly}{session.cpuForEdit && <> {tf.cpuNote}</>}</div>
    </>
  )
}

export type CompareView = 'edited' | 'original' | 'diff'

/** edited − original, 0 where both are the same (including masked −∞ cells) or either is not finite */
function diffOf(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length)
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i]
    out[i] = x === y || !Number.isFinite(x) || !Number.isFinite(y) ? 0 : x - y
  }
  return out
}

const changeCache = new WeakMap<Step, number>()
/** Size of the change of an edited-run step from its original twin: ‖edited − original‖ / ‖original‖ over finite cells. */
export function relChange(e: Step, o: Step): number {
  const hit = changeCache.get(e)
  if (hit !== undefined) return hit
  let dd = 0, oo = 0
  const a = e.data, b = o.data
  if (a.length === b.length) for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i]
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue
    dd += (x - y) * (x - y); oo += y * y
  }
  const r = a.length !== b.length ? 1 : dd === 0 ? 0 : Math.sqrt(dd) / (Math.sqrt(oo) || 1)
  changeCache.set(e, r)
  return r
}

export const pctText = (r: number) => (r === 0 ? '0%' : r < 0.001 ? '<0.1%' : `${(r * 100).toFixed(r < 0.1 ? 1 : 0)}%`)

/** A copy of `step` that shows other data (the data field is kept out of enumeration, as in the engine). */
function withData(step: Step, data: Float32Array, sample = step.sample): Step {
  const s: Step = { ...step, sample }
  Object.defineProperty(s, 'data', { value: data, enumerable: false })
  return s
}

/** The step to draw for the chosen view, and whether a difference view is possible. */
export function viewStep(session: Session, step: Step, view: CompareView): { shown: Step; twin?: Step; canDiff: boolean } {
  const twin = session.compared ? session.shadowAt(session.cursor) : undefined
  if (!twin || twin.kind !== step.kind || twin.layer !== step.layer) return { shown: step, canDiff: false }
  const canDiff = step.kind !== 'probs' && step.kind !== 'sample' && twin.data.length === step.data.length
  if (view === 'original') return { shown: withData(step, twin.data, twin.sample), twin, canDiff }
  if (view === 'diff' && canDiff) return { shown: withData(step, diffOf(step.data, twin.data)), twin, canDiff }
  return { shown: step, twin, canDiff }
}

/** View switch (edited / original / difference) and how much this step differs from the original model. */
export function CompareBar({ step, twin, view, setView, canDiff }: { step: Step; twin: Step; view: CompareView; setView: (v: CompareView) => void; canDiff: boolean }) {
  const tf = useT().fx
  const st = useMemo(() => {
    const a = step.data, b = twin.data
    let mx = 0, sum = 0, n = 0
    if (a.length === b.length) for (let i = 0; i < a.length; i++) {
      const x = a[i], y = b[i]
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue
      const d = Math.abs(x - y); if (d > mx) mx = d; sum += d; n++
    }
    return { mx, mean: sum / (n || 1), rel: relChange(step, twin) }
  }, [step, twin])
  const views: CompareView[] = canDiff ? ['edited', 'original', 'diff'] : ['edited', 'original']
  return (
    <div className="fxcompare">
      <span className="muted">{tf.viewLabel}</span>
      <span className="fxseg" role="tablist">
        {views.map(v => <button key={v} role="tab" aria-selected={view === v} className={view === v ? 'on' : ''} onClick={() => setView(v)}>{tf.view[v]}</button>)}
      </span>
      <span className="fxstats">{st.mx === 0 ? tf.unchanged : tf.diffStats(fmt(st.mx, 3), fmt(st.mean, 3), pctText(st.rel))}</span>
    </div>
  )
}
