// "What if" tab of the Experiment page: the original model against the same model with edited formulas, on the
// same prompt and settings (engine/whatIf.ts). The tab keeps its own list of edited formulas (up to MAX_EDITS on, as
// in the Debugger), can copy the Debugger's list, compares the free texts and the same token sequence (KL, entropy,
// rank), measures the inside of the model, sweeps the number c of one formula, and exports the result for analysis.
import { useMemo, useState, useSyncExternalStore } from 'react'
import { showToken } from '../engine/tokenizer'
import { ARCHS, type ArchId, type OpKind } from '../engine/model'
import { cleanInput, parseFormula, FUNC_NAMES } from '../engine/formula'
import { blocksScope, editSpec, fillPreset, HEAD_OPS, parseIndexList, putEntry, refuseOn, MAX_EDITS, type EditEntry, type EditPreset, type EditScope, type EntryRefusal } from '../engine/formulaOps'
import { parseValues, SWEEP_NAME, usesSweepName, type InsideRow, type SweepResult, type WhatIfResult } from '../engine/whatIf'
import type { GenSettings } from '../engine/session'
import type { TokenRole } from '../engine/chat'
import type { ExperimentStore } from './experiment'
import { useT } from './i18n'
import { pct, PromptBox, ResultPane, RunProgress, ScoreView, TextRow, type PromptState } from './ExperimentView'
import { editedFormula, ErrorLine, presetTitle, whereText, whyText } from './FormulaEdit'
import { opInfo } from './opinfo'
import { MathFormula } from './MathText'
import { fmt } from './Heatmap'
import { analysisCsv, analysisJson, type AnalysisTable } from './whatIfExport'
import { downloadText } from './ExportBar'
import type { ModelDef } from '../engine/models'

/** The Debugger's list and a way to open the Debugger with a list of edits (from App). */
export interface WhatIfFx {
  entries: readonly EditEntry[]
  open: (tokens: number[], settings: GenSettings, roles: TokenRole[] | null, list: EditEntry[]) => void
}

type Props = { store: ExperimentStore; model: ModelDef; p: PromptState; fx?: WhatIfFx }

const FIRST_IDEAS: { kind: OpKind; layer: number | 'all'; expr: string; llama?: boolean }[] = [
  { kind: 'scores', layer: 'all', expr: 's * sqrt(d) / c' },
  { kind: 'softmax', layer: 'all', expr: 's / 2' },
  { kind: 'resid2', layer: 0, expr: 'x + 0.5 * m' },
]

/** Ops whose formula can be edited, in model order (the embedding first, the logits last). */
function editableOps(store: ExperimentStore): OpKind[] {
  const cfg = store.weights.config
  const a = ARCHS[cfg.arch]
  return (['embed', ...a.layerOps, ...a.finalOps] as OpKind[]).filter(k => editSpec(k, cfg.arch, cfg))
}

export function WhatIfTab({ store, model, p, fx }: Props) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const tw = t.wi
  const { opts, wi: r, wiSweep: sw } = store
  const cfg = store.weights.config
  const list = opts.wiEntries
  const on = list.filter(e => e.on)
  const sweepOn = on.filter(e => usesSweepName(e.expr, editSpec(e.kind, cfg.arch, cfg)?.vars ?? []))
  const settings = p.settings
  const runSettings = { prompt: p.tokens, settings, entries: list, reference: opts.wiRef, inside: opts.wiInside }
  const stale = r && (JSON.stringify(r.prompt) !== JSON.stringify(p.tokens) || JSON.stringify(r.settings) !== JSON.stringify(settings) || r.reference !== opts.wiRef || r.inside !== opts.wiInside
    || JSON.stringify(r.edits) !== JSON.stringify(on.map(e => ({ kind: e.kind, layer: e.layer, ...(e.heads ? { heads: e.heads } : {}), expr: e.expr }))))
  const values = parseValues(opts.wiSweepValues)
  const setList = (l: EditEntry[]) => store.setOpts({ wiEntries: l })
  const nextId = () => list.reduce((m, e) => Math.max(m, e.id), 0) + 1
  const why = p.empty ? t.exp.openNeedPrompt : !on.length ? tw.needEdit : sweepOn.length ? tw.needNoC(SWEEP_NAME) : null
  const sweepWhy = p.empty ? t.exp.openNeedPrompt : sweepOn.length !== 1 ? tw.sweepNeedOne(SWEEP_NAME) : !values ? tw.sweepBadValues : null
  const copyDebugger = () => {
    if (!fx) return
    let id = nextId()
    setList(fx.entries.map(e => ({ ...e, id: id++ })))
  }
  const idea = (i: typeof FIRST_IDEAS[number]) => {
    const r = putEntry(list, i.kind, i.layer, i.expr, nextId())
    if (r.ok) setList(r.list)
  }
  return (
    <>
      <div className="toolbar">
        {store.running
          ? <button className="bt p" onClick={() => store.cancel()}>{t.exp.cancel}</button>
          : <span title={why ?? tw.runTitle}><button className="bt p" id="wiRun" disabled={!!why} onClick={() => store.runWhatIf(runSettings)}>{tw.run}</button></span>}
        <button className={'bt' + (opts.greedy ? ' on' : '')} onClick={() => store.setOpts({ greedy: !opts.greedy })} title={t.exp.greedyTitle}>{opts.greedy ? '✓ ' : ''}{t.exp.temp0}</button>
        <label className="bt" style={{ fontWeight: 400 }}>{t.exp.newTokens}
          <input id="wiTokens" type="number" min={1} max={200} value={opts.newTokens} onChange={e => store.setOpts({ newTokens: Math.min(200, Math.max(0, Math.trunc(+e.target.value) || 0)) })} onBlur={() => { if (opts.newTokens < 1) store.setOpts({ newTokens: 1 }) }} style={{ width: 64, padding: '2px 6px' }} />
        </label>
        <span className="sep" />
        <span title={!on.length ? tw.needEdit : p.empty ? t.exp.openNeedPrompt : tw.openTitle}>
          <button className="bt dbgbtn" disabled={!fx || store.running || p.empty || !on.length || sweepOn.length > 0} onClick={() => fx?.open(p.tokens, settings, p.roles, list)}>{t.exp.openDebugger}</button>
        </span>
        <span className="status">{store.running ? <>{t.engine(store.phase)}{store.total > 1 ? ` ${Math.min(store.done + 1, store.total)} / ${store.total}` : ''}…</> : r ? tw.done((r.ms / 1000).toFixed(1)) : ''}</span>
        <RunProgress store={store} />
      </div>
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{tw.listTitle}<span className={'fxcount' + (on.length ? ' on' : '')}>{t.fx.listCount(on.length, MAX_EDITS)}</span></p>
            <EntryList store={store} />
            <AddEdit store={store} />
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8 }}>
              {fx && <button className="bt" disabled={!fx.entries.length || store.running} title={tw.copyTitle} onClick={copyDebugger}>{tw.copy(fx.entries.length)}</button>}
              <button className="bt" disabled={!list.length || store.running} onClick={() => setList([])}>{tw.clear}</button>
            </div>
            {!list.length && <div className="muted small" style={{ marginTop: 8 }}>
              {tw.ideas}
              {FIRST_IDEAS.map((i, k) => <button key={k} className="sample" onClick={() => idea(i)}>{opInfo(i.kind, cfg.arch).title} · {i.layer === 'all' ? t.fx.scopeAll : `${t.dbg.block} ${i.layer}`} · <code>{i.expr}</code></button>)}
            </div>}
            <p className="muted small" style={{ margin: '8px 0 0' }}>{t.fx.inferenceOnly}</p>
          </div>
          <PromptBox model={model} p={p} />
          <div className="pn">
            <p className="h">{tw.optionsTitle}</p>
            <div className="wiopts">
              <span className="muted">{tw.refLabel}</span>
              <span className="fxseg" role="radiogroup" aria-label={tw.refLabel}>
                {(['original', 'edited'] as const).map(v => <button key={v} role="radio" aria-checked={opts.wiRef === v} className={opts.wiRef === v ? 'on' : ''} onClick={() => store.setOpts({ wiRef: v })}>{tw.ref[v]}</button>)}
              </span>
              <span className="muted">{tw.insideLabel}</span>
              <span className="fxseg" role="radiogroup" aria-label={tw.insideLabel}>
                {(['resid', 'all'] as const).map(v => <button key={v} role="radio" aria-checked={opts.wiInside === v} className={opts.wiInside === v ? 'on' : ''} onClick={() => store.setOpts({ wiInside: v })}>{tw.inside[v]}</button>)}
              </span>
            </div>
            <p className="muted small" style={{ margin: '6px 0 0' }}>{tw.optionsNote}</p>
          </div>
          <div className="pn">
            <p className="h">{tw.sweepTitle}<span>{tw.sweepHint(SWEEP_NAME)}</span></p>
            <label className="wisweep">
              <span className="muted">{tw.sweepValues(SWEEP_NAME)}</span>
              <input id="wiValues" className="mn" value={opts.wiSweepValues} spellCheck={false} onChange={e => store.setOpts({ wiSweepValues: e.target.value })} />
            </label>
            <label className="muted small" style={{ display: 'block', margin: '6px 0' }}>
              <input type="checkbox" checked={opts.wiSweepGen} onChange={e => store.setOpts({ wiSweepGen: e.target.checked })} /> {tw.sweepGen}
            </label>
            <span title={sweepWhy ?? tw.sweepRunTitle}>
              <button className="bt" id="wiSweep" disabled={!!sweepWhy || store.running}
                onClick={() => values && store.runSweep({ prompt: p.tokens, settings, entries: on, entryId: sweepOn[0].id, values, generate: opts.wiSweepGen })}>{tw.sweepRun(values?.length ?? 0)}</button>
            </span>
            {sweepWhy && <p className="muted small" style={{ margin: '6px 0 0' }}>{sweepWhy}</p>}
          </div>
        </div>
        <ResultPane store={store} tab="whatif" stale={!!stale} has={!!(r || sw)} live={store.wiLive}>
          {stale && !store.running && r && <p className="warn" style={{ margin: 0 }}>{t.study.stale}</p>}
          {sw && <SweepView sw={sw} />}
          {r ? <Results r={r} modelId={store.modelId} arch={store.weights.config.arch} /> : !sw && <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tw.wait()}</div></div>}
          {(r || sw) && <ExportPanel store={store} model={model} />}
        </ResultPane>
      </div>
    </>
  )
}

/** Where an edit applies, as shown. */
function useWhere() {
  const t = useT()
  return (layer: EditScope, heads?: number[]) => whereText(t, layer, heads)
}

function EntryList({ store }: { store: ExperimentStore }) {
  const t = useT()
  const where = useWhere()
  const cfg = store.weights.config
  const list = store.opts.wiEntries
  const [err, setErr] = useState<{ id: number; text: string } | null>(null)
  if (!list.length) return null
  const refusal = (r: EntryRefusal) => (r.code === 'max' ? t.fx.refuseMax(MAX_EDITS) : t.fx.refuseOverlap(`${where(r.other.layer, r.other.heads)} · ${opInfo(r.other.kind, cfg.arch).title}`))
  const toggle = (e: EditEntry) => {
    if (!e.on) { const r = refuseOn(list, e); if (r) { setErr({ id: e.id, text: refusal(r) }); return } }
    setErr(null)
    store.setOpts({ wiEntries: list.map(o => (o.id === e.id ? { ...o, on: !o.on } : o)) })
  }
  return (
    <div className="wilist">
      {list.map(e => {
        const spec = editSpec(e.kind, cfg.arch, cfg)
        const w = where(e.layer, e.heads)
        return (
          <div key={e.id} className={'fxitem' + (e.on ? ' on' : '')}>
            <div className="fxline">
              <label className="fxon" title={t.fx.onTitle}><input type="checkbox" checked={e.on} disabled={store.running} onChange={() => toggle(e)} /> {e.on ? t.fx.on : t.fx.off}</label>
              <span className="fxop">{opInfo(e.kind, cfg.arch).title}{w && <span className="muted"> · {w}</span>}</span>
              <span className="mn fxchg" title={spec ? `${editedFormula(spec, spec.def)} → ${editedFormula(spec, e.expr)}` : e.expr}>{spec && <><MathFormula className="fxold" lhs={spec.lhs} expr={spec.def} rhs={spec.rhs} /> → </>}{spec ? <MathFormula className="fxnew" lhs={spec.lhs} expr={e.expr} rhs={spec.rhs} /> : e.expr}</span>
              <button className="lnk" disabled={store.running} title={t.fx.rowDelete} aria-label={t.fx.rowDelete} onClick={() => store.setOpts({ wiEntries: list.filter(o => o.id !== e.id) })}>✕</button>
            </div>
            {err?.id === e.id && <div className="fxerr fxrowerr" role="alert">{err.text}</div>}
          </div>
        )
      })}
    </div>
  )
}

/** Choose an op, where, and a formula (variant or typed), and add it to the tab's list, switched on. */
function AddEdit({ store }: { store: ExperimentStore }) {
  const t = useT()
  const tf = t.fx
  const tw = t.wi
  const cfg = store.weights.config
  const ops = useMemo(() => editableOps(store), [store])
  const [kind, setKind] = useState<OpKind>(ops.includes('scores') ? 'scores' : ops[0])
  const [layer, setLayer] = useState<number | 'all' | 'list'>('all')
  const [blocksText, setBlocksText] = useState('')
  const [headsText, setHeadsText] = useState('')
  const spec = editSpec(kind, cfg.arch, cfg)!
  const [text, setText] = useState(spec.def)
  const [removed, setRemoved] = useState('')
  const [refusal, setRefusal] = useState<string | null>(null)
  // c may be used: it is the number a sweep changes
  const parsed = useMemo(() => parseFormula(text, [...spec.vars, SWEEP_NAME]), [text, spec])
  const isDefault = text.trim() === spec.def
  const why = whyText(tf, spec, text)
  const blockList = layer === 'list' ? parseIndexList(blocksText, cfg.nLayer) : null
  const perHead = HEAD_OPS.includes(kind)
  const headList = perHead && headsText.trim() ? parseIndexList(headsText, cfg.nHead) : null
  const scopeBad = (layer === 'list' && !blockList) || (perHead && !!headsText.trim() && !headList)
  const scope: EditScope = !spec.inBlock ? -1 : layer === 'list' ? (blockList ? blocksScope(blockList, cfg.nLayer) : 'all') : layer
  const heads = headList && headList.length < cfg.nHead ? headList : undefined
  const pickOp = (k: OpKind) => { setKind(k); const s = editSpec(k, cfg.arch, cfg)!; setText(s.def); setRemoved(''); setRefusal(null); if (!s.inBlock) setLayer('all') }
  const pick = (p: EditPreset) => { setText(fillPreset(p)); setRemoved(''); setRefusal(null) }
  const add = () => {
    if (!parsed.ok || isDefault || scopeBad) return
    const list = store.opts.wiEntries
    const r = putEntry(list, kind, scope, text, list.reduce((m, e) => Math.max(m, e.id), 0) + 1, heads)
    if (!r.ok) { setRefusal(r.refusal.code === 'max' ? tf.refuseMax(MAX_EDITS) : tf.refuseOverlap(opInfo(r.refusal.other.kind, cfg.arch).title)); return }
    setRefusal(null)
    store.setOpts({ wiEntries: r.list })
  }
  return (
    <div className="fxpanel wiadd">
      <div className="wiaddrow">
        <label><span className="muted">{tw.op}</span>
          <select value={kind} onChange={e => pickOp(e.target.value as OpKind)}>
            {ops.map(k => <option key={k} value={k}>{opInfo(k, cfg.arch).title}</option>)}
          </select>
        </label>
        {spec.inBlock && <label><span className="muted">{tf.scopeLabel}</span>
          <select value={String(layer)} onChange={e => setLayer(e.target.value === 'all' || e.target.value === 'list' ? e.target.value : Number(e.target.value))}>
            <option value="all">{tf.scopeAll}</option>
            <option value="list">{tf.scopeList}…</option>
            {Array.from({ length: cfg.nLayer }, (_, l) => <option key={l} value={l}>{`${t.dbg.block} ${l}`}</option>)}
          </select>
        </label>}
        {spec.inBlock && layer === 'list' && <input className="mn fxlist" aria-label={tf.scopeList} placeholder={tf.scopeListPh} value={blocksText} spellCheck={false} onChange={e => setBlocksText(e.target.value)} />}
        {perHead && <label title={tf.headsTitle}><span className="muted">{tf.headsLabel}</span>
          <input className="mn fxlist" aria-label={tf.headsLabel} placeholder={tf.headsPh} value={headsText} spellCheck={false} onChange={e => setHeadsText(e.target.value)} />
        </label>}
      </div>
      {scopeBad && <div className="fxerr">{tf.badList(layer === 'list' && !blockList ? cfg.nLayer : cfg.nHead)}</div>}
      <div className="fxchips">
        <button className={'bt fxchip' + (isDefault ? ' on' : '')} onClick={() => { setText(spec.def); setRefusal(null) }}>{tf.original}</button>
        {spec.presets.map(p => <button key={p.id} className={'bt fxchip' + (text.trim() === fillPreset(p) ? ' on' : '')} title={presetTitle(tf, spec, p)} onClick={() => pick(p)}>{tf.presets[p.id] ?? p.id}</button>)}
      </div>
      <div className="fxinput">
        <span className="mn fxlhs">{spec.lhs}</span>
        <input className="mn" aria-label={tf.inputLabel} spellCheck={false} autoComplete="off" value={text}
          onChange={e => { const c = cleanInput(e.target.value); setText(c.text); setRemoved(c.removed) }} onKeyDown={e => { if (e.key === 'Enter') add() }} />
        {spec.rhs && <span className="mn fxlhs">{spec.rhs}</span>}
        <button className="bt p" disabled={!parsed.ok || isDefault || scopeBad || store.running} onClick={add}>{tw.add}</button>
      </div>
      {removed && <div className="fxwarn">{tf.removed(removed)}</div>}
      {why && <div className="fxwhy">{why}</div>}
      {!parsed.ok ? <ErrorLine text={text} error={parsed.error} /> : isDefault ? <div className="muted small">{tf.rowSameAsOriginal}</div>
        : parsed.uses.includes(SWEEP_NAME) ? <div className="fxwarn">{tw.usesC(SWEEP_NAME)}</div> : <div className="fxok">{tf.ready}</div>}
      {refusal && <div className="fxerr" role="alert">{refusal}</div>}
      <div className="fxnames"><span className="muted">{tf.namesLabel}</span>
        {spec.vars.map(v => <span key={v} className="fxvar"><code>{v}</code></span>)}
        <span className="fxvar"><code>{SWEEP_NAME}</code> {tw.cName}</span>
      </div>
      <div className="fxnames"><span className="muted">{tf.funcsLabel}</span><code className="fxfuncs">{FUNC_NAMES.join(' ')} pi</code></div>
    </div>
  )
}

function Results({ r, modelId, arch }: { r: WhatIfResult; modelId: string; arch: ArchId }) {
  const t = useT()
  const tw = t.wi
  const n = r.scores.length
  const mean = (f: (x: WhatIfResult['scores'][number]) => number) => n ? r.scores.reduce((a, x) => a + f(x), 0) / n : 0
  const maxKl = r.scores.reduce((m, x) => Math.max(m, x.kl), 0)
  const changedTop = r.scores.filter(x => x.baseTop[0]?.id !== x.ablTop[0]?.id).length
  return (
    <>
      {r.error && <p className="err" style={{ margin: 0 }}>{tw.stopped(`${r.error.layer >= 0 ? `${t.dbg.block} ${r.error.layer} · ` : ''}${opInfo(r.error.kind, arch).title}`)}</p>}
      <div className="pn">
        <p className="h">{t.exp.generated}<span>{!r.edit ? '' : r.firstDiff < 0 ? t.exp.same : t.exp.differ(r.firstDiff + 1)}</span></p>
        <TextRow label={tw.original} ids={r.base.ids} other={r.edit?.ids ?? []} diverge={r.edit ? r.firstDiff : -1} />
        {r.edit && <TextRow label={tw.edited} ids={r.edit.ids} other={r.base.ids} diverge={r.firstDiff} ablated />}
        <div className="muted small">{tw.firstDiffNote}</div>
      </div>
      {n > 0 && <div className="pn">
        <p className="h">{tw.summaryTitle}<span>{tw.refShort[r.reference]} · {t.exp.temp1}</span></p>
        <div className="wisum">
          <div><b className="mn">{fmt(mean(x => x.kl), 4)}</b><span>{tw.meanKl}</span></div>
          <div><b className="mn">{fmt(maxKl, 4)}</b><span>{tw.maxKl}</span></div>
          <div><b className="mn">{fmt(mean(x => x.entBase), 3)} → {fmt(mean(x => x.entAbl), 3)}</b><span>{tw.meanEnt}</span></div>
          <div><b className="mn">{changedTop} / {n}</b><span>{tw.topChanged}</span></div>
        </div>
        <div style={{ overflowX: 'auto', maxHeight: 320, overflowY: 'auto' }}><table className="t5" id="wiTable">
          <thead><tr><th>#</th><th>{tw.token}</th><th className="n">{tw.pO}</th><th className="n">{tw.pE}</th><th className="n">{tw.rank}</th><th className="n">{tw.hO}</th><th className="n">{tw.hE}</th><th className="n">KL</th><th>{tw.topO}</th><th>{tw.topE}</th></tr></thead>
          <tbody>{r.scores.map((x, i) => (
            <tr key={i}><td>{i + 1}</td><td>{showToken(x.target)}</td><td className="n">{pct(x.pBase)}</td><td className="n">{pct(x.pAbl)}</td>
              <td className="n">{x.rankBase} → {x.rankAbl}</td><td className="n">{x.entBase.toFixed(3)}</td><td className="n">{x.entAbl.toFixed(3)}</td><td className="n">{fmt(x.kl, 4)}</td>
              <td>{showToken(x.baseTop[0].id)}</td><td className={x.ablTop[0].id !== x.baseTop[0].id ? 'tg' : ''}>{showToken(x.ablTop[0].id)}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{tw.tableNote}</p>
      </div>}
      {n > 0 && <ScoreView scores={r.scores} title={tw.probTitle} legBase={tw.original} legOther={tw.edited} note={tw.probNote} colBase={tw.original} colOther={tw.edited}
        modelId={modelId} prompt={r.prompt} tab="whatif" label={r.edits.map(e => `${opInfo(e.kind, arch).title} (${whereText(t, e.layer, e.heads)}): ${e.expr}`).join(' · ')} />}
      {r.insideRows.length > 0 && <InsideView rows={r.insideRows} promptLen={r.prompt.length} />}
    </>
  )
}

/** Mean relative change (‖edited − original‖ / ‖original‖) of each block × op, and the rows of the cell picked. */
function InsideView({ rows, promptLen }: { rows: InsideRow[]; promptLen: number }) {
  const t = useT()
  const tw = t.wi
  const { cells, ops, blocks } = useMemo(() => {
    const m = new Map<string, { sum: number; n: number }>()
    const ops: OpKind[] = [], blocks = new Set<number>()
    for (const x of rows) {
      if (!ops.includes(x.kind)) ops.push(x.kind)
      blocks.add(x.layer)
      const k = `${x.layer}:${x.kind}`
      const c = m.get(k) ?? { sum: 0, n: 0 }
      c.sum += x.l2Orig > 0 ? x.l2Delta / x.l2Orig : x.l2Delta > 0 ? 1 : 0
      c.n++
      m.set(k, c)
    }
    return { cells: m, ops, blocks: [...blocks].sort((a, b) => a - b) }
  }, [rows])
  const [sel, setSel] = useState<{ layer: number; kind: OpKind } | null>(null)
  const max = Math.max(1e-9, ...[...cells.values()].map(c => c.sum / c.n))
  const cur = sel ?? (() => { let best: { layer: number; kind: OpKind } | null = null, bv = -1; for (const [k, c] of cells) { if (c.sum / c.n > bv) { bv = c.sum / c.n; const i = k.indexOf(':'); best = { layer: Number(k.slice(0, i)), kind: k.slice(i + 1) as OpKind } } } return best })()
  const picked = cur ? rows.filter(x => x.layer === cur.layer && x.kind === cur.kind) : []
  // attention: one line per position, mean over heads
  const lines = useMemo(() => {
    const by = new Map<number, InsideRow[]>()
    for (const x of picked) by.set(x.pos, [...(by.get(x.pos) ?? []), x])
    return [...by.entries()].map(([pos, xs]) => {
      const avg = (f: (x: InsideRow) => number) => xs.reduce((a, x) => a + f(x), 0) / xs.length
      const cs = xs.filter(x => x.cos !== null)
      return { pos, heads: xs.length, cos: cs.length ? cs.reduce((a, x) => a + x.cos!, 0) / cs.length : null, l2o: avg(x => x.l2Orig), l2e: avg(x => x.l2Edit), l2d: avg(x => x.l2Delta), mo: avg(x => x.meanOrig), me: avg(x => x.meanEdit), so: avg(x => x.stdOrig), se: avg(x => x.stdEdit), mx: Math.max(...xs.map(x => x.maxAbsDelta)) }
    })
  }, [picked])
  return (
    <div className="pn">
      <p className="h">{tw.insideTitle}<span>{tw.insideHint}</span></p>
      <div className="pmap" style={{ gridTemplateColumns: `40px repeat(${ops.length}, minmax(44px, 1fr))` }}>
        <span />
        {ops.map(k => <i key={k} title={opInfo(k).title}>{opInfo(k).title}</i>)}
        {blocks.map(l => [
          <i key={'l' + l}>{l >= 0 ? `B${l}` : '—'}</i>,
          ...ops.map(k => {
            const c = cells.get(`${l}:${k}`)
            if (!c) return <span key={l + k} />
            const v = c.sum / c.n
            return <button key={l + k} className={'pc wicell' + (cur?.layer === l && cur.kind === k ? ' sel' : '')} style={{ background: `rgba(255,90,79,${0.06 + 0.94 * Math.sqrt(v / max)})` }}
              title={tw.cellTitle(l, opInfo(k).title, (v * 100).toFixed(2))} onClick={() => setSel({ layer: l, kind: k })}>{v === 0 ? '0' : v < 0.001 ? '<.1%' : `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`}</button>
          }),
        ])}
      </div>
      {cur && <>
        <p className="h" style={{ marginTop: 10 }}>{cur.layer >= 0 ? `${t.dbg.block} ${cur.layer} · ` : ''}{opInfo(cur.kind).title}<span>{picked[0]?.head >= 0 ? tw.headsMean(lines[0]?.heads ?? 0) : ''}</span></p>
        <div style={{ overflowX: 'auto', maxHeight: 260, overflowY: 'auto' }}><table className="t5">
          <thead><tr><th>{tw.pos}</th><th className="n">cos</th><th className="n">‖O‖</th><th className="n">‖E‖</th><th className="n">‖E−O‖</th><th className="n">{tw.maxDelta}</th><th className="n">{tw.meanOE}</th><th className="n">{tw.stdOE}</th></tr></thead>
          <tbody>{lines.map(x => (
            <tr key={x.pos}><td>{x.pos}{x.pos >= promptLen ? ' *' : ''}</td><td className="n">{x.cos === null ? '—' : x.cos.toFixed(5)}</td><td className="n">{fmt(x.l2o, 4)}</td><td className="n">{fmt(x.l2e, 4)}</td>
              <td className="n">{fmt(x.l2d, 4)}</td><td className="n">{fmt(x.mx, 4)}</td><td className="n">{fmt(x.mo, 3)} / {fmt(x.me, 3)}</td><td className="n">{fmt(x.so, 3)} / {fmt(x.se, 3)}</td></tr>
          ))}</tbody>
        </table></div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{tw.insideNote}</p>
      </>}
    </div>
  )
}

/** Line chart of the sweep: KL of the next token, and the original top token's probability with the edited formula. */
function SweepView({ sw }: { sw: SweepResult }) {
  const t = useT()
  const tw = t.wi
  const pts = sw.points
  const W = 520, H = 180, L = 44, R = 44, T = 12, B = 30
  const fin = pts.filter(p => Number.isFinite(p.kl))
  const xs = pts.map((_, i) => L + (pts.length > 1 ? (i / (pts.length - 1)) * (W - L - R) : (W - L - R) / 2))
  const kMax = Math.max(1e-9, ...fin.map(p => p.kl))
  const yK = (v: number) => T + (1 - v / kMax) * (H - T - B)
  const yP = (v: number) => T + (1 - v) * (H - T - B)
  const path = (f: (p: typeof pts[number]) => number, y: (v: number) => number) => pts.map((p, i) => (Number.isFinite(f(p)) ? `${xs[i]},${y(f(p))}` : null)).filter(Boolean).join(' ')
  const total = sw.settings.values.length
  return (
    <div className="pn">
      <p className="h">{tw.sweepResult(pts.length, total)}<span className="leg"><i style={{ background: 'var(--R)' }} />{tw.legKl} <i style={{ background: 'var(--B)' }} />{tw.legP(showToken(pts[0]?.topBase ?? 0))}</span></p>
      <svg viewBox={`0 0 ${W} ${H}`} className="wichart" role="img" aria-label={tw.sweepTitle}>
        <line x1={L} y1={H - B} x2={W - R} y2={H - B} className="ax" />
        <line x1={L} y1={T} x2={L} y2={H - B} className="ax" />
        <line x1={W - R} y1={T} x2={W - R} y2={H - B} className="ax" />
        <text x={L - 4} y={T + 4} textAnchor="end">{fmt(kMax, 3)}</text><text x={L - 4} y={H - B} textAnchor="end">0</text>
        <text x={W - R + 4} y={T + 4}>100%</text><text x={W - R + 4} y={H - B}>0%</text>
        {pts.map((p, i) => <text key={i} x={xs[i]} y={H - B + 14} textAnchor="middle">{+p.value.toPrecision(4)}</text>)}
        <text x={(L + W - R) / 2} y={H - 2} textAnchor="middle">{SWEEP_NAME}</text>
        <polyline points={path(p => p.kl, yK)} fill="none" stroke="var(--R)" strokeWidth={2} />
        <polyline points={path(p => p.pTopBaseEdited, yP)} fill="none" stroke="var(--B)" strokeWidth={2} />
        {pts.map((p, i) => Number.isFinite(p.kl) && <circle key={i} cx={xs[i]} cy={yK(p.kl)} r={3} fill="var(--R)"><title>{`${SWEEP_NAME} = ${p.value} · KL ${p.kl}`}</title></circle>)}
      </svg>
      <div style={{ overflowX: 'auto' }}><table className="t5" id="wiSweepTable">
        <thead><tr><th>{SWEEP_NAME}</th><th>{tw.formula}</th><th className="n">KL</th><th className="n">{tw.hO}</th><th className="n">{tw.hE}</th><th className="n">{tw.pTopO}</th><th>{tw.topE}</th>{sw.settings.generate && <th>{tw.firstDiff}</th>}</tr></thead>
        <tbody>{pts.map((p, i) => (
          <tr key={i}><td>{p.value}</td><td className="mn">{p.expr}</td>
            {p.error ? <td colSpan={sw.settings.generate ? 6 : 5} className="fxerr">{tw.stopped(`${p.error.layer >= 0 ? `B${p.error.layer} · ` : ''}${opInfo(p.error.kind).title}`)}</td> : <>
              <td className="n">{fmt(p.kl, 4)}</td><td className="n">{p.entBase.toFixed(3)}</td><td className="n">{p.entAbl.toFixed(3)}</td><td className="n">{pct(p.pTopBase)} → {pct(p.pTopBaseEdited)}</td>
              <td className={p.topEdit !== p.topBase ? 'tg' : ''}>{showToken(p.topEdit)} {pct(p.pTopEdit)}</td>
              {sw.settings.generate && <td>{p.firstDiff === undefined ? '' : p.firstDiff < 0 ? t.exp.same : `#${p.firstDiff + 1}`}</td>}</>}
          </tr>
        ))}</tbody>
      </table></div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{tw.sweepNote}</p>
    </div>
  )
}

/** Analysis export: the JSON (restore source, schema_version) and its flat CSV tables, English keys, unrounded. */
function ExportPanel({ store, model }: { store: ExperimentStore; model: ModelDef }) {
  const tw = useT().wi
  const save = (kind: 'json' | AnalysisTable) => {
    const at = new Date()
    const out = kind === 'json' ? analysisJson(store, model, at) : analysisCsv(store, model, kind, at)
    if (out) downloadText(out.name, out.text, kind === 'json' ? 'application/json' : 'text/csv;charset=utf-8')
  }
  const r = store.wi, sw = store.wiSweep
  return (
    <div className="pn">
      <p className="h">{tw.exportTitle}<span>{tw.exportHint}</span></p>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <button className="bt" id="wiJson" onClick={() => save('json')}>JSON</button>
        <button className="bt" disabled={!r} onClick={() => save('next_token')}>CSV · next_token</button>
        <button className="bt" disabled={!r?.insideRows.length} onClick={() => save('inside')}>CSV · inside</button>
        <button className="bt" disabled={!r} onClick={() => save('generation')}>CSV · generation</button>
        <button className="bt" disabled={!sw} onClick={() => save('sweep')}>CSV · sweep</button>
      </div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{tw.exportNote}</p>
    </div>
  )
}
