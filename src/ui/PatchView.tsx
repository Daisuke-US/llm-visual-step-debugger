// Patching tab of the Experiment page: run a clean and a corrupted prompt, put one place of the clean run into the
// corrupted run at a time, and show how much of the answer comes back as heat maps.
import { useMemo, useSyncExternalStore } from 'react'
import { Info } from './Info'
import { decodeToken, showToken } from '../engine/tokenizer'
import type { ModelDef } from '../engine/models'
import type { PatchSite } from '../engine/model'
import type { PatchCell, PatchResult } from '../engine/patching'
import type { ExperimentStore } from './experiment'
import { useT } from './i18n'
import { answerToken } from './answerToken'
import { pct, ResultPane, RunProgress, type OpenDebugger, type PromptState } from './ExperimentView'

/** Examples (labels and notes are in the dictionaries, patch.presets, same order). Chosen on GPT-2 small. */
const PRESETS: { clean: string; corrupt: string; ansClean: string; ansCorrupt: string }[] = [
  { clean: 'When Mary and John went to the store, John gave a drink to', corrupt: 'When Mary and John went to the store, Mary gave a drink to', ansClean: ' Mary', ansCorrupt: ' John' },
  { clean: 'The Eiffel Tower is in the city of', corrupt: 'The Colosseum is in the city of', ansClean: ' Paris', ansCorrupt: ' Rome' },
]

/** Colour of a share: blue for restored (1 = full), red for pushed the other way, dark for nothing. */
export function shareColor(v: number | undefined): string {
  if (v === undefined || !Number.isFinite(v)) return '#1b212b'
  const a = Math.min(1, Math.abs(v))
  return v >= 0 ? `rgba(76,141,255,${0.06 + 0.94 * a})` : `rgba(217,71,62,${0.06 + 0.94 * a})`
}
const sharePct = (v: number) => (Number.isFinite(v) ? `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(Math.abs(v) < 0.1 ? 1 : 0)}%` : '—')
const same = (a: PatchSite | null, b: PatchSite) => !!a && JSON.stringify(a) === JSON.stringify(b)

export function PatchTab({ store, model, p, onOpenDebugger }: { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const te = t.exp
  const tp = t.patch
  const { opts, running, patch: r } = store
  const clean = useMemo(() => p.toTokens(opts.patchClean), [p, opts.patchClean]) // eslint-disable-line react-hooks/exhaustive-deps
  const corrupt = useMemo(() => p.toTokens(opts.patchCorrupt), [p, opts.patchCorrupt]) // eslint-disable-line react-hooks/exhaustive-deps
  const sameLen = clean.length === corrupt.length
  const nDiff = sameLen ? clean.filter((x, i) => x !== corrupt[i]).length : 0
  const ansC = answerToken(opts.patchAnsClean, opts.patchClean, p.useChat), ansX = answerToken(opts.patchAnsCorrupt, opts.patchCorrupt, p.useChat)
  const settings = {
    clean, corrupt, cleanAnswer: ansC, corruptAnswer: ansX, direction: opts.patchDir,
    resid: opts.patchResid, heads: opts.patchHeads, parts: opts.patchParts, lastOnly: opts.patchLast,
  }
  const nothing = !opts.patchResid && !opts.patchHeads && !opts.patchParts
  const canRun = sameLen && clean.length > 0 && nDiff > 0 && !nothing
  const stale = r && JSON.stringify({ ...r.settings }) !== JSON.stringify(settings)
  const usePreset = (i: number) => {
    const x = PRESETS[i]
    store.setOpts({ patchClean: x.clean, patchCorrupt: x.corrupt, patchAnsClean: x.ansClean, patchAnsCorrupt: x.ansCorrupt })
    if (model.chat) p.setMode('raw')
  }
  const openDebugger = async () => {
    const x = await store.patchPicked()
    if (x) onOpenDebugger(x.tokens, { ...p.settings, temperature: 0, maxNewTokens: Math.min(p.settings.maxNewTokens, 10) }, null, null, null, x.patch)
  }
  const toggle = (k: 'patchResid' | 'patchHeads' | 'patchParts' | 'patchLast') => store.setOpts({ [k]: !opts[k] })

  return (
    <>
      <div className="toolbar">
        {running
          ? <button className="bt p" onClick={() => store.cancel()}>{te.cancel}</button>
          : <button className="bt p" id="patchRun" disabled={!canRun} onClick={() => store.runPatch(settings)} title={!sameLen ? tp.lengthsDiffer : nDiff === 0 ? tp.noDiff : tp.runTitle}>{tp.run}</button>}
        <span className="sep" />
        {(() => {
          const why = running ? te.openWait : !r ? tp.openNeedRun : stale ? tp.openStale : !store.patchSel ? tp.pick : null
          return <span title={why ?? tp.openTitle}><button className="bt dbgbtn" id="patchDbg" disabled={!!why} onClick={openDebugger}>{tp.openDebugger}</button></span>
        })()}
        <span className="status">
          {running ? <>{t.engine(store.phase)}{store.total > 1 ? ` ${store.done + 1} / ${store.total}` : ''}{r ? ` · ${(r.ms / 1000).toFixed(1)} s` : ''}…</>
              : r ? tp.done(r.runs, (r.ms / 1000).toFixed(1)) : ''}
        </span>
        <RunProgress store={store} />
      </div>
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            {model.chat && (
              <div className="modes" role="radiogroup" aria-label={te.promptFormat} style={{ marginBottom: 6 }}>
                <button className={'bt' + (p.mode === 'chat' ? ' on' : '')} role="radio" aria-checked={p.mode === 'chat'} onClick={() => p.setMode('chat')}>{te.chat}</button>
                <button className={'bt' + (p.mode === 'raw' ? ' on' : '')} role="radio" aria-checked={p.mode === 'raw'} onClick={() => p.setMode('raw')}>{te.raw}</button>
              </div>
            )}
            <p className="h">{tp.clean}<span>{r && !stale ? tp.answerLine(showToken(r.answers.clean), r.clean.ld.toFixed(2), pct(r.clean.pClean)) : tp.tokens(clean.length)}</span></p>
            <textarea id="patchClean" className="expprompt small" value={opts.patchClean} spellCheck={false} onChange={e => store.setOpts({ patchClean: e.target.value })} />
            <p className="h">{tp.corrupt}<span>{r && !stale ? tp.answerLine(showToken(r.answers.corrupt), r.corrupt.ld.toFixed(2), pct(r.corrupt.pCorrupt)) : tp.tokens(corrupt.length)}</span></p>
            <textarea id="patchCorrupt" className="expprompt small" value={opts.patchCorrupt} spellCheck={false} onChange={e => store.setOpts({ patchCorrupt: e.target.value })} />
            <p className="h">{tp.align}<span>{sameLen ? tp.alignHint(clean.length, nDiff) : tp.lengthsDiffer}</span></p>
            <Align clean={clean} corrupt={corrupt} />
            <p className="h" style={{ marginTop: 10 }}>{tp.answers}<span>{tp.answersHint}</span></p>
            <div className="ansrow">
              <label>{tp.ansClean}<input value={opts.patchAnsClean} placeholder={tp.auto} spellCheck={false} onChange={e => store.setOpts({ patchAnsClean: e.target.value })} /><span className="mn">{ansC !== null ? showToken(ansC) : ''}</span></label>
              <label>{tp.ansCorrupt}<input value={opts.patchAnsCorrupt} placeholder={tp.auto} spellCheck={false} onChange={e => store.setOpts({ patchAnsCorrupt: e.target.value })} /><span className="mn">{ansX !== null ? showToken(ansX) : ''}</span></label>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{tp.what}<span>{tp.whatHint}</span></p>
            <div className="modes">
              <button className={'bt' + (opts.patchResid ? ' on' : '')} aria-pressed={opts.patchResid} onClick={() => toggle('patchResid')}>{opts.patchResid ? '✓ ' : ''}{tp.resid}</button>
              <button className={'bt' + (opts.patchHeads ? ' on' : '')} aria-pressed={opts.patchHeads} onClick={() => toggle('patchHeads')}>{opts.patchHeads ? '✓ ' : ''}{tp.heads}</button>
              <button className={'bt' + (opts.patchParts ? ' on' : '')} aria-pressed={opts.patchParts} onClick={() => toggle('patchParts')}>{opts.patchParts ? '✓ ' : ''}{tp.parts}</button>
            </div>
            <p className="h">{tp.range}</p>
            <div className="modes" role="radiogroup" aria-label={tp.range}>
              <button className={'bt' + (!opts.patchLast ? ' on' : '')} role="radio" aria-checked={!opts.patchLast} onClick={() => store.setOpts({ patchLast: false })}>{tp.allPos}</button>
              <button className={'bt' + (opts.patchLast ? ' on' : '')} role="radio" aria-checked={opts.patchLast} onClick={() => store.setOpts({ patchLast: true })}>{tp.lastPos}</button>
            </div>
            <p className="h">{tp.direction}</p>
            <div className="modes" role="radiogroup" aria-label={tp.direction}>
              <button className={'bt' + (opts.patchDir === 'restore' ? ' on' : '')} role="radio" aria-checked={opts.patchDir === 'restore'} title={tp.restoreTitle} onClick={() => store.setOpts({ patchDir: 'restore' })}>{tp.restore}</button>
              <button className={'bt' + (opts.patchDir === 'break' ? ' on' : '')} role="radio" aria-checked={opts.patchDir === 'break'} title={tp.breakTitle} onClick={() => store.setOpts({ patchDir: 'break' })}>{tp.break}</button>
            </div>
            <p className="h">{tp.examples}</p>
            {PRESETS.map((x, i) => <button key={i} className="sample" onClick={() => usePreset(i)} title={tp.presets[i].note}>{tp.presets[i].label}</button>)}
            {model.id !== 'gpt2' && <p className="muted small" style={{ margin: '4px 0 0' }}>{tp.exampleOther}</p>}
            <details className="how"><summary>{tp.howTitle}</summary><p className="muted small">{tp.how()}</p></details>
          </div>
        </div>
        <ResultPane store={store} tab="patch" stale={!!stale} has={!!r} live>
          {stale && !running && <p className="warn" style={{ margin: 0 }}>{tp.stale}</p>}
          {r && !stale && !running && r.answers.clean === r.answers.corrupt && <p className="warn" style={{ margin: 0 }}>{tp.sameAnswer(showToken(r.answers.clean))}</p>}
          {r ? <PatchMaps store={store} r={r} /> : <div className="pn"><p className="h">{te.results}</p><div className="muted">{tp.wait()}</div></div>}
        </ResultPane>
      </div>
    </>
  )
}

/** The two prompts token by token, differences in yellow. */
function Align({ clean, corrupt }: { clean: number[]; corrupt: number[] }) {
  const n = Math.max(clean.length, corrupt.length)
  return (
    <div className="palign">
      {Array.from({ length: n }, (_, i) => {
        const d = clean[i] !== corrupt[i]
        return <span key={i} className={d ? 'd' : ''} title={`#${i}: ${clean[i] !== undefined ? decodeToken(clean[i]) : '—'} / ${corrupt[i] !== undefined ? decodeToken(corrupt[i]) : '—'}`}>
          <b>{clean[i] !== undefined ? showToken(clean[i]) : '—'}</b>{d && <i>{corrupt[i] !== undefined ? showToken(corrupt[i]) : '—'}</i>}
        </span>
      })}
    </div>
  )
}

function PatchMaps({ store, r }: { store: ExperimentStore; r: PatchResult }) {
  const tp = useT().patch
  const sel = store.patchSel
  const { nLayer, nHead } = store.weights.config
  const T = r.settings.clean.length
  const base = r.settings.direction === 'restore' ? r.settings.corrupt : r.settings.clean
  const cellBtn = (c: PatchCell | null, site: PatchSite, label: string) => (
    <button key={JSON.stringify(site)} className={'pc' + (same(sel, site) ? ' sel' : '') + (c ? '' : ' wait')} style={{ background: shareColor(c?.share) }}
      title={c ? `${label}: ${sharePct(c.share)} · LD ${c.ld.toFixed(2)}` : label} disabled={!c} onClick={() => store.pickPatch(site)} />
  )
  const pickedCell = sel ? cellAt(r, sel) : null
  return (
    <>
      {r.settings.resid && (
        <div className="pn">
          <p className="h">{tp.residTitle}<span>{tp.residHint}</span></p>
          <div className="pmap" style={{ gridTemplateColumns: `34px repeat(${T}, minmax(14px, 1fr))` }}>
            <span />
            {Array.from({ length: T }, (_, p) => <i key={p} className={'pt' + (r.settings.clean[p] !== r.settings.corrupt[p] ? ' d' : '')} title={`#${p}`}>{showToken(base[p])}</i>)}
            {Array.from({ length: nLayer + 1 }, (_, l) => [
              <i key={'l' + l}>{l === nLayer ? tp.out : `B${l}`}</i>,
              ...Array.from({ length: T }, (_, p) => cellBtn(r.resid[l][p], { kind: 'resid', layer: l, pos: p }, tp.residCell(l, p, showToken(base[p]), l === nLayer))),
            ])}
          </div>
          <Scale restore={r.settings.direction === 'restore'} />
        </div>
      )}
      <div className="pmaps2">
        {(r.settings.heads || r.settings.parts) && (
          <div className="pn">
            <p className="h">{tp.headsTitle}<span>{r.settings.lastOnly ? tp.lastPos : tp.allPos}</span></p>
            <div className="pmap" style={{ gridTemplateColumns: `34px ${r.settings.heads ? `repeat(${nHead}, minmax(14px, 1fr))` : ''} ${r.settings.parts ? '6px 30px 30px' : ''}` }}>
              <span />
              {r.settings.heads && Array.from({ length: nHead }, (_, h) => <i key={h}>{h}</i>)}
              {r.settings.parts && <><span /><i>Attn</i><i>MLP</i></>}
              {Array.from({ length: nLayer }, (_, l) => {
                const pos = r.settings.lastOnly ? T - 1 : null
                return [
                  <i key={'l' + l}>B{l}</i>,
                  ...(r.settings.heads ? Array.from({ length: nHead }, (_, h) => cellBtn(r.heads[l][h], { kind: 'head', layer: l, head: h, pos }, tp.headCell(l, h))) : []),
                  ...(r.settings.parts ? [<span key={'s' + l} />, cellBtn(r.attn[l], { kind: 'attn', layer: l, pos }, tp.attnCell(l)), cellBtn(r.mlp[l], { kind: 'mlp', layer: l, pos }, tp.mlpCell(l))] : []),
                ]
              })}
            </div>
            <Scale restore={r.settings.direction === 'restore'} />
          </div>
        )}
        <div className="pn">
          {pickedCell && sel ? <Picked r={r} c={pickedCell} label={siteLabel(tp, sel, base, nLayer)} /> : <div className="muted small">{tp.pick}</div>}
        </div>
      </div>
    </>
  )
}

function cellAt(r: PatchResult, s: PatchSite): PatchCell | null {
  if (s.kind === 'resid') return r.resid[s.layer]?.[s.pos] ?? null
  if (s.kind === 'head') return r.heads[s.layer]?.[s.head] ?? null
  return r[s.kind][s.layer] ?? null
}

/** Description of a place, for the picked cell and the debugger. */
export function siteLabel(tp: ReturnType<typeof useT>['patch'], s: PatchSite, base: number[], nLayer: number): string {
  if (s.kind === 'resid') return tp.residCell(s.layer, s.pos, showToken(base[s.pos]), s.layer === nLayer)
  if (s.kind === 'head') return tp.headCell(s.layer, s.head)
  return s.kind === 'attn' ? tp.attnCell(s.layer) : tp.mlpCell(s.layer)
}

function Picked({ r, c, label }: { r: PatchResult; c: PatchCell; label: string }) {
  const tp = useT().patch
  const restore = r.settings.direction === 'restore'
  const [b, s] = restore ? [r.corrupt, r.clean] : [r.clean, r.corrupt]
  const ac = showToken(r.answers.clean), ax = showToken(r.answers.corrupt)
  return (
    <>
      <p className="h">{tp.picked(label)}</p>
      <p style={{ margin: '0 0 8px' }}>{restore ? tp.restored : tp.broken} <b style={{ color: c.share >= 0 ? '#9cc0ff' : '#ff8a82' }}>{sharePct(c.share)}</b> <Info k="recovery" /></p>
      <table className="t5">
        <thead><tr><th /><th className="n">LD</th><th className="n">p({ac})</th><th className="n">p({ax})</th></tr></thead>
        <tbody>
          <tr><td>{restore ? tp.rowCorrupt : tp.rowClean}</td><td className="n">{b.ld.toFixed(2)}</td><td className="n">{pct(b.pClean)}</td><td className="n">{pct(b.pCorrupt)}</td></tr>
          <tr><td>{tp.rowPatched}</td><td className="n">{c.ld.toFixed(2)}</td><td className="n">{pct(c.pClean)}</td><td className="n">{pct(c.pCorrupt)}</td></tr>
          <tr><td>{restore ? tp.rowClean : tp.rowCorrupt}</td><td className="n">{s.ld.toFixed(2)}</td><td className="n">{pct(s.pClean)}</td><td className="n">{pct(s.pCorrupt)}</td></tr>
        </tbody>
      </table>
      <p className="h" style={{ marginTop: 8 }}>{tp.top3}</p>
      <table className="t5"><tbody>{c.top.map(x => <tr key={x.id}><td>{showToken(x.id)}</td><td className="n">{pct(x.p)}</td></tr>)}</tbody></table>
      <p className="muted small" style={{ margin: '8px 0 0' }}>{tp.ldNote(ac, ax)}</p>
    </>
  )
}

function Scale({ restore }: { restore: boolean }) {
  const tp = useT().patch
  return <div className="pscale"><span>{tp.scaleLow}</span><i /><span>{tp.scaleHigh(restore)}</span></div>
}
