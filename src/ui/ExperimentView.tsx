import { useEffect, useMemo, useState, useSyncExternalStore, type ReactNode } from 'react'
import { Info } from './Info'
import { encode, showToken } from '../engine/tokenizer'
import { chatTokens, type TokenRole } from '../engine/chat'
import type { ModelDef } from '../engine/models'
import type { Baseline, GenSettings } from '../engine/session'
import type { CompareResult, JobDevice, PosScore, TopEntry } from '../engine/compare'
import { expGroups, groupOf, type ExperimentStore, type ExpTab, type ResultState } from './experiment'
import { TokenChips } from './TokenChips'
import { KV_COLORS } from './opinfo'
import { Ablation, cleanScale, scaleText, SCALE_MAX, SCALE_MIN } from '../engine/ablation'
import type { Patch, Steer } from '../engine/model'
import { useT, type Dict } from './i18n'
import { TokText } from './SpecialToken'
import { SteerTab } from './SteerView'
import { PatchTab } from './PatchView'
import { ExportBar, type CurrentSettings } from './ExportBar'
import { AttrTab, InductTab, OcclTab, TrajTab } from './StudyViews'
import { FactTab, PosTab } from './FactPosViews'
import { DirTab } from './DirectionView'
import { DistillTab } from './DistillView'
import { SampleTab, TokenizeTab } from './SamplingViews'
import { KoTab, SinkTab } from './HeadKoView'
import { WhatIfTab, type WhatIfFx } from './WhatIfView'
import { HoldCard, TrackBtn, TrackTable, heldMark } from './CompareTools'
import { heldFor, trackedId, useTrack } from './track'
import { readChat, readSettings, writeChat } from './saved'

/**
 * Indirect-object task (Wang et al. 2022, "Interpretability in the Wild"): GPT-2 small answers " Mary".
 * Head groups from the paper, with p(" Mary") / p(" John") measured with PyTorch in CI (scripts/reference.py):
 * all on 44.6% / 6.0%; name movers 9.6, 9.9, 10.0 off 25.2% / 6.3% (" them" becomes the top token);
 * S-inhibition heads 7.3, 7.9, 8.6, 8.10 off 34.2% / 15.5%.
 */
export const IOI_PROMPT = 'When Mary and John went to the store, John gave a drink to'
/** Heads of each preset; the labels and notes are in the language dictionaries (exp.presets, same order). */
const IOI_PRESETS: [number, number][][] = [
  [[9, 6], [9, 9], [10, 0]],
  [[7, 3], [7, 9], [8, 6], [8, 10]],
]

export type OpenDebugger = (tokens: number[], settings: GenSettings, roles: TokenRole[] | null, baseline: Baseline | null, steer?: Steer | null, patch?: Patch | null) => void

interface Props {
  store: ExperimentStore
  model: ModelDef
  onOpenDebugger: OpenDebugger
}

export const pct = (p: number) => (p >= 0.995 ? (p * 100).toFixed(0) : p >= 0.1 ? (p * 100).toFixed(1) : (p * 100).toFixed(2)) + '%'

/** The prompt of the Experiment page: shared with Home (same saved text, chat format and sampling settings). */
export function usePrompt(store: ExperimentStore, model: ModelDef) {
  const [text, setText] = useState(() => { try { return localStorage.getItem('lsd.text') ?? '' } catch { return '' } })
  const [mode, setMode] = useState<'chat' | 'raw'>(() => readChat(model).mode)
  useEffect(() => { try { localStorage.setItem('lsd.text', text) } catch { /* no storage */ } }, [text])
  useEffect(() => {
    if (model.chat) writeChat(model, { mode, system: readChat(model).system })
  }, [mode, model])
  const { system } = readChat(model)
  const useChat = !!model.chat && mode === 'chat'
  const { tokens, roles } = useMemo<{ tokens: number[]; roles: TokenRole[] | null }>(() => {
    if (useChat) { const c = chatTokens({ system, user: text }); return { tokens: c.ids, roles: c.roles } }
    return { tokens: encode(text), roles: null }
  }, [text, useChat, system])
  const settings = store.settingsFrom(readSettings(model))
  /** tokens of another text in the same format (chat template or raw) */
  const toTokens = (s: string) => (useChat ? chatTokens({ system, user: s }).ids : encode(s))
  return { text, setText, mode, setMode, useChat, tokens, roles, settings, empty: text.trim() === '', toTokens }
}
export type PromptState = ReturnType<typeof usePrompt>

/** Prompt box shared by the tabs: format switch, text, examples (children), tokens and the settings line. */
export function PromptBox({ model, p, title, children, noSettings, noChips }: { model: ModelDef; p: PromptState; title?: string; children?: ReactNode; noSettings?: boolean; noChips?: boolean }) {
  const t = useT()
  const te = t.exp
  const { settings } = p
  return (
    <div className="pn">
      <p className="h">{title ?? te.prompt}<span>{te.promptHint(p.tokens.length)}</span></p>
      {model.chat && (
        <div className="modes" role="radiogroup" aria-label={te.promptFormat} style={{ marginBottom: 6 }}>
          <button className={'bt' + (p.mode === 'chat' ? ' on' : '')} role="radio" aria-checked={p.mode === 'chat'} onClick={() => p.setMode('chat')}>{te.chat}</button>
          <button className={'bt' + (p.mode === 'raw' ? ' on' : '')} role="radio" aria-checked={p.mode === 'raw'} onClick={() => p.setMode('raw')}>{te.raw}</button>
        </div>
      )}
      <textarea id="expPrompt" className="expprompt" value={p.text} onChange={e => p.setText(e.target.value)} spellCheck={false} placeholder={p.useChat ? te.phQuestion : te.phText} />
      {children}
      {!noChips && <TokenChips ids={p.tokens} roles={p.roles} />}
      {!noSettings && <p className="muted small" style={{ margin: '8px 0 0' }}>
        {te.settings((settings.temperature === 0 ? te.greedySetting : te.sampleSetting(settings.temperature, String(settings.topK || t.dbg.offWord), settings.topP)) + (settings.repetitionPenalty !== 1 ? te.penaltySetting(settings.repetitionPenalty) : ''), settings.seed, settings.maxNewTokens)}
        {' '}{te.settingsNote}
      </p>}
    </div>
  )
}

export function ExperimentView({ store, model, onOpenDebugger, edited, fx }: Props & { edited?: boolean; fx?: WhatIfFx }) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const p = usePrompt(store, model)
  const tab = store.opts.tab
  const props = { store, model, p, onOpenDebugger }
  return (
    <div style={{ display: 'grid', gridTemplateRows: 'auto auto minmax(0,1fr)', height: '100%' }}>
      <ExpTabBar store={store} model={model} edited={edited} current={{ settings: p.settings, tokens: p.tokens, useChat: p.useChat }} />
      {tab === 'steer' ? <SteerTab {...props} />
        : tab === 'dir' ? <DirTab {...props} />
        : tab === 'patch' ? <PatchTab {...props} />
          : tab === 'attr' ? <AttrTab {...props} />
            : tab === 'induct' ? <InductTab {...props} />
              : tab === 'occl' ? <OcclTab {...props} />
                : tab === 'traj' ? <TrajTab {...props} />
                  : tab === 'headko' ? <KoTab {...props} />
                    : tab === 'sink' ? <SinkTab {...props} />
                      : tab === 'sample' ? <SampleTab {...props} />
                        : tab === 'tokens' ? <TokenizeTab {...props} />
                          : tab === 'fact' ? <FactTab {...props} />
                            : tab === 'pos' ? <PosTab {...props} />
                              : tab === 'whatif' ? <WhatIfTab store={store} model={model} p={p} fx={fx} />
                                : tab === 'distill' ? <DistillTab {...props} />
                              : <OffTab {...props} />}
    </div>
  )
}

/**
 * The tabs in groups (switch parts off, directions, read the inside, input, output), each group in a frame with a
 * small heading. On a phone the groups become a drop-down and only the tabs of the chosen group are shown.
 */
function ExpTabBar({ store, model, edited, current }: { store: ExperimentStore; model: ModelDef; edited?: boolean; current: CurrentSettings }) {
  const t = useT()
  const te = t.exp
  const tab = store.opts.tab
  const groups = expGroups()
  const cur = groupOf(tab)
  const tabBtn = (id: ExpTab) => (
    <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? 'on' : ''} disabled={store.running && tab !== id} title={te.tabTitles[id]}
      onClick={() => store.setOpts({ tab: id })}>{te.tabs[id]}</button>
  )
  return (
    <div className="exptabs" role="tablist" aria-label={te.tabsLabel}>
      <label className="expgroup-pick">
        <span className="muted small">{te.groupPick}</span>
        <select value={cur} disabled={store.running} onChange={e => { const g = groups.find(x => x.id === e.target.value); if (g) store.setOpts({ tab: g.tabs[0] }) }}>
          {groups.map(g => <option key={g.id} value={g.id}>{te.groups[g.id]} ({g.tabs.length})</option>)}
        </select>
      </label>
      {groups.map(g => (
        <div key={g.id} className={'expgroup' + (g.id === cur ? ' cur' : '')} role="group" aria-label={te.groups[g.id]}>
          <span className="expgroup-h">{te.groups[g.id]}</span>
          <div className="expgroup-tabs">{g.tabs.map(tabBtn)}</div>
        </div>
      ))}
      <ExportBar store={store} model={model} current={current} />
      {edited && tab !== 'whatif' && <span className="expfxnote" title={t.fx.experimentNote}>✎ {t.fx.experimentNote}</span>}
    </div>
  )
}

const SCALES = [0, 0.5, 2, -1]

function OffTab({ store, model, p, onOpenDebugger }: Props & { p: PromptState }) {
  const t = useT()
  const te = t.exp
  const presets = IOI_PRESETS.map((heads, i) => ({ heads, ...te.presets[i] }))
  const mid = model.id
  const cfg = store.weights.config
  const { tokens, roles, settings, empty } = p
  const a = store.ablation
  const { opts, result, running } = store
  const counts = a.counts
  const stale = result && (!result.ablation.equals(a) || result.prompt.join() !== tokens.join() || JSON.stringify(result.settings) !== JSON.stringify(settings))
  const [custom, setCustom] = useState(() => (SCALES.includes(opts.scale) ? '1.5' : String(opts.scale)))

  const ioi = (heads?: [number, number][]) => {
    p.setText(IOI_PROMPT)
    if (model.chat) p.setMode('raw')
    if (heads) store.setAblation(Ablation.of({ heads }))
  }

  const openDebugger = async () => {
    const base = await store.baselineFor(tokens, settings)
    if (base) onOpenDebugger(tokens, settings, roles, base)
  }
  const pickCustom = (v: string) => {
    setCustom(v)
    const n = parseFloat(v.replace('−', '-'))
    if (Number.isFinite(n)) store.setOpts({ scale: cleanScale(n) })
  }

  return (
    <>
      <div className="toolbar">
        {running
          ? <button className="bt p" onClick={() => store.cancel()}>{te.cancel}</button>
          : <button className="bt p" id="compare" disabled={empty} onClick={() => store.run(tokens, settings)} title={te.compareTitle}>{te.compare}</button>}
        <button className={'bt' + (opts.greedy ? ' on' : '')} onClick={() => store.setOpts({ greedy: !opts.greedy })} title={te.greedyTitle}>{opts.greedy ? '✓ ' : ''}{te.temp0}</button>
        <label className="bt" style={{ fontWeight: 400 }}>{te.newTokens}
          <input id="expTokens" type="number" min={1} max={200} value={opts.newTokens} onChange={e => store.setOpts({ newTokens: Math.min(200, Math.max(0, Math.trunc(+e.target.value) || 0)) })} onBlur={() => { if (opts.newTokens < 1) store.setOpts({ newTokens: 1 }) }} style={{ width: 64, padding: '2px 6px' }} />
        </label>
        <span className="sep" />
        <span className="muted" title={te.scaleTitle}>{te.scaleLabel}</span>
        <span className="scalepick" role="radiogroup" aria-label={te.scaleLabel} title={te.scaleTitle}>
          {SCALES.map(s => (
            <button key={s} role="radio" aria-checked={opts.scale === s} className={'bt' + (opts.scale === s ? ' on' : '')} onClick={() => store.setOpts({ scale: s })}>{s === 0 ? te.scaleOff : scaleText(s)}</button>
          ))}
          <label className={'bt' + (!SCALES.includes(opts.scale) ? ' on' : '')} style={{ fontWeight: 400 }}>{te.scaleCustom}
            <input id="expScale" type="number" step={0.1} min={SCALE_MIN} max={SCALE_MAX} value={custom} onFocus={e => pickCustom(e.target.value)} onChange={e => pickCustom(e.target.value)} style={{ width: 62, padding: '2px 6px' }} />
          </label>
        </span>
        <span className="sep" />
        <span title={running ? te.openWait : empty ? te.openNeedPrompt : te.openTitle}><button className="bt dbgbtn" disabled={running || empty} onClick={openDebugger}>{te.openDebugger}</button></span>
        <button className="bt" disabled={a.empty} onClick={() => store.setAblation(Ablation.none)}>{te.switchAllOn}</button>
        <span className="status">
          {running
            ? <>{t.engine(store.phase)}{store.total > 1 ? te.tokenOf(store.done + 1, store.total) : ''}…</>
            : a.empty ? te.nothingOff : <span className="ablbadge" title={(a.onlyOff ? te.off : te.changed)(a.summary(Infinity, t.ablation))}>{(a.onlyOff ? te.off : te.changed)(a.summary(6, t.ablation))}</span>}
        </span>
        <RunProgress store={store} />
      </div>
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{te.partsTitle}<span>{te.counts(counts.heads, counts.attn, counts.mlp)}</span></p>
            <AblationGrid store={store} />
            <div className="scaleleg">
              <span><i className="off" />{te.legend.off}</span><span><i className="wk" />{te.legend.weak}</span><span><i className="st" />{te.legend.strong}</span><span><i className="ng" />{te.legend.neg}</span>
            </div>
            <p className="muted small" style={{ margin: '8px 0 0' }}>
              {te.gridHelp()}
            </p>
            {cfg.nKvHead !== cfg.nHead && (
              <button className={'bt' + (opts.groupClick ? ' on' : '')} style={{ marginTop: 8 }} onClick={() => store.setOpts({ groupClick: !opts.groupClick })}>
                {opts.groupClick ? '✓ ' : ''}{te.groupClick(cfg.nHead / cfg.nKvHead)}
              </button>
            )}
          </div>
          <PromptBox model={model} p={p}>
            <p className="h" style={{ marginTop: 6 }}>{te.example}<span>{te.exampleHint}</span></p>
            <button className="sample" onClick={() => ioi()}>“{IOI_PROMPT}”</button>
            {mid === 'gpt2' ? <>
              {presets.map(x => <button key={x.label} className="sample" onClick={() => ioi(x.heads)} title={x.note}>{te.andSwitchOff(x.label)}</button>)}
              <div className="muted small" style={{ margin: '6px 0' }}>
                {te.classicIntro}
                {presets.map(x => <span key={x.label}><br />· <b>{x.label}</b>: {x.note}</span>)}
                <br />{te.classicOutro}
              </div>
            </> : <div className="muted small" style={{ margin: '6px 0' }}>{te.classicOther}</div>}
          </PromptBox>
        </div>
        <ResultPane store={store} tab="off" stale={!!stale} has={!!result}>
          {result
            ? <Results r={result} stale={!!stale && !running} modelId={mid} />
            : <div className="pn"><p className="h">{te.results}</p><div className="muted">{te.resultsWait()}</div></div>}
        </ResultPane>
      </div>
    </>
  )
}

/** Cell class and text for a factor: × for 0, otherwise a short number. */
function cellOf(s: number | null): { cls: string; text: string } {
  if (s === null) return { cls: '', text: '' }
  if (s === 0) return { cls: ' off', text: '×' }
  const text = String(s).replace(/^0\./, '.').replace(/^-0\./, '−.').replace('-', '−')
  return { cls: s < 0 ? ' ng' : s < 1 ? ' wk' : ' st', text }
}

function AblationGrid({ store }: { store: ExperimentStore }) {
  const te = useT().exp
  const a = store.ablation
  const sc = store.opts.scale
  const { nLayer, nHead, nKvHead } = store.weights.config
  const group = nHead / nKvHead
  const blocks = Array.from({ length: nLayer }, (_, l) => l)
  const heads = Array.from({ length: nHead }, (_, h) => h)
  const set = store.setAblation.bind(store)
  const kv = (h: number) => (group > 1 ? KV_COLORS[Math.floor(h / group) % KV_COLORS.length] : undefined)
  /** all heads in the list have the factor chosen now: a click puts them back, otherwise it sets it */
  const toggle = (list: [number, number][]) => set(a.setHeads(list, list.every(([l, h]) => a.headScale(l, h) === sc) ? null : sc))
  const clickHead = (l: number, h: number) => {
    if (group > 1 && store.opts.groupClick) {
      const g = Math.floor(h / group)
      toggle(Array.from({ length: group }, (_, i) => [l, g * group + i] as [number, number]))
    } else set(a.toggleHead(l, h, sc))
  }
  const column = (h: number) => toggle(blocks.map(l => [l, h] as [number, number]))
  const row = (l: number) => toggle(heads.map(h => [l, h] as [number, number]))
  const or = (changed: boolean, s: number) => (changed ? s : null)
  return (
    <div className="agrid" style={{ gridTemplateColumns: `34px repeat(${nHead}, minmax(16px, 1fr)) 8px 38px 38px` }} role="grid" aria-label={te.gridLabel}>
      <span />
      {heads.map(h => <button key={h} className="ah" style={{ color: kv(h) }} onClick={() => column(h)} title={te.headEvery(h, group > 1 ? Math.floor(h / group) : null)}>{h}</button>)}
      <span /><span className="ah">Attn</span><span className="ah">MLP</span>
      {blocks.map(l => {
        const at = cellOf(or(a.attn(l), a.attnScale(l))), ml = cellOf(or(a.mlp(l), a.mlpScale(l)))
        return [
          <button key={'r' + l} className="ah" onClick={() => row(l)} title={te.allHeadsOf(l)}>B{l}</button>,
          ...heads.map(h => {
            const s = or(a.head(l, h), a.headScale(l, h))
            const c = cellOf(s)
            return <button key={l + ':' + h} className={'ac' + c.cls} aria-pressed={s !== null} title={te.cell(l, h, s)}
              style={group > 1 ? { borderBottomColor: kv(h) } : undefined} onClick={() => clickHead(l, h)}>{c.text}</button>
          }),
          <span key={'s' + l} />,
          <button key={'a' + l} className={'ac at' + at.cls} aria-pressed={a.attn(l)} title={te.wholeAttn(l, or(a.attn(l), a.attnScale(l)))} onClick={() => set(a.toggleAttn(l, sc))}>{at.text}</button>,
          <button key={'m' + l} className={'ac ml' + ml.cls} aria-pressed={a.mlp(l)} title={te.mlpOf(l, or(a.mlp(l), a.mlpScale(l)))} onClick={() => set(a.toggleMlp(l, sc))}>{ml.text}</button>,
        ]
      })}
    </div>
  )
}

function Results({ r, stale, modelId }: { r: CompareResult; stale: boolean; modelId: string }) {
  const t = useT()
  const te = t.exp
  const off = r.ablation.onlyOff
  return (
    <>
      {stale && <p className="warn" style={{ margin: 0 }}>{te.stale}</p>}
      <div className="pn">
        <p className="h">{te.generated}<span>{r.divergeAt < 0 ? te.same : te.differ(r.divergeAt + 1)} · {(r.ms / 1000).toFixed(1)} s<DeviceTag device={r.device} /></span></p>
        <TextRow label={te.unmodified} ids={r.base.ids} other={r.abl.ids} diverge={r.divergeAt} />
        <TextRow label={off ? te.partsOff : te.partsChanged} ids={r.abl.ids} other={r.base.ids} diverge={r.divergeAt} ablated />
        <div className="muted small" title={(off ? te.off : te.changed)(r.ablation.summary(Infinity, t.ablation))}>{(off ? te.off : te.changed)(r.ablation.summary(20, t.ablation))}</div>
      </div>
      <ScoreView scores={r.scores} title={te.probTitle} legBase={te.legUnmod} legOther={off ? te.legOff : te.legChanged}
        note={te.probNote} colBase={te.colUnmod} colOther={off ? te.colOff : te.colChanged}
        modelId={modelId} prompt={r.prompt} tab="off" label={r.ablation.empty ? te.nothingOff : (off ? te.off : te.changed)(r.ablation.summary(6, t.ablation))} />
    </>
  )
}

/** " · GPU" after a job's time when its passes ran on the GPU, or a warning when the GPU failed and the CPU finished it (nothing for the CPU). */
export function DeviceTag({ device }: { device?: JobDevice }) {
  const te = useT().exp
  if (device !== 'gpu' && device !== 'fallback') return null
  return <> · <span className={'devtag' + (device === 'fallback' ? ' bad' : '')} title={te.onDeviceTitle[device]}>{te.onDevice[device]}</span></>
}

/** Per-position comparison: bars of each token's probability in both runs, and the top 5 of the position picked. */
export function ScoreView({ scores, title, legBase, legOther, note, colBase, colOther, modelId, prompt, tab, label }: {
  scores: PosScore[]; title: ReactNode; legBase: string; legOther: string; note: (mean: string, at: number) => string; colBase: string; colOther: string
  /** for tracking a token and holding the result: the model, the prompt of the run, the tab and a short description of the change */
  modelId: string; prompt: number[]; tab: ExpTab; label: string
}) {
  useTrack()
  const t = useT()
  const te = t.exp
  const tc = t.cmp
  const biggest = scores.reduce((b, s, i) => (s.kl > (scores[b]?.kl ?? -1) ? i : b), 0)
  const [sel, setSel] = useState(biggest)
  useEffect(() => setSel(biggest), [scores, biggest])
  const s = scores[sel]
  const meanKL = scores.reduce((a, x) => a + x.kl, 0) / (scores.length || 1)
  const tid = trackedId(modelId)
  const held = heldFor(modelId)
  const showHeld = !!held && held.scores !== scores
  return (
    <>
      <HoldCard scores={scores} modelId={modelId} prompt={prompt} tab={tab} tabName={x => te.tabs[x as ExpTab] ?? x} label={label} sel={sel} />
      <div className="pn">
        <p className="h">{title}<span className="leg"><i style={{ background: 'var(--B)' }} />{legBase} <i style={{ background: 'var(--R)' }} />{legOther}{showHeld && <> <i className="hmleg" />{t.hold.legHeld}</>}</span></p>
        <div className="pbars">
          {scores.map((x, i) => (
            <button key={i} className={'pb' + (i === sel ? ' sel' : '')} onClick={() => setSel(i)} title={`#${i + 1} “${showToken(x.target)}”: ${pct(x.pBase)} → ${pct(x.pAbl)} (${tc.pts(ptsDiff(x))}) · ${rankLine(tc, x)} · KL ${x.kl.toFixed(3)}`}>
              <span className="bars2"><i style={{ height: `${Math.max(1, x.pBase * 100)}%` }} /><i style={{ height: `${Math.max(1, x.pAbl * 100)}%` }} />
                {showHeld && (() => { const m = heldMark(modelId, scores, i); return m === null ? null : <em className="hm" style={{ bottom: `${m}%` }} /> })()}</span>
              <b><TokText id={x.target} noLabel /></b>
              <small>{pct(x.pBase)}<br />{pct(x.pAbl)}<br />KL {x.kl.toFixed(2)}</small>
            </button>
          ))}
        </div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{note(meanKL.toFixed(3), biggest + 1)}</p>
      </div>
      {s && (
        <div className="pn">
          <p className="h">{te.position(sel + 1, showToken(s.target))}<span id="posDiff">{pct(s.pBase)} → {pct(s.pAbl)} ({tc.pts(ptsDiff(s))}) · {rankLine(tc, s)} · KL {s.kl.toFixed(3)}<Info k="kl" /> · {te.temp1}</span></p>
          <div style={{ overflowX: 'auto' }}><table className="t5">
            <thead><tr><th>{te.rank}</th><th>{colBase}</th><th className="n">p</th><th>{colOther}</th><th className="n">p</th></tr></thead>
            <tbody>{s.baseTop.map((b, i) => {
              const o = s.ablTop[i]
              return <tr key={i}><td>{i + 1}</td><td className={(b.id === s.target ? 'tg' : '') + (b.id === tid ? ' trk' : '')}><TokText id={b.id} focusable /> <TrackBtn id={b.id} modelId={modelId} /></td><td className="n">{pct(b.p)}<OtherSide tc={tc} e={b} abl /></td>
                <td className={(o.id === s.target ? 'tg' : '') + (o.id === tid ? ' trk' : '')}><TokText id={o.id} focusable /> <TrackBtn id={o.id} modelId={modelId} /></td><td className="n">{pct(o.p)}<OtherSide tc={tc} e={o} /></td></tr>
            })}</tbody>
          </table></div>
          <p className="muted small" style={{ margin: '6px 0 0' }}>{tc.tableNote}</p>
        </div>
      )}
      <TrackTable scores={scores} modelId={modelId} sel={sel} onSel={setSel} colBase={colBase} colOther={colOther} />
    </>
  )
}

/** Same token, changed − unmodified, in percentage points with two decimals (from the unrounded probabilities). */
function ptsDiff(s: PosScore): string {
  const d = (s.pAbl - s.pBase) * 100
  const r = d.toFixed(2)
  return (d > 0 && r !== '0.00' ? '+' : '') + r.replace('-', '−').replace(/^−0\.00$/, '0.00')
}

/** “rank 1 → 2” for the target token (whole vocabulary), or “not recorded” for results made before ranks were kept. */
function rankLine(tc: Dict['cmp'], s: PosScore): string {
  if (s.rankBase === undefined || s.rankAbl === undefined) return tc.rankLine(tc.missing, tc.missing)
  return tc.rankLine(tc.rankN(s.rankBase), tc.rankN(s.rankAbl))
}

/** Under a probability in the top-5 table: the same token's probability and rank in the other run. */
function OtherSide({ tc, e, abl }: { tc: Dict['cmp']; e: TopEntry; abl?: boolean }) {
  const p = e.otherP === undefined ? tc.missing : pct(e.otherP)
  const r = e.otherRank === undefined ? tc.missing : tc.rankN(e.otherRank)
  return <small className="oth" title={abl ? tc.otherTitleAbl : tc.otherTitleBase}>{(abl ? tc.otherAbl : tc.otherBase)(p, r)}</small>
}

export function TextRow({ label, ids, other, diverge, ablated }: { label: string; ids: number[]; other: number[]; diverge: number; ablated?: boolean }) {
  return (
    <div className="trow">
      <span className="muted" style={ablated ? { color: '#ffb3ad' } : undefined}>{label}</span>
      <div className="chips">
        {ids.map((t, i) => <span key={i} className={'chip' + (i === diverge ? ' dv' : i > diverge && diverge >= 0 ? ' after' : '') + (other[i] === t && (diverge < 0 || i < diverge) ? ' same' : '')}><b>{showToken(t)}</b></span>)}
      </div>
    </div>
  )
}

/**
 * Right-hand column of an Experiment tab. While the tab's result is recomputed it says so and dims the previous
 * result; after a cancelled or failed run it says the result shown is not this run's. For automation it carries
 * data-result-state (see ResultState) and data-run-id (+1 for each run of this tab): a run is finished when the id
 * has gone up and the state is "fresh". `live` tabs (patching, occlusion) clear the result and fill it in as they run.
 */
export function ResultPane({ store, tab, stale, has, live, children }: { store: ExperimentStore; tab: ExpTab; stale: boolean; has: boolean; live?: boolean; children: ReactNode }) {
  const t = useT()
  const rs = t.runState
  const running = store.running && store.runTab === tab
  const end = store.runEnd[tab]
  const state: ResultState = running ? 'running' : end === 'error' ? 'error' : end === 'cancelled' ? 'cancelled' : !has ? 'empty' : stale ? 'stale' : 'fresh'
  const note = !has ? null
    : state === 'running' ? (live ? rs.runningLive : rs.running)
      : state === 'cancelled' ? (live ? rs.cancelledLive : rs.cancelled)
        : state === 'error' ? (live ? rs.errorLive : rs.error) : null
  return (
    <div className={'respane' + (running && has && !live ? ' dim' : '')} data-result-state={state} data-run-id={store.runIds[tab] ?? 0} aria-busy={running}
      style={{ display: 'grid', gap: 10, alignContent: 'start', minWidth: 0 }}>
      {store.error && <p className="err">{t.engine(store.error)}</p>}
      {note && <p className={'runnote' + (state === 'running' ? '' : ' bad')} role="status">{note}</p>}
      {children}
    </div>
  )
}

/** Progress bar of the running job (under the toolbar): share done, time so far and a rough estimate of the rest. */
export function RunProgress({ store }: { store: ExperimentStore }) {
  const te = useT().exp
  if (!store.running || !store.plan.length) return null
  const p = store.progress
  const el = (performance.now() - store.startedAt) / 1000
  const rest = p > 0.03 ? Math.ceil((el * (1 - p)) / p) : null
  const pc = Math.floor(p * 100)
  return (
    <div className="runprog" role="progressbar" aria-valuenow={pc} aria-valuemin={0} aria-valuemax={100} aria-label={te.progressLabel}>
      <div className="track"><i style={{ width: `${p * 100}%` }} /></div>
      <span>{te.progress(pc, Math.floor(el), rest)}</span>
    </div>
  )
}
