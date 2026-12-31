import { lazy, Suspense, type ReactNode, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { clearModelCache, downloadPlan, loadModel, loadPickedFile, type LoadedModel, type DownloadPlan, type Weights } from '../engine/weights'
import { MODELS, MODEL_LIST, migrateModelId, type ModelDef, type ModelId } from '../engine/models'
import { GPT2_TOKENIZER, setTokenizer, tokenizerFromJson } from '../engine/tokenizer'
import { Session, opIndex, type Baseline, type BpKey, type GenSettings } from '../engine/session'
import { Ablation } from '../engine/ablation'
import { ARCHS, type OpKind, type Patch, type Steer } from '../engine/model'
import { entriesApplied, entryEdits, firstBlock, type EditEntry } from '../engine/formulaOps'
import type { FxControl } from './FormulaEdit'
import { ExperimentStore } from './experiment'
import { syncModel } from './track'
import { RecSwitch, recClass, useRec, useRecKey, useTooltipSuppression } from './recMode'
import { useHelpTarget, type HelpTarget } from './help/helpLink'
import { ExperimentView } from './ExperimentView'
import type { TokenRole } from '../engine/chat'
import { Home } from './Home'
import { DebuggerView } from './DebuggerView'
import { NetworkView } from './NetworkView'
import { WeightsView } from './WeightsView'
import { AnalysisView } from './AnalysisView'
import { LogsView } from './LogsView'
import { SettingsView } from './SettingsView'
import { log } from '../log'
import { useStepKeys } from './stepKeys'
import { DebugBar, DebugStatus } from './DebugBar'
import { LangSwitch } from './LangSwitch'
import { PerfMeter, PerfDrawer } from './PerfMonitor'
import { ContextGauge, type Draft } from './ContextGauge'
import { ConditionsChip, ConditionsDialog, RestoredNotice } from './ConditionsPanel'
import { listChanges } from './changes'
import { defaultChat, readChat, readSettings, savedStore, writeChat, writeSettings } from './saved'
import { DownloadConfirm } from './DownloadConfirm'
import { sourceStore } from '../engine/sources'
import { UnregisteredConfirm } from './Safety'
import { ModelSafetyError, type FileCheck } from '../engine/integrity'
import { useLang, useT } from './i18n'
import { createPortal } from 'react-dom'
import { canPopOut, isPoppable, popouts, usePopoutDoc, usePopouts, POPPABLE, type PopPage, type Popout } from './popout'
import { LayoutSwitch, paneCount, setPane, useSplit } from './split'
import { deviceStore, gpuDevice, gpuName } from '../engine/gpu/device'
import { gpuSupports, releaseGpuWeights } from '../engine/gpu/runtime'

// three.js is only loaded when the 3D page is opened
const KvCache3DView = lazy(() => import('./KvCache3DView'))
// the help panel (and the docs it shows) is only loaded when it is opened
const HelpPanel = lazy(() => import('./help/HelpPanel').then(m => ({ default: m.HelpPanel })))

export type Page = 'home' | 'debugger' | 'network' | 'attn2d' | 'kv3d' | 'weights' | 'analysis' | 'experiment' | 'logs' | 'settings'
const PAGES: Page[] = ['home', 'debugger', 'network', 'attn2d', 'kv3d', 'weights', 'analysis', 'experiment', 'logs', 'settings']
/** pages where the step keys work (they show the run) */
const STEP_PAGES: Page[] = ['debugger', 'network', 'attn2d', 'kv3d', 'weights', 'analysis']
/** pages that work before a model has loaded */
const ALWAYS: Page[] = ['home', 'logs', 'settings']

export interface LoadState {
  /** model chosen on Home (the weights may still be loading) */
  model: ModelDef
  weights: Weights | null
  loading: boolean
  loaded: number
  total: number
  phase: string
  source: string
  error: string
  /** set while the user is asked whether to download the model's files from Hugging Face */
  confirm: DownloadPlan | null
  /** the user said no to the download, or to an unregistered file: nothing is loaded until they ask again */
  declined: false | 'download' | 'unregistered'
  /** safety check results of the loaded model's files */
  checks: FileCheck[]
  /** set when a file did not pass the safety checks (instead of `error`) */
  blocked: ModelSafetyError | null
  /** a loaded but unregistered model, while the user is asked whether to use it */
  unsure: LoadedModel | null
}

/** Nothing loaded, nothing to ask, nothing to report: the start of every load. */
const FRESH: Omit<LoadState, 'model' | 'loading' | 'phase'> = { weights: null, source: '', loaded: 0, total: 0, error: '', confirm: null, declined: false, checks: [], blocked: null, unsure: null }
const failure = (e: unknown) => (e instanceof ModelSafetyError ? { blocked: e } : { error: String(e) })

const noop = () => () => {}
export function useSession(s: Session | null) {
  useSyncExternalStore(s ? s.subscribe : noop, s ? s.getVersion : () => 0)
}

function savedModel(): ModelDef {
  try { const id = migrateModelId(localStorage.getItem('lsd.model')); if (id) return MODELS[id] } catch { /* no storage */ }
  return MODELS.gpt2
}

/** first weight shown on the Weights page */
const defaultFocus = (w: Weights | null) => (w?.config.arch === 'llama' ? 'layers.0.self_attn.q_proj.weight' : 'h.0.attn.c_attn.weight')

export function App() {
  const t = useT()
  const [page, setPage] = useState<Page>('home')
  // the machine monitor's panel, kept open or closed across visits
  const [perfOpen, setPerfOpen] = useState(() => { try { return localStorage.getItem('lsd.perf') === '1' } catch { return false } })
  const togglePerf = useCallback(() => setPerfOpen(o => {
    try { localStorage.setItem('lsd.perf', o ? '0' : '1') } catch { /* no storage */ }
    log.debug('ui', `Machine monitor ${o ? 'closed' : 'opened'}`)
    return !o
  }), [])
  const [load, setLoad] = useState<LoadState>(() => ({ model: savedModel(), ...FRESH, loading: false, phase: '' }))
  const [session, setSession] = useState<Session | null>(null)
  /** the run Home would start (for the context gauge preview) */
  const [draft, setDraft] = useState<Draft | null>(null)
  const [weightFocus, setWeightFocus] = useState<string>('h.0.attn.c_attn.weight')
  /** increases with every load, so a slow load that was replaced by a newer one is ignored */
  const loadId = useRef(0)
  useSession(session)
  useSyncExternalStore(deviceStore.subscribe, deviceStore.version)
  // GPU picked in an earlier visit: look for it now, so the top bar can say whether it is there
  useEffect(() => { if (deviceStore.choice() === 'gpu') gpuDevice() }, [])
  // a GPU copy of other weights (an earlier model) is not needed any more
  useEffect(() => { releaseGpuWeights(load.weights) }, [load.weights])
  // Experiment page state (parts switched off, last comparison) for the loaded model
  const experiment = useMemo(() => (load.weights ? new ExperimentStore(load.weights, load.model.id) : null), [load.weights]) // eslint-disable-line react-hooks/exhaustive-deps
  // the tracked token and the held comparison belong to one model (CR010, CR012)
  useEffect(() => { if (load.weights) syncModel(load.model.id) }, [load.weights]) // eslint-disable-line react-hooks/exhaustive-deps
  useSyncExternalStore(experiment ? experiment.subscribe : noop, experiment ? experiment.getVersion : () => 0)
  // a replaced run must not keep auto-stepping in the background
  useEffect(() => () => session?.dispose(), [session])
  const split = useSplit()
  /** split view is on: the main area shows the page and up to three more side by side */
  const splitOn = isPoppable(page) && split.layout !== 'one'
  const extraPanes = splitOn ? split.panes.slice(0, paneCount(split.layout) - 1) : []
  useStepKeys(session, STEP_PAGES.includes(page) || extraPanes.some(p => STEP_PAGES.includes(p)), page)
  const pops = usePopouts()
  /** shown when the browser blocked a pop-out window */
  const [popBlocked, setPopBlocked] = useState(false)
  const [helpOpen, setHelpOpen] = useState(false)
  /** increases to give the help's search box the focus again */
  const [helpFocus, setHelpFocus] = useState(0)
  const toggleHelp = useCallback((open?: boolean) => {
    setHelpOpen(o => { const next = open ?? !o; if (next !== o) log.debug('ui', `Help: ${next ? 'open' : 'closed'}`); return next })
    setHelpFocus(n => n + 1)
  }, [])
  // recording mode (CR011): Alt+R, classes on the root, tooltips suppressed while it is on
  const rec = useRec()
  useRecKey(window)
  useTooltipSuppression(document, rec.on && rec.noTips)
  // an ⓘ next to a value opens the help at its definition (CR007)
  const helpTarget = useHelpTarget()
  const [helpAt, setHelpAt] = useState<HelpTarget | null>(null)
  useEffect(() => { if (helpTarget) { setHelpAt(helpTarget); setHelpOpen(true) } }, [helpTarget])
  useEffect(() => { if (!helpOpen) setHelpAt(null) }, [helpOpen])
  useEffect(() => {
    // F1 opens or closes the help; Ctrl+K (⌘K) opens it with the search box focused
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'F1' && !e.ctrlKey && !e.altKey && !e.metaKey) { e.preventDefault(); toggleHelp() }
      else if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === 'k' || e.key === 'K')) { e.preventDefault(); toggleHelp(true) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [toggleHelp])

  /** Start using a loaded model. */
  const useModel = useCallback((m: LoadedModel) => {
    setTokenizer(m.tokenizerJson ? tokenizerFromJson(m.def.id, m.tokenizerJson, m.def.stopTokens) : GPT2_TOKENIZER)
    setWeightFocus(defaultFocus(m.weights))
    setLoad(l => ({ ...l, model: m.def, weights: m.weights, loading: false, source: m.source, checks: m.checks, unsure: null }))
  }, [])

  /** Use a loaded model at once if every file is registered; otherwise ask first. */
  const offerModel = useCallback((m: LoadedModel) => {
    // the development switch is a deliberate choice already
    if (m.checks.some(c => c.status === 'unregistered' && c.reason !== 'dev')) setLoad(l => ({ ...l, loading: false, unsure: m }))
    else useModel(m)
  }, [useModel])

  /** Load a model. Files that would come from Hugging Face are downloaded only after the user agrees (`confirmed`). */
  const startLoad = useCallback(async (def: ModelDef, confirmed = false) => {
    const id = ++loadId.current
    setLoad(l => ({ ...l, ...FRESH, model: def, loading: true, phase: 'Loading ' + def.name }))
    try {
      if (!confirmed) {
        const plan = await downloadPlan(def)
        if (id !== loadId.current) return
        if (plan.files.length) {
          setLoad(l => ({ ...l, loading: false, confirm: plan }))
          return
        }
      }
      let last = 0
      const m = await loadModel(def, (loaded, total, phase) => {
        const now = performance.now()
        if (id === loadId.current && (now - last > 100 || loaded === total)) { last = now; setLoad(l => ({ ...l, loaded, total, phase })) }
      })
      if (id !== loadId.current) return
      offerModel(m)
    } catch (e) {
      if (id !== loadId.current) return
      log.error('weights', `${def.name} could not be loaded`, e)
      setLoad(l => ({ ...l, loading: false, ...failure(e) }))
    }
  }, [offerModel])

  useEffect(() => { startLoad(load.model) }, []) // eslint-disable-line react-hooks/exhaustive-deps

  /** Switch to another model: the current run is discarded, the old weights are released. */
  const pickModel = useCallback((mid: ModelId) => {
    if (mid === load.model.id && (load.weights || load.loading)) return
    log.info('model', `Switching model to ${MODELS[mid].name}`, { from: load.model.id })
    try { localStorage.setItem('lsd.model', mid) } catch { /* ignore */ }
    setSession(null)
    startLoad(MODELS[mid])
  }, [load.model.id, load.weights, load.loading, startLoad])

  /** Load a .safetensors file chosen by the user; the architecture is read from its weight names. */
  const loadLocalFile = useCallback(async (f: File) => {
    const id = ++loadId.current
    log.info('weights', `Loading local file chosen by user: ${f.name}`, { bytes: f.size })
    setLoad(l => ({ ...l, ...FRESH, loading: true, phase: 'Reading ' + f.name, total: f.size }))
    setSession(null)
    try {
      const m = await loadPickedFile(f)
      if (id !== loadId.current) return
      offerModel(m)
    } catch (e) {
      if (id !== loadId.current) return
      log.error('weights', `Could not read ${f.name}`, e)
      setLoad(l => ({ ...l, loading: false, ...failure(e) }))
    }
  }, [offerModel])

  /** Delete the browser's copy of the current model and load it again (asks before downloading). */
  const reloadFresh = useCallback(async () => {
    await clearModelCache(load.model)
    startLoad(load.model)
  }, [load.model, startLoad])

  const start = useCallback((tokens: number[], settings: GenSettings, mode: 'step' | 'continue' | 'all', roles: TokenRole[] | null) => {
    if (!load.weights) return
    const bps: Set<BpKey> | undefined = session?.breakpoints
    const s = new Session(load.weights, tokens, settings, bps, roles, { ablation: experiment?.ablation ?? Ablation.none, device: deviceStore.choice() })
    setFxEntries(list => list.some(e => e.on) ? list.map(e => ({ ...e, on: false })) : list) // a run from Home starts with the original formulas
    setSession(s)
    setPage('debugger')
    if (mode === 'step') s.stepInto()
    else if (mode === 'continue') s.continue()
    else s.runToEnd()
  }, [load.weights, session, experiment])

  /**
   * From the Experiment page: step through a run with parts switched off or scaled (or, from the steering tab, with
   * steering and nothing else), next to the unmodified model's answer.
   */
  const startExperiment = useCallback((tokens: number[], settings: GenSettings, roles: TokenRole[] | null, baseline: Baseline | null, steer?: Steer | null, patch?: Patch | null) => {
    if (!load.weights || !experiment) return
    const opts = patch ? { ablation: Ablation.none, patch, baseline } : steer !== undefined ? { ablation: Ablation.none, steer, baseline } : { ablation: experiment.ablation, baseline }
    const s = new Session(load.weights, tokens, settings, session?.breakpoints, roles, { ...opts, device: deviceStore.choice() })
    setFxEntries(list => list.some(e => e.on) ? list.map(e => ({ ...e, on: false })) : list) // Experiment runs use the original formulas
    setSession(s)
    setPage('debugger')
    s.stepInto()
  }, [load.weights, session, experiment])

  /**
   * Debugger formula edits: the list of edited formulas (switched-off entries are kept so they can come back), and a
   * new run of the same prompt from the start with the switched-on ones, keeping the run's other changes and
   * breakpoints, stopped at the given op of the first token (default: the first edited op).
   */
  const [fxEntries, setFxEntries] = useState<EditEntry[]>([])
  const fxId = useRef(0)
  // the entries are formulas of the loaded model's ops: another model starts with an empty list
  useEffect(() => { setFxEntries([]) }, [load.weights])
  const runEdits = useCallback((list: EditEntry[], at?: { layer: number; kind: OpKind }) => {
    if (!load.weights || !session) return
    setFxEntries(list)
    const arch = session.model.arch
    const edits = entryEdits(list, arch.id, session.model.cfg)
    const nLayer = session.model.cfg.nLayer
    const first = edits.map(e => ({ layer: firstBlock(e.layer), kind: e.kind }))
      .sort((a, b) => opIndex(nLayer, a.layer, a.kind, arch) - opIndex(nLayer, b.layer, b.kind, arch))[0]
    const stop = at ?? first ?? { layer: -1, kind: 'embed' as OpKind }
    const s = new Session(load.weights, session.prompt, session.settings, session.breakpoints, session.promptRoles,
      { ablation: session.ablation, steer: session.steer, patch: session.patch, baseline: session.baseline, edits, device: deviceStore.choice() })
    setSession(s)
    s.runTo(stop.layer, stop.kind)
  }, [load.weights, session])
  /** the switched-on entries of `list` take effect in this run from the next computed op (no new run) */
  const applyNow = useCallback((list: EditEntry[]) => {
    if (!session?.canApplyNow) return
    setFxEntries(list)
    void session.applyEdits(entryEdits(list, session.model.arch.id, session.model.cfg))
  }, [session])
  const fx = useMemo<FxControl>(() => ({ entries: fxEntries, setEntries: setFxEntries, run: runEdits, applyNow, nextId: () => ++fxId.current }), [fxEntries, runEdits, applyNow])
  /** From the Experiment page's What if tab: step through its prompt with its list of edits (it becomes the Debugger's list). */
  const openWithEdits = useCallback((tokens: number[], settings: GenSettings, roles: TokenRole[] | null, list: EditEntry[]) => {
    if (!load.weights) return
    const own = list.map(e => ({ ...e, id: ++fxId.current }))
    const cfg = load.weights.config
    const edits = entryEdits(own, cfg.arch, cfg)
    const arch = ARCHS[cfg.arch]
    const first = edits.map(e => ({ layer: firstBlock(e.layer), kind: e.kind }))
      .sort((a, b) => opIndex(cfg.nLayer, a.layer, a.kind, arch) - opIndex(cfg.nLayer, b.layer, b.kind, arch))[0] ?? { layer: -1, kind: 'embed' as OpKind }
    const s = new Session(load.weights, tokens, settings, session?.breakpoints, roles, { ablation: Ablation.none, edits, device: deviceStore.choice() })
    setFxEntries(own)
    setSession(s)
    setPage('debugger')
    s.runTo(first.layer, first.kind)
  }, [load.weights, session])
  const wiFx = useMemo(() => ({ entries: fxEntries, open: openWithEdits }), [fxEntries, openWithEdits])

  /** What differs from the model's defaults (CR021): counted in the top bar, listed and reset in its dialog. */
  const savedVersion = useSyncExternalStore(savedStore.subscribe, savedStore.version)
  const expVersion = experiment?.getVersion()
  const changes = useMemo(() => (experiment ? listChanges(t, {
    model: load.model, config: experiment.weights.config, settings: readSettings(load.model), chat: readChat(load.model),
    ablation: experiment.ablation, opts: experiment.opts, steerDir: experiment.steerDir, trajDir: experiment.trajDir, formulas: fxEntries,
  }) : []), [t, load.model, experiment, savedVersion, expVersion, fxEntries]) // eslint-disable-line react-hooks/exhaustive-deps
  const [changesOpen, setChangesOpen] = useState(false)
  /** part of the key of Home and Experiment, which read the saved settings when they open: a reset opens them anew */
  const [resets, setResets] = useState(0)
  const resetConditions = useCallback(() => {
    log.info('settings', `Conditions of ${load.model.name} reset to the defaults`, { changed: changes.map(c => c.id) })
    writeSettings(load.model, load.model.defaults)
    if (load.model.chat) writeChat(load.model, defaultChat(load.model))
    experiment?.resetConditions()
    setFxEntries(list => list.map(e => ({ ...e, on: false })))
    setResets(n => n + 1)
  }, [load.model, experiment, changes])
  // At start-up, say once when the settings restored from the last visit are not the defaults. They are read before
  // the page is used, so a setting changed while the model was still loading is not called restored.
  const [atStart] = useState(() => new Map(MODEL_LIST.map(m => [m.id, { settings: readSettings(m), chat: readChat(m) }])))
  const [restored, setRestored] = useState(0)
  const startSeen = useRef(false)
  useEffect(() => {
    if (!experiment || startSeen.current) return
    startSeen.current = true
    setRestored(listChanges(t, {
      model: load.model, config: experiment.weights.config, ...atStart.get(load.model.id)!,
      ablation: experiment.ablation, opts: experiment.opts, steerDir: null, trajDir: null, formulas: [],
    }).length)
  }, [experiment]) // eslint-disable-line react-hooks/exhaustive-deps

  // a linked cell is selected when the Weights page opens (null: the top-left one)
  const [weightCell, setWeightCell] = useState<{ r: number; c: number } | null>(null)
  const openWeight = useCallback((name: string, cell?: { r: number; c: number }) => { setWeightFocus(name); setWeightCell(cell ?? null); setPage('weights') }, [])

  const w = load.weights
  /** Debugger-side pages: drawn in the main window and in pop-outs. Links in them (open a weight, the network…) switch the main window. */
  const view = (pg: Page, focus: string, setFocus: (n: string) => void) => {
    if (pg === 'logs') return <LogsView />
    if (!w) return null
    switch (pg) {
      case 'debugger': return <DebuggerView session={session} openWeight={openWeight} goHome={() => setPage('home')} openNetwork={() => setPage('network')} fx={fx} />
      case 'network': return <NetworkView weights={w} session={session} openWeight={openWeight} />
      case 'kv3d': return <Suspense fallback={<div className="empty">{t.app.loading3d}</div>}><KvCache3DView key="3d" dim="3d" session={session} onOpenDebugger={() => setPage('debugger')} openNetwork={() => setPage('network')} openWeight={openWeight} /></Suspense>
      case 'attn2d': return <Suspense fallback={<div className="empty">{t.app.loading2d}</div>}><KvCache3DView key="2d" dim="2d" session={session} onOpenDebugger={() => setPage('debugger')} openNetwork={() => setPage('network')} /></Suspense>
      case 'weights': return <WeightsView weights={w} focus={focus} setFocus={setFocus} session={session} cell={setFocus === setWeightFocus ? weightCell : null} />
      case 'analysis': return <AnalysisView session={session} modelId={load.model.id} openNetwork={() => setPage('network')} />
      default: return null
    }
  }
  const popOut = (pg: Page = page) => {
    if (!isPoppable(pg)) return
    const ok = popouts.open(pg)
    setPopBlocked(!ok)
  }
  const popped = new Set(pops.map(p => p.page))
  const compute = computeLabel(t, w, session)
  return (
    <div className={'app' + (session?.autoStep ? ' auto' : '') + recClass(rec)}>
      <header className="top">
        <span className="brand">LLM Visual Step Debugger</span>
        <nav>
          {PAGES.map(id => (
            <button key={id} className={(page === id ? 'on' : '') + (popped.has(id as never) ? ' popped' : '')} disabled={!ALWAYS.includes(id) && !w} onClick={() => { log.debug('ui', `Page: ${id}`); setPage(id) }}>{t.app.pages[id]}</button>
          ))}
        </nav>
        {canPopOut() && (
          <button className="bt small-bt popbtn" disabled={!isPoppable(page) || (!w && page !== 'logs')} onClick={() => popOut()}
            title={isPoppable(page) ? t.pop.openTitle(t.app.pages[page]) : t.pop.notHere}>{t.pop.open}</button>
        )}
        <LayoutSwitch enabled={isPoppable(page)} />
        <div className="rt">
          {w
            ? <span className="st" title={`${load.model.name} · ${t.app.params((w.totalParams() / 1e6).toFixed(1))} · ${t.engine(load.source)}`}><span className="dot" /><span className="mdl">{load.model.name}</span><span className="more">&nbsp;· {t.app.params((w.totalParams() / 1e6).toFixed(1))} · <button className="lnk" title={t.app.showPaths} onClick={() => setPage('settings')}>{t.engine(load.source)}</button></span></span>
            : <span className="st">{load.loading ? t.app.loading(load.model.name) : t.app.notLoaded}</span>}
          {w && <ConditionsChip count={changes.length} onOpen={() => { setRestored(0); setChangesOpen(true) }} />}
          <button className={'cpu ' + compute.cls} title={compute.title} onClick={() => setPage('settings')}><span className="full">{compute.text}</span>{!compute.cls && <span className="short">CPU</span>}</button>
          <RecSwitch />
          <LangSwitch />
          <button className={'helpbtn' + (helpOpen ? ' on' : '')} title={t.help.buttonTitle} aria-label={t.help.button} aria-expanded={helpOpen} onClick={() => toggleHelp()}>
            <span className="q" aria-hidden="true">?</span><span className="w">{t.help.button}</span>
          </button>
        </div>
      </header>
      {w ? <ContextGauge session={session} max={w.config.nCtx} draft={page === 'home' ? draft : null}
        onReset={() => { log.info('session', 'Context reset: the current run was discarded'); setSession(null) }} /> : <div />}
      <DebugBar session={session} onOpenDebugger={() => setPage('debugger')} showButtons={page !== 'debugger'} goHome={() => setPage('home')}
        right={<PerfMeter open={perfOpen} onToggle={togglePerf} weights={w} session={session} />} />
      <div className={'body' + (perfOpen ? ' perf' : '')}>
        <main className={splitOn ? 'page splitmain' : 'page'}>
          {splitOn && (
            <div className={'split ' + split.layout}>
              <section className="pane">
                <div className="phead"><b>{t.app.pages[page]}</b><span className="muted">{t.split.followsNav}</span>
                  {canPopOut() && <button className="bt small-bt" onClick={() => popOut(page)} title={t.pop.openTitle(t.app.pages[page])}>↗</button>}</div>
                <div className="page pbody">{view(page, weightFocus, setWeightFocus)}</div>
              </section>
              {extraPanes.map((pp, i) => <SplitPane key={i} index={i} page={pp} initialFocus={weightFocus} view={view} onPopOut={canPopOut() ? () => popOut(pp) : null} />)}
            </div>
          )}
            {page === 'home' && <Home key={`${load.model.id}:${resets}`} load={load} onRetry={() => startLoad(load.model)} onReloadFresh={reloadFresh} onStart={start} session={session} models={MODEL_LIST} onPickModel={pickModel} onLocalFile={loadLocalFile} onDraft={setDraft}
            ablation={experiment?.ablation ?? Ablation.none} onEditAblation={() => setPage('experiment')} onClearAblation={() => experiment?.setAblation(Ablation.none)} />}
          {!splitOn && page !== 'home' && page !== 'experiment' && page !== 'settings' && view(page, weightFocus, setWeightFocus)}
          {page === 'experiment' && w && experiment && <ExperimentView key={resets} store={experiment} model={load.model} onOpenDebugger={startExperiment} edited={!!session?.edits.length} fx={wiFx} />}
          {page === 'settings' && <SettingsView currentModel={load.model.id} loaded={!!w} weights={w} />}
        </main>
        {perfOpen && <PerfDrawer onClose={togglePerf} weights={w} session={session} />}
      </div>
      {helpOpen && <Suspense fallback={null}><HelpPanel page={page} focusKey={helpFocus} target={helpAt} onClose={() => toggleHelp(false)} /></Suspense>}
      <DebugStatus session={session} page={page} onOpenDebugger={() => setPage('debugger')} pendingEdits={session && !entriesApplied(fxEntries, session.edits) ? fxEntries.filter(e => e.on).length || -1 : 0} />
      {load.unsure && <UnregisteredConfirm model={load.unsure}
        onUse={() => { log.warn('weights', `Unregistered model used at the user's request: ${load.unsure!.source}`); useModel(load.unsure!) }}
        onCancel={() => { log.info('weights', `Unregistered model not used: ${load.unsure!.source}`); sourceStore.clear(load.unsure!.def.id); setLoad(l => ({ ...l, ...FRESH, declined: 'unregistered' })) }} />}
      {load.confirm && <DownloadConfirm model={load.model} plan={load.confirm}
        onYes={() => { log.info('weights', `Download of ${load.model.name} accepted`); startLoad(load.model, true) }}
        onNo={() => { log.info('weights', `Download of ${load.model.name} declined`); setLoad(l => ({ ...l, confirm: null, declined: 'download' })) }} />}
      {changesOpen && w && <ConditionsDialog changes={changes} model={load.model.name} compute={compute.text} onReset={resetConditions} onClose={() => setChangesOpen(false)} />}
      {restored > 0 && changes.length > 0 && !changesOpen && <RestoredNotice count={restored} onDetails={() => { setRestored(0); setChangesOpen(true) }} onClose={() => setRestored(0)} />}
      {popBlocked && (
        <div className="popwarn" role="alert">
          <span>{t.pop.blocked} {t.pop.orSplit}</span>
          <button className="bt small-bt" onClick={() => setPopBlocked(false)}>{t.pop.dismiss}</button>
        </div>
      )}
      {pops.map(p => createPortal(
        <PopoutPage key={p.id} pop={p} load={load} session={session} initialFocus={weightFocus} view={view}
          toMain={pg => { setPage(pg); window.focus() }} />, p.root, String(p.id)))}
    </div>
  )
}

interface PopProps {
  pop: Popout
  load: LoadState
  session: Session | null
  /** weight shown first on a Weights pop-out; after that it keeps its own */
  initialFocus: string
  view: (pg: Page, focus: string, setFocus: (n: string) => void) => ReactNode
  /** switches the main window to a page and brings it to the front */
  toMain: (pg: Page) => void
}

/** One pop-out window: a slim bar (page, model), the step bar, the page, the status line. */
function PopoutPage({ pop, load, session, initialFocus, view, toMain }: PopProps) {
  const t = useT()
  const lang = useLang()
  const [focus, setFocus] = useState(initialFocus)
  useSession(session)
  const name = t.app.pages[pop.page]
  usePopoutDoc(pop, `${name} · LLM Visual Step Debugger`, document.documentElement.lang || lang)
  useStepKeys(session, STEP_PAGES.includes(pop.page), `${pop.page} (pop-out)`, pop.win)
  const rec = useRec()
  useRecKey(pop.win)
  useTooltipSuppression(pop.win.document, rec.on && rec.noTips)
  const w = load.weights
  return (
    <div className={'app popout' + (session?.autoStep ? ' auto' : '') + recClass(rec)}>
      <header className="top">
        <span className="brand">{name}</span>
        <div className="rt">
          <span className="st">{w ? <><span className="dot" />{load.model.name}</> : load.loading ? t.app.loading(load.model.name) : t.app.notLoaded}</span>
          <button className="bt small-bt" onClick={() => toMain(pop.page)} title={t.pop.toMainTitle}>{t.pop.toMain}</button>
        </div>
      </header>
      <DebugBar session={session} onOpenDebugger={() => toMain('debugger')} showButtons goHome={() => toMain('home')} />
      <main className="page">
        {w || pop.page === 'logs' ? view(pop.page, focus, setFocus) : <div className="empty">{load.loading ? t.app.loading(load.model.name) : t.app.notLoaded}</div>}
      </main>
      <DebugStatus session={session} page={pop.page} onOpenDebugger={() => toMain('debugger')} />
    </div>
  )
}

interface PaneProps {
  /** 0 = the second pane */
  index: number
  page: PopPage
  initialFocus: string
  view: (pg: Page, focus: string, setFocus: (n: string) => void) => ReactNode
  onPopOut: (() => void) | null
}

/** One of the extra panes of the split view: a menu to pick its page, and the page. */
function SplitPane({ index, page, initialFocus, view, onPopOut }: PaneProps) {
  const t = useT()
  const [focus, setFocus] = useState(initialFocus)
  return (
    <section className="pane">
      <div className="phead">
        <select value={page} onChange={e => setPane(index, e.target.value as PopPage)} aria-label={t.split.pick}>
          {POPPABLE.map(p => <option key={p} value={p}>{t.app.pages[p]}</option>)}
        </select>
        {onPopOut && <button className="bt small-bt" onClick={onPopOut} title={t.pop.openTitle(t.app.pages[page])}>↗</button>}
      </div>
      <div className="page pbody">{view(page, focus, setFocus)}</div>
    </section>
  )
}

/**
 * The compute device in the top bar, on every page. With GPU picked it is highlighted (blue), or shown as a warning
 * (yellow) when the GPU cannot be used and the CPU computes instead.
 */
function computeLabel(t: ReturnType<typeof useT>, w: Weights | null, session: Session | null): { cls: string; text: string; title: string } {
  const ta = t.app
  if (deviceStore.choice() === 'cpu') return { cls: '', text: ta.compute, title: ta.computeTitle }
  const st = deviceStore.state()
  const warn = (text: string, why: string) => ({ cls: 'gpuwarn', text, title: `${why}\n${ta.computeTitle}` })
  if (st.kind === 'unavailable') return warn(ta.gpuNoGpu, st.reason)
  if (w && !gpuSupports(w)) return warn(ta.gpuModel, '')
  if (session?.gpuError) return warn(ta.gpuError, session.gpuError)
  if (session?.cpuForEdit) return warn(ta.gpuEdited, t.fx.cpuTitle)
  if (st.kind !== 'ready') return { cls: 'gpu', text: ta.gpuChecking, title: ta.computeTitle }
  return { cls: 'gpu', text: ta.computeGpu, title: `${gpuName(st.info)}\n${ta.computeTitle}` }
}
