// State of the Experiment page, kept outside React so a comparison keeps running (and its result stays) while the
// user looks at other pages. One store per loaded model; the ablation is saved per model in localStorage.

import { Ablation, cleanScale } from '../engine/ablation'
import { compare, generate, Cancelled, type CompareResult, type Control, type PosScore, type RunOut } from '../engine/compare'
import { steeringVector, steerScores, steerSweep, sweepScales, vectorFromMeans, type SteerResult } from '../engine/steering'
import { findDirections, handoff, testSentence, type DirHandoff, type DirPool, type DirResult, type DirSettings, type DirTest } from '../engine/direction'
import { mulberry32, type Patch, type PatchSite, type Steer } from '../engine/model'
import { createModel } from '../engine/session'
import { patchAll, type PatchDirection, type PatchResult, type PatchSettings } from '../engine/patching'
import { attribute, type AttribResult, type AttribSettings } from '../engine/attribution'
import { inductionTest, type InductionResult } from '../engine/induction'
import { occludeAll, type OccludeMode, type OccludeResult, type OccludeSettings } from '../engine/occlusion'
import { trajectories, type TrajResult, type TrajSettings } from '../engine/trajectory'
import { traceFacts, bestTraceCell, type TraceKind, type TraceResult, type TraceSettings } from '../engine/facts'
import { wordAtPositions, wordOrder, type OrderResult, type OrderSettings, type WordPosResult, type WordPosSettings } from '../engine/position'
import { sampleAll, type SampleColumn, type SamplingResult, type SamplingSettings } from '../engine/sampling'
import { runSplit, runVariants, type SplitMode, type SplitResult, type SplitSettings, type VariantsResult } from '../engine/tokenization'
import { knockoutAll, rankParts, type KnockoutMode, type KnockoutResult, type KnockoutSettings, type KoPart } from '../engine/headKnockout'
import { sinkStudy, type SinkResult, type SinkSettings } from '../engine/attnSink'
import { cleanDistill, DISTILL_MAX_STEPS, readTeacher, sentenceIds, sentenceText, startDistill, stepDistill, wordOf, type DistillSettings, type DistillState, type Sentence, type Student, type Teacher } from '../engine/distill'
import { encode } from '../engine/tokenizer'
import type { GenSettings } from '../engine/session'
import type { Weights } from '../engine/weights'
import type { ModelId } from '../engine/models'
import { log } from '../log'
import { deviceStore, type DeviceChoice } from '../engine/gpu/device'
import type { LogRow } from './expExport'
import { whatIf, sweep, type InsideSet, type Reference, type SweepResult, type WhatIfResult, type WhatIfSettings, type SweepSettings } from '../engine/whatIf'
import type { EditEntry } from '../engine/formulaOps'

export interface ExpOptions {
  /** tokens to generate in a comparison */
  newTokens: number
  /** compare at temperature 0 (greedy) instead of the Home sampling settings */
  greedy: boolean
  /** clicking a head switches its whole key/value group (SmolLM2) */
  groupClick: boolean
  /** the tab shown */
  tab: ExpTab
  /** factor a click on the grid applies (0 = switch off) */
  scale: number
  /** steering: the two prompts that make the direction (A − B), the block it enters, the largest strength, five strengths or one */
  steerA: string
  steerB: string
  steerLayer: number
  steerMax: number
  steerFive: boolean
  /** activation patching: the two prompts, the answers (empty = the most likely token), the direction and what to try */
  patchClean: string
  patchCorrupt: string
  patchAnsClean: string
  patchAnsCorrupt: string
  patchDir: PatchDirection
  patchResid: boolean
  patchHeads: boolean
  patchParts: boolean
  patchLast: boolean
  /** logit attribution: the answer and the other answer (empty = the most likely token / no difference) */
  attrAnswer: string
  attrOther: string
  /** induction: length of the random sequence and its seed */
  indLen: number
  indSeed: number
  /** occlusion: replace by a space or remove, and the answer (empty = the most likely token) */
  occMode: OccludeMode
  occAnswer: string
  /** trajectories: the second prompt (empty = none), which tokens, normalised or raw vectors */
  trajB: string
  trajWhich: 'last' | 'all'
  trajNorm: boolean
  /** direction: the two groups (one sentence per line), their names, the row of a sentence, and a new sentence to test */
  dirA: string
  dirB: string
  dirNameA: string
  dirNameB: string
  dirPool: DirPool
  dirTest: string
  /** head knockout: zero or mean, the answer and the other answer (empty = the most likely token / no difference) */
  koMode: KnockoutMode
  koAnswer: string
  koOther: string
  /** attention sink: the answer (empty = the most likely token) */
  sinkAnswer: string
  /** sampling: the settings columns (1 to 3), runs per column and new tokens per run */
  sampCols: SampleColumn[]
  sampRuns: number
  sampLen: number
  /** tokenization: the lines to compare, their answer; the text to cut the unusual way, how, which part, its answer */
  tokLines: string
  tokAnswer: string
  tokText: string
  tokMode: SplitMode
  tokPart: string
  tokSplitAnswer: string
  /** factual recall: the subject (text found in the prompt), the answer (empty = most likely), the map shown, noise samples, window */
  factSubject: string
  factAnswer: string
  factKind: TraceKind
  factSamples: number
  factWindow: number
  /** position: the word, the filler text, the positions (comma-separated), and the two prompts of the word-order test */
  posWord: string
  posFiller: string
  posList: string
  posA: string
  posB: string
  /** what if: the edited formulas (list entries), the text both models read, the ops measured inside, the sweep */
  wiEntries: EditEntry[]
  wiRef: Reference
  wiInside: InsideSet
  wiSweepValues: string
  wiSweepGen: boolean
  /** distillation: candidates K, distillation temperature, learning rate and starting logit */
  distK: number
  distT: number
  distLr: number
  distInit: number
}

export type ExpTab = 'off' | 'headko' | 'patch' | 'steer' | 'dir' | 'attr' | 'induct' | 'sink' | 'occl' | 'traj' | 'tokens' | 'sample' | 'fact' | 'pos' | 'whatif' | 'distill'
export const EXP_TABS: ExpTab[] = ['off', 'headko', 'patch', 'steer', 'dir', 'attr', 'induct', 'sink', 'occl', 'traj', 'tokens', 'sample', 'fact', 'pos', 'whatif', 'distill']

/**
 * State of a tab's result, exposed as data-result-state on its result pane (for screen recording and automation):
 * empty (never run), running, fresh, stale (inputs changed since), cancelled or error (the last run did not finish).
 */
export type ResultState = 'empty' | 'running' | 'fresh' | 'stale' | 'cancelled' | 'error'

export type ExpGroup = 'stop' | 'formula' | 'direction' | 'read' | 'input' | 'output' | 'train'
/**
 * The tab bar's groups, in learning order. Tabs that are planned but not built yet are listed too (as plain ids) and
 * left out by expGroups(), so adding a tab only means adding it to ExpTab / EXP_TABS; a group with no tab is hidden.
 */
const GROUPS: { id: ExpGroup; tabs: string[] }[] = [
  { id: 'stop', tabs: ['off', 'headko', 'patch'] },
  { id: 'formula', tabs: ['whatif'] },
  { id: 'direction', tabs: ['steer', 'dir'] },
  { id: 'read', tabs: ['attr', 'fact', 'induct', 'sink', 'traj'] },
  { id: 'input', tabs: ['occl', 'pos', 'tokens'] },
  { id: 'output', tabs: ['sample'] },
  { id: 'train', tabs: ['distill'] },
]
export function expGroups(): { id: ExpGroup; tabs: ExpTab[] }[] {
  return GROUPS.map(g => ({ id: g.id, tabs: g.tabs.filter((t): t is ExpTab => (EXP_TABS as string[]).includes(t)) })).filter(g => g.tabs.length > 0)
}
export const groupOf = (tab: ExpTab): ExpGroup => expGroups().find(g => g.tabs.includes(tab))?.id ?? 'stop'

/** The three columns a new sampling study starts with: greedy, a usual setting, and a hot one. */
export const SAMPLE_COLUMNS: SampleColumn[] = [
  { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1 },
  { temperature: 0.7, topK: 0, topP: 0.9, repetitionPenalty: 1 },
  { temperature: 1.5, topK: 0, topP: 1, repetitionPenalty: 1 },
]
export const SAMPLE_RUNS = { min: 5, max: 50 }
export const SAMPLE_LEN = { min: 1, max: 50 }

/** Keep a column's numbers in range (a saved or typed value can be anything). */
export function cleanColumn(c: Partial<SampleColumn>): SampleColumn {
  const n = (v: unknown, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d)
  return {
    temperature: Math.min(2, Math.max(0, n(c.temperature, 1))),
    topK: Math.min(1000, Math.max(0, Math.round(n(c.topK, 0)))),
    topP: Math.min(1, Math.max(0.01, n(c.topP, 1))),
    repetitionPenalty: Math.min(2, Math.max(1, n(c.repetitionPenalty, 1))),
  }
}

const DEFAULT_OPTS: ExpOptions = {
  newTokens: 10, greedy: true, groupClick: false, tab: 'off', scale: 0,
  steerA: 'Love', steerB: 'Hate', steerLayer: 6, steerMax: 1, steerFive: true,
  patchClean: 'When Mary and John went to the store, John gave a drink to',
  patchCorrupt: 'When Mary and John went to the store, Mary gave a drink to',
  patchAnsClean: '', patchAnsCorrupt: '', patchDir: 'restore', patchResid: true, patchHeads: true, patchParts: true, patchLast: false,
  attrAnswer: '', attrOther: '', indLen: 30, indSeed: 1, occMode: 'replace', occAnswer: '',
  trajB: '', trajWhich: 'last', trajNorm: true,
  factSubject: '', factAnswer: '', factKind: 'mlp', factSamples: 3, factWindow: 3,
  posWord: ' cat', posFiller: ' The weather was nice, so we walked along the river and talked about many things before dinner.', posList: '2, 8, 16, 32, 64',
  posA: 'Mary gave John a book. The book now belongs to', posB: 'John gave Mary a book. The book now belongs to',
  wiEntries: [], wiRef: 'original', wiInside: 'resid', wiSweepValues: '1, 2, 4, 8, 16, 32, 64', wiSweepGen: false,
  dirA: '', dirB: '', dirNameA: 'A', dirNameB: 'B', dirPool: 'last', dirTest: '',
  sampCols: SAMPLE_COLUMNS, sampRuns: 20, sampLen: 10,
  tokLines: '2 + 3 =\n2+3=\ntwo plus three is\n2 plus 3 equals', tokAnswer: '5',
  tokText: 'Paris is the capital of', tokMode: 'char', tokPart: 'Paris', tokSplitAnswer: 'France',
  koMode: 'zero', koAnswer: '', koOther: '', sinkAnswer: '',
  distK: 5, distT: 1, distLr: 1, distInit: 0,
}

/** The options a model starts with (they depend on its size: a block that exists, fewer sampling runs for the slower SmolLM2). */
export function defaultOpts(modelId: ModelId, nLayer: number): ExpOptions {
  return {
    ...DEFAULT_OPTS,
    steerLayer: DEFAULT_OPTS.steerLayer < nLayer ? DEFAULT_OPTS.steerLayer : Math.floor(nLayer / 2),
    sampRuns: modelId === 'gpt2' ? DEFAULT_OPTS.sampRuns : 10,
  }
}

/** Sentences of a group: one per line, blank lines left out. */
export const dirLines = (text: string) => text.split(/\r?\n/).map(x => x.trim()).filter(Boolean)

const LOG_KEY = 'lsd.explog'
const LOG_MAX = 2000

function read<T>(key: string): T | null {
  try { const v = localStorage.getItem(key); return v ? JSON.parse(v) as T : null } catch { return null }
}
function write(key: string, v: unknown) {
  try { localStorage.setItem(key, JSON.stringify(v)) } catch { /* no storage */ }
}

/** The cell with the largest share among the heads (or the residual stream if no head was tried). */
export function bestCell(r: PatchResult): PatchSite | null {
  let best: { site: PatchSite; v: number } | null = null
  const see = (c: { site: PatchSite; share: number } | null) => { if (c && Number.isFinite(c.share) && (!best || c.share > best.v)) best = { site: c.site, v: c.share } }
  r.heads.forEach(row => row.forEach(see))
  if (!best) r.resid.forEach(row => row.forEach(see))
  return (best as { site: PatchSite } | null)?.site ?? null
}

/** The head with the largest value of f(score). */
export function topHead(scores: number[][], f: (v: number) => number): { layer: number; head: number } | null {
  let best: { layer: number; head: number; v: number } | null = null
  scores.forEach((row, layer) => row.forEach((v, head) => { if (!best || f(v) > best.v) best = { layer, head, v: f(v) } }))
  return best ? { layer: (best as { layer: number }).layer, head: (best as { head: number }).head } : null
}

/** “Love” − “Hate”; an empty B is shown as spaces (␣). */
export const steerLabel = (a: string, b: string) => `“${a}” − ${b ? `“${b}”` : '“␣…”'}`

const sameRun = (a: { prompt: number[]; settings: GenSettings }, prompt: number[], s: GenSettings) =>
  a.prompt.length === prompt.length && a.prompt.every((t, i) => t === prompt[i]) && JSON.stringify(a.settings) === JSON.stringify(s)

export class ExperimentStore {
  ablation: Ablation
  opts: ExpOptions
  result: CompareResult | null = null
  /** steering tab: the last sweep, the strength picked in it, and the per-position comparison of each strength (by index) */
  steer: SteerResult | null = null
  steerSel = 0
  steerScores = new Map<number, PosScore[]>()
  /** patching tab: the last result (filled in while it runs), the cell picked, and the clean run (source of the values) */
  patch: PatchResult | null = null
  patchSel: PatchSite | null = null
  private patchSrc: { tokens: number[]; model: Patch['src'] } | null = null
  /** the four studies: last result and what is picked in it */
  attr: AttribResult | null = null
  attrSel: { layer: number; head: number } | null = null
  induct: InductionResult | null = null
  indSel: { layer: number; head: number } | null = null
  indPos: number | null = null
  /** the same sequence with one head switched off */
  inductOff: { r: InductionResult; head: { layer: number; head: number } } | null = null
  occl: OccludeResult | null = null
  occSel: number | null = null
  traj: TrajResult | null = null
  trajSel: number | null = null
  /** factual recall: the last trace (filled in while it runs), the cell picked, and the direct share of each block's MLP */
  fact: TraceResult | null = null
  factSel: { pos: number; layer: number } | null = null
  factAttr: AttribResult | null = null
  /** position: word at positions, word order, and the position picked in the first */
  posWord: WordPosResult | null = null
  posOrder: OrderResult | null = null
  posSel: number | null = null
  /** sampling: last result (fills in one column at a time) and the output group picked (column, group) */
  samp: SamplingResult | null = null
  sampSel: { col: number; group: number } | null = null
  /** tokenization: the variants table and the line picked; the usual vs unusual cut */
  tokVar: VariantsResult | null = null
  tokSel = 0
  tokSplit: SplitResult | null = null
  /** head knockout: last result (filled in while it runs), the part picked, and the attribution run next to it */
  ko: KnockoutResult | null = null
  koSel: KoPart | null = null
  koAttr: AttribResult | null = null
  /** attention sink: last result and the head picked */
  sink: SinkResult | null = null
  sinkSel: { layer: number; head: number } | null = null
  /** what if: the last comparison and sweep (the sweep fills in one value at a time) */
  wi: WhatIfResult | null = null
  wiSweep: SweepResult | null = null
  /** what if: the tab's last job was a sweep (not the comparison) */
  private wiSweepLast = false
  /** What if: the results shown are filled in by the last job, so a cancelled or failed one leaves partial results, not the previous ones. */
  get wiLive() { return this.wiSweepLast && !!this.wiSweep }
  /** distillation: the teacher's reading, both students, and whether they update on their own (one update per frame) */
  distTeacher: Teacher | null = null
  dist: DistillState | null = null
  /** the sentence written with the students' words, and the change of the prompt's text that the tab still has to make */
  distSent: Sentence | null = null
  distText: { from: string; to: string } | null = null
  distAuto = false
  /** the texts A and B of the last sweep */
  steerText = { a: '', b: '' }
  /** direction tab: the last result, the boundary shown, the sentence picked (A then B), and the new sentence's test */
  dir: DirResult | null = null
  dirSel = 0
  dirPick: number | null = null
  dirTestResult: DirTest | null = null
  /** a direction handed to the steering tab (used instead of A − B while set), and the one the last sweep used */
  steerDir: DirHandoff | null = null
  steerUsed: DirHandoff | null = null
  /** a direction handed to the trajectory tab, and the one its last run drew */
  trajDir: DirHandoff | null = null
  /** runs finished so far, the tab of the last one, and how many of them are in the experiment log */
  finished = 0
  finishedTab: ExpTab = 'off'
  logged = 0
  /** experiment log: one row per finished run (all models), kept in localStorage */
  expLog: LogRow[] = read<LogRow[]>(LOG_KEY) ?? []
  /** per tab: runs started so far (data-run-id), how the last one ended, and the tab of the run going on now */
  runIds: Partial<Record<ExpTab, number>> = {}
  runEnd: Partial<Record<ExpTab, 'fresh' | 'cancelled' | 'error'>> = {}
  runTab: ExpTab | null = null
  running = false
  phase = ''
  done = 0
  total = 0
  error = ''
  /** unmodified run kept for reuse while the prompt and settings stay the same */
  private base: { prompt: number[]; settings: GenSettings; device: DeviceChoice; out: RunOut } | null = null
  private ctl: Control | null = null
  private listeners = new Set<() => void>()
  version = 0

  constructor(readonly weights: Weights, readonly modelId: ModelId) {
    const { nLayer, nHead } = weights.config
    this.ablation = Ablation.parse(read('lsd.ablation.' + modelId), nLayer, nHead)
    const def = defaultOpts(modelId, nLayer)
    this.opts = { ...def, ...read<Partial<ExpOptions>>('lsd.experiment.' + modelId) }
    if (!(this.opts.steerLayer >= 0 && this.opts.steerLayer < nLayer)) this.opts.steerLayer = def.steerLayer
    this.opts.scale = cleanScale(this.opts.scale)
    if (!EXP_TABS.includes(this.opts.tab)) this.opts.tab = 'off'
    const cols = Array.isArray(this.opts.sampCols) ? this.opts.sampCols.slice(0, 3).map(cleanColumn) : []
    this.opts.sampCols = cols.length ? cols : SAMPLE_COLUMNS
    this.opts.sampRuns = Math.min(SAMPLE_RUNS.max, Math.max(SAMPLE_RUNS.min, Math.round(this.opts.sampRuns) || 20))
    this.opts.sampLen = Math.min(SAMPLE_LEN.max, Math.max(SAMPLE_LEN.min, Math.round(this.opts.sampLen) || 10))
    if (!['char', 'byte', 'mine'].includes(this.opts.tokMode)) this.opts.tokMode = 'char'
    if (this.opts.koMode !== 'zero' && this.opts.koMode !== 'mean') this.opts.koMode = 'zero'
    if (!Array.isArray(this.opts.wiEntries)) this.opts.wiEntries = []
    if (this.opts.wiRef !== 'edited') this.opts.wiRef = 'original'
    if (this.opts.wiInside !== 'all') this.opts.wiInside = 'resid'
    const d = this.distSettings()
    Object.assign(this.opts, { distK: d.k, distT: d.temperature, distLr: d.lr, distInit: d.init })
  }

  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn) } }
  getVersion = () => this.version
  private notify() { this.version++; for (const l of this.listeners) l() }

  setAblation(a: Ablation) {
    this.ablation = a
    write('lsd.ablation.' + this.modelId, a.toJSON())
    this.notify()
  }

  setOpts(o: Partial<ExpOptions>) {
    this.opts = { ...this.opts, ...o }
    write('lsd.experiment.' + this.modelId, this.opts)
    this.notify()
  }

  /**
   * Back to the model's defaults: every part on, every tab's options, no direction handed over. The open tab, the
   * results shown and the experiment log stay, formulas of the What if list are switched off (not deleted), and a job
   * that is running goes on with what it started with.
   */
  resetConditions() {
    this.steerDir = null
    this.trajDir = null
    this.setAblation(Ablation.none)
    const { tab, wiEntries } = this.opts
    this.setOpts({ ...defaultOpts(this.modelId, this.weights.config.nLayer), tab, wiEntries: wiEntries.map(e => ({ ...e, on: false })) })
    if (!this.running) this.distReset()
  }

  /** The settings a comparison uses: Home's, with the Experiment page's token count and (optionally) temperature 0. */
  settingsFrom(home: GenSettings): GenSettings {
    return { ...home, maxNewTokens: Math.max(1, Math.min(200, Math.round(this.opts.newTokens) || 1)), ...(this.opts.greedy ? { temperature: 0 } : {}) }
  }

  /**
   * Progress of the whole job for the progress bar: the phases it goes through in order (`plan`), and the share
   * done so far (finished phases plus the done/total of the current one; never goes back).
   */
  plan: string[] = []
  progress = 0
  startedAt = 0

  private control(): Control {
    const ctl: Control = {
      cancelled: false,
      onProgress: (phase, done, total) => {
        this.phase = phase; this.done = done; this.total = total
        const i = this.plan.indexOf(phase)
        if (i >= 0) this.progress = Math.max(this.progress, Math.min(1, (i + (total > 0 ? Math.min(1, done / total) : 0)) / this.plan.length))
        this.notify()
      },
      // generate() and readText() (Switch off / scale parts, Steering, the debugger's comparison column) follow the
      // compute device picked on Settings; the other studies run on the CPU
      gpu: deviceStore.choice() === 'gpu' ? { passes: 0, error: '' } : undefined,
    }
    this.ctl = ctl
    return ctl
  }

  /** Runs one job. `tab` marks a job whose result replaces that tab's result (it gets a new run id). */
  private async guard<T>(what: string, fn: (ctl: Control) => Promise<T>, plan: string[] = [], tab?: ExpTab): Promise<T | null> {
    if (this.running) return null
    this.running = true
    this.runTab = tab ?? null
    if (tab) this.runIds[tab] = (this.runIds[tab] ?? 0) + 1
    this.error = ''
    this.plan = plan
    this.progress = 0
    this.startedAt = performance.now()
    const ctl = this.control()
    this.notify()
    try {
      const r = await fn(ctl)
      if (tab) this.runEnd[tab] = 'fresh'
      return r
    } catch (e) {
      if (e instanceof Cancelled) log.info('experiment', `${what} cancelled`)
      else { this.error = String(e); log.error('experiment', `${what} failed`, e) }
      if (tab) this.runEnd[tab] = e instanceof Cancelled ? 'cancelled' : 'error'
      return null
    } finally {
      this.running = false
      this.runTab = null
      this.ctl = null
      this.phase = ''
      this.plan = []
      this.notify()
    }
  }

  private async baseline(prompt: number[], settings: GenSettings, ctl: Control): Promise<RunOut> {
    // kept per device too: GPU and CPU agree only to about 1e-6, which can flip a near-tie when sampling
    const device: DeviceChoice = ctl.gpu ? 'gpu' : 'cpu'
    if (this.base && this.base.device === device && sameRun(this.base, prompt, settings)) return this.base.out
    const out = await generate(this.weights, prompt, settings, Ablation.none, ctl, 'Unmodified model')
    this.base = { prompt, settings, device, out }
    return out
  }

  /** Compare the unmodified model with the current ablation. */
  run(prompt: number[], settings: GenSettings) {
    const ablation = this.ablation
    log.info('experiment', 'Comparison started', { promptTokens: prompt.length, settings, ablation: ablation.summary(50) })
    return this.guard('Comparison', async ctl => {
      const base = await this.baseline(prompt, settings, ctl)
      const r = await compare(this.weights, prompt, settings, ablation, ctl, base)
      this.result = r
      this.markDone('off')
      log.info('experiment', 'Comparison finished', {
        ms: Math.round(r.ms), device: r.device, gpuError: ctl.gpu?.error || undefined, divergeAt: r.divergeAt, maxKL: +Math.max(0, ...r.scores.map(s => s.kl)).toFixed(4),
        base: r.base.ids.length, ablated: r.abl.ids.length,
      })
      return r
    }, ['Unmodified model', 'Model with parts switched off', 'Reading the unmodified text with parts switched off'], 'off')
  }

  /** The unmodified run for the debugger's comparison column (computed if not kept). */
  baselineFor(prompt: number[], settings: GenSettings) {
    return this.guard('Unmodified run', ctl => this.baseline(prompt, settings, ctl))
  }

  /** Steering tab: build the vector from A and B, then generate once per strength (same prompt, settings and seed). */
  runSteer(prompt: number[], settings: GenSettings) {
    const { steerA, steerB, steerLayer, steerMax, steerFive } = this.opts
    const scales = sweepScales(steerMax, steerFive)
    log.info('experiment', 'Steering started', { promptTokens: prompt.length, settings, a: steerA, b: steerB, layer: steerLayer, scales })
    const dir = this.steerDir
    return this.guard('Steering', async ctl => {
      ctl.onProgress?.('Building the steering vector', 0, 1)
      const vec = dir
        ? vectorFromMeans(this.weights, dir.layer, dir.meanA, dir.meanB, dir.residNorm)
        : await steeringVector(this.weights, steerLayer, encode(steerA), encode(steerB), ctl)
      const r = await steerSweep(this.weights, prompt, settings, vec, scales, ctl)
      this.steer = r
      this.steerUsed = dir
      this.steerText = dir ? { a: dir.nameA, b: dir.nameB } : { a: steerA, b: steerB }
      this.steerScores = new Map()
      this.steerSel = r.runs.findIndex(x => x.scale === Math.abs(steerMax)) >= 0 ? r.runs.findIndex(x => x.scale === Math.abs(steerMax)) : r.runs.length - 1
      log.info('experiment', 'Steering finished', { ms: Math.round(r.ms), device: r.device, norm: +vec.norm.toFixed(3), residNorm: +vec.residNorm.toFixed(3), texts: r.runs.map(x => x.ids.length) })
      await this.loadScores(ctl)
      this.markDone('steer')
      return r
    }, ['Building the steering vector', ...scales.map(s => `Generating with strength ${s}`), 'Reading the unmodified text with steering'], 'steer')
  }

  /** Pick a strength of the last sweep and compare it with strength 0 (computed once per strength). */
  selectSteer(i: number) {
    if (!this.steer || i < 0 || i >= this.steer.runs.length) return
    this.steerSel = i
    this.notify()
    if (!this.steerScores.has(i)) void this.guard('Steering comparison', ctl => this.loadScores(ctl), [], 'steer')
  }

  private async loadScores(ctl: Control, i = this.steerSel) {
    const r = this.steer
    if (!r || this.steerScores.has(i)) return
    const base = r.runs.find(x => x.scale === 0)
    if (!base) return
    ctl.onProgress?.('Reading the unmodified text with steering', 0, 1)
    this.steerScores.set(i, await steerScores(this.weights, r.prompt, base, r.vec, r.runs[i].scale, ctl))
  }

  /**
   * How much of the steering result the CSV holds (CR008): texts generated, and detailed comparisons computed out of
   * the strengths that have one (strength 0 is the reference and is not counted).
   */
  steerCoverage(): { gen: number; genTotal: number; cmp: number; cmpTotal: number } | null {
    const r = this.steer
    if (!r) return null
    const idx = r.runs.map((x, i) => (x.scale !== 0 ? i : -1)).filter(i => i >= 0)
    return { gen: r.runs.length, genTotal: r.runs.length, cmp: idx.filter(i => this.steerScores.has(i)).length, cmpTotal: idx.length }
  }

  /** Compute the detailed comparison of every strength that does not have one yet (CR008). */
  loadAllSteerScores() {
    const r = this.steer
    if (!r) return
    const todo = r.runs.map((x, i) => (x.scale !== 0 && !this.steerScores.has(i) ? i : -1)).filter(i => i >= 0)
    if (!todo.length) return
    log.info('experiment', 'Steering: computing the remaining detailed comparisons', { strengths: todo.map(i => r.runs[i].scale) })
    void this.guard('Steering comparison', async ctl => {
      for (let k = 0; k < todo.length; k++) {
        this.progress = k / todo.length
        await this.loadScores(ctl, todo[k])
        this.notify()
      }
    }, todo.map(() => 'Reading the unmodified text with steering'), 'steer')
  }

  /** The steering of the picked strength, for the debugger (null for strength 0). */
  steerPicked(): { steer: Steer | null; base: RunOut | null } {
    const r = this.steer
    if (!r) return { steer: null, base: null }
    const run = r.runs[this.steerSel]
    const base = r.runs.find(x => x.scale === 0) ?? null
    const label = steerLabel(this.steerText.a, r.vec.bPadded ? '' : this.steerText.b)
    return { steer: run && run.scale !== 0 ? { layer: r.vec.layer, vector: r.vec.vector, scale: run.scale, label } : null, base }
  }

  /** Patching tab: run the clean and corrupted prompts, then every patched run (the maps fill in as it goes). */
  runPatch(s: PatchSettings) {
    log.info('experiment', 'Patching started', { tokens: s.clean.length, direction: s.direction, resid: s.resid, heads: s.heads, parts: s.parts, lastOnly: s.lastOnly })
    this.patchSel = null
    this.patch = null
    return this.guard('Patching', async ctl => {
      let last = 0
      const r = await patchAll(this.weights, s, ctl, x => {
        this.patch = x
        const now = performance.now()
        if (now - last > 150) { last = now; this.notify() }
      })
      this.patch = r
      if (!this.patchSel) this.patchSel = bestCell(r)
      this.markDone('patch')
      log.info('experiment', 'Patching finished', { runs: r.runs, ms: Math.round(r.ms), ldClean: +r.clean.ld.toFixed(3), ldCorrupt: +r.corrupt.ld.toFixed(3) })
      return r
    }, ['Patching'], 'patch')
  }

  pickPatch(site: PatchSite) { this.patchSel = site; this.notify() }

  /** The patch of the picked cell, for the debugger: the base prompt with that one place taken from the source run. */
  async patchPicked(): Promise<{ tokens: number[]; patch: Patch } | null> {
    const r = this.patch, site = this.patchSel
    if (!r || !site) return null
    const restore = r.settings.direction === 'restore'
    const srcTokens = restore ? r.settings.clean : r.settings.corrupt
    if (!this.patchSrc || this.patchSrc.tokens.join() !== srcTokens.join()) {
      const m = await this.guard('Source run', async ctl => {
        const mm = createModel(this.weights)
        const g = mm.forward(srcTokens, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0))
        for (let x = g.next(); !x.done; x = g.next()) if (ctl.cancelled) throw new Cancelled()
        return mm
      })
      if (!m) return null
      this.patchSrc = { tokens: srcTokens, model: m }
    }
    return { tokens: restore ? r.settings.corrupt : r.settings.clean, patch: { site, src: this.patchSrc.model } }
  }

  /** Logit attribution of the prompt's next token. */
  runAttr(s: AttribSettings) {
    log.info('experiment', 'Attribution started', { tokens: s.tokens.length, answer: s.answer, other: s.other })
    return this.guard('Attribution', async ctl => {
      const r = await attribute(this.weights, s, ctl)
      this.attr = r
      const best = topHead(r.heads, v => v)
      this.attrSel = best
      this.markDone('attr')
      log.info('experiment', 'Attribution finished', { ms: Math.round(r.ms), actual: +r.actual.toFixed(3), total: +r.total.toFixed(3), best })
      return r
    }, ['Running the prompt', 'Splitting the logit'], 'attr')
  }

  pickAttr(sel: { layer: number; head: number }) { this.attrSel = sel; this.notify() }

  /**
   * Induction test: a random sequence fed twice. With `off`, the same sequence runs again with that head switched
   * off, and the loss of both runs is compared.
   */
  runInduct(bos: number | null, off: { layer: number; head: number } | null = null) {
    const s = off && this.induct ? this.induct.settings : { length: this.opts.indLen, seed: this.opts.indSeed }
    log.info('experiment', 'Induction test started', { ...s, off })
    if (!off) this.inductOff = null
    return this.guard('Induction test', async ctl => {
      const r = await inductionTest(this.weights, s, bos, ctl, off ? Ablation.of({ heads: [[off.layer, off.head]] }) : Ablation.none)
      if (off) this.inductOff = { r, head: off }
      else { this.induct = r; this.indSel = topHead(r.induction, v => v); this.indPos = null }
      this.markDone('induct')
      log.info('experiment', 'Induction test finished', { ms: Math.round(r.ms), meanFirst: +r.meanFirst.toFixed(3), meanSecond: +r.meanSecond.toFixed(3), off, best: this.indSel })
      return r
    }, ['Running the repeated sequence', 'Measuring the loss'], 'induct')
  }

  pickInduct(sel: { layer: number; head: number }) { this.indSel = sel; this.notify() }
  pickInductPos(pos: number | null) { this.indPos = pos; this.notify() }

  /** Occlusion: every token of the prompt in turn (the bars fill in as it runs). */
  runOccl(s: OccludeSettings) {
    log.info('experiment', 'Occlusion started', { tokens: s.tokens.length, positions: s.positions.length, mode: s.mode })
    this.occl = null
    this.occSel = null
    return this.guard('Occlusion', async ctl => {
      let last = 0
      const r = await occludeAll(this.weights, s, ctl, x => {
        this.occl = x
        const now = performance.now()
        if (now - last > 150) { last = now; this.notify() }
      })
      this.occl = r
      // pick the token whose removal hurts the answer most
      let best: number | null = null
      for (const c of r.cells) if (best === null || c.p < r.cells.find(x => x.pos === best)!.p) best = c.pos
      this.occSel = best
      this.markDone('occl')
      log.info('experiment', 'Occlusion finished', { ms: Math.round(r.ms), runs: r.cells.length, p: +r.p.toFixed(4) })
      return r
    }, ['Occluding tokens'], 'occl')
  }

  pickOccl(pos: number) { this.occSel = pos; this.notify() }

  /** Residual-stream trajectories of one or two prompts. */
  runTraj(s: TrajSettings) {
    log.info('experiment', 'Trajectories started', { prompts: s.prompts.map(p => p.length), which: s.which, normalized: s.normalized })
    const dir = this.trajDir
    return this.guard('Trajectories', async ctl => {
      const r = await trajectories(this.weights, s, ctl, dir)
      this.traj = r
      this.trajSel = null
      this.markDone('traj')
      log.info('experiment', 'Trajectories finished', { ms: Math.round(r.ms), points: r.points.length, explained: r.explained.map(x => +x.toFixed(3)) })
      return r
    }, ['Running the prompts', 'Finding the main directions', 'Logit lens'], 'traj')
  }

  pickTraj(i: number | null) { this.trajSel = i; this.notify() }

  /**
   * Factual recall: causal tracing of one kind (residual stream, MLP or attention). A result of the same settings
   * keeps the kinds it already has, so the other maps can be added later without running them again.
   */
  runFact(s: TraceSettings, kind: TraceKind) {
    log.info('experiment', 'Causal tracing started', { tokens: s.tokens.length, subject: s.subject, kind, samples: s.samples, window: s.window })
    const prev = this.fact
    return this.guard('Causal tracing', async ctl => {
      let last = 0
      const r = await traceFacts(this.weights, s, [kind], ctl, prev, x => {
        this.fact = x
        const now = performance.now()
        if (now - last > 150) { last = now; this.notify() }
      })
      this.fact = r
      const sel = this.factSel
      if (!sel || sel.pos >= s.tokens.length) this.factSel = bestTraceCell(r, kind)
      // the direct share of each MLP (logit attribution of the clean prompt), for comparison
      const a = this.factAttr
      if (!a || a.settings.tokens.join() !== s.tokens.join() || a.answer !== r.answer) {
        ctl.onProgress?.('Splitting the logit', 0, 1)
        this.factAttr = await attribute(this.weights, { tokens: s.tokens, answer: r.answer, other: null }, ctl)
      }
      this.markDone('fact')
      log.info('experiment', 'Causal tracing finished', { kind, runs: r.runs, ms: Math.round(r.ms), pClean: +r.pClean.toFixed(4), pCorrupt: +r.pCorrupt.toFixed(4), best: bestTraceCell(r, kind) })
      return r
    }, ['Running the clean and noised prompts', 'Restoring (runs)', 'Splitting the logit'], 'fact')
  }

  pickFact(sel: { pos: number; layer: number } | null) { this.factSel = sel; this.notify() }

  /** Position: the word at every position, and the two word orders. */
  runPos(a: WordPosSettings, b: OrderSettings) {
    log.info('experiment', 'Position study started', { word: a.word.length, positions: a.positions, a: b.a.length, b: b.b.length })
    return this.guard('Position study', async ctl => {
      const w = await wordAtPositions(this.weights, a, ctl)
      const o = await wordOrder(this.weights, b, ctl)
      this.posWord = w
      this.posOrder = o
      this.posSel = w.cos.length > 1 ? w.cos.length - 1 : 0
      this.markDone('pos')
      log.info('experiment', 'Position study finished', { ms: Math.round(w.ms + o.ms), lastCos: w.cos.map(r => +r[r.length - 1].toFixed(3)), orderCos: +o.cos[o.cos.length - 1].toFixed(3) })
      return w
    }, ['Running the word at each position', 'Running both prompts'], 'pos')
  }

  pickPos(i: number | null) { this.posSel = i; this.notify() }
  /** Direction tab: run both groups and build the direction at every boundary. */
  runDir(s: DirSettings) {
    log.info('experiment', 'Direction search started', { a: s.a.length, b: s.b.length, pool: s.pool })
    return this.guard('Direction search', async ctl => {
      const r = await findDirections(this.weights, s, ctl)
      this.dir = r
      this.dirSel = r.best
      this.dirPick = null
      this.dirTestResult = null
      this.markDone('dir')
      const b = r.blocks[r.best]
      log.info('experiment', 'Direction search finished', { ms: Math.round(r.ms), best: r.best, score: +b.score.toFixed(3), heldOut: +b.heldOut.toFixed(3) })
      return r
    }, ['Running the sentences', 'Comparing the groups'], 'dir')
  }

  pickDirBlock(l: number) { if (this.dir && l >= 0 && l < this.dir.blocks.length) { this.dirSel = l; this.notify() } }
  pickDirSentence(i: number | null) { this.dirPick = i; this.notify() }

  /** Direction tab: where a new sentence falls on every boundary's direction. */
  runDirTest(ids: number[]) {
    const r = this.dir
    if (!r) return null
    log.info('experiment', 'Direction test started', { tokens: ids.length })
    return this.guard('Direction test', async ctl => {
      const x = await testSentence(this.weights, r, ids, ctl)
      this.dirTestResult = x
      log.info('experiment', 'Direction test finished', { side: +x.side[this.dirSel].toFixed(3), layer: this.dirSel })
      return x
    }, ['Running the new sentence'])
  }

  /** The direction of the boundary shown, as the groups' names give it. */
  dirHandoff(): DirHandoff | null {
    return this.dir ? handoff(this.dir, this.dirSel, this.dirNames().a, this.dirNames().b) : null
  }
  private dirNames() { return { a: this.opts.dirNameA.trim() || 'A', b: this.opts.dirNameB.trim() || 'B' } }

  /** Hand the direction of the boundary shown to the steering tab (same block), and go there. */
  steerWithDir() {
    const h = this.dirHandoff()
    if (!h || h.layer >= this.weights.config.nLayer) return
    this.steerDir = h
    this.setOpts({ tab: 'steer', steerLayer: h.layer })
  }

  clearSteerDir() { this.steerDir = null; this.notify() }

  /** Hand the direction of the boundary shown to the trajectory tab, and go there. */
  trajWithDir() {
    const h = this.dirHandoff()
    if (!h) return
    this.trajDir = h
    this.setOpts({ tab: 'traj' })
  }

  clearTrajDir() { this.trajDir = null; this.notify() }

  /** Sampling: every settings column × every seed (the columns fill in one at a time). */
  runSampling(s: SamplingSettings) {
    log.info('experiment', 'Sampling started', { promptTokens: s.prompt.length, columns: s.columns, runs: s.runs, length: s.length })
    this.samp = null
    this.sampSel = null
    const plan = ['Running the prompt', ...s.columns.map((_, i) => `Sampling with setting ${String.fromCharCode(65 + i)}`)]
    return this.guard('Sampling', async ctl => {
      const r = await sampleAll(this.weights, s, ctl, x => { this.samp = x; this.notify() })
      this.samp = r
      this.markDone('sample')
      this.sampSel = r.columns.length ? { col: Math.min(1, r.columns.length - 1), group: 0 } : null
      log.info('experiment', 'Sampling finished', {
        ms: Math.round(r.ms), columns: r.columns.map(c => ({ texts: c.groups.length, distinct2: c.distinct2 === null ? null : +c.distinct2.toFixed(3) })),
      })
      return r
    }, plan, 'sample')
  }

  pickSample(col: number, group: number) { this.sampSel = { col, group }; this.notify() }

  /** Tokenization: one run per line (the table fills in as it goes). */
  runTokVariants(lines: string[], answer: string) {
    log.info('experiment', 'Tokenization variants started', { lines: lines.length, answer })
    this.tokVar = null
    this.tokSel = 0
    return this.guard('Tokenization variants', async ctl => {
      const r = await runVariants(this.weights, lines, answer, ctl, x => { this.tokVar = x; this.notify() })
      this.tokVar = r
      this.markDone('tokens')
      log.info('experiment', 'Tokenization variants finished', { ms: Math.round(r.ms), rows: r.rows.map(x => x.ids.length) })
      return r
    }, ['Running the lines'], 'tokens')
  }

  pickTokLine(i: number) { this.tokSel = i; this.notify() }

  /** Tokenization: the same text with its usual tokens and cut the unusual way. */
  runTokSplit(s: SplitSettings) {
    log.info('experiment', 'Unusual tokenization started', { mode: s.mode, part: s.part, chars: s.text.length })
    return this.guard('Unusual tokenization', async ctl => {
      const r = await runSplit(this.weights, s, ctl)
      this.tokSplit = r
      this.markDone('tokens')
      log.info('experiment', 'Unusual tokenization finished', { ms: Math.round(r.ms), usual: r.usual.length, unusual: r.unusual.length, kl: +r.kl.toFixed(4) })
      return r
    }, ['Running the usual tokens', 'Running the unusual tokens'], 'tokens')
  }

  /** Head knockout: every head, attention layer and MLP switched off in turn (the maps fill in as it runs). */
  runKo(s: KnockoutSettings) {
    log.info('experiment', 'Head knockout started', { tokens: s.tokens.length, answer: s.answer, other: s.other, mode: s.mode })
    this.ko = null
    this.koSel = null
    this.koAttr = null
    return this.guard('Head knockout', async ctl => {
      let last = 0
      // progress by work, not by run count: a run computes the blocks from its part's block on (block 0 parts cost
      // the most), and the unmodified run computes every block
      const { nLayer, nHead } = this.weights.config
      const perBlock = nHead + 2
      const total = nLayer + perBlock * nLayer * (nLayer + 1) / 2
      const r = await knockoutAll(this.weights, s, ctl, x => {
        this.ko = x
        let work = nLayer
        for (let l = 0; l < nLayer; l++) work += Math.min(perBlock, Math.max(0, x.runs - l * perBlock)) * (nLayer - l)
        this.progress = Math.max(this.progress, Math.min(1, work / total))
        const now = performance.now()
        if (now - last > 150) { last = now; this.notify() }
      })
      this.ko = r
      this.koSel = rankParts(r, r.other !== null)[0]?.part ?? null
      this.markDone('headko')
      log.info('experiment', 'Head knockout finished', { runs: r.runs, ms: Math.round(r.ms), p: +r.base.p.toFixed(4), top: this.koSel })
      return r
    }, ['(weighted by work, set above)'], 'headko')
  }

  pickKo(part: KoPart) { this.koSel = part; this.notify() }

  /** Logit attribution of the knockout's prompt and answers, for the "compare with attribution" columns. */
  runKoAttr() {
    const r = this.ko
    if (!r) return
    return this.guard('Attribution', async ctl => {
      const a = await attribute(this.weights, { tokens: r.settings.tokens, answer: r.answer, other: r.other }, ctl)
      this.koAttr = a
      log.info('experiment', 'Attribution for the knockout finished', { ms: Math.round(a.ms) })
      return a
    }, ['Running the prompt', 'Splitting the logit'])
  }

  /** Attention sink: the first-token table, three runs and the vector lengths. */
  runSink(s: SinkSettings) {
    log.info('experiment', 'Attention sink started', { tokens: s.tokens.length, answer: s.answer, bos: s.bos })
    return this.guard('Attention sink', async ctl => {
      const r = await sinkStudy(this.weights, s, ctl)
      this.sink = r
      this.sinkSel = topHead(r.share, v => v)
      this.markDone('sink')
      log.info('experiment', 'Attention sink finished', { ms: Math.round(r.ms), runs: r.runs.map(x => x.p === null ? null : +x.p.toFixed(4)) })
      return r
    }, ['Running the prompt', 'Trying other first tokens'], 'sink')
  }

  pickSink(sel: { layer: number; head: number }) { this.sinkSel = sel; this.notify() }

  /** Switch one part off on the first tab (from the knockout tab). */
  switchOffPart(part: KoPart) {
    this.setAblation(part.kind === 'head' ? Ablation.of({ heads: [[part.layer, part.head]] }) : part.kind === 'attn' ? Ablation.of({ attn: [part.layer] }) : Ablation.of({ mlp: [part.layer] }))
    this.setOpts({ tab: 'off' })
  }

  /** Switch one head off on the first tab (from the attribution or induction tab). */
  switchOffHead(layer: number, head: number) {
    this.setAblation(Ablation.of({ heads: [[layer, head]] }))
    this.setOpts({ tab: 'off' })
  }

  /**
   * What if keeps its own original run, always from the CPU code the edited model runs on: baseline() may come from
   * another device, and a rounding difference could then pass for an effect of the edit
   */
  private wiBase: { prompt: number[]; settings: GenSettings; out: RunOut } | null = null

  /** What if: the original model's free text of the last run, when the prompt and settings are the same. */
  private wiOriginal(prompt: number[], settings: GenSettings): RunOut | undefined {
    return this.wiBase && sameRun(this.wiBase, prompt, settings) ? this.wiBase.out : undefined
  }

  /** What if: the original model against the model with the edited formulas of the tab's list. */
  runWhatIf(s: WhatIfSettings) {
    log.info('experiment', 'What if started', { promptTokens: s.prompt.length, settings: s.settings, edits: s.entries.filter(e => e.on).map(e => ({ kind: e.kind, layer: e.layer, expr: e.expr })), reference: s.reference, inside: s.inside })
    this.wiSweepLast = false
    return this.guard('What if', async ctl => {
      const r = await whatIf(this.weights, s, ctl, this.wiOriginal(s.prompt, s.settings))
      this.wiBase = { prompt: s.prompt, settings: s.settings, out: r.base }
      this.wi = r
      this.markDone('whatif')
      log.info('experiment', 'What if finished', {
        ms: Math.round(r.ms), firstDiff: r.firstDiff, error: r.error, maxKL: +Math.max(0, ...r.scores.map(x => x.kl)).toFixed(6), insideRows: r.insideRows.length,
      })
      return r
    }, ['Unmodified model', 'Model with edited formulas', 'Reading the same text with both models'], 'whatif')
  }

  /** What if: the same comparison for each value of c in one formula (fills in one value at a time). */
  runSweep(s: SweepSettings) {
    log.info('experiment', 'Formula sweep started', { promptTokens: s.prompt.length, values: s.values, generate: s.generate, entry: s.entryId })
    this.wiSweep = null
    this.wiSweepLast = true
    return this.guard('Formula sweep', async ctl => {
      const r = await sweep(this.weights, s, ctl, x => { this.wiSweep = x; this.notify() }, this.wiOriginal(s.prompt, s.settings))
      if (r.base) this.wiBase = { prompt: s.prompt, settings: s.settings, out: r.base }
      this.wiSweep = r
      this.markDone('whatif')
      log.info('experiment', 'Formula sweep finished', { ms: Math.round(r.ms), points: r.points.map(p => ({ v: p.value, kl: Number.isFinite(p.kl) ? +p.kl.toFixed(6) : null })) })
      return r
    }, s.generate ? ['Unmodified model', 'Sweeping'] : ['Sweeping'], 'whatif')
  }

  /** Distillation settings from the options, kept in range. */
  distSettings(): DistillSettings {
    const o = this.opts
    return cleanDistill({ k: o.distK, temperature: o.distT, lr: o.distLr, init: o.distInit })
  }

  /** Distillation: read the teacher on the prompt, then put both students at the start. `keep`: the prompt is the sentence so far. */
  runDistTeacher(prompt: number[], keep = false) {
    log.info('experiment', 'Distillation: reading the teacher', { promptTokens: prompt.length, settings: this.distSettings() })
    this.distAuto = false
    return this.guard('Distillation', async ctl => {
      const t = await readTeacher(this.weights, prompt, ctl)
      if (!keep) this.distSent = null
      this.distTeacher = t
      this.dist = startDistill(t, this.distSettings())
      this.markDone('distill')
      log.info('experiment', 'Distillation: teacher read', { ms: Math.round(t.ms), candidates: this.dist.cand.ids, outside: +this.dist.cand.outside.toFixed(4) })
      return t
    }, ['Reading the teacher’s prediction'], 'distill')
  }

  /**
   * Distillation: add a student's word (A: its top word, B: drawn by its probabilities) to the sentence and read the teacher on the longer text. Nothing changes
   * when the reading is cancelled or fails. The model's end mark finishes the sentence without another reading.
   */
  distNext(who: Student, text: string, chat: boolean) {
    const s = this.dist
    if (!s || this.running) return
    const cur = this.distSent
    if (cur?.words[cur.words.length - 1]?.stop) return
    const word = wordOf(s, who, Math.random())
    if (!word) return
    this.distAuto = false
    const old = cur ?? { base: s.teacher.prompt, baseText: text, chat, words: [] }
    const next: Sentence = { ...old, words: [...old.words, word] }
    log.info('experiment', 'Distillation: word added', { student: who, token: word.id, updates: s.step, words: next.words.length, end: word.stop })
    if (word.stop) { this.distSent = next; this.notify(); return }
    return this.guard('Distillation', async ctl => {
      const t = await readTeacher(this.weights, sentenceIds(next), ctl)
      this.setSentence(old, next)
      this.distTeacher = t
      this.dist = startDistill(t, this.distSettings())
      this.markDone('distill')
      return t
    }, ['Reading the teacher’s prediction'], 'distill')
  }

  /** Take back the last word, or all of them: the teacher and the students return as they were (no new run). */
  distBack(all = false) {
    const cur = this.distSent
    if (!cur?.words.length || this.running) return
    this.distAuto = false
    const n = all ? 0 : cur.words.length - 1
    const { state } = cur.words[n]
    this.setSentence(cur, { ...cur, words: cur.words.slice(0, n) })
    this.distTeacher = state.teacher
    // settings changed since then: the students of that word start over with the new ones
    const now = this.distSettings()
    this.dist = JSON.stringify(now) === JSON.stringify(state.settings) ? state : startDistill(state.teacher, now)
    log.info('experiment', 'Distillation: words taken back', { words: n })
    this.notify()
  }

  private setSentence(old: Sentence, next: Sentence) {
    const from = sentenceText(old), to = sentenceText(next)
    this.distText = from === to ? null : { from, to }
    this.distSent = next.words.length ? next : null
  }

  /** Change distillation settings: both students start over from the teacher already read (no new run). */
  setDistOpts(o: Partial<Pick<ExpOptions, 'distK' | 'distT' | 'distLr' | 'distInit'>>) {
    this.opts = { ...this.opts, ...o }
    write('lsd.experiment.' + this.modelId, this.opts)
    this.distReset()
  }

  /** `n` more updates of both students. */
  distStep(n: number) {
    if (!this.dist) return
    stepDistill(this.dist, n)
    if (this.dist.step >= DISTILL_MAX_STEPS) this.distAuto = false
    this.notify()
  }

  /** Both students back to the start (same settings give the same numbers again). */
  distReset() {
    this.distAuto = false
    if (this.distTeacher) {
      this.dist = startDistill(this.distTeacher, this.distSettings())
      log.info('experiment', 'Distillation: students start over', { settings: this.dist.settings })
    }
    this.notify()
  }

  setDistAuto(on: boolean) {
    if (on && (!this.dist || this.dist.step >= DISTILL_MAX_STEPS)) return
    if (this.distAuto !== on && this.dist) log.info('experiment', on ? 'Distillation: auto updates started' : 'Distillation: auto updates paused', { step: this.dist.step })
    this.distAuto = on
    this.notify()
  }

  cancel() { if (this.ctl) this.ctl.cancelled = true }

  private markDone(tab: ExpTab) { this.finished++; this.finishedTab = tab }

  /** Add a row to the experiment log (the oldest rows go past LOG_MAX). */
  addLog(row: LogRow) {
    this.expLog = [...this.expLog, row].slice(-LOG_MAX)
    write(LOG_KEY, this.expLog)
    this.notify()
  }

  clearLog() {
    this.expLog = []
    write(LOG_KEY, this.expLog)
    this.notify()
  }
}
