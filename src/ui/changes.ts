// What differs from the defaults (CR021): one list of the loaded model's run conditions, used by the top bar's
// "Defaults / Changed (N)", the list it opens, the reset and the notice at start-up. Names and values use the same words
// as the control on its page. Not in the list: the prompt, the compute device (one choice for all models) and display
// settings such as the language, the layout and the open Experiment tab.
import { scaleText, type Ablation } from '../engine/ablation'
import type { DirHandoff } from '../engine/direction'
import { editSpec, listText, type EditEntry, type EditScope } from '../engine/formulaOps'
import type { ModelDef } from '../engine/models'
import type { GenSettings } from '../engine/session'
import type { ModelConfig } from '../engine/weights'
import { SWEEP_NAME } from '../engine/whatIf'
import { defaultOpts, type ExpOptions, type ExpTab } from './experiment'
import type { Dict } from './i18n'
import { opInfo } from './opinfo'
import { defaultChat, type ChatState } from './saved'

/** Where a condition applies: every run (Home's too), only the Experiment page, or only the Debugger's current run. */
export type ChangeScope = 'runs' | 'experiment' | 'debugger'

export interface Change {
  id: string
  scope: ChangeScope
  name: string
  def: string
  cur: string
  /** the system message: `cur` only says how long it is, and this is its text, shown on request */
  text?: string
}

export interface Conditions {
  model: ModelDef
  config: ModelConfig
  settings: GenSettings
  chat: ChatState
  ablation: Ablation
  opts: ExpOptions
  /** directions handed over from the "Find a direction" tab */
  steerDir: DirHandoff | null
  trajDir: DirHandoff | null
  /** the Debugger's list of edited formulas */
  formulas: readonly EditEntry[]
}

type OptKey = Exclude<keyof ExpOptions, 'tab' | 'wiEntries'>
interface OptSpec {
  /** null: used by several tabs */
  tab: ExpTab | null
  name: (t: Dict) => string
  /** text for a value that is not plain text, a number or on / off */
  value?: (t: Dict, v: never) => string
  /** text for an empty value, e.g. "auto" for an answer */
  empty?: (t: Dict) => string
}

const auto = (t: Dict) => t.study.auto
/** Every saved Experiment option, in the order of the tabs. The type makes a new option fail the build until it is named here. */
const OPTS: Record<OptKey, OptSpec> = {
  newTokens: { tab: null, name: t => t.exp.newTokens },
  greedy: { tab: null, name: t => t.exp.temp0 },
  scale: { tab: 'off', name: t => t.exp.scaleLabel, value: (_, v: number) => scaleText(v) },
  groupClick: { tab: 'off', name: t => t.chg.groupClick },
  koMode: { tab: 'headko', name: t => t.study.ko.mode, value: (t, v: ExpOptions['koMode']) => t.study.ko.modes[v] },
  koAnswer: { tab: 'headko', name: t => t.study.attr.answer, empty: auto },
  koOther: { tab: 'headko', name: t => t.study.attr.other, empty: t => t.study.attr.none },
  patchClean: { tab: 'patch', name: t => t.patch.clean },
  patchCorrupt: { tab: 'patch', name: t => t.patch.corrupt },
  patchAnsClean: { tab: 'patch', name: t => t.patch.ansClean, empty: auto },
  patchAnsCorrupt: { tab: 'patch', name: t => t.patch.ansCorrupt, empty: auto },
  patchDir: { tab: 'patch', name: t => t.patch.direction, value: (t, v: ExpOptions['patchDir']) => t.patch[v] },
  patchResid: { tab: 'patch', name: t => t.patch.resid },
  patchHeads: { tab: 'patch', name: t => t.patch.heads },
  patchParts: { tab: 'patch', name: t => t.patch.parts },
  patchLast: { tab: 'patch', name: t => t.patch.lastPos },
  wiRef: { tab: 'whatif', name: t => t.wi.refLabel, value: (t, v: ExpOptions['wiRef']) => t.wi.ref[v] },
  wiInside: { tab: 'whatif', name: t => t.wi.insideLabel, value: (t, v: ExpOptions['wiInside']) => t.wi.inside[v] },
  wiSweepValues: { tab: 'whatif', name: t => t.wi.sweepValues(SWEEP_NAME) },
  wiSweepGen: { tab: 'whatif', name: t => t.wi.sweepGen },
  steerA: { tab: 'steer', name: t => t.steer.a },
  steerB: { tab: 'steer', name: t => t.steer.b },
  steerLayer: { tab: 'steer', name: t => t.steer.layer },
  steerMax: { tab: 'steer', name: t => t.steer.strength },
  steerFive: { tab: 'steer', name: t => t.steer.five },
  dirA: { tab: 'dir', name: t => t.chg.sentencesOf('A') },
  dirB: { tab: 'dir', name: t => t.chg.sentencesOf('B') },
  dirNameA: { tab: 'dir', name: t => t.dir.nameA },
  dirNameB: { tab: 'dir', name: t => t.dir.nameB },
  dirPool: { tab: 'dir', name: t => t.dir.pool, value: (t, v: ExpOptions['dirPool']) => t.dir[v] },
  dirTest: { tab: 'dir', name: t => t.dir.testPoint },
  attrAnswer: { tab: 'attr', name: t => t.study.attr.answer, empty: auto },
  attrOther: { tab: 'attr', name: t => t.study.attr.other, empty: t => t.study.attr.none },
  factSubject: { tab: 'fact', name: t => t.fact.subject },
  factAnswer: { tab: 'fact', name: t => t.fact.answer, empty: auto },
  factKind: { tab: 'fact', name: t => t.fact.kindLabel, value: (t, v: ExpOptions['factKind']) => t.fact.kinds[v] },
  factSamples: { tab: 'fact', name: t => t.fact.samples },
  factWindow: { tab: 'fact', name: t => t.fact.window },
  indLen: { tab: 'induct', name: t => t.study.ind.length },
  indSeed: { tab: 'induct', name: t => t.study.ind.seed },
  sinkAnswer: { tab: 'sink', name: t => t.study.attr.answer, empty: auto },
  trajB: { tab: 'traj', name: t => t.study.traj.promptB },
  trajWhich: { tab: 'traj', name: t => t.study.traj.which, value: (t, v: ExpOptions['trajWhich']) => t.study.traj[v] },
  trajNorm: { tab: 'traj', name: t => t.study.traj.norm },
  occMode: { tab: 'occl', name: t => t.study.occ.mode, value: (t, v: ExpOptions['occMode']) => t.study.occ[v] },
  occAnswer: { tab: 'occl', name: t => t.study.occ.answer, empty: auto },
  posWord: { tab: 'pos', name: t => t.pos.word },
  posFiller: { tab: 'pos', name: t => t.pos.filler },
  posList: { tab: 'pos', name: t => t.pos.positions },
  posA: { tab: 'pos', name: t => t.chg.promptOf('A') },
  posB: { tab: 'pos', name: t => t.chg.promptOf('B') },
  tokLines: { tab: 'tokens', name: t => t.tokz.linesTitle },
  tokAnswer: { tab: 'tokens', name: t => `${t.tokz.linesTitle} · ${t.tokz.answer}`, empty: t => t.tokz.noAnswer },
  tokText: { tab: 'tokens', name: t => t.tokz.splitTitle },
  tokMode: { tab: 'tokens', name: t => t.tokz.modeLabel, value: (t, v: ExpOptions['tokMode']) => t.tokz.modes[v] },
  tokPart: { tab: 'tokens', name: t => t.tokz.part, empty: t => t.tokz.wholeText },
  tokSplitAnswer: { tab: 'tokens', name: t => `${t.tokz.splitTitle} · ${t.tokz.answer}`, empty: t => t.tokz.noAnswer },
  sampCols: { tab: 'sample', name: t => t.chg.sampCols, value: (_, v: ExpOptions['sampCols']) => v.map(c => `T ${c.temperature} · k ${c.topK} · p ${c.topP} · ×${c.repetitionPenalty}`).join(' | ') },
  sampRuns: { tab: 'sample', name: t => t.samp.runs },
  sampLen: { tab: 'sample', name: t => t.samp.length },
  distK: { tab: 'distill', name: t => t.dist.k },
  distT: { tab: 'distill', name: t => t.dist.temp },
  distLr: { tab: 'distill', name: t => t.dist.lr },
  distInit: { tab: 'distill', name: t => t.dist.init },
}

const GEN: [keyof GenSettings, (t: Dict) => string][] = [
  ['maxNewTokens', t => t.home.newTokens], ['temperature', t => t.home.temperature], ['topK', t => t.home.topK],
  ['topP', t => t.home.topP], ['repetitionPenalty', t => t.home.repPenalty], ['seed', t => t.home.seed],
]

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** A value as text: on / off, a number, or quoted text with its line breaks as ↵ (spaces matter in prompts). */
function show(t: Dict, v: unknown, empty?: (t: Dict) => string): string {
  if (typeof v === 'boolean') return v ? t.chg.on : t.chg.off
  if (typeof v !== 'string') return String(v)
  return v === '' ? (empty ?? (d => d.home.empty))(t) : `“${v.replace(/\r?\n/g, ' ↵ ')}”`
}

function where(t: Dict, layer: EditScope, heads?: readonly number[]): string {
  const w = layer === 'all' ? t.fx.scopeAll : Array.isArray(layer) ? t.fx.scopeBlocks(listText(layer)) : layer >= 0 ? `${t.dbg.block} ${layer}` : ''
  return heads ? `${w} · ${t.fx.scopeHeads(listText(heads))}` : w
}

/** Every condition that differs from the model's defaults, those that affect every run first. */
export function listChanges(t: Dict, c: Conditions): Change[] {
  const out: Change[] = []
  for (const [k, name] of GEN) {
    if (c.settings[k] !== c.model.defaults[k]) out.push({ id: k, scope: 'runs', name: name(t), def: String(c.model.defaults[k]), cur: String(c.settings[k]) })
  }
  if (c.model.chat) {
    const def = defaultChat(c.model)
    const mode = (m: ChatState['mode']) => (m === 'chat' ? t.home.modeChat : t.home.modeRaw)
    if (c.chat.mode !== def.mode) out.push({ id: 'mode', scope: 'runs', name: t.home.promptFormat, def: mode(def.mode), cur: mode(c.chat.mode) })
    if (c.chat.system !== def.system) out.push({ id: 'system', scope: 'runs', name: t.chg.system, def: t.chg.chars(def.system.length), cur: t.chg.systemCur(c.chat.system.length), text: c.chat.system || t.home.empty })
  }
  const part = (id: string, name: string, s: number) => out.push({ id, scope: 'runs', name, def: scaleText(1), cur: scaleText(s) })
  for (let l = 0; l < c.config.nLayer; l++) {
    for (const h of c.ablation.headsIn(l)) part(`head.${l}.${h}`, `${t.dbg.block} ${l} · ${t.chg.head} ${h}`, c.ablation.headScale(l, h))
    if (c.ablation.attn(l)) part(`attn.${l}`, `${t.dbg.block} ${l} · ${t.chg.attn}`, c.ablation.attnScale(l))
    if (c.ablation.mlp(l)) part(`mlp.${l}`, `${t.dbg.block} ${l} · MLP`, c.ablation.mlpScale(l))
  }
  // a switched-off entry of a list changes nothing, so it is not counted
  const formula = (id: string, scope: ChangeScope, prefix: string, e: EditEntry) => {
    const spec = editSpec(e.kind, c.config.arch, c.config)
    const w = where(t, e.layer, e.heads)
    const text = (x: string) => (spec ? `${spec.lhs} ${x}${spec.rhs ? ' ' + spec.rhs : ''}` : x)
    out.push({ id, scope, name: `${prefix} › ${w ? w + ' · ' : ''}${opInfo(e.kind, c.config.arch).title}`, def: spec ? text(spec.def) : '', cur: text(e.expr) })
  }
  for (const e of c.formulas) if (e.on) formula(`formula.${e.id}`, 'debugger', t.app.pages.debugger, e)

  const def = defaultOpts(c.model.id, c.config.nLayer)
  const tabName = (tab: ExpTab | null) => (tab ? t.exp.tabs[tab] : t.app.pages.experiment)
  for (const k of Object.keys(OPTS) as OptKey[]) {
    if (same(c.opts[k], def[k])) continue
    const o = OPTS[k]
    const text = (v: unknown) => (o.value ? o.value(t, v as never) : show(t, v, o.empty))
    out.push({ id: k, scope: 'experiment', name: `${tabName(o.tab)} › ${o.name(t)}`, def: text(def[k]), cur: text(c.opts[k]) })
  }
  for (const e of c.opts.wiEntries) if (e.on) formula(`whatif.${e.id}`, 'experiment', t.exp.tabs.whatif, e)
  const direction = (id: string, tab: ExpTab, d: DirHandoff | null, none: string) => {
    if (d) out.push({ id, scope: 'experiment', name: `${t.exp.tabs[tab]} › ${t.steer.fromDir}`, def: none, cur: `${d.label} · ${t.dbg.block} ${d.layer}` })
  }
  direction('steerDir', 'steer', c.steerDir, 'A − B')
  direction('trajDir', 'traj', c.trajDir, t.study.attr.none)
  return out
}
