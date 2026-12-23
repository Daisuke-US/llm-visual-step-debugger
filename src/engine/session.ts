// Debugger session: drives the generator one op at a time, keeps the history of the current token
// so the user can step back, and handles breakpoints, step over/out and continue.

import { startTicker, yieldToUi, type Ticker } from './timing'
import { GPT2, LanguageModel, mulberry32, softmaxInPlace, stepsPerToken, ARCHS, type ArchInfo, type OpKind, type Rng, type SampleInfo, type SampleSettings, type Step, type Steer, type Patch } from './model'
import { Llama } from './llama'
import type { Weights } from './weights'
import { eot, stopIds, decodeToken, decode, isSpecial } from './tokenizer'
import { rolesWithAnswer, type TokenRole } from './chat'
import { log, heapMB } from '../log'
import { Ablation } from './ablation'
import { FormulaValueError, type FormulaEdit } from './formulaOps'
import { createGpuRun, gpuSupports, gpuWeightsFor } from './gpu/runtime'
import type { GpuRun } from './gpu/run'
import { deviceStore, type DeviceChoice } from './gpu/device'

export interface GenSettings extends SampleSettings {
  repetitionPenalty: number
  maxNewTokens: number
  seed: number
}

export interface TokenRecord {
  id: number
  tokenIndex: number
  sample: SampleInfo
}

/** breakpoint key: `${layer}:${kind}`; layer -1 = outside blocks, '*' = any layer; kind '*' = whole block */
export type BpKey = string
export const bpKey = (layer: number | '*', kind: OpKind | '*') => `${layer}:${kind}`

/**
 * The unmodified model's answer to the same prompt, for comparing a run with parts switched off:
 * the tokens it generated and, for each, its full probability distribution at temperature 1.
 */
export interface Baseline {
  ids: number[]
  probs: Float32Array[]
}

export class Session {
  readonly model: LanguageModel
  readonly eot: number
  /** tokens that end generation (<|im_end|> for chat models) */
  readonly stopIds: number[]
  readonly prompt: number[]
  /** role of each prompt token when the prompt was built with a chat template (null: plain text) */
  readonly promptRoles: TokenRole[] | null
  readonly settings: GenSettings
  readonly perToken: number
  /** parts switched off or scaled for this run */
  readonly ablation: Ablation
  /** steering for this run (Experiment page), or null */
  readonly steer: Steer | null
  /** activation patching for this run (Experiment page), or null */
  readonly patch: Patch | null
  /** the unmodified model's run on the same prompt, when this run was started from the Experiment page */
  readonly baseline: Baseline | null
  /** edited formulas of this run (Debugger; at most MAX_EDITS, none overlapping), [] for none */
  readonly edits: readonly FormulaEdit[]
  /**
   * With an edit: the unedited model, run in lockstep on the same tokens (the edited run's), so every step can be
   * compared with the original formula's value. shadowSteps[i] matches steps[i].
   */
  private shadow: LanguageModel | null = null
  private shadowRng: Rng | null = null
  private shadowGen: Generator<Step, number> | null = null
  shadowSteps: Step[] = []
  /** With an edit: the unedited model's own text from the same prompt (computed in the background), or null while it runs */
  originalText: { ids: number[]; done: boolean } | null = null
  private originalCancel = false
  private rng: Rng
  private gen: Generator<Step, number> | null = null
  steps: Step[] = []
  cursor = -1
  generated: TokenRecord[] = []
  /** compute time of each finished forward pass in ms (sum of its ops, without time spent paused) */
  tokenMs: number[] = []
  finished = false
  finishReason = ''
  running = false
  error = ''
  breakpoints = new Set<BpKey>()
  private stopRequested = false
  /** auto step: presses Step into every `autoMs` ms until turned off, a breakpoint, or the end of the run */
  autoStep = false
  autoMs = 1000
  /** steps taken since auto step was turned on */
  autoCount = 0
  private autoTimer: Ticker | null = null
  private tokenStart = 0
  /** this run computes on the GPU (the user picked GPU and the model supports it), until a GPU error */
  usingGpu: boolean
  /** the user picked GPU, but this run computes on the CPU because a formula is edited */
  readonly cpuForEdit: boolean
  /** why the GPU stopped being used in this run ('' if it did not) */
  gpuError = ''
  private gpuRun: GpuRun | null = null
  private listeners = new Set<() => void>()
  version = 0

  constructor(weights: Weights, prompt: number[], settings: GenSettings, breakpoints?: Set<BpKey>, promptRoles?: TokenRole[] | null,
    opts?: { ablation?: Ablation; steer?: Steer | null; patch?: Patch | null; baseline?: Baseline | null; device?: DeviceChoice; edits?: readonly FormulaEdit[] }) {
    this.ablation = opts?.ablation ?? Ablation.none
    this.steer = opts?.steer ?? null
    this.patch = opts?.patch ?? null
    this.baseline = opts?.baseline ?? null
    this.edits = opts?.edits ?? []
    this.model = createModel(weights, this.ablation, this.steer)
    this.model.patch = this.patch
    this.model.edits = this.edits
    const gpuWanted = opts?.device === 'gpu' && gpuSupports(weights) && !this.patch // patching runs on the CPU
    // an edited formula exists only in the CPU code: such a run (and its unedited twin) computes on the CPU
    this.cpuForEdit = gpuWanted && this.edits.length > 0
    this.usingGpu = gpuWanted && !this.edits.length
    if (this.edits.length) {
      this.shadow = createModel(weights, this.ablation, this.steer)
      this.shadow.patch = this.patch
      this.shadowRng = mulberry32(settings.seed)
    }
    this.eot = eot()
    this.stopIds = stopIds()
    this.prompt = prompt.length ? prompt : [this.eot]
    this.promptRoles = prompt.length && promptRoles && promptRoles.length === prompt.length ? promptRoles : null
    this.settings = settings
    this.rng = mulberry32(settings.seed)
    this.perToken = stepsPerToken(weights.config.nLayer, this.model.arch)
    if (breakpoints) this.breakpoints = new Set(breakpoints)
    log.info('session', this.edits.length ? `New run (Modified: ${this.edits.length} formula${this.edits.length > 1 ? 's' : ''} edited)` : 'New run', { device: this.usingGpu ? 'GPU (WebGPU)' : this.cpuForEdit ? 'CPU (formula edited)' : 'CPU', promptTokens: this.prompt.length, prompt: this.prompt.map(decodeToken).join(''), settings, breakpoints: [...this.breakpoints], ablation: this.ablation.empty ? undefined : this.ablation.summary(50), steer: this.steer ? { layer: this.steer.layer, scale: this.steer.scale } : undefined, patch: this.patch?.site, edits: this.edits.length ? this.edits.map(e => ({ op: e.kind, layer: e.layer, formula: e.expr })) : undefined })
    if (this.edits.length) void this.runOriginal(weights)
  }

  /** The unedited model's own text from the same prompt and seed, computed in slices so the page stays responsive. */
  private async runOriginal(weights: Weights) {
    this.originalText = { ids: [], done: false }
    const m = createModel(weights, this.ablation, this.steer)
    const rng = mulberry32(this.settings.seed)
    const ids = this.originalText.ids
    let t = performance.now()
    try {
      while (ids.length < this.settings.maxNewTokens) {
        const feed = ids.length === 0 ? this.prompt : [ids[ids.length - 1]]
        if (m.T + feed.length > m.cfg.nCtx) break
        const gen = m.forward(feed, ids.length, this.settings, rng)
        let r = gen.next()
        while (!r.done) {
          if (performance.now() - t > 25) {
            await new Promise(res => setTimeout(res, 0))
            if (this.originalCancel) return
            t = performance.now()
          }
          r = gen.next()
        }
        ids.push(r.value)
        this.notify()
        if (this.stopIds.includes(r.value)) break
      }
    } catch (e) {
      log.error('session', 'Original model run failed', e)
    }
    this.originalText.done = true
    this.notify()
  }

  /** The original formula's version of steps[i] (same op, same tokens), when the run has an edit. */
  shadowAt(i: number): Step | undefined { return this.shadowSteps[i] }

  // ----- subscription (React useSyncExternalStore) -----
  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn) } }
  getVersion = () => this.version
  notify() { this.version++; for (const l of this.listeners) l() }

  get current(): Step | undefined { return this.steps[this.cursor] }
  get tokens(): number[] { return [...this.prompt, ...this.generated.map(g => g.id)] }
  /** role of every token (prompt + generated) in a chat run, or null for a plain-text run */
  get roles(): TokenRole[] | null { return this.promptRoles ? rolesWithAnswer(this.promptRoles, this.generated.map(g => g.id)) : null }
  /** the generated text without special tokens (the model's answer in a chat run) */
  get answerText(): string { return decode(this.generated.map(g => g.id).filter(id => !isSpecial(id))) }
  /**
   * The unmodified model's probability distribution for generated token `ti`, while this run's text still matches the
   * baseline's (after the texts differ, the two models read different contexts and are not compared).
   */
  baselineAt(ti: number): Float32Array | null {
    if (this.edits.length) return this.shadowProbs(ti)
    const b = this.baseline
    if (!b || ti >= b.probs.length) return null
    for (let i = 0; i < ti; i++) if (this.generated[i]?.id !== b.ids[i]) return null
    return b.probs[ti]
  }

  private shadowProbCache = new Map<number, Float32Array>()
  /** With an edit: the original formula's distribution (temperature 1) for generated token `ti`, on the same text. */
  private shadowProbs(ti: number): Float32Array | null {
    const hit = this.shadowProbCache.get(ti)
    if (hit) return hit
    const z = this.shadowLogits.get(ti)
    if (!z) return null
    const p = new Float32Array(z)
    softmaxInPlace(p)
    this.shadowProbCache.set(ti, p)
    return p
  }
  /** the original formula's logits of every finished token (to compare probabilities after the pass) */
  private shadowLogits = new Map<number, Float32Array>()

  /** token index currently being produced */
  get tokenIndex(): number { return this.current?.tokenIndex ?? this.generated.length }

  // ----- core -----
  /** Tokens the next forward pass reads, or null when no pass can start (token limit or context limit). */
  private nextFeed(): number[] | null {
    if (this.generated.length >= this.settings.maxNewTokens) return null
    const feed = this.generated.length === 0 ? this.prompt : [this.generated[this.generated.length - 1].id]
    return this.model.T + feed.length > this.model.cfg.nCtx ? null : feed
  }

  /** The next step starts a forward pass that has to be computed on the GPU first. */
  private needsGpuPass(): boolean {
    return this.usingGpu && !this.gen && !this.finished && this.cursor >= this.steps.length - 1 && this.nextFeed() !== null
  }

  /**
   * Computes the next forward pass on the GPU and leaves its results for the model's forward(), which then yields
   * the ops one by one as usual. On a GPU error the run goes on with the CPU.
   */
  private async gpuPass() {
    const feed = this.nextFeed()
    if (!feed) return
    const m = this.model
    try {
      if (!this.gpuRun) this.gpuRun = createGpuRun(await gpuWeightsFor(this.model.w))
      m.gpuPass = await this.gpuRun.pass(m.embedRows(feed), m.T, feed.length, this.ablation, this.steer)
      log.debug('gpu', `Token #${this.generated.length + 1}: GPU pass ${m.gpuPass.ms.toFixed(1)} ms`, { newTokens: feed.length })
    } catch (e) {
      m.gpuPass = null
      this.usingGpu = false
      this.gpuError = e instanceof Error ? e.message : String(e)
      this.gpuRun?.dispose()
      this.gpuRun = null
      log.error('gpu', 'GPU pass failed: this run goes on with the CPU', e)
      deviceStore.reportRunError(this.gpuError)
    }
  }

  /** Move one op forward: replay history if we stepped back, otherwise compute. */
  private pull(): Step | null {
    if (this.cursor < this.steps.length - 1) { this.cursor++; return this.steps[this.cursor] }
    if (this.finished) return null
    if (!this.gen) {
      if (this.generated.length >= this.settings.maxNewTokens) { this.finish(`Reached the ${this.settings.maxNewTokens}-token limit (raise "Max output tokens" on Home for more)`); return null }
      const feed = this.generated.length === 0 ? this.prompt : [this.generated[this.generated.length - 1].id]
      if (this.model.T + feed.length > this.model.cfg.nCtx) { this.finish('Context limit reached'); return null }
      log.debug('session', `Token #${this.generated.length + 1}: forward pass started`, { newTokens: feed.length, contextTokens: this.model.T + feed.length })
      this.tokenStart = performance.now()
      this.gen = this.model.forward(feed, this.generated.length, this.settings, this.rng)
      this.steps = []
      this.cursor = -1
      if (this.shadow) {
        this.shadowGen = this.shadow.forward(feed, this.generated.length, this.settings, this.shadowRng!)
        this.shadowSteps = []
      }
    }
    let r: IteratorResult<Step, number>
    const t0 = performance.now()
    try { r = this.gen.next() } catch (e) {
      this.error = String(e)
      if (e instanceof FormulaValueError) { log.warn('session', e.message); this.finish(e.message); return null }
      log.error('session', 'Forward pass failed', e); this.finish('Error'); return null
    }
    if (!r.done && this.shadowGen) {
      try {
        const sr = this.shadowGen.next()
        if (!sr.done) {
          this.shadowSteps.push(sr.value)
          if (sr.value.kind === 'logits') this.shadowLogits.set(sr.value.tokenIndex, sr.value.data)
          if (sr.value.kind === 'sample') { this.shadowGen.next(); this.shadowGen = null }
        }
      } catch (e) { log.error('session', 'Original model step failed', e); this.shadowGen = null }
    }
    if (!r.done) {
      r.value.ms = performance.now() - t0
      // the GPU computed the whole pass before the first op; count its time there so token times add up
      if (r.value.gpu && r.value.index === 0) r.value.ms += r.value.gpu.passMs
      log.debug('op', `#${r.value.tokenIndex + 1}.${r.value.index + 1} ${r.value.layer >= 0 ? `h.${r.value.layer}.` : ''}${r.value.kind}`, { shape: r.value.shape, ms: +r.value.ms.toFixed(2) })
    }
    if (r.done) { this.gen = null; return this.pull() }
    const s = r.value
    this.steps.push(s)
    this.cursor = this.steps.length - 1
    if (s.kind === 'sample' && s.sample?.chosen !== undefined) {
      this.generated.push({ id: s.sample.chosen, tokenIndex: s.tokenIndex, sample: s.sample })
      this.tokenMs.push(this.steps.reduce((a, st) => a + st.ms, 0))
      const i = s.sample.ids.indexOf(s.sample.chosen)
      log.info('token', `#${s.tokenIndex + 1} ${JSON.stringify(decodeToken(s.sample.chosen))}`, {
        id: s.sample.chosen, p: +(s.sample.probs[i] ?? 0).toFixed(4), rank: i + 1, draw: s.sample.draw !== undefined ? +s.sample.draw.toFixed(4) : undefined,
        kept: s.sample.kept, top3: s.sample.ids.slice(0, 3).map(decodeToken), ms: Math.round(performance.now() - this.tokenStart), heapMB: heapMB()?.usedMB,
      })
      this.gen.next() // finish the generator
      this.gen = null
      if (this.stopIds.includes(s.sample.chosen)) {
        const t = decodeToken(s.sample.chosen)
        this.finish(t === '<|im_end|>' ? 'End of turn: the model wrote <|im_end|>' : `End-of-text token ${t}`)
      }
    }
    return s
  }

  private finish(reason: string) {
    this.finished = true
    this.finishReason = reason
    const text = this.generated.map(g => decodeToken(g.id)).join('')
    if (reason === 'Error') log.error('session', `Run stopped: ${this.error}`)
    else log.info('session', `Run finished: ${reason}`, { generated: this.generated.length, text })
  }

  private hitsBreakpoint(s: Step): boolean {
    if (!this.breakpoints.size) return false
    return this.breakpoints.has(bpKey(s.layer, s.kind)) || this.breakpoints.has(bpKey('*', s.kind)) ||
      (s.layer >= 0 && this.breakpoints.has(bpKey(s.layer, '*')) && s.kind === this.model.arch.layerOps[0])
  }

  /** Run until `stop(step)` is true, a breakpoint is hit (if enabled), or generation ends. */
  private async run(stop: (s: Step) => boolean, useBreakpoints: boolean) {
    if (this.running) return
    this.running = true
    this.stopRequested = false
    this.notify()
    let slice = performance.now()
    const t0 = slice
    let n = 0, why = 'end of run'
    for (;;) {
      if (this.needsGpuPass()) await this.gpuPass()
      const s = this.pull()
      if (!s) break
      n++
      if (stop(s)) { why = 'target reached'; break }
      if (useBreakpoints && this.hitsBreakpoint(s)) { why = 'breakpoint'; log.info('session', `Breakpoint hit at ${s.layer >= 0 ? `block ${s.layer} ` : ''}${s.kind} (token #${s.tokenIndex + 1})`); break }
      if (this.stopRequested) { why = 'paused by user'; break }
      if (performance.now() - slice > 40) {
        this.notify()
        await yieldToUi()
        slice = performance.now()
      }
    }
    this.running = false
    log.debug('session', `Run stopped: ${why}`, { ops: n, ms: Math.round(performance.now() - t0) })
    this.notify()
  }

  /** Logs a command. Any command the user gives (other than turning auto step on) ends auto step. */
  private cmd(name: string) {
    if (this.autoStep) this.stopAuto(`stopped by ${name}`)
    log.debug('command', name, { at: this.current ? `#${this.current.tokenIndex + 1}.${this.current.index + 1}` : 'start' })
  }

  stepInto() {
    if (this.running) return
    this.cmd('step into')
    if (this.needsGpuPass()) return this.run(() => true, false)
    this.pull()
    this.notify()
  }

  /** true when stepping forward has nothing left to show */
  get atEnd(): boolean { return this.finished && this.cursor >= this.steps.length - 1 }

  /** Turn auto step on: one Step into every `autoMs` ms. */
  startAuto() {
    if (this.autoStep || this.atEnd) return
    if (this.running) this.pause()
    this.autoStep = true
    this.autoCount = 0
    log.info('session', `Auto step on: Step into every ${this.autoMs / 1000}s`)
    this.autoTimer = startTicker(() => this.autoTick(), this.autoMs)
    this.notify()
  }

  stopAuto(why = 'turned off') {
    if (!this.autoStep) return
    this.autoStep = false
    this.autoTimer?.stop()
    this.autoTimer = null
    log.info('session', `Auto step off (${why}) after ${this.autoCount} step(s)`)
    this.notify()
  }

  toggleAuto() { if (this.autoStep) this.stopAuto(); else this.startAuto() }

  /** One timer tick of auto step: the same as pressing Step into. */
  autoTick() {
    if (!this.autoStep || this.running) return
    if (this.needsGpuPass()) { this.run(() => true, false).then(() => this.afterAutoStep(this.current ?? null)); return }
    this.afterAutoStep(this.pull())
  }

  private afterAutoStep(s: Step | null) {
    if (!this.autoStep) return
    if (s) this.autoCount++
    if (!s || this.atEnd) this.stopAuto('end of run')
    else if (this.hitsBreakpoint(s)) {
      log.info('session', `Breakpoint hit at ${s.layer >= 0 ? `block ${s.layer} ` : ''}${s.kind} (token #${s.tokenIndex + 1})`)
      this.stopAuto('breakpoint')
    }
    this.notify()
  }

  back() {
    this.cmd('back')
    if (this.running || this.cursor <= 0) return
    this.cursor--
    this.notify()
  }

  canBack() { return !this.running && this.cursor > 0 }

  /** Inside a block: run to the first op after the block. Elsewhere: one op. */
  stepOver() {
    this.cmd('step over')
    const c = this.current
    if (!c || c.layer < 0) return this.run(() => true, false)
    const { layer, tokenIndex } = c
    return this.run(s => s.layer !== layer || s.tokenIndex !== tokenIndex, true)
  }

  /** Run until the token is sampled. */
  stepOut() {
    this.cmd('step out')
    const c = this.current
    const ti = c && c.kind === 'sample' ? c.tokenIndex + 1 : this.tokenIndex
    return this.run(s => s.kind === 'sample' && s.tokenIndex >= ti, true)
  }

  /** Finish this token and stop at the first op of the next one. */
  nextToken() {
    this.cmd('next token')
    const ti = this.tokenIndex
    return this.run(s => s.tokenIndex > ti, true)
  }

  continue() { this.cmd('continue'); return this.run(() => false, true) }
  runToEnd() { this.cmd('run to end'); return this.run(() => false, false) }
  pause() { this.cmd('pause'); this.stopRequested = true }

  /** Called when this run is replaced by a new one, so its timer does not keep stepping. */
  dispose() {
    this.stopAuto('run replaced')
    this.stopRequested = true
    this.originalCancel = true
    this.gpuRun?.dispose()
    this.gpuRun = null
  }

  /** Jump to op index within the current token (forward computes as needed). */
  goTo(index: number) {
    if (this.running) return
    this.cmd(`go to op ${index + 1}`)
    if (index <= this.steps.length - 1) { this.cursor = index; this.notify(); return }
    const ti = this.tokenIndex
    return this.run(s => s.tokenIndex !== ti || s.index >= index, false)
  }

  /** Run to a given op (layer, kind) in the current token. */
  runTo(layer: number, kind: OpKind) {
    const target = opIndex(this.model.cfg.nLayer, layer, kind, this.model.arch)
    return this.goTo(target)
  }

  toggleBreakpoint(key: BpKey) {
    if (this.breakpoints.has(key)) this.breakpoints.delete(key)
    else this.breakpoints.add(key)
    log.info('session', `Breakpoint ${this.breakpoints.has(key) ? 'set' : 'removed'}: ${key}`)
    this.notify()
  }
}

/** The model class for the architecture of these weights. */
export function createModel(weights: Weights, ablation: Ablation = Ablation.none, steer: Steer | null = null): LanguageModel {
  const m = weights.config.arch === 'llama' ? new Llama(weights) : new GPT2(weights)
  m.ablation = ablation
  m.steer = steer
  return m
}

/** Position of an op within one token's steps. */
export function opIndex(nLayer: number, layer: number, kind: OpKind, arch: ArchInfo = ARCHS.gpt2): number {
  const ops = arch.layerOps
  if (kind === 'embed') return 0
  if (layer >= 0) return 1 + layer * ops.length + ops.indexOf(kind)
  return 1 + nLayer * ops.length + arch.finalOps.indexOf(kind)
}

export function opAt(nLayer: number, index: number, arch: ArchInfo = ARCHS.gpt2): { layer: number; kind: OpKind } {
  const ops = arch.layerOps
  if (index === 0) return { layer: -1, kind: 'embed' }
  const i = index - 1
  if (i < nLayer * ops.length) return { layer: Math.floor(i / ops.length), kind: ops[i % ops.length] }
  return { layer: -1, kind: arch.finalOps[i - nLayer * ops.length] }
}
