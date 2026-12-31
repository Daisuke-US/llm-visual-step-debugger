// "What if" comparison (Experiment page): the original model against the same model with edited formulas.
//
// 1. Free generation: both models generate from the same prompt with the same settings and seed; the first
//    generated token where the texts differ is recorded.
// 2. Same token sequence: both models read the prompt plus one reference text (the original model's text, or the
//    edited one) in one pass each. At every position we compare the two next-token distributions at temperature 1:
//    KL(original ‖ edited) in nats, the entropy of each, the probability and rank of the reference token, the top token.
// 3. Inside the model, on the same pass: for every op recorded, per position (and per head for attention), the
//    cosine similarity, the L2 norms, the L2 norm of the difference, and mean / standard deviation / min / max of
//    each side. Masked attention cells are left out.
//
// The edited model is the same weights with LanguageModel.edits set; it always runs on the CPU (as every
// Experiment run does). A formula that gives NaN or ±∞ stops its run: the result says where.
//
// A sweep runs the same comparison for a list of values of the number c in one edit's formula.

import { mulberry32, softmaxInPlace, topIndices, unembed, type OpKind, type Step } from './model'
import { createModel, type GenSettings } from './session'
import { Ablation } from './ablation'
import { keepDists, drive, firstDifference, kl, rankOf, Cancelled, type Control, type PosScore, type RunOut, type TopEntry } from './compare'
import { editFor, FormulaValueError, makeEdit, type EditEntry, type EditScope, type FormulaEdit } from './formulaOps'
import { parseFormula } from './formula'
import { decodeToken, stopIds } from './tokenizer'
import type { Weights } from './weights'

/** KL floor: the edited probability is raised to this value so a token it rules out does not give infinity. */
export const KL_FLOOR = 1e-12
/** Version of the analysis export (JSON and its CSV tables). */
export const SCHEMA_VERSION = 1

/** Which text both models read for the same-sequence comparison. */
export type Reference = 'original' | 'edited'
/** Which ops are measured inside the model: the residual stream and attention (default), or every op. */
export type InsideSet = 'resid' | 'all'

/** Ops measured by default: the two residual adds of each block, and attention scores and weights per head. */
export const RESID_OPS: OpKind[] = ['resid1', 'resid2', 'scores', 'softmax']
/** Ops never measured inside (one row for the last position only, or not numbers of the model). */
const NEVER: OpKind[] = ['logits', 'probs', 'sample']
const ATTN: OpKind[] = ['scores', 'softmax']

export interface WhatIfSettings {
  prompt: number[]
  settings: GenSettings
  /** the edits of the edited model, as list entries (switched-on ones are used) */
  entries: EditEntry[]
  reference: Reference
  inside: InsideSet
}

/** One position of the same-sequence comparison (a PosScore: target = the reference token). */
export interface WhatIfScore extends PosScore {
  /** entropy of each distribution, nats */
  entBase: number
  entAbl: number
}

/** One row of the comparison inside the model: one op, one block, one position (and one head for attention). */
export interface InsideRow {
  kind: OpKind
  /** block, -1 outside the blocks */
  layer: number
  /** query head for scores and softmax, -1 for row ops */
  head: number
  pos: number
  /** values compared (masked attention cells left out) */
  n: number
  /** null when either vector is all zeros */
  cos: number | null
  l2Orig: number
  l2Edit: number
  l2Delta: number
  maxAbsDelta: number
  meanOrig: number
  meanEdit: number
  stdOrig: number
  stdEdit: number
  minOrig: number
  minEdit: number
  maxOrig: number
  maxEdit: number
}

export interface WhatIfResult {
  prompt: number[]
  settings: GenSettings
  /** the edits used (op, scope, formula) */
  edits: { kind: OpKind; layer: EditScope; heads?: number[]; expr: string }[]
  reference: Reference
  inside: InsideSet
  base: RunOut
  /** the edited model's free text; null when its formula stopped the run (see error) */
  edit: RunOut | null
  /** where the edited formula gave NaN or ±∞, if it did */
  error: { kind: OpKind; layer: number; phase: 'generate' | 'read' } | null
  /** first generated token (0-based) where the two free texts differ, -1 when they are the same */
  firstDiff: number
  /** the reference text both models read (token ids) */
  refIds: number[]
  scores: WhatIfScore[]
  insideRows: InsideRow[]
  ms: number
}

/** Entropy of a distribution in nats. */
export function entropy(p: Float32Array): number {
  let s = 0
  for (let i = 0; i < p.length; i++) if (p[i] > 0) s -= p[i] * Math.log(p[i])
  return s
}

/** The compiled edits of the switched-on entries; throws when one no longer compiles. */
export function editsOf(weights: Weights, entries: readonly EditEntry[]): FormulaEdit[] {
  const out: FormulaEdit[] = []
  for (const e of entries) {
    if (!e.on) continue
    const r = makeEdit(e.kind, e.layer, e.expr, weights.config.arch, weights.config, e.heads)
    if (!r.ok) throw new Error(`The formula “${e.expr}” cannot be used`)
    out.push(r.edit)
  }
  return out
}

/** Generate like compare.generate, with edited formulas. */
async function generateWith(weights: Weights, prompt: number[], settings: GenSettings, edits: FormulaEdit[], ctl: Control, phase: string): Promise<RunOut> {
  const t0 = performance.now()
  const model = createModel(weights, Ablation.none)
  model.edits = edits
  const rng = mulberry32(settings.seed)
  const stops = stopIds()
  const ids: number[] = [], probs: Float32Array[] = []
  let finishReason = `Reached the ${settings.maxNewTokens}-token limit`
  while (ids.length < settings.maxNewTokens) {
    const feed = ids.length === 0 ? prompt : [ids[ids.length - 1]]
    if (model.T + feed.length > model.cfg.nCtx) { finishReason = 'Context limit reached'; break }
    ctl.onProgress?.(phase, ids.length, settings.maxNewTokens)
    const id = await drive(model.forward(feed, ids.length, settings, rng), ctl)
    const p = Float32Array.from(model.lastLogits!)
    softmaxInPlace(p)
    ids.push(id)
    probs.push(p)
    if (stops.includes(id)) { finishReason = `Stop token ${decodeToken(id)}`; break }
  }
  return { ids, probs, finishReason, ms: performance.now() - t0 }
}

/** What one pass over the reference recorded: the next-token distribution at each reference position, and op tensors. */
interface ReadOut {
  probs: Float32Array[]
  steps: Map<string, { shape: number[]; data: Float32Array }>
}

const stepKey = (kind: OpKind, layer: number) => `${layer}:${kind}`

/**
 * Read prompt + text (all but its last token) in one pass with `edits`, recording the tensors of the ops in `ops`
 * (null = none), and return for each token of text the model's distribution over that position (temperature 1). The
 * final normalisation and the logits use the edited formulas too.
 */
export async function readWith(weights: Weights, prompt: number[], text: number[], edits: FormulaEdit[], ops: ((k: OpKind) => boolean) | null, ctl: Control): Promise<ReadOut> {
  const model = createModel(weights, Ablation.none)
  model.edits = edits
  const all = [...prompt, ...text.slice(0, -1)]
  if (all.length > model.cfg.nCtx) throw new Error(`Context limit (${model.cfg.nCtx} tokens) reached`)
  const steps = new Map<string, { shape: number[]; data: Float32Array }>()
  let lnf: Float32Array | null = null
  const gen = model.forward(all, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0))
  let t = performance.now()
  for (;;) {
    const r = gen.next()
    if (r.done) break
    const s: Step = r.value
    if (s.kind === 'ln_f') lnf = s.data.slice()
    if (ops && ops(s.kind) && !NEVER.includes(s.kind)) steps.set(stepKey(s.kind, s.layer), { shape: s.shape.slice(), data: s.data.slice() })
    if (performance.now() - t > 30) {
      await new Promise(res => setTimeout(res, 0))
      if (ctl.cancelled) throw new Cancelled()
      t = performance.now()
    }
  }
  const { nEmbd: d, nVocab } = model.cfg
  const zFn = editFor(edits, 'logits', -1)?.fn ?? null
  const v = new Float64Array(4)
  const probs: Float32Array[] = []
  for (let i = 0; i < text.length; i++) {
    const p = new Float32Array(nVocab)
    unembed(lnf!.subarray((prompt.length - 1 + i) * d, (prompt.length + i) * d), model.outputMatrix(), nVocab, d, p)
    if (zFn) for (let k = 0; k < nVocab; k++) {
      v[0] = p[k]
      const z = zFn(v)
      if (!Number.isFinite(z)) throw new FormulaValueError('logits', -1)
      p[k] = z
    }
    softmaxInPlace(p)
    probs.push(p)
  }
  return { probs, steps }
}

/** Top k of p, each with its probability and rank in `other`. */
const top = (p: Float32Array, other: Float32Array, k = 5): TopEntry[] =>
  topIndices(p, k).map(id => ({ id, p: p[id], otherP: other[id], otherRank: rankOf(other, id) }))

/** The same-sequence comparison at each reference position. */
export function scoreReads(refIds: number[], orig: Float32Array[], edit: Float32Array[]): WhatIfScore[] {
  return refIds.map((target, i) => {
    const pb = orig[i], pa = edit[i]
    return {
      target, pBase: pb[target], pAbl: pa[target], kl: kl(pb, pa), rankBase: rankOf(pb, target), rankAbl: rankOf(pa, target),
      baseTop: top(pb, pa), ablTop: top(pa, pb), entBase: entropy(pb), entAbl: entropy(pa),
    }
  })
}

/** Statistics of two vectors read with `get(i)` for i < n (both finite at every i). */
function compareVectors(n: number, a: (i: number) => number, b: (i: number) => number): Omit<InsideRow, 'kind' | 'layer' | 'head' | 'pos'> {
  let so = 0, se = 0, qo = 0, qe = 0, dot = 0, dd = 0, mx = 0
  let minO = Infinity, minE = Infinity, maxO = -Infinity, maxE = -Infinity
  for (let i = 0; i < n; i++) {
    const x = a(i), y = b(i)
    so += x; se += y; qo += x * x; qe += y * y; dot += x * y
    const d = y - x
    dd += d * d
    if (Math.abs(d) > mx) mx = Math.abs(d)
    if (x < minO) minO = x
    if (x > maxO) maxO = x
    if (y < minE) minE = y
    if (y > maxE) maxE = y
  }
  const mo = n ? so / n : 0, me = n ? se / n : 0
  return {
    n, cos: qo > 0 && qe > 0 ? dot / Math.sqrt(qo * qe) : null,
    l2Orig: Math.sqrt(qo), l2Edit: Math.sqrt(qe), l2Delta: Math.sqrt(dd), maxAbsDelta: mx,
    meanOrig: mo, meanEdit: me,
    // population standard deviation
    stdOrig: n ? Math.sqrt(Math.max(0, qo / n - mo * mo)) : 0, stdEdit: n ? Math.sqrt(Math.max(0, qe / n - me * me)) : 0,
    minOrig: n ? minO : 0, minEdit: n ? minE : 0, maxOrig: n ? maxO : 0, maxEdit: n ? maxE : 0,
  }
}

/** The comparison inside the model, from the tensors two passes recorded (same ops, same shapes). */
export function compareInside(orig: ReadOut['steps'], edit: ReadOut['steps']): InsideRow[] {
  const rows: InsideRow[] = []
  for (const [key, o] of orig) {
    const e = edit.get(key)
    if (!e || e.data.length !== o.data.length) continue
    const i = key.indexOf(':')
    const layer = Number(key.slice(0, i)), kind = key.slice(i + 1) as OpKind
    if (ATTN.includes(kind)) {
      // [H, T, T]: row i of head h, cells j <= i (causal mask)
      const [H, T] = o.shape
      for (let h = 0; h < H; h++) for (let p = 0; p < T; p++) {
        const base = (h * T + p) * T
        rows.push({ kind, layer, head: h, pos: p, ...compareVectors(p + 1, j => o.data[base + j], j => e.data[base + j]) })
      }
    } else {
      const [T, C] = o.shape.length === 2 ? o.shape : [1, o.data.length]
      for (let p = 0; p < T; p++) rows.push({ kind, layer, head: -1, pos: p, ...compareVectors(C, j => o.data[p * C + j], j => e.data[p * C + j]) })
    }
  }
  return rows
}

/** Where a formula stopped a run, or rethrow anything else. */
function formulaStop(e: unknown, phase: 'generate' | 'read'): WhatIfResult['error'] {
  if (e instanceof FormulaValueError) return { kind: e.kind, layer: e.layer, phase }
  throw e
}

/** The whole comparison. `base` is the original model's free text when the caller already has it. */
export async function whatIf(weights: Weights, s: WhatIfSettings, ctl: Control, base?: RunOut): Promise<WhatIfResult> {
  const t0 = performance.now()
  const edits = editsOf(weights, s.entries)
  const ops = s.inside === 'all' ? () => true : (k: OpKind) => RESID_OPS.includes(k)
  base ??= await generateWith(weights, s.prompt, s.settings, [], ctl, 'Unmodified model')
  let edit: RunOut | null = null
  let error: WhatIfResult['error'] = null
  try { edit = await generateWith(weights, s.prompt, s.settings, edits, ctl, 'Model with edited formulas') } catch (e) { error = formulaStop(e, 'generate') }
  const refIds = s.reference === 'edited' ? (edit?.ids ?? []) : base.ids
  let scores: WhatIfScore[] = [], insideRows: InsideRow[] = []
  if (refIds.length && !error) {
    ctl.onProgress?.('Reading the same text with both models', 0, 2)
    const o = await readWith(weights, s.prompt, refIds, [], ops, ctl)
    ctl.onProgress?.('Reading the same text with both models', 1, 2)
    try {
      const e = await readWith(weights, s.prompt, refIds, edits, ops, ctl)
      scores = scoreReads(refIds, o.probs, e.probs)
      keepDists(scores, o.probs, e.probs)
      insideRows = compareInside(o.steps, e.steps)
    } catch (e) { error = formulaStop(e, 'read') }
  }
  return {
    prompt: s.prompt, settings: s.settings, edits: edits.map(e => ({ kind: e.kind, layer: e.layer, ...(e.heads ? { heads: e.heads } : {}), expr: e.expr })), reference: s.reference, inside: s.inside,
    base, edit, error, firstDiff: edit ? firstDifference(base.ids, edit.ids) : -1, refIds, scores, insideRows, ms: performance.now() - t0,
  }
}

// ---------- sweep ----------

/** The name a sweep replaces by each value. */
export const SWEEP_NAME = 'c'

/** Values of a sweep typed as a list: numbers separated by commas or spaces (at most 20, finite). */
export function parseValues(text: string): number[] | null {
  const parts = text.split(/[,\s]+/).map(x => x.trim()).filter(Boolean)
  if (!parts.length || parts.length > 20) return null
  const out = parts.map(x => Number(x.replace('−', '-')))
  return out.every(Number.isFinite) ? out : null
}

/** The formula with the name c replaced by a value (negative values in brackets). */
export function fillSweep(expr: string, v: number): string {
  const text = v < 0 ? `(${+v.toPrecision(12)})` : String(+v.toPrecision(12))
  return expr.replace(/(?<![a-z0-9_])c(?![a-z0-9_(])/g, text)
}

/** true when the formula uses the name c as a value (so a sweep can change it). */
export function usesSweepName(expr: string, vars: readonly string[]): boolean {
  const r = parseFormula(expr, [...vars, SWEEP_NAME])
  return r.ok && r.uses.includes(SWEEP_NAME)
}

export interface SweepSettings {
  prompt: number[]
  settings: GenSettings
  /** all switched-on entries; the one with id `entryId` has c in its formula */
  entries: EditEntry[]
  entryId: number
  values: number[]
  /** also generate text with each value (slower); otherwise only the next token after the prompt is compared */
  generate: boolean
}

export interface SweepPoint {
  value: number
  expr: string
  /** next token after the prompt: KL(original ‖ edited), entropies, the original top token's probability in both, the edited top token */
  kl: number
  entBase: number
  entAbl: number
  topBase: number
  pTopBase: number
  pTopBaseEdited: number
  topEdit: number
  pTopEdit: number
  /** with `generate`: the edited text and where it first differs from the original (-1 = same) */
  ids?: number[]
  firstDiff?: number
  /** where the formula stopped the run with this value */
  error: { kind: OpKind; layer: number } | null
}

export interface SweepResult {
  settings: SweepSettings
  base: RunOut | null
  points: SweepPoint[]
  ms: number
}

/** Run the sweep; `onPoint` sees the result after each value. Cancelling keeps the values done so far (status in the UI). */
export async function sweep(weights: Weights, s: SweepSettings, ctl: Control, onPoint?: (r: SweepResult) => void, base?: RunOut): Promise<SweepResult> {
  const t0 = performance.now()
  const target = s.entries.find(e => e.id === s.entryId)
  if (!target) throw new Error('The formula to sweep is not in the list')
  const res: SweepResult = { settings: s, base: null, points: [], ms: 0 }
  if (s.generate) base ??= await generateWith(weights, s.prompt, s.settings, [], ctl, 'Unmodified model')
  res.base = base ?? null
  ctl.onProgress?.('Sweeping', 0, s.values.length)
  const o = await readWith(weights, s.prompt, [0], [], null, ctl)
  const po = o.probs[0]
  const topBase = topIndices(po, 1)[0]
  for (let i = 0; i < s.values.length; i++) {
    const value = s.values[i]
    const expr = fillSweep(target.expr, value)
    const entries = s.entries.map(e => (e.id === s.entryId ? { ...e, expr } : e))
    const point: SweepPoint = { value, expr, kl: NaN, entBase: entropy(po), entAbl: NaN, topBase, pTopBase: po[topBase], pTopBaseEdited: NaN, topEdit: -1, pTopEdit: NaN, error: null }
    try {
      const edits = editsOf(weights, entries)
      const e = await readWith(weights, s.prompt, [0], edits, null, ctl)
      const pe = e.probs[0]
      const te = topIndices(pe, 1)[0]
      Object.assign(point, { kl: kl(po, pe), entAbl: entropy(pe), pTopBaseEdited: pe[topBase], topEdit: te, pTopEdit: pe[te] })
      if (s.generate && base) {
        const g = await generateWith(weights, s.prompt, s.settings, edits, ctl, 'Sweeping')
        point.ids = g.ids
        point.firstDiff = firstDifference(base.ids, g.ids)
      }
    } catch (e) {
      if (e instanceof FormulaValueError) point.error = { kind: e.kind, layer: e.layer }
      else throw e
    }
    res.points.push(point)
    res.ms = performance.now() - t0
    ctl.onProgress?.('Sweeping', i + 1, s.values.length)
    onPoint?.({ ...res, points: [...res.points] })
  }
  res.ms = performance.now() - t0
  return res
}
