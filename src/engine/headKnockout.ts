// Head knockout (Experiment page): switch off every attention head, every whole attention layer and every MLP of the
// model, one at a time, and measure how much the answer drops each time. Where "switch parts off" lets the user pick
// parts by hand, this runs all of them and ranks them, as a first look at which parts matter for one prompt.
//
// Two ways to switch a part off:
// - zero: its output is replaced by 0 at every position (the same as factor 0 on the "switch off" tab);
// - mean: its output is replaced by its mean over every position of this prompt. The part still adds its "usual"
//   value, so the model is broken less than with zero, and what is left is the effect of what the part read.
// Both are a patch (model.patch, pos = null) from rows made up here: zeros, or the mean row repeated.
//
// Metric: the answer's probability and logit at the last position, or with a second token the logit difference
// logit(answer) − logit(other) (as on the logit-attribution tab). The total effect of a part is metric(base) −
// metric(knocked out); with zero ablation it can be compared with the part's direct share from logit attribution:
// a big difference means the part works mostly through later blocks.
//
// Speed: blocks before the part's block are copied from the unmodified run (model.resume), so each run only computes
// the blocks from the part's block on. Runs: nLayer × nHead heads + nLayer attention layers + nLayer MLPs.

import { mulberry32, Rows, softmaxInPlace, topIndices, type LanguageModel, type PatchSite, type PatchSource } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { Cancelled, type Control } from './compare'

export type KnockoutMode = 'zero' | 'mean'

export interface KnockoutSettings {
  tokens: number[]
  /** the answer; null = the most likely next token of the unmodified model */
  answer: number | null
  /** the other answer for a logit difference, or null */
  other: number | null
  mode: KnockoutMode
}

export interface KoCell {
  /** probability of the answer (and of the other answer, NaN without one) with the part knocked out */
  p: number
  pOther: number
  /** logit of the answer, or the logit difference with an other answer */
  metric: number
  /** most likely token with the part knocked out */
  top: { id: number; p: number }
}

export interface KnockoutResult {
  settings: KnockoutSettings
  answer: number
  other: number | null
  base: KoCell
  baseTop: { id: number; p: number }[]
  /** [block][head]; null = not run yet */
  heads: (KoCell | null)[][]
  /** [block] whole attention output, and MLP output */
  attn: (KoCell | null)[]
  mlp: (KoCell | null)[]
  runs: number
  total: number
  ms: number
}

const tick = () => new Promise(r => setTimeout(r, 0))
const greedy = { temperature: 0, topK: 0, topP: 1 }

async function run(m: LanguageModel, tokens: number[], ctl: Control) {
  const g = m.forward(tokens, 0, greedy, mulberry32(0))
  let t = performance.now()
  for (let r = g.next(); !r.done; r = g.next()) {
    if (performance.now() - t > 30) { await tick(); if (ctl.cancelled) throw new Cancelled(); t = performance.now() }
  }
  return m
}

function cellOf(m: LanguageModel, answer: number, other: number | null): KoCell {
  const lg = m.lastLogits!
  const p = Float32Array.from(lg)
  softmaxInPlace(p)
  const top = topIndices(p, 1)[0]
  return {
    p: p[answer], pOther: other === null ? NaN : p[other],
    metric: other === null ? lg[answer] : lg[answer] - lg[other],
    top: { id: top, p: p[top] },
  }
}

/** Rows of T copies of one row. */
function repeated(row: Float32Array, T: number): Rows {
  const r = new Rows(row.length, Math.max(1, T))
  const v = r.push(T)
  for (let i = 0; i < T; i++) v.set(row, i * row.length)
  return r
}

/** Mean over all rows of a matrix. */
function meanRow(r: Rows): Float32Array {
  const out = new Float32Array(r.cols)
  for (let i = 0; i < r.rows; i++) { const x = r.row(i); for (let k = 0; k < r.cols; k++) out[k] += x[k] }
  for (let k = 0; k < r.cols; k++) out[k] /= Math.max(1, r.rows)
  return out
}

/**
 * The values a knocked-out part gets: zeros, or each column's mean over the prompt (from the unmodified run). The
 * head columns of `attn` all come from one mean row, so one source serves every head of a block.
 */
export function knockoutSource(base: LanguageModel, mode: KnockoutMode): PatchSource {
  const T = base.T
  const cache = new Map<string, Rows>()
  return {
    layerRows(l, kind) {
      const k = `${l}:${kind}`
      let r = cache.get(k)
      if (!r) {
        const src = base.layerRows(l, kind)
        r = repeated(mode === 'zero' ? new Float32Array(src.cols) : meanRow(src), T)
        cache.set(k, r)
      }
      return r
    },
    residualRows(l) { return base.residualRows(l) },
  }
}

/** Every part, in the order they are run: block by block, the heads, then the attention layer and the MLP. */
export function knockoutSites(nLayer: number, nHead: number): PatchSite[] {
  const out: PatchSite[] = []
  for (let l = 0; l < nLayer; l++) {
    for (let h = 0; h < nHead; h++) out.push({ kind: 'head', layer: l, head: h, pos: null })
    out.push({ kind: 'attn', layer: l, pos: null }, { kind: 'mlp', layer: l, pos: null })
  }
  return out
}

/** Run the prompt once unmodified, then once per part with that part knocked out. `onCell` is called after each run. */
export async function knockoutAll(weights: Weights, s: KnockoutSettings, ctl: Control, onCell?: (r: KnockoutResult) => void): Promise<KnockoutResult> {
  const t0 = performance.now()
  if (!s.tokens.length) throw new Error('The prompt is empty')
  const { nLayer, nHead } = weights.config
  ctl.onProgress?.('Running the prompt', 0, 1)
  const base = await run(createModel(weights), s.tokens, ctl)
  const p = Float32Array.from(base.lastLogits!)
  softmaxInPlace(p)
  const answer = s.answer ?? topIndices(p, 1)[0]
  const other = s.other !== null && s.other !== answer ? s.other : null
  const sites = knockoutSites(nLayer, nHead)
  const r: KnockoutResult = {
    settings: s, answer, other, base: cellOf(base, answer, other), baseTop: topIndices(p, 5).map(id => ({ id, p: p[id] })),
    heads: Array.from({ length: nLayer }, () => Array(nHead).fill(null)),
    attn: Array(nLayer).fill(null), mlp: Array(nLayer).fill(null),
    runs: 0, total: sites.length, ms: 0,
  }
  const src = knockoutSource(base, s.mode)
  for (let i = 0; i < sites.length; i++) {
    const site = sites[i]
    ctl.onProgress?.('Switching parts off one by one', i, sites.length)
    const m = createModel(weights)
    m.patch = { site, src }
    m.resume = { src: base, below: site.layer }
    await run(m, s.tokens, ctl)
    const c = cellOf(m, answer, other)
    if (site.kind === 'head') r.heads[site.layer][site.head] = c
    else if (site.kind === 'attn') r.attn[site.layer] = c
    else if (site.kind === 'mlp') r.mlp[site.layer] = c
    r.runs = i + 1
    r.ms = performance.now() - t0
    onCell?.(r)
    if (ctl.cancelled) throw new Cancelled()
  }
  ctl.onProgress?.('Switching parts off one by one', sites.length, sites.length)
  r.ms = performance.now() - t0
  return r
}

export type KoPart = { kind: 'head'; layer: number; head: number } | { kind: 'attn' | 'mlp'; layer: number }

/** Every part that has run, with its change of the answer's probability (dp) and of the metric (dm), largest |change| first. */
export function rankParts(r: KnockoutResult, byMetric: boolean): { part: KoPart; cell: KoCell; dp: number; dm: number }[] {
  const all: { part: KoPart; cell: KoCell; dp: number; dm: number }[] = []
  const add = (part: KoPart, c: KoCell | null) => { if (c) all.push({ part, cell: c, dp: c.p - r.base.p, dm: c.metric - r.base.metric }) }
  r.heads.forEach((row, l) => row.forEach((c, h) => add({ kind: 'head', layer: l, head: h }, c)))
  r.attn.forEach((c, l) => add({ kind: 'attn', layer: l }, c))
  r.mlp.forEach((c, l) => add({ kind: 'mlp', layer: l }, c))
  const key = (x: { dp: number; dm: number }) => Math.abs(byMetric ? x.dm : x.dp)
  return all.sort((a, b) => key(b) - key(a))
}
