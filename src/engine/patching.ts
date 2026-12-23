// Activation patching (Experiment page): two prompts of the same length that differ in a few tokens, a "clean" one
// whose answer we know and a "corrupted" one that makes the model answer something else. The corrupted prompt runs
// again and again, each time with one place (the residual stream at one block and position, one head, one attention
// output or one MLP output) replaced by its value in the clean run. Where the clean answer comes back, that place
// carries the information the answer needs.
//
// Metric: the logit difference LD = logit(clean answer) − logit(corrupted answer) at the last position.
//   share = (LD of the patched run − LD of the base run) / (LD of the source run − LD of the base run)
// With the default direction (base = corrupted, source = clean) the share is how much of the answer is restored:
// 0 = nothing, 1 = all of it, below 0 = pushed the other way. The reverse direction (base = clean, source =
// corrupted) measures how much one place breaks the answer.
//
// Speed: a patched run is identical to the base run before the block it patches, so those blocks are copied from the
// base run (model.resume), and before the position it patches, so those positions are copied too (model.copyPrefix).
// Positions before the first differing token have the same values in both runs, so patching them changes nothing
// and they are not run.

import { mulberry32, softmaxInPlace, topIndices, type LanguageModel, type PatchSite } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { Cancelled, type Control } from './compare'

export type PatchDirection = 'restore' | 'break'

export interface PatchCell {
  site: PatchSite
  /** logit difference of the patched run */
  ld: number
  /** share of the change (see above); NaN when the base and source runs have the same LD */
  share: number
  /** probabilities of the clean and corrupted answers in the patched run */
  pClean: number
  pCorrupt: number
  top: { id: number; p: number }[]
}

export interface PatchSettings {
  clean: number[]
  corrupt: number[]
  /** answer tokens; null = the most likely token of that run */
  cleanAnswer: number | null
  corruptAnswer: number | null
  direction: PatchDirection
  /** what to try */
  resid: boolean
  heads: boolean
  parts: boolean
  /** heads, attention and MLP outputs: patch every position, or only the last */
  lastOnly: boolean
}

export interface RunSummary { ld: number; pClean: number; pCorrupt: number; top: { id: number; p: number }[] }

export interface PatchResult {
  settings: PatchSettings
  answers: { clean: number; corrupt: number }
  /** first position where the two prompts differ */
  firstDiff: number
  clean: RunSummary
  corrupt: RunSummary
  /** [block 0 … nLayer (after the last block)][position]; null = not tried (or not run yet) */
  resid: (PatchCell | null)[][]
  /** [block][head] */
  heads: (PatchCell | null)[][]
  attn: (PatchCell | null)[]
  mlp: (PatchCell | null)[]
  runs: number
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

function summary(m: LanguageModel, clean: number, corrupt: number): RunSummary {
  const lg = m.lastLogits!
  const p = Float32Array.from(lg)
  softmaxInPlace(p)
  return { ld: lg[clean] - lg[corrupt], pClean: p[clean], pCorrupt: p[corrupt], top: topIndices(p, 3).map(id => ({ id, p: p[id] })) }
}

const argmax = (a: Float32Array) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b }

/** Every place to try, in the order they are run (cheap late blocks first would hide progress; this goes block by block). */
export function patchSites(s: PatchSettings, nLayer: number, nHead: number, T: number, firstDiff: number): PatchSite[] {
  const out: PatchSite[] = []
  const pos = s.lastOnly ? T - 1 : null
  for (let l = 0; l <= nLayer; l++) {
    if (s.resid) for (let p = Math.max(0, firstDiff); p < T; p++) out.push({ kind: 'resid', layer: l, pos: p })
    if (l === nLayer) break
    if (s.heads) for (let h = 0; h < nHead; h++) out.push({ kind: 'head', layer: l, head: h, pos })
    if (s.parts) { out.push({ kind: 'attn', layer: l, pos }); out.push({ kind: 'mlp', layer: l, pos }) }
  }
  return out
}

/**
 * Run the clean and corrupted prompts, then every patched run. `onCell` is called after each one, so the
 * heat maps can fill in while it runs.
 */
export async function patchAll(weights: Weights, s: PatchSettings, ctl: Control, onCell?: (r: PatchResult) => void): Promise<PatchResult> {
  const t0 = performance.now()
  const T = s.clean.length
  if (!T || s.corrupt.length !== T) throw new Error('The two prompts must have the same number of tokens')
  const { nLayer, nHead } = weights.config
  ctl.onProgress?.('Running the clean and corrupted prompts', 0, 1)
  const clean = await run(createModel(weights), s.clean, ctl)
  const corrupt = await run(createModel(weights), s.corrupt, ctl)
  const answers = { clean: s.cleanAnswer ?? argmax(clean.lastLogits!), corrupt: s.corruptAnswer ?? argmax(corrupt.lastLogits!) }
  const cs = summary(clean, answers.clean, answers.corrupt), xs = summary(corrupt, answers.clean, answers.corrupt)
  const [base, src] = s.direction === 'restore' ? [corrupt, clean] : [clean, corrupt]
  const ldBase = s.direction === 'restore' ? xs.ld : cs.ld, ldSrc = s.direction === 'restore' ? cs.ld : xs.ld
  const baseTokens = s.direction === 'restore' ? s.corrupt : s.clean
  let firstDiff = 0
  while (firstDiff < T && s.clean[firstDiff] === s.corrupt[firstDiff]) firstDiff++
  const r: PatchResult = {
    settings: s, answers, firstDiff, clean: cs, corrupt: xs,
    resid: Array.from({ length: nLayer + 1 }, () => Array(T).fill(null)),
    heads: Array.from({ length: nLayer }, () => Array(nHead).fill(null)),
    attn: Array(nLayer).fill(null), mlp: Array(nLayer).fill(null),
    runs: 0, ms: 0,
  }
  const sites = patchSites(s, nLayer, nHead, T, firstDiff)
  const denom = ldSrc - ldBase
  // positions before the first difference: the same values in both runs, so patching them changes nothing
  const bs = s.direction === 'restore' ? xs : cs
  if (s.resid) for (let l = 0; l <= nLayer; l++) for (let p = 0; p < Math.min(firstDiff, T); p++) {
    r.resid[l][p] = { site: { kind: 'resid', layer: l, pos: p }, ld: bs.ld, share: Math.abs(denom) < 1e-6 ? NaN : 0, pClean: bs.pClean, pCorrupt: bs.pCorrupt, top: bs.top }
  }
  for (let i = 0; i < sites.length; i++) {
    const site = sites[i]
    ctl.onProgress?.('Patching', i, sites.length)
    const m = createModel(weights)
    m.patch = { site, src }
    m.resume = { src: base, below: site.layer }
    // positions before the patched one (or before the first difference) are the same as in the base run
    const q = Math.min(T - 1, site.pos ?? firstDiff)
    m.copyPrefix(base, q)
    await run(m, baseTokens.slice(q), ctl)
    const sm = summary(m, answers.clean, answers.corrupt)
    const cell: PatchCell = { site, ld: sm.ld, share: Math.abs(denom) < 1e-6 ? NaN : (sm.ld - ldBase) / denom, pClean: sm.pClean, pCorrupt: sm.pCorrupt, top: sm.top }
    if (site.kind === 'resid') r.resid[site.layer][site.pos] = cell
    else if (site.kind === 'head') r.heads[site.layer][site.head] = cell
    else r[site.kind][site.layer] = cell
    r.runs = i + 1
    r.ms = performance.now() - t0
    onCell?.(r)
  }
  r.ms = performance.now() - t0
  return r
}
