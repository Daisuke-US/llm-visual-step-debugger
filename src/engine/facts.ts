// Factual recall (Experiment page): causal tracing, a small version of the method of Meng et al. 2022 ("Locating
// and Editing Factual Associations in GPT", the ROME paper).
//
// 1. Clean run: "The Eiffel Tower is located in the city of" → " Paris" with probability p_clean.
// 2. Corrupted runs: the same tokens, but Gaussian noise (3 × the standard deviation of the token embeddings) is
//    added to the embedding of every token of the subject ("Eiffel Tower"). The model no longer knows what the
//    subject is, and p(" Paris") drops to p_corrupt (the mean over a few noise samples).
// 3. Restored runs: a corrupted run again, with one place put back to its value in the clean run: the output of a
//    block (residual stream), its MLP output or its attention output, at one token. Where the answer comes back,
//    that place carries the fact. The paper restores the MLP or attention output of a window of neighbouring blocks
//    at once (10 in a 48-block model); GPT-2 small has 12 blocks, so the window here is 1 or 3.
//
// Each cell is the mean of p(answer) over the noise samples, and its share of the answer restored is
//   share = (p_restored − p_corrupt) / (p_clean − p_corrupt)   (0 = nothing came back, 1 = all of it).
//
// Speed: tokens before the subject are the same in the clean and noised runs, so restoring them changes nothing and
// they are not run (their cells are p_corrupt). A restored run is the same as its corrupted run before the lowest
// block it restores and before the token it restores, so those are copied (model.resume, model.copyPrefix), as in
// activation patching.

import { mulberry32, softmaxInPlace, topIndices, type LanguageModel, type PatchSite } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { Cancelled, type Control } from './compare'

export type TraceKind = 'resid' | 'mlp' | 'attn'
export const TRACE_KINDS: TraceKind[] = ['resid', 'mlp', 'attn']

export interface TraceSettings {
  tokens: number[]
  /** positions of the subject: from (inclusive) to (exclusive) */
  subject: [number, number]
  /** the answer; null = the most likely next token of the clean run */
  answer: number | null
  /** noise samples to average over */
  samples: number
  /** MLP and attention: blocks restored at once (1 or 3), centred on the block of the cell */
  window: number
  /** noise level in standard deviations of the token embeddings (the paper uses 3) */
  noise: number
  /** seed of the noise */
  seed: number
}

export interface TraceResult {
  settings: TraceSettings
  answer: number
  /** standard deviation of the token embedding entries; the noise is settings.noise × sigma */
  sigma: number
  pClean: number
  /** mean over the noise samples */
  pCorrupt: number
  cleanTop: { id: number; p: number }[]
  corruptTop: { id: number; p: number }[]
  /** kind → [position][block] mean p(answer) with that place restored; null = not run (yet) */
  grid: Record<TraceKind, (number | null)[][] | null>
  runs: number
  ms: number
}

/** share of the answer restored (see above); NaN when the noise did not change the answer's probability */
export function restored(r: TraceResult, p: number): number {
  const den = r.pClean - r.pCorrupt
  return Math.abs(den) < 1e-9 ? NaN : (p - r.pCorrupt) / den
}

/** Blocks restored for the cell of block l: the window centred on l, cut at both ends. */
export function windowOf(l: number, window: number, nLayer: number): [number, number] {
  const h = Math.floor(Math.max(1, window) / 2)
  return [Math.max(0, l - h), Math.min(nLayer - 1, l + h)]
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

const probs = (m: LanguageModel) => { const p = Float32Array.from(m.lastLogits!); softmaxInPlace(p); return p }
const top = (p: Float32Array, k = 5) => topIndices(p, k).map(id => ({ id, p: p[id] }))

const sigmaCache = new WeakMap<Weights, number>()
/** Standard deviation of every entry of the token embedding matrix. */
export function embeddingSigma(w: Weights): number {
  const hit = sigmaCache.get(w)
  if (hit !== undefined) return hit
  const e = w.get(w.config.arch === 'llama' ? 'embed_tokens.weight' : 'wte.weight').data
  let m = 0
  for (let i = 0; i < e.length; i++) m += e[i]
  m /= e.length
  let v = 0
  for (let i = 0; i < e.length; i++) { const t = e[i] - m; v += t * t }
  const s = Math.sqrt(v / e.length)
  sigmaCache.set(w, s)
  return s
}

/** The noise of sample `k`: position → vector, Gaussian (Box–Muller), the same for the same seed and sample. */
export function noiseFor(s: TraceSettings, k: number, d: number, sigma: number): Map<number, Float32Array> {
  const rng = mulberry32((s.seed * 1009 + k * 7919 + 17) >>> 0)
  const out = new Map<number, Float32Array>()
  const scale = s.noise * sigma
  for (let pos = s.subject[0]; pos < s.subject[1]; pos++) {
    const v = new Float32Array(d)
    for (let j = 0; j < d; j += 2) {
      const u1 = Math.max(1e-12, rng.next()), u2 = rng.next()
      const r = Math.sqrt(-2 * Math.log(u1))
      v[j] = r * Math.cos(2 * Math.PI * u2) * scale
      if (j + 1 < d) v[j + 1] = r * Math.sin(2 * Math.PI * u2) * scale
    }
    out.set(pos, v)
  }
  return out
}

/** Same tokens, subject, answer, samples, window, noise and seed: a result can be extended with another kind. */
export const sameTrace = (a: TraceSettings, b: TraceSettings) => JSON.stringify(a) === JSON.stringify(b)

/** Number of restored runs one kind needs (tokens before the subject are not run). */
export const traceRuns = (s: TraceSettings, nLayer: number) => (s.tokens.length - s.subject[0]) * nLayer * s.samples

/**
 * Causal tracing of the kinds asked for. `prev` (a result of the same settings) keeps the kinds it already has, so
 * a kind can be added later without running the others again. `onCell` is called as the map fills in.
 */
export async function traceFacts(weights: Weights, s: TraceSettings, kinds: TraceKind[], ctl: Control, prev: TraceResult | null = null, onCell?: (r: TraceResult) => void): Promise<TraceResult> {
  const t0 = performance.now()
  const T = s.tokens.length
  const { nLayer, nEmbd: d } = weights.config
  if (!T) throw new Error('The prompt is empty')
  if (!(s.subject[0] >= 0 && s.subject[1] > s.subject[0] && s.subject[1] <= T)) throw new Error('Pick the subject: one or more tokens of the prompt')
  if (s.samples < 1) throw new Error('At least one noise sample is needed')
  const sigma = embeddingSigma(weights)
  ctl.onProgress?.('Running the clean and noised prompts', 0, s.samples + 1)
  const clean = await run(createModel(weights), s.tokens, ctl)
  const pc = probs(clean)
  const answer = s.answer ?? topIndices(pc, 1)[0]
  const bases: LanguageModel[] = []
  const pAvg = new Float32Array(pc.length)
  for (let k = 0; k < s.samples; k++) {
    ctl.onProgress?.('Running the clean and noised prompts', k + 1, s.samples + 1)
    const m = createModel(weights)
    m.embedNoise = noiseFor(s, k, d, sigma)
    await run(m, s.tokens, ctl)
    const p = probs(m)
    for (let i = 0; i < p.length; i++) pAvg[i] += p[i] / s.samples
    bases.push(m)
  }
  const keep = prev && sameTrace(prev.settings, s) ? prev.grid : null
  const r: TraceResult = {
    settings: s, answer, sigma, pClean: pc[answer], pCorrupt: pAvg[answer], cleanTop: top(pc), corruptTop: top(pAvg),
    grid: { resid: keep?.resid ?? null, mlp: keep?.mlp ?? null, attn: keep?.attn ?? null },
    runs: prev && keep ? prev.runs : 0, ms: 0,
  }
  const todo = kinds.filter(k => !r.grid[k])
  // progress in runs, the unit of the runs line and of the result: (tokens from the subject on) × blocks × samples
  const total = todo.length * (T - s.subject[0]) * nLayer * s.samples
  let done = 0
  for (const kind of todo) {
    const g: (number | null)[][] = Array.from({ length: T }, () => Array(nLayer).fill(null))
    r.grid[kind] = g
    // block by block (the map fills in from the bottom), every position
    for (let l = 0; l < nLayer; l++) for (let pos = 0; pos < T; pos++) {
      if (pos < s.subject[0]) {
        // before the subject the noised and clean runs are the same: putting a value back changes nothing
        g[pos][l] = r.pCorrupt
        continue
      }
      const [lo, hi] = kind === 'resid' ? [l, l] : windowOf(l, s.window, nLayer)
      // the residual stream "after block l" is the one entering block l + 1
      const site: PatchSite = kind === 'resid' ? { kind: 'resid', layer: l + 1, pos } : { kind, layer: lo, pos }
      let sum = 0
      for (let k = 0; k < s.samples; k++) {
        ctl.onProgress?.('Restoring (runs)', done, total)
        const base = bases[k]
        const m = createModel(weights)
        m.embedNoise = base.embedNoise
        m.patch = { site, src: clean, upTo: hi }
        m.resume = { src: base, below: kind === 'resid' ? l + 1 : lo }
        // nothing before the restored token can change (attention only looks back)
        const q = Math.min(T - 1, pos)
        m.copyPrefix(base, q)
        await run(m, s.tokens.slice(q), ctl)
        sum += probs(m)[answer]
        r.runs++
        done++
      }
      g[pos][l] = sum / s.samples
      r.ms = performance.now() - t0
      onCell?.(r)
    }
  }
  r.ms = performance.now() - t0
  return r
}

/** The cell (position, block) of a kind's map where the most of the answer comes back. */
export function bestTraceCell(r: TraceResult, kind: TraceKind): { pos: number; layer: number; p: number } | null {
  const g = r.grid[kind]
  if (!g) return null
  let best: { pos: number; layer: number; p: number } | null = null
  g.forEach((row, pos) => row.forEach((p, layer) => { if (p !== null && (!best || p > best.p)) best = { pos, layer, p } }))
  return best
}

/** Find a piece of text in the prompt's tokens: positions [from, to) of the shortest run of tokens that holds it. */
export function findSpan(tokens: number[], text: string, decode: (ids: number[]) => string): [number, number] | null {
  const want = text.trim()
  if (!want) return null
  for (let a = 0; a < tokens.length; a++) {
    for (let b = a + 1; b <= tokens.length; b++) {
      if (decode(tokens.slice(a, b)).includes(want)) {
        let from = a
        while (from < b - 1 && decode(tokens.slice(from + 1, b)).includes(want)) from++
        return [from, b]
      }
    }
  }
  return null
}
