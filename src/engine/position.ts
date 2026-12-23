// Position (Experiment page): the same word means something a little different depending on where it stands.
//
// A. Word at positions: one word is put after a filler text at several positions (the filler is repeated to reach
//    the position). At every block boundary, the word's vector is compared (cosine similarity) with its vector at the
//    first position. The embedding only differs by the position embedding (GPT-2) or not at all (SmolLM2, whose
//    position only enters through RoPE inside attention); later blocks mix in the context and the position.
// B. Word order: two prompts with the same words in another order ("The dog bit the man" / "The man bit the dog").
//    Both run; their next-token top 5 and the cosine similarity of their last tokens at every block boundary show
//    where the model starts to tell them apart.
// C. How the model knows positions (3D): GPT-2 learns one vector per position (wpe, 1024 × 768); its three main
//    directions (principal component analysis) draw a helix. SmolLM2 has no position vectors: RoPE turns each pair
//    of dimensions of the queries and keys by an angle proportional to the position, fast for the first pairs and
//    slow for the last (positionAngles).

import { mulberry32, softmaxInPlace, topIndices, type LanguageModel } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { drive, type Control } from './compare'
import { principalAxes } from './trajectory'
import { ropeAngle } from './llama'

const greedy = { temperature: 0, topK: 0, topP: 1 }

async function runTokens(weights: Weights, tokens: number[], ctl: Control): Promise<LanguageModel> {
  const m = createModel(weights)
  await drive(m.forward(tokens, 0, greedy, mulberry32(0)), ctl)
  return m
}

export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0, aa = 0, bb = 0
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
  return aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : NaN
}

const norm = (a: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s) }

// ---------- A. word at positions ----------

export interface WordPosSettings {
  /** the word's tokens (its last token is the one measured) */
  word: number[]
  /** filler tokens, repeated as needed before the word */
  filler: number[]
  /** where the word starts (token index, 0 = the very first token) */
  positions: number[]
}

export interface WordPosResult {
  settings: WordPosSettings
  /** the prompt of each position */
  prompts: number[][]
  /** [position index][block boundary 0 … nLayer] cosine with the first position's vector at the same boundary */
  cos: number[][]
  /** [position index][block boundary] length of the word's vector */
  norms: number[][]
  /** [position index] top 3 next tokens after the word */
  next: { id: number; p: number }[][]
  ms: number
}

/** The prompt that puts `word` at `pos`: the filler repeated to `pos` tokens, then the word. */
export function wordPrompt(s: Pick<WordPosSettings, 'word' | 'filler'>, pos: number): number[] {
  const out: number[] = []
  for (let i = 0; i < pos; i++) out.push(s.filler[i % s.filler.length])
  return out.concat(s.word)
}

/** Positions that fit the context (the word must end before nCtx), sorted, without repeats. */
export function cleanPositions(list: number[], wordLen: number, nCtx: number): number[] {
  return [...new Set(list.map(Math.trunc).filter(p => Number.isFinite(p) && p >= 0 && p + wordLen <= nCtx))].sort((a, b) => a - b)
}

export async function wordAtPositions(weights: Weights, s: WordPosSettings, ctl: Control): Promise<WordPosResult> {
  const t0 = performance.now()
  if (!s.word.length) throw new Error('The word is empty')
  if (!s.filler.length && s.positions.some(p => p > 0)) throw new Error('The filler text is empty')
  if (s.positions.length < 2) throw new Error('At least two positions are needed')
  const L = weights.config.nLayer
  const vecs: Float32Array[][] = []
  const r: WordPosResult = { settings: s, prompts: [], cos: [], norms: [], next: [], ms: 0 }
  for (let i = 0; i < s.positions.length; i++) {
    ctl.onProgress?.('Running the word at each position', i, s.positions.length)
    const toks = wordPrompt(s, s.positions[i])
    const m = await runTokens(weights, toks, ctl)
    const last = toks.length - 1
    vecs.push(Array.from({ length: L + 1 }, (_, l) => Float32Array.from(m.residualRows(l).row(last))))
    const p = Float32Array.from(m.lastLogits!)
    softmaxInPlace(p)
    r.prompts.push(toks)
    r.next.push(topIndices(p, 3).map(id => ({ id, p: p[id] })))
  }
  r.cos = vecs.map(v => v.map((x, l) => cosine(x, vecs[0][l])))
  r.norms = vecs.map(v => v.map(norm))
  r.ms = performance.now() - t0
  return r
}

// ---------- B. word order ----------

export interface OrderSettings { a: number[]; b: number[] }

export interface OrderResult {
  settings: OrderSettings
  /** the two prompts hold the same tokens (in another order) */
  sameTokens: boolean
  topA: { id: number; p: number }[]
  topB: { id: number; p: number }[]
  /** p of each prompt's top token in the other prompt's output: [p_B(top of A), p_A(top of B)] */
  cross: [number, number]
  /** [block boundary 0 … nLayer] cosine of the two last tokens' vectors */
  cos: number[]
  ms: number
}

export async function wordOrder(weights: Weights, s: OrderSettings, ctl: Control): Promise<OrderResult> {
  const t0 = performance.now()
  if (!s.a.length || !s.b.length) throw new Error('Both prompts are needed')
  const L = weights.config.nLayer
  ctl.onProgress?.('Running both prompts', 0, 2)
  const ma = await runTokens(weights, s.a, ctl)
  ctl.onProgress?.('Running both prompts', 1, 2)
  const mb = await runTokens(weights, s.b, ctl)
  const pa = Float32Array.from(ma.lastLogits!), pb = Float32Array.from(mb.lastLogits!)
  softmaxInPlace(pa); softmaxInPlace(pb)
  const topA = topIndices(pa, 5).map(id => ({ id, p: pa[id] })), topB = topIndices(pb, 5).map(id => ({ id, p: pb[id] }))
  const sorted = (x: number[]) => [...x].sort((p, q) => p - q).join()
  return {
    settings: s, sameTokens: sorted(s.a) === sorted(s.b), topA, topB,
    cross: [pb[topA[0].id], pa[topB[0].id]],
    cos: Array.from({ length: L + 1 }, (_, l) => cosine(ma.residualRows(l).row(s.a.length - 1), mb.residualRows(l).row(s.b.length - 1))),
    ms: performance.now() - t0,
  }
}

// ---------- C. how positions are stored ----------

export interface WpeShape {
  /** [position] → 3 coordinates on the main directions */
  xyz: [number, number, number][]
  /** share of the variance each axis explains */
  explained: [number, number, number]
}

const wpeCache = new WeakMap<Weights, WpeShape>()

/** GPT-2's learned position embeddings on their three main directions (computed once per model). */
export function wpeShape(weights: Weights): WpeShape | null {
  if (weights.config.arch !== 'gpt2') return null
  const hit = wpeCache.get(weights)
  if (hit) return hit
  const t = weights.get('wpe.weight')
  const [n, d] = t.shape
  const X = Float32Array.from(t.data)
  // centre the rows
  const mean = new Float32Array(d)
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += X[i * d + j] / n
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) X[i * d + j] -= mean[j]
  let total = 0
  for (let k = 0; k < X.length; k++) total += X[k] * X[k]
  total /= Math.max(1, n - 1)
  const { axes, vars } = principalAxes(X, n, d, 3)
  const xyz = Array.from({ length: n }, (_, i) => axes.map(a => { let s = 0; for (let j = 0; j < d; j++) s += X[i * d + j] * a[j]; return s }) as [number, number, number])
  const out: WpeShape = { xyz, explained: vars.map(v => (total > 0 ? v / total : 0)) as [number, number, number] }
  wpeCache.set(weights, out)
  return out
}

/** RoPE (SmolLM2): the angle of dimension pairs `pairs` at positions 0 … count − 1, and each pair's period in tokens. */
export function positionAngles(weights: Weights, pairs: number[], count: number): { pair: number; period: number; angles: number[] }[] {
  const { headDim, ropeTheta } = weights.config
  return pairs.map(i => ({
    pair: i,
    period: 2 * Math.PI * Math.pow(ropeTheta, (2 * i) / headDim),
    angles: Array.from({ length: count }, (_, p) => ropeAngle(p, i, headDim, ropeTheta)),
  }))
}

/** Three dimension pairs of a head to show: the fastest, one in the middle, and a slow one. */
export function ropePairs(headDim: number): number[] {
  const half = headDim / 2
  return [0, Math.floor(half / 4), Math.floor(half / 2)]
}
