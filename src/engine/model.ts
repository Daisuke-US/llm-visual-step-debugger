// Forward passes written as generators, so they can stop after every operation.
// This file has the shared math, the common model base class and GPT-2; llama.ts has SmolLM2.
// Rows already computed for earlier positions are kept (causal model: they never change),
// so each new token only computes its own row, but every step still shows the full [T, …] tensor.

import type { ModelConfig, Weights } from './weights'
import { Ablation } from './ablation'
import type { GpuPass } from './gpu/run'
import { editFor, FormulaValueError, type FormulaEdit } from './formulaOps'
import type { Compiled } from './formula'

/**
 * Op kinds. GPT-2 and Llama (SmolLM2) share most of them; in Llama, ln1/ln2/ln_f are RMSNorm,
 * attn_proj is o_proj and mlp_proj is down_proj. rope, gate_up and swiglu exist only in Llama;
 * mlp_fc and gelu only in GPT-2.
 */
export type OpKind =
  | 'embed'
  | 'ln1' | 'qkv' | 'rope' | 'scores' | 'softmax' | 'attn' | 'attn_proj' | 'resid1'
  | 'ln2' | 'mlp_fc' | 'gelu' | 'gate_up' | 'swiglu' | 'mlp_proj' | 'resid2'
  | 'ln_f' | 'logits' | 'probs' | 'sample'

export interface Step {
  /** index within the current token, 0-based */
  index: number
  /** which generated token this step belongs to (0 = first new token) */
  tokenIndex: number
  kind: OpKind
  layer: number // -1 outside blocks
  /** tensor to show; shape [T, C] for row ops, [H, T, T] for attention, [V] for logits/probs */
  shape: number[]
  data: Float32Array
  /** extra info for sampling steps */
  sample?: SampleInfo
  /** weight names used by this op */
  params: string[]
  /** first row computed in this pass; rows before it were reused from the cache (earlier tokens) */
  newFrom: number
  ms: number
  /**
   * parts this op changed (ablation): heads of `attn` (with their factors, 0 = switched off), or the whole output of
   * `attn_proj` / `mlp_proj` (all, with its factor)
   */
  off?: { heads?: number[]; scales?: number[]; all?: boolean; scale?: number }
  /** steering: the vector (times `scale`) was added to the new rows of this op's output, which enter block `layer + 1` */
  steered?: { scale: number; enters: number }
  /** activation patching: values of this op's output were replaced by those of another run (where, as in Patch) */
  patched?: PatchSite
  /** set when the pass ran on the GPU: the whole pass took passMs (per-op times are not measured there) */
  gpu?: { passMs: number }
  /** the op's formula was replaced by an edited one (Debugger) */
  edited?: boolean
  /** the edited expression this op ran with (the run's edits can change between steps) */
  editExpr?: string
}

/**
 * Activation patching: one place whose values are replaced by those of another run of the same length (the source).
 * - resid: the residual stream entering block `layer` (layer = nLayer: after the last block), row `pos`
 * - head: head `head`'s columns of the weighted sum of values of block `layer`, at row `pos` or every row (null)
 * - attn / mlp: the attention output (after the output projection) or the MLP output of block `layer`, at `pos` or every row
 */
export type PatchSite =
  | { kind: 'resid'; layer: number; pos: number }
  | { kind: 'head'; layer: number; head: number; pos: number | null }
  | { kind: 'attn' | 'mlp'; layer: number; pos: number | null }

export interface Patch {
  site: PatchSite
  /** the run the values come from (same number of tokens, already computed), or fixed values (see PatchSource) */
  src: PatchSource
  /**
   * attn / mlp only: patch every block from site.layer up to this one (inclusive), not just site.layer. Causal
   * tracing restores a window of neighbouring blocks at once.
   */
  upTo?: number
}

/**
 * Where patched values come from: another run, or rows made up for an experiment (the head knockout replaces a
 * part's output by zeros or by its mean over the prompt, which is a patch from such rows).
 */
export interface PatchSource {
  layerRows(l: number, kind: 'attn' | 'attn_proj' | 'mlp_proj'): Rows
  residualRows(l: number): Rows
}

/** Steering: `scale × vector` is added to the residual stream entering block `layer`, at every position but the first. */
/** An MLP neuron of a block and the value its activation is held at (see LanguageModel.neuronPatch). */
export interface NeuronValue { neuron: number; value: number }

export interface Steer {
  layer: number
  vector: Float32Array
  scale: number
  /** how the vector was made, for display (such as “Love” − “Hate”) */
  label?: string
}

export interface SampleInfo {
  temperature: number
  topK: number
  topP: number
  /** candidate token ids sorted by probability (after filtering), with probabilities */
  ids: number[]
  probs: number[]
  /** raw (temperature 1) probabilities of the same ids, from the model's own logits (before the repetition penalty) */
  rawProbs: number[]
  /** repetition penalty used (1 = off) */
  repetitionPenalty: number
  /** with a penalty other than 1: temperature 1 probabilities of the same ids after the penalty */
  penalizedProbs?: number[]
  /** with a penalty other than 1: whether each id was already in the context (so its logit was penalised) */
  penalized?: boolean[]
  /** with a penalty other than 1: how many distinct tokens of the context were penalised */
  penalizedCount?: number
  /** with a penalty other than 1: the penalised tokens whose probability changed most (temperature 1), largest change first.
   *  Listed whether or not they are still among the candidates, so a token pushed far down stays visible. */
  penaltyTop?: { id: number; before: number; after: number }[]
  kept: number
  chosen?: number
  draw?: number
}

export interface SampleSettings {
  temperature: number
  topK: number
  topP: number
  /** repetition penalty (1 = off): the logit of every token already in the context is divided by it when positive,
   *  multiplied by it when negative, so values above 1 make repeats less likely (missing = 1) */
  repetitionPenalty?: number
}

/** Growable row-major matrix: rows are only appended, so views of earlier states stay valid. */
export class Rows {
  data: Float32Array
  rows = 0
  constructor(readonly cols: number, cap = 64) {
    this.data = new Float32Array(cols * cap)
  }
  reserve(n: number) {
    const need = (this.rows + n) * this.cols
    if (need <= this.data.length) return
    let cap = this.data.length
    while (cap < need) cap *= 2
    const next = new Float32Array(cap)
    next.set(this.data.subarray(0, this.rows * this.cols))
    this.data = next
  }
  /** returns a writable view for the next n rows */
  push(n: number): Float32Array {
    this.reserve(n)
    const v = this.data.subarray(this.rows * this.cols, (this.rows + n) * this.cols)
    this.rows += n
    return v
  }
  row(i: number) {
    return this.data.subarray(i * this.cols, (i + 1) * this.cols)
  }
  view() {
    return this.data.subarray(0, this.rows * this.cols)
  }
}

interface LayerCache {
  ln1: Rows; qkv: Rows; attn: Rows; attn_proj: Rows; resid1: Rows
  ln2: Rows; mlp_fc: Rows; gelu: Rows; mlp_proj: Rows; resid2: Rows
  /** per head, per position: scores and probabilities over positions 0..i */
  scores: Float32Array[][]
  probs: Float32Array[][]
}

export interface Rng { next(): number }

export function mulberry32(seed: number): Rng {
  let a = seed >>> 0
  return {
    next() {
      a = (a + 0x6d2b79f5) >>> 0
      let t = a
      t = Math.imul(t ^ (t >>> 15), t | 1)
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    },
  }
}

// ---------- math ----------

/** out[n, outDim] = x[n, inDim] · W[inDim, outDim] + b  (GPT-2 Conv1D layout) */
export function matmulBias(x: Float32Array, n: number, inDim: number, W: Float32Array, b: Float32Array | null, outDim: number, out: Float32Array) {
  for (let i = 0; i < n; i++) {
    const o = i * outDim
    if (b) out.set(b, o)
    else out.fill(0, o, o + outDim)
    const xi = i * inDim
    for (let k = 0; k < inDim; k++) {
      const a = x[xi + k]
      if (a === 0) continue
      const wk = k * outDim
      for (let j = 0; j < outDim; j++) out[o + j] += a * W[wk + j]
    }
  }
}

export function layerNorm(x: Float32Array, n: number, d: number, g: Float32Array, b: Float32Array, out: Float32Array, eps = 1e-5) {
  for (let i = 0; i < n; i++) {
    const o = i * d
    let mean = 0
    for (let j = 0; j < d; j++) mean += x[o + j]
    mean /= d
    let v = 0
    for (let j = 0; j < d; j++) { const t = x[o + j] - mean; v += t * t }
    const inv = 1 / Math.sqrt(v / d + eps)
    for (let j = 0; j < d; j++) out[o + j] = (x[o + j] - mean) * inv * g[j] + b[j]
  }
}

/** out[n, outDim] = x[n, inDim] · Wᵀ, with W stored as [outDim, inDim] (PyTorch nn.Linear layout, no bias) */
export function matmulT(x: Float32Array, n: number, inDim: number, W: Float32Array, outDim: number, out: Float32Array, outStride = outDim, outOffset = 0) {
  for (let i = 0; i < n; i++) {
    const xi = i * inDim
    const o = i * outStride + outOffset
    for (let j = 0; j < outDim; j++) {
      const wj = j * inDim
      let s = 0
      for (let k = 0; k < inDim; k++) s += x[xi + k] * W[wj + k]
      out[o + j] = s
    }
  }
}

/** RMSNorm: x / sqrt(mean(x²) + eps) · γ  (no mean subtraction, no bias) */
export function rmsNorm(x: Float32Array, n: number, d: number, g: Float32Array, out: Float32Array, eps = 1e-5) {
  for (let i = 0; i < n; i++) {
    const o = i * d
    let ss = 0
    for (let j = 0; j < d; j++) ss += x[o + j] * x[o + j]
    const inv = 1 / Math.sqrt(ss / d + eps)
    for (let j = 0; j < d; j++) out[o + j] = x[o + j] * inv * g[j]
  }
}

/** SiLU (swish): x · sigmoid(x) */
export function silu(x: number) {
  return x / (1 + Math.exp(-x))
}

const GELU_C = Math.sqrt(2 / Math.PI)
export function gelu(x: number) {
  return 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)))
}

export function softmaxInPlace(a: Float32Array) {
  let m = -Infinity
  for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i]
  let s = 0
  for (let i = 0; i < a.length; i++) { a[i] = Math.exp(a[i] - m); s += a[i] }
  for (let i = 0; i < a.length; i++) a[i] /= s
}

/** logits[v] = h · wte[v]  (output matrix shared with the token embedding) */
export function unembed(h: Float32Array, wte: Float32Array, nVocab: number, d: number, out: Float32Array) {
  for (let v = 0; v < nVocab; v++) {
    const o = v * d
    let s = 0
    for (let j = 0; j < d; j++) s += h[j] * wte[o + j]
    out[v] = s
  }
}

export function topIndices(a: Float32Array, k: number): number[] {
  const idx: number[] = []
  for (let i = 0; i < a.length; i++) {
    if (idx.length < k) {
      idx.push(i)
      if (idx.length === k) idx.sort((x, y) => a[y] - a[x])
    } else if (a[i] > a[idx[k - 1]]) {
      let p = k - 1
      while (p > 0 && a[idx[p - 1]] < a[i]) { idx[p] = idx[p - 1]; p-- }
      idx[p] = i
    }
  }
  if (idx.length < k) idx.sort((x, y) => a[y] - a[x])
  return idx
}

// ---------- architectures ----------

export type ArchId = 'gpt2' | 'llama'

export interface ArchInfo {
  id: ArchId
  /** ops of one block, in order */
  layerOps: OpKind[]
  /** ops after the last block */
  finalOps: OpKind[]
  /** ops of the attention half of a block (the rest are the MLP half) */
  attnOps: OpKind[]
  /** ops offered as "break in every block" shortcuts */
  quickBreaks: OpKind[]
  /** op whose rows are the MLP neurons (after the non-linearity) */
  neuronOp: OpKind
}

export const ARCHS: Record<ArchId, ArchInfo> = {
  gpt2: {
    id: 'gpt2',
    layerOps: ['ln1', 'qkv', 'scores', 'softmax', 'attn', 'attn_proj', 'resid1', 'ln2', 'mlp_fc', 'gelu', 'mlp_proj', 'resid2'],
    finalOps: ['ln_f', 'logits', 'probs', 'sample'],
    attnOps: ['ln1', 'qkv', 'scores', 'softmax', 'attn', 'attn_proj', 'resid1'],
    quickBreaks: ['softmax', 'mlp_fc', 'resid2'],
    neuronOp: 'gelu',
  },
  llama: {
    id: 'llama',
    layerOps: ['ln1', 'qkv', 'rope', 'scores', 'softmax', 'attn', 'attn_proj', 'resid1', 'ln2', 'gate_up', 'swiglu', 'mlp_proj', 'resid2'],
    finalOps: ['ln_f', 'logits', 'probs', 'sample'],
    attnOps: ['ln1', 'qkv', 'rope', 'scores', 'softmax', 'attn', 'attn_proj', 'resid1'],
    quickBreaks: ['rope', 'softmax', 'swiglu', 'resid2'],
    neuronOp: 'swiglu',
  },
}

/** GPT-2 op lists, kept for existing callers */
export const LAYER_OPS = ARCHS.gpt2.layerOps
export const FINAL_OPS = ARCHS.gpt2.finalOps

export function stepsPerToken(nLayer: number, arch: ArchInfo = ARCHS.gpt2) {
  return 1 + nLayer * arch.layerOps.length + arch.finalOps.length
}

// ---------- model ----------

/** What the debugger and the views need from a model, whatever its architecture. */
export abstract class LanguageModel {
  readonly cfg: ModelConfig
  readonly arch: ArchInfo
  embed: Rows
  ln_f: Rows
  tokens: number[] = []
  /** for each position, the pass (generated-token index) in which it was computed */
  computedAt: number[] = []
  lastLogits: Float32Array | null = null
  /** parts switched off for this run (set before the first forward pass, never changed during a run) */
  ablation: Ablation = Ablation.none
  /**
   * Results of a GPU pass for the next forward() call (set by the session just before it). When present, forward()
   * copies each op's result from it instead of computing it, and still yields every op in the same order.
   */
  gpuPass: GpuPass | null = null
  /** steering for this run (set before the first forward pass, never changed during a run) */
  steer: Steer | null = null
  /** activation patching for this run (set before the first forward pass) */
  patch: Patch | null = null
  /**
   * Blocks below `below` are copied from `src` (a run of the same tokens without changes there) instead of computed:
   * a patched run only differs from the block it patches on. Only for runs that are driven to the end.
   */
  resume: { src: LanguageModel; below: number } | null = null
  /**
   * Single MLP neurons held at a fixed value (neuron ablation of the 3D Neural net view): block → neurons and the value
   * each one's activation is replaced with, at every position. Only used by analysis models, which always run on the
   * CPU (a GPU pass would ignore it). Set before the first forward pass.
   */
  neuronPatch: ReadonlyMap<number, readonly NeuronValue[]> | null = null
  /**
   * Noise added to the embedding (the input of block 0) at some positions: position → vector (length nEmbd). Causal
   * tracing corrupts the subject of a prompt this way. Only for analysis models, which run on the CPU. Set before
   * the first forward pass.
   */
  embedNoise: ReadonlyMap<number, Float32Array> | null = null
  /**
   * Edited formulas of this run (Debugger), at most MAX_EDITS, never two on the same op of a block. The session may
   * replace them between two ops of a pass (an edit applied mid-run): each op reads them when it is computed. Only the
   * CPU path applies them: the session never prepares a GPU pass while an edit is set, and replaces them only between
   * passes when the current pass came from the GPU.
   */
  edits: readonly FormulaEdit[] = []
  /** inputs of one value of an edited formula */
  private editVars = new Float64Array(4)
  /**
   * Attention sink study: no query but the first one may attend to position 0, every head of every block; the
   * remaining weights are renormalised (softmax over positions 1..i). CPU only; set before the first forward pass.
   */
  hideFirst = false

  constructor(readonly w: Weights) {
    this.cfg = w.config
    this.arch = ARCHS[w.config.arch]
    this.embed = new Rows(this.cfg.nEmbd)
    this.ln_f = new Rows(this.cfg.nEmbd)
  }

  get T() { return this.embed.rows }

  abstract forward(newTokens: number[], tokenIndex: number, settings: SampleSettings, rng: Rng): Generator<Step, number>
  /** residual stream entering layer l (l = nLayer → final residual) */
  abstract residualRows(l: number): Rows
  /** attention probabilities of layer l: [head][position] → row over positions */
  abstract attnProbs(l: number): Float32Array[][]
  /** attention scores (before softmax) of layer l, same layout as attnProbs */
  abstract attnScores(l: number): Float32Array[][]
  /**
   * The cached key and value of position `pos` in layer l, for key/value head g (views, not copies).
   * The key is the one used in the dot product (after RoPE in Llama). null if not computed yet.
   */
  abstract kvAt(l: number, pos: number, g: number): { k: Float32Array; v: Float32Array } | null
  /** The query of head h at position `pos` in layer l, as used in the dot product (after RoPE in Llama; a view). null if not computed. */
  abstract queryAt(l: number, pos: number, h: number): Float32Array | null
  /** key/value head read by query head h (h itself unless the model uses grouped-query attention) */
  kvHeadOf(h: number) { return h }
  /** MLP neuron activations of layer l (after the non-linearity), [T, nInner] */
  abstract mlpActs(l: number): Rows
  /** final normalisation of one or more rows */
  abstract finalNorm(x: Float32Array, n: number, out: Float32Array): void
  /** the normalisation of this architecture without its gain and bias (for edited formulas, variable n) */
  abstract plainNorm(x: Float32Array, n: number, out: Float32Array): void
  /** gain and bias (null in RMSNorm) of the final normalisation */
  abstract finalNormParams(): { g: Float32Array; b: Float32Array | null }
  /** output matrix [nVocab, nEmbd] (tied to the token embedding in both models) */
  abstract outputMatrix(): Float32Array
  /**
   * Head h's share of block l's attention output at position `pos`: its columns of the weighted sum of values times
   * its rows of the output projection, without the bias. Added to `out` (length nEmbd).
   */
  abstract addHeadOutput(l: number, h: number, pos: number, out: Float32Array): void
  /** bias of block l's attention output projection (GPT-2), or null (Llama has none) */
  abstract attnOutBias(l: number): Float32Array | null
  /**
   * The final normalisation, with its scale frozen at the value it has for `x`, as a linear map followed by a dot
   * product with `dir`: norm(x)·dir = x·u + c. Then any part of x (x = Σ parts) contributes part·u to norm(x)·dir.
   */
  abstract finalNormLinear(x: Float32Array, dir: Float32Array): { u: Float32Array; c: number }
  /** MLP output of block l at position pos (view) */
  mlpOutRow(l: number, pos: number) { return this.layerRows(l, 'mlp_proj').row(pos) }

  // ----- edited formulas (Debugger) -----

  /** the compiled edited formula for op `kind` of block `layer` (-1 outside the blocks), or null */
  protected editFn(kind: OpKind, layer: number): Compiled | null {
    return editFor(this.edits, kind, layer)?.fn ?? null
  }

  /**
   * Replace `count` values of `out` by the edited formula: `fill(k, v)` puts the inputs of value k into v, in the
   * order of the op's variable list. A result that is NaN or ±∞ stops the run. Returns false when the op is not edited.
   */
  protected editMap(kind: OpKind, layer: number, out: Float32Array, count: number, fill: (k: number, v: Float64Array) => void): boolean {
    const fn = this.editFn(kind, layer)
    if (!fn) return false
    const v = this.editVars
    for (let k = 0; k < count; k++) {
      fill(k, v)
      const r = fn(v)
      if (!Number.isFinite(r)) throw new FormulaValueError(kind, layer)
      out[k] = r
    }
    return true
  }

  /** Edited linear layer: variables y (the output, bias included) and b (the bias, 0 without one). */
  protected editLinear(kind: OpKind, layer: number, y: Float32Array, n: number, cols: number, b: Float32Array | null): boolean {
    return this.editMap(kind, layer, y, n * cols, (k, v) => { v[0] = y[k]; v[1] = b ? b[k % cols] : 0 })
  }

  /** Edited normalisation: variables x (input), n (normalised, before gain and bias), g (gain), b (bias, GPT-2 only). */
  protected editNorm(kind: OpKind, layer: number, x: Float32Array, n: number, out: Float32Array, g: Float32Array, b: Float32Array | null): boolean {
    if (!this.editFn(kind, layer)) return false
    const d = this.cfg.nEmbd
    const nrm = new Float32Array(n * d)
    this.plainNorm(x, n, nrm)
    return this.editMap(kind, layer, out, n * d, (k, v) => { const j = k % d; v[0] = x[k]; v[1] = nrm[k]; v[2] = g[j]; v[3] = b ? b[j] : 0 })
  }

  /** Edited attention scores of the new rows: variables s (the score Q·K/√d) and d (head size). Masked cells stay −∞. */
  protected editScores(l: number, p0: number, n: number, nHead: number, hd: number, scores: Float32Array[][]): boolean {
    const e = editFor(this.edits, 'scores', l)
    if (!e) return false
    const fn = e.fn
    const v = this.editVars
    v[1] = hd
    for (let h = 0; h < nHead; h++) for (let i = p0; i < p0 + n; i++) {
      if (e.heads && !e.heads.includes(h)) continue
      const row = scores[h][i]
      for (let j = 0; j <= i; j++) {
        v[0] = row[j]
        const r = fn(v)
        if (!Number.isFinite(r)) throw new FormulaValueError('scores', l)
        row[j] = r
      }
    }
    return true
  }

  /** Mark a step whose op ran with the edited formula. */
  protected edited(s: Step, yes: boolean): Step {
    if (yes) { s.edited = true; s.editExpr = editFor(this.edits, s.kind, s.layer)?.expr }
    return s
  }

  /** Embedding of token `tok` at position `pos`, written to out[o … o+d-1]. */
  protected abstract embedOne(tok: number, pos: number, out: Float32Array, o: number): void

  /**
   * Embeddings of tokens that would come next (positions T, T+1, …), with the steering vector added when block 0 is
   * steered (the same values forward() computes), without changing the model. Input of a GPU pass.
   */
  embedRows(newTokens: number[]): Float32Array {
    const d = this.cfg.nEmbd, p0 = this.T
    const e = new Float32Array(newTokens.length * d)
    newTokens.forEach((tok, i) => this.embedOne(tok, p0 + i, e, i * d))
    const st = this.steer
    if (st && st.layer === 0 && st.scale !== 0) {
      for (let i = 0; i < newTokens.length; i++) if (p0 + i > 0) for (let k = 0; k < d; k++) e[i * d + k] += st.scale * st.vector[k]
    }
    return e
  }

  /** Takes the GPU results for a pass over n tokens at p0, if the session prepared them (they are used once). */
  protected takeGpuPass(p0: number, n: number): GpuPass | null {
    const g = this.gpuPass
    this.gpuPass = null
    if (!g) return null
    if (g.p0 !== p0 || g.n !== n) throw new Error(`GPU results are for positions ${g.p0}..${g.p0 + g.n - 1}, not ${p0}..${p0 + n - 1}`)
    return g
  }

  /** First position computed in the same pass as position rows-1; earlier ones came from the cache. */
  newFromFor(rows: number): number {
    if (rows <= 0) return 0
    const pass = this.computedAt[rows - 1]
    let i = rows - 1
    while (i > 0 && this.computedAt[i - 1] === pass) i--
    return i
  }

  protected attnTensor(src: Float32Array[][]): { shape: number[]; data: Float32Array } {
    const H = src.length, T = this.T
    const data = new Float32Array(H * T * T)
    for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) data.set(src[h][i], (h * T + i) * T)
    return { shape: [H, T, T], data }
  }

  /** Step factory shared by the forward passes. */
  protected stepMaker(tokenIndex: number, p0: number, gpu?: GpuPass | null) {
    let index = 0
    let t0 = performance.now()
    const mk = (kind: OpKind, layer: number, shape: number[], data: Float32Array, params: string[], sample?: SampleInfo): Step => {
      const now = performance.now()
      const s: Step = { index: index++, tokenIndex, kind, layer, shape, data, params, sample, newFrom: p0, ms: now - t0 }
      if (gpu) s.gpu = { passMs: gpu.ms }
      t0 = now
      // keep the tensor out of `for … in` so UI frameworks never enumerate millions of values
      Object.defineProperty(s, 'data', { value: data, enumerable: false })
      return s
    }
    const rowStep = (kind: OpKind, layer: number, r: Rows, params: string[]) => mk(kind, layer, [r.rows, r.cols], r.view(), params)
    return { mk, rowStep }
  }

  /** The rows of op `kind` of block l (for patching from another run). */
  abstract layerRows(l: number, kind: 'attn' | 'attn_proj' | 'mlp_proj'): Rows

  /** Copy the new rows (p0 … p0+n-1) of `src` into `dst` (the new rows), all columns or columns c0 … c0+w-1, at one position or all. */
  private copyRows(dst: Float32Array, p0: number, n: number, src: Rows, pos: number | null, c0 = 0, w = src.cols) {
    const C = src.cols
    for (let i = 0; i < n; i++) {
      if (pos !== null && p0 + i !== pos) continue
      if (p0 + i >= src.rows) break // the source run is shorter (tokens generated after the prompt are not patched)
      dst.set(src.data.subarray((p0 + i) * C + c0, (p0 + i) * C + c0 + w), i * C + c0)
    }
  }

  /** Neuron patch: overwrite the patched neurons of block l in the n new rows (width nInner) of the activations. */
  protected patchNeurons(l: number, acts: Float32Array, n: number, nInner: number) {
    const list = this.neuronPatch?.get(l)
    if (!list) return
    for (let i = 0; i < n; i++) for (const { neuron, value } of list) acts[i * nInner + neuron] = value
  }

  /** Ablation of block l's attention output and MLP output: multiply the new rows by the factor and mark the step. Then patching. */
  protected scaleIf(scale: number, rows: Float32Array | null, s: Step): Step {
    if (scale !== 1) {
      // rows null: the GPU already applied the factor, only mark the step
      if (rows) { if (scale === 0) rows.fill(0); else for (let k = 0; k < rows.length; k++) rows[k] *= scale }
      s.off = { all: true, scale }
    }
    // patched runs always run on the CPU (rows is never null there)
    const pt = this.patch
    const kind = s.kind === 'attn_proj' ? 'attn' : s.kind === 'mlp_proj' ? 'mlp' : null
    if (rows && pt && kind && pt.site.kind === kind && pt.site.layer <= s.layer && s.layer <= (pt.upTo ?? pt.site.layer)) {
      this.copyRows(rows, s.newFrom, rows.length / this.cfg.nEmbd, pt.src.layerRows(s.layer, s.kind as 'attn_proj' | 'mlp_proj'), pt.site.pos)
      s.patched = pt.site
    }
    return s
  }

  /** Patching of one head's columns of `attn` in block l (new rows, width W, head size hd); returns the site if patched. */
  protected patchHead(l: number, att: Float32Array, n: number, hd: number): PatchSite | undefined {
    const pt = this.patch
    if (!pt || pt.site.kind !== 'head' || pt.site.layer !== l) return undefined
    this.copyRows(att, this.T - n, n, pt.src.layerRows(l, 'attn'), pt.site.pos, pt.site.head * hd, hd)
    return pt.site
  }

  /** Patching of the residual stream entering block `enters` (new rows of `rows`). */
  private patchResid(enters: number, rows: Float32Array, p0: number, n: number): boolean {
    const pt = this.patch
    if (!pt || pt.site.kind !== 'resid' || pt.site.layer !== enters) return false
    this.copyRows(rows, p0, n, pt.src.residualRows(enters), pt.site.pos)
    return true
  }

  /** If block l is below `resume.below`, copy all its rows from the source run and return true (the block is not computed). */
  protected resumeLayer(l: number, p0: number, n: number): boolean {
    const r = this.resume
    if (!r || l >= r.below) return false
    const mine = this.getLayer(l) as unknown as Record<string, unknown>, src = r.src.getLayer(l) as unknown as Record<string, unknown>
    for (const k of Object.keys(mine)) {
      const a = mine[k], b = src[k]
      if (a instanceof Rows) a.push(n).set((b as Rows).data.subarray(p0 * a.cols, (p0 + n) * a.cols))
      else if (Array.isArray(a)) for (let h = 0; h < a.length; h++) for (let i = p0; i < p0 + n; i++) a[h][i] = (b as Float32Array[][])[h][i]
    }
    const out = this.residualRows(l + 1)
    this.patchResid(l + 1, out.data.subarray(p0 * out.cols, (p0 + n) * out.cols), p0, n)
    return true
  }

  /**
   * Start this (empty) run with the first q positions of `src`, a run of the same tokens: every cache is copied, so
   * the next forward pass only computes positions q and later. Used by patching, where nothing before the patched
   * position can change (attention only looks back).
   */
  copyPrefix(src: LanguageModel, q: number) {
    if (this.T !== 0 || q <= 0) return
    const copy = (a: Rows, b: Rows) => a.push(q).set(b.data.subarray(0, q * a.cols))
    copy(this.embed, src.embed)
    copy(this.ln_f, src.ln_f)
    for (let l = 0; l < this.cfg.nLayer; l++) {
      const mine = this.getLayer(l) as unknown as Record<string, unknown>, from = src.getLayer(l) as unknown as Record<string, unknown>
      for (const k of Object.keys(mine)) {
        const a = mine[k], b = from[k]
        if (a instanceof Rows) copy(a, b as Rows)
        else if (Array.isArray(a)) for (let h = 0; h < a.length; h++) for (let i = 0; i < q; i++) a[h][i] = (b as Float32Array[][])[h][i]
      }
    }
    this.tokens = src.tokens.slice(0, q)
    this.computedAt = src.computedAt.slice(0, q)
  }

  /** The cache of block l (for copying a block from another run). */
  abstract getLayer(l: number): object

  /**
   * Ablation of single heads: multiply each changed head's columns of the new rows of `attn` (width W, head size hd)
   * by its factor. Heads switched off (0) were not computed at all. Returns what to put in the step's `off`.
   */
  protected scaleHeads(l: number, att: Float32Array | null, n: number, W: number, hd: number): Step['off'] {
    const heads = this.ablation.headsIn(l)
    if (!heads.length) return undefined
    const scales = heads.map(h => this.ablation.headScale(l, h))
    heads.forEach((h, i) => {
      const s = scales[i]
      if (s === 0 || !att) return // att null: the GPU already applied the factors
      for (let r = 0; r < n; r++) for (let k = 0; k < hd; k++) att[r * W + h * hd + k] *= s
    })
    return { heads, scales }
  }

  /**
   * Steering: if the residual stream entering block `enters` is steered, add scale × vector to the new rows
   * (positions p0 … p0+n-1, except position 0) of `rows` and mark the step.
   */
  protected steerIf(enters: number, rows: Float32Array | null, p0: number, n: number, s: Step): Step {
    const nz = this.embedNoise
    if (enters === 0 && rows && nz) {
      const d = this.cfg.nEmbd
      for (let i = 0; i < n; i++) {
        const v = nz.get(p0 + i)
        if (v) for (let k = 0; k < d; k++) rows[i * d + k] += v[k]
      }
    }
    if (rows && this.patchResid(enters, rows, p0, n)) s.patched = this.patch!.site
    const st = this.steer
    if (!st || st.layer !== enters || st.scale === 0) return s
    const d = this.cfg.nEmbd, v = st.vector
    // rows null: the GPU already added the vector, only mark the step
    if (rows) for (let i = 0; i < n; i++) {
      if (p0 + i === 0) continue
      const o = i * d
      for (let k = 0; k < d; k++) rows[o + k] += st.scale * v[k]
    }
    s.steered = { scale: st.scale, enters }
    return s
  }

  /** Append token ids and bookkeeping for a new pass. */
  protected addTokens(newTokens: number[], tokenIndex: number) {
    this.tokens.push(...newTokens)
    for (let i = 0; i < newTokens.length; i++) this.computedAt.push(tokenIndex)
  }

  /**
   * Scaled dot-product attention with a causal mask. K/V head of query head h is kvOf(h) (GQA).
   * `pre`: the new rows already computed on the GPU, [H, n, T].
   */
  protected attention(
    p0: number, n: number, nHead: number, hd: number,
    q: (i: number, h: number) => [Float32Array, number],
    k: (j: number, h: number) => [Float32Array, number],
    scores: Float32Array[][], probs: Float32Array[][], pre?: Float32Array,
  ) {
    const scale = 1 / Math.sqrt(hd)
    const T = this.T
    if (pre) {
      for (let h = 0; h < nHead; h++) for (let ii = 0; ii < n; ii++) {
        const row = pre.slice((h * n + ii) * T, (h * n + ii + 1) * T)
        row.fill(-Infinity, p0 + ii + 1) // the GPU leaves masked positions at 0
        scores[h][p0 + ii] = row
      }
    } else for (let h = 0; h < nHead; h++) {
      for (let i = p0; i < p0 + n; i++) {
        const row = new Float32Array(T)
        const [qa, qo] = q(i, h)
        for (let j = 0; j <= i; j++) {
          const [ka, ko] = k(j, h)
          let s = 0
          for (let t = 0; t < hd; t++) s += qa[qo + t] * ka[ko + t]
          row[j] = s * scale
        }
        for (let j = i + 1; j < T; j++) row[j] = -Infinity
        scores[h][i] = row
      }
    }
    // rows of earlier positions need padding to the new width for display
    for (let h = 0; h < nHead; h++) for (let i = 0; i < p0; i++) {
      if (scores[h][i].length < T) {
        const r = new Float32Array(T).fill(-Infinity); r.set(scores[h][i].subarray(0, i + 1)); scores[h][i] = r
        const pr = new Float32Array(T); pr.set(probs[h][i].subarray(0, i + 1)); probs[h][i] = pr
      }
    }
  }

  /**
   * Softmax of the new score rows of block l (or the GPU's results in `pre`). With an edited formula, softmax takes the
   * formula's value of each score. Returns true if edited.
   */
  protected softmaxRows(l: number, p0: number, n: number, nHead: number, scores: Float32Array[][], probs: Float32Array[][], pre?: Float32Array): boolean {
    const T = this.T
    if (pre) {
      for (let h = 0; h < nHead; h++) for (let ii = 0; ii < n; ii++) probs[h][p0 + ii] = pre.slice((h * n + ii) * T, (h * n + ii + 1) * T)
      return false
    }
    const e = editFor(this.edits, 'softmax', l)
    const v = this.editVars
    // hideFirst: queries after the first see positions 1..i only (position 0 keeps weight 0)
    for (let h = 0; h < nHead; h++) for (let i = p0; i < p0 + n; i++) {
      const pr = new Float32Array(this.T)
      const from = this.hideFirst && i > 0 ? 1 : 0
      pr.set(scores[h][i].subarray(from, i + 1), from)
      const fn = e && (!e.heads || e.heads.includes(h)) ? e.fn : null
      if (fn) for (let j = from; j <= i; j++) {
        v[0] = pr[j]
        const r = fn(v)
        if (!Number.isFinite(r)) throw new FormulaValueError('softmax', l)
        pr[j] = r
      }
      softmaxInPlace(pr.subarray(from, i + 1))
      probs[h][i] = pr
    }
    return !!e
  }

  /** Final norm → logits → probabilities → sampled token (the last four ops of every pass). */
  protected *output(p0: number, n: number, settings: SampleSettings, rng: Rng, mk: ReturnType<LanguageModel['stepMaker']>['mk'], normParams: string[], outName: string, gpu?: GpuPass | null): Generator<Step, number> {
    const { nEmbd: d, nVocab, nLayer } = this.cfg
    const xf = this.residualRows(nLayer)
    const lf = this.ln_f.push(n)
    const xin = xf.data.subarray(p0 * d, (p0 + n) * d)
    let lnEdited = false
    if (gpu) lf.set(gpu.ln_f)
    else {
      this.finalNorm(xin, n, lf)
      const fp = this.finalNormParams()
      lnEdited = this.editNorm('ln_f', -1, xin, n, lf, fp.g, fp.b)
    }
    yield this.edited(mk('ln_f', -1, [this.ln_f.rows, d], this.ln_f.view(), normParams), lnEdited)

    const logits = new Float32Array(nVocab)
    let zEdited = false
    if (gpu) logits.set(gpu.logits)
    else {
      unembed(this.ln_f.row(this.T - 1), this.outputMatrix(), nVocab, d, logits)
      zEdited = this.editMap('logits', -1, logits, nVocab, (k, v) => { v[0] = logits[k] })
    }
    Object.defineProperty(this, 'lastLogits', { value: logits, enumerable: false, writable: true, configurable: true })
    yield this.edited(mk('logits', -1, [nVocab], logits, [outName]), zEdited)

    const info = buildDistribution(logits, settings, this.tokens)
    const probsFull = new Float32Array(nVocab)
    info.ids.forEach((id, i) => { if (i < info.kept) probsFull[id] = info.probs[i] })
    yield mk('probs', -1, [nVocab], probsFull, [], info)

    const draw = rng.next()
    const chosen = pickByDraw(info, draw)
    const done: SampleInfo = { ...info, chosen, draw }
    yield mk('sample', -1, [nVocab], probsFull, [], done)
    return chosen
  }

  /** Logit lens: what would the model predict if the residual stream at (layer, pos) went straight to the output? */
  logitLens(layer: number, pos: number, k = 5): { ids: number[]; probs: number[] } {
    const logits = this.logitLensDist(layer, pos)
    const ids = topIndices(logits, k)
    return { ids, probs: ids.map(i => logits[i]) }
  }

  /** The whole distribution the logit lens reads at depth `layer` (0 = embedding) and position `pos` (temperature 1). */
  logitLensDist(layer: number, pos: number): Float32Array {
    const { nEmbd: d, nVocab } = this.cfg
    const x = this.residualRows(layer).row(pos)
    const h = new Float32Array(d)
    this.finalNorm(x, 1, h)
    const logits = new Float32Array(nVocab)
    unembed(h, this.outputMatrix(), nVocab, d, logits)
    softmaxInPlace(logits)
    return logits
  }
}

export class GPT2 extends LanguageModel {
  layers: LayerCache[] = []

  constructor(w: Weights) {
    super(w)
    const d = this.cfg.nEmbd
    for (let l = 0; l < this.cfg.nLayer; l++) {
      this.layers.push({
        ln1: new Rows(d), qkv: new Rows(3 * d), attn: new Rows(d), attn_proj: new Rows(d), resid1: new Rows(d),
        ln2: new Rows(d), mlp_fc: new Rows(4 * d), gelu: new Rows(4 * d), mlp_proj: new Rows(d), resid2: new Rows(d),
        scores: Array.from({ length: this.cfg.nHead }, () => []),
        probs: Array.from({ length: this.cfg.nHead }, () => []),
      })
    }
  }

  residualRows(l: number): Rows {
    return l === 0 ? this.embed : this.layers[l - 1].resid2
  }
  attnProbs(l: number) { return this.layers[l].probs }
  attnScores(l: number) { return this.layers[l].scores }
  kvAt(l: number, pos: number, g: number) {
    const L = this.layers[l], d = this.cfg.nEmbd, hd = d / this.cfg.nHead
    if (pos >= L.qkv.rows) return null
    const r = L.qkv.row(pos)
    return { k: r.subarray(d + g * hd, d + (g + 1) * hd), v: r.subarray(2 * d + g * hd, 2 * d + (g + 1) * hd) }
  }
  queryAt(l: number, pos: number, h: number) {
    const L = this.layers[l], hd = this.cfg.nEmbd / this.cfg.nHead
    if (pos >= L.qkv.rows) return null
    return L.qkv.row(pos).subarray(h * hd, (h + 1) * hd)
  }
  mlpActs(l: number) { return this.layers[l].gelu }
  finalNorm(x: Float32Array, n: number, out: Float32Array) {
    layerNorm(x, n, this.cfg.nEmbd, this.w.get('ln_f.weight').data, this.w.get('ln_f.bias').data, out)
  }
  outputMatrix() { return this.w.get('wte.weight').data }
  private ones: Float32Array | null = null
  private zeros: Float32Array | null = null
  plainNorm(x: Float32Array, n: number, out: Float32Array) {
    const d = this.cfg.nEmbd
    this.ones ??= new Float32Array(d).fill(1)
    this.zeros ??= new Float32Array(d)
    layerNorm(x, n, d, this.ones, this.zeros, out)
  }
  finalNormParams() { return { g: this.w.get('ln_f.weight').data, b: this.w.get('ln_f.bias').data } }
  addHeadOutput(l: number, h: number, pos: number, out: Float32Array) {
    const d = this.cfg.nEmbd, hd = d / this.cfg.nHead
    const att = this.layers[l].attn.row(pos), W = this.w.get(`h.${l}.attn.c_proj.weight`).data
    // Conv1D layout: W[in, out]
    for (let k = h * hd; k < (h + 1) * hd; k++) {
      const a = att[k]
      if (a === 0) continue
      const o = k * d
      for (let j = 0; j < d; j++) out[j] += a * W[o + j]
    }
  }
  attnOutBias(l: number) { return this.w.get(`h.${l}.attn.c_proj.bias`).data }
  finalNormLinear(x: Float32Array, dir: Float32Array) {
    // LayerNorm: ((x − mean(x)) / σ) ⊙ g + b. With v = g ⊙ dir: norm(x)·dir = x·(v − mean(v)) / σ + b·dir
    const d = this.cfg.nEmbd, g = this.w.get('ln_f.weight').data, b = this.w.get('ln_f.bias').data
    let mean = 0
    for (let j = 0; j < d; j++) mean += x[j]
    mean /= d
    let v = 0
    for (let j = 0; j < d; j++) { const t = x[j] - mean; v += t * t }
    const sigma = Math.sqrt(v / d + 1e-5)
    const u = new Float32Array(d)
    let mv = 0, c = 0
    for (let j = 0; j < d; j++) { u[j] = g[j] * dir[j]; mv += u[j]; c += b[j] * dir[j] }
    mv /= d
    for (let j = 0; j < d; j++) u[j] = (u[j] - mv) / sigma
    return { u, c }
  }

  protected embedOne(tok: number, pos: number, out: Float32Array, o: number) {
    const d = this.cfg.nEmbd
    const wte = this.w.get('wte.weight').data, wpe = this.w.get('wpe.weight').data
    for (let j = 0; j < d; j++) out[o + j] = wte[tok * d + j] + wpe[pos * d + j]
  }

  /**
   * Run the network on `newTokens` (appended after the tokens seen so far), yielding after every op.
   * Returns the sampled token id.
   */
  *forward(newTokens: number[], tokenIndex: number, settings: SampleSettings, rng: Rng): Generator<Step, number> {
    const { nLayer, nHead, nEmbd: d } = this.cfg
    const hd = d / nHead
    const w = this.w
    const p0 = this.T
    const n = newTokens.length
    if (p0 + n > this.cfg.nCtx) throw new Error(`Context limit (${this.cfg.nCtx} tokens) reached`)
    const g = this.takeGpuPass(p0, n)
    const { mk, rowStep } = this.stepMaker(tokenIndex, p0, g)

    // Embedding (always on the CPU: it is only a lookup)
    const wte = w.get('wte.weight').data
    const wpe = w.get('wpe.weight').data
    const e = this.embed.push(n)
    for (let i = 0; i < n; i++) {
      const tok = newTokens[i], pos = p0 + i
      for (let j = 0; j < d; j++) e[i * d + j] = wte[tok * d + j] + wpe[pos * d + j]
    }
    const eEdited = this.editMap('embed', -1, e, n * d, (k, v) => { const i = Math.floor(k / d), j = k % d; v[0] = wte[newTokens[i] * d + j]; v[1] = wpe[(p0 + i) * d + j] })
    this.addTokens(newTokens, tokenIndex)
    yield this.steerIf(0, e, p0, n, this.edited(rowStep('embed', -1, this.embed, ['wte.weight', 'wpe.weight']), eEdited))

    for (let l = 0; l < nLayer; l++) {
      if (this.resumeLayer(l, p0, n)) continue
      const L = this.layers[l]
      const P = (s: string) => `h.${l}.${s}`
      const xin = this.residualRows(l)
      const xNew = xin.data.subarray(p0 * d, (p0 + n) * d)
      const G = g?.layers[l]

      // (edited formulas: only on the CPU path; the session never runs an edited model on the GPU)
      let ed = false
      if (G) L.ln1.push(n).set(G.ln1)
      else { const out = L.ln1.push(n), g1 = w.get(P('ln_1.weight')).data, b1 = w.get(P('ln_1.bias')).data
        layerNorm(xNew, n, d, g1, b1, out); ed = this.editNorm('ln1', l, xNew, n, out, g1, b1) }
      yield this.edited(rowStep('ln1', l, L.ln1, [P('ln_1.weight'), P('ln_1.bias')]), ed)

      ed = false
      if (G) L.qkv.push(n).set(G.qkv)
      else { const out = L.qkv.push(n), b = w.get(P('attn.c_attn.bias')).data
        matmulBias(L.ln1.data.subarray(p0 * d), n, d, w.get(P('attn.c_attn.weight')).data, b, 3 * d, out); ed = this.editLinear('qkv', l, out, n, 3 * d, b) }
      yield this.edited(rowStep('qkv', l, L.qkv, [P('attn.c_attn.weight'), P('attn.c_attn.bias')]), ed)

      // scores = q·k / sqrt(hd), only for positions j <= i (causal mask)
      const qkv = L.qkv.data
      this.attention(p0, n, nHead, hd, (i, h) => [qkv, i * 3 * d + h * hd], (j, h) => [qkv, j * 3 * d + d + h * hd], L.scores, L.probs, G?.scores)
      ed = G ? false : this.editScores(l, p0, n, nHead, hd, L.scores)
      { const t = this.attnTensor(L.scores); yield this.edited(mk('scores', l, t.shape, t.data, [P('attn.c_attn.weight')]), ed) }

      ed = this.softmaxRows(l, p0, n, nHead, L.scores, L.probs, G?.probs)
      { const t = this.attnTensor(L.probs); yield this.edited(mk('softmax', l, t.shape, t.data, []), ed) }

      const att = L.attn.push(n)
      att.fill(0)
      const offHeads = this.ablation.offHeadsIn(l)
      if (G) att.set(G.attn)
      else for (let h = 0; h < nHead; h++) for (let ii = 0; ii < n; ii++) {
        if (offHeads.includes(h)) break // head switched off: its 64 columns stay 0
        const i = p0 + ii
        const pr = L.probs[h][i]
        const o = ii * d + h * hd
        for (let j = 0; j <= i; j++) {
          const p = pr[j]
          const vo = j * 3 * d + 2 * d + h * hd
          for (let k = 0; k < hd; k++) att[o + k] += p * qkv[vo + k]
        }
      }
      { const s = rowStep('attn', l, L.attn, []); const off = this.scaleHeads(l, G ? null : att, n, d, hd); if (off) s.off = off; const pt = G ? null : this.patchHead(l, att, n, hd); if (pt) s.patched = pt; yield s }

      const ap = L.attn_proj.push(n)
      ed = false
      if (G) ap.set(G.attn_proj)
      else { const b = w.get(P('attn.c_proj.bias')).data
        matmulBias(att, n, d, w.get(P('attn.c_proj.weight')).data, b, d, ap); ed = this.editLinear('attn_proj', l, ap, n, d, b) }
      yield this.scaleIf(this.ablation.attnScale(l), G ? null : ap, this.edited(rowStep('attn_proj', l, L.attn_proj, [P('attn.c_proj.weight'), P('attn.c_proj.bias')]), ed))

      ed = false
      if (G) L.resid1.push(n).set(G.resid1)
      else { const r = L.resid1.push(n), a = L.attn_proj.data.subarray(p0 * d); for (let k = 0; k < n * d; k++) r[k] = xNew[k] + a[k]
        ed = this.editMap('resid1', l, r, n * d, (k, v) => { v[0] = xNew[k]; v[1] = a[k] }) }
      yield this.edited(rowStep('resid1', l, L.resid1, []), ed)

      ed = false
      if (G) L.ln2.push(n).set(G.ln2)
      else { const x2 = L.resid1.data.subarray(p0 * d), out = L.ln2.push(n), g2 = w.get(P('ln_2.weight')).data, b2 = w.get(P('ln_2.bias')).data
        layerNorm(x2, n, d, g2, b2, out); ed = this.editNorm('ln2', l, x2, n, out, g2, b2) }
      yield this.edited(rowStep('ln2', l, L.ln2, [P('ln_2.weight'), P('ln_2.bias')]), ed)

      ed = false
      if (G) L.mlp_fc.push(n).set(G.mlp_fc)
      else { const out = L.mlp_fc.push(n), b = w.get(P('mlp.c_fc.bias')).data
        matmulBias(L.ln2.data.subarray(p0 * d), n, d, w.get(P('mlp.c_fc.weight')).data, b, 4 * d, out); ed = this.editLinear('mlp_fc', l, out, n, 4 * d, b) }
      yield this.edited(rowStep('mlp_fc', l, L.mlp_fc, [P('mlp.c_fc.weight'), P('mlp.c_fc.bias')]), ed)

      ed = false
      if (G) L.gelu.push(n).set(G.gelu)
      else { const g = L.gelu.push(n), f = L.mlp_fc.data.subarray(p0 * 4 * d); for (let k = 0; k < n * 4 * d; k++) g[k] = gelu(f[k])
        ed = this.editMap('gelu', l, g, n * 4 * d, (k, v) => { v[0] = f[k] }); this.patchNeurons(l, g, n, 4 * d) }
      yield this.edited(rowStep('gelu', l, L.gelu, []), ed)

      const mp = L.mlp_proj.push(n)
      ed = false
      if (G) mp.set(G.mlp_proj)
      else { const b = w.get(P('mlp.c_proj.bias')).data
        matmulBias(L.gelu.data.subarray(p0 * 4 * d), n, 4 * d, w.get(P('mlp.c_proj.weight')).data, b, d, mp); ed = this.editLinear('mlp_proj', l, mp, n, d, b) }
      yield this.scaleIf(this.ablation.mlpScale(l), G ? null : mp, this.edited(rowStep('mlp_proj', l, L.mlp_proj, [P('mlp.c_proj.weight'), P('mlp.c_proj.bias')]), ed))

      const r2 = L.resid2.push(n)
      ed = false
      if (G) r2.set(G.resid2)
      else { const a = L.resid1.data.subarray(p0 * d), m = L.mlp_proj.data.subarray(p0 * d); for (let k = 0; k < n * d; k++) r2[k] = a[k] + m[k]
        ed = this.editMap('resid2', l, r2, n * d, (k, v) => { v[0] = a[k]; v[1] = m[k] }) }
      yield this.steerIf(l + 1, G ? null : r2, p0, n, this.edited(rowStep('resid2', l, L.resid2, []), ed))
    }

    return yield* this.output(p0, n, settings, rng, mk, ['ln_f.weight', 'ln_f.bias'], 'wte.weight', g)
  }

  getLayer(l: number) { return this.layers[l] }
  layerRows(l: number, kind: 'attn' | 'attn_proj' | 'mlp_proj') { return this.layers[l][kind] }
}

/**
 * Lower the logits of tokens that already appear in `context` (the prompt and the tokens generated so far):
 * a positive logit is divided by the penalty and a negative one multiplied by it, so with a penalty above 1 the token
 * always becomes less likely (the rule of Keskar et al. 2019, as used by Hugging Face transformers).
 * Returns a new array and the set of penalised ids; the input is left as it is.
 */
export function applyRepetitionPenalty(logits: Float32Array, context: readonly number[], penalty: number): { logits: Float32Array; seen: Set<number> } {
  const out = Float32Array.from(logits)
  const seen = new Set<number>()
  for (const id of context) {
    if (id < 0 || id >= out.length || seen.has(id)) continue
    seen.add(id)
    out[id] = out[id] > 0 ? out[id] / penalty : out[id] * penalty
  }
  return { logits: out, seen }
}

/** softmax at temperature 1 of the given ids, normalised over the whole vocabulary */
function probsOf(logits: Float32Array, ids: number[]): number[] {
  let m = -Infinity
  for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i]
  let z = 0
  for (let i = 0; i < logits.length; i++) z += Math.exp(logits[i] - m)
  return ids.map(i => Math.exp(logits[i] - m) / z)
}

/** The penalised tokens whose temperature-1 probability changed most, largest change first. */
function penaltyTop(before: Float32Array, after: Float32Array, seen: Set<number>, n = 5): { id: number; before: number; after: number }[] {
  const ids = [...seen]
  const pb = probsOf(before, ids), pa = probsOf(after, ids)
  return ids.map((id, i) => ({ id, before: pb[i], after: pa[i] }))
    .sort((a, b) => Math.abs(b.before - b.after) - Math.abs(a.before - a.after))
    .slice(0, n)
}

/** Repetition penalty → temperature → softmax → top-k → top-p (nucleus). Returns sorted candidates. */
/** The candidate a draw r in [0, 1) picks: the first kept candidate whose cumulative probability passes r
 *  (the top candidate at temperature 0, or if rounding leaves r past the last share). */
export function pickByDraw(info: SampleInfo, draw: number): number {
  if (info.temperature > 0) {
    let acc = 0
    for (let i = 0; i < info.kept; i++) { acc += info.probs[i]; if (draw < acc) return info.ids[i] }
  }
  return info.ids[0]
}

export function buildDistribution(modelLogits: Float32Array, s: SampleSettings, context: readonly number[] = []): SampleInfo {
  const V = modelLogits.length
  const penalty = s.repetitionPenalty ?? 1
  const pen = penalty !== 1 && penalty > 0 ? applyRepetitionPenalty(modelLogits, context, penalty) : null
  const logits = pen ? pen.logits : modelLogits
  const K = Math.min(s.topK > 0 ? s.topK : V, V)
  const showN = Math.max(K, 50)
  // candidates are ranked by the logits sampling uses (after the penalty)
  const ids = topIndices(logits, Math.min(showN, V))
  // raw probabilities (temperature 1) of the model, before the penalty
  const rawProbs = probsOf(modelLogits, ids)
  const extra = pen ? { penalizedProbs: probsOf(logits, ids), penalized: ids.map(i => pen.seen.has(i)), penalizedCount: pen.seen.size, penaltyTop: penaltyTop(modelLogits, logits, pen.seen) } : {}
  const head = { temperature: s.temperature, topK: s.topK, topP: s.topP, repetitionPenalty: penalty }

  if (s.temperature <= 0) {
    return { ...head, ids, probs: ids.map((_, i) => (i === 0 ? 1 : 0)), rawProbs, ...extra, kept: 1 }
  }
  let m = -Infinity
  for (let i = 0; i < V; i++) if (logits[i] > m) m = logits[i]
  const t = s.temperature
  const scaled = ids.slice(0, K).map(i => (logits[i] - m) / t)
  const mx = Math.max(...scaled)
  const ex = scaled.map(v => Math.exp(v - mx))
  let sum = ex.reduce((a, b) => a + b, 0)
  let probs = ex.map(v => v / sum)
  let kept = probs.length
  if (s.topP > 0 && s.topP < 1) {
    let acc = 0
    for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (acc >= s.topP) { kept = i + 1; break } }
    sum = probs.slice(0, kept).reduce((a, b) => a + b, 0)
    probs = probs.map((p, i) => (i < kept ? p / sum : 0))
  }
  const all = ids.map((_, i) => (i < probs.length ? probs[i] : 0))
  return { ...head, ids, probs: all, rawProbs, ...extra, kept }
}
