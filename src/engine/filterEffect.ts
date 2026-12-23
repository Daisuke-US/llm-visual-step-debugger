// Which parts ("filters") of the network made the output word: Filter view, "colour by effect".
//
// 1. Direct logit attribution (DLA). The residual stream at the last position is a sum: embedding + every block's
//    attention output + every block's MLP output (+ a steering vector, if any). The final norm divides by a scale
//    that depends on the whole vector; with that scale frozen at its value in this run, the norm is linear, so the
//    target's logit splits exactly into one number per part plus a constant (GPT-2's final-norm bias):
//
//        part's score = (part's output, centred for LayerNorm, ÷ scale × γ) · u
//
//    u is the target's output row minus the mean row of all tokens (a push shared by every token does not change any
//    probability), or minus another token's row ("why A rather than B"). The scores add up to
//    logit(A) − mean logit, or logit(A) − logit(B). Heads split the attention output further: head h's share is its
//    columns of `attn` times its rows of the output projection; the projection's bias (GPT-2) is listed apart.
//    Uses only rows the run already cached: no extra forward pass.
//
// 2. Switching a part off to check ("ablation"). DLA counts only what a part adds directly to the end; a part that
//    prepares something for a later part is missed. So a part's output is replaced at every position, by 0 or by its
//    mean over the positions of the run, and the network is run again on the same tokens: the blocks before the
//    part are copied from the run (they cannot change), the rest are computed again. The result is the target's
//    probability (temperature 1) and the same logit difference as the DLA.

import { Ablation } from './ablation'
import { mulberry32, Rows, type LanguageModel, type PatchSite, type PatchSource, type Step } from './model'
import { createModel } from './session'

/** A part of the network the Filter view colours and can switch off: a block's attention or MLP output, or one head. */
export type PartRef = { kind: 'attn' | 'mlp'; layer: number } | { kind: 'head'; layer: number; head: number }

/** What the scores are measured against: the target token alone (vs the mean of all tokens), or vs another token. */
export interface Target { id: number; vs: number | null }

export interface Attribution {
  target: Target
  /** embedding (token + position vector in GPT-2) */
  embed: number
  /** per block: attention output, MLP output */
  attn: number[]
  mlp: number[]
  /** per block and head (the heads plus headBias give attn) */
  heads: number[][]
  /** per block: attention output projection's bias (GPT-2; 0 in SmolLM2) */
  headBias: number[]
  /** steering vector added in this run (0 without steering) */
  steer: number
  /** final-norm bias (GPT-2; 0 in SmolLM2) */
  constant: number
  /** sum of every score above */
  total: number
  /** the logit difference computed directly from the output: total should equal it */
  actual: number
  /** largest |score| of the embedding, attention and MLP outputs (for colour strength) */
  max: number
}

const meanRows = new WeakMap<Float32Array, Float32Array>()

/** Mean row of the output matrix [nVocab, d], cached per matrix. */
function meanRow(U: Float32Array, V: number, d: number): Float32Array {
  let m = meanRows.get(U)
  if (!m) {
    const acc = new Float64Array(d)
    for (let v = 0; v < V; v++) { const o = v * d; for (let j = 0; j < d; j++) acc[j] += U[o + j] }
    m = Float32Array.from(acc, x => x / V)
    meanRows.set(U, m)
  }
  return m
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>, n = a.length) => { let s = 0; for (let i = 0; i < n; i++) s += a[i] * b[i]; return s }

/** Direction u in output space: target row minus the mean row, or minus the other token's row. */
function targetDir(model: LanguageModel, t: Target): Float32Array {
  const { nEmbd: d, nVocab: V } = model.cfg
  const U = model.outputMatrix()
  const base = t.vs === null ? meanRow(U, V, d) : U.subarray(t.vs * d, (t.vs + 1) * d)
  const u = new Float32Array(d)
  for (let j = 0; j < d; j++) u[j] = U[t.id * d + j] - base[j]
  return u
}

/**
 * The final norm at the last position as a linear map with its scale frozen: a part's score is its output · w.
 * Returns w and the constant (GPT-2's bias · u).
 */
function readout(model: LanguageModel, u: Float32Array): { w: Float32Array; constant: number } {
  const { nEmbd: d, nLayer } = model.cfg
  const x = model.residualRows(nLayer).row(model.T - 1)
  const gpt2 = model.arch.id === 'gpt2'
  const g = model.w.get(gpt2 ? 'ln_f.weight' : 'norm.weight').data
  let inv: number
  if (gpt2) {
    let mean = 0
    for (let j = 0; j < d; j++) mean += x[j]
    mean /= d
    let v = 0
    for (let j = 0; j < d; j++) { const t = x[j] - mean; v += t * t }
    inv = 1 / Math.sqrt(v / d + 1e-5)
  } else inv = 1 / Math.sqrt(dot(x, x) / d + model.cfg.eps)
  const w = new Float32Array(d)
  for (let j = 0; j < d; j++) w[j] = inv * g[j] * u[j]
  if (gpt2) {
    // LayerNorm subtracts the mean of the vector: (c − mean(c)) · r = c · (r − mean(r))
    let m = 0
    for (let j = 0; j < d; j++) m += w[j]
    m /= d
    for (let j = 0; j < d; j++) w[j] -= m
  }
  const constant = gpt2 ? dot(model.w.get('ln_f.bias').data, u) : 0
  return { w, constant }
}

/** Weight name and layout of block l's attention output projection. */
function outProj(model: LanguageModel, l: number): { W: Float32Array; bias: Float32Array | null; inDim: number; inOut: boolean } {
  const d = model.cfg.nEmbd
  if (model.arch.id === 'gpt2') return { W: model.w.get(`h.${l}.attn.c_proj.weight`).data, bias: model.w.get(`h.${l}.attn.c_proj.bias`).data, inDim: d, inOut: true }
  const W = model.w.get(`layers.${l}.self_attn.o_proj.weight`).data
  return { W, bias: null, inDim: W.length / d, inOut: false }
}

/** The run has reached the output of the current token (logits computed): DLA can be read. */
export function ready(steps: Step[]): boolean {
  return steps.some(s => s.kind === 'logits')
}

/** Direct logit attribution of every part for the target, at the last position of the run. */
export function attribute(model: LanguageModel, target: Target): Attribution {
  const { nEmbd: d, nLayer, nHead } = model.cfg
  const last = model.T - 1
  const u = targetDir(model, target)
  const { w, constant } = readout(model, u)

  const embed = dot(model.embed.row(last), w)
  const attn: number[] = [], mlp: number[] = [], heads: number[][] = [], headBias: number[] = []
  for (let l = 0; l < nLayer; l++) {
    attn.push(dot(model.layerRows(l, 'attn_proj').row(last), w))
    mlp.push(dot(model.layerRows(l, 'mlp_proj').row(last), w))
    // heads: v = W_O · w (one number per column of `attn`), then head h = its columns of the attn row · v
    const { W, bias, inDim, inOut } = outProj(model, l)
    const v = new Float32Array(inDim)
    if (inOut) for (let k = 0; k < inDim; k++) v[k] = dot(W.subarray(k * d, (k + 1) * d), w)
    else for (let j = 0; j < d; j++) { const wj = w[j], o = j * inDim; if (wj !== 0) for (let k = 0; k < inDim; k++) v[k] += W[o + k] * wj }
    const row = model.layerRows(l, 'attn').row(last)
    const hd = inDim / nHead
    const s = model.ablation.attnScale(l)
    const hs: number[] = []
    for (let h = 0; h < nHead; h++) { let a = 0; for (let k = h * hd; k < (h + 1) * hd; k++) a += row[k] * v[k]; hs.push(a * s) }
    heads.push(hs)
    headBias.push(bias ? dot(bias, w) * s : 0)
  }
  const st = model.steer
  const steer = st && st.scale !== 0 && last > 0 ? st.scale * dot(st.vector, w) : 0

  let total = embed + steer + constant
  for (let l = 0; l < nLayer; l++) total += attn[l] + mlp[l]

  // the same difference read straight from the output (final norm, then the two rows / the mean row)
  const h = new Float32Array(d)
  model.finalNorm(model.residualRows(nLayer).row(last), 1, h)
  const actual = dot(h, u)

  let max = Math.abs(embed)
  for (let l = 0; l < nLayer; l++) max = Math.max(max, Math.abs(attn[l]), Math.abs(mlp[l]))
  return { target, embed, attn, mlp, heads, headBias, steer, constant, total, actual, max: max || 1 }
}

/** Score of one part in an attribution. */
export function scoreOf(a: Attribution, p: PartRef): number {
  if (p.kind === 'head') return a.heads[p.layer][p.head]
  return p.kind === 'attn' ? a.attn[p.layer] : a.mlp[p.layer]
}

/** Below this share of the largest |score| a part counts as "hardly involved". */
export const NEGLIGIBLE = 0.1

/** Parts sorted by score, largest first. */
export function ranked(a: Attribution): { part: PartRef; score: number }[] {
  const out: { part: PartRef; score: number }[] = []
  a.attn.forEach((s, l) => out.push({ part: { kind: 'attn', layer: l }, score: s }))
  a.mlp.forEach((s, l) => out.push({ part: { kind: 'mlp', layer: l }, score: s }))
  return out.sort((x, y) => y.score - x.score)
}

// ---------- switching a part off ----------

export type OffMode = 'zero' | 'mean'

/** What replaces the part: zeros, or its mean over the positions of the run (the first position, whose values are often extreme, is left out when there are others). */
export function replacement(model: LanguageModel, part: PartRef, mode: OffMode): Float32Array {
  const rows = model.layerRows(part.layer, part.kind === 'attn' ? 'attn_proj' : part.kind === 'mlp' ? 'mlp_proj' : 'attn')
  const hd = part.kind === 'head' ? rows.cols / model.cfg.nHead : rows.cols
  const at = part.kind === 'head' ? part.head * hd : 0
  const v = new Float32Array(hd)
  if (mode === 'zero') return v
  const from = rows.rows > 1 ? 1 : 0
  for (let i = from; i < rows.rows; i++) { const o = i * rows.cols + at; for (let k = 0; k < hd; k++) v[k] += rows.data[o + k] }
  const n = rows.rows - from
  for (let k = 0; k < hd; k++) v[k] /= n
  return v
}

/** The target's probability (temperature 1) and logit difference in a vector of logits. */
export function readLogits(logits: Float32Array, t: Target): { p: number; diff: number } {
  let m = -Infinity
  for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i]
  let z = 0, sum = 0
  for (let i = 0; i < logits.length; i++) { z += Math.exp(logits[i] - m); sum += logits[i] }
  const p = Math.exp(logits[t.id] - m) / z
  const diff = logits[t.id] - (t.vs === null ? sum / logits.length : logits[t.vs])
  return { p, diff }
}

export interface CheckResult { part: PartRef; p: number; diff: number; ms: number }

export interface CheckControl {
  cancelled: boolean
  onProgress?: (done: number, total: number) => void
}

const SLICE_MS = 30
const tick = () => new Promise(r => setTimeout(r, 0))

/**
 * The rows a switched-off part gets, as an activation-patching source: the replacement vector in every row (for a
 * head, in that head's columns of `attn`).
 */
function fixedSource(model: LanguageModel, part: PartRef, vector: Float32Array): PatchSource {
  const kind = part.kind === 'attn' ? 'attn_proj' : part.kind === 'mlp' ? 'mlp_proj' : 'attn'
  const cols = model.layerRows(part.layer, kind).cols, T = model.T
  const at = part.kind === 'head' ? part.head * vector.length : 0
  const rows = new Rows(cols, Math.max(1, T))
  const data = rows.push(T)
  for (let i = 0; i < T; i++) data.set(vector, i * cols + at)
  return { layerRows: () => rows, residualRows: l => model.residualRows(l) }
}

/** Run the network again with one part replaced; blocks before it are copied from `model`. */
export function recompute(model: LanguageModel, part: PartRef, mode: OffMode): Generator<Step, number> {
  const m = createModel(model.w, model.ablation ?? Ablation.none, model.steer)
  const site: PatchSite = part.kind === 'head' ? { kind: 'head', layer: part.layer, head: part.head, pos: null } : { kind: part.kind, layer: part.layer, pos: null }
  m.resume = { src: model, below: part.layer }
  m.patch = { site, src: fixedSource(model, part, replacement(model, part, mode)) }
  const g = m.forward(model.tokens.slice(), 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(1))
  // the caller reads the logits from the model when the generator is done
  ;(g as Generator<Step, number> & { model?: LanguageModel }).model = m
  return g
}

/** Switch each part off in turn and read the target's probability; yields to the browser between slices. */
export async function checkParts(model: LanguageModel, parts: PartRef[], mode: OffMode, target: Target, ctl: CheckControl): Promise<CheckResult[]> {
  const out: CheckResult[] = []
  let t = performance.now()
  for (let i = 0; i < parts.length; i++) {
    const t0 = performance.now()
    const g = recompute(model, parts[i], mode)
    for (let r = g.next(); !r.done; r = g.next()) {
      if (performance.now() - t > SLICE_MS) {
        await tick()
        if (ctl.cancelled) return out
        t = performance.now()
      }
    }
    const m = (g as Generator<Step, number> & { model: LanguageModel }).model
    out.push({ part: parts[i], ...readLogits(m.lastLogits!, target), ms: performance.now() - t0 })
    ctl.onProgress?.(i + 1, parts.length)
  }
  return out
}

/**
 * Verdict on a checked part, from its DLA share and how the target's probability changed. The change is read as a
 * ratio, so a word that had only a few percent is judged the same way as one at 60%: falling to 2/3 or less = the
 * part helped; rising 1.5× or more = it was pushing the word down.
 */
export type Verdict = 'helped' | 'hurt' | 'indirect' | 'none'
export const CHANGE_RATIO = 1.5
export function verdict(score: number, max: number, pBase: number, pOff: number): Verdict {
  const r = pOff / Math.max(pBase, 1e-12)
  if (r <= 1 / CHANGE_RATIO) return Math.abs(score) < NEGLIGIBLE * max ? 'indirect' : 'helped'
  if (r >= CHANGE_RATIO) return 'hurt'
  return 'none'
}
