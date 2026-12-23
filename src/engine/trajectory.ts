// Residual-stream trajectories (Experiment page). The residual stream of a token is one vector per block boundary
// (embedding, after block 0, …, after the last block). Principal component analysis finds the three directions in
// which these vectors vary most, and projecting onto them draws each token's path through the blocks as a line in
// 3D. Each point also gets the logit lens's top token, so the block where the prediction turns into the answer can
// be seen on the path. Two prompts can be projected onto the same axes to compare their paths.
//
// The vectors grow a lot from block to block, so by default they go through the final normalisation first (the same
// space the logit lens reads); the raw vectors can be used instead. The axes are whatever the data varies along most:
// they have no fixed meaning.

import { mulberry32, softmaxInPlace, topIndices, unembed, type LanguageModel } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { drive, Cancelled, type Control } from './compare'
import type { DirHandoff } from './direction'

export interface TrajSettings {
  /** one or two prompts */
  prompts: number[][]
  /** the last token of each prompt, or every token of the first prompt */
  which: 'last' | 'all'
  normalized: boolean
}

export interface TrajPoint {
  prompt: number
  pos: number
  /** block boundary: 0 = embedding, l = after block l − 1 */
  layer: number
  xyz: [number, number, number]
  /** 1 − cosine to the point of the previous block (full space), NaN for the embedding */
  turn: number
  /** logit lens top token and its probability (only for the last token of each prompt) */
  lens: { id: number; p: number } | null
}

export interface TrajResult {
  settings: TrajSettings
  points: TrajPoint[]
  /** share of the variance each of the three axes explains */
  explained: [number, number, number]
  /**
   * A direction from the Direction tab drawn over the paths: its two group centres (at its own boundary) in the same
   * three axes, and every point's side of the direction of its boundary (−1 = B's centre, +1 = A's centre).
   */
  dir: { label: string; nameA: string; nameB: string; layer: number; a: [number, number, number]; b: [number, number, number]; side: number[] } | null
  ms: number
}

const greedy = { temperature: 0, topK: 0, topP: 1 }

/** Top `k` principal directions of the rows of X (n × d, already centred), by power iteration with deflation. */
export function principalAxes(X: Float32Array, n: number, d: number, k: number, iters = 60): { axes: Float32Array[]; vars: number[] } {
  const rng = mulberry32(7)
  const axes: Float32Array[] = [], vars: number[] = []
  const Xv = new Float64Array(n)
  for (let c = 0; c < k; c++) {
    let v = new Float32Array(d)
    for (let j = 0; j < d; j++) v[j] = rng.next() - 0.5
    let lambda = 0
    for (let it = 0; it < iters; it++) {
      // remove the directions found so far
      for (const a of axes) { let s = 0; for (let j = 0; j < d; j++) s += v[j] * a[j]; for (let j = 0; j < d; j++) v[j] -= s * a[j] }
      for (let i = 0; i < n; i++) { let s = 0; const o = i * d; for (let j = 0; j < d; j++) s += X[o + j] * v[j]; Xv[i] = s }
      const w = new Float32Array(d)
      for (let i = 0; i < n; i++) { const a = Xv[i], o = i * d; if (a !== 0) for (let j = 0; j < d; j++) w[j] += a * X[o + j] }
      let nrm = 0
      for (let j = 0; j < d; j++) nrm += w[j] * w[j]
      nrm = Math.sqrt(nrm)
      if (nrm < 1e-12) break
      lambda = nrm
      for (let j = 0; j < d; j++) w[j] /= nrm
      v = w
    }
    axes.push(v)
    vars.push(lambda / Math.max(1, n - 1))
  }
  return { axes, vars }
}

export async function trajectories(weights: Weights, s: TrajSettings, ctl: Control, dir: DirHandoff | null = null): Promise<TrajResult> {
  const t0 = performance.now()
  const prompts = s.prompts.filter(p => p.length > 0)
  if (!prompts.length) throw new Error('The prompt is empty')
  const runs: LanguageModel[] = []
  for (let i = 0; i < prompts.length; i++) {
    ctl.onProgress?.('Running the prompts', i, prompts.length)
    const m = createModel(weights)
    await drive(m.forward(prompts[i], 0, greedy, mulberry32(0)), ctl)
    runs.push(m)
  }
  const { nLayer, nEmbd: d, nVocab } = runs[0].cfg
  // which tokens: the last of each prompt, or every token of the first
  const picks: { prompt: number; pos: number }[] = s.which === 'all'
    ? prompts[0].map((_, pos) => ({ prompt: 0, pos }))
    : prompts.map((p, prompt) => ({ prompt, pos: p.length - 1 }))
  const n = picks.length * (nLayer + 1)
  const X = new Float32Array(n * d)
  const tmp = new Float32Array(d)
  const meta: { prompt: number; pos: number; layer: number }[] = []
  for (const pk of picks) for (let l = 0; l <= nLayer; l++) {
    const x = runs[pk.prompt].residualRows(l).row(pk.pos)
    const o = meta.length * d
    if (s.normalized) { runs[pk.prompt].finalNorm(x, 1, tmp); X.set(tmp, o) } else X.set(x, o)
    meta.push({ ...pk, layer: l })
  }
  // centre, and keep the total variance for the explained shares
  const mean = new Float64Array(d)
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += X[i * d + j]
  for (let j = 0; j < d; j++) mean[j] /= n
  const C = new Float32Array(n * d)
  let totalVar = 0
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) { const t = X[i * d + j] - mean[j]; C[i * d + j] = t; totalVar += t * t }
  totalVar /= Math.max(1, n - 1)
  ctl.onProgress?.('Finding the main directions', 0, 1)
  await new Promise(r => setTimeout(r, 0))
  if (ctl.cancelled) throw new Cancelled()
  const { axes, vars } = principalAxes(C, n, d, 3)
  const points: TrajPoint[] = meta.map((mt, i) => {
    const xyz = axes.map(a => { let s2 = 0; const o = i * d; for (let j = 0; j < d; j++) s2 += C[o + j] * a[j]; return s2 }) as [number, number, number]
    while (xyz.length < 3) xyz.push(0)
    let turn = NaN
    if (mt.layer > 0) {
      const a = X.subarray(i * d, (i + 1) * d), b = X.subarray((i - 1) * d, i * d)
      let ab = 0, aa = 0, bb = 0
      for (let j = 0; j < d; j++) { ab += a[j] * b[j]; aa += a[j] * a[j]; bb += b[j] * b[j] }
      turn = 1 - ab / Math.max(1e-12, Math.sqrt(aa * bb))
    }
    return { ...mt, xyz, turn, lens: null }
  })
  // logit lens on the last token of each prompt (unembedding is the costly part, so not on every token)
  const lensTargets = points.filter(pt => pt.pos === prompts[pt.prompt].length - 1)
  const logits = new Float32Array(nVocab)
  for (let i = 0; i < lensTargets.length; i++) {
    const pt = lensTargets[i]
    ctl.onProgress?.('Logit lens', i, lensTargets.length)
    const m = runs[pt.prompt]
    m.finalNorm(m.residualRows(pt.layer).row(pt.pos), 1, tmp)
    unembed(tmp, m.outputMatrix(), nVocab, d, logits)
    softmaxInPlace(logits)
    const id = topIndices(logits, 1)[0]
    pt.lens = { id, p: logits[id] }
    if ((i & 3) === 3) { await new Promise(r => setTimeout(r, 0)); if (ctl.cancelled) throw new Cancelled() }
  }
  const ex = vars.map(v => (totalVar > 0 ? v / totalVar : 0))
  while (ex.length < 3) ex.push(0)
  let over: TrajResult['dir'] = null
  if (dir && dir.meanA.length === d && dir.sides.length === nLayer + 1) {
    // the group centres go through the same steps as the points: final norm (if on), centring, the three axes
    const place = (v: Float32Array) => {
      let x = v
      if (s.normalized) { runs[0].finalNorm(v, 1, tmp); x = tmp }
      return axes.map(a => { let s2 = 0; for (let j = 0; j < d; j++) s2 += (x[j] - mean[j]) * a[j]; return s2 }).concat([0, 0, 0]).slice(0, 3) as [number, number, number]
    }
    over = {
      label: dir.label, nameA: dir.nameA, nameB: dir.nameB, layer: dir.layer, a: place(dir.meanA), b: place(dir.meanB),
      side: points.map(pt => {
        // as sideOf in direction.ts (not imported, to keep the two modules free of a cycle)
        const sd = dir.sides[pt.layer], row = runs[pt.prompt].residualRows(pt.layer).row(pt.pos)
        if (!sd || sd.half <= 0) return 0
        let p = 0
        for (let j = 0; j < d; j++) p += row[j] * sd.u[j]
        return (p - sd.mid) / sd.half
      }),
    }
  }
  return { settings: s, points, explained: ex as [number, number, number], dir: over, ms: performance.now() - t0 }
}
