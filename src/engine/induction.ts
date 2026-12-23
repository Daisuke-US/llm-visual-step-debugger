// Induction heads (Experiment page; Olsson et al. 2022, "In-context Learning and Induction Heads").
//
// A random sequence of tokens is fed twice in a row (after a beginning-of-text token). The first copy cannot be
// predicted, so the loss there stays high; in the second copy the model can look back at the first one and copy
// what came next, so the loss drops. Heads that do this attend, from token A in the second copy, to the token that
// followed A in the first copy (n − 1 positions back): that attention, averaged over the second copy, is the
// head's induction score. Previous-token heads (attention to the position just before) are the other half of the
// circuit, so their score is computed too.

import { mulberry32, type LanguageModel } from './model'
import { createModel } from './session'
import { Ablation } from './ablation'
import type { Weights } from './weights'
import { drive, Cancelled, type Control } from './compare'

export interface InductionSettings {
  /** length of the random sequence (it is fed twice) */
  length: number
  seed: number
}

export interface InductionResult {
  settings: InductionSettings
  /** the whole input: [bos?, r1 … rn, r1 … rn] */
  tokens: number[]
  /** index of the first token of the first copy (1 with a beginning-of-text token, else 0) */
  start: number
  /** loss (−log p of the actual next token, nats) for each position that has a next token, by the position it predicts */
  loss: number[]
  meanFirst: number
  meanSecond: number
  /** [block][head] */
  induction: number[][]
  prevToken: number[][]
  /** the run, for the attention of any head (3D arcs) */
  model: LanguageModel
  ms: number
}

/** Random token ids that are ordinary text pieces: skip the first ids (specials, bytes) and the last ones. */
export function randomTokens(nVocab: number, n: number, seed: number): number[] {
  const rng = mulberry32(seed)
  const lo = Math.min(1000, Math.floor(nVocab / 10)), hi = nVocab - Math.min(1000, Math.floor(nVocab / 10))
  const out: number[] = []
  while (out.length < n) {
    const id = lo + Math.floor(rng.next() * (hi - lo))
    if (!out.includes(id)) out.push(id)
  }
  return out
}

/** `ablation` switches parts off for the run (to see the loss of the second copy rise when an induction head is off). */
export async function inductionTest(weights: Weights, s: InductionSettings, bos: number | null, ctl: Control, ablation: Ablation = Ablation.none): Promise<InductionResult> {
  const t0 = performance.now()
  const m = createModel(weights, ablation)
  const { nLayer, nHead, nVocab, nCtx } = m.cfg
  const start = bos === null ? 0 : 1
  const n = Math.max(2, Math.min(Math.floor((nCtx - start) / 2), Math.round(s.length)))
  const seq = randomTokens(nVocab, n, s.seed)
  const tokens = [...(bos === null ? [] : [bos]), ...seq, ...seq]
  ctl.onProgress?.('Running the repeated sequence', 0, 1)
  await drive(m.forward(tokens, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)

  // loss at each position: the distribution after position i predicts token i + 1
  const { nEmbd: d } = m.cfg
  const x = m.residualRows(nLayer)
  const h = new Float32Array(d)
  const W = m.outputMatrix()
  const loss: number[] = []
  for (let i = start; i < tokens.length - 1; i++) {
    m.finalNorm(x.row(i), 1, h)
    // log-softmax of one entry without keeping the whole distribution
    let mx = -Infinity
    const lg = new Float32Array(nVocab)
    for (let v = 0; v < nVocab; v++) { let s2 = 0; const o = v * d; for (let j = 0; j < d; j++) s2 += h[j] * W[o + j]; lg[v] = s2; if (s2 > mx) mx = s2 }
    let z = 0
    for (let v = 0; v < nVocab; v++) z += Math.exp(lg[v] - mx)
    loss.push(-(lg[tokens[i + 1]] - mx - Math.log(z)))
    if ((i & 3) === 3) { ctl.onProgress?.('Measuring the loss', i - start, tokens.length - 1 - start); await new Promise(r => setTimeout(r, 0)); if (ctl.cancelled) throw new Cancelled() }
  }
  // loss[k] predicts position start + k + 1: the first copy's predictions are k = 0 … n − 2, the second copy's k = n … 2n − 2
  const avg = (a: number[]) => (a.length ? a.reduce((p, q) => p + q, 0) / a.length : NaN)
  const meanFirst = avg(loss.slice(0, n - 1)), meanSecond = avg(loss.slice(n, 2 * n - 1))

  const induction: number[][] = [], prevToken: number[][] = []
  const second0 = start + n // first position of the second copy
  for (let l = 0; l < nLayer; l++) {
    const probs = m.attnProbs(l)
    const ind: number[] = [], prev: number[] = []
    for (let hh = 0; hh < nHead; hh++) {
      let si = 0, sp = 0, cnt = 0
      // from the second copy's token k (position second0 + k) to the first copy's token k + 1 (position start + k + 1)
      for (let i = second0; i < tokens.length - 1; i++) { si += probs[hh][i][i - n + 1]; cnt++ }
      let cp = 0
      for (let i = start + 1; i < tokens.length; i++) { sp += probs[hh][i][i - 1]; cp++ }
      ind.push(cnt ? si / cnt : 0)
      prev.push(cp ? sp / cp : 0)
    }
    induction.push(ind)
    prevToken.push(prev)
  }
  const r: InductionResult = { settings: s, tokens, start, loss, meanFirst, meanSecond, induction, prevToken, model: m, ms: performance.now() - t0 }
  // keep the run out of `for … in` (React dev tools, JSON)
  Object.defineProperty(r, 'model', { value: m, enumerable: false })
  return r
}

/** The k heads with the highest score. */
export function bestHeads(scores: number[][], k = 5): { layer: number; head: number; v: number }[] {
  const all: { layer: number; head: number; v: number }[] = []
  scores.forEach((row, l) => row.forEach((v, h) => all.push({ layer: l, head: h, v })))
  return all.sort((a, b) => b.v - a.v).slice(0, k)
}
