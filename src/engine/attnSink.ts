// Attention sink (Experiment page): many heads put most of their attention on the first token when they have
// nothing useful to look at, as a way to "do nothing" (Xiao et al. 2023, "Efficient Streaming Language Models with
// Attention Sinks"). This study measures it and tries what happens when the first token changes or disappears.
//
// 1. Share of attention on the first token: for each head, the mean over query positions 1..T−1 of the weight on
//    position 0 (query 0 can only see itself, so it is left out).
// 2. Three runs of the same prompt, and the answer's probability in each:
//    - as it is;
//    - with <|endoftext|> put in front (a token whose only job is to be first);
//    - with the first token hidden: every query after the first attends to positions 1..i only (model.hideFirst),
//      every head of every block. If the answer falls apart, the model needs the sink.
// 3. Length of the first token's vector in the residual stream at every block boundary, next to the mean length of
//    the other tokens (the first token's vector often grows tens of times longer: "massive activations").

import { mulberry32, softmaxInPlace, topIndices, type LanguageModel } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { drive, type Control } from './compare'

export interface SinkSettings {
  tokens: number[]
  /** the answer; null = the most likely next token of the unmodified run */
  answer: number | null
  /** token put in front for the second run (<|endoftext|>), or null when the model has none */
  bos: number | null
}

export type SinkVariant = 'asis' | 'prepend' | 'hide'

export interface SinkRun {
  variant: SinkVariant
  /** null: not run (the prompt already starts with the token, or there is nothing to hide) */
  p: number | null
  top: { id: number; p: number }[]
  /** mean share of attention on the first token over every head (the first token of this run) */
  sinkMean: number | null
}

export interface SinkResult {
  settings: SinkSettings
  answer: number
  /** [block][head] mean attention weight on position 0 */
  share: number[][]
  /** [boundary 0 … nLayer] length of the first token's vector, and the mean length of the other tokens' */
  normFirst: number[]
  normOthers: number[]
  runs: SinkRun[]
  /** the unmodified run, for drawing one head's attention */
  model: LanguageModel
  ms: number
}

const greedy = { temperature: 0, topK: 0, topP: 1 }

/** [block][head] mean weight on position 0 over queries 1..T−1 (0 when the prompt has one token). */
export function firstTokenShare(m: LanguageModel): number[][] {
  const { nLayer, nHead } = m.cfg
  const T = m.T
  const out: number[][] = []
  for (let l = 0; l < nLayer; l++) {
    const probs = m.attnProbs(l)
    const row: number[] = []
    for (let h = 0; h < nHead; h++) {
      let s = 0
      for (let i = 1; i < T; i++) s += probs[h][i][0]
      row.push(T > 1 ? s / (T - 1) : 0)
    }
    out.push(row)
  }
  return out
}

const len = (x: Float32Array) => { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * x[i]; return Math.sqrt(s) }
const mean2 = (a: number[][]) => { let s = 0, n = 0; for (const r of a) for (const v of r) { s += v; n++ } return n ? s / n : 0 }

async function runOnce(weights: Weights, tokens: number[], ctl: Control, hideFirst = false) {
  const m = createModel(weights)
  m.hideFirst = hideFirst
  await drive(m.forward(tokens, 0, greedy, mulberry32(0)), ctl)
  const p = Float32Array.from(m.lastLogits!)
  softmaxInPlace(p)
  return { m, p }
}

export async function sinkStudy(weights: Weights, s: SinkSettings, ctl: Control): Promise<SinkResult> {
  const t0 = performance.now()
  if (!s.tokens.length) throw new Error('The prompt is empty')
  const { nLayer } = weights.config
  ctl.onProgress?.('Running the prompt', 0, 1)
  const base = await runOnce(weights, s.tokens, ctl)
  const answer = s.answer ?? topIndices(base.p, 1)[0]
  const top = (p: Float32Array) => topIndices(p, 5).map(id => ({ id, p: p[id] }))
  const share = firstTokenShare(base.m)
  const runs: SinkRun[] = [{ variant: 'asis', p: base.p[answer], top: top(base.p), sinkMean: s.tokens.length > 1 ? mean2(share) : null }]

  ctl.onProgress?.('Trying other first tokens', 0, 2)
  if (s.bos !== null && s.tokens[0] !== s.bos && s.tokens.length + 1 <= weights.config.nCtx) {
    const r = await runOnce(weights, [s.bos, ...s.tokens], ctl)
    runs.push({ variant: 'prepend', p: r.p[answer], top: top(r.p), sinkMean: mean2(firstTokenShare(r.m)) })
  } else runs.push({ variant: 'prepend', p: null, top: [], sinkMean: null })
  ctl.onProgress?.('Trying other first tokens', 1, 2)
  if (s.tokens.length > 1) {
    const r = await runOnce(weights, s.tokens, ctl, true)
    runs.push({ variant: 'hide', p: r.p[answer], top: top(r.p), sinkMean: 0 })
  } else runs.push({ variant: 'hide', p: null, top: [], sinkMean: null })
  ctl.onProgress?.('Trying other first tokens', 2, 2)

  const normFirst: number[] = [], normOthers: number[] = []
  for (let l = 0; l <= nLayer; l++) {
    const rows = base.m.residualRows(l)
    normFirst.push(len(rows.row(0)))
    let sum = 0
    for (let i = 1; i < base.m.T; i++) sum += len(rows.row(i))
    normOthers.push(base.m.T > 1 ? sum / (base.m.T - 1) : NaN)
  }
  return { settings: s, answer, share, normFirst, normOthers, runs, model: base.m, ms: performance.now() - t0 }
}
