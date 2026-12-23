// Logit attribution (Experiment page): split the answer's logit into the parts of the network that wrote it
// (direct logit attribution, Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits").
//
// The residual stream at the last block is a sum: embedding + every head's output + every attention-output bias +
// every MLP output. The final normalisation is linear once its scale (σ or rms) is frozen at its actual value, so
// each part's share of the logit is part·u, where u comes from the normalisation and the answer's row of the output
// matrix (see LanguageModel.finalNormLinear). The shares add up to the actual logit exactly.
//
// With a second token (the "other" answer) the target is the logit difference logit(answer) − logit(other), which
// shows which parts pick one answer over the other (the softmax only depends on differences).
// "Direct" means only the path straight to the output is counted: a head whose output is read by later blocks
// before it reaches the output gets no credit here for that (patching or switching it off shows those effects).

import { mulberry32, softmaxInPlace, topIndices } from './model'
import { createModel } from './session'
import type { Weights } from './weights'
import { drive, Cancelled, type Control } from './compare'

export interface AttribSettings {
  tokens: number[]
  /** the answer; null = the most likely next token */
  answer: number | null
  /** the other answer for a logit difference, or null for the answer's logit alone */
  other: number | null
}

export interface AttribResult {
  settings: AttribSettings
  answer: number
  other: number | null
  /** [block][head] */
  heads: number[][]
  /** [block] */
  mlp: number[]
  /** [block] bias of the attention output projection (GPT-2 only, zeros for Llama) */
  attnBias: number[]
  embed: number
  /** constant of the final normalisation (its bias, GPT-2) */
  normBias: number
  /** sum of every share, and the logit (difference) the model actually computed; they match up to rounding */
  total: number
  actual: number
  pAnswer: number
  pOther: number
  top: { id: number; p: number }[]
  ms: number
}

const dot = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }

export async function attribute(weights: Weights, s: AttribSettings, ctl: Control): Promise<AttribResult> {
  const t0 = performance.now()
  if (!s.tokens.length) throw new Error('The prompt is empty')
  const m = createModel(weights)
  ctl.onProgress?.('Running the prompt', 0, 1)
  await drive(m.forward(s.tokens, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)
  const { nLayer, nHead, nEmbd: d } = m.cfg
  const logits = m.lastLogits!
  const p = Float32Array.from(logits)
  softmaxInPlace(p)
  const answer = s.answer ?? topIndices(p, 1)[0]
  const other = s.other !== null && s.other !== answer ? s.other : null
  // direction in the residual stream after the final norm: the answer's row (minus the other's) of the output matrix
  const Wu = m.outputMatrix()
  const dir = Float32Array.from(Wu.subarray(answer * d, (answer + 1) * d))
  if (other !== null) for (let j = 0; j < d; j++) dir[j] -= Wu[other * d + j]
  const pos = m.T - 1
  const x = m.residualRows(nLayer).row(pos)
  const { u, c } = m.finalNormLinear(x, dir)

  ctl.onProgress?.('Splitting the logit', 0, nLayer)
  const tmp = new Float32Array(d)
  const heads: number[][] = [], mlp: number[] = [], attnBias: number[] = []
  for (let l = 0; l < nLayer; l++) {
    const row: number[] = []
    for (let h = 0; h < nHead; h++) {
      tmp.fill(0)
      m.addHeadOutput(l, h, pos, tmp)
      row.push(dot(tmp, u))
    }
    heads.push(row)
    const b = m.attnOutBias(l)
    attnBias.push(b ? dot(b, u) : 0)
    mlp.push(dot(m.mlpOutRow(l, pos), u))
    ctl.onProgress?.('Splitting the logit', l + 1, nLayer)
    if (ctl.cancelled) throw new Cancelled()
  }
  const embed = dot(m.residualRows(0).row(pos), u)
  let total = embed + c
  for (let l = 0; l < nLayer; l++) { total += mlp[l] + attnBias[l]; for (const v of heads[l]) total += v }
  const actual = other === null ? logits[answer] : logits[answer] - logits[other]
  return {
    settings: s, answer, other, heads, mlp, attnBias, embed, normBias: c, total, actual,
    pAnswer: p[answer], pOther: other === null ? NaN : p[other],
    top: topIndices(p, 5).map(id => ({ id, p: p[id] })), ms: performance.now() - t0,
  }
}

/** The parts with the largest shares (by absolute value), for the table under the map. */
export function topParts(r: AttribResult, k = 8): { kind: 'head' | 'mlp' | 'embed' | 'other'; layer: number; head: number; v: number }[] {
  const all: { kind: 'head' | 'mlp' | 'embed' | 'other'; layer: number; head: number; v: number }[] = []
  r.heads.forEach((row, l) => row.forEach((v, h) => all.push({ kind: 'head', layer: l, head: h, v })))
  r.mlp.forEach((v, l) => all.push({ kind: 'mlp', layer: l, head: -1, v }))
  all.push({ kind: 'embed', layer: -1, head: -1, v: r.embed })
  all.push({ kind: 'other', layer: -1, head: -1, v: r.normBias + r.attnBias.reduce((a, b) => a + b, 0) })
  return all.sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, k)
}
