// Data behind the 3D "Neural net" view: the whole network as a tower with one floor per block, each floor holding
// the newest token's attention heads, its residual stream and every MLP neuron. Floors light up as the debugger
// steps through the forward pass. Clicking a neuron shows its strongest connections (weight × value).
// Everything comes from the steps the session already recorded for the current token and from the weights:
// nothing is recomputed. No drawing here, so it can be tested.

import type { OpKind, Step } from './model'
import type { Session } from './session'
import { topK, type Candidate } from './filter3d'

export type FloorState = 'done' | 'current' | 'pending'
/** The three parts of a floor: attention heads, residual stream, MLP neurons. */
export type Part = 'attn' | 'resid' | 'mlp'

export interface Floor {
  layer: number
  state: FloorState
  /** size of each attention head's output for the newest token (root mean square of its slice), null until computed */
  heads: Float32Array | null
  /** residual stream of the newest token after this block (after its attention half while the block is computed) */
  resid: Float32Array | null
  /** resid is the value after the attention half only (the MLP has not added its part yet) */
  residHalf: boolean
  /** MLP neuron activations of the newest token (after GELU / SwiGLU), null until computed */
  mlp: Float32Array | null
  /** part of the block the current op belongs to (current floor only) */
  part: Part | null
}

export interface Net {
  /** embedding of the newest token (the residual stream entering block 0) */
  embed: Float32Array | null
  floors: Floor[]
  /** next-token candidates once the probabilities are computed (top 5) */
  candidates: Candidate[] | null
  chosen: number | null
  /** the debugger's current op (null before the first step) */
  op: { layer: number; kind: OpKind } | null
  /** the newest token's position (its row in every [T, C] step) */
  pos: number
}

const ATTN_OPS: OpKind[] = ['ln1', 'qkv', 'rope', 'scores', 'softmax', 'attn', 'attn_proj']
const MLP_OPS: OpKind[] = ['ln2', 'mlp_fc', 'gelu', 'gate_up', 'swiglu', 'mlp_proj']

/** Which part of a floor an op of a block belongs to. */
export function partOf(kind: OpKind): Part {
  if (ATTN_OPS.includes(kind)) return 'attn'
  if (MLP_OPS.includes(kind)) return 'mlp'
  return 'resid'
}

/** Last row (the newest token) of a [T, C] step, copied. */
export function lastRow(s: Step): Float32Array {
  const [T, C] = s.shape
  return s.data.slice((T - 1) * C, T * C)
}

/** Steps of the current token up to the debugger's cursor. */
function stepsSoFar(session: Session): Step[] {
  return session.cursor < 0 ? [] : session.steps.slice(0, session.cursor + 1)
}

/** Root mean square of each head's slice of the attention output row. */
export function headSizes(row: Float32Array, nHead: number, headDim: number): Float32Array {
  const out = new Float32Array(nHead)
  for (let h = 0; h < nHead; h++) {
    let s = 0
    for (let k = 0; k < headDim; k++) { const v = row[h * headDim + k]; s += v * v }
    out[h] = Math.sqrt(s / headDim)
  }
  return out
}

/** The whole tower at the session's current step. */
export function buildNet(session: Session): Net {
  const m = session.model
  const { nLayer, nHead, headDim } = m.cfg
  const neuronOp = m.arch.neuronOp
  const steps = stepsSoFar(session)
  const cur = steps[steps.length - 1] ?? null
  const find = (layer: number, kind: OpKind) => steps.find(s => s.layer === layer && s.kind === kind)
  const emb = steps.find(s => s.kind === 'embed')
  const floors: Floor[] = []
  for (let l = 0; l < nLayer; l++) {
    const attn = find(l, 'attn'), r1 = find(l, 'resid1'), r2 = find(l, 'resid2'), act = find(l, neuronOp)
    const touched = steps.some(s => s.layer === l)
    const state: FloorState = r2 && !(cur?.layer === l && cur.kind === 'resid2') ? 'done' : touched ? 'current' : 'pending'
    floors.push({
      layer: l, state,
      heads: attn ? headSizes(lastRow(attn), nHead, headDim) : null,
      resid: r2 ? lastRow(r2) : r1 ? lastRow(r1) : null,
      residHalf: !r2 && !!r1,
      mlp: act ? lastRow(act) : null,
      part: state === 'current' && cur ? partOf(cur.kind) : null,
    })
  }
  const probsStep = steps.find(s => s.kind === 'probs' || s.kind === 'sample')
  const sample = steps.find(s => s.kind === 'sample')
  let candidates: Candidate[] | null = null
  if (probsStep) {
    const info = probsStep.sample
    candidates = info?.ids.length ? info.ids.slice(0, 5).map((id, i) => ({ id, p: info.probs[i] })) : topK(probsStep.data, 5)
  }
  return {
    embed: emb ? lastRow(emb) : null,
    floors,
    candidates,
    chosen: sample?.sample?.chosen ?? null,
    op: cur ? { layer: cur.layer, kind: cur.kind } : null,
    pos: emb ? emb.shape[0] - 1 : m.T - 1,
  }
}

/** One connection of a neuron: the dimension of the residual stream it reads from or writes to. */
export interface Link {
  dim: number
  weight: number
  /** the value on the other end (the MLP input for inputs, the neuron's activation for outputs) */
  value: number
  /** weight × value: how much this connection moves the result now */
  contrib: number
}

/** The k entries with the largest |score(i)| over i < n, largest first. */
export function topAbs(n: number, k: number, score: (i: number) => number): number[] {
  const best: { i: number; a: number }[] = []
  for (let i = 0; i < n; i++) {
    const a = Math.abs(score(i))
    if (best.length < k || a > best[best.length - 1].a) {
      best.push({ i, a })
      best.sort((x, y) => y.a - x.a)
      if (best.length > k) best.pop()
    }
  }
  return best.map(b => b.i)
}

export interface NeuronLinks {
  layer: number
  neuron: number
  /** activation after the non-linearity (null until computed) */
  act: number | null
  /** value before the non-linearity: GELU's input (GPT-2), or the gate and up values (SwiGLU) */
  pre: number[] | null
  /** strongest inputs: the MLP input (after the norm) × the input weight */
  inputs: Link[]
  /** strongest outputs: the activation × the output weight (empty until the activation is computed) */
  outputs: Link[]
  /** weight names and the slice used, for the tooltip and the Weights page */
  inWeight: string
  outWeight: string
  /** the MLP of this block is switched off on the Experiment page (its output is zeroed) */
  off: boolean
}

/**
 * The k strongest input and output connections of MLP neuron `neuron` of block `layer`, for the newest token.
 * GPT-2 stores Conv1D weights [in, out] (c_fc [d, 4d], c_proj [4d, d]); Llama stores nn.Linear weights [out, in]
 * (gate_proj [ff, d], down_proj [d, ff]). For SwiGLU the inputs are the gate's (they decide whether the neuron fires).
 * Null while the MLP input of that block has not been computed for this token.
 */
export function neuronLinks(session: Session, layer: number, neuron: number, k: number): NeuronLinks | null {
  const m = session.model
  const { nEmbd: d, nInner: ff } = m.cfg
  const steps = stepsSoFar(session)
  const find = (kind: OpKind) => steps.find(s => s.layer === layer && s.kind === kind)
  const ln2 = find('ln2')
  if (!ln2 || neuron < 0 || neuron >= ff) return null
  const x = lastRow(ln2)
  const gpt2 = m.arch.id === 'gpt2'
  const inWeight = gpt2 ? `h.${layer}.mlp.c_fc.weight` : `layers.${layer}.mlp.gate_proj.weight`
  const outWeight = gpt2 ? `h.${layer}.mlp.c_proj.weight` : `layers.${layer}.mlp.down_proj.weight`
  const Win = m.w.get(inWeight).data, Wout = m.w.get(outWeight).data
  const wIn = (i: number) => (gpt2 ? Win[i * ff + neuron] : Win[neuron * d + i])
  const wOut = (j: number) => (gpt2 ? Wout[neuron * d + j] : Wout[j * ff + neuron])
  const inputs = topAbs(d, k, i => wIn(i) * x[i]).map(i => ({ dim: i, weight: wIn(i), value: x[i], contrib: wIn(i) * x[i] }))
  const actStep = find(m.arch.neuronOp)
  const act = actStep ? lastRow(actStep)[neuron] : null
  const outputs = act === null ? [] : topAbs(d, k, j => wOut(j) * act).map(j => ({ dim: j, weight: wOut(j), value: act, contrib: wOut(j) * act }))
  const preStep = find(gpt2 ? 'mlp_fc' : 'gate_up')
  const pre = preStep ? (gpt2 ? [lastRow(preStep)[neuron]] : [lastRow(preStep)[neuron], lastRow(preStep)[ff + neuron]]) : null
  return { layer, neuron, act, pre, inputs, outputs, inWeight, outWeight, off: session.ablation.mlp(layer) }
}

/** 99th percentile of |v| (the colour scale of a part, so a few outliers do not darken everything else). */
export function scaleOf(a: ArrayLike<number> | null): number {
  if (!a || !a.length) return 1
  const s = Array.from(a, Math.abs).filter(Number.isFinite).sort((x, y) => x - y)
  if (!s.length) return 1
  return s[Math.min(s.length - 1, Math.floor(s.length * 0.99))] || s[s.length - 1] || 1
}

/** Neurons of an MLP row with |value| above `min`, and the three largest by |value|. */
export function litNeurons(a: Float32Array, min = 1, n = 3): { count: number; top: { i: number; v: number }[] } {
  let count = 0
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i]) > min) count++
  return { count, top: topAbs(a.length, n, i => a[i]).map(i => ({ i, v: a[i] })) }
}
