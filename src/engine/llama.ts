// Llama-style forward pass (SmolLM2), written as a generator like GPT-2's.
// Differences from GPT-2: RMSNorm instead of LayerNorm, no position embedding but RoPE inside attention,
// grouped-query attention (several query heads share one key/value head), a SwiGLU MLP, and no biases.
// Weight names follow Hugging Face with the "model." prefix dropped, e.g. layers.0.self_attn.q_proj.weight.

import { LanguageModel, Rows, matmulT, rmsNorm, silu, type Rng, type SampleSettings, type Step } from './model'
import type { Weights } from './weights'

interface LlamaLayer {
  ln1: Rows
  /** q | k | v before RoPE, width qDim + 2·kvDim */
  qkv: Rows
  /** q | k after RoPE, width qDim + kvDim */
  rope: Rows
  attn: Rows; attn_proj: Rows; resid1: Rows
  ln2: Rows
  /** gate | up, width 2·nInner */
  gate_up: Rows
  /** SiLU(gate) × up, width nInner */
  swiglu: Rows
  mlp_proj: Rows; resid2: Rows
  scores: Float32Array[][]
  probs: Float32Array[][]
}

/** Rotation angle of dimension pair i (0 ≤ i < headDim/2) at position pos. */
export function ropeAngle(pos: number, i: number, headDim: number, theta: number) {
  return pos / Math.pow(theta, (2 * i) / headDim)
}

/**
 * Rotates one head vector in place, Hugging Face "rotate_half" convention:
 * dimension i is paired with i + headDim/2.
 */
export function applyRope(x: Float32Array, o: number, headDim: number, cos: Float32Array, sin: Float32Array) {
  const half = headDim / 2
  for (let i = 0; i < half; i++) {
    const a = x[o + i], b = x[o + i + half]
    x[o + i] = a * cos[i] - b * sin[i]
    x[o + i + half] = b * cos[i] + a * sin[i]
  }
}

export class Llama extends LanguageModel {
  layers: LlamaLayer[] = []
  readonly qDim: number
  readonly kvDim: number
  /** query heads per key/value head */
  readonly group: number

  constructor(w: Weights) {
    super(w)
    const { nEmbd: d, nHead, nKvHead, headDim, nInner, nLayer } = this.cfg
    this.qDim = nHead * headDim
    this.kvDim = nKvHead * headDim
    this.group = nHead / nKvHead
    for (let l = 0; l < nLayer; l++) {
      this.layers.push({
        ln1: new Rows(d), qkv: new Rows(this.qDim + 2 * this.kvDim), rope: new Rows(this.qDim + this.kvDim),
        attn: new Rows(this.qDim), attn_proj: new Rows(d), resid1: new Rows(d),
        ln2: new Rows(d), gate_up: new Rows(2 * nInner), swiglu: new Rows(nInner), mlp_proj: new Rows(d), resid2: new Rows(d),
        scores: Array.from({ length: nHead }, () => []),
        probs: Array.from({ length: nHead }, () => []),
      })
    }
  }

  /** key/value head used by query head h */
  override kvHeadOf(h: number) { return Math.floor(h / this.group) }

  residualRows(l: number): Rows { return l === 0 ? this.embed : this.layers[l - 1].resid2 }
  attnProbs(l: number) { return this.layers[l].probs }
  attnScores(l: number) { return this.layers[l].scores }
  kvAt(l: number, pos: number, g: number) {
    const L = this.layers[l], hd = this.cfg.headDim, { qDim, kvDim } = this
    if (pos >= L.rope.rows) return null
    const r = L.rope.row(pos), q = L.qkv.row(pos)
    return { k: r.subarray(qDim + g * hd, qDim + (g + 1) * hd), v: q.subarray(qDim + kvDim + g * hd, qDim + kvDim + (g + 1) * hd) }
  }
  queryAt(l: number, pos: number, h: number) {
    const L = this.layers[l], hd = this.cfg.headDim
    if (pos >= L.rope.rows) return null
    return L.rope.row(pos).subarray(h * hd, (h + 1) * hd)
  }
  mlpActs(l: number) { return this.layers[l].swiglu }
  finalNorm(x: Float32Array, n: number, out: Float32Array) {
    rmsNorm(x, n, this.cfg.nEmbd, this.w.get('norm.weight').data, out, this.cfg.eps)
  }
  outputMatrix() { return this.w.get('embed_tokens.weight').data }
  protected embedOne(tok: number, _pos: number, out: Float32Array, o: number) {
    const d = this.cfg.nEmbd
    out.set(this.w.get('embed_tokens.weight').data.subarray(tok * d, (tok + 1) * d), o)
  }
  private ones: Float32Array | null = null
  plainNorm(x: Float32Array, n: number, out: Float32Array) {
    this.ones ??= new Float32Array(this.cfg.nEmbd).fill(1)
    rmsNorm(x, n, this.cfg.nEmbd, this.ones, out, this.cfg.eps)
  }
  finalNormParams() { return { g: this.w.get('norm.weight').data, b: null } }
  addHeadOutput(l: number, h: number, pos: number, out: Float32Array) {
    const d = this.cfg.nEmbd, hd = this.cfg.headDim, q = this.qDim
    const att = this.layers[l].attn.row(pos), W = this.w.get(`layers.${l}.self_attn.o_proj.weight`).data
    // nn.Linear layout: W[out, in]
    for (let j = 0; j < d; j++) {
      const o = j * q
      let s = 0
      for (let k = h * hd; k < (h + 1) * hd; k++) s += att[k] * W[o + k]
      out[j] += s
    }
  }
  attnOutBias() { return null }
  finalNormLinear(x: Float32Array, dir: Float32Array) {
    // RMSNorm: x / rms(x) ⊙ g, so norm(x)·dir = x·(g ⊙ dir) / rms(x)
    const d = this.cfg.nEmbd, g = this.w.get('norm.weight').data
    let ss = 0
    for (let j = 0; j < d; j++) ss += x[j] * x[j]
    const inv = 1 / Math.sqrt(ss / d + this.cfg.eps)
    const u = new Float32Array(d)
    for (let j = 0; j < d; j++) u[j] = g[j] * dir[j] * inv
    return { u, c: 0 }
  }

  *forward(newTokens: number[], tokenIndex: number, settings: SampleSettings, rng: Rng): Generator<Step, number> {
    const { nLayer, nHead, nEmbd: d, headDim: hd, nInner, eps, ropeTheta } = this.cfg
    const { qDim, kvDim } = this
    const w = this.w
    const p0 = this.T
    const n = newTokens.length
    if (p0 + n > this.cfg.nCtx) throw new Error(`Context limit (${this.cfg.nCtx} tokens) reached`)
    const g = this.takeGpuPass(p0, n)
    const { mk, rowStep } = this.stepMaker(tokenIndex, p0, g)

    // Embedding (always on the CPU): just a row lookup, no position vector (positions enter through RoPE)
    const emb = w.get('embed_tokens.weight').data
    const e = this.embed.push(n)
    for (let i = 0; i < n; i++) e.set(emb.subarray(newTokens[i] * d, (newTokens[i] + 1) * d), i * d)
    this.addTokens(newTokens, tokenIndex)
    yield this.steerIf(0, e, p0, n, rowStep('embed', -1, this.embed, ['embed_tokens.weight']))

    // cos/sin of every new position (same for every layer and head)
    const half = hd / 2
    const cos: Float32Array[] = [], sin: Float32Array[] = []
    if (!g) for (let i = 0; i < n; i++) {
      const c = new Float32Array(half), s = new Float32Array(half)
      for (let k = 0; k < half; k++) { const a = ropeAngle(p0 + i, k, hd, ropeTheta); c[k] = Math.cos(a); s[k] = Math.sin(a) }
      cos.push(c); sin.push(s)
    }

    const qkvW = qDim + 2 * kvDim
    const rW = qDim + kvDim
    for (let l = 0; l < nLayer; l++) {
      if (this.resumeLayer(l, p0, n)) continue
      const L = this.layers[l]
      const P = (s: string) => `layers.${l}.${s}`
      const xNew = this.residualRows(l).data.subarray(p0 * d, (p0 + n) * d)
      const G = g?.layers[l]

      // (edited formulas and patches: only on the CPU path; the session never runs an edited model on the GPU)
      let ed = false
      if (G) L.ln1.push(n).set(G.ln1)
      else { const out = L.ln1.push(n), g1 = w.get(P('input_layernorm.weight')).data
        rmsNorm(xNew, n, d, g1, out, eps); ed = this.editNorm('ln1', l, xNew, n, out, g1, null) }
      yield this.edited(rowStep('ln1', l, L.ln1, [P('input_layernorm.weight')]), ed)

      const h = L.ln1.data.subarray(p0 * d)
      const qkv = L.qkv.push(n)
      ed = false
      if (G) qkv.set(G.qkv)
      else {
        matmulT(h, n, d, w.get(P('self_attn.q_proj.weight')).data, qDim, qkv, qkvW, 0)
        matmulT(h, n, d, w.get(P('self_attn.k_proj.weight')).data, kvDim, qkv, qkvW, qDim)
        matmulT(h, n, d, w.get(P('self_attn.v_proj.weight')).data, kvDim, qkv, qkvW, qDim + kvDim)
        ed = this.editLinear('qkv', l, qkv, n, qkvW, null)
      }
      yield this.edited(rowStep('qkv', l, L.qkv, [P('self_attn.q_proj.weight'), P('self_attn.k_proj.weight'), P('self_attn.v_proj.weight')]), ed)

      // RoPE: copy q|k and rotate each head by its position's angles (an edited formula gives other angles)
      const ropeFn = this.editFn('rope', l)
      const [lc, ls] = ropeFn ? this.editedAngles(l, p0, n, hd) : [cos, sin]
      const r = L.rope.push(n)
      if (G) r.set(G.rope)
      else for (let i = 0; i < n; i++) {
        r.set(qkv.subarray(i * qkvW, i * qkvW + rW), i * rW)
        for (let head = 0; head < nHead; head++) applyRope(r, i * rW + head * hd, hd, lc[i], ls[i])
        for (let g = 0; g < this.cfg.nKvHead; g++) applyRope(r, i * rW + qDim + g * hd, hd, lc[i], ls[i])
      }
      yield this.edited(rowStep('rope', l, L.rope, []), !!ropeFn)

      // scores: query head h reads key head kvHeadOf(h) (grouped-query attention)
      const rope = L.rope.data
      this.attention(p0, n, nHead, hd, (i, hh) => [rope, i * rW + hh * hd], (j, hh) => [rope, j * rW + qDim + this.kvHeadOf(hh) * hd], L.scores, L.probs, G?.scores)
      { const ed = G ? false : this.editScores(l, p0, n, nHead, hd, L.scores); const t = this.attnTensor(L.scores); yield this.edited(mk('scores', l, t.shape, t.data, [P('self_attn.q_proj.weight'), P('self_attn.k_proj.weight')]), ed) }

      { const ed = this.softmaxRows(l, p0, n, nHead, L.scores, L.probs, G?.probs); const t = this.attnTensor(L.probs); yield this.edited(mk('softmax', l, t.shape, t.data, []), ed) }

      const att = L.attn.push(n)
      att.fill(0)
      const allQkv = L.qkv.data
      const offHeads = this.ablation.offHeadsIn(l)
      if (G) att.set(G.attn)
      else for (let hh = 0; hh < nHead; hh++) {
        if (offHeads.includes(hh)) continue // head switched off: its columns stay 0
        const vOff = qDim + kvDim + this.kvHeadOf(hh) * hd
        for (let ii = 0; ii < n; ii++) {
          const i = p0 + ii
          const pr = L.probs[hh][i]
          const o = ii * qDim + hh * hd
          for (let j = 0; j <= i; j++) {
            const p = pr[j]
            const vo = j * qkvW + vOff
            for (let k = 0; k < hd; k++) att[o + k] += p * allQkv[vo + k]
          }
        }
      }
      { const s = rowStep('attn', l, L.attn, [P('self_attn.v_proj.weight')]); const off = this.scaleHeads(l, G ? null : att, n, qDim, hd); if (off) s.off = off; const pt = G ? null : this.patchHead(l, att, n, hd); if (pt) s.patched = pt; yield s }

      const ap = L.attn_proj.push(n)
      ed = false
      if (G) ap.set(G.attn_proj)
      else { matmulT(att, n, qDim, w.get(P('self_attn.o_proj.weight')).data, d, ap); ed = this.editLinear('attn_proj', l, ap, n, d, null) }
      yield this.scaleIf(this.ablation.attnScale(l), G ? null : ap, this.edited(rowStep('attn_proj', l, L.attn_proj, [P('self_attn.o_proj.weight')]), ed))

      ed = false
      if (G) L.resid1.push(n).set(G.resid1)
      else { const rr = L.resid1.push(n), a = L.attn_proj.data.subarray(p0 * d); for (let k = 0; k < n * d; k++) rr[k] = xNew[k] + a[k]
        ed = this.editMap('resid1', l, rr, n * d, (k, v) => { v[0] = xNew[k]; v[1] = a[k] }) }
      yield this.edited(rowStep('resid1', l, L.resid1, []), ed)

      ed = false
      if (G) L.ln2.push(n).set(G.ln2)
      else { const x2 = L.resid1.data.subarray(p0 * d), out = L.ln2.push(n), g2 = w.get(P('post_attention_layernorm.weight')).data
        rmsNorm(x2, n, d, g2, out, eps); ed = this.editNorm('ln2', l, x2, n, out, g2, null) }
      yield this.edited(rowStep('ln2', l, L.ln2, [P('post_attention_layernorm.weight')]), ed)

      const h2 = L.ln2.data.subarray(p0 * d)
      const gu = L.gate_up.push(n)
      ed = false
      if (G) gu.set(G.gate_up)
      else {
        matmulT(h2, n, d, w.get(P('mlp.gate_proj.weight')).data, nInner, gu, 2 * nInner, 0)
        matmulT(h2, n, d, w.get(P('mlp.up_proj.weight')).data, nInner, gu, 2 * nInner, nInner)
        ed = this.editLinear('gate_up', l, gu, n, 2 * nInner, null)
      }
      yield this.edited(rowStep('gate_up', l, L.gate_up, [P('mlp.gate_proj.weight'), P('mlp.up_proj.weight')]), ed)

      {
        const s = L.swiglu.push(n)
        let ed = false
        if (G) s.set(G.swiglu)
        else {
          for (let i = 0; i < n; i++) for (let k = 0; k < nInner; k++) s[i * nInner + k] = silu(gu[i * 2 * nInner + k]) * gu[i * 2 * nInner + nInner + k]
          ed = this.editMap('swiglu', l, s, n * nInner, (k, v) => { const i = Math.floor(k / nInner), j = k % nInner; v[0] = gu[i * 2 * nInner + j]; v[1] = gu[i * 2 * nInner + nInner + j] })
          this.patchNeurons(l, s, n, nInner)
        }
        yield this.edited(rowStep('swiglu', l, L.swiglu, []), ed)
      }

      const mp = L.mlp_proj.push(n)
      ed = false
      if (G) mp.set(G.mlp_proj)
      else { matmulT(L.swiglu.data.subarray(p0 * nInner), n, nInner, w.get(P('mlp.down_proj.weight')).data, d, mp); ed = this.editLinear('mlp_proj', l, mp, n, d, null) }
      yield this.scaleIf(this.ablation.mlpScale(l), G ? null : mp, this.edited(rowStep('mlp_proj', l, L.mlp_proj, [P('mlp.down_proj.weight')]), ed))

      const r2 = L.resid2.push(n)
      ed = false
      if (G) r2.set(G.resid2)
      else { const a = L.resid1.data.subarray(p0 * d), m = L.mlp_proj.data.subarray(p0 * d); for (let k = 0; k < n * d; k++) r2[k] = a[k] + m[k]
        ed = this.editMap('resid2', l, r2, n * d, (k, v) => { v[0] = a[k]; v[1] = m[k] }) }
      yield this.steerIf(l + 1, G ? null : r2, p0, n, this.edited(rowStep('resid2', l, L.resid2, []), ed))
    }

    return yield* this.output(p0, n, settings, rng, mk, ['norm.weight'], 'embed_tokens.weight', g)
  }

  getLayer(l: number) { return this.layers[l] }

  /** RoPE angles from the edited formula (variables p = position, i = pair index, d = head size), as cos/sin per new position. */
  private editedAngles(l: number, p0: number, n: number, hd: number): [Float32Array[], Float32Array[]] {
    const half = hd / 2
    const ang = new Float32Array(n * half)
    this.editMap('rope', l, ang, n * half, (k, v) => { v[0] = p0 + Math.floor(k / half); v[1] = k % half; v[2] = hd })
    const cos: Float32Array[] = [], sin: Float32Array[] = []
    for (let i = 0; i < n; i++) {
      const c = new Float32Array(half), s = new Float32Array(half)
      for (let k = 0; k < half; k++) { c[k] = Math.cos(ang[i * half + k]); s[k] = Math.sin(ang[i * half + k]) }
      cos.push(c); sin.push(s)
    }
    return [cos, sin]
  }
  layerRows(l: number, kind: 'attn' | 'attn_proj' | 'mlp_proj') { return this.layers[l][kind] }
}
