// Llama's (SmolLM2) forward pass on the GPU (WebGPU): RMSNorm, RoPE, grouped-query attention and a SwiGLU MLP.
// Two caches per block stay on the GPU: the q|k|v row of every position (values are read from it) and the q|k row
// after RoPE (keys are read from it).

import type { Ablation } from '../ablation'
import type { Steer } from '../model'
import { ropeAngle } from '../llama'
import { GpuRun, PassBuilder, type GpuPass, type GpuWeights } from './run'

export class LlamaGpuRun extends GpuRun {
  private readonly qDim: number
  private readonly kvDim: number

  constructor(gw: GpuWeights) {
    const { nHead, nKvHead, headDim } = gw.weights.config
    const qDim = nHead * headDim, kvDim = nKvHead * headDim
    super(gw, [qDim + 2 * kvDim, qDim + kvDim])
    this.qDim = qDim
    this.kvDim = kvDim
  }

  async pass(embed: Float32Array, p0: number, n: number, ablation: Ablation, steer: Steer | null = null): Promise<GpuPass> {
    this.checkAlive()
    const t0 = performance.now()
    const { nLayer, nHead: H, nKvHead, nEmbd: d, headDim: hd, nInner: F, nVocab: V, eps, ropeTheta } = this.cfg
    const { qDim, kvDim } = this
    const qkvW = qDim + 2 * kvDim
    const rW = qDim + kvDim
    const group = H / nKvHead
    const T = p0 + n
    const enc = this.dev.createCommandEncoder({ label: `pass p0=${p0} n=${n}` })
    const oldCaches = this.growCaches(T, enc)
    const pb = new PassBuilder(this.gw)
    const run = pb.run.bind(pb), keep = pb.keep.bind(pb)
    const ew = PassBuilder.elementwise
    /** x [n, inDim] times an nn.Linear weight, into columns outOff… of y (row stride outStride, from row outRow0) */
    const linear = (x: GPUBuffer, inDim: number, w: GPUBuffer, outDim: number, y: GPUBuffer, outStride = outDim, outOff = 0, outRow0 = 0) =>
      run('mmT', [n, inDim, outDim, 0, outStride, outOff, outRow0], [x, w, y], [Math.min(outDim, 32768), Math.ceil(outDim / 32768), Math.ceil(n / 4)])

    // scratch buffers sized for this pass
    const x = this.buf('resid2', n * d * 4)
    const ln = this.buf('ln1', n * d * 4)
    const sc = this.buf('scores', H * n * T * 4)
    const pr = this.buf('probs', H * n * T * 4)
    const at = this.buf('attn', n * qDim * 4)
    const ap = this.buf('attn_proj', n * d * 4)
    const r1 = this.buf('resid1', n * d * 4)
    const ln2 = this.buf('ln2', n * d * 4)
    const gu = this.buf('gate_up', n * 2 * F * 4)
    const sw = this.buf('swiglu', n * F * 4)
    const mp = this.buf('mlp_proj', n * d * 4)
    const lnf = this.buf('ln_f', n * d * 4)
    const lg = this.buf('logits', V * 4)
    this.dev.queue.writeBuffer(x, 0, embed.buffer, embed.byteOffset, n * d * 4)

    // cos/sin of every new position, computed on the CPU exactly as the CPU pass does
    const half = hd / 2
    const cos = new Float32Array(n * half), sin = new Float32Array(n * half)
    for (let i = 0; i < n; i++) for (let k = 0; k < half; k++) {
      const a = ropeAngle(p0 + i, k, hd, ropeTheta)
      cos[i * half + k] = Math.cos(a); sin[i * half + k] = Math.sin(a)
    }
    const cosBuf = pb.data(cos), sinBuf = pb.data(sin)

    const scale = (buf: GPUBuffer, s: number) => { if (s !== 1) run('scale', [n * d, { f: s }], [buf], ew(n * d)) }
    const steerBuf = steer && steer.scale !== 0 && steer.layer > 0 ? pb.data(steer.vector.subarray(0, d)) : null
    for (let l = 0; l < nLayer; l++) {
      const P = (s: string) => this.gw.get(`layers.${l}.${s}`)
      const qkv = this.caches[0][l], rope = this.caches[1][l]

      run('rms', [n, d, { f: eps }], [x, P('input_layernorm.weight'), ln], [n, 1, 1])
      keep('ln1', ln, n * d)
      linear(ln, d, P('self_attn.q_proj.weight'), qDim, qkv, qkvW, 0, p0)
      linear(ln, d, P('self_attn.k_proj.weight'), kvDim, qkv, qkvW, qDim, p0)
      linear(ln, d, P('self_attn.v_proj.weight'), kvDim, qkv, qkvW, qDim + kvDim, p0)
      keep('qkv', qkv, n * qkvW, p0 * qkvW)
      run('rope', [n, rW, qkvW, p0, hd], [qkv, cosBuf, sinBuf, rope], [Math.ceil(rW / 64), n, 1])
      keep('rope', rope, n * rW, p0 * rW)
      run('scores', [n, T, p0, hd, rW, 0, rW, qDim, group, { f: 1 / Math.sqrt(hd) }], [rope, rope, sc], [Math.ceil(T / 64), H * n, 1])
      keep('scores', sc, H * n * T)
      run('softmax', [n, T, p0], [sc, pr], [H * n, 1, 1])
      keep('probs', pr, H * n * T)
      run('attnv', [n, T, p0, hd, H, qkvW, qDim + kvDim, group], [pr, qkv, this.headScales(pb, ablation, l), at], [Math.ceil(qDim / 64), n, 1])
      keep('attn', at, n * qDim)
      linear(at, qDim, P('self_attn.o_proj.weight'), d, ap)
      scale(ap, ablation.attnScale(l))
      keep('attn_proj', ap, n * d)
      run('add', [n * d], [x, ap, r1], ew(n * d))
      keep('resid1', r1, n * d)
      run('rms', [n, d, { f: eps }], [r1, P('post_attention_layernorm.weight'), ln2], [n, 1, 1])
      keep('ln2', ln2, n * d)
      linear(ln2, d, P('mlp.gate_proj.weight'), F, gu, 2 * F, 0)
      linear(ln2, d, P('mlp.up_proj.weight'), F, gu, 2 * F, F)
      keep('gate_up', gu, n * 2 * F)
      run('swiglu', [n * F, F], [gu, sw], ew(n * F))
      keep('swiglu', sw, n * F)
      linear(sw, F, P('mlp.down_proj.weight'), d, mp)
      scale(mp, ablation.mlpScale(l))
      keep('mlp_proj', mp, n * d)
      run('add', [n * d], [r1, mp, x], ew(n * d))
      if (steerBuf && steer!.layer === l + 1) run('steer', [n * d, d, p0, { f: steer!.scale }], [steerBuf, x], ew(n * d))
      keep('resid2', x, n * d)
      pb.endLayer()
    }
    run('rms', [n, d, { f: eps }], [x, this.gw.get('norm.weight'), lnf], [n, 1, 1])
    pb.keepFinal('ln_f', lnf, n * d)
    run('mmT', [1, d, V, n - 1, V, 0, 0], [lnf, this.gw.get('embed_tokens.weight'), lg], [Math.min(V, 32768), Math.ceil(V / 32768), 1])
    pb.keepFinal('logits', lg, V)

    return pb.execute(enc, p0, n, t0, () => { for (const b of oldCaches) b.destroy() })
  }
}
