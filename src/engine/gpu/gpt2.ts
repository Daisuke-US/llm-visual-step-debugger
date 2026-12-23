// GPT-2's forward pass on the GPU (WebGPU). The keys and values of earlier tokens stay on the GPU (the KV cache):
// one cache per block holding the q|k|v row of every position.

import type { Ablation } from '../ablation'
import type { Steer } from '../model'
import { GpuRun, PassBuilder, type GpuPass, type GpuWeights } from './run'

export class Gpt2GpuRun extends GpuRun {
  constructor(gw: GpuWeights) {
    super(gw, [3 * gw.weights.config.nEmbd])
  }

  async pass(embed: Float32Array, p0: number, n: number, ablation: Ablation, steer: Steer | null = null): Promise<GpuPass> {
    this.checkAlive()
    const t0 = performance.now()
    const { nLayer, nHead: H, nEmbd: d, nVocab: V } = this.cfg
    const hd = d / H
    const T = p0 + n
    const F = 4 * d
    const enc = this.dev.createCommandEncoder({ label: `pass p0=${p0} n=${n}` })
    const oldCache = this.growCaches(T, enc)
    const pb = new PassBuilder(this.gw)
    const run = pb.run.bind(pb), keep = pb.keep.bind(pb)
    const ew = PassBuilder.elementwise

    // scratch buffers sized for this pass
    const x = this.buf('resid2', n * d * 4)
    const ln = this.buf('ln1', n * d * 4)
    const sc = this.buf('scores', H * n * T * 4)
    const pr = this.buf('probs', H * n * T * 4)
    const at = this.buf('attn', n * d * 4)
    const ap = this.buf('attn_proj', n * d * 4)
    const r1 = this.buf('resid1', n * d * 4)
    const ln2 = this.buf('ln2', n * d * 4)
    const fc = this.buf('mlp_fc', n * F * 4)
    const ge = this.buf('gelu', n * F * 4)
    const mp = this.buf('mlp_proj', n * d * 4)
    const lnf = this.buf('ln_f', n * d * 4)
    const lg = this.buf('logits', V * 4)
    this.dev.queue.writeBuffer(x, 0, embed.buffer, embed.byteOffset, n * d * 4)

    const scale = (buf: GPUBuffer, s: number) => { if (s !== 1) run('scale', [n * d, { f: s }], [buf], ew(n * d)) }
    const steerBuf = steer && steer.scale !== 0 && steer.layer > 0 ? pb.data(steer.vector.subarray(0, d)) : null
    for (let l = 0; l < nLayer; l++) {
      const P = (s: string) => this.gw.get(`h.${l}.${s}`)
      const cache = this.caches[0][l]

      run('ln', [n, d, { f: 1e-5 }], [x, P('ln_1.weight'), P('ln_1.bias'), ln], [n, 1, 1])
      keep('ln1', ln, n * d)
      run('mm', [n, d, 3 * d, p0], [ln, P('attn.c_attn.weight'), P('attn.c_attn.bias'), cache], [Math.ceil(3 * d / 64), Math.ceil(n / 4), 1])
      keep('qkv', cache, n * 3 * d, p0 * 3 * d)
      run('scores', [n, T, p0, hd, 3 * d, 0, 3 * d, d, 1, { f: 1 / Math.sqrt(hd) }], [cache, cache, sc], [Math.ceil(T / 64), H * n, 1])
      keep('scores', sc, H * n * T)
      run('softmax', [n, T, p0], [sc, pr], [H * n, 1, 1])
      keep('probs', pr, H * n * T)
      run('attnv', [n, T, p0, hd, H, 3 * d, 2 * d, 1], [pr, cache, this.headScales(pb, ablation, l), at], [Math.ceil(d / 64), n, 1])
      keep('attn', at, n * d)
      run('mm', [n, d, d, 0], [at, P('attn.c_proj.weight'), P('attn.c_proj.bias'), ap], [Math.ceil(d / 64), Math.ceil(n / 4), 1])
      scale(ap, ablation.attnScale(l))
      keep('attn_proj', ap, n * d)
      run('add', [n * d], [x, ap, r1], ew(n * d))
      keep('resid1', r1, n * d)
      run('ln', [n, d, { f: 1e-5 }], [r1, P('ln_2.weight'), P('ln_2.bias'), ln2], [n, 1, 1])
      keep('ln2', ln2, n * d)
      run('mm', [n, d, F, 0], [ln2, P('mlp.c_fc.weight'), P('mlp.c_fc.bias'), fc], [Math.ceil(F / 64), Math.ceil(n / 4), 1])
      keep('mlp_fc', fc, n * F)
      run('gelu', [n * F], [fc, ge], ew(n * F))
      keep('gelu', ge, n * F)
      run('mm', [n, F, d, 0], [ge, P('mlp.c_proj.weight'), P('mlp.c_proj.bias'), mp], [Math.ceil(d / 64), Math.ceil(n / 4), 1])
      scale(mp, ablation.mlpScale(l))
      keep('mlp_proj', mp, n * d)
      run('add', [n * d], [r1, mp, x], ew(n * d))
      if (steerBuf && steer!.layer === l + 1) run('steer', [n * d, d, p0, { f: steer!.scale }], [steerBuf, x], ew(n * d))
      keep('resid2', x, n * d)
      pb.endLayer()
    }
    run('ln', [n, d, { f: 1e-5 }], [x, this.gw.get('ln_f.weight'), this.gw.get('ln_f.bias'), lnf], [n, 1, 1])
    pb.keepFinal('ln_f', lnf, n * d)
    run('mmT', [1, d, V, n - 1, V, 0, 0], [lnf, this.gw.get('wte.weight'), lg], [Math.min(V, 32768), Math.ceil(V / 32768), 1])
    pb.keepFinal('logits', lg, V)

    return pb.execute(enc, p0, n, t0, () => { for (const b of oldCache) b.destroy() })
  }
}
