// Shared parts of a forward pass on the GPU (WebGPU): the weights uploaded once per model, and a builder that records
// one pass (all blocks, the final norm and the logits), runs it, and copies every intermediate result back, so the
// debugger can show each op exactly as it does for the CPU. GPT-2 and Llama (SmolLM2) build their passes on it.

import type { Weights } from '../weights'
import type { Ablation } from '../ablation'
import type { Steer } from '../model'
import { ADD, ATTN_V, GELU, LAYER_NORM, MATMUL, MATMUL_T, RMS_NORM, ROPE, SCALE, SCORES, SOFTMAX, STEER, SWIGLU } from './kernels'

/** Results of one block for the new rows (CPU copies), by op name (ln1, qkv, scores, …). */
export type GpuLayerOut = Record<string, Float32Array>

/** Results of one GPU pass for the new rows p0..p0+n-1. */
export interface GpuPass {
  p0: number
  n: number
  layers: GpuLayerOut[]
  ln_f: Float32Array
  /** logits of the last new row */
  logits: Float32Array
  /** wall time of the GPU pass, including copying the results back */
  ms: number
}

export type Kernel = 'ln' | 'rms' | 'mm' | 'mmT' | 'scores' | 'softmax' | 'attnv' | 'add' | 'gelu' | 'swiglu' | 'rope' | 'scale' | 'steer'
const SOURCES: Record<Kernel, string> = {
  ln: LAYER_NORM, rms: RMS_NORM, mm: MATMUL, mmT: MATMUL_T, scores: SCORES, softmax: SOFTMAX, attnv: ATTN_V,
  add: ADD, gelu: GELU, swiglu: SWIGLU, rope: ROPE, scale: SCALE, steer: STEER,
}

/** A model's weights uploaded to the GPU, plus the compiled shaders. Shared by every run on the same weights. */
export class GpuWeights {
  readonly buffers = new Map<string, GPUBuffer>()
  readonly pipelines = new Map<Kernel, GPUComputePipeline>()
  private readonly modules = new Map<Kernel, GPUShaderModule>()
  readonly bytes: number
  private destroyed = false

  constructor(readonly dev: GPUDevice, readonly weights: Weights) {
    let bytes = 0
    const max = dev.limits.maxStorageBufferBindingSize
    for (const t of weights.tensors.values()) {
      if (t.data.byteLength > max) throw new Error(`${t.name} (${(t.data.byteLength / 1e6).toFixed(0)} MB) is larger than this GPU allows in one buffer (${(max / 1e6).toFixed(0)} MB)`)
      const b = dev.createBuffer({ label: t.name, size: Math.max(16, align4(t.data.byteLength)), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      dev.queue.writeBuffer(b, 0, t.data.buffer, t.data.byteOffset, t.data.byteLength)
      this.buffers.set(t.name, b)
      bytes += t.data.byteLength
    }
    this.bytes = bytes
    for (const [k, code] of Object.entries(SOURCES) as [Kernel, string][]) {
      const module = dev.createShaderModule({ label: k, code })
      this.modules.set(k, module)
      this.pipelines.set(k, dev.createComputePipeline({ label: k, layout: 'auto', compute: { module, entryPoint: 'main' } }))
    }
  }

  /** Waits until the upload has finished and reports shader compilation errors. */
  async ready() {
    for (const [k, m] of this.modules) {
      const info = await m.getCompilationInfo()
      const errs = info.messages.filter(m => m.type === 'error')
      if (errs.length) throw new Error(`GPU shader "${k}" failed to compile: ${errs.map(m => m.message).join('; ')}`)
    }
    await this.dev.queue.onSubmittedWorkDone()
  }

  get(name: string) {
    const b = this.buffers.get(name)
    if (!b) throw new Error(`Missing GPU weight: ${name}`)
    return b
  }

  destroy() {
    if (this.destroyed) return
    this.destroyed = true
    for (const b of this.buffers.values()) b.destroy()
    this.buffers.clear()
  }
}

export const align4 = (n: number) => Math.ceil(n / 4) * 4
const UNIFORM_SLOT = 256

type Item = { name: string; src: GPUBuffer; srcOff: number; len: number }
type Rec = { k: Kernel; slot: number; bufs: GPUBuffer[]; wg: [number, number, number] } | { flush: number }

/**
 * Records the dispatches of one pass, then runs them in one submission. Results to copy back are named with `keep`
 * while a block is recorded; `endLayer` copies them to that block's staging buffer (scratch buffers are reused by
 * the next block).
 */
export class PassBuilder {
  private uniforms: ArrayBuffer[] = []
  private recs: Rec[] = []
  private layerOut: Item[][] = []
  private cur: Item[] = []
  private finalOut: Item[] = []
  private temp: GPUBuffer[] = []

  constructor(readonly gw: GpuWeights) {}

  /** Records a dispatch of kernel k: uniform values (u32, or { f } for f32), buffers bound from 1, workgroups. */
  run(k: Kernel, vals: (number | { f: number })[], bufs: GPUBuffer[], wg: [number, number, number]) {
    const a = new ArrayBuffer(UNIFORM_SLOT)
    const u = new Uint32Array(a), f = new Float32Array(a)
    vals.forEach((v, i) => { if (typeof v === 'number') u[i] = v; else f[i] = v.f })
    this.uniforms.push(a)
    this.recs.push({ k, slot: this.uniforms.length - 1, bufs, wg })
  }

  /** Copies len floats of src (from float srcOff) back as result `name` of the current block. */
  keep(name: string, src: GPUBuffer, len: number, srcOff = 0) { this.cur.push({ name, src, srcOff: srcOff * 4, len }) }
  endLayer() { this.recs.push({ flush: this.layerOut.length }); this.layerOut.push(this.cur); this.cur = [] }
  keepFinal(name: 'ln_f' | 'logits', src: GPUBuffer, len: number) { this.finalOut.push({ name, src, srcOff: 0, len }) }

  /** A read-only buffer holding `data`, freed after the pass. */
  data(data: Float32Array): GPUBuffer {
    const b = this.gw.dev.createBuffer({ size: Math.max(16, align4(data.byteLength)), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true })
    new Float32Array(b.getMappedRange()).set(data)
    b.unmap()
    this.temp.push(b)
    return b
  }

  /** Workgroups for an element-wise kernel over len values (256 per workgroup). */
  static elementwise(len: number): [number, number, number] {
    const groups = Math.ceil(len / 256)
    return [Math.min(groups, 65535), Math.ceil(groups / 65535), 1]
  }

  /** Encodes everything recorded into `enc`, submits it and waits for the results. */
  async execute(enc: GPUCommandEncoder, p0: number, n: number, t0: number, afterSubmit: () => void): Promise<GpuPass> {
    const dev = this.gw.dev
    const ubuf = dev.createBuffer({ label: 'uniforms', size: this.uniforms.length * UNIFORM_SLOT, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    const all = new Uint8Array(this.uniforms.length * UNIFORM_SLOT)
    this.uniforms.forEach((a, i) => all.set(new Uint8Array(a), i * UNIFORM_SLOT))
    dev.queue.writeBuffer(ubuf, 0, all)

    // staging buffers: one per block plus one for the final ops
    const stagingOf = (items: Item[]) => dev.createBuffer({ size: Math.max(16, items.reduce((a, it) => a + it.len * 4, 0)), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const staging = this.layerOut.map(stagingOf)
    const finalStaging = stagingOf(this.finalOut)
    const copyAll = (items: Item[], dst: GPUBuffer) => {
      let o = 0
      for (const it of items) { enc.copyBufferToBuffer(it.src, it.srcOff, dst, o, it.len * 4); o += it.len * 4 }
    }

    for (const r of this.recs) {
      if ('flush' in r) { copyAll(this.layerOut[r.flush], staging[r.flush]); continue }
      const pipe = this.gw.pipelines.get(r.k)!
      const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: ubuf, offset: r.slot * UNIFORM_SLOT, size: 64 } }]
      r.bufs.forEach((b, i) => entries.push({ binding: i + 1, resource: { buffer: b } }))
      const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries })
      const pass = enc.beginComputePass()
      pass.setPipeline(pipe)
      pass.setBindGroup(0, bg)
      pass.dispatchWorkgroups(...r.wg)
      pass.end()
    }
    copyAll(this.finalOut, finalStaging)
    dev.queue.submit([enc.finish()])
    afterSubmit()

    const read = async (b: GPUBuffer) => { await b.mapAsync(GPUMapMode.READ); const a = new Float32Array(b.getMappedRange().slice(0)); b.unmap(); b.destroy(); return a }
    try {
      const [layerData, finalData] = await Promise.all([Promise.all(staging.map(read)), read(finalStaging)])
      const layers = this.layerOut.map((items, l) => {
        const o: GpuLayerOut = {}
        let off = 0
        for (const it of items) { o[it.name] = layerData[l].subarray(off, off + it.len); off += it.len }
        return o
      })
      const fin: Record<string, Float32Array> = {}
      let off = 0
      for (const it of this.finalOut) { fin[it.name] = finalData.subarray(off, off + it.len); off += it.len }
      return { p0, n, layers, ln_f: fin.ln_f, logits: fin.logits, ms: performance.now() - t0 }
    } finally {
      ubuf.destroy()
      for (const b of this.temp) b.destroy()
    }
  }
}

/**
 * One run's state on the GPU: per-block caches of every position computed so far (the KV cache) and scratch buffers
 * reused between passes. Subclasses compute the pass of one architecture.
 */
export abstract class GpuRun {
  /** caches[c][l]: cache c of block l, cacheWidths[c] floats per position */
  protected caches: GPUBuffer[][]
  private cacheRows = 0
  private scratch = new Map<string, GPUBuffer>()
  private disposed = false

  constructor(readonly gw: GpuWeights, private readonly cacheWidths: number[]) {
    this.caches = cacheWidths.map(() => [])
  }

  protected get dev() { return this.gw.dev }
  protected get cfg() { return this.gw.weights.config }

  /**
   * Computes one pass for n new tokens at positions p0..p0+n-1, whose embeddings are `embed` ([n, d], computed on the
   * CPU, steering of block 0 included). Positions before p0 must have been computed by earlier passes of this run.
   * Ablation factors and steering are applied on the GPU, at the same ops as on the CPU.
   */
  abstract pass(embed: Float32Array, p0: number, n: number, ablation: Ablation, steer?: Steer | null): Promise<GpuPass>

  protected checkAlive() { if (this.disposed) throw new Error('GPU run was released') }

  /** A scratch buffer of at least `bytes`, reused between passes. */
  protected buf(name: string, bytes: number): GPUBuffer {
    const have = this.scratch.get(name)
    if (have && have.size >= bytes) return have
    have?.destroy()
    const b = this.dev.createBuffer({ label: name, size: Math.max(16, align4(bytes)), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
    this.scratch.set(name, b)
    return b
  }

  /**
   * Makes room for `rows` positions in the caches, keeping the rows already there. Returns the replaced buffers,
   * to destroy once the pass that copies them has been submitted.
   */
  protected growCaches(rows: number, enc: GPUCommandEncoder): GPUBuffer[] {
    if (rows <= this.cacheRows) return []
    const old: GPUBuffer[] = []
    let cap = Math.max(64, this.cacheRows)
    while (cap < rows) cap *= 2
    this.cacheWidths.forEach((width, c) => {
      for (let l = 0; l < this.cfg.nLayer; l++) {
        const b = this.dev.createBuffer({ label: `cache ${c} block ${l}`, size: cap * width * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
        const prev = this.caches[c][l]
        if (prev) { enc.copyBufferToBuffer(prev, 0, b, 0, this.cacheRows * width * 4); old.push(prev) }
        this.caches[c][l] = b
      }
    })
    this.cacheRows = cap
    return old
  }

  /** The head factors of block l (1 = unchanged, 0 = switched off) as a GPU buffer. */
  protected headScales(pb: PassBuilder, ablation: Ablation, l: number) {
    const s = new Float32Array(this.cfg.nHead)
    for (let h = 0; h < s.length; h++) s[h] = ablation.headScale(l, h)
    return pb.data(s)
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    for (const c of this.caches) for (const b of c) b.destroy()
    for (const b of this.scratch.values()) b.destroy()
    this.caches = this.cacheWidths.map(() => [])
    this.scratch.clear()
  }
}
