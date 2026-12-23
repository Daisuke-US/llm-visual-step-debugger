import { log } from '../log'

// Loading model weights from a .safetensors file (GPT-2 or Llama-style models such as SmolLM2).
// Format: 8-byte little-endian header length, JSON header, then raw tensor bytes.

import type { ArchId } from './model'
import { MODELS, hfUrl, localUrl, type ModelDef } from './models'
import { sourceStore, SOURCE_LABEL, type SourceKind } from './sources'
import { localTime } from '../log'

export interface Tensor {
  name: string
  shape: number[]
  data: Float32Array
}

export interface ModelConfig {
  arch: ArchId
  nLayer: number
  /** query heads */
  nHead: number
  /** key/value heads (= nHead in GPT-2; fewer in Llama with grouped-query attention) */
  nKvHead: number
  headDim: number
  nEmbd: number
  /** MLP width (neurons) */
  nInner: number
  nVocab: number
  nCtx: number
  /** RoPE base (Llama only) */
  ropeTheta: number
  /** epsilon of the normalisation layers */
  eps: number
}

/** The fields of a Hugging Face config.json that we use. */
export interface HfConfig {
  num_attention_heads?: number
  num_key_value_heads?: number
  head_dim?: number
  rope_theta?: number
  rms_norm_eps?: number
  max_position_embeddings?: number
  rope_scaling?: unknown
}

export class Weights {
  readonly tensors = new Map<string, Tensor>()
  readonly config: ModelConfig

  constructor(tensors: Tensor[], hf: HfConfig = {}) {
    for (const t of tensors) this.tensors.set(t.name, t)
    if (this.tensors.has('embed_tokens.weight')) {
      // Llama layout (SmolLM2): nn.Linear weights are stored [out, in]
      const emb = this.get('embed_tokens.weight')
      let nLayer = 0
      while (this.tensors.has(`layers.${nLayer}.input_layernorm.weight`)) nLayer++
      const nEmbd = emb.shape[1]
      const headDim = hf.head_dim ?? (hf.num_attention_heads ? nEmbd / hf.num_attention_heads : 64)
      const nHead = hf.num_attention_heads ?? this.get('layers.0.self_attn.q_proj.weight').shape[0] / headDim
      const nKvHead = hf.num_key_value_heads ?? this.get('layers.0.self_attn.k_proj.weight').shape[0] / headDim
      this.config = {
        arch: 'llama', nLayer, nHead, nKvHead, headDim, nEmbd,
        nInner: this.get('layers.0.mlp.gate_proj.weight').shape[0],
        nVocab: emb.shape[0],
        nCtx: hf.max_position_embeddings ?? 8192,
        ropeTheta: hf.rope_theta ?? 100000,
        eps: hf.rms_norm_eps ?? 1e-5,
      }
    } else {
      const wte = this.get('wte.weight')
      const wpe = this.get('wpe.weight')
      let nLayer = 0
      while (this.tensors.has(`h.${nLayer}.ln_1.weight`)) nLayer++
      const nEmbd = wte.shape[1]
      this.config = {
        arch: 'gpt2', nLayer, nHead: nEmbd / 64, nKvHead: nEmbd / 64, headDim: 64, nEmbd,
        nInner: 4 * nEmbd, nVocab: wte.shape[0], nCtx: wpe.shape[0], ropeTheta: 0, eps: 1e-5,
      }
    }
  }

  get(name: string): Tensor {
    const t = this.tensors.get(name)
    if (!t) throw new Error(`Missing weight: ${name}`)
    return t
  }

  /** Parameter tensors in a stable, readable order (skips attention mask buffers). */
  list(): Tensor[] {
    const key = (n: string) => n.replace(/\d+/g, d => d.padStart(4, '0'))
    return [...this.tensors.values()].sort((a, b) => (key(a.name) < key(b.name) ? -1 : 1))
  }

  totalParams(): number {
    let n = 0
    for (const t of this.tensors.values()) n += t.data.length
    return n
  }
}

function f16ToF32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) {
    const h = src[i]
    const s = h & 0x8000 ? -1 : 1
    const e = (h >> 10) & 0x1f
    const f = h & 0x3ff
    if (e === 0) out[i] = s * 2 ** -14 * (f / 1024)
    else if (e === 31) out[i] = f ? NaN : s * Infinity
    else out[i] = s * 2 ** (e - 15) * (1 + f / 1024)
  }
  return out
}

function bf16ToF32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length)
  const u = new Uint32Array(out.buffer)
  for (let i = 0; i < src.length; i++) u[i] = src[i] << 16
  return out
}

export function parseSafetensors(buf: ArrayBuffer, hf?: HfConfig): Weights {
  const t0 = performance.now()
  if (buf.byteLength < 16) throw new Error(`File too small to be a .safetensors file (${buf.byteLength} bytes)`)
  const view = new DataView(buf)
  const headerLen = Number(view.getBigUint64(0, true))
  const headerJson = new TextDecoder().decode(new Uint8Array(buf, 8, headerLen))
  if (headerLen <= 0 || headerLen > buf.byteLength - 8) throw new Error(`Not a .safetensors file (header length ${headerLen})`)
  const header = JSON.parse(headerJson) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>
  const base = 8 + headerLen
  const tensors: Tensor[] = []
  for (const [rawName, info] of Object.entries(header)) {
    if (rawName === '__metadata__') continue
    // Normalise names: drop the "transformer." (GPT-2) or "model." (Llama) prefix, skip non-parameter buffers.
    // lm_head.weight is skipped: both models reuse the token embedding as their output matrix.
    const name = rawName.replace(/^(transformer|model)\./, '')
    if (/\.attn\.(masked_)?bias$/.test(name) || /rotary_emb\.inv_freq$/.test(name) || name === 'lm_head.weight') continue
    const [start, end] = info.data_offsets
    const byteStart = base + start
    const byteLen = end - start
    let data: Float32Array
    if (info.dtype === 'F32') {
      data = byteStart % 4 === 0
        ? new Float32Array(buf, byteStart, byteLen / 4)
        : new Float32Array(buf.slice(byteStart, byteStart + byteLen))
    } else if (info.dtype === 'F16' || info.dtype === 'BF16') {
      const raw = new Uint16Array(buf.slice(byteStart, byteStart + byteLen))
      data = info.dtype === 'F16' ? f16ToF32(raw) : bf16ToF32(raw)
    } else {
      throw new Error(`Unsupported dtype ${info.dtype} for ${rawName}`)
    }
    tensors.push({ name, shape: info.shape, data })
  }
  const w = new Weights(tensors, hf)
  const dtypes = [...new Set(Object.entries(header).filter(([k]) => k !== '__metadata__').map(([, v]) => v.dtype))]
  log.info('weights', 'Parsed safetensors', { bytes: buf.byteLength, tensors: tensors.length, dtypes, params: w.totalParams(), config: w.config, ms: Math.round(performance.now() - t0) })
  return w
}

export const CACHE_NAME = 'llm-step-debugger-v1'

export type Progress = (loaded: number, total: number, phase: string) => void

async function readWithProgress(res: Response, onProgress: Progress, phase: string): Promise<ArrayBuffer> {
  const total = Number(res.headers.get('content-length') || 0)
  if (!res.body) return res.arrayBuffer()
  const reader = res.body.getReader()
  let buf = new Uint8Array(total > 0 ? total : 64 * 1024 * 1024)
  let loaded = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (loaded + value.length > buf.length) {
      const bigger = new Uint8Array(Math.max(buf.length * 2, loaded + value.length))
      bigger.set(buf.subarray(0, loaded))
      buf = bigger
    }
    buf.set(value, loaded)
    loaded += value.length
    onProgress(loaded, total, phase)
  }
  return loaded === buf.length ? buf.buffer : buf.slice(0, loaded).buffer
}

/** Load one file of a model: local copy (npm run download-model) → browser cache → Hugging Face. */
async function loadFile(def: ModelDef, file: string, onProgress: Progress): Promise<{ buf: ArrayBuffer; source: string }> {
  const t0 = performance.now()
  const { buf, kind, url } = await fetchFile(def, file, onProgress)
  sourceStore.record({ model: def.id, file, kind, url, bytes: buf.byteLength, time: localTime(), ms: Math.round(performance.now() - t0) })
  return { buf, source: SOURCE_LABEL[kind] }
}

/** The HEAD response of a file in public/models, or null when there is none (a hosted copy or the dev server answers with the app's HTML page). */
async function headLocal(local: string): Promise<Response | null> {
  const head = await fetch(local, { method: 'HEAD' })
  const type = head.headers.get('content-type') || ''
  return head.ok && !type.includes('text/html') ? head : null
}

export interface DownloadPlan {
  /** files that would come from Hugging Face */
  files: string[]
  /** their approximate total size in bytes */
  bytes: number
}

/** Which of a model's files are neither in public/models nor in the browser cache, so loading it would download them from Hugging Face. */
export async function downloadPlan(def: ModelDef): Promise<DownloadPlan> {
  const files: string[] = []
  let cache: Cache | undefined
  try { cache = await caches.open(CACHE_NAME) } catch { cache = undefined }
  for (const file of def.files) {
    try { if (await headLocal(localUrl(def, file))) continue } catch { /* no local file */ }
    try { if (cache && await cache.match(hfUrl(def, file))) continue } catch { /* not cached */ }
    files.push(file)
  }
  const bytes = files.reduce((n, f) => n + (def.fileBytes[f] ?? 0), 0)
  log.info('weights', files.length ? `${def.name} needs a download from Hugging Face` : `${def.name} needs no download`, { files, bytes })
  return { files, bytes }
}

async function fetchFile(def: ModelDef, file: string, onProgress: Progress): Promise<{ buf: ArrayBuffer; kind: SourceKind; url: string }> {
  const local = localUrl(def, file)
  const remote = hfUrl(def, file)
  const prog = onProgress
  // 1. Local file served by Vite from public/models
  try {
    const head = await headLocal(local)
    if (head) {
      log.info('weights', `Reading local file ${local}`, { bytes: Number(head.headers.get('content-length') || 0) })
      const res = await fetch(local)
      return { buf: await readWithProgress(res, prog, 'Reading local file'), kind: 'local', url: new URL(local, location.href).href }
    }
    log.info('weights', `No local file at public${local} (run npm run download-model${def.id === 'gpt2' ? '' : ' -- ' + def.id} to add one)`)
  } catch (e) { log.warn('weights', `Reading the local file ${local} failed`, e) }

  // 2. Browser cache
  let cache: Cache | undefined
  try {
    cache = await caches.open(CACHE_NAME)
    const hit = await cache.match(remote)
    if (hit) {
      log.info('weights', `Reading ${def.name} ${file} from browser cache`)
      return { buf: await readWithProgress(hit, prog, 'Reading browser cache'), kind: 'cache', url: remote }
    }
    log.info('weights', `${def.name} ${file} not in browser cache`)
  } catch (e) { log.warn('weights', 'Browser cache unavailable', e); cache = undefined }

  // 3. Hugging Face
  const t0 = performance.now()
  log.info('weights', `Downloading ${remote}`)
  const res = await fetch(remote)
  if (!res.ok) throw new Error(`Download of ${file} failed: HTTP ${res.status}`)
  const buf = await readWithProgress(res, prog, 'Downloading from Hugging Face')
  log.info('weights', 'Download finished', { file, bytes: buf.byteLength, ms: Math.round(performance.now() - t0) })
  if (cache) {
    try {
      await cache.put(remote, new Response(buf, { headers: { 'content-type': 'application/octet-stream', 'content-length': String(buf.byteLength) } }))
      log.info('weights', `Saved ${file} to browser cache`)
    } catch (e) { log.warn('weights', `Could not save ${file} to browser cache`, e) }
  }
  return { buf, kind: 'hf', url: remote }
}

export interface LoadedModel {
  def: ModelDef
  weights: Weights
  /** tokenizer.json text (models that do not use the bundled GPT-2 tokenizer) */
  tokenizerJson?: string
  source: string
}

/** A model's small files: config.json and tokenizer.json (only models that have them). */
export async function loadExtras(def: ModelDef): Promise<{ hf?: HfConfig; tokenizerJson?: string }> {
  const text = (b: ArrayBuffer) => new TextDecoder().decode(b)
  const none: Progress = () => {}
  const hf = def.files.includes('config.json') ? JSON.parse(text((await loadFile(def, 'config.json', none)).buf)) as HfConfig : undefined
  const tokenizerJson = def.files.includes('tokenizer.json') ? text((await loadFile(def, 'tokenizer.json', none)).buf) : undefined
  return { hf, tokenizerJson }
}

/** Load a model's weights (and its config and tokenizer, if it has them). */
export async function loadModel(def: ModelDef, onProgress: Progress): Promise<LoadedModel> {
  const t0 = performance.now()
  const { hf, tokenizerJson } = await loadExtras(def)
  const { buf, source } = await loadFile(def, 'model.safetensors', onProgress)
  const weights = parseSafetensors(buf, hf)
  log.info('weights', `${def.name} loaded from ${source}`, { ms: Math.round(performance.now() - t0) })
  return { def, weights, tokenizerJson, source }
}

/** GPT-2 only (kept for callers that do not choose a model). */
export async function loadWeights(onProgress: Progress): Promise<{ weights: Weights; source: string }> {
  const m = await loadModel(MODELS.gpt2, onProgress)
  return { weights: m.weights, source: m.source }
}

/** Remove one model's files from the browser cache. */
export async function clearModelCache(def: ModelDef) {
  try {
    const cache = await caches.open(CACHE_NAME)
    for (const f of def.files) await cache.delete(hfUrl(def, f))
    log.info('weights', `Removed ${def.name} from the browser cache`)
  } catch (e) { log.warn('weights', `Removing ${def.name} from the browser cache failed`, e) }
}

/** Size in bytes of one file in the browser cache, or null when it is not cached. */
export async function cachedSize(def: ModelDef, file: string): Promise<number | null> {
  try {
    const hit = await (await caches.open(CACHE_NAME)).match(hfUrl(def, file))
    if (!hit) return null
    const n = Number(hit.headers.get('content-length') || 0)
    return n > 0 ? n : (await hit.arrayBuffer()).byteLength
  } catch { return null }
}

export async function clearWeightCache() {
  try { await caches.delete(CACHE_NAME); log.info('weights', 'Browser cache cleared') } catch (e) { log.warn('weights', 'Clearing the browser cache failed', e) }
}
