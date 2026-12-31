import { log } from '../log'

// Loading model weights from a .safetensors file (GPT-2 or Llama-style models such as SmolLM2).
// Format: 8-byte little-endian header length, JSON header, then raw tensor bytes.

import type { ArchId } from './model'
import { MODELS, MODEL_LIST, hfUrl, legacyHfUrl, localUrl, type ModelDef } from './models'
import { ModelSafetyError, checkFingerprint, checkFinite, checkTensors, isLlamaLayout, readSafetensorsHeader, sha256Hex, type FileCheck } from './integrity'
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

/**
 * Read a .safetensors file. Its structure is always checked; `scanNumbers` can be turned off for a file whose
 * fingerprint matched, because the published file is known to hold finite numbers only.
 */
export function parseSafetensors(buf: ArrayBuffer, hf?: HfConfig, scanNumbers = true): Weights {
  const t0 = performance.now()
  const entries = readSafetensorsHeader(buf)
  checkTensors(entries, hf)
  const tensors: Tensor[] = []
  for (const { rawName, name, dtype, shape, start, end, skipped } of entries) {
    if (skipped) continue
    let data: Float32Array
    if (dtype === 'F32') {
      data = start % 4 === 0
        ? new Float32Array(buf, start, (end - start) / 4)
        : new Float32Array(buf.slice(start, end))
    } else if (dtype === 'F16' || dtype === 'BF16') {
      const raw = new Uint16Array(buf.slice(start, end))
      data = dtype === 'F16' ? f16ToF32(raw) : bf16ToF32(raw)
    } else {
      throw new Error(`Unsupported dtype ${dtype} for ${rawName}`)
    }
    if (scanNumbers) checkFinite(name, data)
    tensors.push({ name, shape, data })
  }
  const w = new Weights(tensors, hf)
  const dtypes = [...new Set(entries.map(e => e.dtype))]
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

/** The cached copy of a file: under its pinned URL, or under the URL that versions before v1.1 used. */
async function matchCached(cache: Cache, def: ModelDef, file: string): Promise<Response | undefined> {
  return await cache.match(hfUrl(def, file)) ?? await cache.match(legacyHfUrl(def, file))
}

/**
 * With `VITE_ALLOW_UNREGISTERED_MODELS=1 npm run dev`, a different file in public/models (such as a small
 * random-weight model for UI work) is loaded as "unregistered" instead of being refused. Never available in a build.
 */
const allowUnregistered = () => !!import.meta.env?.DEV && import.meta.env.VITE_ALLOW_UNREGISTERED_MODELS === '1'

/** Compare a file with the manifest before anything else uses it. */
async function verify(def: ModelDef, file: string, buf: ArrayBuffer, kind: SourceKind): Promise<FileCheck> {
  try {
    const check = await checkFingerprint(file, buf, def.published[file])
    if (check.status === 'verified') log.info('weights', `${def.name} ${file}: SHA-256 matches the published file`, { ms: check.ms })
    else log.warn('weights', `${def.name} ${file}: SHA-256 not checked (it needs localhost or HTTPS)`)
    return check
  } catch (e) {
    if (kind === 'local' && allowUnregistered()) {
      log.warn('weights', `${def.name} ${file} is not the published file; loaded because VITE_ALLOW_UNREGISTERED_MODELS is set`)
      return { file, status: 'unregistered', reason: 'dev', sha256: await sha256Hex(buf), ms: 0 }
    }
    log.error('weights', `${def.name} ${file} from ${SOURCE_LABEL[kind]} was refused`, e)
    if (e instanceof ModelSafetyError) e.source = kind
    throw e
  }
}

/** Load one file of a model: local copy (npm run download-model) → browser cache → Hugging Face. */
async function loadFile(def: ModelDef, file: string, onProgress: Progress): Promise<{ buf: ArrayBuffer; source: string; check: FileCheck }> {
  const t0 = performance.now()
  const { buf, kind, url, check } = await fetchFile(def, file, onProgress)
  sourceStore.record({ model: def.id, file, kind, url, bytes: buf.byteLength, time: localTime(), ms: Math.round(performance.now() - t0), check })
  return { buf, source: SOURCE_LABEL[kind], check }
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
    try { if (cache && await matchCached(cache, def, file)) continue } catch { /* not cached */ }
    files.push(file)
  }
  const bytes = files.reduce((n, f) => n + def.published[f].bytes, 0)
  log.info('weights', files.length ? `${def.name} needs a download from Hugging Face` : `${def.name} needs no download`, { files, bytes })
  return { files, bytes }
}

async function fetchFile(def: ModelDef, file: string, onProgress: Progress): Promise<{ buf: ArrayBuffer; kind: SourceKind; url: string; check: FileCheck }> {
  const local = localUrl(def, file)
  const remote = hfUrl(def, file)
  const prog = onProgress
  // 1. Local file served by Vite from public/models
  try {
    const head = await headLocal(local)
    if (head) {
      log.info('weights', `Reading local file ${local}`, { bytes: Number(head.headers.get('content-length') || 0) })
      const res = await fetch(local)
      const buf = await readWithProgress(res, prog, 'Reading local file')
      return { buf, kind: 'local', url: new URL(local, location.href).href, check: await verify(def, file, buf, 'local') }
    }
    log.info('weights', `No local file at public${local} (run npm run download-model${def.id === 'gpt2' ? '' : ' -- ' + def.id} to add one)`)
  } catch (e) {
    if (e instanceof ModelSafetyError) throw e // a wrong file is reported, not silently replaced by another copy
    log.warn('weights', `Reading the local file ${local} failed`, e)
  }

  // 2. Browser cache
  let cache: Cache | undefined
  try {
    cache = await caches.open(CACHE_NAME)
    const hit = await matchCached(cache, def, file)
    if (hit) {
      log.info('weights', `Reading ${def.name} ${file} from browser cache`)
      const buf = await readWithProgress(hit, prog, 'Reading browser cache')
      return { buf, kind: 'cache', url: remote, check: await verify(def, file, buf, 'cache') }
    }
    log.info('weights', `${def.name} ${file} not in browser cache`)
  } catch (e) {
    if (e instanceof ModelSafetyError) throw e
    log.warn('weights', 'Browser cache unavailable', e)
    cache = undefined
  }

  // 3. Hugging Face
  const t0 = performance.now()
  log.info('weights', `Downloading ${remote}`)
  const res = await fetch(remote)
  if (!res.ok) throw new Error(`Download of ${file} failed: HTTP ${res.status}`)
  const buf = await readWithProgress(res, prog, 'Downloading from Hugging Face')
  log.info('weights', 'Download finished', { file, bytes: buf.byteLength, ms: Math.round(performance.now() - t0) })
  const check = await verify(def, file, buf, 'hf') // before saving, so a wrong file never enters the cache
  if (cache) {
    try {
      await cache.put(remote, new Response(buf, { headers: { 'content-type': 'application/octet-stream', 'content-length': String(buf.byteLength) } }))
      log.info('weights', `Saved ${file} to browser cache`)
    } catch (e) { log.warn('weights', `Could not save ${file} to browser cache`, e) }
  }
  return { buf, kind: 'hf', url: remote, check }
}

export interface LoadedModel {
  def: ModelDef
  weights: Weights
  /** tokenizer.json text (models that do not use the bundled GPT-2 tokenizer) */
  tokenizerJson?: string
  source: string
  /** result of the safety checks for each file that was read */
  checks: FileCheck[]
}

/** A model's small files: config.json and tokenizer.json (only models that have them). */
export async function loadExtras(def: ModelDef): Promise<{ hf?: HfConfig; tokenizerJson?: string; checks: FileCheck[] }> {
  const checks: FileCheck[] = []
  const text = async (file: string) => {
    if (!def.files.includes(file)) return undefined
    const { buf, check } = await loadFile(def, file, () => {})
    checks.push(check)
    return new TextDecoder().decode(buf)
  }
  const config = await text('config.json')
  const tokenizerJson = await text('tokenizer.json')
  return { hf: config === undefined ? undefined : JSON.parse(config) as HfConfig, tokenizerJson, checks }
}

/** Load a model's weights (and its config and tokenizer, if it has them). */
export async function loadModel(def: ModelDef, onProgress: Progress): Promise<LoadedModel> {
  const t0 = performance.now()
  sourceStore.clear(def.id)
  const { hf, tokenizerJson, checks } = await loadExtras(def)
  const { buf, source, check } = await loadFile(def, 'model.safetensors', onProgress)
  const weights = parseSafetensors(buf, hf, check.status !== 'verified')
  log.info('weights', `${def.name} loaded from ${source}`, { ms: Math.round(performance.now() - t0) })
  return { def, weights, tokenizerJson, source, checks: [...checks, check] }
}

/**
 * Load a .safetensors file chosen by the user. The architecture is read from its weight names; Llama files carry no
 * tokenizer or head counts, so those come from SmolLM2-Instruct's config.json and tokenizer.json.
 */
export async function loadPickedFile(f: File): Promise<LoadedModel> {
  const t0 = performance.now()
  const file = 'model.safetensors'
  const buf = await f.arrayBuffer()
  try {
    const def = isLlamaLayout(readSafetensorsHeader(buf)) ? MODELS['smollm2-135m-instruct'] : MODELS.gpt2
    const sha256 = await sha256Hex(buf)
    const known = sha256 !== null && MODEL_LIST.some(m => m.published[file].sha256 === sha256)
    const check: FileCheck = {
      file, sha256, ms: Math.round(performance.now() - t0),
      ...(known ? { status: 'verified' } : { status: 'unregistered', reason: sha256 === null ? 'no-crypto' : 'unlisted' }),
    }
    sourceStore.clear(def.id)
    const { hf, tokenizerJson, checks } = await loadExtras(def)
    const weights = parseSafetensors(buf, hf, !known)
    if (known) log.info('weights', `${f.name}: SHA-256 matches a published file`)
    else log.warn('weights', `${f.name} is well-formed but not a registered file, so its origin is unknown`, { sha256 })
    sourceStore.record({ model: def.id, file, kind: 'picked', url: f.name, bytes: f.size, time: localTime(), ms: Math.round(performance.now() - t0), check })
    return { def, weights, tokenizerJson, source: f.name, checks: [...checks, check] }
  } catch (e) {
    if (e instanceof ModelSafetyError) e.source ??= 'picked' // unless config.json or tokenizer.json was the wrong file
    throw e
  }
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
    for (const f of def.files) { await cache.delete(hfUrl(def, f)); await cache.delete(legacyHfUrl(def, f)) }
    log.info('weights', `Removed ${def.name} from the browser cache`)
  } catch (e) { log.warn('weights', `Removing ${def.name} from the browser cache failed`, e) }
}

/** Size in bytes of one file in the browser cache, or null when it is not cached. */
export async function cachedSize(def: ModelDef, file: string): Promise<number | null> {
  try {
    const hit = await matchCached(await caches.open(CACHE_NAME), def, file)
    if (!hit) return null
    const n = Number(hit.headers.get('content-length') || 0)
    return n > 0 ? n : (await hit.arrayBuffer()).byteLength
  } catch { return null }
}

export async function clearWeightCache() {
  try { await caches.delete(CACHE_NAME); log.info('weights', 'Browser cache cleared') } catch (e) { log.warn('weights', 'Clearing the browser cache failed', e) }
}
