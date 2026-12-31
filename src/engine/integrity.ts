// Safety checks for model files, run before any value of a file is used:
//   1. source       files come from a pinned commit on Hugging Face (modelManifest.json)
//   2. fingerprint  the SHA-256 of every file is compared with the manifest, each time the file is read
//   3. structure    the .safetensors layout must be exact: no gaps, no trailing data, only known tensors with the right shapes
//   4. numbers      no NaN or infinity in the weights
// A matching fingerprint proves that a file is the one the publisher released, not that the model itself behaves well.

import type { SourceKind } from './sources'
import type { HfConfig } from './weights'

export type Gate = 'fingerprint' | 'structure' | 'numbers'

/** What is wrong with a file (the UI words each case in the user's language). */
export type SafetyCode =
  | 'fingerprint-mismatch' | 'not-safetensors' | 'bad-entry' | 'size-mismatch' | 'gap' | 'trailing-data'
  | 'unknown-tensor' | 'duplicate-tensor' | 'missing-tensor' | 'wrong-shape' | 'not-finite'

/** The file must not be used. */
export class ModelSafetyError extends Error {
  /** where the refused file was read from (set by the loader; decides how the user can replace it) */
  source?: SourceKind
  constructor(readonly gate: Gate, readonly code: SafetyCode, message: string, readonly detail: Record<string, string | number> = {}) {
    super(message)
    this.name = 'ModelSafetyError'
  }
}

/** verified = same SHA-256 as the manifest; unregistered = well-formed, but nobody can say who made it. */
export type SafetyStatus = 'verified' | 'unregistered'

/** Why a file is unregistered: not in the manifest, no way to compute SHA-256 here, or allowed by the development switch. */
export type UnregisteredReason = 'unlisted' | 'no-crypto' | 'dev'

export interface FileCheck {
  file: string
  status: SafetyStatus
  reason?: UnregisteredReason
  /** null when this page cannot compute it (no crypto.subtle outside localhost and HTTPS) */
  sha256: string | null
  ms: number
}

export interface ManifestFile { bytes: number; sha256: string }

/** SHA-256 in lower-case hex, or null where the browser offers no crypto.subtle (plain http on another host). */
export async function sha256Hex(buf: ArrayBuffer): Promise<string | null> {
  if (!globalThis.crypto?.subtle) return null
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', buf))
  return Array.from(hash, b => b.toString(16).padStart(2, '0')).join('')
}

/** Compare one file of a listed model with its manifest entry. Throws when it differs. */
export async function checkFingerprint(file: string, buf: ArrayBuffer, expected: ManifestFile): Promise<FileCheck> {
  const t0 = performance.now()
  const mismatch = (actual: string) => new ModelSafetyError('fingerprint', 'fingerprint-mismatch',
    `${file} is not the published file (expected ${expected.sha256 || 'a registered SHA-256'}, got ${actual}). It may be damaged or replaced: delete it and load the model again.`,
    { file, expected: expected.sha256, actual, expectedBytes: expected.bytes, actualBytes: buf.byteLength })
  if (buf.byteLength !== expected.bytes) throw mismatch(`${buf.byteLength} bytes instead of ${expected.bytes}`)
  const sha256 = await sha256Hex(buf)
  if (sha256 !== null && sha256 !== expected.sha256) throw mismatch(sha256)
  return { file, ...(sha256 === null ? { status: 'unregistered', reason: 'no-crypto' } : { status: 'verified' }), sha256, ms: Math.round(performance.now() - t0) }
}

const DTYPE_BYTES: Record<string, number> = {
  BOOL: 1, U8: 1, I8: 1, I16: 2, U16: 2, F16: 2, BF16: 2, I32: 4, U32: 4, F32: 4, I64: 8, U64: 8, F64: 8,
}
/** The limit of the official safetensors library. */
const MAX_HEADER = 100_000_000

export interface TensorEntry {
  /** name in the file */
  rawName: string
  /** name without the "transformer." (GPT-2) or "model." (Llama) prefix */
  name: string
  dtype: string
  shape: number[]
  /** absolute byte range in the file */
  start: number
  end: number
  /** a buffer or tied copy the app does not read */
  skipped: boolean
}

const isCount = (x: unknown): x is number => Number.isSafeInteger(x) && (x as number) >= 0

/** Read the header of a .safetensors file and check that its tensors fill the rest of the file exactly. */
export function readSafetensorsHeader(buf: ArrayBuffer): TensorEntry[] {
  const notSafetensors = (why: string) => new ModelSafetyError('structure', 'not-safetensors', `Not a .safetensors file (${why})`)
  if (buf.byteLength < 10) throw notSafetensors(`only ${buf.byteLength} bytes`)
  const headerLen = Number(new DataView(buf).getBigUint64(0, true))
  if (headerLen < 2 || headerLen > MAX_HEADER || headerLen > buf.byteLength - 8) throw notSafetensors(`header length ${headerLen}`)
  let header: unknown
  try { header = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(buf, 8, headerLen))) } catch { throw notSafetensors('unreadable header') }
  if (typeof header !== 'object' || header === null || Array.isArray(header)) throw notSafetensors('unreadable header')

  const base = 8 + headerLen
  const entries: TensorEntry[] = []
  const names = new Set<string>()
  for (const [rawName, info] of Object.entries(header as Record<string, Record<string, unknown> | null>)) {
    if (rawName === '__metadata__') continue
    const bad = (why: string) => new ModelSafetyError('structure', 'bad-entry', `Bad header entry for ${rawName}: ${why}`, { tensor: rawName })
    const dtype = info?.dtype, shape = info?.shape, offsets = info?.data_offsets
    if (typeof dtype !== 'string' || !Object.hasOwn(DTYPE_BYTES, dtype)) throw bad(`unknown dtype ${String(dtype)}`)
    if (!Array.isArray(shape) || !shape.every(isCount)) throw bad('invalid shape')
    if (!Array.isArray(offsets) || offsets.length !== 2 || !offsets.every(isCount) || offsets[0] > offsets[1]) throw bad('invalid data_offsets')
    const want = shape.reduce((n, x) => n * x, DTYPE_BYTES[dtype]), has = offsets[1] - offsets[0]
    if (want !== has) throw new ModelSafetyError('structure', 'size-mismatch', `${rawName} has ${has} bytes, but its shape [${shape.join(', ')}] needs ${want}`, { tensor: rawName, expected: want, actual: has })
    const name = rawName.replace(/^(transformer|model)\./, '')
    if (names.has(name)) throw new ModelSafetyError('structure', 'duplicate-tensor', `${name} appears twice in the file`, { tensor: name })
    names.add(name)
    // lm_head.weight is skipped: both models reuse the token embedding as their output matrix.
    const skipped = /\.attn\.(masked_)?bias$/.test(name) || /rotary_emb\.inv_freq$/.test(name) || name === 'lm_head.weight'
    entries.push({ rawName, name, dtype, shape, start: base + offsets[0], end: base + offsets[1], skipped })
  }

  let at = base
  for (const e of [...entries].sort((a, b) => a.start - b.start || a.end - b.end)) {
    if (e.start !== at) throw new ModelSafetyError('structure', 'gap', e.start > at ? `${e.start - at} hidden bytes before ${e.rawName}` : `${e.rawName} overlaps another tensor`, { tensor: e.rawName, bytes: e.start - at })
    at = e.end
  }
  if (at > buf.byteLength) throw new ModelSafetyError('structure', 'size-mismatch', `The file ends before its last tensor (${buf.byteLength} of ${at} bytes)`, { expected: at, actual: buf.byteLength })
  if (at < buf.byteLength) throw new ModelSafetyError('structure', 'trailing-data', `${buf.byteLength - at} extra bytes after the last tensor`, { bytes: buf.byteLength - at })
  return entries
}

export function isLlamaLayout(entries: TensorEntry[]) {
  return entries.some(e => e.name === 'embed_tokens.weight')
}

/** Check that the file holds every weight of a GPT-2 or Llama model, with matching shapes, and nothing else. */
export function checkTensors(entries: TensorEntry[], hf: HfConfig = {}) {
  const byName = new Map(entries.map(e => [e.name, e]))
  const missing = (name: string) => new ModelSafetyError('structure', 'missing-tensor', `Missing weight: ${name}`, { tensor: name })
  const wrong = (name: string, shape: number[], want: string) => new ModelSafetyError('structure', 'wrong-shape', `${name} has shape [${shape.join(', ')}] instead of ${want}`, { tensor: name, actual: `[${shape.join(', ')}]`, expected: want })
  /** the two sizes of a matrix that defines the model's dimensions */
  const matrix = (name: string): [number, number] => {
    const e = byName.get(name)
    if (!e) throw missing(name)
    if (e.shape.length !== 2 || e.shape.includes(0)) throw wrong(name, e.shape, 'a matrix')
    return [e.shape[0], e.shape[1]]
  }

  const want = new Map<string, number[]>()
  const llama = isLlamaLayout(entries)
  const block = llama ? /^layers\.(\d+)\./ : /^h\.(\d+)\./
  let nLayer = 0
  for (const e of entries) { const m = block.exec(e.name); if (m && !e.skipped) nLayer = Math.max(nLayer, Number(m[1]) + 1) }
  if (nLayer > entries.length) nLayer = entries.length // a huge made-up block number is reported as a missing or unknown weight
  nLayer = Math.max(nLayer, 1)

  let vocab: number, d: number
  if (llama) {
    [vocab, d] = matrix('embed_tokens.weight')
    const [q] = matrix('layers.0.self_attn.q_proj.weight')
    const [kv] = matrix('layers.0.self_attn.k_proj.weight')
    const [inner] = matrix('layers.0.mlp.gate_proj.weight')
    const headDim = hf.head_dim ?? (hf.num_attention_heads ? d / hf.num_attention_heads : 64)
    const heads = hf.num_attention_heads ?? q / headDim
    const kvHeads = hf.num_key_value_heads ?? kv / headDim
    if (!Number.isInteger(headDim) || !Number.isInteger(heads) || q !== heads * headDim) throw wrong('layers.0.self_attn.q_proj.weight', [q, d], `[${heads * headDim}, ${d}]`)
    if (!Number.isInteger(kvHeads) || kv !== kvHeads * headDim || heads % kvHeads !== 0) throw wrong('layers.0.self_attn.k_proj.weight', [kv, d], `[${kvHeads * headDim}, ${d}]`)
    want.set('embed_tokens.weight', [vocab, d]).set('norm.weight', [d])
    for (let l = 0; l < nLayer; l++) {
      const p = `layers.${l}.`
      want.set(p + 'input_layernorm.weight', [d]).set(p + 'post_attention_layernorm.weight', [d])
        .set(p + 'self_attn.q_proj.weight', [q, d]).set(p + 'self_attn.k_proj.weight', [kv, d])
        .set(p + 'self_attn.v_proj.weight', [kv, d]).set(p + 'self_attn.o_proj.weight', [d, q])
        .set(p + 'mlp.gate_proj.weight', [inner, d]).set(p + 'mlp.up_proj.weight', [inner, d]).set(p + 'mlp.down_proj.weight', [d, inner])
    }
  } else {
    [vocab, d] = matrix('wte.weight')
    const [ctx] = matrix('wpe.weight')
    if (d % 64 !== 0) throw wrong('wte.weight', [vocab, d], `[${vocab}, a multiple of 64]`)
    want.set('wte.weight', [vocab, d]).set('wpe.weight', [ctx, d]).set('ln_f.weight', [d]).set('ln_f.bias', [d])
    for (let l = 0; l < nLayer; l++) {
      const p = `h.${l}.`
      want.set(p + 'ln_1.weight', [d]).set(p + 'ln_1.bias', [d]).set(p + 'ln_2.weight', [d]).set(p + 'ln_2.bias', [d])
        .set(p + 'attn.c_attn.weight', [d, 3 * d]).set(p + 'attn.c_attn.bias', [3 * d])
        .set(p + 'attn.c_proj.weight', [d, d]).set(p + 'attn.c_proj.bias', [d])
        .set(p + 'mlp.c_fc.weight', [d, 4 * d]).set(p + 'mlp.c_fc.bias', [4 * d])
        .set(p + 'mlp.c_proj.weight', [4 * d, d]).set(p + 'mlp.c_proj.bias', [d])
    }
  }

  for (const e of entries) {
    const shape = e.name === 'lm_head.weight' ? [vocab, d] : e.skipped ? null : want.get(e.name)
    if (shape === undefined) throw new ModelSafetyError('structure', 'unknown-tensor', `Unknown tensor ${e.rawName}`, { tensor: e.rawName })
    if (shape && (shape.length !== e.shape.length || shape.some((n, i) => n !== e.shape[i]))) throw wrong(e.name, e.shape, `[${shape.join(', ')}]`)
  }
  for (const name of want.keys()) if (!byName.has(name)) throw missing(name)
}

/** Throws when a weight contains NaN or infinity (all exponent bits set). */
export function checkFinite(name: string, data: Float32Array) {
  const bits = new Uint32Array(data.buffer, data.byteOffset, data.length)
  for (let i = 0; i < bits.length; i++) {
    if ((bits[i] & 0x7f800000) === 0x7f800000) throw new ModelSafetyError('numbers', 'not-finite', `${name} contains a value that is not a finite number (${data[i]}, at index ${i})`, { tensor: name, index: i })
  }
}
