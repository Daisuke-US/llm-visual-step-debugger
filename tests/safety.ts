// Model file safety checks: altered files made from tiny random models must be refused, untouched ones accepted. No download.
import { createHash, randomBytes } from 'node:crypto'
import { createServer } from 'node:http'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { ModelSafetyError, checkFingerprint, type SafetyCode } from '../src/engine/integrity'
import { MODEL_LIST, hfUrl, legacyHfUrl, localUrl, type ModelDef } from '../src/engine/models'
import { sourceStore } from '../src/engine/sources'
import { cachedSize, clearModelCache, downloadPlan, loadModel, loadPickedFile, parseSafetensors, type HfConfig } from '../src/engine/weights'
// @ts-expect-error plain JavaScript shared with scripts/download-model.mjs
import { checkFile, downloadVerified, modelUrl } from '../scripts/model-files.mjs'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${!ok && detail ? '\n     ' + detail : ''}`)
}
async function refused(label: string, code: SafetyCode, f: () => unknown) {
  try { await f(); check(label, false, 'accepted') } catch (e) { check(label, e instanceof ModelSafetyError && e.code === code, String(e)) }
}

/** where the refused file came from */
const refusedFrom = (f: () => Promise<unknown>) => f().then(() => 'accepted', (e: ModelSafetyError) => e.source)

// ---------- tiny models ----------
interface T { name: string; shape: number[]; dtype?: string; bytes?: Uint8Array }
const size = (t: T) => t.shape.reduce((a, b) => a * b, 1) * (t.dtype === 'BF16' || t.dtype === 'F16' ? 2 : t.dtype === 'U8' ? 1 : 4)

/** Build a .safetensors file; `gapAfter` leaves 64 hidden bytes after that tensor, `edit` changes the header, `tail` is appended. */
function build(ts: T[], o: { gapAfter?: number; tail?: Uint8Array; edit?: (h: Record<string, any>) => void } = {}): ArrayBuffer {
  const header: Record<string, any> = { __metadata__: { format: 'pt' } }
  let at = 0
  const starts = ts.map((t, i) => {
    const s = at
    header[t.name] = { dtype: t.dtype ?? 'F32', shape: t.shape, data_offsets: [s, s + size(t)] }
    at += size(t) + (i === o.gapAfter ? 64 : 0)
    return s
  })
  o.edit?.(header)
  let json = JSON.stringify(header)
  json += ' '.repeat((8 - json.length % 8) % 8)
  const out = new Uint8Array(8 + json.length + at + (o.tail?.length ?? 0))
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true)
  out.set(new TextEncoder().encode(json), 8)
  const base = 8 + json.length
  ts.forEach((t, i) => out.set(t.bytes ?? new Uint8Array(Float32Array.from({ length: Math.ceil(size(t) / 4) }, () => Math.random() - 0.5).buffer).subarray(0, size(t)), base + starts[i]))
  if (o.tail) out.set(o.tail, base + at)
  return out.buffer
}

const d = 64, V = 10
const gpt2 = (): T[] => [
  { name: 'wte.weight', shape: [V, d] }, { name: 'wpe.weight', shape: [16, d] },
  ...[0, 1].flatMap(l => ([
    ['ln_1.weight', [d]], ['ln_1.bias', [d]], ['attn.bias', [1, 1, 16, 16]], ['attn.c_attn.weight', [d, 3 * d]], ['attn.c_attn.bias', [3 * d]],
    ['attn.c_proj.weight', [d, d]], ['attn.c_proj.bias', [d]], ['ln_2.weight', [d]], ['ln_2.bias', [d]],
    ['mlp.c_fc.weight', [d, 4 * d]], ['mlp.c_fc.bias', [4 * d]], ['mlp.c_proj.weight', [4 * d, d]], ['mlp.c_proj.bias', [d]],
  ] as [string, number[]][]).map(([n, shape]) => ({ name: `h.${l}.${n}`, shape }))),
  { name: 'ln_f.weight', shape: [d] }, { name: 'ln_f.bias', shape: [d] },
]
const hf: HfConfig = { num_attention_heads: 4, num_key_value_heads: 2 } // head size 16
const llama = (dtype = 'F32'): T[] => ([
  ['embed_tokens.weight', [V, d]],
  ...[0, 1].flatMap(l => ([
    ['input_layernorm.weight', [d]], ['self_attn.q_proj.weight', [d, d]], ['self_attn.k_proj.weight', [32, d]], ['self_attn.v_proj.weight', [32, d]], ['self_attn.o_proj.weight', [d, d]],
    ['post_attention_layernorm.weight', [d]], ['mlp.gate_proj.weight', [96, d]], ['mlp.up_proj.weight', [96, d]], ['mlp.down_proj.weight', [d, 96]],
  ] as [string, number[]][]).map(([n, s]) => [`layers.${l}.${n}`, s] as [string, number[]])),
  ['norm.weight', [d]],
] as [string, number[]][]).map(([n, shape]) => ({ name: 'model.' + n, shape, dtype, bytes: dtype === 'F32' ? undefined : new Uint8Array(shape.reduce((a, b) => a * b, 1) * 2) }))
const swap = (ts: T[], name: string, t: Partial<T>) => ts.map(x => (x.name === name ? { ...x, ...t } : x))
const without = (ts: T[], name: string) => ts.filter(x => x.name !== name)

// ---------- manifest ----------
for (const m of MODEL_LIST) {
  check(`${m.id}: pinned to a full commit hash`, /^[0-9a-f]{40}$/.test(m.revision), JSON.stringify(m.revision))
  for (const f of m.files) {
    const e = m.published[f]
    check(`${m.id}/${f}: size and SHA-256 are registered`, !!e && e.bytes > 0 && /^[0-9a-f]{64}$/.test(e.sha256), JSON.stringify(e))
    check(`${m.id}/${f}: the app and the download script use the same pinned URL`, hfUrl(m, f) === modelUrl(m, f) && !hfUrl(m, f).includes('/main/'))
  }
  check(`${m.id}: the manifest lists exactly the files the app loads`, Object.keys(m.published).sort().join() === [...m.files].sort().join())
}

// ---------- structure and numbers ----------
const ok = parseSafetensors(build(gpt2()))
check('GPT-2 layout accepted, mask buffers skipped', ok.config.nLayer === 2 && !ok.tensors.has('h.0.attn.bias'))
check('GPT-2 with "transformer." names and a tied lm_head accepted', parseSafetensors(build([...gpt2().map(t => ({ ...t, name: 'transformer.' + t.name })), { name: 'lm_head.weight', shape: [V, d] }])).config.nLayer === 2)
check('Llama layout accepted', parseSafetensors(build(llama()), hf).config.nKvHead === 2)
check('Llama layout in BF16 accepted', parseSafetensors(build(llama('BF16')), hf).config.nLayer === 2)

const nan = (x: number) => { const a = new Float32Array(d).fill(0.5); a[7] = x; return new Uint8Array(a.buffer) }
const all = gpt2()
await refused('data after the last tensor', 'trailing-data', () => parseSafetensors(build(all, { tail: new TextEncoder().encode('MZ harmless test bytes') })))
await refused('hidden bytes between two tensors', 'gap', () => parseSafetensors(build(all, { gapAfter: 3 })))
await refused('hidden bytes before the first tensor', 'gap', () => parseSafetensors(build(all, { tail: new Uint8Array(4), edit: h => { for (const k in h) if (h[k].data_offsets) h[k].data_offsets = h[k].data_offsets.map((x: number) => x + 4) } })))
await refused('two tensors sharing bytes', 'gap', () => parseSafetensors(build(all, { edit: h => { h['h.0.ln_1.bias'].data_offsets = h['h.0.ln_1.weight'].data_offsets } })))
await refused('unknown tensor', 'unknown-tensor', () => parseSafetensors(build([...all, { name: 'payload', shape: [32], dtype: 'U8' }])))
await refused('made-up block number', 'missing-tensor', () => parseSafetensors(build([...all, { name: 'h.9.ln_1.weight', shape: [d] }])))
await refused('huge block number does not hang', 'unknown-tensor', () => parseSafetensors(build([...all, { name: 'h.999999999.ln_1.weight', shape: [d] }]).slice(0)) )
await refused('same weight twice under two prefixes', 'duplicate-tensor', () => parseSafetensors(build([...all, { name: 'transformer.ln_f.bias', shape: [d] }])))
await refused('shape and byte count disagree', 'size-mismatch', () => parseSafetensors(build(all, { edit: h => { h['wte.weight'].shape = [V + 1, d] } })))
await refused('missing MLP weight', 'missing-tensor', () => parseSafetensors(build(without(all, 'h.1.mlp.c_fc.weight'))))
await refused('missing last block weight', 'missing-tensor', () => parseSafetensors(build(without(all, 'h.1.ln_1.weight'))))
await refused('transposed weight', 'wrong-shape', () => parseSafetensors(build(swap(all, 'h.0.mlp.c_fc.weight', { shape: [4 * d, d] }))))
await refused('head count that does not match config.json', 'wrong-shape', () => parseSafetensors(build(llama()), { ...hf, num_attention_heads: 8, head_dim: 16 }))
await refused('NaN in a weight', 'not-finite', () => parseSafetensors(build(swap(all, 'ln_f.bias', { bytes: nan(NaN) }))))
await refused('infinity in a weight', 'not-finite', () => parseSafetensors(build(swap(all, 'ln_f.bias', { bytes: nan(-Infinity) }))))
await refused('NaN in a BF16 weight', 'not-finite', () => parseSafetensors(build(swap(llama('BF16'), 'model.norm.weight', { bytes: new Uint8Array(2 * d).fill(0xff) })), hf))
await refused('GGUF file', 'not-safetensors', () => { const b = new Uint8Array(4096); b.set(new TextEncoder().encode('GGUF')); b[4] = 3; b[8] = 1; parseSafetensors(b.buffer) })
await refused('header longer than the file', 'not-safetensors', () => { const b = build(all).slice(0); new DataView(b).setBigUint64(0, 1n << 40n, true); parseSafetensors(b) })
await refused('header that is not JSON', 'not-safetensors', () => { const b = build(all).slice(0); new Uint8Array(b)[8] = 0x78; parseSafetensors(b) })
await refused('file cut short', 'size-mismatch', () => parseSafetensors(build(all).slice(0, -4)))
for (const [what, edit] of Object.entries<(h: Record<string, any>) => void>({
  'unknown dtype': h => { h['wte.weight'].dtype = 'toString' }, 'negative offset': h => { h['wte.weight'].data_offsets = [-4, 4] },
  'missing offsets': h => { delete h['wte.weight'].data_offsets }, 'null entry': h => { h['wte.weight'] = null },
})) await refused(`header entry: ${what}`, 'bad-entry', () => parseSafetensors(build(all, { edit })))

// ---------- fingerprint, with stand-ins for fetch and the browser cache ----------
const sha = (b: ArrayBuffer) => createHash('sha256').update(new Uint8Array(b)).digest('hex')
const enc = (s: string) => new TextEncoder().encode(s).buffer as ArrayBuffer
const files: Record<string, ArrayBuffer> = { 'config.json': enc(JSON.stringify(hf)), 'tokenizer.json': enc('{"t":1}'), 'model.safetensors': build(llama()) }
const def: ModelDef = {
  ...MODEL_LIST[1], revision: 'a'.repeat(40),
  published: Object.fromEntries(Object.entries(files).map(([f, b]) => [f, { bytes: b.byteLength, sha256: sha(b) }])),
}
const flip = (b: ArrayBuffer) => { const c = b.slice(0); new Uint8Array(c)[c.byteLength - 1] ^= 1; return c }
const onDisk = new Map<string, ArrayBuffer>(), online = new Map<string, ArrayBuffer>(), store = new Map<string, ArrayBuffer>()
const cache = {
  match: async (u: string) => (store.has(u) ? new Response(store.get(u)!.slice(0), { headers: { 'content-length': String(store.get(u)!.byteLength) } }) : undefined),
  put: async (u: string, r: Response) => { store.set(u, await r.arrayBuffer()) },
  delete: async (u: string) => store.delete(u),
}
const realFetch = globalThis.fetch
Object.assign(globalThis, { caches: { open: async () => cache }, location: { href: 'http://localhost:5173/' } })
let requests: string[] = []
globalThis.fetch = (async (u: string) => {
  requests.push(u)
  const b = onDisk.get(u) ?? online.get(u)
  return b ? new Response(b.slice(0), { headers: { 'content-length': String(b.byteLength) } }) : new Response('', { status: 404 })
}) as typeof fetch
const reset = () => { onDisk.clear(); online.clear(); store.clear(); requests = [] }
const fill = (m: Map<string, ArrayBuffer>, url: (d: ModelDef, f: string) => string) => { for (const f of def.files) m.set(url(def, f), files[f]) }
const load = () => loadModel(def, () => {})

fill(online, hfUrl)
const dl = await load()
check('download: every file verified and saved under the pinned URL', dl.checks.length === 3 && dl.checks.every(c => c.status === 'verified') && def.files.every(f => store.has(hfUrl(def, f))))
check('download: nothing is fetched from "main"', !requests.some(u => u.includes('/main/')))
online.clear()
check('the cached copy is verified again on the next load', (await load()).checks.every(c => c.status === 'verified'))
store.set(hfUrl(def, 'model.safetensors'), flip(files['model.safetensors']))
await refused('one changed bit in the browser cache', 'fingerprint-mismatch', load)
check('the error says where the wrong file was', await refusedFrom(load) === 'cache')

reset(); fill(online, hfUrl); online.set(hfUrl(def, 'model.safetensors'), flip(files['model.safetensors']))
await refused('one changed bit in a download', 'fingerprint-mismatch', load)
check('the refused download is not saved', !store.has(hfUrl(def, 'model.safetensors')))
reset(); fill(online, hfUrl); online.set(hfUrl(def, 'tokenizer.json'), enc('{"t":2}'))
await refused('changed tokenizer.json', 'fingerprint-mismatch', load)

reset(); fill(store, legacyHfUrl)
check('v1.0 cache: no new download is planned', (await downloadPlan(def)).files.length === 0)
check('v1.0 cache: size shown on Settings', await cachedSize(def, 'model.safetensors') === files['model.safetensors'].byteLength)
check('v1.0 cache: verified and used as it is', (await load()).checks.every(c => c.status === 'verified') && sourceStore.get(def.id, 'model.safetensors')?.kind === 'cache')
await clearModelCache(def)
check('v1.0 cache: removed with the model', store.size === 0)

reset(); fill(onDisk, localUrl); fill(online, hfUrl)
check('local files verified', (await load()).checks.every(c => c.status === 'verified'))
onDisk.set(localUrl(def, 'model.safetensors'), flip(files['model.safetensors'])); requests = []
await refused('changed local file', 'fingerprint-mismatch', load)
check('a changed local file is not silently replaced by a download', !requests.some(u => u.startsWith('https:')))

const picked = await loadPickedFile(new File([build(all)], 'my-gpt2.safetensors'))
check('file chosen by the user: well-formed but unregistered', picked.def.id === 'gpt2' && picked.checks[0].status === 'unregistered' && picked.checks[0].sha256?.length === 64 && picked.checks[0].reason === 'unlisted')
check('the result is kept for the Settings page', sourceStore.get('gpt2', 'model.safetensors')?.check.status === 'unregistered')
check('a refused chosen file is reported as chosen', await refusedFrom(() => loadPickedFile(new File([build(all, { tail: new Uint8Array(9) })], 'x.safetensors'))) === 'picked')
await refused('file chosen by the user: hidden data is refused', 'trailing-data', () => loadPickedFile(new File([build(all, { tail: new Uint8Array(9) })], 'x.safetensors')))
await refused('file chosen by the user: NaN is refused', 'not-finite', () => loadPickedFile(new File([build(swap(all, 'ln_f.bias', { bytes: nan(NaN) }))], 'x.safetensors')))

const subtle = Object.getOwnPropertyDescriptor(globalThis, 'crypto')!
Object.defineProperty(globalThis, 'crypto', { value: {}, configurable: true })
check('without crypto.subtle a file counts as unregistered', (await checkFingerprint('config.json', files['config.json'], def.published['config.json'])).status === 'unregistered')
Object.defineProperty(globalThis, 'crypto', subtle)
globalThis.fetch = realFetch

// ---------- download script ----------
const tmp = mkdtempSync(join(tmpdir(), 'lsd-safety-'))
const body = randomBytes(200_000), want = { bytes: body.length, sha256: createHash('sha256').update(body).digest('hex') }
const bad = Buffer.from(body); bad[1000] ^= 1
const server = createServer((q, r) => { r.end(q.url === '/good' ? body : q.url === '/bad' ? bad : q.url === '/short' ? body.subarray(1) : Buffer.concat([body, body])) })
await new Promise<void>(r => server.listen(0, '127.0.0.1', r))
const at = `http://127.0.0.1:${(server.address() as AddressInfo).port}`, out = join(tmp, 'f')
check('script: a missing file is reported', (await checkFile(out, want)).state === 'missing')
for (const kind of ['bad', 'short', 'long']) {
  const e = await downloadVerified(`${at}/${kind}`, out, want).then(() => null, (x: unknown) => x)
  check(`script: ${kind} download refused and deleted`, e instanceof Error && !existsSync(out) && !existsSync(out + '.part'), String(e))
}
await downloadVerified(`${at}/good`, out, want)
check('script: good download saved', readFileSync(out).equals(body) && (await checkFile(out, want)).state === 'ok')
writeFileSync(out, bad)
check('script: a changed file on disk is noticed', (await checkFile(out, want)).state === 'different')
server.close(); server.closeAllConnections()
rmSync(tmp, { recursive: true })

if (failures) { console.error(`${failures} checks failed`); process.exit(1) }
console.log('all safety checks passed')
