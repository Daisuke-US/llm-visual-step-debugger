// Regression test for the "DataCloneError … out of memory" crash in `npm run dev`.
// React 19 (development build) lists the changed props of every render in the Performance panel,
// walking objects up to 3 levels deep with `for … in`. A Float32Array there is listed element by
// element. This test walks props the same way and checks that nothing we hand to components
// (steps, wrapped tensors, the session) expands into a huge list.
import { Weights, type Tensor } from '../src/engine/weights'
import { Session } from '../src/engine/session'
import { dataRef } from '../src/ui/dataRef'

/** Counts the entries React's dev profiler would create for a prop value (same rules: own enumerable keys, skip "_", depth < 3). */
function reactEntries(value: unknown, indent = 0): number {
  if (typeof value !== 'object' || value === null) return 1
  if (Array.isArray(value) && value.every(v => typeof v !== 'object' || v === null)) return 1 // JSON.stringify'd
  let n = 1
  if (indent < 3) {
    for (const k in value as object) {
      if (Object.prototype.hasOwnProperty.call(value, k) && k[0] !== '_') n += reactEntries((value as Record<string, unknown>)[k], indent + 1)
      if (n > 1e6) return n
    }
  }
  return n
}

// a small GPT-2-shaped model (2 blocks, 64 dims) with random weights
let seed = 1
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.2
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const d = 64, V = 50257
const tensors: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [1024, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
for (let l = 0; l < 2; l++) {
  tensors.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
    T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
    T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
}
const weights = new Weights(tensors)

let failures = 0
const LIMIT = 5000
function check(label: string, n: number, limit = LIMIT) {
  const ok = n <= limit
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label.padEnd(44)} ${n} entries`)
}

// sanity: the walker really expands a raw typed array
const raw = reactEntries({ data: new Float32Array(100000) })
if (raw < 100000) { failures++; console.log('FAIL walker does not expand typed arrays') } else console.log(`ok   raw Float32Array(100000) would give        ${raw} entries (the bug)`)

check('dataRef(wte) as a prop', reactEntries({ data: dataRef(weights.get('wte.weight').data) }))

const s = new Session(weights, [464, 3797, 3332, 319, 262], { maxNewTokens: 3, temperature: 0.8, topK: 40, topP: 0.95, seed: 1 })
let maxStep = 0, steps = 0
for (;;) {
  const before = s.steps.length + s.generated.length * 1000
  s.stepInto()
  const st = s.current
  if (!st || (s.finished && s.steps.length + s.generated.length * 1000 === before)) break
  steps++
  maxStep = Math.max(maxStep, reactEntries({ step: st }))
  if (st.data.length === 0) { failures++; console.log('FAIL step data not reachable') }
}
check(`largest step prop (${steps} steps)`, maxStep)
check('session prop', reactEntries({ session: s }), 20000)

// the same for a small SmolLM2-shaped (Llama) model: 2 blocks, 64 dims, 4 query heads, 2 key/value heads
{
  const dl = 64, hd = 16, inner = 96, Vl = 300
  const lt: Tensor[] = [T('embed_tokens.weight', [Vl, dl]), T('norm.weight', [dl])]
  for (let l = 0; l < 2; l++) {
    lt.push(T(`layers.${l}.input_layernorm.weight`, [dl]), T(`layers.${l}.self_attn.q_proj.weight`, [4 * hd, dl]), T(`layers.${l}.self_attn.k_proj.weight`, [2 * hd, dl]),
      T(`layers.${l}.self_attn.v_proj.weight`, [2 * hd, dl]), T(`layers.${l}.self_attn.o_proj.weight`, [dl, 4 * hd]), T(`layers.${l}.post_attention_layernorm.weight`, [dl]),
      T(`layers.${l}.mlp.gate_proj.weight`, [inner, dl]), T(`layers.${l}.mlp.up_proj.weight`, [inner, dl]), T(`layers.${l}.mlp.down_proj.weight`, [dl, inner]))
  }
  const lw = new Weights(lt, { num_attention_heads: 4, num_key_value_heads: 2, head_dim: hd })
  const ls = new Session(lw, [5, 6, 7], { maxNewTokens: 3, temperature: 0.8, topK: 40, topP: 0.95, seed: 1 })
  let lmax = 0, ln = 0, kinds = new Set<string>()
  for (let i = 0; i < 200 && !ls.finished; i++) {
    ls.stepInto()
    const st = ls.current
    if (!st) break
    ln++
    kinds.add(st.kind)
    lmax = Math.max(lmax, reactEntries({ step: st }))
  }
  check(`Llama: largest step prop (${ln} steps)`, lmax)
  check('Llama: session prop', reactEntries({ session: ls }), 20000)
  const per = ls.perToken
  if (per !== 1 + 2 * 13 + 4) { failures++; console.log(`FAIL Llama ops per token ${per}, expected 31`) } else console.log(`ok   Llama ops per token                          ${per}`)
  for (const k of ['rope', 'gate_up', 'swiglu']) if (!kinds.has(k)) { failures++; console.log(`FAIL Llama op ${k} never ran`) }
}

console.log(failures ? `\n${failures} prop check(s) failed` : '\nall prop checks passed\n')
process.exit(failures ? 1 : 0)
