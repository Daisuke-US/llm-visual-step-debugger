// Auto step: each timer tick is one Step into; it ends at a breakpoint, at the end of the run,
// and when the user gives any other step command.
import { Weights, type Tensor } from '../src/engine/weights'
import { Session, bpKey } from '../src/engine/session'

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
function ok(label: string, cond: boolean) { if (!cond) failures++; console.log(`${cond ? 'ok  ' : 'FAIL'} ${label}`) }
const settings = { maxNewTokens: 2, temperature: 0.8, topK: 40, topP: 0.95, seed: 1 }
const prompt = [464, 3797, 3332]

// ticks step one op at a time
{
  const s = new Session(weights, prompt, settings)
  s.startAuto()
  ok('auto step turns on', s.autoStep)
  s.autoTick(); s.autoTick(); s.autoTick()
  ok('three ticks = three ops', s.cursor === 2 && s.autoCount === 3)
  s.stepOver()
  ok('another step command stops auto step', !s.autoStep)
  s.dispose()
}
// stops at a breakpoint
{
  const s = new Session(weights, prompt, settings, new Set([bpKey(1, 'attn')]))
  s.startAuto()
  for (let i = 0; i < 100 && s.autoStep; i++) s.autoTick()
  ok('stops at the breakpoint', !s.autoStep && s.current?.layer === 1 && s.current?.kind === 'attn')
}
// stops at the end of the run, and cannot start there
{
  const s = new Session(weights, prompt, settings)
  s.startAuto()
  for (let i = 0; i < 10000 && s.autoStep; i++) s.autoTick()
  ok('stops at the end of the run', !s.autoStep && s.atEnd && s.generated.length === 2)
  s.startAuto()
  ok('does not start after the end', !s.autoStep)
}
// pause (Esc) and dispose stop it
{
  const s = new Session(weights, prompt, settings)
  s.startAuto(); s.pause()
  ok('Esc (pause) stops auto step', !s.autoStep)
  s.startAuto(); s.dispose()
  ok('a replaced run stops auto step', !s.autoStep)
}
console.log(failures ? `\n${failures} auto step check(s) failed` : '\nall auto step checks passed\n')
process.exit(failures ? 1 : 0)
