// The data behind the 3D Neural net view (floors that light up step by step, and a neuron's strongest connections),
// on small random-weight models of both architectures.
// Run: npm run test:net3d
import { Weights, type Tensor } from '../src/engine/weights'
import { Session } from '../src/engine/session'
import { Ablation } from '../src/engine/ablation'
import { parseCoord, stepNeuron, addPins, makeRoom, getPins, setPins, PIN_MAX, PIN_COLORS } from '../src/ui/netPins'
import { buildNet, neuronLinks, topAbs, headSizes, scaleOf, litNeurons, partOf } from '../src/engine/net3d'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const close = (a: number, b: number, tol = 1e-4) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b))

let seed = 11
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

function gpt2(): Weights {
  const d = 128
  const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < 2; l++) {
    t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  return new Weights(t)
}

function llama(): Weights {
  const d = 64, hd = 16, nH = 4, nKv = 2, ff = 96
  const t: Tensor[] = [T('embed_tokens.weight', [V, d]), T('norm.weight', [d])]
  for (let l = 0; l < 2; l++) {
    const P = (s: string) => `layers.${l}.${s}`
    t.push(T(P('input_layernorm.weight'), [d]), T(P('self_attn.q_proj.weight'), [nH * hd, d]), T(P('self_attn.k_proj.weight'), [nKv * hd, d]),
      T(P('self_attn.v_proj.weight'), [nKv * hd, d]), T(P('self_attn.o_proj.weight'), [d, nH * hd]), T(P('post_attention_layernorm.weight'), [d]),
      T(P('mlp.gate_proj.weight'), [ff, d]), T(P('mlp.up_proj.weight'), [ff, d]), T(P('mlp.down_proj.weight'), [d, ff]))
  }
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 128 })
}

const prompt = [11, 42, 7, 300, 5]
const settings = { maxNewTokens: 3, temperature: 0, topK: 0, topP: 1, seed: 1 }

function stepTo(s: Session, layer: number, kind: string) {
  for (let i = 0; i < 2000; i++) { s.stepInto(); const c = s.current; if (c && c.layer === layer && c.kind === kind) return }
  throw new Error(`never reached ${layer}:${kind}`)
}

function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const s = new Session(w, prompt, settings)
  const cfg = s.model.cfg, gpt = s.model.arch.id === 'gpt2'
  let n = buildNet(s)
  check('before the first step: every floor pending and empty', n.floors.length === cfg.nLayer && n.floors.every(f => f.state === 'pending' && !f.heads && !f.resid && !f.mlp) && !n.embed && !n.op)

  stepTo(s, -1, 'embed')
  n = buildNet(s)
  check('embed: the newest token\'s embedding, floors still pending', n.embed?.length === cfg.nEmbd && n.floors.every(f => f.state === 'pending') && n.pos === prompt.length - 1)
  check('embed row is the last prompt token', close(n.embed![0], s.model.residualRows(0).row(prompt.length - 1)[0]))

  stepTo(s, 0, 'attn')
  n = buildNet(s)
  let f = n.floors[0]
  check('attn of block 0: floor 0 current, attention part, heads known, no MLP yet', f.state === 'current' && f.part === 'attn' && f.heads?.length === cfg.nHead && !f.mlp && !f.resid)
  stepTo(s, 0, 'resid1')
  f = buildNet(s).floors[0]
  check('resid1: half-way residual shown', f.part === 'resid' && f.residHalf && f.resid?.length === cfg.nEmbd)
  check('neuronLinks before the MLP input: null', neuronLinks(s, 0, 3, 8) === null)
  stepTo(s, 0, 'ln2')
  const early = neuronLinks(s, 0, 3, 8)!
  check('ln2: inputs known, outputs wait for the activation', early.inputs.length === 8 && early.outputs.length === 0 && early.act === null)

  stepTo(s, 0, s.model.arch.neuronOp)
  f = buildNet(s).floors[0]
  check('neuron op: MLP part, every neuron', f.part === 'mlp' && f.mlp?.length === cfg.nInner)
  const acts = s.model.mlpActs(0).row(prompt.length - 1)
  check('MLP row matches the model\'s activations', close(f.mlp![7], acts[7]))
  const nn = 5
  const L = neuronLinks(s, 0, nn, 8)!
  check('8 inputs and 8 outputs, sorted by |contribution|', L.inputs.length === 8 && L.outputs.length === 8 &&
    L.inputs.every((x, i, a) => i === 0 || Math.abs(a[i - 1].contrib) >= Math.abs(x.contrib)) && L.outputs.every((x, i, a) => i === 0 || Math.abs(a[i - 1].contrib) >= Math.abs(x.contrib)))
  check('activation is the neuron\'s value', close(L.act!, acts[nn]))
  // input contributions are weight × MLP input; the strongest one beats every other dimension
  const x = s.model.residualRows(0) && (s.steps.find(t => t.layer === 0 && t.kind === 'ln2')!)
  const xr = x.data.subarray((x.shape[0] - 1) * x.shape[1], x.shape[0] * x.shape[1])
  const W = w.get(L.inWeight).data, ff = cfg.nInner, d = cfg.nEmbd
  const wIn = (i: number) => (gpt ? W[i * ff + nn] : W[nn * d + i])
  const all = Array.from({ length: d }, (_, i) => Math.abs(wIn(i) * xr[i]))
  check('strongest input is the true maximum of |w × x|', close(Math.abs(L.inputs[0].contrib), Math.max(...all)) && L.inputs[0].weight === wIn(L.inputs[0].dim))
  // the pre-activation: the sum of every input contribution (+ bias in GPT-2) is the value before the non-linearity
  const sum = all.reduce((a, _, i) => a + wIn(i) * xr[i], 0) + (gpt ? w.get('h.0.mlp.c_fc.bias').data[nn] : 0)
  check('pre-activation = Σ w × x (+ bias)', close(L.pre![0], sum, 1e-3))
  check(gpt ? 'GPT-2: one pre-activation (GELU input)' : 'SwiGLU: gate and up values', L.pre!.length === (gpt ? 1 : 2))
  const Wo = w.get(L.outWeight).data
  const wOut = (j: number) => (gpt ? Wo[nn * d + j] : Wo[j * ff + nn])
  check('outputs: activation × output weight', close(L.outputs[0].contrib, L.act! * wOut(L.outputs[0].dim)))

  stepTo(s, 0, 'resid2')
  f = buildNet(s).floors[0]
  check('resid2 is the current op: floor still current, full residual', f.state === 'current' && f.part === 'resid' && !f.residHalf)
  stepTo(s, 1, 'ln1')
  n = buildNet(s)
  check('next block: floor 0 done, floor 1 current, rest pending', n.floors[0].state === 'done' && n.floors[1].state === 'current' && n.floors.slice(2).every(x => x.state === 'pending'))
  check('done floor keeps its block output', close(n.floors[0].resid![2], s.model.residualRows(1).row(prompt.length - 1)[2]))
  s.back()
  check('Back returns floor 0 to current', buildNet(s).floors[0].state === 'current')

  stepTo(s, -1, 'probs')
  n = buildNet(s)
  check('probs: every floor done, candidates sorted', n.floors.every(x => x.state === 'done') && !!n.candidates?.length && n.candidates.every((c, i, a) => i === 0 || a[i - 1].p >= c.p) && n.chosen === null)
  stepTo(s, -1, 'sample')
  check('sample: chosen token', buildNet(s).chosen === s.generated[0].id)
  stepTo(s, -1, 'embed')
  n = buildNet(s)
  check('next token: floors start again, embedding of the new token', n.floors.every(x => x.state === 'pending') && n.pos === prompt.length)

  const off = new Session(w, prompt, settings, undefined, null, { ablation: Ablation.of({ mlp: [1] }) })
  stepTo(off, 1, 'ln2')
  check('MLP switched off on the Experiment page is reported', neuronLinks(off, 1, 0, 4)!.off === true && neuronLinks(off, 0, 0, 4)?.off !== true)
}

suite('GPT-2 (random weights)', gpt2())
suite('Llama / SmolLM2 (random weights)', llama())

console.log('\nhelpers')
check('topAbs: largest |value| first', topAbs(5, 3, i => [1, -7, 3, 0.5, -4][i]).join() === '1,4,2')
check('topAbs: k larger than n', topAbs(2, 5, i => i).join() === '1,0')
{ const hs = headSizes(Float32Array.of(3, 4, 0, 0), 2, 2); check('headSizes: RMS of each head slice', close(hs[0], Math.sqrt(12.5)) && hs[1] === 0) }
check('scaleOf: 99th percentile of |v|', scaleOf(Float32Array.from({ length: 1000 }, (_, i) => -i)) === 990 && scaleOf(null) === 1)
const lit = litNeurons(Float32Array.of(0.2, 3, -5, 1.5, 0.9))
check('litNeurons: count above 1 and top 3', lit.count === 3 && lit.top.map(t => t.i).join() === '2,1,3')
check('partOf: attention, MLP and residual ops', partOf('softmax') === 'attn' && partOf('swiglu') === 'mlp' && partOf('ln2') === 'mlp' && partOf('resid1') === 'resid')

// free-text coordinates: plain numbers, a comma, and the list format in each language
const pc = (x: string) => JSON.stringify(parseCoord(x, 30, 1536))
check('parseCoord: "17 1353", "17,1353" and list formats', [pc('17 1353'), pc('17,1353'), pc('block 17 · #1353'), pc('ブロック 17 · #1353'), pc('块 17 · #1353'), pc('bloque 17 · #1353')].every(x => x === '{"layer":17,"neuron":1353}'))
check('parseCoord: wrong count, decimals and negatives are a format error', ['17', '1 2 3', '17.5 3', '-1 3', ''].every(x => parseCoord(x, 30, 1536) === 'format'))
check('parseCoord: out of range', parseCoord('30 0', 30, 1536) === 'range' && parseCoord('0 1536', 30, 1536) === 'range')

// pinning several at once: what fits is pinned, already pinned ones are skipped, the rest is returned
{
  const A = 'test.arch'
  setPins(A, [])
  check('pins: one colour per possible pin', new Set(PIN_COLORS).size >= PIN_MAX)
  const many = Array.from({ length: PIN_MAX - 1 }, (_, i) => ({ layer: 0, neuron: i }))
  check('addPins: all fit', addPins(A, many).length === 0 && getPins(A).length === PIN_MAX - 1)
  const top3 = [{ layer: 1, neuron: 5 }, { layer: 0, neuron: 0 }, { layer: 1, neuron: 6 }, { layer: 1, neuron: 7 }]
  const left = addPins(A, top3)
  check('addPins: full list pins what fits, skips pinned, returns the rest', getPins(A).length === PIN_MAX && JSON.stringify(left) === '[{"layer":1,"neuron":6},{"layer":1,"neuron":7}]', JSON.stringify(left))
  check('addPins: distinct colours', new Set(getPins(A).map(p => p.color)).size === PIN_MAX)
  makeRoom(A, left)
  const ps = getPins(A)
  check('makeRoom: oldest pins removed, the new ones pinned', ps.length === PIN_MAX && !ps.some(p => p.layer === 0 && p.neuron < 2) && ps.some(p => p.layer === 1 && p.neuron === 7) && new Set(ps.map(p => p.color)).size === PIN_MAX)
}

// moving a pin with the keyboard: a 10-column grid of 25 neurons on 3 blocks
{
  const at = { layer: 1, neuron: 12 }
  const st = (d: Parameters<typeof stepNeuron>[1], x = at, taken?: (y: { layer: number; neuron: number }) => boolean) => JSON.stringify(stepNeuron(x, d, 3, 25, 10, taken))
  check('stepNeuron: left, right, up, down', st('left') === '{"layer":1,"neuron":11}' && st('right') === '{"layer":1,"neuron":13}' && st('up') === '{"layer":1,"neuron":2}' && st('down') === '{"layer":1,"neuron":22}')
  check('stepNeuron: block up and down keep the neuron', st('blockUp') === '{"layer":2,"neuron":12}' && st('blockDown') === '{"layer":0,"neuron":12}')
  check('stepNeuron: edges stop', st('left', { layer: 0, neuron: 10 }) === 'null' && st('right', { layer: 0, neuron: 19 }) === 'null' && st('up', { layer: 0, neuron: 5 }) === 'null'
    && st('down', { layer: 0, neuron: 15 }) === 'null' && st('right', { layer: 0, neuron: 24 }) === 'null' && st('blockUp', { layer: 2, neuron: 0 }) === 'null')
  check('stepNeuron: jumps over taken cells', st('right', at, y => y.neuron === 13) === '{"layer":1,"neuron":14}' && st('left', { layer: 1, neuron: 1 }, y => y.neuron === 0) === 'null')
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed')
process.exit(failures ? 1 : 0)
