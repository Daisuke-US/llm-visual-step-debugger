// "What if" comparison (Experiment page): the original model against the same weights with edited formulas, the
// metrics, the comparison inside the model, and the sweep of c. Small random-weight models. Run: npm run test:whatif
import { Weights, type Tensor } from '../src/engine/weights'
import { setTokenizer } from '../src/engine/tokenizer'
import { whatIf, sweep, readWith, editsOf, entropy, fillSweep, parseValues, usesSweepName, KL_FLOOR, type WhatIfSettings } from '../src/engine/whatIf'
import { distsOf, kl } from '../src/engine/compare'
import { blocksScope, editsOverlap, listText, parseIndexList, putEntry, scopeHas, entriesApplied, entryEdits, type EditEntry } from '../src/engine/formulaOps'
import type { GenSettings } from '../src/engine/session'
import { parseForDisplay } from '../src/ui/MathText'
import { ExperimentStore } from '../src/ui/experiment'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}

let seed = 11
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 300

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

// a tokenizer that only names tokens (no stop token in this vocabulary)
setTokenizer({ name: 'test', encode: () => [], decode: ids => ids.map(i => `<${i}>`).join(''), eot: V - 1, stopIds: [], isSpecial: () => false, bytes: id => new Uint8Array([id & 255]), byteToken: () => undefined })

const prompt = [11, 42, 7, 200, 5]
const settings: GenSettings = { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, maxNewTokens: 6, seed: 3 }
const ctl = { cancelled: false }
const entry = (id: number, kind: EditEntry['kind'], layer: EditEntry['layer'], expr: string, on = true): EditEntry => ({ id, kind, layer, expr, on })
const base = (entries: EditEntry[], more: Partial<WhatIfSettings> = {}): WhatIfSettings => ({ prompt, settings, entries, reference: 'original', inside: 'resid', ...more })

for (const [name, w] of [['GPT-2', gpt2()], ['Llama', llama()]] as const) {
  // identity edit: every number the same as the original model
  const id = await whatIf(w, base([entry(1, 'scores', 'all', '1 * s')]), ctl)
  check(`${name}: identity edit, same text`, id.firstDiff === -1 && id.edit!.ids.join() === id.base.ids.join())
  check(`${name}: identity edit, KL 0 at every position`, id.scores.length === settings.maxNewTokens && id.scores.every(s => s.kl === 0), id.scores.map(s => s.kl).join(','))
  const kept = distsOf(id.scores)
  check(`${name}: full distributions kept for the tracked token`, !!kept && kept.base.length === id.scores.length && id.scores.every((x, i) => kept.base[i][x.target] === x.pBase && kept.other[i][x.target] === x.pAbl))
  check(`${name}: identity edit, nothing changes inside`, id.insideRows.length > 0 && id.insideRows.every(r => r.l2Delta === 0 && (r.cos === null || Math.abs(r.cos - 1) < 1e-6)))
  check(`${name}: inside rows are residual adds and attention per head`, new Set(id.insideRows.map(r => r.kind)).size === 4 && id.insideRows.some(r => r.kind === 'softmax' && r.head === 1))

  // softmax at temperature 2 in block 1: scores and block 0 unchanged, block 1 attention weights flatter
  const t2 = await whatIf(w, base([entry(1, 'softmax', 1, 's / 2')], { inside: 'all' }), ctl)
  const rows = (kind: string, l: number) => t2.insideRows.filter(r => r.kind === kind && r.layer === l)
  check(`${name}: s / 2 in block 1 leaves block 0 alone`, t2.insideRows.filter(r => r.layer === 0).every(r => r.l2Delta === 0))
  check(`${name}: s / 2 leaves block 1 scores alone`, rows('scores', 1).every(r => r.l2Delta === 0))
  check(`${name}: s / 2 changes block 1 softmax`, rows('softmax', 1).some(r => r.l2Delta > 0))
  check(`${name}: KL > 0 somewhere, finite everywhere`, t2.scores.some(s => s.kl > 0) && t2.scores.every(s => Number.isFinite(s.kl) && s.kl >= 0))
  check(`${name}: 'all' measures every row op`, rows('ln1', 1).length > 0 && t2.insideRows.some(r => r.kind === 'ln_f'))
  check(`${name}: masked attention cells left out`, rows('softmax', 1).every(r => r.n === r.pos + 1))

  // the edited model reading its own text gives the distributions it generated with (ln_f and logits edits included)
  const ed = [entry(1, 'logits', -1, 'z / 2'), entry(2, 'ln_f', -1, '1.5 * n * g'), entry(3, 'resid2', 0, 'x + 0.5 * m')]
  const own = await whatIf(w, base(ed, { reference: 'edited' }), ctl)
  const re = await readWith(w, prompt, own.edit!.ids, editsOf(w, ed), null, ctl)
  let mx = 0
  own.edit!.probs.forEach((p, i) => { for (let k = 0; k < p.length; k++) mx = Math.max(mx, Math.abs(p[k] - re.probs[i][k])) })
  check(`${name}: reading the edited text = the edited run's distributions`, mx < 1e-5, `max diff ${mx.toExponential(2)}`)
  check(`${name}: reference edited is the edited text`, own.refIds.join() === own.edit!.ids.join() && own.reference === 'edited')
  check(`${name}: rank of the edited model's own greedy token is 1`, own.scores.every(s => s.rankAbl === 1))

  // a formula that gives −∞ stops the edited run and says where
  const bad = await whatIf(w, base([entry(1, 'resid1', 0, 'log(0 * x)')]), ctl)
  check(`${name}: NaN/∞ stops the edited run`, !!bad.error && bad.error.kind === 'resid1' && bad.error.layer === 0 && bad.edit === null && bad.scores.length === 0)

  // scope: a list of blocks, and some query heads only
  const hd = await whatIf(w, base([{ ...entry(1, 'scores', 0, '2 * s'), heads: [0] }], { inside: 'all' }), ctl)
  const at = (kind: string, l: number, h: number) => hd.insideRows.filter(r => r.kind === kind && r.layer === l && r.head === h)
  check(`${name}: head 0 only: head 0 scores change`, at('scores', 0, 0).some(r => r.l2Delta > 0))
  check(`${name}: head 0 only: head 1 scores and weights stay`, at('scores', 0, 1).every(r => r.l2Delta === 0) && at('softmax', 0, 1).every(r => r.l2Delta === 0))
  check(`${name}: head edit recorded`, JSON.stringify(hd.edits[0].heads) === '[0]')
  const hs = await whatIf(w, base([{ ...entry(1, 'softmax', 'all', 's / 3'), heads: [1] }], { inside: 'all' }), ctl)
  check(`${name}: softmax head 1 only: head 0 of block 0 stays`, hs.insideRows.filter(r => r.kind === 'softmax' && r.layer === 0 && r.head === 0).every(r => r.l2Delta === 0)
    && hs.insideRows.some(r => r.kind === 'softmax' && r.layer === 0 && r.head === 1 && r.l2Delta > 0))
  const bl = await whatIf(w, base([entry(1, 'resid2', [1], 'x + 0.5 * m')], { inside: 'all' }), ctl)
  check(`${name}: block list [1]: block 0 unchanged, block 1 changed`, bl.insideRows.filter(r => r.layer === 0).every(r => r.l2Delta === 0) && bl.insideRows.some(r => r.layer === 1 && r.kind === 'resid2' && r.l2Delta > 0))

  // sweep: c = 1 is the identity
  const sw = await sweep(w, { prompt, settings, entries: [entry(5, 'scores', 'all', 's * c')], entryId: 5, values: [1, 0.5, 2], generate: true }, ctl)
  check(`${name}: sweep has one point per value`, sw.points.length === 3 && sw.points[1].expr === 's * 0.5')
  check(`${name}: sweep c = 1 is the identity`, sw.points[0].kl === 0 && sw.points[0].firstDiff === -1 && sw.points[0].topEdit === sw.points[0].topBase)
  check(`${name}: sweep other values change the next token`, sw.points[1].kl > 0 && sw.points[2].kl > 0)
}

// a cancelled job of the tab: a sweep leaves its own partial result, a comparison leaves the previous results
{
  // the engine looks for a cancel every 30 ms: a clock that jumps makes it look at every step
  const now = performance.now
  let clock = 0
  performance.now = () => (clock += 40)
  const st = new ExperimentStore(gpt2(), 'gpt2')
  const sweepOf = (values: number[]) => ({ prompt, settings, entries: [entry(5, 'scores', 'all', 's * c')], entryId: 5, values, generate: false })
  await st.runWhatIf(base([entry(1, 'scores', 'all', '2 * s')]))
  check('comparison finished: results are not a live sweep', !!st.wi && !st.wiLive && st.runEnd.whatif === 'fresh')
  const stop = st.subscribe(() => { if (st.running && st.wiSweep?.points.length === 2) st.cancel() })
  await st.runSweep(sweepOf([1, 2, 4, 8, 16]))
  stop()
  check('sweep cancelled: the values done so far stay, marked as partial', st.runEnd.whatif === 'cancelled' && st.wiSweep?.points.length === 2 && st.wiLive)
  const stop2 = st.subscribe(() => { if (st.running) st.cancel() })
  await st.runWhatIf(base([entry(1, 'scores', 'all', '3 * s')]))
  check('comparison cancelled after a sweep: the results are the previous ones', st.runEnd.whatif === 'cancelled' && !!st.wi && !!st.wiSweep && !st.wiLive)
  await st.runSweep(sweepOf([1, 2]))
  stop2()
  check('sweep cancelled before its first value: nothing partial to show', st.runEnd.whatif === 'cancelled' && !st.wiSweep && !st.wiLive)
  performance.now = now
}

// helpers
check('parseIndexList', JSON.stringify(parseIndexList('3, 0-2 7', 12)) === '[0,1,2,3,7]' && parseIndexList('5-2', 12) === null && parseIndexList('12', 12) === null && parseIndexList('a', 12) === null && parseIndexList(' ', 12) === null)
check('listText', listText([0, 1, 2, 3, 7, 9, 10]) === '0–3, 7, 9, 10')
check('blocksScope', blocksScope([4], 12) === 4 && blocksScope([0, 1], 2) === 'all' && JSON.stringify(blocksScope([1, 5], 12)) === '[1,5]')
check('scopeHas', scopeHas([1, 5], 5) && !scopeHas([1, 5], 2) && scopeHas('all', 3) && scopeHas(2, 2))
check('overlap of block lists', editsOverlap({ kind: 'softmax', layer: [1, 5] }, { kind: 'softmax', layer: 5 }) && !editsOverlap({ kind: 'softmax', layer: [1, 5] }, { kind: 'softmax', layer: [2, 3] })
  && editsOverlap({ kind: 'softmax', layer: [2, 3] }, { kind: 'softmax', layer: 'all' }) && !editsOverlap({ kind: 'softmax', layer: [2, 3] }, { kind: 'scores', layer: [2, 3] }))
{
  const a = putEntry([], 'scores', [1, 2], '2 * s', 1, [0, 3])
  const b = a.ok ? putEntry(a.list, 'scores', [1, 2], 's * 3', 2, [0, 3]) : a
  const c2 = b.ok ? putEntry(b.list, 'scores', 2, 's', 3) : b
  check('putEntry: same blocks and heads replace the entry', b.ok && b.list.length === 1 && b.list[0].expr === 's * 3' && JSON.stringify(b.list[0].heads) === '[0,3]')
  check('putEntry: overlapping block refused', !c2.ok && c2.refusal.code === 'overlap')
  const g = gpt2()
  const ed = b.ok ? entryEdits(b.list, 'gpt2', g.config) : []
  check('entryEdits keeps the heads, entriesApplied compares them', ed.length === 1 && JSON.stringify(ed[0].heads) === '[0,3]' && b.ok && entriesApplied(b.list, ed)
    && !entriesApplied(b.list, ed.map(e => ({ ...e, heads: [0] }))))
}
check('entropy of a uniform distribution', Math.abs(entropy(new Float32Array([0.25, 0.25, 0.25, 0.25])) - Math.log(4)) < 1e-7)
check('KL floors the edited probability', Math.abs(kl(new Float32Array([1, 0]), new Float32Array([0, 1])) - Math.log(1 / KL_FLOOR)) < 1e-6)
check('fillSweep replaces c only', fillSweep('s * sqrt(d) / c + cos(c) + clip(s, -c, c)', 4) === 's * sqrt(d) / 4 + cos(4) + clip(s, -4, 4)')
check('fillSweep brackets negative values', fillSweep('x + c * a', -0.5) === 'x + (-0.5) * a')
check('parseValues', JSON.stringify(parseValues('1, 2 4,8')) === '[1,2,4,8]' && parseValues('1, x') === null && parseValues('') === null)
check('usesSweepName', usesSweepName('s * c', ['s', 'd']) && !usesSweepName('cos(s)', ['s', 'd']))

const shape = (n: ReturnType<typeof parseForDisplay>): string => !n ? 'null' : n.t === 'num' || n.t === 'name' ? n.v : n.t === 'neg' ? `-(${shape(n.a)})` : n.t === 'call' ? `${n.f}(${n.args.map(shape).join(',')})` : `(${shape(n.a)}${n.op}${shape(n.b)})`
check('typeset parse: precedence as the engine', shape(parseForDisplay('s * sqrt(d) / c')) === '((s*sqrt(d))/c)' && shape(parseForDisplay('-u^2')) === '-((u^2))' && shape(parseForDisplay('x - (a - b)')) === '(x-(a-b))')
check('typeset parse: not a formula', parseForDisplay('x +') === null && parseForDisplay('(x') === null)

if (failures) { console.log(`${failures} check(s) failed`); process.exit(1) }
console.log('all what-if checks passed')
