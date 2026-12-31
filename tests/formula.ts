// Edited formulas (Debugger): the expression parser, every editable op of both architectures, and the session's
// lockstep run of the original model. Small random-weight models. Run: npm run test:formula
import { en } from '../src/ui/i18n/en'
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, type Step, type LanguageModel, type OpKind } from '../src/engine/model'
import { createModel, Session } from '../src/engine/session'
import { parseFormula, cleanInput, MAX_LENGTH } from '../src/engine/formula'
import { editSpec, fillPreset, makeEdit, putEntry, refuseOn, entryEdits, entriesApplied, editsOverlap, MAX_EDITS, FormulaValueError, type FormulaEdit, type EditEntry } from '../src/engine/formulaOps'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0
  for (let i = 0; i < a.length; i++) {
    if (a[i] === b[i]) continue // also −∞ = −∞ in masked attention cells
    m = Math.max(m, Math.abs(a[i] - b[i]))
  }
  return m
}

// the reasons shown for variants whose formula looks different from the label
function reasons() {
  const ids = new Set((['gpt2', 'llama'] as const).flatMap(a => (['scores', 'softmax'] as OpKind[]).flatMap(k => editSpec(k, a, { ropeTheta: 10000 })!.presets.map(p => p.id))))
  check('every variant reason belongs to a variant of Attention scores or Softmax', Object.keys(en.fx.presetWhy).every(id => ids.has(id)))
  const value = (kind: OpKind, id: string, vars: string[], at: number[], fill?: Record<string, number>) => {
    const p = editSpec(kind, 'gpt2', { ropeTheta: 10000 })!.presets.find(x => x.id === id)!
    const r = parseFormula(fillPreset(p, fill), vars)
    return r.ok ? r.fn(Float64Array.from(at)) : NaN
  }
  const raw = 5, d = 64, s = raw / Math.sqrt(d) // Q·K and the score the formula receives
  const near = (a: number, b: number) => Math.abs(a - b) < 1e-9
  check('temperature 0.5 divides the score by 0.5', near(value('softmax', 'temp05', ['s'], [s]), s / 0.5))
  check('largest only = temperature 0.01', near(value('softmax', 'hard', ['s'], [s]), s / 0.01))
  check('no ÷√d gives Q·K', near(value('scores', 'noScale', ['s', 'd'], [s, d]), raw))
  check('÷ d gives Q·K / d', near(value('scores', 'divDk', ['s', 'd'], [s, d]), raw / d))
  check('÷ c gives Q·K / c', near(value('scores', 'divC', ['s', 'd'], [s, d], { c: 10 }), raw / 10))
}
reasons()

let seed = 7
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

// GPT-2 shape: 2 blocks, 128 dims = 2 heads of 64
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

// Llama shape: 2 blocks, 64 dims, 4 query heads of 16 sharing 2 key/value heads, MLP 96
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
const settings = { temperature: 0, topK: 0, topP: 1 }


function run(m: LanguageModel, edit: FormulaEdit | FormulaEdit[] | null = null): Step[] {
  m.edits = Array.isArray(edit) ? edit : edit ? [edit] : []
  const steps: Step[] = []
  const g = m.forward(prompt, 0, settings, mulberry32(1))
  for (let r = g.next(); !r.done; r = g.next()) steps.push({ ...r.value, data: Float32Array.from(r.value.data) })
  return steps
}
const find = (steps: Step[], l: number, kind: Step['kind']) => steps.find(s => s.layer === l && s.kind === kind)!
const ev = (src: string, vars: string[] = ['u'], vals: number[] = [0]) => {
  const r = parseFormula(src, vars)
  return r.ok ? r.fn(Float64Array.from(vals)) : r.error.code
}

console.log('parser')
check('precedence: 2 + 3 * 4 = 14', ev('2 + 3 * 4') === 14)
check('power is right to left: 2^3^2 = 512', ev('2^3^2') === 512)
check('unary minus binds looser than ^: -u^2 = -(u^2)', ev('-u^2', ['u'], [3]) === -9)
check('brackets', ev('(2 + 3) * 4') === 20)
check('functions: max(u, 0) and clip', ev('max(u, 0)', ['u'], [-2]) === 0 && ev('clip(u, -1, 1)', ['u'], [5]) === 1)
check('gelu and silu exist', typeof ev('gelu(u) + silu(u)', ['u'], [1]) === 'number')
check('pi is a constant', Math.abs((ev('pi') as number) - Math.PI) < 1e-12)
check('two variables', ev('x + 0.5 * m', ['x', 'm'], [1, 4]) === 3)
check('empty is refused', ev('  ') === 'empty')
check('unknown name is refused', ev('w + 1') === 'name')
check('unknown function is refused', ev('foo(u)') === 'name')
check('function without brackets is refused', ev('relu') === 'notfunc')
check('wrong number of arguments is refused', ev('max(u)') === 'arity')
check('missing ) is refused', ev('(u + 1') === 'paren')
check('extra ) is refused', ev('u + 1)') === 'paren')
check('dangling operator is refused', ev('u +') === 'syntax')
check('missing comma is out of place, not a bracket', ev('max(u 0)') === 'syntax')
check('two numbers in a row are refused', ev('2 3') === 'syntax')
check('bad number is refused', ev('1.2.3') === 'number')
check('characters outside the list are refused', ev('u; alert(1)') === 'char' && ev('u $ 2') === 'char')
check('JavaScript names are only names: constructor and __proto__ are refused', ev('constructor') === 'name' && ev('__proto__') === 'name' && ev('constructor(u)') === 'name' && ev('tostring(u)') === 'name')
check('too long is refused', ev('u+'.repeat(70) + 'u') === 'long')
check('too deep is refused', ev('('.repeat(40) + 'u' + ')'.repeat(40)) === 'big')
{ const c = cleanInput('Max(u, 0); £'); check('typing filter drops other characters and lowers case', c.text === 'max(u, 0) ' && c.removed === ';£', JSON.stringify(c)) }
check('typing filter cuts at the length limit', cleanInput('u'.repeat(MAX_LENGTH + 10)).text.length === MAX_LENGTH)
check('typing filter says when it cut the text', cleanInput('u'.repeat(MAX_LENGTH + 1)).cut && !cleanInput('u'.repeat(MAX_LENGTH)).cut)
check('a clean replacement reports nothing removed', cleanInput('1/0').removed === '' && !cleanInput('1/0').cut)

function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const arch = w.config.arch
  const base = run(createModel(w))
  const kinds = [...new Set(base.map(s => s.kind))] as OpKind[]
  for (const kind of kinds) {
    const spec = editSpec(kind, arch, w.config)
    if (!spec) continue
    // the original formula written as an expression gives the same values
    const e = makeEdit(kind, 'all', spec.def, arch, w.config)
    if (!e.ok) { check(`${kind}: default formula parses`, false, JSON.stringify(e.error)); continue }
    const same = run(createModel(w), e.edit)
    const d = Math.max(...same.map((s, i) => maxDiff(s.data, base[i].data)))
    check(`${kind}: the original formula "${spec.def}" gives the same values`, d < 1e-4, `max diff ${d.toExponential(2)}`)
    check(`${kind}: the edited op is marked, the others are not`, same.every(s => !!s.edited === (s.kind === kind)))
    for (const p of spec.presets) {
      const expr = fillPreset(p)
      check(`${kind}/${p.id}: no slider placeholder left in "${expr}"`, !/[{}]/.test(expr))
      const pe = makeEdit(kind, 'all', expr, arch, w.config)
      if (!pe.ok) { check(`${kind}/${p.id} parses`, false); continue }
      try {
        const out = run(createModel(w), pe.edit)
        const dz = maxDiff(find(out, -1, 'logits').data, find(base, -1, 'logits').data)
        check(`${kind}/${p.id} "${expr}" changes the logits`, dz > 1e-6, `max diff ${dz.toExponential(2)}`)
      } catch (err) { check(`${kind}/${p.id} runs`, false, String(err)) }
    }
  }

  // one block only: block 0 is untouched, block 1 is edited
  {
    const kind: OpKind = arch === 'gpt2' ? 'gelu' : 'swiglu'
    const e = makeEdit(kind, 1, arch === 'gpt2' ? 'max(u, 0)' : 'u', arch, w.config)
    const out = run(createModel(w), e.ok ? e.edit : null)
    check('one block: block 0 is unchanged', maxDiff(find(out, 0, 'resid2').data, find(base, 0, 'resid2').data) === 0)
    check('one block: only block 1 is marked', out.filter(s => s.edited).map(s => s.layer).join() === '1')
    if (arch === 'gpt2') {
      const f = find(out, 1, 'mlp_fc').data, g = find(out, 1, 'gelu').data
      check('GELU → ReLU: values are max(u, 0)', maxDiff(g, Array.from(f, v => Math.max(v, 0))) === 0)
    }
  }
  // softmax with a constant: every row is uniform over the positions it can see
  {
    const e = makeEdit('softmax', 0, '0', arch, w.config)
    const sm = find(run(createModel(w), e.ok ? e.edit : null), 0, 'softmax')
    const [H, T] = sm.shape
    let worst = 0
    for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) worst = Math.max(worst, Math.abs(sm.data[(h * T + i) * T + j] - (j <= i ? 1 / (i + 1) : 0)))
    check('softmax(0): uniform attention over earlier positions', worst < 1e-6, `max diff ${worst}`)
  }
  // scores: masked cells stay −∞
  {
    const e = makeEdit('scores', 0, '2 * s', arch, w.config)
    const sc = find(run(createModel(w), e.ok ? e.edit : null), 0, 'scores'), sb = find(base, 0, 'scores')
    const T = sc.shape[1]
    let ok = true
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
      const a = sc.data[i * T + j], b = sb.data[i * T + j]
      if (j > i ? a !== -Infinity : Math.abs(a - 2 * b) > 1e-5) ok = false
    }
    check('scores × 2: visible cells doubled, masked cells still −∞', ok)
  }
  if (arch === 'llama') {
    const e = makeEdit('rope', 'all', '0', arch, w.config)
    const out = run(createModel(w), e.ok ? e.edit : null)
    const r = find(out, 0, 'rope'), q = find(out, 0, 'qkv')
    const rW = r.shape[1], qW = q.shape[1]
    let d = 0
    for (let i = 0; i < prompt.length; i++) d = Math.max(d, maxDiff(r.data.subarray(i * rW, (i + 1) * rW), q.data.subarray(i * qW, i * qW + rW)))
    check('RoPE angle 0: no rotation (rope output = Q|K)', d < 1e-6, `max diff ${d}`)
  }
  {
    const e = makeEdit('logits', -1, 'z / 2', arch, w.config)
    const z = find(run(createModel(w), e.ok ? e.edit : null), -1, 'logits').data, zb = find(base, -1, 'logits').data
    check('logits z / 2: half the original', maxDiff(z, Array.from(zb, v => v / 2)) < 1e-6)
  }
  // slider presets: the values are written into the expression; ÷c with c = √d gives the original scores
  {
    const spec = editSpec('scores', arch, w.config)!
    const divC = spec.presets.find(p => p.id === 'divC')!
    check('÷c preset: c = 8 is written as a number', fillPreset(divC, { c: 8 }) === 's * sqrt(d) / 8')
    const dh = w.config.nEmbd / w.config.nHead
    const e = makeEdit('scores', 0, fillPreset(divC, { c: Math.sqrt(dh) }), arch, w.config)
    const sc = find(run(createModel(w), e.ok ? e.edit : null), 0, 'scores'), sb = find(base, 0, 'scores')
    check('÷c preset with c = √d_k gives the original scores', maxDiff(sc.data, sb.data) < 1e-4)
    const r1 = editSpec('resid1', arch, w.config)!.presets.find(p => p.id === 'mix')!
    check('α·x + β·a preset fills both sliders', fillPreset(r1, { 'α': 0.5, 'β': 1.25 }) === '0.5 * x + 1.25 * a')
    const e2 = makeEdit('resid1', 0, fillPreset(r1, { 'α': 1, 'β': 2 }), arch, w.config)
    const x2 = find(run(createModel(w), e2.ok ? e2.edit : null), 0, 'resid1').data
    const e3 = makeEdit('resid1', 0, 'x + 2 * a', arch, w.config)
    const x3 = find(run(createModel(w), e3.ok ? e3.edit : null), 0, 'resid1').data
    check('α = 1, β = 2 equals the "x + 2 * a" preset', maxDiff(x2, x3) === 0)
  }
  // GPU picked: an edited run is computed on the CPU (the GPU pass has no edit hooks)
  {
    const e = makeEdit('logits', -1, 'z / 2', arch, w.config)
    const s = new Session(w, prompt, { ...settings, maxNewTokens: 1, seed: 1 }, undefined, null, { edits: e.ok ? [e.edit] : [], device: 'gpu' })
    check('GPU picked + edited formula: not on the GPU', !s.usingGpu)
    check('GPU picked + edited formula: cpuForEdit is set (GPT-2 and Llama both run on the GPU)', s.cpuForEdit === true)
    while (!s.finished) s.stepInto()
    check('GPU picked + edited formula: the edit is applied', s.steps.some(x => x.edited))
    s.dispose()
  }
  // NaN / ∞ stop the pass with a clear error
  {
    const kind: OpKind = arch === 'gpt2' ? 'gelu' : 'swiglu'
    const e = makeEdit(kind, 'all', 'log(0 - 1)', arch, w.config)
    let err: unknown = null
    try { run(createModel(w), e.ok ? e.edit : null) } catch (x) { err = x }
    check('NaN from the formula throws FormulaValueError', err instanceof FormulaValueError, String(err))
    const s = new Session(w, prompt, { ...settings, maxNewTokens: 2, seed: 1 }, undefined, null, { edits: e.ok ? [e.edit] : [] })
    while (!s.finished) s.stepInto()
    check('session: the run stops with the NaN message', /not a number/.test(s.finishReason), s.finishReason)
  }
  // session: the original model runs in lockstep on the same tokens
  {
    const e = makeEdit('logits', -1, 'z * 2', arch, w.config)
    const s = new Session(w, prompt, { temperature: 1, topK: 0, topP: 1, maxNewTokens: 3, seed: 5 }, undefined, null, { edits: e.ok ? [e.edit] : [] })
    const plain = new Session(w, prompt, { temperature: 1, topK: 0, topP: 1, maxNewTokens: 3, seed: 5 })
    let pairs = 0, sameOps = true, maxShadow = 0
    while (!s.finished) {
      s.stepInto()
      const st = s.current, sh = st ? s.shadowAt(s.cursor) : undefined
      if (!st) continue
      if (!sh || sh.kind !== st.kind || sh.layer !== st.layer || sh.tokenIndex !== st.tokenIndex) sameOps = false
      pairs++
    }
    check('lockstep: every step has its original-formula twin', sameOps && pairs > 0, `${pairs} steps`)
    // replay the plain run on the edited run's tokens: its logits must equal the twin's
    const toks = s.generated.map(g => g.id)
    const m = createModel(w)
    let feed = prompt
    for (let ti = 0; ti < toks.length; ti++) {
      const g = m.forward(feed, ti, settings, mulberry32(1))
      let r = g.next()
      while (!r.done) { if (r.value.kind === 'logits') { const p = s.baselineAt(ti)!; const z = Float32Array.from(r.value.data); let mx = -Infinity; for (const v of z) mx = Math.max(mx, v); let sum = 0; for (let k = 0; k < z.length; k++) { z[k] = Math.exp(z[k] - mx); sum += z[k] } for (let k = 0; k < z.length; k++) z[k] /= sum; maxShadow = Math.max(maxShadow, maxDiff(p, z)) } r = g.next() }
      feed = [toks[ti]]
    }
    check('lockstep: the original probabilities are the unedited model on the same text', maxShadow < 1e-6, `max diff ${maxShadow}`)
    check('plain session has no original model', plain.shadowAt(0) === undefined && plain.edits.length === 0)
  }
  // several edits at once (up to MAX_EDITS): each changes its own op, together they equal the product of the parts
  {
    const mk = (kind: OpKind, layer: number | 'all', expr: string) => { const r = makeEdit(kind, layer, expr, arch, w.config); if (!r.ok) throw new Error(expr); return r.edit }
    const a = mk('softmax', 'all', 's / 2'), b = mk('resid1', 1, 'x + 0.5 * a'), c = mk('logits', -1, 'z / 2')
    const all = run(createModel(w), [a, b, c])
    const marked = all.filter(x => x.edited).map(x => `${x.layer}:${x.kind}`).sort().join(' ')
    check('three edits: exactly their ops are marked', marked === '-1:logits 0:softmax 1:resid1 1:softmax', marked)
    const zAll = find(all, -1, 'logits').data
    const zA = find(run(createModel(w), [a]), -1, 'logits').data
    check('three edits change the logits more than one alone', maxDiff(zAll, zA) > 1e-6)
    // order in the list does not matter
    const zRev = find(run(createModel(w), [c, b, a]), -1, 'logits').data
    check('three edits: the order of the list does not matter', maxDiff(zAll, zRev) === 0)
    // b and c only: softmax is the original one
    const bc = run(createModel(w), [b, c])
    check('two edits: the switched-off one is not applied', !find(bc, 0, 'softmax').edited && maxDiff(find(bc, 0, 'softmax').data, find(base, 0, 'softmax').data) === 0)
    const s = new Session(w, prompt, { ...settings, maxNewTokens: 2, seed: 1 }, undefined, null, { edits: [a, b, c], device: 'gpu' })
    check('session with three edits: not on the GPU, original model next to it', !s.usingGpu && s.edits.length === 3)
    while (!s.finished) s.stepInto()
    check('session with three edits: every step has its twin', s.steps.every((_, i) => !!s.shadowAt(i)))
    s.dispose()
  }
  // the most edits at once: six on different ops, all marked, the session runs with its twin model
  {
    const mk = (kind: OpKind, layer: number | 'all', expr: string) => { const r = makeEdit(kind, layer, expr, arch, w.config); if (!r.ok) throw new Error(expr); return r.edit }
    const six = [mk('softmax', 'all', 's / 2'), mk('resid1', 1, 'x + 0.5 * a'), mk('logits', -1, 'z / 2'), (arch === 'gpt2' ? mk('gelu', 0, 'max(u, 0)') : mk('swiglu', 0, 'u')), mk('scores', 1, 's * 2'), mk('resid2', 0, 'x + 0.5 * m')]
    check('MAX_EDITS edits fit: six', six.length === MAX_EDITS)
    const all = run(createModel(w), six)
    const marked = all.filter(x => x.edited).map(x => `${x.layer}:${x.kind}`).sort().join(' ')
    check('six edits: exactly their ops are marked', marked === ['-1:logits', `0:${arch === 'gpt2' ? 'gelu' : 'swiglu'}`, '0:resid2', '0:softmax', '1:resid1', '1:scores', '1:softmax'].sort().join(' '), marked)
    const zRev = find(run(createModel(w), [...six].reverse()), -1, 'logits').data
    check('six edits: the order of the list does not matter', maxDiff(find(all, -1, 'logits').data, zRev) === 0)
    const s = new Session(w, prompt, { ...settings, maxNewTokens: 2, seed: 1 }, undefined, null, { edits: six, device: 'gpu' })
    check('session with six edits: not on the GPU, original model next to it', !s.usingGpu && s.edits.length === 6)
    while (!s.finished) s.stepInto()
    check('session with six edits: every step has its twin', s.steps.every((_, i) => !!s.shadowAt(i)))
    s.dispose()
  }
}

console.log('list of edits')
{
  const E = (id: number, kind: OpKind, layer: number | 'all', on = true, expr = 'x'): EditEntry => ({ id, kind, layer, expr, on })
  check('overlap: same op, all blocks vs block 5', editsOverlap({ kind: 'softmax', layer: 'all' }, { kind: 'softmax', layer: 5 }))
  check('no overlap: same op, blocks 1 and 2', !editsOverlap({ kind: 'softmax', layer: 1 }, { kind: 'softmax', layer: 2 }))
  check('no overlap: other ops', !editsOverlap({ kind: 'softmax', layer: 'all' }, { kind: 'scores', layer: 'all' }))
  const full = [E(1, 'softmax', 'all'), E(2, 'resid1', 5), E(3, 'logits', -1), E(4, 'scores', 2), E(5, 'resid2', 'all'), E(6, 'ln1', 0), E(7, 'gelu', 0, false)]
  check(`MAX_EDITS is 6`, MAX_EDITS === 6)
  check('a 6th edit can be switched on', refuseOn(full.slice(0, 5).concat(E(6, 'ln1', 0, false)), E(6, 'ln1', 0, false)) === null)
  check('a 7th edit cannot be switched on', refuseOn(full, full[6])?.code === 'max')
  check('an edit that is on already can stay on', refuseOn(full, full[0]) === null)
  const r = putEntry(full, 'gelu', 1, 'u', 9)
  check('adding a 7th switched-on edit is refused, the list is unchanged', !r.ok && r.refusal.code === 'max')
  const r2 = putEntry(full, 'softmax', 'all', 's * 2', 9)
  check('the same op and scope replaces that entry (no 7th)', r2.ok && r2.list.length === 7 && r2.list[0].expr === 's * 2' && r2.list[0].id === 1)
  const r3 = putEntry([E(1, 'softmax', 'all')], 'softmax', 3, 's / 3', 9)
  check('the same op in an overlapping scope is refused as a conflict', !r3.ok && r3.refusal.code === 'overlap' && r3.refusal.other.id === 1)
  const r4 = putEntry([E(1, 'softmax', 'all', false)], 'softmax', 3, 's / 3', 9)
  check('a switched-off entry does not conflict', r4.ok && r4.list.length === 2)
  const w = gpt2()
  const list = [E(1, 'softmax', 'all', true, 's / 2'), E(2, 'logits', -1, false, 'z / 2')]
  const edits = entryEdits(list, 'gpt2', w.config)
  check('only switched-on entries become edits', edits.length === 1 && edits[0].kind === 'softmax')
  check('applied: the run uses exactly the switched-on entries', entriesApplied(list, edits))
  check('not applied after switching one on', !entriesApplied(list.map(e => ({ ...e, on: true })), edits))
  check('not applied after changing a formula', !entriesApplied([{ ...list[0], expr: 's / 3' }, list[1]], edits))
}

/** Step `s` to the end, keeping every step and its original-model twin. */
function collect(s: Session, out: { steps: Step[]; twins: (Step | undefined)[] } = { steps: [], twins: [] }) {
  while (!s.finished) {
    s.stepInto()
    if (s.current && out.steps[out.steps.length - 1] !== s.current) { out.steps.push(s.current); out.twins.push(s.shadowAt(s.cursor)) }
  }
  return out
}
const sameSteps = (a: Step[], b: Step[]) => a.length === b.length && a.every((x, i) => x.kind === b[i].kind && x.layer === b[i].layer && x.tokenIndex === b[i].tokenIndex && maxDiff(x.data, b[i].data) === 0)

/** Formulas changed mid-run (applyEdits): from the next computed op, without starting again. */
async function midRun(name: string, w: Weights) {
  console.log(`\n== ${name}: mid-run apply`)
  const arch = w.config.arch
  const kind: OpKind = arch === 'gpt2' ? 'gelu' : 'swiglu'
  const e = makeEdit(kind, 'all', arch === 'gpt2' ? 'max(u, 0)' : 'u', arch, w.config)
  if (!e.ok) { check('edit compiles', false); return }
  const st = { temperature: 1, topK: 0, topP: 1, maxNewTokens: 3, seed: 9 }
  // reference: the same edit from the start
  const ref = new Session(w, prompt, st, undefined, null, { edits: [e.edit] })
  const r = collect(ref)
  const plain = collect(new Session(w, prompt, st))
  // applied right after the embedding of token 1 (no edited op computed yet): the same run as from the start
  {
    const s = new Session(w, prompt, st)
    s.stepInto()
    const out = { steps: [s.current!], twins: [undefined] as (Step | undefined)[] }
    check('before: canApplyNow while paused mid-pass', s.canApplyNow)
    await s.applyEdits([e.edit])
    check('after the first op: compared with the original model', s.compared)
    check('after the first op: change recorded at token 1 op 2', s.editChanges.length === 1 && s.editChanges[0].tokenIndex === 0 && s.editChanges[0].index === 1, JSON.stringify(s.editChanges))
    check('after the first op: the original model is caught up (twin of op 1)', !!s.shadowAt(0) && maxDiff(s.shadowAt(0)!.data, s.current!.data) === 0)
    collect(s, out)
    check('after the first op: same steps as editing from the start', sameSteps(out.steps, r.steps), `${out.steps.length} vs ${r.steps.length}`)
    check('after the first op: same tokens as editing from the start', s.generated.map(g => g.id).join() === ref.generated.map(g => g.id).join())
    check('after the first op: twins equal the from-start run\'s twins', out.twins.slice(1).every((x, i) => !!x && !!r.twins[i + 1] && maxDiff(x.data, r.twins[i + 1]!.data) === 0))
    check('edited steps carry their formula', out.steps.filter(x => x.edited).every(x => x.editExpr === e.edit.expr) && out.steps.some(x => x.edited))
  }
  // applied between token 1 and token 2: token 1 is the unedited model's, the rest uses the edit
  {
    const s = new Session(w, prompt, st)
    const out = { steps: [] as Step[], twins: [] as (Step | undefined)[] }
    while (s.generated.length < 1) { s.stepInto(); out.steps.push(s.current!); out.twins.push(undefined) }
    await s.applyEdits([e.edit])
    check('between tokens: change starts at token 2 op 1', s.editChanges[0]?.tokenIndex === 1 && s.editChanges[0]?.index === 0, JSON.stringify(s.editChanges))
    collect(s, out)
    const n1 = out.steps.findIndex(x => x.tokenIndex === 1)
    check('between tokens: token 1 equals the unedited run', sameSteps(out.steps.slice(0, n1), plain.steps.slice(0, n1)) && s.generated[0].id === plain.steps.find(x => x.kind === 'sample')!.sample!.chosen)
    check('between tokens: no step of token 1 is edited, later ones are', !out.steps.slice(0, n1).some(x => x.edited) && out.steps.slice(n1).some(x => x.edited))
    // the twin of every later step is the unedited model on the same tokens
    const m = createModel(w)
    const rng = mulberry32(st.seed)
    let ok = true
    const toks = s.generated.map(g => g.id)
    for (let ti = 0, k = 0; ti < toks.length; ti++) {
      const g = m.forward(ti === 0 ? prompt : [toks[ti - 1]], ti, st, rng)
      for (let x = g.next(); !x.done; x = g.next(), k++) if (ti >= 1 && (!out.twins[k] || maxDiff(out.twins[k]!.data, x.value.data) !== 0)) ok = false
    }
    check('between tokens: twins equal the unedited model on the same tokens', ok)
    for (let i = 0; i < 200 && !s.originalText?.done; i++) await new Promise(res => setTimeout(res, 5))
    check('between tokens: the original text is computed too', !!s.originalText?.done && s.originalText.ids.length === 3)
  }
  // a block list and a head scope applied mid-run: only the listed block is edited, only the listed head changes
  {
    const list = makeEdit(kind, [1], e.edit.expr, arch, w.config), head = makeEdit('scores', [1], 's / 2', arch, w.config, [0])
    if (list.ok && head.ok) {
      const s = new Session(w, prompt, st)
      while (s.generated.length < 1) s.stepInto()
      await s.applyEdits([list.edit, head.edit])
      const out = collect(s)
      const ed = out.steps.filter(x => x.edited)
      check('block list mid-run: only block 1 is edited', ed.some(x => x.kind === kind) && ed.some(x => x.kind === 'scores') && ed.every(x => x.layer === 1))
      // before block 1's scores nothing differs in that pass except through the cache, so compare the first edited one
      const k = out.steps.findIndex(x => x.edited && x.kind === 'scores')
      const a = out.steps[k], b = out.twins[k]!, [H, , C] = a.shape, R = a.data.length / H / C
      const headDiff = (h: number) => { let m = 0; for (let j = 0; j < R * C; j++) { const d = Math.abs(a.data[h * R * C + j] - b.data[h * R * C + j]); if (Number.isFinite(d)) m = Math.max(m, d) } return m }
      check('head scope mid-run: head 0 changes, head 1 does not', headDiff(0) > 0 && headDiff(1) === 0, `${headDiff(0)} ${headDiff(1)}`)
    } else check('list and head edits compile', false)
  }
  // switching the edit off mid-run: later ops use the original formula again, the comparison stays
  {
    const s = new Session(w, prompt, st, undefined, null, { edits: [e.edit] })
    const out = { steps: [] as Step[], twins: [] as (Step | undefined)[] }
    while (s.generated.length < 1) { s.stepInto(); out.steps.push(s.current!) }
    await s.applyEdits([])
    collect(s, out)
    check('switched off mid-run: no step after the change is edited', !out.steps.filter(x => x.tokenIndex >= 1).some(x => x.edited) && out.steps.some(x => x.edited))
    check('switched off mid-run: still compared with the original model', s.compared && s.edits.length === 0)
  }
  // the current pass came from the GPU: the change waits for the next token
  {
    const s = new Session(w, prompt, st)
    const out = { steps: [] as Step[], twins: [] as (Step | undefined)[] }
    s.stepInto(); s.stepInto(); s.stepInto()
    s.steps[0].gpu = { passMs: 0 }
    ;(s as unknown as { usingGpu: boolean }).usingGpu = true
    await s.applyEdits([e.edit])
    check('GPU pass under way: change starts at the next token', s.editChanges[0]?.afterGpu === true && s.editChanges[0].tokenIndex === 1 && s.editChanges[0].index === 0, JSON.stringify(s.editChanges))
    check('GPU pass under way: the run moves to the CPU', !s.usingGpu && s.cpuForEdit)
    collect(s, out)
    check('GPU pass under way: no op of token 1 is edited, later ones are', !out.steps.filter(x => x.tokenIndex === 0).some(x => x.edited) && out.steps.some(x => x.edited && x.tokenIndex === 1))
  }
  // finished runs cannot change their formulas
  {
    const s = new Session(w, prompt, st)
    collect(s)
    check('finished run: canApplyNow is false', !s.canApplyNow)
  }
}

async function main() {
  suite('GPT-2 shape', gpt2())
  suite('Llama shape', llama())
  await midRun('GPT-2 shape', gpt2())
  await midRun('Llama shape', llama())
  // the unedited model's own text is computed in the background
  const w = gpt2()
  const e = makeEdit('logits', -1, 'z * 3', 'gpt2', w.config)
  const s = new Session(w, prompt, { temperature: 0, topK: 0, topP: 1, maxNewTokens: 4, seed: 1 }, undefined, null, { edits: e.ok ? [e.edit] : [] })
  for (let i = 0; i < 200 && !s.originalText?.done; i++) await new Promise(r => setTimeout(r, 5))
  check('original text: finished in the background', !!s.originalText?.done && s.originalText.ids.length === 4, JSON.stringify(s.originalText?.ids))
  console.log(failures ? `\n${failures} FAILED` : '\nall passed')
  if (failures) process.exit(1)
}
main()
