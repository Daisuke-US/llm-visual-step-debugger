// Compares the TypeScript engine with reference values from PyTorch (scripts/reference.py).
// Run: npm test   (after: python scripts/reference.py [--random])
//      tsx tests/compare.ts reference-smollm2.json   (after: python scripts/reference.py --model smollm2 [--random])
//      The real SmolLM2-135M-Instruct run also checks the chat template and the greedy answer to two questions.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseSafetensors } from '../src/engine/weights'
import { mulberry32, softmaxInPlace, stepsPerToken, type Step } from '../src/engine/model'
import { Ablation } from '../src/engine/ablation'
import { createModel } from '../src/engine/session'
import { decode, isSpecial, setTokenizer, stopIds, tokenizerFromJson } from '../src/engine/tokenizer'
import { chatTokens } from '../src/engine/chat'
import { MODELS } from '../src/engine/models'
import { attribute } from '../src/engine/attribution'
import { steeringVector } from '../src/engine/steering'

const root = join(import.meta.dirname, '..')
const refName = process.argv[2] ?? 'reference.json'
const refPath = join(root, 'tests/fixtures', refName)
if (!existsSync(refPath)) {
  console.log(`skipped: ${refName} not found (run python scripts/reference.py${refName.includes('smollm2') ? ' --model smollm2' : ''} [--random])`)
  process.exit(0)
}
const ref = JSON.parse(readFileSync(refPath, 'utf8'))
const file = readFileSync(join(root, ref.weights))
const buf = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength)
const weights = parseSafetensors(buf, ref.config ? JSON.parse(readFileSync(join(root, ref.config), 'utf8')) : undefined)
const tokPath = ref.config ? join(root, ref.config, '../tokenizer.json') : ''
const chatDef = ref.chat ? MODELS['smollm2-135m-instruct'] : null
if (tokPath && existsSync(tokPath)) setTokenizer(tokenizerFromJson(ref.model, readFileSync(tokPath, 'utf8'), chatDef?.stopTokens))
const newModel = () => createModel(weights)
const model = newModel()
const d = model.cfg.nEmbd
const TOL = 1e-4

let failures = 0
/** largest difference, relative to the largest reference magnitude (at least 1) */
function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>) {
  let m = 0, scale = 1
  for (let i = 0; i < a.length; i++) { m = Math.max(m, Math.abs(a[i] - b[i])); scale = Math.max(scale, Math.abs(b[i])) }
  return m / scale
}
function check(label: string, diff: number, tol = TOL) {
  const ok = diff <= tol
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label.padEnd(46)} max relative diff = ${diff.toExponential(2)}`)
}

const greedy = { temperature: 0, topK: 0, topP: 1 }
function run(tokens: number[], tokenIndex: number) {
  const gen = model.forward(tokens, tokenIndex, greedy, mulberry32(1))
  const steps: Step[] = []
  let r = gen.next()
  const t0 = performance.now()
  while (!r.done) { steps.push(r.value); r = gen.next() }
  return { steps, ms: performance.now() - t0 }
}

console.log(`${ref.model ?? 'gpt2'} (${model.arch.id}): ${model.cfg.nLayer} layers, ${model.cfg.nHead} heads / ${model.cfg.nKvHead} kv, ${weights.totalParams().toLocaleString()} parameters`)
const first = run(ref.tokens, 0)
console.log(`prompt pass (${ref.tokens.length} tokens): ${first.steps.length} steps, ${first.ms.toFixed(0)} ms`)
if (first.steps.length !== stepsPerToken(model.cfg.nLayer, model.arch)) { failures++; console.log('FAIL step count') }

const T = ref.tokens.length
for (let l = 0; l <= model.cfg.nLayer - 1; l++) {
  const rows = model.residualRows(l)
  const mine = rows.data.subarray(0, T * d)
  const theirs = (ref.hidden[l] as number[][]).slice(0, T).flat()
  check(`residual entering block ${l}`, maxDiff(mine, theirs))
}
check('final norm', maxDiff(model.ln_f.data.subarray(0, T * d), (ref.final_ln as number[][]).slice(0, T).flat()))
for (const [key, h] of [['attn_l0_h0', 0], ['attn_l0_hlast', model.cfg.nHead - 1]] as const) {
  if (!ref[key]) continue
  const probs = model.attnProbs(0)[h]
  let m = 0
  for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) m = Math.max(m, Math.abs(probs[i][j] - ref[key][i][j]))
  check(`attention probs layer 0 head ${h}`, m)
}
check('logits (last prompt token)', maxDiff(model.lastLogits!, ref.logits_last[0]))

// incremental tokens: only the new row is computed, earlier rows come from the cache
ref.extra.forEach((tok: number, i: number) => {
  const r = run([tok], i + 1)
  check(`logits after appending token ${tok} (${r.ms.toFixed(0)} ms)`, maxDiff(model.lastLogits!, ref.logits_last[i + 1]))
})
const Tall = T + ref.extra.length
check('residual after all tokens, last block input', maxDiff(model.residualRows(model.cfg.nLayer - 1).data.subarray(0, Tall * d), (ref.hidden[model.cfg.nLayer - 1] as number[][]).flat()))

{
  // argmax of our logits must equal PyTorch's for every compared position
  const am = (a: ArrayLike<number>) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b }
  const ok = am(model.lastLogits!) === am(ref.logits_last[ref.logits_last.length - 1])
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} same most likely next token as PyTorch`)
}
{
  // sample output: greedy continuation of the prompt (meaningful only with the real weights)
  const g = newModel()
  const ids: number[] = []
  let feed = ref.tokens as number[]
  for (let i = 0; i < 15; i++) {
    const gen = g.forward(feed, i, greedy, mulberry32(1))
    let r = gen.next()
    while (!r.done) r = gen.next()
    ids.push(r.value)
    feed = [r.value]
  }
  console.log(`\ngreedy continuation: ${JSON.stringify(decode(ref.tokens) + decode(ids))}`)
}
{
  // ablation: the same parts switched off as PyTorch's hooks in scripts/reference.py
  if (ref.ablation) {
    const g = createModel(weights, Ablation.of(ref.ablation))
    const gen = g.forward(ref.tokens, 0, greedy, mulberry32(1))
    for (let r = gen.next(); !r.done; r = gen.next()) { /* run to the end */ }
    check(`logits with parts switched off (${Ablation.of(ref.ablation).summary()})`, maxDiff(g.lastLogits!, ref.ablation.logits_last))
  }
  if (ref.ablation_scaled) {
    const ab = Ablation.of(ref.ablation_scaled)
    const g = createModel(weights, ab)
    const gen = g.forward(ref.tokens, 0, greedy, mulberry32(1))
    for (let r = gen.next(); !r.done; r = gen.next()) { /* run to the end */ }
    check(`logits with factors (${ab.summary()})`, maxDiff(g.lastLogits!, ref.ablation_scaled.logits_last))
  }
  if (ref.steering) {
    // steering: the same vector as PyTorch, and the same logits with it added
    const s = ref.steering
    const vec = await steeringVector(weights, s.layer, s.a, s.b, { cancelled: false }, s.start, s.pad)
    check(`steering vector (block ${s.layer}, |v| = ${vec.norm.toFixed(2)})`, maxDiff(vec.vector, s.vector))
    check('steering: mean residual length', Math.abs(vec.residNorm - s.resid_norm) / Math.max(1, s.resid_norm))
    const g = createModel(weights, Ablation.none, { layer: s.layer, vector: vec.vector, scale: s.scale })
    const gen = g.forward(ref.tokens, 0, greedy, mulberry32(1))
    for (let r = gen.next(); !r.done; r = gen.next()) { /* run to the end */ }
    check(`logits with steering ×${s.scale}`, maxDiff(g.lastLogits!, s.logits_last))
    console.log(`     raises ${vec.up.map(u => JSON.stringify(decode([u.id]))).join(' ')} · lowers ${vec.down.map(u => JSON.stringify(decode([u.id]))).join(' ')}`)
  }
  if (ref.patching) {
    // activation patching: same logit differences as PyTorch's hooks
    const P = ref.patching
    const run = (toks: number[], m = createModel(weights)) => { const g = m.forward(toks, 0, greedy, mulberry32(1)); for (let r = g.next(); !r.done; r = g.next()) { /* run */ } return m }
    const mc = run(P.clean), mx = run(P.corrupt)
    const ld = (m: { lastLogits: Float32Array | null }) => m.lastLogits![P.answers[0]] - m.lastLogits![P.answers[1]]
    check('patching: LD of the clean prompt', Math.abs(ld(mc) - P.ld_clean) / Math.max(1, Math.abs(P.ld_clean)))
    check('patching: LD of the corrupted prompt', Math.abs(ld(mx) - P.ld_corrupt) / Math.max(1, Math.abs(P.ld_corrupt)))
    for (const c of P.cases as { site: (string | number | null)[]; ld: number }[]) {
      const [kind, layer, a, b] = c.site as [string, number, number | null, number | null]
      const site = kind === 'resid' ? { kind: 'resid' as const, layer, pos: a as number }
        : kind === 'head' ? { kind: 'head' as const, layer, head: a as number, pos: b }
          : { kind: kind as 'attn' | 'mlp', layer, pos: a }
      const m = createModel(weights)
      m.patch = { site, src: mc }
      m.resume = { src: mx, below: layer }
      run(P.corrupt, m)
      check(`patching ${JSON.stringify(c.site)}: LD ${ld(m).toFixed(3)}`, Math.abs(ld(m) - c.ld) / Math.max(1, Math.abs(c.ld)))
    }
  }
  if (ref.trace) {
    // causal tracing (Factual recall tab): the same noised and restored probabilities as PyTorch's hooks
    const R = ref.trace as { tokens: number[]; subject: [number, number]; answer: number; window: number; noise: number[][][]; p_clean: number; p_noised: number; cases: { site: [string, number, number]; p: number }[] }
    const noises = R.noise.map(sample => new Map(sample.map((v, i) => [R.subject[0] + i, Float32Array.from(v)] as [number, Float32Array])))
    const pAt = (m: { lastLogits: Float32Array | null }) => { const pr = Float32Array.from(m.lastLogits!); softmaxInPlace(pr); return pr[R.answer] }
    const go = (m: ReturnType<typeof createModel>) => { const g = m.forward(R.tokens, 0, greedy, mulberry32(1)); for (let r = g.next(); !r.done; r = g.next()) { /* run */ } return m }
    const clean = go(createModel(weights))
    check('trace: p(answer) clean', Math.abs(pAt(clean) - R.p_clean))
    const mean = (f: (k: number) => number) => noises.reduce((a, _, k) => a + f(k), 0) / noises.length
    check('trace: p(answer) noised', Math.abs(mean(k => { const m = createModel(weights); m.embedNoise = noises[k]; return pAt(go(m)) }) - R.p_noised))
    for (const c of R.cases) {
      const [kind, pos, l] = c.site
      const nL = weights.config.nLayer
      const lo = kind === 'resid' ? l : Math.max(0, l - Math.floor(R.window / 2)), hi = kind === 'resid' ? l : Math.min(nL - 1, l + Math.floor(R.window / 2))
      const p = mean(k => {
        const m = createModel(weights)
        m.embedNoise = noises[k]
        m.patch = { site: kind === 'resid' ? { kind: 'resid', layer: l + 1, pos } : { kind: kind as 'mlp' | 'attn', layer: lo, pos }, src: clean, upTo: hi }
        return pAt(go(m))
      })
      check(`trace ${JSON.stringify(c.site)}: p ${p.toFixed(4)}`, Math.abs(p - c.p))
    }
  }
  if (ref.attribution) {
    // logit attribution: the same direct share for every head as PyTorch's hooks
    const A = ref.attribution as { tokens: number[]; answers: [number, number]; heads: number[][]; ld: number }
    const r = await attribute(weights, { tokens: A.tokens, answer: A.answers[0], other: A.answers[1] }, { cancelled: false })
    check('attribution: logit difference', Math.abs(r.actual - A.ld) / Math.max(1, Math.abs(A.ld)))
    check('attribution: shares add up to the logit difference', Math.abs(r.total - r.actual) / Math.max(1, Math.abs(r.actual)))
    check('attribution: every head\'s share', maxDiff(r.heads.flat(), A.heads.flat()))
  }
  if (ref.ioi) {
    // the Experiment page's example: same probabilities of " Mary" as PyTorch, with and without the name mover heads
    const p = (ab: Ablation) => {
      const g = createModel(weights, ab)
      const gen = g.forward(ref.ioi.tokens, 0, greedy, mulberry32(1))
      for (let r = gen.next(); !r.done; r = gen.next()) { /* run to the end */ }
      const pr = Float32Array.from(g.lastLogits!); softmaxInPlace(pr); return pr
    }
    const p0 = p(Ablation.none), p1 = p(Ablation.of({ heads: ref.ioi.heads }))
    check('IOI example: p(" Mary"), all heads on', Math.abs(p0[ref.ioi.mary] - ref.ioi.p_mary))
    check('IOI example: p(" Mary"), name mover heads off', Math.abs(p1[ref.ioi.mary] - ref.ioi.p_mary_ablated))
    console.log(`     IOI example: p(" Mary") ${(p0[ref.ioi.mary] * 100).toFixed(1)}% → ${(p1[ref.ioi.mary] * 100).toFixed(1)}%, p(" John") ${(p0[ref.ioi.john] * 100).toFixed(1)}% → ${(p1[ref.ioi.john] * 100).toFixed(1)}%`)
  }
}
{
  // tokenizer: same ids as the Hugging Face tokenizer (real SmolLM2 only)
  const cases = (ref.tokenizer_cases ?? []) as { text: string; ids: number[] }[]
  if (cases.length && tokPath && existsSync(tokPath)) {
    const tk = tokenizerFromJson(ref.model, readFileSync(tokPath, 'utf8'))
    for (const c of cases) {
      const mine = tk.encode(c.text)
      const ok = mine.length === c.ids.length && mine.every((v, i) => v === c.ids[i])
      const round = tk.decode(mine) === c.text
      if (!ok || !round) failures++
      console.log(`${ok ? 'ok  ' : 'FAIL'} tokenizer ${JSON.stringify(c.text.slice(0, 30)).padEnd(34)} ${ok ? `${mine.length} ids` : `mine ${JSON.stringify(mine)} vs ${JSON.stringify(c.ids)}`}${round ? '' : ' (decode differs)'}`)
    }
  }
}
{
  // chat template: same prompt ids as Hugging Face's apply_chat_template, and the same greedy answer, which must
  // stop at <|im_end|> (real SmolLM2-Instruct only)
  const cases = (ref.chat ?? []) as { user: string; ids: number[]; answer: number[] }[]
  for (const c of cases) {
    const { ids } = chatTokens({ system: chatDef!.chat!.defaultSystem, user: c.user })
    const same = ids.length === c.ids.length && ids.every((v, i) => v === c.ids[i])
    if (!same) failures++
    console.log(`${same ? 'ok  ' : 'FAIL'} chat template ${JSON.stringify(c.user).padEnd(34)} ${same ? `${ids.length} ids` : `mine ${JSON.stringify(ids)} vs ${JSON.stringify(c.ids)}`}`)
    const g = newModel()
    const out: number[] = []
    let feed = ids, tie = '', mismatch = false
    while (out.length < c.answer.length) {
      const gen = g.forward(feed, out.length, greedy, mulberry32(1))
      let r = gen.next()
      while (!r.done) r = gen.next()
      const want = c.answer[out.length]
      if (want !== undefined && r.value !== want) {
        // a different pick is fine only when both tokens score (almost) the same: float rounding decides a tie
        const gap = Math.abs(g.lastLogits![r.value] - g.lastLogits![want])
        tie = gap < 1e-3 ? `near tie at token ${out.length + 1} (gap ${gap.toExponential(1)}), compared up to there` : ''
        if (!tie) { mismatch = true; failures++; console.log(`FAIL chat answer differs at token ${out.length + 1}: ${JSON.stringify(decode([r.value]))} vs ${JSON.stringify(decode([want]))} (gap ${gap.toFixed(4)})`) }
        out.push(r.value)
        break
      }
      out.push(r.value)
      if (stopIds().includes(r.value)) break
      feed = [r.value]
    }
    const stopped = stopIds().includes(out[out.length - 1])
    const hfStopped = stopIds().includes(c.answer[c.answer.length - 1])
    const okAnswer = tie !== '' || (!mismatch && out.length === c.answer.length && stopped === hfStopped)
    if (!okAnswer && !mismatch) failures++
    console.log(`${okAnswer ? 'ok  ' : 'FAIL'} chat answer (${out.length} tokens${stopped ? ', ended with ' + decode([out[out.length - 1]]) : ', no stop token'})${tie ? ' · ' + tie : ''}`)
    console.log(`     ${JSON.stringify(decode(out.filter(i => !isSpecial(i))))}`)
    if (!hfStopped) console.log('     note: PyTorch did not reach <|im_end|> either within the limit')
  }
}
console.log(failures ? `\n${failures} check(s) failed` : '\nall checks passed')
process.exit(failures ? 1 : 0)
