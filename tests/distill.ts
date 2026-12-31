// Knowledge distillation, level 1 (Experiment page, Distillation tab): fixed values of an independent
// check, gradients against finite differences, reproducibility, the
// teacher read from small random-weight models of both architectures, and the CSV report.
// Run: npm run test:distill
import { Weights, type Tensor } from '../src/engine/weights'
import { softmaxInPlace } from '../src/engine/model'
import {
  candidates, cleanDistill, DISTILL_MAX_STEPS, drawOf, fromNumbers, klDiv, lossA, lossB, readTeacher, sentenceEnd, sentenceIds, softmaxT, startDistill, stepDistill, teacherAt, topOf, wordOf,
  type DistillSettings, type Teacher,
} from '../src/engine/distill'
import { decode, encode, showToken } from '../src/engine/tokenizer'
import { en } from '../src/ui/i18n/en'
import { ja } from '../src/ui/i18n/ja'
import { reportRows, toCsv } from '../src/ui/expExport'
import { distillReport } from '../src/ui/distillExport'
import { ExperimentStore } from '../src/ui/experiment'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const near = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol

// ---------- fixed values (S53 display values, renormalised; logits 0, T 1, learning rate 1) ----------

console.log('Fixed values of the Codex check')
const shown = [0.167, 0.0822, 0.0209, 0.0150, 0.0136]
const cand = fromNumbers([0, 1, 2, 3, 4], shown.map(Math.log), shown)
const fake: Teacher = { prompt: [1], logits: new Float32Array(5), ms: 0 }
const base: DistillSettings = { k: 5, temperature: 1, lr: 1, init: 0 }
check('candidates hold 29.87% of the teacher', near(cand.inside, 0.2987, 1e-9), cand.inside.toFixed(4))
check('renormalised target: dog 55.91%, cat 27.52%', near(cand.q[0], 0.5591, 5e-5) && near(cand.q[1], 0.2752, 5e-5), cand.q.map(x => (x * 100).toFixed(2)).join(' / '))
const s = startDistill(fake, base, cand)
check('step 0: both students at 20% each', s.a.every(v => v === 0) && softmaxT(s.b).every(p => near(p, 0.2, 1e-12)))
check('step 0: KL 0.4523 for both', near(s.history[0].klA, 0.4523, 5e-5) && near(s.history[0].klB, 0.4523, 5e-5), s.history[0].klA.toFixed(4))
stepDistill(s, 1)
const pa1 = softmaxT(s.a), pb1 = softmaxT(s.b)
check('step 1: A 40.46 / 14.88 %', near(pa1[0], 0.4046, 5e-5) && near(pa1[1], 0.1488, 5e-5), pa1.map(x => (x * 100).toFixed(2)).join(' / '))
check('step 1: B 28.05 / 21.11 / 17.20 / 16.86 / 16.78 %', [0.2805, 0.2111, 0.1720, 0.1686, 0.1678].every((v, i) => near(pb1[i], v, 5e-5)), pb1.map(x => (x * 100).toFixed(2)).join(' / '))
check('step 1: KL A 0.1886 < KL B 0.2755 (A is closer at first)', near(s.history[1].klA, 0.1886, 5e-5) && near(s.history[1].klB, 0.2755, 5e-5))
stepDistill(s, 1)
check('step 2: KL A 0.1420 · B 0.1688', near(s.history[2].klA, 0.1420, 5e-5) && near(s.history[2].klB, 0.1688, 5e-5), `${s.history[2].klA.toFixed(4)} · ${s.history[2].klB.toFixed(4)}`)
stepDistill(s, 1)
check('step 3: KL A 0.1879 · B 0.1074 (B is closer from here)', near(s.history[3].klA, 0.1879, 5e-5) && near(s.history[3].klB, 0.1074, 5e-5), `${s.history[3].klA.toFixed(4)} · ${s.history[3].klB.toFixed(4)}`)
stepDistill(s, 7)
check('step 10: KL A 0.5809 · B 0.0118', near(s.history[10].klA, 0.5809, 5e-5) && near(s.history[10].klB, 0.0118, 5e-5), `${s.history[10].klA.toFixed(4)} · ${s.history[10].klB.toFixed(4)}`)
check('step 10: A 91.28%, B 53.54%', near(softmaxT(s.a)[0], 0.9128, 5e-5) && near(softmaxT(s.b)[0], 0.5354, 5e-5))
stepDistill(s, 90)
check('step 100: KL A 1.5805 · B 0.0000', near(s.history[100].klA, 1.5805, 5e-5) && s.history[100].klB < 5e-5, `${s.history[100].klA.toFixed(4)} · ${s.history[100].klB.toExponential(2)}`)
check('step 100: A 99.19%, B = target', near(softmaxT(s.a)[0], 0.9919, 5e-5) && softmaxT(s.b).every((p, i) => near(p, cand.q[i], 1e-4)))
check('history has one row per update', s.history.length === 101 && s.history.every((r, i) => r.step === i))

// ---------- reproducibility and the step limit ----------

const again = stepDistill(startDistill(fake, base, cand), 100)
check('start over: the same numbers again', again.a.join() === s.a.join() && again.b.join() === s.b.join())
const split = startDistill(fake, base, cand)
for (let i = 0; i < 10; i++) stepDistill(split, 10)
check('10 × 10 updates = 100 updates', split.a.join() === s.a.join() && split.b.join() === s.b.join())
const capped = stepDistill(startDistill(fake, base, cand), DISTILL_MAX_STEPS + 50)
check('updates stop at the limit', capped.step === DISTILL_MAX_STEPS && capped.history.length === DISTILL_MAX_STEPS + 1)

// ---------- gradients against finite differences ----------

console.log('\nGradients')
const z = [0.3, -1.2, 2.0, 0.1, -0.4, 0.9]
const q6 = softmaxT([1.5, 0.2, -0.3, 0.8, -1.0, 0.0])
for (const t of [1, 0.5, 3]) {
  const qT = teacherAt(fromNumbers([0, 1, 2, 3, 4, 5], [], q6), t)
  const g = lossB(z, qT, t).grad
  const h = 1e-6
  const num = z.map((_, i) => { const up = z.slice(), dn = z.slice(); up[i] += h; dn[i] -= h; return (lossB(up, qT, t).loss - lossB(dn, qT, t).loss) / (2 * h) })
  const err = Math.max(...g.map((v, i) => Math.abs(v - num[i]) / Math.max(1e-8, Math.abs(num[i]) + Math.abs(v))))
  check(`B gradient = finite difference (T ${t})`, err < 1e-5, `relative error ${err.toExponential(1)}`)
}
{
  const g = lossA(z).grad
  const h = 1e-6
  const num = z.map((_, i) => { const up = z.slice(), dn = z.slice(); up[i] += h; dn[i] -= h; return (lossA(up).loss - lossA(dn).loss) / (2 * h) })
  const err = Math.max(...g.map((v, i) => Math.abs(v - num[i]) / Math.max(1e-8, Math.abs(num[i]) + Math.abs(v))))
  check('A gradient = finite difference', err < 1e-5, `relative error ${err.toExponential(1)}`)
}
const q6t = teacherAt(fromNumbers([0, 1, 2, 3, 4, 5], [], q6), 2)
const direct = softmaxT([1.5, 0.2, -0.3, 0.8, -1.0, 0.0], 2)
check('teacher at T = softmax(logits / T) inside the candidates', q6t.every((v, i) => near(v, direct[i], 1e-9)))
// T changes the path of B, not where it ends (its logits are free)
for (const t of [0.5, 2, 4]) {
  const r = stepDistill(startDistill(fake, { ...base, temperature: t, lr: 0.5 }, cand), 3000)
  check(`T ${t}: B ends at the teacher (temperature 1)`, r.history[r.history.length - 1].klB < 1e-6, r.history[r.history.length - 1].klB.toExponential(1))
}
const t2 = stepDistill(startDistill(fake, { ...base, temperature: 2 }, cand), 1)
check('T changes the path of B', t2.b.join() !== stepDistill(startDistill(fake, base, cand), 1).b.join())
check('T does not change student A', t2.a.join() === stepDistill(startDistill(fake, base, cand), 1).a.join())
check('KL(q ‖ q) = 0', klDiv(cand.q, cand.q) === 0)

// ---------- the words of a sentence ----------

const three = [Math.log(0.5), Math.log(0.3), Math.log(0.2)]
check('B’s draw follows its probabilities', [0, 0.49, 0.51, 0.79, 0.81, 0.999999].map(r => drawOf(three, r)).join() === '0,0,1,1,2,2')
check('top word: none while the first place is shared', topOf([1, 1, 0]) === null && topOf([0, 2, 1]) === 1)
const ends = (t: string) => sentenceEnd({ base: [], baseText: '', chat: false, words: [{ id: encode(t)[0], who: 'a', p: 1, rank: 0, stop: false, state: s }] })
check('end of a sentence: full stop, "!", "?" or a line break', ends('.') === 'mark' && ends('?') === 'mark' && ends('\n') === 'mark' && ends(',') === null && ends(' a') === null)

// ---------- settings ----------

const c1 = cleanDistill({ k: 50, temperature: -1, lr: Number.NaN, init: 99 })
check('settings are kept in range', c1.k === 20 && c1.temperature === 0.1 && c1.lr === 1 && c1.init === 10, JSON.stringify(c1))
check('K is a whole number', cleanDistill({ k: 4.6 }).k === 5)

// ---------- teacher read from random-weight models ----------

let seed = 7
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 520
function gpt2(): Weights {
  const d = 64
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
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 64 })
}

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const ctl = { cancelled: false }
  const teacher = await readTeacher(w, [11, 42, 7, 100, 5], ctl)
  const p = Float32Array.from(teacher.logits)
  softmaxInPlace(p)
  const c = candidates(teacher.logits, 8)
  const sorted = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, 8)
  check('candidates = the teacher’s top 8 in order', c.ids.join() === sorted.join())
  check('whole-vocabulary probabilities match softmax', c.pFull.every((v, i) => near(v, p[c.ids[i]], 1e-6)))
  check('inside + outside = 1, q adds up to 1', near(c.inside + c.outside, 1, 1e-9) && near(c.q.reduce((a, b) => a + b, 0), 1, 1e-9))
  const again = await readTeacher(w, [11, 42, 7, 100, 5], ctl)
  check('reading the teacher twice gives the same logits', again.logits.every((v, i) => v === teacher.logits[i]))
  const st = stepDistill(startDistill(teacher, { k: 8, temperature: 1, lr: 1, init: 0 }), 200)
  check('B gets close to the teacher; A moves away', st.history[200].klB < 0.01 && st.history[200].klA > st.history[200].klB, `KL A ${st.history[200].klA.toFixed(3)} · B ${st.history[200].klB.toFixed(4)}`)

  // a sentence, one word at a time (through the page's store)
  const store = new ExperimentStore(w, 'gpt2')
  const base = [11, 42, 7, 100, 5]
  const text = decode(base)
  await store.runDistTeacher(base)
  check('no word before the first update', wordOf(store.dist!, 'a') === null && wordOf(store.dist!, 'b', 0.5) === null)
  store.distStep(10)
  const trained = store.dist!
  await store.distNext('a', text, false)
  check('A adds the teacher’s top-1 and the teacher reads the longer prompt', store.distTeacher!.prompt.join() === [...base, trained.cand.ids[0]].join() && store.dist!.step === 0)
  const direct = await readTeacher(w, [...base, trained.cand.ids[0]], ctl)
  check('the reading equals a direct one', direct.logits.every((v, i) => v === store.distTeacher!.logits[i]))
  check('the prompt text gets the word', store.distText?.from === text && store.distText?.to === text + decode([trained.cand.ids[0]]))
  store.distStep(3)
  await store.distNext('b', store.distText!.to, false)
  const sent2 = store.distSent!
  check('B adds one of the candidates', sent2.words.length === 2 && sent2.words[1].who === 'b' && sent2.words[1].state.cand.ids.includes(sent2.words[1].id))
  const repW = distillReport(store.dist!, { w: en.csv, tabs: en.exp.tabs, tok: { decode, show: showToken }, model: 'test', at: new Date(2026, 11, 18), ablationText: () => '' }, en.dist.csv, sent2)
  check('CSV: one row per added word, as wide as its header', repW.tables[2].rows.length === 2 && repW.tables[2].rows.every(r => r.length === repW.tables[2].columns.length))
  store.distBack(true)
  check('restart: the first word’s students return as trained', store.distSent === null && store.dist === trained && store.distTeacher!.prompt.join() === base.join() && store.distText?.to === text)

  // the model's own end mark finishes the text: no new reading, nothing added to the prompt
  store.dist = stepDistill(startDistill(store.distTeacher!, { k: 2, temperature: 1, lr: 1, init: 0 }, fromNumbers([50256, 11], [1, 0], [0.7, 0.3])), 5)
  const before = store.dist
  await store.distNext('a', text, false)
  const stopped = store.distSent!
  check('end mark: finished, not in the text', sentenceEnd(stopped) === 'stop' && sentenceIds(stopped).join() === base.join() && store.dist === before)
  await store.distNext('a', text, false)
  check('no word after the end mark; one word back reopens the sentence', store.distSent!.words.length === 1 && (store.distBack(), store.distSent === null && store.dist !== null))

  for (const [lang, d] of [['en', en], ['ja', ja]] as const) {
    const ctx = { w: d.csv, tabs: d.exp.tabs, tok: { decode, show: showToken }, model: 'test', at: new Date(2026, 11, 18), ablationText: () => '' }
    const rep = distillReport(st, ctx, d.dist.csv)
    check(`CSV (${lang}): one candidate row each, two history rows per update`, rep.tables[0].rows.length === 8 && rep.tables[1].rows.length === 2 * 201)
    const csv = toCsv(reportRows(rep, d.csv, d.exp.tabs.distill))
    check(`CSV (${lang}) renders with the tab name`, csv.includes(d.exp.tabs.distill) && csv.includes(d.dist.csv.tHistory))
  }
}

async function main() {
  await suite('GPT-2 shape', gpt2())
  await suite('Llama shape', llama())
  console.log(failures ? `\n${failures} check(s) failed` : '\nall distillation checks passed')
  if (failures) process.exit(1)
}
void main()
