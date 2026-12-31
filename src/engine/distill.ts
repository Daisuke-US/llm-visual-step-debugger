// Knowledge distillation, level 1 (Experiment page, "Distillation" tab).
//
// The teacher is the loaded model, read once on one prompt: its next-token logits after the last token. The K most
// likely tokens become the candidates. Two students start from the same logits (one number per candidate, nothing
// else) and are updated with plain gradient descent, with the same learning rate and the same number of updates:
//  - student A learns only the teacher's top-1 token (a one-hot label, cross-entropy at temperature 1);
//  - student B learns the teacher's whole distribution inside the candidates (soft labels), at the distillation
//    temperature T: loss T² · KL(q_T ‖ p_T), where q_T and p_T are the teacher's and the student's softmax of
//    logits / T over the candidates (Hinton et al. 2015). Its gradient with respect to the student's logits is
//    T · (p_T − q_T), so the T² keeps the size of the step about the same for every T.
// The two students are compared with KL(teacher ‖ student) at temperature 1, inside the candidates (natural log).
//
// The teacher's weights are only read: it is a fresh model instance with nothing switched off or steered, and the
// students are plain arrays of K numbers. Learning uses no random numbers, so the same inputs always give the same
// numbers; only the word student B adds to the sentence is drawn (see drawOf).
// A student only copies the distribution of this one input: it says nothing about other sentences (level 2).

import { mulberry32, softmaxInPlace, topIndices } from './model'
import { createModel } from './session'
import { drive, type Control } from './compare'
import { decode, decodeToken, stopIds } from './tokenizer'
import type { Weights } from './weights'

export const DISTILL_K = { min: 2, max: 20, def: 5 }
export const DISTILL_T = { min: 0.1, max: 10, def: 1 }
export const DISTILL_LR = { min: 0.001, max: 10, def: 1 }
export const DISTILL_INIT = { min: -10, max: 10, def: 0 }
/** updates a student can make before it stops (the history keeps one row per update) */
export const DISTILL_MAX_STEPS = 10000

export interface DistillSettings {
  /** number of candidates (the teacher's K most likely tokens) */
  k: number
  /** distillation temperature T (student B's loss only; never used to generate text) */
  temperature: number
  /** learning rate of the gradient descent (both students) */
  lr: number
  /** starting logit of every candidate (both students) */
  init: number
}

/** The teacher's reading of one prompt: its logits for the whole vocabulary after the last token. */
export interface Teacher {
  prompt: number[]
  logits: Float32Array
  ms: number
}

/** The candidates and the teacher's numbers on them. */
export interface Candidates {
  /** token ids, most likely first (ids[0] is the teacher's top-1 over the whole vocabulary) */
  ids: number[]
  /** the teacher's logits of the candidates */
  logits: number[]
  /** probability over the whole vocabulary (temperature 1) */
  pFull: number[]
  /** what the candidates add up to over the whole vocabulary, and the rest (tokens outside the candidates) */
  inside: number
  outside: number
  /** probability inside the candidates (pFull / inside: adds up to 1); what student B learns at T = 1 */
  q: number[]
}

export interface HistoryRow {
  step: number
  /** each student's own training loss (A: cross-entropy with the top-1; B: T² · KL at T) */
  lossA: number
  lossB: number
  /** KL(teacher ‖ student) at temperature 1, inside the candidates: the common yardstick */
  klA: number
  klB: number
}

export interface DistillState {
  teacher: Teacher
  settings: DistillSettings
  cand: Candidates
  /** the teacher's distribution at the distillation temperature (B's target) */
  qT: number[]
  /** the students' logits now */
  a: number[]
  b: number[]
  step: number
  /** one row per update, from step 0 */
  history: HistoryRow[]
}

/** Softmax of z / T (T > 0). */
export function softmaxT(z: number[], t = 1): number[] {
  let m = -Infinity
  for (const v of z) if (v / t > m) m = v / t
  const e = z.map(v => Math.exp(v / t - m))
  const s = e.reduce((x, y) => x + y, 0)
  return e.map(v => v / s)
}

/** KL(q ‖ p) in nats; terms with q = 0 add nothing. */
export function klDiv(q: number[], p: number[]): number {
  let s = 0
  for (let i = 0; i < q.length; i++) if (q[i] > 0) s += q[i] * Math.log(q[i] / Math.max(p[i], 1e-300))
  return Math.max(0, s)
}

/** The K most likely tokens of the teacher's logits and its probabilities on them. */
export function candidates(logits: Float32Array, k: number): Candidates {
  const kk = Math.max(1, Math.min(k, logits.length))
  const ids = topIndices(logits, kk)
  const p = Float32Array.from(logits)
  softmaxInPlace(p)
  return fromNumbers(ids, ids.map(i => logits[i]), ids.map(i => p[i]))
}

/** Candidates from given numbers (also used by the tests: the probabilities need not add up to 1). */
export function fromNumbers(ids: number[], logits: number[], pFull: number[]): Candidates {
  const inside = pFull.reduce((a, b) => a + b, 0)
  return { ids, logits, pFull, inside, outside: Math.max(0, 1 - inside), q: pFull.map(x => x / inside) }
}

/**
 * The teacher's distribution inside the candidates at temperature T: softmax of its logits / T over the candidates.
 * At T = 1 it is q (the probabilities over the whole vocabulary, renormalised inside the candidates).
 */
export function teacherAt(c: Candidates, t: number): number[] {
  if (t === 1) return c.q.slice()
  // from the probabilities, so candidates made from numbers (tests) work too: log q differs from the logits by a constant
  return softmaxT(c.q.map(x => Math.log(Math.max(x, 1e-300))), t)
}

/** Student A: cross-entropy with the teacher's top-1 (candidate 0) at temperature 1, and its gradient p − onehot. */
export function lossA(z: number[]): { loss: number; grad: number[] } {
  const p = softmaxT(z, 1)
  return { loss: -Math.log(Math.max(p[0], 1e-300)), grad: p.map((v, i) => v - (i === 0 ? 1 : 0)) }
}

/** Student B: T² · KL(q_T ‖ p_T), and its gradient T · (p_T − q_T). */
export function lossB(z: number[], qT: number[], t: number): { loss: number; grad: number[] } {
  const p = softmaxT(z, t)
  return { loss: t * t * klDiv(qT, p), grad: p.map((v, i) => t * (v - qT[i])) }
}

function row(s: DistillState): HistoryRow {
  const t = s.settings.temperature
  return {
    step: s.step,
    lossA: lossA(s.a).loss,
    lossB: lossB(s.b, s.qT, t).loss,
    klA: klDiv(s.cand.q, softmaxT(s.a, 1)),
    klB: klDiv(s.cand.q, softmaxT(s.b, 1)),
  }
}

/** Both students at the start (step 0), from the teacher's reading and the settings. */
export function startDistill(teacher: Teacher, settings: DistillSettings, cand = candidates(teacher.logits, settings.k)): DistillState {
  const k = cand.ids.length
  const s: DistillState = {
    teacher, settings, cand, qT: teacherAt(cand, settings.temperature),
    a: new Array<number>(k).fill(settings.init), b: new Array<number>(k).fill(settings.init), step: 0, history: [],
  }
  s.history.push(row(s))
  return s
}

/** `n` more updates of both students (stops at DISTILL_MAX_STEPS). Changes the state in place and returns it. */
export function stepDistill(s: DistillState, n: number): DistillState {
  const { lr, temperature } = s.settings
  const todo = Math.max(0, Math.min(n, DISTILL_MAX_STEPS - s.step))
  for (let i = 0; i < todo; i++) {
    const ga = lossA(s.a).grad
    const gb = lossB(s.b, s.qT, temperature).grad
    s.a = s.a.map((v, j) => v - lr * ga[j])
    s.b = s.b.map((v, j) => v - lr * gb[j])
    s.step++
    s.history.push(row(s))
  }
  return s
}

// ---------- a sentence, one distilled word at a time ----------
//
// "Next word" adds a token to the prompt, student A's top one or one drawn by student B's probabilities, and reads
// the teacher again. The tokens are kept as ids: cutting
// the longer text into tokens again could give other tokens. Every word has students of its own (new vectors).

export type Student = 'a' | 'b'

export interface TakenWord {
  id: number
  who: Student
  /** the student's probability of the word (inside the candidates) and the word's place among the candidates (0 = the teacher's top-1) */
  p: number
  rank: number
  /** the model's own end mark: it finishes the text and is not added to the prompt */
  stop: boolean
  /** the teacher and the students as they were when the word was taken (for "one word back" and the CSV) */
  state: DistillState
}

export interface Sentence {
  /** the prompt's tokens and text before the first added word */
  base: number[]
  baseText: string
  /** chat format: the words go into the answer, after the prompt; otherwise into the prompt's text */
  chat: boolean
  words: TakenWord[]
}

/** The candidate a student finds most likely; null while the first place is shared (before the first update). */
export function topOf(z: number[]): number | null {
  let k = 0
  for (let i = 1; i < z.length; i++) if (z[i] > z[k]) k = i
  return z.some((v, i) => i !== k && v === z[k]) ? null : k
}

/** A candidate drawn by the student's probabilities; r is a random number from 0 up to (not including) 1. */
export function drawOf(z: number[], r: number): number {
  const p = softmaxT(z, 1)
  let sum = 0
  for (let i = 0; i < p.length; i++) { sum += p[i]; if (r < sum) return i }
  return p.length - 1
}

/** The word a student adds: A its top word, B a word drawn by its probabilities. Null before the first update. */
export function wordOf(s: DistillState, who: Student, r = 0): TakenWord | null {
  const k = s.step === 0 ? null : who === 'a' ? topOf(s.a) : drawOf(s.b, r)
  if (k === null) return null
  const id = s.cand.ids[k]
  return { id, who, p: softmaxT(s[who], 1)[k], rank: k, stop: stopIds().includes(id), state: s }
}

/** Ids of the added words, without the end mark. */
export const addedIds = (w: TakenWord[]) => w.filter(x => !x.stop).map(x => x.id)
/** The tokens the teacher reads: the prompt and the added words. */
export const sentenceIds = (s: Sentence) => [...s.base, ...addedIds(s.words)]
/** What the prompt box holds: with the chat format the prompt stays as it was. */
export const sentenceText = (s: Sentence) => (s.chat ? s.baseText : s.baseText + decode(addedIds(s.words)))

/** How the sentence stands: the model's end mark, a full stop or line break in the last word, or still going. */
export function sentenceEnd(s: Sentence): 'stop' | 'mark' | null {
  const last = s.words[s.words.length - 1]
  if (!last) return null
  if (last.stop) return 'stop'
  return /[.!?。！？]["'”’)\]»]*\s*$|\n/.test(decodeToken(last.id)) ? 'mark' : null
}

/** Read the teacher: one pass of the prompt through a fresh, unmodified model instance. */
export async function readTeacher(weights: Weights, prompt: number[], ctl: Control): Promise<Teacher> {
  const t0 = performance.now()
  if (!prompt.length) throw new Error('The prompt is empty')
  if (prompt.length > weights.config.nCtx) throw new Error('Context limit reached')
  ctl.onProgress?.('Reading the teacher’s prediction', 0, 1)
  const m = createModel(weights)
  await drive(m.forward(prompt, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)
  return { prompt: prompt.slice(), logits: Float32Array.from(m.lastLogits!), ms: performance.now() - t0 }
}

/** Keep settings in range (a saved or typed value can be anything). */
export function cleanDistill(s: Partial<DistillSettings>): DistillSettings {
  const n = (v: unknown, d: number) => (typeof v === 'number' && Number.isFinite(v) ? v : d)
  const clamp = (v: number, r: { min: number; max: number }) => Math.min(r.max, Math.max(r.min, v))
  return {
    k: Math.round(clamp(n(s.k, DISTILL_K.def), DISTILL_K)),
    temperature: clamp(n(s.temperature, DISTILL_T.def), DISTILL_T),
    lr: clamp(n(s.lr, DISTILL_LR.def), DISTILL_LR),
    init: clamp(n(s.init, DISTILL_INIT.def), DISTILL_INIT),
  }
}
