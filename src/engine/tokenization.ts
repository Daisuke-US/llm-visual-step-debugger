// Tokenization study (Experiment page): how the same meaning written in different ways is cut into tokens, and how
// that changes the model's next token. Also: feeding a text cut in an unusual way (one token per character or byte,
// or cut where the user puts | marks) to see whether the model still understands it.
//
// Every run is one forward pass of the text as it is (no chat template), read at the last position, temperature 1.

import { mulberry32, softmaxInPlace, topIndices } from './model'
import { createModel } from './session'
import { byteToken, encode, tokenBytes } from './tokenizer'
import type { Weights } from './weights'
import { drive, type Control } from './compare'

export interface Ranked { id: number; p: number }

export interface NextToken {
  /** the five most likely next tokens */
  top: Ranked[]
  /** probability of the answer (null when no answer was given) */
  pAnswer: number | null
  /** the full distribution (temperature 1), kept for comparisons */
  probs: Float32Array
}

export interface VariantRow extends NextToken {
  text: string
  ids: number[]
  /** the answer token for this line (a word gets a leading space unless the line ends in one) */
  answer: number | null
}

export interface VariantsResult {
  lines: string[]
  answerText: string
  rows: VariantRow[]
  ms: number
}

export type SplitMode = 'char' | 'byte' | 'mine'

export interface SplitSettings {
  /** the text; in 'mine' mode | marks where to cut */
  text: string
  mode: SplitMode
  /** char / byte mode: only this part of the text is cut up (empty = the whole text) */
  part: string
  answerText: string
}

export interface SplitResult {
  settings: SplitSettings
  /** the usual tokens of the text (with the | marks taken out) */
  usual: number[]
  /** the unusual tokens, and for each one whether it came from the part that was cut up */
  unusual: number[]
  cut: boolean[]
  answer: number | null
  a: NextToken
  b: NextToken
  /** KL(usual ‖ unusual) of the next-token distributions, in nats */
  kl: number
  ms: number
}

/** The answer token after `text`: a word typed without a leading space gets one, unless the text ends in whitespace. */
export function answerAfter(answer: string, text: string): number | null {
  if (answer.trim() === '') return null
  const space = !/^\s/.test(answer) && text !== '' && !/\s$/.test(text)
  return encode(space ? ' ' + answer : answer)[0] ?? null
}

async function next(weights: Weights, ids: number[], answer: number | null, ctl: Control): Promise<NextToken> {
  const m = createModel(weights)
  await drive(m.forward(ids, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)
  const probs = Float32Array.from(m.lastLogits!)
  softmaxInPlace(probs)
  return { top: topIndices(probs, 5).map(id => ({ id, p: probs[id] })), pAnswer: answer === null ? null : probs[answer], probs }
}

/** Lines that are run: trimmed of the line break only (spaces matter), empty lines dropped. */
export function variantLines(text: string): string[] {
  return text.split('\n').map(s => s.replace(/\r$/, '')).filter(s => s.trim() !== '')
}

/** One run per line. `onRow` sees the table grow. */
export async function runVariants(weights: Weights, lines: string[], answerText: string, ctl: Control, onRow?: (r: VariantsResult) => void): Promise<VariantsResult> {
  const t0 = performance.now()
  const r: VariantsResult = { lines, answerText, rows: [], ms: 0 }
  for (let i = 0; i < lines.length; i++) {
    ctl.onProgress?.('Running the lines', i, lines.length)
    const ids = encode(lines[i]).slice(0, weights.config.nCtx)
    if (!ids.length) continue
    const answer = answerAfter(answerText, lines[i])
    r.rows.push({ text: lines[i], ids, answer, ...await next(weights, ids, answer, ctl) })
    r.ms = performance.now() - t0
    onRow?.(r)
  }
  r.ms = performance.now() - t0
  return r
}

/** One token per byte of `s` (bytes the tokenizer has no single token for are encoded as usual). */
function byteTokens(s: string): number[] {
  const out: number[] = []
  for (const b of new TextEncoder().encode(s)) {
    const id = byteToken(b)
    if (id !== undefined) out.push(id)
    else out.push(...encode(String.fromCharCode(b)))
  }
  return out
}

/** One token per character where possible (a character that is several bytes may still need several tokens). */
function charTokens(s: string): number[] {
  return Array.from(s).flatMap(ch => encode(ch))
}

/**
 * The text cut the unusual way, and which tokens came from the cut part. In 'mine' mode each piece between | marks
 * is encoded on its own; otherwise the first occurrence of `part` (or the whole text) is cut into characters or bytes
 * and the rest is encoded as usual.
 */
export function unusualTokens(s: SplitSettings): { usual: number[]; ids: number[]; cut: boolean[] } {
  if (s.mode === 'mine') {
    const pieces = s.text.split('|').filter(x => x !== '')
    const ids: number[] = [], cut: boolean[] = []
    for (const piece of pieces) for (const id of encode(piece)) { ids.push(id); cut.push(pieces.length > 1) }
    return { usual: encode(s.text.replace(/\|/g, '')), ids, cut }
  }
  const usual = encode(s.text)
  const at = s.part ? s.text.indexOf(s.part) : 0
  const len = s.part && at >= 0 ? s.part.length : s.text.length
  const start = at >= 0 ? at : 0
  const before = s.text.slice(0, start), mid = s.text.slice(start, start + len), after = s.text.slice(start + len)
  const midIds = s.mode === 'byte' ? byteTokens(mid) : charTokens(mid)
  const a = before ? encode(before) : [], c = after ? encode(after) : []
  return { usual, ids: [...a, ...midIds, ...c], cut: [...a.map(() => false), ...midIds.map(() => true), ...c.map(() => false)] }
}

function klOf(p: Float32Array, q: Float32Array): number {
  let s = 0
  for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12))
  return Math.max(0, s)
}

/** The usual and the unusual tokens of the same text, one run each. */
export async function runSplit(weights: Weights, s: SplitSettings, ctl: Control): Promise<SplitResult> {
  const t0 = performance.now()
  const { usual, ids, cut } = unusualTokens(s)
  if (!usual.length || !ids.length) throw new Error('The prompt is empty')
  const n = weights.config.nCtx
  if (usual.length > n || ids.length > n) throw new Error('Context limit reached')
  const answer = answerAfter(s.answerText, s.text.replace(/\|/g, ''))
  ctl.onProgress?.('Running the usual tokens', 0, 1)
  const a = await next(weights, usual, answer, ctl)
  ctl.onProgress?.('Running the unusual tokens', 0, 1)
  const b = await next(weights, ids, answer, ctl)
  return { settings: s, usual, unusual: ids, cut, answer, a, b, kl: klOf(a.probs, b.probs), ms: performance.now() - t0 }
}

/** One cell of the byte view: a byte, the character it belongs to, and the token it belongs to. */
export interface ByteCell {
  byte: number
  /** index of the character (in `chars`) and of the token (in the token list) */
  char: number
  token: number
}

export interface ByteMap {
  cells: ByteCell[]
  /** the characters, each with its first byte and byte count */
  chars: { text: string; start: number; len: number }[]
  /** the tokens, each with its first byte and byte count, and whether it holds only part of a character */
  tokens: { id: number; start: number; len: number; partial: boolean }[]
}

/** Length of a UTF-8 sequence from its first byte (1 for a stray continuation byte). */
function seqLen(b: number) { return b >= 0xf0 ? 4 : b >= 0xe0 ? 3 : b >= 0xc0 ? 2 : 1 }

/** How the bytes of `ids` group into characters and into tokens. */
export function byteMap(ids: number[]): ByteMap {
  const bytes: number[] = []
  const tokens: ByteMap['tokens'] = []
  for (const id of ids) {
    const b = tokenBytes(id)
    tokens.push({ id, start: bytes.length, len: b.length, partial: false })
    bytes.push(...b)
  }
  const chars: ByteMap['chars'] = []
  for (let i = 0; i < bytes.length;) {
    const n = Math.min(seqLen(bytes[i]), bytes.length - i)
    chars.push({ text: new TextDecoder().decode(Uint8Array.from(bytes.slice(i, i + n))), start: i, len: n })
    i += n
  }
  const cells: ByteCell[] = bytes.map(byte => ({ byte, char: 0, token: 0 }))
  chars.forEach((c, ci) => { for (let k = 0; k < c.len; k++) cells[c.start + k].char = ci })
  tokens.forEach((t, ti) => {
    for (let k = 0; k < t.len; k++) cells[t.start + k].token = ti
    // a token holds part of a character when its first or last byte is in a character that crosses its edge
    if (t.len) {
      const first = chars[cells[t.start].char], last = chars[cells[t.start + t.len - 1].char]
      t.partial = first.start < t.start || last.start + last.len > t.start + t.len
    }
  })
  return { cells, chars, tokens }
}
