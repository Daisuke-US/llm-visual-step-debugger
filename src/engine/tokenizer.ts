// Tokenizers. The active one follows the loaded model:
//  - GPT-2: byte-level BPE (50,257 tokens), from js-tiktoken's bundled "gpt2" ranks.
//  - SmolLM2: byte-level BPE (49,152 tokens) read from the model's tokenizer.json (see bpe.ts).
import { Tiktoken } from 'js-tiktoken/lite'
import gpt2 from 'js-tiktoken/ranks/gpt2'
import { ByteBPE } from './bpe'

export interface Tokenizer {
  name: string
  encode(text: string): number[]
  decode(ids: number[]): string
  /** end-of-text token: used for an empty prompt */
  eot: number
  /** tokens that end generation (for chat models <|im_end|> comes first) */
  stopIds: number[]
  /** special (added) tokens such as <|im_start|>, drawn differently in token views */
  isSpecial(id: number): boolean
  /** the bytes a token stands for (a byte-level token can hold part of a character) */
  bytes(id: number): Uint8Array
  /** the token that stands for exactly this one byte (byte-level BPE has one for every byte) */
  byteToken(b: number): number | undefined
}

const enc = new Tiktoken(gpt2)
/** js-tiktoken keeps each token's bytes in textMap (not part of its typed API, so read with a fallback) */
const gpt2Bytes = (enc as unknown as { textMap?: Map<number, Uint8Array> }).textMap
let gpt2ByteTokens: Map<number, number> | null = null
export const GPT2_TOKENIZER: Tokenizer = {
  name: 'gpt2',
  encode: text => enc.encode(text, 'all'),
  decode: ids => enc.decode(ids),
  eot: 50256,
  stopIds: [50256],
  isSpecial: id => id === 50256,
  bytes: id => gpt2Bytes?.get(id) ?? new TextEncoder().encode(enc.decode([id])),
  byteToken: b => {
    if (!gpt2ByteTokens) {
      gpt2ByteTokens = new Map()
      if (gpt2Bytes) for (const [id, v] of gpt2Bytes) if (v.length === 1) gpt2ByteTokens.set(v[0], id)
    }
    return gpt2ByteTokens.get(b)
  },
}

/** Builds a tokenizer from a Hugging Face tokenizer.json. `stopTokens` end generation (default: <|endoftext|>). */
export function tokenizerFromJson(name: string, json: string, stopTokens: string[] = ['<|endoftext|>']): Tokenizer {
  const bpe = new ByteBPE(JSON.parse(json))
  const eot = bpe.tokenId('<|endoftext|>') ?? 0
  const stopIds = stopTokens.map(t => bpe.tokenId(t)).filter((id): id is number => id !== undefined)
  return {
    name, encode: t => bpe.encode(t), decode: ids => bpe.decode(ids), eot,
    stopIds: stopIds.length ? stopIds : [eot],
    isSpecial: id => bpe.isAdded(id),
    bytes: id => bpe.tokenBytes(id),
    byteToken: b => bpe.byteToken(b),
  }
}

let active: Tokenizer = GPT2_TOKENIZER
const cache = new Map<number, string>()

/** Switches the tokenizer used by encode/decode/showToken (called when a model is loaded). */
export function setTokenizer(t: Tokenizer) {
  if (t === active) return
  active = t
  cache.clear()
}

export function activeTokenizer() { return active }

export function encode(text: string): number[] {
  return active.encode(text)
}

export function decodeToken(id: number): string {
  let s = cache.get(id)
  if (s === undefined) {
    s = active.decode([id])
    cache.set(id, s)
  }
  return s
}

export function decode(ids: number[]): string {
  return active.decode(ids)
}

/** Token text made visible: leading spaces as ␣, newlines as ↵ */
export function showToken(id: number): string {
  return visibleText(decodeToken(id)) || '∅'
}

/**
 * A token's text with its invisible characters made visible: space ␣, newline ↵, tab ⇥, carriage return ␍,
 * and any other whitespace or control character (no-break space, zero-width space, …) as ‹U+00A0›.
 */
export function visibleText(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍')
    .replace(/[\s\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028\u2029\u2060\ufeff]/gu, c => `‹U+${c.codePointAt(0)!.toString(16).toUpperCase().padStart(4, '0')}›`)
}

/** End-of-text token of the active tokenizer */
export function eot(): number {
  return active.eot
}

/** Tokens that end generation with the active tokenizer */
export function stopIds(): number[] {
  return active.stopIds
}

/** The bytes of a token (special tokens: their text in UTF-8) */
export function tokenBytes(id: number): Uint8Array {
  return active.bytes(id)
}

/** The token of one byte, if the active tokenizer has one */
export function byteToken(b: number): number | undefined {
  return active.byteToken(b)
}

/** True for special tokens (<|endoftext|>, <|im_start|>, <|im_end|>, …) of the active tokenizer */
export function isSpecial(id: number): boolean {
  return active.isSpecial(id)
}

/** GPT-2's end-of-text token */
export const EOT = 50256
