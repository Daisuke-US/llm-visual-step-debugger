// Byte-level BPE tokenizer read from a Hugging Face tokenizer.json (used for SmolLM2).
// Supports the pieces SmolLM2 uses: no normalizer, a Sequence of Digits + ByteLevel pre-tokenizers,
// a BPE model with merges, and added (special) tokens such as <|endoftext|>.

interface TokenizerJson {
  added_tokens?: { id: number; content: string; special?: boolean }[]
  normalizer?: unknown
  pre_tokenizer?: PreTok | null
  model: { type: string; vocab: Record<string, number>; merges: (string | [string, string])[] }
}
interface PreTok { type: string; pretokenizers?: PreTok[]; individual_digits?: boolean; add_prefix_space?: boolean; use_regex?: boolean }

/** GPT-2's byte → printable character table (bytes that are not printable map to U+0100 and up). */
function bytesToUnicode(): string[] {
  const bs: number[] = []
  for (let i = 33; i <= 126; i++) bs.push(i)
  for (let i = 161; i <= 172; i++) bs.push(i)
  for (let i = 174; i <= 255; i++) bs.push(i)
  const cs = [...bs]
  let n = 0
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++ }
  const out: string[] = new Array(256)
  bs.forEach((b, i) => { out[b] = String.fromCharCode(cs[i]) })
  return out
}

const BYTE_REGEX = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

export class ByteBPE {
  readonly vocab: Map<string, number>
  readonly idToToken: string[]
  private ranks = new Map<string, number>()
  private byteEnc = bytesToUnicode()
  private byteDec = new Map<string, number>()
  private added: Map<string, number>
  private addedRe: RegExp | null
  private splitDigits: 'none' | 'individual' | 'contiguous' = 'none'
  private addPrefixSpace = false
  private cache = new Map<string, number[]>()

  constructor(json: TokenizerJson) {
    if (json.model.type !== 'BPE') throw new Error(`Unsupported tokenizer model ${json.model.type}`)
    this.vocab = new Map(Object.entries(json.model.vocab))
    this.idToToken = []
    for (const [t, id] of this.vocab) this.idToToken[id] = t
    json.model.merges.forEach((m, i) => {
      const [a, b] = typeof m === 'string' ? m.split(' ') : m
      this.ranks.set(a + ' ' + b, i)
    })
    this.byteEnc.forEach((c, b) => this.byteDec.set(c, b))
    this.added = new Map((json.added_tokens ?? []).map(t => [t.content, t.id]))
    for (const [c, id] of this.added) this.idToToken[id] = c
    this.addedRe = this.added.size ? new RegExp(`(${[...this.added.keys()].sort((a, b) => b.length - a.length).map(escapeRe).join('|')})`) : null
    const pre = json.pre_tokenizer
    const list = pre ? (pre.type === 'Sequence' ? pre.pretokenizers ?? [] : [pre]) : []
    for (const p of list) {
      if (p.type === 'Digits') this.splitDigits = p.individual_digits ? 'individual' : 'contiguous'
      else if (p.type === 'ByteLevel') this.addPrefixSpace = !!p.add_prefix_space
      else throw new Error(`Unsupported pre-tokenizer ${p.type}`)
    }
  }

  get size() { return this.idToToken.length }

  tokenId(text: string): number | undefined { return this.added.get(text) ?? this.vocab.get(text) }

  /** True for added (special) tokens such as <|im_start|>. */
  isAdded(id: number): boolean { const t = this.idToToken[id]; return t !== undefined && this.added.get(t) === id }

  private bpe(word: string): number[] {
    const hit = this.cache.get(word)
    if (hit) return hit
    let parts = [...word]
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1])
        if (r !== undefined && r < bestRank) { bestRank = r; best = i }
      }
      if (best < 0) break
      const a = parts[best], b = parts[best + 1]
      const next: string[] = []
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { next.push(a + b); i++ }
        else next.push(parts[i])
      }
      parts = next
    }
    const ids = parts.map(p => {
      const id = this.vocab.get(p)
      if (id === undefined) throw new Error(`Token ${JSON.stringify(p)} is not in the vocabulary`)
      return id
    })
    if (this.cache.size < 50000) this.cache.set(word, ids)
    return ids
  }

  /** Splits text the way the pre-tokenizers do: digits first (if configured), then the byte-level regex. */
  private pieces(text: string): string[] {
    let chunks = [text]
    if (this.splitDigits !== 'none') {
      const re = this.splitDigits === 'individual' ? /(\p{N})/u : /(\p{N}+)/u
      chunks = text.split(re).filter(s => s.length > 0)
    }
    const out: string[] = []
    for (const c of chunks) for (const m of c.matchAll(BYTE_REGEX)) out.push(m[0])
    return out
  }

  encode(text: string): number[] {
    const ids: number[] = []
    const segs = this.addedRe ? text.split(this.addedRe) : [text]
    let first = true
    for (const seg of segs) {
      if (!seg) continue
      const special = this.added.get(seg)
      if (special !== undefined) { ids.push(special); first = false; continue }
      const s = this.addPrefixSpace && first && !seg.startsWith(' ') ? ' ' + seg : seg
      first = false
      for (const piece of this.pieces(s)) {
        const bytes = new TextEncoder().encode(piece)
        let mapped = ''
        for (const b of bytes) mapped += this.byteEnc[b]
        ids.push(...this.bpe(mapped))
      }
    }
    return ids
  }

  /** The bytes of one token (added tokens: their text in UTF-8). */
  tokenBytes(id: number): Uint8Array {
    const t = this.idToToken[id]
    if (t === undefined) return new Uint8Array(0)
    if (this.added.get(t) === id) return new TextEncoder().encode(t)
    const out: number[] = []
    for (const ch of t) { const b = this.byteDec.get(ch); if (b !== undefined) out.push(b) }
    return Uint8Array.from(out)
  }

  /** The token of exactly one byte (byte-level BPE has one for each of the 256 bytes). */
  byteToken(b: number): number | undefined {
    return this.vocab.get(this.byteEnc[b])
  }

  decode(ids: number[]): string {
    const bytes: number[] = []
    let out = ''
    const flush = () => { if (bytes.length) { out += new TextDecoder().decode(new Uint8Array(bytes)); bytes.length = 0 } }
    for (const id of ids) {
      const t = this.idToToken[id]
      if (t === undefined) continue
      if (this.added.has(t)) { flush(); out += t; continue }
      for (const ch of t) {
        const b = this.byteDec.get(ch)
        if (b !== undefined) bytes.push(b)
      }
    }
    flush()
    return out
  }
}
