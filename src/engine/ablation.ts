// Ablation ("switching parts off", or scaling them): which attention heads, whole attention layers and MLPs of a run
// are multiplied by a factor. A factor of 0 switches the part off, 1 leaves it as it is (and is never stored), 0.5
// weakens it, 2 strengthens it, and a negative factor turns its direction around.
//
// - head (l, h): the head's slice of the weighted sum of values (head-dim columns of `attn`) is multiplied before the
//   output projection.
// - attention of block l: the output projection's result (bias included, GPT-2) is multiplied, so with 0 the block
//   adds nothing to the residual stream from attention.
// - MLP of block l: the MLP down projection's result (bias included, GPT-2) is multiplied.
//
// The residual connections stay, so the model runs as if only that part were missing or changed. An ablation is fixed
// for a whole run: rows computed for earlier tokens are reused from the cache and were computed with the same factors.
// Ablation objects are immutable: every change returns a new one, so React sees the change.

/** Words used by summary(), so the UI can show it in its own language. */
export interface SummaryWords { head: string; heads: string; attnOf: (n: number) => string; mlpOf: (n: number) => string; nothing: string; off: string }

const EN_WORDS: SummaryWords = {
  head: 'head', heads: 'heads',
  attnOf: n => `attention of ${n === 1 ? 'block' : 'blocks'}`,
  mlpOf: n => `MLP of ${n === 1 ? 'block' : 'blocks'}`,
  nothing: 'nothing', off: 'off',
}

/** Saved form. A part switched off (factor 0) is written as before ([l, h] or l); another factor is appended ([l, h, s] or [l, s]). */
export interface AblationJSON {
  heads: ([number, number] | [number, number, number])[]
  attn: (number | [number, number])[]
  mlp: (number | [number, number])[]
}

/** Factors the UI lets the user pick. */
export const SCALE_MIN = -5
export const SCALE_MAX = 5

/** Clamp a factor to the allowed range and round it to 3 decimals; NaN becomes 0 (switched off). */
export function cleanScale(s: number): number {
  if (!Number.isFinite(s)) return 0
  return Math.round(Math.min(SCALE_MAX, Math.max(SCALE_MIN, s)) * 1000) / 1000
}

/** "×0.5", "×2", "×−1" (a real minus sign). */
export function scaleText(s: number): string {
  return '×' + String(s).replace('-', '−')
}

const hk = (l: number, h: number) => `${l}:${h}`
type M<K> = ReadonlyMap<K, number>

function withEntry<K>(m: M<K>, k: K, s: number | null): Map<K, number> {
  const n = new Map(m)
  if (s === null || s === 1) n.delete(k); else n.set(k, cleanScale(s))
  return n
}

export class Ablation {
  private constructor(
    private readonly headMap: M<string>,
    private readonly attnMap: M<number>,
    private readonly mlpMap: M<number>,
  ) {}

  static readonly none = new Ablation(new Map(), new Map(), new Map())

  static of(o: Partial<AblationJSON>): Ablation {
    const heads = new Map<string, number>(), attn = new Map<number, number>(), mlp = new Map<number, number>()
    for (const [l, h, s] of o.heads ?? []) if (s !== 1) heads.set(hk(l, h), cleanScale(s ?? 0))
    for (const e of o.attn ?? []) { const [l, s] = Array.isArray(e) ? e : [e, 0]; if (s !== 1) attn.set(l, cleanScale(s)) }
    for (const e of o.mlp ?? []) { const [l, s] = Array.isArray(e) ? e : [e, 0]; if (s !== 1) mlp.set(l, cleanScale(s)) }
    return new Ablation(heads, attn, mlp)
  }

  /** Parse a saved ablation, dropping anything outside a model with nLayer blocks and nHead heads. */
  static parse(json: unknown, nLayer: number, nHead: number): Ablation {
    if (!json || typeof json !== 'object') return Ablation.none
    const o = json as Partial<AblationJSON>
    const okL = (l: unknown): l is number => Number.isInteger(l) && (l as number) >= 0 && (l as number) < nLayer
    const okS = (s: unknown) => s === undefined || (typeof s === 'number' && Number.isFinite(s))
    const heads = Array.isArray(o.heads)
      ? o.heads.filter((p): p is [number, number, number] => Array.isArray(p) && okL(p[0]) && Number.isInteger(p[1]) && p[1] >= 0 && p[1] < nHead && okS(p[2]))
      : []
    const part = (a: unknown) => Array.isArray(a)
      ? a.filter((e): e is number | [number, number] => okL(e) || (Array.isArray(e) && okL(e[0]) && okS(e[1]) && e[1] !== undefined))
      : []
    return Ablation.of({ heads, attn: part(o.attn), mlp: part(o.mlp) })
  }

  /** Factor of head h of block l (1 = unchanged). */
  headScale(l: number, h: number) { return this.headMap.get(hk(l, h)) ?? 1 }
  /** Factor of the whole attention output of block l (1 = unchanged). */
  attnScale(l: number) { return this.attnMap.get(l) ?? 1 }
  /** Factor of the MLP output of block l (1 = unchanged). */
  mlpScale(l: number) { return this.mlpMap.get(l) ?? 1 }

  /** Is head h of block l changed (switched off or scaled)? */
  head(l: number, h: number) { return this.headMap.has(hk(l, h)) }
  /** Is head h of block l switched off (factor 0)? */
  headOff(l: number, h: number) { return this.headMap.get(hk(l, h)) === 0 }
  /** Is the whole attention output of block l changed? */
  attn(l: number) { return this.attnMap.has(l) }
  /** Is the MLP of block l changed? */
  mlp(l: number) { return this.mlpMap.has(l) }
  /** Heads changed in block l, ascending. */
  headsIn(l: number): number[] {
    const out: number[] = []
    for (const k of this.headMap.keys()) { const [a, b] = k.split(':').map(Number); if (a === l) out.push(b) }
    return out.sort((a, b) => a - b)
  }
  /** Heads switched off (factor 0) in block l, ascending: their output is not used at all. */
  offHeadsIn(l: number): number[] { return this.headsIn(l).filter(h => this.headOff(l, h)) }
  /** Number of parts changed in block l (heads + attention + MLP). */
  countIn(l: number) { return this.headsIn(l).length + (this.attn(l) ? 1 : 0) + (this.mlp(l) ? 1 : 0) }

  get empty() { return this.headMap.size === 0 && this.attnMap.size === 0 && this.mlpMap.size === 0 }
  /** Every changed part is switched off (factor 0), as before factors existed. */
  get onlyOff() { return [...this.headMap.values(), ...this.attnMap.values(), ...this.mlpMap.values()].every(s => s === 0) }
  get counts() { return { heads: this.headMap.size, attn: this.attnMap.size, mlp: this.mlpMap.size } }

  /** Set head (l, h) to factor s, or back to unchanged if it already has s. */
  toggleHead(l: number, h: number, s = 0) { return this.setHeads([[l, h]], this.headScale(l, h) === cleanScale(s) ? null : s) }
  /** Set the attention output of block l to factor s, or back to unchanged if it already has s. */
  toggleAttn(l: number, s = 0) { return new Ablation(this.headMap, withEntry(this.attnMap, l, this.attnScale(l) === cleanScale(s) ? null : s), this.mlpMap) }
  /** Set the MLP of block l to factor s, or back to unchanged if it already has s. */
  toggleMlp(l: number, s = 0) { return new Ablation(this.headMap, this.attnMap, withEntry(this.mlpMap, l, this.mlpScale(l) === cleanScale(s) ? null : s)) }
  /** Set a group of heads together: to factor s, or back to unchanged with null (true / false = off / on, as before). */
  setHeads(list: [number, number][], s: number | boolean | null) {
    const v = s === true ? 0 : s === false ? null : s
    let m: M<string> = this.headMap
    for (const [l, h] of list) m = withEntry(m, hk(l, h), v)
    return new Ablation(m, this.attnMap, this.mlpMap)
  }

  toJSON(): AblationJSON {
    const heads = [...this.headMap].map(([k, s]) => { const [l, h] = k.split(':').map(Number); return (s === 0 ? [l, h] : [l, h, s]) as [number, number] | [number, number, number] })
      .sort((a, b) => a[0] - b[0] || a[1] - b[1])
    const part = (m: M<number>) => [...m].sort((a, b) => a[0] - b[0]).map(([l, s]) => (s === 0 ? l : [l, s] as [number, number]))
    return { heads, attn: part(this.attnMap), mlp: part(this.mlpMap) }
  }

  equals(o: Ablation) { return JSON.stringify(this.toJSON()) === JSON.stringify(o.toJSON()) }

  /** Short text such as "heads 9.6 off, 9.9 ×0.5 · MLP of block 5 ×2"; parts switched off are marked "off" unless all are. Long lists are cut after `max` items per kind; pass Infinity for the full list (tooltips). */
  summary(max = 6, w: SummaryWords = EN_WORDS): string {
    const list = (a: string[]) => a.length > max ? `${a.slice(0, max).join(', ')} … (${a.length})` : a.join(', ')
    // When everything listed is switched off the caller's label already says so; otherwise mark factor 0 explicitly.
    const zero = this.onlyOff ? '' : ' ' + w.off
    const f = (s: number) => (s === 0 ? zero : ' ' + scaleText(s))
    const heads = [...this.headMap].map(([k, s]) => { const [l, h] = k.split(':').map(Number); return { l, h, s } }).sort((a, b) => a.l - b.l || a.h - b.h)
    const part = (m: M<number>) => [...m].sort((a, b) => a[0] - b[0]).map(([l, s]) => `${l}${f(s)}`)
    const parts: string[] = []
    if (heads.length) parts.push(`${heads.length === 1 ? w.head : w.heads} ${list(heads.map(x => `${x.l}.${x.h}${f(x.s)}`))}`)
    if (this.attnMap.size) parts.push(`${w.attnOf(this.attnMap.size)} ${list(part(this.attnMap))}`)
    if (this.mlpMap.size) parts.push(`${w.mlpOf(this.mlpMap.size)} ${list(part(this.mlpMap))}`)
    return parts.join(' · ') || w.nothing
  }
}
