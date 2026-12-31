// Which ops of the model can have their formula edited in the Debugger, the names their expressions may use, the
// original formula written in that language, and ready-made variants (presets).
//
// The variable order of each spec is the order in which the forward passes (model.ts, llama.ts) fill the values:
// change both together.

import type { ArchId, OpKind } from './model'
import type { ModelConfig } from './weights'
import { parseFormula, type Compiled, type FormulaError } from './formula'

export interface EditPreset {
  /** key of the preset's name in the UI dictionaries (fx.presets) */
  id: string
  /** the expression; a slider preset writes each parameter as {name}, filled in with the slider's value */
  expr: string
  /** sliders of the preset (fillPreset writes their values into the expression) */
  params?: PresetParam[]
}

export interface PresetParam {
  /** name used as {name} in the expression and shown next to the slider */
  name: string
  min: number
  max: number
  step: number
  /** value when the preset is chosen */
  value: number
}

/** The expression of a preset with these slider values (each defaults to the parameter's starting value). */
export function fillPreset(p: EditPreset, values: Record<string, number> = {}): string {
  let e = p.expr
  for (const q of p.params ?? []) {
    const v = values[q.name] ?? q.value
    e = e.split(`{${q.name}}`).join(String(+v.toFixed(3)))
  }
  return e
}

export interface EditSpec {
  /** left-hand side shown before the expression, such as "g =" or "A = softmax(" */
  lhs: string
  /** shown after the expression (")" for softmax), or '' */
  rhs: string
  /** names the expression may use, in the order the forward pass fills them */
  vars: string[]
  /** the op's own formula written in the expression language */
  def: string
  presets: EditPreset[]
  /** the op is inside the blocks (the edit can cover one block or all of them) */
  inBlock: boolean
}

/**
 * Where an edit applies: one block, 'all' blocks, a list of blocks (sorted, at least two), or -1 for ops outside the
 * blocks.
 */
export type EditScope = number | 'all' | number[]

/** Ops whose formula is computed per attention head: an edit of them can be limited to some query heads. */
export const HEAD_OPS: readonly OpKind[] = ['scores', 'softmax']

/** An edit of one op's formula for a whole run. */
export interface FormulaEdit {
  kind: OpKind
  /** blocks the edit applies to (see EditScope) */
  layer: EditScope
  /** scores and softmax only: the query heads the edit applies to (sorted); missing = every head */
  heads?: number[]
  expr: string
  fn: Compiled
}

/** true when the edit's scope covers block `l` */
export function scopeHas(layer: EditScope, l: number): boolean {
  return layer === 'all' || (Array.isArray(layer) ? layer.includes(l) : layer === l)
}

/** The first block an edit applies to (0 for all blocks, -1 outside the blocks). */
export const firstBlock = (layer: EditScope): number => (layer === 'all' ? 0 : Array.isArray(layer) ? layer[0] : layer)

/** The blocks of a scope, 0-based (all blocks: 0 … nLayer − 1; outside the blocks: none). */
export const scopeBlocks = (layer: EditScope, nLayer: number): number[] =>
  layer === 'all' ? Array.from({ length: nLayer }, (_, l) => l) : Array.isArray(layer) ? [...layer] : layer >= 0 ? [layer] : []

/** true when two edits have the same scope (blocks and heads) */
export function sameScope(a: Pick<FormulaEdit, 'layer' | 'heads'>, b: Pick<FormulaEdit, 'layer' | 'heads'>): boolean {
  return JSON.stringify(a.layer) === JSON.stringify(b.layer) && JSON.stringify(a.heads ?? null) === JSON.stringify(b.heads ?? null)
}

/**
 * A list of block or head numbers typed by the user, such as "0-3, 7 9": numbers and ranges separated by commas or
 * spaces, each in 0 … max − 1. Sorted without repeats; null when something else is typed or nothing is left.
 */
export function parseIndexList(text: string, max: number): number[] | null {
  const out = new Set<number>()
  const parts = text.split(/[,\s]+/).filter(Boolean)
  if (!parts.length) return null
  for (const p of parts) {
    const m = /^(\d+)(?:[-–](\d+))?$/.exec(p)
    if (!m) return null
    const a = Number(m[1]), b = m[2] === undefined ? a : Number(m[2])
    if (a > b || b >= max) return null
    for (let i = a; i <= b; i++) out.add(i)
  }
  return [...out].sort((x, y) => x - y)
}

/** A list of blocks as a scope: one block stays a number, every block becomes 'all'. */
export function blocksScope(list: number[], nLayer: number): EditScope {
  if (list.length === 1) return list[0]
  if (list.length === nLayer) return 'all'
  return list
}

/** A typed list in short form: "0–3, 7". */
export function listText(list: readonly number[]): string {
  const out: string[] = []
  for (let i = 0; i < list.length; i++) {
    let j = i
    while (j + 1 < list.length && list[j + 1] === list[j] + 1) j++
    out.push(j > i + 1 ? `${list[i]}–${list[j]}` : j === i + 1 ? `${list[i]}, ${list[j]}` : `${list[i]}`)
    i = j
  }
  return out.join(', ')
}

/** The edit spec of an op, or null if its formula cannot be edited (attention output, probabilities, sampling). */
export function editSpec(kind: OpKind, arch: ArchId, cfg: Pick<ModelConfig, 'ropeTheta'>): EditSpec | null {
  const gpt2 = arch === 'gpt2'
  const block = (lhs: string, vars: string[], def: string, presets: EditPreset[], rhs = ''): EditSpec => ({ lhs, rhs, vars, def, presets, inBlock: true })
  const outside = (lhs: string, vars: string[], def: string, presets: EditPreset[]): EditSpec => ({ lhs, rhs: '', vars, def, presets, inBlock: false })
  // linear layer output y (bias b included in GPT-2)
  const linear = (lhs: string) => gpt2
    ? block(lhs, ['y', 'b'], 'y', [{ id: 'noBias', expr: 'y - b' }, { id: 'half', expr: '0.5 * y' }, { id: 'zero', expr: '0' }])
    : block(lhs, ['y'], 'y', [{ id: 'half', expr: '0.5 * y' }, { id: 'double', expr: '2 * y' }, { id: 'zero', expr: '0' }])
  const norm = (lhs: string, inBlock: boolean) => {
    const s = gpt2
      ? { vars: ['x', 'n', 'g', 'b'], def: 'n * g + b', presets: [{ id: 'noNorm', expr: 'x' }, { id: 'noAffine', expr: 'n' }] }
      : { vars: ['x', 'n', 'g'], def: 'n * g', presets: [{ id: 'noNorm', expr: 'x' }, { id: 'noGain', expr: 'n' }] }
    return inBlock ? block(lhs, s.vars, s.def, s.presets) : outside(lhs, s.vars, s.def, s.presets)
  }
  // α·x + β·F of a residual connection, with two sliders
  const mix = (f: string): EditPreset => ({
    id: 'mix', expr: `{α} * x + {β} * ${f}`,
    params: [{ name: 'α', min: 0, max: 2, step: 0.1, value: 1 }, { name: 'β', min: 0, max: 2, step: 0.1, value: 1.5 }],
  })
  switch (kind) {
    case 'embed':
      return gpt2 ? outside('x =', ['t', 'p'], 't + p', [{ id: 'noPos', expr: 't' }, { id: 'noTok', expr: 'p' }, { id: 'halfPos', expr: 't + 0.5 * p' },
        { id: 'posAlpha', expr: 't + {α} * p', params: [{ name: 'α', min: 0, max: 3, step: 0.1, value: 2 }] }]) : null
    case 'ln1': case 'ln2': return norm('h =', true)
    case 'qkv': return linear(gpt2 ? '[Q | K | V] =' : 'Q, K, V =')
    case 'rope': {
      const base = cfg.ropeTheta || 100000
      return block('θ =', ['p', 'i', 'd'], `p / ${base}^(2 * i / d)`, [
        { id: 'noRot', expr: '0' }, { id: 'base10k', expr: 'p / 10000^(2 * i / d)' }, { id: 'base1m', expr: 'p / 1000000^(2 * i / d)' },
        { id: 'posAlpha', expr: `{α} * p / ${base}^(2 * i / d)`, params: [{ name: 'α', min: 0, max: 2, step: 0.05, value: 0.5 }] },
      ])
    }
    case 'scores': return block('S =', ['s', 'd'], 's', [{ id: 'noScale', expr: 's * sqrt(d)' }, { id: 'divDk', expr: 's / sqrt(d)' },
      { id: 'divC', expr: 's * sqrt(d) / {c}', params: [{ name: 'c', min: 1, max: 64, step: 1, value: 16 }] }, { id: 'sharp', expr: '2 * s' }, { id: 'flat', expr: '0.5 * s' }])
    case 'softmax': return block('A = softmax(', ['s'], 's', [{ id: 'temp2', expr: 's / 2' }, { id: 'temp05', expr: 's * 2' }, { id: 'uniform', expr: '0' }, { id: 'hard', expr: 's * 100' }], ')')
    case 'attn_proj': return linear('a =')
    case 'resid1': return block('x =', ['x', 'a'], 'x + a', [{ id: 'halfAttn', expr: 'x + 0.5 * a' }, { id: 'doubleAttn', expr: 'x + 2 * a' },
      { id: 'noResid', expr: 'a' }, { id: 'skipAttn', expr: 'x' }, mix('a')])
    case 'mlp_fc': return linear('u =')
    case 'gelu': return block('g =', ['u'], 'gelu(u)', [{ id: 'relu', expr: 'max(u, 0)' }, { id: 'linear', expr: 'u' }, { id: 'tanh', expr: 'tanh(u)' }, { id: 'silu', expr: 'silu(u)' }])
    case 'gate_up': return linear('g, u =')
    case 'swiglu': return block('s =', ['g', 'u'], 'silu(g) * u', [{ id: 'noGate', expr: 'u' }, { id: 'reluGate', expr: 'relu(g) * u' }, { id: 'siluU', expr: 'silu(u)' }])
    case 'mlp_proj': return linear('m =')
    case 'resid2': return block('x =', ['x', 'm'], 'x + m', [{ id: 'halfMlp', expr: 'x + 0.5 * m' }, { id: 'doubleMlp', expr: 'x + 2 * m' },
      { id: 'noResid', expr: 'm' }, { id: 'skipMlp', expr: 'x' }, mix('m')])
    case 'ln_f': return norm('h =', false)
    case 'logits': return outside('z =', ['z'], 'z', [{ id: 'cool', expr: 'z / 2' }, { id: 'heat', expr: 'z * 2' }])
    default: return null
  }
}

/** Build an edit, or say why the expression was refused. */
export function makeEdit(kind: OpKind, layer: EditScope, expr: string, arch: ArchId, cfg: Pick<ModelConfig, 'ropeTheta'>, heads?: number[]):
  { ok: true; edit: FormulaEdit } | { ok: false; error: FormulaError } {
  const spec = editSpec(kind, arch, cfg)
  if (!spec) return { ok: false, error: { code: 'syntax', pos: 0 } }
  const r = parseFormula(expr, spec.vars)
  if (!r.ok) return r
  const edit: FormulaEdit = { kind, layer: spec.inBlock ? layer : -1, expr: expr.trim(), fn: r.fn }
  if (heads && HEAD_OPS.includes(kind)) edit.heads = heads
  return { ok: true, edit }
}

/** Most edits one run can use at the same time (an edit of all blocks counts as one). */
export const MAX_EDITS = 6

/** true when `edit` applies to op `kind` of block `layer` (-1 outside the blocks) */
function covers(edit: Pick<FormulaEdit, 'kind' | 'layer'>, kind: OpKind, layer: number): boolean {
  return edit.kind === kind && scopeHas(edit.layer, layer)
}

/** The edit of `edits` that applies to op `kind` of block `layer`, or undefined (edits of one run never overlap). */
export function editFor<E extends Pick<FormulaEdit, 'kind' | 'layer'>>(edits: readonly E[], kind: OpKind, layer: number): E | undefined {
  return edits.find(e => covers(e, kind, layer))
}

/** true when some edit of `edits` applies to op `kind` of block `layer` */
export function editCovers(edits: readonly Pick<FormulaEdit, 'kind' | 'layer'>[], kind: OpKind, layer: number): boolean {
  return !!editFor(edits, kind, layer)
}

/**
 * true when two edits would change the same op in some block (same op and a block in common). Head lists do not
 * matter: one op of one block has at most one edit.
 */
export function editsOverlap(a: Pick<FormulaEdit, 'kind' | 'layer'>, b: Pick<FormulaEdit, 'kind' | 'layer'>): boolean {
  if (a.kind !== b.kind) return false
  if (a.layer === 'all' || b.layer === 'all') return true
  const la = Array.isArray(a.layer) ? a.layer : [a.layer], lb = Array.isArray(b.layer) ? b.layer : [b.layer]
  return la.some(l => lb.includes(l))
}

/** Thrown by a forward pass when an edited formula gives NaN or ±∞. */
export class FormulaValueError extends Error {
  constructor(readonly kind: OpKind, readonly layer: number) {
    super(`The edited formula gave a value that is not a number (NaN or ∞) at ${layer >= 0 ? `block ${layer} ` : ''}${kind}`)
  }
}

/**
 * An entry of the Debugger's list of formula edits. A switched-off entry keeps its formula and scope, so it can be
 * switched on again without typing it again; only switched-on entries (at most MAX_EDITS) are used by a run.
 */
export interface EditEntry {
  id: number
  kind: OpKind
  /** blocks (see EditScope) */
  layer: EditScope
  /** scores and softmax: query heads (missing = every head) */
  heads?: number[]
  expr: string
  on: boolean
}

/** Why an entry cannot be switched on: MAX_EDITS are on already, or a switched-on entry changes the same op. */
export type EntryRefusal = { code: 'max' } | { code: 'overlap'; other: EditEntry }

/** Why entry `e` cannot be switched on next to the other switched-on entries of `list`, or null when it can. */
export function refuseOn(list: readonly EditEntry[], e: Pick<EditEntry, 'id' | 'kind' | 'layer'>): EntryRefusal | null {
  const others = list.filter(o => o.on && o.id !== e.id)
  const clash = others.find(o => editsOverlap(o, e))
  if (clash) return { code: 'overlap', other: clash }
  if (others.length >= MAX_EDITS) return { code: 'max' }
  return null
}

/**
 * The list with op `kind`'s formula set to `expr` for `layer` and switched on: the entry of the same op and scope is
 * replaced, otherwise a new entry (id `newId`) is added at the end. Refused (list unchanged) when the entry cannot be
 * switched on.
 */
export function putEntry(list: readonly EditEntry[], kind: OpKind, layer: EditScope, expr: string, newId: number, heads?: number[]):
  { ok: true; list: EditEntry[] } | { ok: false; refusal: EntryRefusal } {
  const h = heads && HEAD_OPS.includes(kind) ? heads : undefined
  const same = list.find(e => e.kind === kind && sameScope(e, { layer, heads: h }))
  const entry: EditEntry = { id: same?.id ?? newId, kind, layer, expr: expr.trim(), on: true }
  if (h) entry.heads = h
  const refusal = refuseOn(list, entry)
  if (refusal) return { ok: false, refusal }
  return { ok: true, list: same ? list.map(e => (e.id === same.id ? entry : e)) : [...list, entry] }
}

/** The edits of the switched-on entries, ready for a run (an entry whose formula no longer compiles is left out). */
export function entryEdits(list: readonly EditEntry[], arch: ArchId, cfg: Pick<ModelConfig, 'ropeTheta'>): FormulaEdit[] {
  const out: FormulaEdit[] = []
  for (const e of list) {
    if (!e.on) continue
    const r = makeEdit(e.kind, e.layer, e.expr, arch, cfg, e.heads)
    if (r.ok) out.push(r.edit)
  }
  return out
}

/** true when the run's edits are exactly the switched-on entries (same ops, scopes and formulas) */
export function entriesApplied(list: readonly EditEntry[], edits: readonly FormulaEdit[]): boolean {
  const on = list.filter(e => e.on)
  return on.length === edits.length && on.every(e => edits.some(d => d.kind === e.kind && sameScope(d, e) && d.expr === e.expr))
}

/** true when the run uses entry `e` as it is now (same op, scope and formula) */
export function entryInRun(e: EditEntry, edits: readonly FormulaEdit[]): boolean {
  return edits.some(d => d.kind === e.kind && sameScope(d, e) && d.expr === e.expr)
}
