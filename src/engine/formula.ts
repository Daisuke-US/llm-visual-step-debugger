// Edited formulas (Debugger): a small, safe expression language for rewriting one op of the model.
//
// An expression works on one value at a time (element-wise): it can use the op's inputs by name (such as u for GELU,
// x and m for the second residual add), numbers, + - * / ^, brackets and a fixed list of functions. It is parsed
// here into a tree and evaluated by closures: no eval, no Function(), no access to anything but the given numbers.
// The result always has the shape of the op's original output, so everything after the op still works.

import { gelu, silu } from './model'

/** Characters an expression may contain. The Debugger refuses any other character as it is typed. */
export const ALLOWED_CHARS = /^[0-9a-z_.+\-*/^(),\s]*$/
/** Longest expression accepted, in characters. */
export const MAX_LENGTH = 120
const MAX_NODES = 80
const MAX_DEPTH = 24

/** Why an expression was refused, with what the message needs (translated by the UI). */
export type FormulaError =
  | { code: 'empty' }
  | { code: 'long'; max: number }
  | { code: 'char'; pos: number; ch: string }
  | { code: 'name'; pos: number; name: string }
  | { code: 'arity'; pos: number; name: string; n: number }
  | { code: 'notfunc'; pos: number; name: string }
  | { code: 'paren'; pos: number }
  | { code: 'syntax'; pos: number }
  | { code: 'number'; pos: number }
  | { code: 'big' }

/** Functions an expression may call, with their number of arguments. */
export const FUNCS: Record<string, { n: number; f: (...a: number[]) => number }> = {
  relu: { n: 1, f: x => (x > 0 ? x : 0) },
  gelu: { n: 1, f: gelu },
  silu: { n: 1, f: silu },
  sigmoid: { n: 1, f: x => 1 / (1 + Math.exp(-x)) },
  tanh: { n: 1, f: Math.tanh },
  exp: { n: 1, f: Math.exp },
  log: { n: 1, f: Math.log },
  sqrt: { n: 1, f: Math.sqrt },
  abs: { n: 1, f: Math.abs },
  sin: { n: 1, f: Math.sin },
  cos: { n: 1, f: Math.cos },
  min: { n: 2, f: Math.min },
  max: { n: 2, f: Math.max },
  clip: { n: 3, f: (x, lo, hi) => Math.min(hi, Math.max(lo, x)) },
}
export const FUNC_NAMES = Object.keys(FUNCS)
const CONSTS: Record<string, number> = { pi: Math.PI }

/** A compiled expression: reads the op's inputs from `v` (in the order of the op's variable list). */
export type Compiled = (v: Float64Array) => number

export type ParseResult = { ok: true; fn: Compiled; uses: string[] } | { ok: false; error: FormulaError }

type Tok = { t: 'num'; v: number; pos: number } | { t: 'name'; v: string; pos: number } | { t: 'op'; v: string; pos: number } | { t: 'end'; pos: number }

function lex(src: string): Tok[] | FormulaError {
  const out: Tok[] = []
  let i = 0
  while (i < src.length) {
    const c = src[i]
    if (/\s/.test(c)) { i++; continue }
    if (/[0-9.]/.test(c)) {
      const m = /^(\d+\.?\d*|\.\d+)/.exec(src.slice(i))
      if (!m || /[0-9.]/.test(src[i + m[0].length] ?? '')) return { code: 'number', pos: i }
      out.push({ t: 'num', v: parseFloat(m[0]), pos: i })
      i += m[0].length
      continue
    }
    if (/[a-z_]/.test(c)) {
      const m = /^[a-z_][a-z0-9_]*/.exec(src.slice(i))!
      out.push({ t: 'name', v: m[0], pos: i })
      i += m[0].length
      continue
    }
    if ('+-*/^(),'.includes(c)) { out.push({ t: 'op', v: c, pos: i }); i++; continue }
    return { code: 'char', pos: i, ch: c }
  }
  out.push({ t: 'end', pos: src.length })
  return out
}

/**
 * Parse an expression over the variables `vars`. Precedence, from loosest: + -, * /, unary -, ^ (right to left),
 * so -u^2 is -(u^2) as in mathematics.
 */
export function parseFormula(src: string, vars: readonly string[]): ParseResult {
  const text = src.trim()
  if (!text) return { ok: false, error: { code: 'empty' } }
  if (src.length > MAX_LENGTH) return { ok: false, error: { code: 'long', max: MAX_LENGTH } }
  const toks = lex(src)
  if (!Array.isArray(toks)) return { ok: false, error: toks }
  let p = 0, nodes = 0
  const uses = new Set<string>()
  class Fail { constructor(readonly e: FormulaError) {} }
  const fail = (e: FormulaError): never => { throw new Fail(e) }
  const peek = () => toks[p]
  const isOp = (v: string) => { const t = toks[p]; return t.t === 'op' && t.v === v }
  /** a ) was expected: at the end, the bracket is missing; elsewhere, something is out of place */
  const closeFail = () => fail(peek().t === 'end' ? { code: 'paren', pos: peek().pos } : { code: 'syntax', pos: peek().pos })
  const node = (depth: number) => {
    if (++nodes > MAX_NODES || depth > MAX_DEPTH) fail({ code: 'big' })
  }

  const expr = (d: number): Compiled => {
    node(d)
    let a = term(d + 1)
    while (isOp('+') || isOp('-')) {
      const op = (toks[p++] as { v: string }).v
      const l = a, r = term(d + 1)
      a = op === '+' ? v => l(v) + r(v) : v => l(v) - r(v)
    }
    return a
  }
  const term = (d: number): Compiled => {
    node(d)
    let a = unary(d + 1)
    while (isOp('*') || isOp('/')) {
      const op = (toks[p++] as { v: string }).v
      const l = a, r = unary(d + 1)
      a = op === '*' ? v => l(v) * r(v) : v => l(v) / r(v)
    }
    return a
  }
  const unary = (d: number): Compiled => {
    node(d)
    if (isOp('-')) { p++; const a = unary(d + 1); return v => -a(v) }
    if (isOp('+')) { p++; return unary(d + 1) }
    return power(d + 1)
  }
  const power = (d: number): Compiled => {
    node(d)
    const base = atom(d + 1)
    if (isOp('^')) {
      p++
      const ex = unary(d + 1)
      return v => Math.pow(base(v), ex(v))
    }
    return base
  }
  const atom = (d: number): Compiled => {
    node(d)
    const t = peek()
    if (t.t === 'num') { p++; const x = t.v; return () => x }
    if (t.t === 'op' && t.v === '(') {
      p++
      const a = expr(d + 1)
      if (!isOp(')')) closeFail()
      p++
      return a
    }
    if (t.t === 'name') {
      p++
      if (isOp('(')) {
        const fn = Object.hasOwn(FUNCS, t.v) ? FUNCS[t.v] : undefined
        if (!fn) return fail({ code: 'name', pos: t.pos, name: t.v })
        p++
        const args: Compiled[] = []
        if (!isOp(')')) {
          args.push(expr(d + 1))
          while (isOp(',')) { p++; args.push(expr(d + 1)) }
        }
        if (!isOp(')')) closeFail()
        p++
        if (args.length !== fn.n) fail({ code: 'arity', pos: t.pos, name: t.v, n: fn.n })
        const f = fn.f
        if (args.length === 1) { const [a] = args; return v => f(a(v)) }
        if (args.length === 2) { const [a, b] = args; return v => f(a(v), b(v)) }
        const [a, b, c] = args
        return v => f(a(v), b(v), c(v))
      }
      const k = vars.indexOf(t.v)
      if (k >= 0) { uses.add(t.v); return v => v[k] }
      // own properties only: names such as constructor or __proto__ must not reach Object.prototype
      if (Object.hasOwn(CONSTS, t.v)) { const x = CONSTS[t.v]; return () => x }
      if (Object.hasOwn(FUNCS, t.v)) fail({ code: 'notfunc', pos: t.pos, name: t.v })
      fail({ code: 'name', pos: t.pos, name: t.v })
    }
    if (t.t === 'op' && t.v === ')') fail({ code: 'paren', pos: t.pos })
    return fail({ code: 'syntax', pos: t.pos })
  }

  try {
    const fn = expr(0)
    if (peek().t !== 'end') {
      const t = peek()
      fail(t.t === 'op' && t.v === ')' ? { code: 'paren', pos: t.pos } : { code: 'syntax', pos: t.pos })
    }
    return { ok: true, fn, uses: [...uses] }
  } catch (e) {
    if (e instanceof Fail) return { ok: false, error: e.e }
    throw e
  }
}

/** Remove characters an expression may not contain (used while typing). Upper case is turned into lower case. */
export function cleanInput(s: string): { text: string; removed: string; cut: boolean } {
  let text = '', removed = ''
  for (const ch of s.toLowerCase()) {
    if (ALLOWED_CHARS.test(ch)) text += ch
    else removed += ch
  }
  return { text: text.slice(0, MAX_LENGTH), removed, cut: text.length > MAX_LENGTH }
}
