// A formula of the expression language (engine/formula.ts) typeset for reading: names in italics, · for ×, − for
// minus, a fraction bar for /, √ with a bar over its argument, exponents raised. Only for display: the text that runs
// is still the typed one (shown as the tooltip). A formula that cannot be parsed is shown as typed.
import type { ReactNode } from 'react'

type Node =
  | { t: 'num'; v: string }
  | { t: 'name'; v: string }
  | { t: 'call'; f: string; args: Node[] }
  | { t: 'neg'; a: Node }
  | { t: 'bin'; op: '+' | '-' | '*' | '/' | '^'; a: Node; b: Node }

/** Parse for display (same grammar and precedence as parseFormula; null when the text is not a formula). */
export function parseForDisplay(src: string): Node | null {
  const toks = src.match(/\d+\.?\d*|\.\d+|[a-z_][a-z0-9_]*|[-+*/^(),]|\S/g) ?? []
  let p = 0
  const peek = () => toks[p]
  const take = (s: string) => { if (toks[p] === s) { p++; return true } return false }
  const expr = (): Node => {
    let a = term()
    for (;;) {
      const op = peek()
      if (op !== '+' && op !== '-') return a
      p++
      a = { t: 'bin', op, a, b: term() }
    }
  }
  const term = (): Node => {
    let a = unary()
    for (;;) {
      const op = peek()
      if (op !== '*' && op !== '/') return a
      p++
      a = { t: 'bin', op, a, b: unary() }
    }
  }
  const unary = (): Node => (take('-') ? { t: 'neg', a: unary() } : take('+') ? unary() : power())
  const power = (): Node => {
    const a = atom()
    return take('^') ? { t: 'bin', op: '^', a, b: unary() } : a
  }
  const atom = (): Node => {
    const x = toks[p++]
    if (x === undefined) throw new Error('end')
    if (x === '(') { const a = expr(); if (!take(')')) throw new Error(')'); return a }
    if (/^[\d.]/.test(x)) return { t: 'num', v: x }
    if (/^[a-z_]/.test(x)) {
      if (!take('(')) return { t: 'name', v: x }
      const args: Node[] = []
      if (!take(')')) {
        args.push(expr())
        while (take(',')) args.push(expr())
        if (!take(')')) throw new Error(')')
      }
      return { t: 'call', f: x, args }
    }
    throw new Error('token')
  }
  try {
    const n = expr()
    return p === toks.length ? n : null
  } catch {
    return null
  }
}

/** Binding strength, to put brackets back where they are needed. */
const prec = (n: Node) => (n.t === 'bin' ? (n.op === '+' || n.op === '-' ? 1 : n.op === '^' ? 4 : n.op === '/' ? 5 : 2) : n.t === 'neg' ? 3 : 6)

function render(n: Node, key = 'r'): ReactNode {
  const br = (c: Node, min: number, k: string) => (prec(c) < min ? <span key={k}>({render(c, k)})</span> : render(c, k))
  switch (n.t) {
    case 'num': return <span key={key}>{n.v}</span>
    case 'name': return n.v === 'pi' ? <span key={key}>π</span> : <i key={key}>{n.v}</i>
    case 'neg': return <span key={key}>−{br(n.a, 3, key + 'a')}</span>
    case 'call':
      if (n.f === 'sqrt' && n.args.length === 1) return <span key={key} className="mt-sqrt">√<span className="mt-rad">{render(n.args[0], key + 'a')}</span></span>
      if (n.f === 'abs' && n.args.length === 1) return <span key={key}>|{render(n.args[0], key + 'a')}|</span>
      return <span key={key}><span className="mt-fn">{n.f}</span>({n.args.map((a, i) => <span key={i}>{i > 0 && ', '}{render(a, key + i)}</span>)})</span>
    case 'bin':
      if (n.op === '/') return <span key={key} className="mt-frac"><span>{render(n.a, key + 'a')}</span><span>{render(n.b, key + 'b')}</span></span>
      if (n.op === '^') return <span key={key}>{br(n.a, 5, key + 'a')}<sup>{render(n.b, key + 'b')}</sup></span>
      if (n.op === '*') return <span key={key}>{br(n.a, 2, key + 'a')}{' · '}{br(n.b, 3, key + 'b')}</span>
      return <span key={key}>{br(n.a, 1, key + 'a')}{n.op === '+' ? ' + ' : ' − '}{br(n.b, 2, key + 'b')}</span>
  }
}

/** The formula typeset (the typed text as tooltip); the text itself when it cannot be parsed. */
export function MathText({ expr, className }: { expr: string; className?: string }) {
  const n = parseForDisplay(expr.trim())
  return <span className={'mt' + (className ? ' ' + className : '')} title={expr}>{n ? render(n) : expr}</span>
}

/** A whole edited formula: left-hand side, the typeset expression, the closing part (")" for softmax). */
export function MathFormula({ lhs, expr, rhs, className }: { lhs: string; expr: string; rhs?: string; className?: string }) {
  return <span className={className}><span className="mt-lhs">{lhs} </span><MathText expr={expr} />{rhs ? <span className="mt-lhs"> {rhs}</span> : null}</span>
}
