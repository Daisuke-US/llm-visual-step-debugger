// A small Markdown reader for the in-app help. It understands the subset that docs/*.md use (headings, paragraphs,
// lists, tables, code fences, quotes with GitHub alerts, rules, links, images, bold and inline code) and splits a
// document into sections at its headings, so the help can show one chapter, build a table of contents and search.
// No React here, so tests can run it in Node.

export type Block =
  | { t: 'h'; level: number; text: string; section: number }
  | { t: 'p'; text: string }
  | { t: 'list'; ordered: boolean; items: ListItem[] }
  | { t: 'table'; head: string[]; rows: string[][] }
  | { t: 'code'; lang: string; text: string }
  | { t: 'quote'; alert: string | null; blocks: Block[] }
  | { t: 'hr' }

export interface ListItem { text: string; children: Block[] }

export interface Section {
  /** position among the document's headings; the same in every language, because the four docs are parallel */
  index: number
  level: number
  title: string
  /** GitHub's anchor for the heading, so links such as (#7-weights) work */
  slug: string
  /** indexes of the enclosing sections, outermost first */
  parents: number[]
  /** blocks of this heading and of its own text (up to the next heading of any level) */
  start: number
  end: number
  /** end of the heading's whole subtree (up to the next heading of the same or a higher level) */
  treeEnd: number
  /** the section's own text without Markdown marks, for search */
  plain: string
}

export interface Doc { blocks: Block[]; sections: Section[] }

/** GitHub's heading anchor: lower case, punctuation removed (letters and digits of any script stay), spaces to '-'. */
export function slugify(s: string): string {
  return stripInline(s).trim().toLowerCase().replace(/[^\p{L}\p{N}\p{M} _-]/gu, '').replace(/ /g, '-')
}

/** Text of inline Markdown without its marks: **b** → b, `c` → c, [t](u) → t, ![a](u) → a, <sub>x</sub> → x. */
export function stripInline(s: string): string {
  return s
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/<\/?[a-z]+>/gi, '')
    .replace(/\\\|/g, '|')
}

const indentOf = (l: string) => l.length - l.trimStart().length
const LIST_RE = /^(\s*)([-*]|\d+[.)])\s+(.*)$/
const isTableRow = (l: string) => /^\s*\|.*\|\s*$/.test(l)
const isRule = (l: string) => /^\s*(-{3,}|\*{3,})\s*$/.test(l)

/** Cells of a table row; `\|` inside a cell is a literal bar. */
function cells(l: string): string[] {
  const s = l.trim().replace(/^\|/, '').replace(/\|$/, '')
  const out: string[] = []
  let cur = ''
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\\' && s[i + 1] === '|') { cur += '\\|'; i++; continue }
    if (s[i] === '|') { out.push(cur.trim()); cur = ''; continue }
    cur += s[i]
  }
  out.push(cur.trim())
  return out
}

function parseBlocks(lines: string[]): Block[] {
  const out: Block[] = []
  let i = 0
  while (i < lines.length) {
    const l = lines[i]
    if (!l.trim()) { i++; continue }
    const fence = /^\s*```\s*([\w-]*)\s*$/.exec(l)
    if (fence) {
      const body: string[] = []
      i++
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) body.push(lines[i++])
      i++
      const ind = Math.min(...body.filter(b => b.trim()).map(indentOf), 99)
      out.push({ t: 'code', lang: fence[1].toLowerCase(), text: body.map(b => b.slice(Math.min(ind, indentOf(b)))).join('\n') })
      continue
    }
    const h = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(l)
    if (h) { out.push({ t: 'h', level: h[1].length, text: h[2], section: -1 }); i++; continue }
    if (isRule(l)) { out.push({ t: 'hr' }); i++; continue }
    if (/^\s*>/.test(l)) {
      const body: string[] = []
      while (i < lines.length && /^\s*>/.test(lines[i])) body.push(lines[i++].replace(/^\s*> ?/, ''))
      const alert = /^\[!(\w+)\]\s*$/.exec(body[0] ?? '')
      out.push({ t: 'quote', alert: alert ? alert[1].toLowerCase() : null, blocks: parseBlocks(alert ? body.slice(1) : body) })
      continue
    }
    if (isTableRow(l) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const head = cells(l)
      i += 2
      const rows: string[][] = []
      while (i < lines.length && isTableRow(lines[i])) rows.push(cells(lines[i++]))
      out.push({ t: 'table', head, rows })
      continue
    }
    const li = LIST_RE.exec(l)
    if (li) {
      const base = li[1].length
      const ordered = /\d/.test(li[2])
      const items: ListItem[] = []
      while (i < lines.length) {
        const m = LIST_RE.exec(lines[i])
        if (!m || m[1].length !== base) break
        let text = m[3]
        i++
        const sub: string[] = []
        // continuation lines and nested blocks: indented deeper than the marker, or blank lines followed by such
        while (i < lines.length) {
          const n = lines[i]
          if (!n.trim()) {
            if (i + 1 < lines.length && lines[i + 1].trim() && indentOf(lines[i + 1]) > base) { sub.push(''); i++; continue }
            break
          }
          if (indentOf(n) <= base) break
          if (!sub.length && !LIST_RE.test(n) && !/^\s*(```|>|\|)/.test(n)) { text += ' ' + n.trim(); i++; continue }
          sub.push(n); i++
        }
        items.push({ text, children: sub.length ? parseBlocks(sub) : [] })
        while (i < lines.length && !lines[i].trim() && i + 1 < lines.length && LIST_RE.exec(lines[i + 1])?.[1].length === base) i++
      }
      out.push({ t: 'list', ordered, items })
      continue
    }
    // paragraph: until a blank line or the start of another block
    const para: string[] = []
    while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,6}\s|>)/.test(lines[i]) && !isRule(lines[i])
      && !(isTableRow(lines[i]) && para.length === 0) && !(LIST_RE.test(lines[i]) && para.length > 0)) para.push(lines[i++].trim())
    if (!para.length) { out.push({ t: 'p', text: lines[i++].trim() }); continue }
    out.push({ t: 'p', text: para.join('\n') })
  }
  return out
}

/** Plain text of blocks (for search). */
export function plainText(blocks: Block[]): string {
  const parts: string[] = []
  const walk = (bs: Block[]) => {
    for (const b of bs) {
      if (b.t === 'p') parts.push(stripInline(b.text))
      else if (b.t === 'list') for (const it of b.items) { parts.push(stripInline(it.text)); walk(it.children) }
      else if (b.t === 'table') { parts.push(b.head.map(stripInline).join(' ')); for (const r of b.rows) parts.push(r.map(stripInline).join(' ')) }
      else if (b.t === 'code') parts.push(b.text)
      else if (b.t === 'quote') walk(b.blocks)
    }
  }
  walk(blocks)
  return parts.join('\n')
}

export function parseDoc(src: string): Doc {
  const blocks = parseBlocks(src.replace(/\r\n?/g, '\n').split('\n'))
  const sections: Section[] = []
  const stack: Section[] = []
  blocks.forEach((b, bi) => {
    if (b.t !== 'h') return
    while (stack.length && stack[stack.length - 1].level >= b.level) stack.pop()
    const s: Section = {
      index: sections.length, level: b.level, title: stripInline(b.text), slug: slugify(b.text),
      parents: stack.map(p => p.index), start: bi, end: blocks.length, treeEnd: blocks.length, plain: '',
    }
    b.section = s.index
    sections.push(s)
    stack.push(s)
  })
  sections.forEach((s, k) => {
    const next = sections[k + 1]
    s.end = next ? next.start : blocks.length
    const after = sections.slice(k + 1).find(o => o.level <= s.level)
    s.treeEnd = after ? after.start : blocks.length
    s.plain = plainText(blocks.slice(s.start + 1, s.end))
  })
  return { blocks, sections }
}

/** The chapter (level-2 section) whose title starts with "<n>." */
export function chapterOf(doc: Doc, n: number): Section | undefined {
  return doc.sections.find(s => s.level === 2 && new RegExp(`^${n}\\.\\s`).test(s.title))
}

/** The level-2 section that contains section `i` (or `i` itself). */
export function chapterContaining(doc: Doc, i: number): Section | undefined {
  const s = doc.sections[i]
  if (!s) return undefined
  if (s.level <= 2) return s
  return s.parents.map(p => doc.sections[p]).find(p => p.level === 2)
}

/**
 * Text folded for matching: lower case, Latin accents removed (interrupcion finds interrupción), full-width ASCII to
 * half-width (ＫＶ finds KV). Japanese voiced marks stay, so ブ does not match フ. `map[i]` is the index in the original
 * text of the folded character i, so matches can be marked in the original.
 */
export function fold(text: string): { s: string; map: number[] } {
  let s = ''
  const map: number[] = []
  for (let i = 0; i < text.length; i++) {
    let c = text[i]
    const code = c.charCodeAt(0)
    if (code >= 0xff01 && code <= 0xff5e) c = String.fromCharCode(code - 0xfee0)
    const f = c.normalize('NFD').replace(/[\u0300-\u036f]/g, '').normalize('NFC').toLowerCase()
    for (let k = 0; k < f.length; k++) { s += f[k]; map.push(i) }
  }
  return { s, map }
}

/** Search terms: the query split at spaces (ASCII and ideographic), folded, empty ones dropped. */
export function terms(q: string): string[] {
  return fold(q).s.split(/[\s\u3000]+/).filter(Boolean)
}

export interface Hit { section: Section; score: number; snippet: string }

/** Sections that contain every term (in the title or the text), best first: title matches, then more matches. */
export function search(doc: Doc, q: string, limit = 200): Hit[] {
  const ts = terms(q)
  if (!ts.length) return []
  const hits: Hit[] = []
  for (const s of doc.sections) {
    if (s.level === 1) continue
    const title = fold(s.title).s
    const body = fold(s.plain).s
    if (!ts.every(t => title.includes(t) || body.includes(t))) continue
    let score = 0
    for (const t of ts) {
      if (title.includes(t)) score += 10
      score += Math.min(5, count(body, t))
    }
    hits.push({ section: s, score, snippet: snippet(s.plain, ts) })
  }
  return hits.sort((a, b) => b.score - a.score || a.section.index - b.section.index).slice(0, limit)
}

function count(hay: string, needle: string): number {
  let n = 0
  for (let i = hay.indexOf(needle); i >= 0; i = hay.indexOf(needle, i + needle.length)) n++
  return n
}

/** About 140 characters of text around the first match, on one line. */
export function snippet(text: string, ts: string[], width = 140): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  const { s: low, map } = fold(flat)
  const hit = Math.min(...ts.map(t => low.indexOf(t)).filter(i => i >= 0), Infinity)
  const at = isFinite(hit) ? map[hit] : Infinity
  if (!isFinite(at)) return flat.slice(0, width) + (flat.length > width ? '…' : '')
  const from = Math.max(0, at - 40)
  const to = Math.min(flat.length, from + width)
  return (from > 0 ? '…' : '') + flat.slice(from, to) + (to < flat.length ? '…' : '')
}

/** Splits text into runs, marking the parts that match a term (case-insensitive). */
export function highlightRuns(text: string, ts: string[]): { s: string; hit: boolean }[] {
  if (!ts.length || !text) return [{ s: text, hit: false }]
  const { s: low, map } = fold(text)
  const marks = new Array<boolean>(text.length).fill(false)
  for (const t of ts) for (let i = low.indexOf(t); i >= 0; i = low.indexOf(t, i + 1)) marks.fill(true, map[i], map[i + t.length - 1] + 1)
  const out: { s: string; hit: boolean }[] = []
  for (let i = 0; i < text.length;) {
    let j = i
    while (j < text.length && marks[j] === marks[i]) j++
    out.push({ s: text.slice(i, j), hit: marks[i] })
    i = j
  }
  return out
}
