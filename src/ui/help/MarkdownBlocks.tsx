// Renders the blocks of md.ts as React elements (never as HTML strings), with search terms highlighted.
import { useState, type ReactNode } from 'react'
import { highlightRuns, type Block } from './md'
import { useT } from '../i18n'

/** What a link in the docs points to, resolved by the help panel. */
export type LinkTarget =
  | { kind: 'external'; href: string }
  | { kind: 'anchor'; doc: 'wd' | 'man' | null; slug: string }

export interface MdContext {
  terms: string[]
  /** resolves a link of the doc (relative paths, #anchors) */
  link: (href: string) => LinkTarget
  onAnchor: (doc: 'wd' | 'man' | null, slug: string) => void
  /** URL of a picture under docs/, or null when it is not part of the app */
  image: (src: string) => string | null
  /** DOM id for the heading of section i */
  sectionId: (i: number) => string
}

function Text({ s, ctx }: { s: string; ctx: MdContext }) {
  const runs = highlightRuns(s, ctx.terms)
  return <>{runs.map((r, i) => r.hit ? <mark key={i}>{r.s}</mark> : r.s)}</>
}

const INLINE = /(`[^`]+`)|(\*\*.+?\*\*)|(!?\[[^\]]*\]\([^)\s]*\))|(<sub>.*?<\/sub>)|(<br\s*\/?>)|(\\\|)/g

/** Inline Markdown: `code`, **bold**, [links](…), ![images](…), <sub>, <br>, \| */
export function Inline({ s, ctx }: { s: string; ctx: MdContext }): ReactNode {
  const out: ReactNode[] = []
  let last = 0
  let k = 0
  for (const m of s.matchAll(INLINE)) {
    const at = m.index ?? 0
    if (at > last) out.push(<Text key={k++} s={s.slice(last, at)} ctx={ctx} />)
    const tok = m[0]
    if (m[1]) out.push(<code key={k++}><Text s={tok.slice(1, -1)} ctx={ctx} /></code>)
    else if (m[2]) out.push(<b key={k++}><Inline s={tok.slice(2, -2)} ctx={ctx} /></b>)
    else if (m[3]) {
      const lm = /^(!?)\[([^\]]*)\]\(([^)]*)\)$/.exec(tok)!
      if (lm[1]) {
        const url = ctx.image(lm[3])
        out.push(url ? <img key={k++} className="hlp-img" src={url} alt={lm[2]} loading="lazy" /> : <span key={k++} className="muted">[{lm[2]}]</span>)
      } else {
        const to = ctx.link(lm[3])
        out.push(to.kind === 'external'
          ? <a key={k++} href={to.href} target="_blank" rel="noopener noreferrer"><Inline s={lm[2]} ctx={ctx} /></a>
          : <a key={k++} href={'#' + to.slug} onClick={e => { e.preventDefault(); ctx.onAnchor(to.doc, to.slug) }}><Inline s={lm[2]} ctx={ctx} /></a>)
      }
    } else if (m[4]) out.push(<small key={k++} className="muted"><Inline s={tok.slice(5, -6)} ctx={ctx} /></small>)
    else if (m[5]) out.push(<br key={k++} />)
    else if (m[6]) out.push('|')
    last = at + tok.length
  }
  if (last < s.length) out.push(<Text key={k++} s={s.slice(last)} ctx={ctx} />)
  return <>{out}</>
}

function CodeBlock({ lang, text, ctx }: { lang: string; text: string; ctx: MdContext }) {
  const t = useT()
  const [copied, setCopied] = useState(false)
  // only commands get a copy button; the ASCII layout pictures are not meant to be copied
  const copyable = lang !== '' && lang !== 'text'
  return (
    <div className="hlp-code">
      <pre className={copyable ? 'cmd' : ''}><Text s={text} ctx={ctx} /></pre>
      {copyable && <button className="bt hlp-copy" onClick={() => {
        navigator.clipboard?.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }, () => {})
      }}>{copied ? t.help.copied : t.help.copy}</button>}
    </div>
  )
}

export function Blocks({ blocks, ctx }: { blocks: Block[]; ctx: MdContext }) {
  return <>{blocks.map((b, i) => <BlockView key={i} b={b} ctx={ctx} />)}</>
}

function BlockView({ b, ctx }: { b: Block; ctx: MdContext }): ReactNode {
  switch (b.t) {
    case 'h': {
      const Tag = (`h${Math.min(6, b.level + 1)}`) as 'h2'
      return <Tag id={ctx.sectionId(b.section)} className={'hlp-h hlp-h' + b.level}><Inline s={b.text} ctx={ctx} /></Tag>
    }
    case 'p': return <p>{b.text.split('\n').map((l, i) => <span key={i}>{i > 0 && ' '}<Inline s={l} ctx={ctx} /></span>)}</p>
    case 'hr': return <hr />
    case 'code': return <CodeBlock lang={b.lang} text={b.text} ctx={ctx} />
    case 'quote': return <div className={'hlp-quote' + (b.alert ? ' ' + b.alert : '')}><Blocks blocks={b.blocks} ctx={ctx} /></div>
    case 'list': {
      const items = b.items.map((it, i) => <li key={i}><Inline s={it.text} ctx={ctx} />{it.children.length > 0 && <Blocks blocks={it.children} ctx={ctx} />}</li>)
      return b.ordered ? <ol>{items}</ol> : <ul>{items}</ul>
    }
    case 'table': return (
      <div className="hlp-table"><table>
        <thead><tr>{b.head.map((c, i) => <th key={i}><Inline s={c} ctx={ctx} /></th>)}</tr></thead>
        <tbody>{b.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}><Inline s={c} ctx={ctx} /></td>)}</tr>)}</tbody>
      </table></div>
    )
  }
}
