// The help panel: opens on the right of the window from the ? button in the top bar (or F1). Its text is the
// screen specification and the user manual from docs/, in the UI language, so the help and the docs never disagree.
// Tabs: this screen (the chapter of the page that is open), all screens, installing and using the app, and about.
// It listens to keys only on its own element, so it also works inside a pop-out window.
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import type { Page } from '../App'
import { COMMON_CHAPTER, PAGE_CHAPTER } from './chapters'
import { useLang, useT } from '../i18n'
import { chapterContaining, chapterOf, search, terms as splitTerms, type Doc, type Hit, type Section } from './md'
import { Blocks, Inline, type LinkTarget, type MdContext } from './MarkdownBlocks'
import { docFile, imageUrl, loadDoc, REPO_URL, type DocKey } from './docs'
import { About } from './About'
import { log } from '../../log'
import type { HelpTarget } from './helpLink'

export type HelpTab = 'screen' | 'all' | 'install' | 'about'
type Scope = 'all' | 'screen' | 'install'


interface Props {
  page: Page
  onClose: () => void
  /** changes when the search box should take the focus again (Ctrl+K while the panel is open) */
  focusKey: number
  /** a section to open, asked for from elsewhere in the app (the ⓘ next to a value) */
  target?: HelpTarget | null
}

interface ResultRow { doc: DocKey; hit: Hit; crumbs: string; inScreen: boolean }

const sectionDomId = (doc: DocKey, i: number) => `hlp-${doc}-${i}`

/** The paragraph of links to the other languages at the top of each doc: not useful inside the app. */
const isLangLine = (text: string) => /\]\([^)]*\.md\)/.test(text) && text.includes(' · ') && !/[.。!?]$/.test(text.trim())

export function HelpPanel({ page, onClose, focusKey, target }: Props) {
  const t = useT()
  const lang = useLang()
  const [docs, setDocs] = useState<{ wd?: Doc; man?: Doc; failed?: boolean }>({})
  const [tab, setTab] = useState<HelpTab>('screen')
  const [query, setQuery] = useState('')
  const [showResults, setShowResults] = useState(false)
  const [scope, setScope] = useState<Scope>('all')
  const [sel, setSel] = useState(0)
  const [limit, setLimit] = useState(30)
  const [allChapter, setAllChapter] = useState<number | null>(null)
  const [current, setCurrent] = useState<number | null>(null)
  const [scrollTo, setScrollTo] = useState<{ id: string; n: number } | null>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const bodyRef = useRef<HTMLDivElement>(null)
  const resultsRef = useRef<HTMLDivElement>(null)
  const asideRef = useRef<HTMLElement>(null)

  // The panel covers the window below the top bar (which can wrap onto two lines) and above the status bar.
  // Measured from the panel's own document, so it also fits a pop-out window.
  useLayoutEffect(() => {
    const aside = asideRef.current
    const top = aside?.parentElement?.querySelector<HTMLElement>(':scope > .top')
    if (!aside || !top) return
    // the status bar at the bottom has two lines and can wrap further on a narrow window
    const bar = aside.parentElement?.querySelector<HTMLElement>(':scope > .sbar') ?? null
    const fit = () => {
      aside.style.top = top.offsetHeight + 'px'
      if (bar) aside.style.bottom = bar.offsetHeight + 'px'
    }
    fit()
    const win = aside.ownerDocument.defaultView
    const ro = win && 'ResizeObserver' in win ? new win.ResizeObserver(fit) : null
    ro?.observe(top)
    if (bar) ro?.observe(bar)
    return () => ro?.disconnect()
  }, [])

  useEffect(() => {
    let live = true
    setDocs({})
    Promise.all([loadDoc('wd', lang), loadDoc('man', lang)])
      .then(([wd, man]) => { if (live) setDocs({ wd, man }) })
      .catch(e => { log.warn('help', 'Could not load the help text', { error: String(e) }); if (live) setDocs({ failed: true }) })
    return () => { live = false }
  }, [lang])

  useEffect(() => { searchRef.current?.focus() }, [focusKey])

  const { wd, man } = docs
  const screenChapter = wd ? chapterOf(wd, PAGE_CHAPTER[page]) : undefined
  // when the page changes, the "this screen" tab follows it
  useEffect(() => { setCurrent(null); if (tab === 'screen') bodyRef.current?.scrollTo(0, 0) }, [page]) // eslint-disable-line react-hooks/exhaustive-deps
  const allSection = wd ? (allChapter != null ? wd.sections[allChapter] : screenChapter) : undefined

  const ts = useMemo(() => splitTerms(query), [query])
  const results: ResultRow[] = useMemo(() => {
    if (!wd || !man || !ts.length) return []
    const crumbs = (d: Doc, s: Section) => s.parents.map(p => d.sections[p]).filter(p => p.level > 1).map(p => p.title).join(' › ')
    const sc = screenChapter
    const rows: ResultRow[] = [
      ...search(wd, query).map(hit => ({ doc: 'wd' as const, hit, crumbs: crumbs(wd, hit.section), inScreen: !!sc && hit.section.index >= sc.index && hit.section.start < sc.treeEnd })),
      ...search(man, query).map(hit => ({ doc: 'man' as const, hit, crumbs: t.help.tabs.install + (crumbs(man, hit.section) ? ' › ' + crumbs(man, hit.section) : ''), inScreen: false })),
    ]
    // sections of the open screen first among equal matches
    return rows.sort((a, b) => (b.hit.score + (b.inScreen ? 3 : 0)) - (a.hit.score + (a.inScreen ? 3 : 0)))
  }, [wd, man, ts, query, screenChapter, t])
  const counts = { all: results.length, screen: results.filter(r => r.inScreen).length, install: results.filter(r => r.doc === 'man').length }
  const shown = results.filter(r => scope === 'all' || (scope === 'screen' ? r.inScreen : r.doc === 'man'))

  useEffect(() => { setSel(0); setLimit(30) }, [query, scope])
  useEffect(() => { resultsRef.current?.querySelector('.hlp-hit.on')?.scrollIntoView({ block: 'nearest' }) }, [sel])
  // keep the table of contents entry of the section being read in view
  useEffect(() => { asideRef.current?.querySelector('.hlp-toc button.on')?.scrollIntoView({ block: 'nearest' }) }, [current])

  // scroll to a section once the tab that holds it has rendered
  useLayoutEffect(() => {
    if (!scrollTo || !bodyRef.current) return
    const el = bodyRef.current.querySelector<HTMLElement>('#' + CSS.escape(scrollTo.id))
    if (el) bodyRef.current.scrollTop = el.offsetTop - 8
  }, [scrollTo, tab, allChapter, docs])

  const goSection = (doc: DocKey, index: number) => {
    const d = doc === 'wd' ? wd : man
    if (!d) return
    setShowResults(false)
    if (doc === 'man') setTab('install')
    else {
      const ch = chapterContaining(d, index)
      const sc = screenChapter
      if (sc && ch && ch.index === sc.index) setTab('screen')
      else { setTab('all'); setAllChapter(ch ? ch.index : index) }
    }
    setCurrent(index)
    setScrollTo({ id: sectionDomId(doc, index), n: Date.now() })
    log.debug('help', `Open section: ${doc} ${d.sections[index]?.title}`)
  }

  const openResult = (r: ResultRow) => goSection(r.doc, r.hit.section.index)

  // open the section asked for by an ⓘ: the level-3 heading "num." and, if given, its sub-th level-4 heading
  useEffect(() => {
    if (!target || !wd) return
    const h3 = wd.sections.find(x => x.level === 3 && x.title.startsWith(target.num + '.'))
    if (!h3) return
    const subs = wd.sections.filter(x => x.level === 4 && x.parents.includes(h3.index))
    const sec = target.sub !== null && subs[target.sub] ? subs[target.sub] : h3
    goSection('wd', sec.index)
  }, [target, wd]) // eslint-disable-line react-hooks/exhaustive-deps

  const ctxFor = (doc: DocKey): MdContext => ({
    terms: ts,
    sectionId: i => sectionDomId(doc, i),
    image: imageUrl,
    link: (href): LinkTarget => {
      if (/^[a-z]+:/i.test(href)) return { kind: 'external', href }
      if (href.startsWith('#')) return { kind: 'anchor', doc: null, slug: decodeURIComponent(href.slice(1)) }
      const m = /(WindowDetail|MANUAL)[^/#]*\.md(?:#(.*))?$/.exec(href)
      if (m) return { kind: 'anchor', doc: m[1] === 'MANUAL' ? 'man' : 'wd', slug: decodeURIComponent(m[2] ?? '') }
      return { kind: 'external', href: new URL(href, REPO_URL + '/blob/main/docs/').href }
    },
    onAnchor: (target, slug) => {
      const key = target ?? doc
      const d = key === 'wd' ? wd : man
      const s = d && (slug ? d.sections.find(x => x.slug === slug) : d.sections.find(x => x.level === 2))
      if (s) goSection(key, s.index)
    },
  })

  const onBodyScroll = () => {
    const body = bodyRef.current
    if (!body) return
    const hs = body.querySelectorAll<HTMLElement>('.hlp-h')
    let cur: number | null = null
    for (const h of hs) {
      if (h.offsetTop - body.scrollTop > 40) break
      cur = Number(h.id.split('-').pop())
    }
    if (cur !== current) setCurrent(cur)
  }

  const onSearchKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (!showResults && query && (e.key === 'ArrowDown' || e.key === 'Enter')) { setShowResults(true); e.preventDefault(); return }
    if (e.key === 'ArrowDown') { setSel(s => Math.min(s + 1, Math.min(shown.length, limit) - 1)); e.preventDefault() }
    else if (e.key === 'ArrowUp') { setSel(s => Math.max(s - 1, 0)); e.preventDefault() }
    else if (e.key === 'Enter' && shown[sel]) { openResult(shown[sel]); e.preventDefault() }
    else if (e.key === 'Escape' && query) { setQuery(''); setShowResults(false); e.preventDefault(); e.stopPropagation() }
  }

  const docBody = (doc: DocKey, d: Doc, from: number, to: number) => {
    const blocks = d.blocks.slice(from, to).filter(b => !(b.t === 'p' && isLangLine(b.text)))
    return <Blocks blocks={blocks} ctx={ctxFor(doc)} />
  }

  const toc = (doc: DocKey, entries: Section[], onPick?: (s: Section) => void): ReactNode => (
    <nav className="hlp-toc" aria-label={t.help.toc}>
      {entries.map(s => (
        <button key={s.index} className={'lv' + s.level + (current === s.index ? ' on' : '')}
          onClick={() => onPick ? onPick(s) : goSection(doc, s.index)}>{s.title}</button>
      ))}
    </nav>
  )

  let content: ReactNode
  if (docs.failed) content = <div className="hlp-msg">{t.help.loadFailed}</div>
  else if (tab === 'about') content = <div className="hlp-body" ref={bodyRef}><About /></div>
  else if (!wd || !man) content = <div className="hlp-msg">{t.help.loading}</div>
  else if (showResults && query) {
    content = (
      <div className="hlp-body hlp-results" ref={resultsRef}>
        <div className="hlp-rhead"><b>{t.help.resultCount(query, shown.length)}</b><span className="muted small">{t.help.resultKeys}</span></div>
        <div className="hlp-scope" role="radiogroup" aria-label={t.help.scopeLabel}>
          {(['all', 'screen', 'install'] as Scope[]).map(s => (
            <button key={s} role="radio" aria-checked={scope === s} className={scope === s ? 'on' : ''} onClick={() => setScope(s)}>
              {s === 'screen' ? t.app.pages[page] : t.help.scope[s]} {counts[s]}
            </button>
          ))}
        </div>
        {shown.length === 0 && <div className="hlp-msg">{t.help.noResults}</div>}
        {shown.slice(0, limit).map((r, i) => (
          <button key={r.doc + r.hit.section.index} className={'hlp-hit' + (i === sel ? ' on' : '')} onClick={() => openResult(r)} onMouseEnter={() => setSel(i)}>
            {r.crumbs && <span className="crumbs">{r.crumbs}</span>}
            <span className="ttl"><Inline s={r.hit.section.title} ctx={ctxFor(r.doc)} /></span>
            <span className="snip"><Inline s={r.hit.snippet} ctx={ctxFor(r.doc)} /></span>
          </button>
        ))}
        {shown.length > limit && <button className="bt hlp-more" onClick={() => setLimit(l => l + 30)}>{t.help.more(shown.length - limit)}</button>}
      </div>
    )
  } else if (tab === 'screen' && screenChapter) {
    const sc = screenChapter
    const inner = wd.sections.filter(s => s.index > sc.index && s.start < sc.treeEnd && s.level <= 4)
    const common = wd.sections.find(s => s.level === 2 && s.title.startsWith(COMMON_CHAPTER + '.'))
    content = (
      <div className="hlp-split">
        <div className="hlp-tocwrap">
          {toc('wd', [sc, ...inner])}
          {common && <div className="hlp-tocfoot"><span className="muted small">{t.help.alsoCommon}</span>
            <button onClick={() => goSection('wd', common.index)}>{common.title}</button></div>}
        </div>
        <div className="hlp-body" ref={bodyRef} onScroll={onBodyScroll}>{docBody('wd', wd, sc.start, sc.treeEnd)}</div>
      </div>
    )
  } else if (tab === 'all' && allSection) {
    const ch = chapterContaining(wd, allSection.index) ?? allSection
    const entries = wd.sections.filter(s => s.level === 2 || (s.level === 3 && s.parents.includes(ch.index)))
    // the doc's title block (before chapter 0) is not a chapter: start at the first level-2 heading
    content = (
      <div className="hlp-split">
        <div className="hlp-tocwrap">{toc('wd', entries, s => s.level === 2 ? (setAllChapter(s.index), setCurrent(s.index), setScrollTo({ id: sectionDomId('wd', s.index), n: Date.now() })) : goSection('wd', s.index))}</div>
        <div className="hlp-body" ref={bodyRef} onScroll={onBodyScroll}>{docBody('wd', wd, ch.start, ch.treeEnd)}</div>
      </div>
    )
  } else {
    const entries = man.sections.filter(s => s.level === 2 || s.level === 3)
    content = (
      <div className="hlp-split">
        <div className="hlp-tocwrap">{toc('man', entries)}</div>
        <div className="hlp-body" ref={bodyRef} onScroll={onBodyScroll}>{docBody('man', man, 0, man.blocks.length)}</div>
      </div>
    )
  }

  const source = tab === 'about' ? null : showResults && query ? null : docFile(tab === 'install' ? 'man' : 'wd', lang)

  return (
    <aside className="hlp" ref={asideRef} aria-label={t.help.title}
      onKeyDown={e => { if (e.key === 'Escape' && !e.defaultPrevented) { e.stopPropagation(); onClose() } }}>
      <div className="hlp-top">
        <span className="hlp-title">{t.help.title}</span>
        <label className="hlp-search">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><circle cx="11" cy="11" r="7" /><path d="M20 20l-4-4" /></svg>
          <input ref={searchRef} type="search" value={query} placeholder={t.help.placeholder} aria-label={t.help.searchLabel}
            onChange={e => { setQuery(e.target.value); setShowResults(e.target.value.trim() !== '') }} onKeyDown={onSearchKey} />
          <kbd>Ctrl+K</kbd>
        </label>
        <button className="bt hlp-x" aria-label={t.help.close} title={t.help.close} onClick={onClose}>✕</button>
      </div>
      <div className="hlp-tabs" role="tablist">
        {(['screen', 'all', 'install', 'about'] as HelpTab[]).map(k => (
          <button key={k} role="tab" aria-selected={tab === k && !(showResults && query)} className={tab === k && !(showResults && query) ? 'on' : ''}
            onClick={() => { setTab(k); setShowResults(false); setCurrent(null); if (k === 'all' && allChapter == null && screenChapter) setAllChapter(screenChapter.index); setScrollTo(null); bodyRef.current?.scrollTo(0, 0) }}>
            {k === 'screen' ? t.help.tabs.screen(t.app.pages[page]) : t.help.tabs[k]}
          </button>
        ))}
        {query && !showResults && <button className="hlp-back" onClick={() => setShowResults(true)}>{t.help.backToResults}</button>}
      </div>
      {content}
      <div className="hlp-foot">
        <span>{source && t.help.source(source)}</span>
        <span>{t.help.keys}</span>
      </div>
    </aside>
  )
}
