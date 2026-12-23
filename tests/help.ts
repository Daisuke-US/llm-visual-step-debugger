// In-app help: the docs it shows parse into the same sections in every language, every page has its chapter,
// links between chapters resolve, and search finds sections (accents and case ignored) and marks the right letters.
import { readFileSync } from 'node:fs'
import { chapterOf, fold, highlightRuns, parseDoc, search, slugify, snippet, terms, type Doc } from '../src/ui/help/md'
import { PAGE_CHAPTER } from '../src/ui/help/chapters'

let failed = 0
function check(name: string, ok: boolean, detail?: unknown) {
  if (!ok) failed++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok || detail === undefined ? '' : ` (${JSON.stringify(detail)})`}`)
}

const read = (f: string) => parseDoc(readFileSync(new URL('../docs/' + f, import.meta.url), 'utf8'))
const LANGS = ['', '.es', '.zh-CN', '.ja']
for (const base of ['WindowDetail', 'MANUAL']) {
  const docs: [string, Doc][] = LANGS.map(l => [base + l + '.md', read(base + l + '.md')])
  const [, en] = docs[0]
  for (const [name, d] of docs.slice(1)) {
    check(`${name}: same headings as English`, d.sections.length === en.sections.length && d.sections.every((s, i) => s.level === en.sections[i].level),
      [d.sections.length, en.sections.length])
  }
  for (const [name, d] of docs) {
    // every #anchor link inside the doc points at a heading
    const slugs = new Set(d.sections.map(s => s.slug))
    const src = readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8')
    const bad = [...src.matchAll(/\]\(#([^)]+)\)/g)].map(m => decodeURIComponent(m[1])).filter(a => !slugs.has(a))
    check(`${name}: anchor links resolve`, bad.length === 0, bad.slice(0, 5))
    if (base === 'WindowDetail') {
      const missing = Object.entries(PAGE_CHAPTER).filter(([, n]) => !chapterOf(d, n)).map(([p]) => p)
      check(`${name}: every page has its chapter`, missing.length === 0, missing)
      const empty = Object.values(PAGE_CHAPTER).map(n => chapterOf(d, n)!).filter(c => c && c.treeEnd - c.start < 5).map(c => c.title)
      check(`${name}: chapters have content`, empty.length === 0, empty)
    }
  }
}

// parser details
const doc = parseDoc([
  '# Title', '', '## 1. One', 'Text **bold** and `code`.', '', '- a', '  - nested', '- b', '',
  '| A | B |', '| --- | --- |', '| x \\| y | z |', '', '```powershell', 'npm run dev', '```', '',
  '> [!WARNING]', '> Careful', '', '### 1-1. Sub', 'more', '## 2. Two', 'end',
].join('\n'))
check('sections and levels', doc.sections.map(s => s.level).join() === '1,2,3,2', doc.sections.map(s => s.level))
check('chapter subtree ends before the next chapter', doc.sections[1].treeEnd === doc.sections[3].start)
check('own text stops at the next heading', doc.sections[1].plain.includes('Careful') && !doc.sections[1].plain.includes('more'))
const kinds = doc.blocks.map(b => b.t).join()
check('block kinds', kinds === 'h,h,p,list,table,code,quote,h,p,h,p', kinds)
const list = doc.blocks.find(b => b.t === 'list')
check('nested list', list?.t === 'list' && list.items.length === 2 && list.items[0].children[0]?.t === 'list')
const table = doc.blocks.find(b => b.t === 'table')
check('escaped bar in a table cell', table?.t === 'table' && table.rows[0].length === 2)
const quote = doc.blocks.find(b => b.t === 'quote')
check('GitHub alert', quote?.t === 'quote' && quote.alert === 'warning')
check('GitHub slugs', slugify('6. 3D（アテンションテラス・KV スパイラル・フィルター）') === '6-3dアテンションテラスkv-スパイラルフィルター'
  && slugify('8. Análisis (Analysis)') === '8-análisis-analysis', slugify('8. Análisis (Analysis)'))

// search
check('terms are split at ASCII and ideographic spaces', terms('KV　Cache  x').join('|') === 'kv|cache|x')
check('accents and full-width letters fold', fold('Interrupción ＫＶ').s === 'interrupcion kv')
check('voiced marks stay', !fold('ブレーク').s.includes(fold('フ').s))
const es = read('WindowDetail.es.md')
check('search without accents finds accented words', search(es, 'interrupcion').length > 0 && search(es, 'interrupcion').length === search(es, 'interrupción').length)
const ja = read('WindowDetail.ja.md')
const hits = search(ja, 'ブレークポイント')
check('search finds breakpoints in the Japanese spec', hits.length >= 10, hits.length)
check('all terms must match', search(ja, 'ブレークポイント 存在しない言葉').length === 0)
check('title matches rank first', hits[0].section.title.includes('ブレークポイント'), hits[0].section.title)
const runs = highlightRuns('Una Interrupción aquí', terms('interrupcion'))
check('marks the accented word', runs.some(r => r.hit && r.s === 'Interrupción'), runs)
check('snippet shows the match', snippet('x '.repeat(200) + 'needle ' + 'y '.repeat(200), ['needle']).includes('needle'))

if (failed) { console.log(`${failed} failed`); process.exit(1) }
console.log('all passed')
