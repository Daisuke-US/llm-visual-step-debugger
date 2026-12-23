// Checks the non-ASCII clean-up used by the link under the warning on Home.
import { toAscii } from '../src/ui/asciiClean'

let failed = 0
const eq = (got: string, want: string, what: string) => {
  if (got !== want) { failed++; console.error(`FAIL ${what}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`) }
}

eq(toAscii('Plain ASCII stays\n\tthe same ~!'), 'Plain ASCII stays\n\tthe same ~!', 'ascii untouched')
eq(toAscii('2017 – 2024 — now'), '2017 - 2024 - now', 'dashes')
eq(toAscii('it’s ‘quoted’ “twice”'), 'it\'s \'quoted\' "twice"', 'quotes')
eq(toAscii('wait…'), 'wait...', 'ellipsis')
eq(toAscii('a b c　d'), 'a b c d', 'spaces')
eq(toAscii('café niño Ａｂｃ１'), 'cafe nino Abc1', 'accents and full-width')
eq(toAscii('Straße'), 'Strasse', 'sharp s')
eq(toAscii('Hello 日本語 world 🙂!'), 'Hello world !', 'deleted')
eq(toAscii('a  b 日本 c'), 'a  b c', 'only spaces left by a deletion are merged')
eq(toAscii('日本 start'), 'start', 'deleted at the start')
eq(toAscii('ﬁne'), 'fine', 'ligature')
for (const s of ['– — ’ “ ” … 日本 🙂 é', 'x️​y']) {
  const out = toAscii(s)
  if (/[^\x00-\x7F]/.test(out)) { failed++; console.error(`FAIL output still has non-ASCII: ${JSON.stringify(out)}`) }
}

if (failed) { console.error(`${failed} asciiClean check(s) failed`); process.exit(1) }
console.log('asciiClean: all checks passed')
