// Checks the tokenizer.json BPE (src/engine/bpe.ts, used for SmolLM2) against the Hugging Face tokenizers library.
// tests/data/tiny-tokenizer.json is a small tokenizer with the same settings as SmolLM2's (digits split one by one,
// byte-level BPE, <|endoftext|> = 0) and the ids Hugging Face gave for each test string (scripts/tokenizer_fixture.py).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { tokenizerFromJson } from '../src/engine/tokenizer'

const text = readFileSync(join(import.meta.dirname, 'data/tiny-tokenizer.json'), 'utf8')
const cases = JSON.parse(text).test_cases as { text: string; ids: number[] }[]
const tk = tokenizerFromJson('tiny', text)
let failures = 0
for (const c of cases) {
  const mine = tk.encode(c.text)
  const ok = mine.length === c.ids.length && mine.every((v, i) => v === c.ids[i])
  const round = tk.decode(mine) === c.text
  if (!ok || !round) failures++
  console.log(`${ok && round ? 'ok  ' : 'FAIL'} ${JSON.stringify(c.text.slice(0, 36)).padEnd(40)} ${ok ? `${mine.length} ids` : `mine ${JSON.stringify(mine)}\n     hf   ${JSON.stringify(c.ids)}`}${round ? '' : ' (decode does not give the text back)'}`)
}
if (tk.eot !== 0) { failures++; console.log(`FAIL end-of-text id ${tk.eot}, expected 0`) }
console.log(failures ? `\n${failures} tokenizer check(s) failed` : '\nall tokenizer checks passed')
process.exit(failures ? 1 : 0)
