// Checks how an answer field maps to a token (src/ui/answerToken.ts) with the GPT-2 tokenizer.
import { answerToken } from '../src/ui/answerToken'
import { encode } from '../src/engine/tokenizer'

const P = 'The Eiffel Tower is in the city of'
const cases: [string, string, boolean, number | null][] = [
  ['Paris', P, false, encode(' Paris')[0]],
  [' Paris', P, false, encode(' Paris')[0]],
  ['Tokyo', P, false, encode(' Tokyo')[0]],
  ['Paris', P + ' ', false, encode('Paris')[0]],
  ['Paris', P, true, encode('Paris')[0]],
  ['', P, false, null],
  ['  ', P, false, null],
]
let failures = 0
for (const [s, prompt, chat, want] of cases) {
  const got = answerToken(s, prompt, chat)
  const ok = got === want
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${JSON.stringify(s)} after ${JSON.stringify(prompt.slice(-6))}${chat ? ' (chat)' : ''} → ${got} (expected ${want})`)
}
console.log(failures ? `\n${failures} answer check(s) failed` : '\nall answer checks passed')
process.exit(failures ? 1 : 0)
