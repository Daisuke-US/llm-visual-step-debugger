// Checks the ChatML chat template (src/engine/chat.ts) and the stop tokens of a chat tokenizer, without any download.
// Uses the small test tokenizer with <|im_start|> and <|im_end|> added as special tokens, like SmolLM2-Instruct's.
// (The real template is compared with Hugging Face's apply_chat_template in tests/compare.ts.)
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { decode, encode, isSpecial, setTokenizer, stopIds, tokenizerFromJson } from '../src/engine/tokenizer'
import { chatRoles, chatText, chatTokens, roleCounts, rolesWithAnswer } from '../src/engine/chat'

const json = JSON.parse(readFileSync(join(import.meta.dirname, 'data/tiny-tokenizer.json'), 'utf8'))
const n = Object.keys(json.model.vocab).length
const START = n, END = n + 1
json.added_tokens = [...json.added_tokens,
  { id: START, content: '<|im_start|>', special: true }, { id: END, content: '<|im_end|>', special: true }]
setTokenizer(tokenizerFromJson('tiny-chat', JSON.stringify(json), ['<|im_end|>', '<|endoftext|>']))

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${!ok && detail ? '\n     ' + detail : ''}`)
}

const input = { system: 'You are a helpful assistant', user: 'What is 2 + 2?' }
const text = chatText(input)
check('template text', text === '<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n', JSON.stringify(text))

const { ids, roles } = chatTokens(input)
check('decodes back to the template text', decode(ids) === text)
check('one role per token', roles.length === ids.length)
check('three <|im_start|> and two <|im_end|> tokens', ids.filter(i => i === START).length === 3 && ids.filter(i => i === END).length === 2)
check('special tokens are marked special', ids.every((id, i) => (id === START || id === END) === (roles[i] === 'special')))
check('prompt ends with <|im_start|>assistant\\n', ids[ids.length - 1] !== END && decode(ids.slice(ids.lastIndexOf(START))) === '<|im_start|>assistant\n')

const textOf = (role: string) => decode(ids.filter((_, i) => roles[i] === role))
check('system tokens = the system message', textOf('system') === input.system, JSON.stringify(textOf('system')))
check('user tokens = the user message', textOf('user') === input.user, JSON.stringify(textOf('user')))
check('format tokens = role names and line breaks', textOf('format') === 'system\n\nuser\n\nassistant\n', JSON.stringify(textOf('format')))
check('no answer tokens in the prompt', !roles.includes('assistant'))

// per-role counts shown in Home's legend (CR020): they add up to the number of input tokens
const rc = roleCounts(ids, roles)
const sum = Object.values(rc.counts).reduce((a, b) => a + (b ?? 0), 0)
check('role counts add up to the input length', rc.total === ids.length && sum === ids.length, JSON.stringify(rc))
check('role counts: 5 special tokens, system/user = their messages', rc.counts.special === 5
  && rc.counts.system === encode(input.system).length && rc.counts.user === encode(input.user).length && !rc.counts.assistant, JSON.stringify(rc))
const raw = roleCounts(encode(input.user), null)
check('raw text: only the total', raw.total === encode(input.user).length && Object.keys(raw.counts).length === 0, JSON.stringify(raw))
const rawSpecial = roleCounts([...encode('Hi'), 0], null)
check('raw text: a typed special token still counts as special', rawSpecial.counts.special === 1 && rawSpecial.total === encode('Hi').length + 1)

// generated tokens: the answer, then <|im_end|> (special)
const answer = [...encode('Four.'), END]
const all = rolesWithAnswer(roles, answer)
check('generated tokens are the answer, the stop token is special', all.slice(ids.length).every((r, i) => r === (i === answer.length - 1 ? 'special' : 'assistant')))
// roles of a whole chat typed by hand (raw text) come out the same
check('chatRoles on the full sequence', JSON.stringify(chatRoles([...ids, ...answer])) === JSON.stringify(all))

check('stop tokens: <|im_end|> first, then <|endoftext|>', JSON.stringify(stopIds()) === JSON.stringify([END, 0]), JSON.stringify(stopIds()))
check('<|endoftext|> is special, plain text is not', isSpecial(0) && !encode('cat').some(isSpecial))

// a plain tokenizer (no stop list given) still stops at <|endoftext|>
setTokenizer(tokenizerFromJson('tiny', readFileSync(join(import.meta.dirname, 'data/tiny-tokenizer.json'), 'utf8')))
check('default stop token is <|endoftext|>', JSON.stringify(stopIds()) === '[0]')

console.log(failures ? `\n${failures} chat check(s) failed` : '\nall chat checks passed')
process.exit(failures ? 1 : 0)
