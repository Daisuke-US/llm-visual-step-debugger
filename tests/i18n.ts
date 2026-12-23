// UI language: every dictionary has the same shape as English, engine messages are translated, the first-visit language
// is English unless another language was chosen, and ablation summaries use the dictionary's words.
import { en, type Dict } from '../src/ui/i18n/en'
import { ja } from '../src/ui/i18n/ja'
import { zh } from '../src/ui/i18n/zh'
import { es } from '../src/ui/i18n/es'
import { initialLang } from '../src/ui/i18n'
import { Ablation } from '../src/engine/ablation'

let failed = 0
function check(name: string, ok: boolean, detail?: unknown) {
  if (!ok) failed++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok || detail === undefined ? '' : ` (${JSON.stringify(detail)})`}`)
}

/** Paths where the two dictionaries differ in shape (missing key, other type, other array length). Function signatures are checked by TypeScript. */
function diff(a: unknown, b: unknown, path = ''): string[] {
  if (typeof a !== typeof b) return [`${path}: ${typeof a} vs ${typeof b}`]
  if (typeof a === 'function') return []
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return [`${path}: array length`]
    return a.flatMap((x, i) => diff(x, b[i], `${path}[${i}]`))
  }
  if (a instanceof RegExp) return String(a) === String(b) ? [] : [`${path}: regexp ${a} vs ${b}`]
  if (a && typeof a === 'object') {
    const ka = Object.keys(a).sort(), kb = Object.keys(b as object).sort()
    const out = ka.filter(k => !kb.includes(k)).map(k => `${path}.${k}: missing`).concat(kb.filter(k => !ka.includes(k)).map(k => `${path}.${k}: extra`))
    return out.concat(ka.filter(k => kb.includes(k)).flatMap(k => diff((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`)))
  }
  return []
}
const OTHERS: [string, Dict][] = [['ja', ja], ['zh', zh], ['es', es]]
for (const [name, dict] of OTHERS) {
  const d = diff(en, dict)
  check(`${name} has the same keys as en`, d.length === 0, d.slice(0, 10))
  // every op with an English text has a translated one
  for (const arch of ['gpt2', 'llama'] as const) {
    const missing = Object.keys(en.ops[arch]).filter(k => !dict.ops[arch][k as keyof typeof en.ops.gpt2]?.explain)
    check(`${name} ops.${arch}: every op is explained`, missing.length === 0, missing)
  }
  // every engine message the app can show is translated (only file names stay as they are)
  for (const msg of ['Context limit reached', 'Reading local file', 'Final norm', 'Block 3', 'Reached the 20-token limit (raise "Max output tokens" on Home for more)', 'The edited formula gave a value that is not a number (NaN or ∞) at block 5 gelu', 'The edited formula gave a value that is not a number (NaN or ∞) at logits'])
    check(`${name} translates engine "${msg}"`, dict.engine(msg) !== msg, dict.engine(msg))
}

// engine messages (src/engine/session.ts, compare.ts, weights.ts, sources.ts)
const engine: [string, string][] = [
  ['Reached the 20-token limit (raise "Max output tokens" on Home for more)', '上限の 20 トークンに達しました（もっと生成するにはホームの「最大出力トークン数」を増やしてください）'],
  ['Reached the 10-token limit', '上限の 10 トークンに達しました'],
  ['Context limit reached', 'コンテキストの上限に達しました'],
  ['End of turn: the model wrote <|im_end|>', 'ターン終了: モデルが <|im_end|> を出力しました'],
  ['End-of-text token <|endoftext|>', 'テキスト終了トークン <|endoftext|>'],
  ['Stop token <|im_end|>', '停止トークン <|im_end|>'],
  ['Reading local file', 'ローカルファイルを読み込み中'],
  ['Reading browser cache', 'ブラウザキャッシュから読み込み中'],
  ['Downloading from Hugging Face', 'Hugging Face からダウンロード中'],
  ['Loading GPT-2 small', 'GPT-2 small を読み込み中'],
  ['Reading model.safetensors', 'model.safetensors を読み込み中'],
  ['local file (public/models)', 'ローカルファイル (public/models)'],
  ['browser cache', 'ブラウザキャッシュ'],
  ['Unmodified model', '元のモデルで生成中'],
  ['some-file.safetensors', 'some-file.safetensors'],
  ['The edited formula gave a value that is not a number (NaN or ∞) at block 5 gelu', '書き換えた数式が数でない値（NaN または ∞）を出したので止めました（ブロック 5 の gelu）'],
  ['The edited formula gave a value that is not a number (NaN or ∞) at logits', '書き換えた数式が数でない値（NaN または ∞）を出したので止めました（logits）'],
]
for (const [from, to] of engine) {
  check(`engine "${from}"`, ja.engine(from) === to, ja.engine(from))
  check(`engine "${from}" stays English`, en.engine(from) === from)
}

check('nothing saved → English', initialLang(null) === 'en')
check('saved ja → Japanese', initialLang('ja') === 'ja')
check('saved en → English', initialLang('en') === 'en')
check('saved zh → Chinese', initialLang('zh') === 'zh')
check('saved es → Spanish', initialLang('es') === 'es')
check('unknown saved value → English', initialLang('fr') === 'en')

const a = Ablation.of({ heads: [[9, 6], [9, 9]], mlp: [5] })
check('summary in English (default)', a.summary() === 'heads 9.6, 9.9 · MLP of block 5', a.summary())
check('summary with en words', a.summary(6, en.ablation) === 'heads 9.6, 9.9 · MLP of block 5', a.summary(6, en.ablation))
check('summary with ja words', a.summary(6, ja.ablation) === 'ヘッド 9.6, 9.9 · MLP: ブロック 5', a.summary(6, ja.ablation))
check('empty summary in ja', Ablation.none.summary(6, ja.ablation) === 'なし')
check('summary with zh words', a.summary(6, zh.ablation) === '头 9.6, 9.9 · MLP：块 5', a.summary(6, zh.ablation))
const mixed = Ablation.none.toggleHead(9, 6, 0.5).toggleHead(9, 9)
check('mixed summary marks off heads in ja', mixed.summary(6, ja.ablation) === 'ヘッド 9.6 ×0.5, 9.9 オフ', mixed.summary(6, ja.ablation))
check('mixed summary marks off heads in es', mixed.summary(6, es.ablation) === 'cabezas 9.6 ×0.5, 9.9 desact.', mixed.summary(6, es.ablation))
check('summary with es words', a.summary(6, es.ablation) === 'cabezas 9.6, 9.9 · MLP del bloque 5', a.summary(6, es.ablation))
check('zh engine message', zh.engine('Reached the 10-token limit') === '已达到 10 个 token 的上限', zh.engine('Reached the 10-token limit'))
check('es engine message', es.engine('Block 4') === 'Bloque 4', es.engine('Block 4'))

if (failed) { console.log(`${failed} failed`); process.exit(1) }
console.log('all i18n checks passed')
