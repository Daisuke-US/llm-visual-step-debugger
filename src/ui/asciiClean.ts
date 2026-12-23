// Turns text into plain ASCII for the "clean up" link under the non-ASCII warning on Home.
// Lookalikes become their ASCII twin (– — → -, ’ → ', “ ” → ", … → ..., no-break space → space, é → e,
// full-width Ａ → A); anything with no ASCII twin (Japanese, emoji, …) is deleted.

const LOOKALIKES: Record<string, string> = {
  '‐': '-', '‑': '-', '‒': '-', '–': '-', '—': '-', '―': '-', '−': '-', 'ー': '-', '－': '-',
  '‘': "'", '’': "'", '‚': "'", '‛': "'", '′': "'", '´': "'", 'ʼ': "'",
  '“': '"', '”': '"', '„': '"', '‟': '"', '″': '"', '«': '"', '»': '"',
  '•': '*', '·': '*', '×': 'x', '÷': '/',
  '、': ',', '。': '.', '「': '"', '」': '"',
  'ß': 'ss', 'æ': 'ae', 'Æ': 'AE', 'œ': 'oe', 'Œ': 'OE', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L',
}

/** Maps one character to ASCII, or to '' when it has none. */
function charToAscii(ch: string): string {
  if (ch <= '\x7F') return ch
  const mapped = LOOKALIKES[ch]
  if (mapped !== undefined) return mapped
  if (/\s/u.test(ch)) return ' ' // no-break, thin, ideographic spaces …
  // NFKD splits é into e + accent, … into ..., Ａ into A; keep it only if everything left is ASCII
  const plain = ch.normalize('NFKD').replace(/\p{M}/gu, '')
  return /^[\x00-\x7F]+$/.test(plain) ? plain : ''
}

/** Plain-ASCII copy of `text`. A deleted word leaves one space, not two ("a 日本 b" → "a b"). */
export function toAscii(text: string): string {
  let out = ''
  let deleted = false // something was deleted since the last kept character
  for (const ch of text) {
    const a = charToAscii(ch)
    if (a === '') { deleted = true; continue }
    if (deleted && a === ' ' && (out === '' || out.endsWith(' '))) continue
    out += a
    deleted = false
  }
  return out
}
