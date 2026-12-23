// Special tokens (<|endoftext|>, <|im_start|>, <|im_end|>, …) shown with a readable name next to the raw text,
// a dotted frame (not only a colour), and a tooltip with the ID and what the token means. The raw text and the ID
// stay as they are; CSV exports are unchanged.
import { decodeToken, isSpecial, showToken, stopIds } from '../engine/tokenizer'
import { useT, type Dict } from './i18n'

export type SpecialKind = 'endoftext' | 'imStart' | 'imEnd' | 'other'

const KNOWN: Record<string, SpecialKind> = { '<|endoftext|>': 'endoftext', '<|im_start|>': 'imStart', '<|im_end|>': 'imEnd' }

/** What kind of special token `id` is in the active tokenizer, or null for an ordinary token. */
export function specialKind(id: number): SpecialKind | null {
  if (!isSpecial(id)) return null
  return KNOWN[decodeToken(id)] ?? 'other'
}

/** Short label and tooltip text of a special token, or null for an ordinary token. */
export function specialInfo(sp: Dict['special'], id: number): { label: string; tip: string } | null {
  const k = specialKind(id)
  if (!k) return null
  const label = sp.label[k]
  const desc = sp.desc[k] + (stopIds().includes(id) ? ' ' + sp.stops : '')
  return { label, tip: sp.tip(showToken(id), id, label, desc) }
}

/**
 * A token's visible text. A special token gets a dotted frame, a small label (unless `noLabel`, for narrow cells)
 * and a tooltip; with `focusable` it can also be reached with Tab and shows the tooltip on focus (do not use it
 * inside a button).
 */
export function TokText({ id, noLabel, focusable }: { id: number; noLabel?: boolean; focusable?: boolean }) {
  const sp = useT().special
  const info = specialInfo(sp, id)
  if (!info) return <>{showToken(id)}</>
  return (
    <span className="sptok" title={info.tip} data-tip={focusable ? info.tip : undefined} tabIndex={focusable ? 0 : undefined} aria-label={info.tip}>
      {showToken(id)}{!noLabel && <small className="splab">{info.label}</small>}
    </span>
  )
}
