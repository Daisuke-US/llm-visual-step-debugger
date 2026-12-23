// Token chips coloured by what each token is in a chat: special token, role name, system / user message, answer.
import { isSpecial, showToken } from '../engine/tokenizer'
import { roleCounts, type TokenRole } from '../engine/chat'
import { useT } from './i18n'

/** class names for one token chip */
export function chipClass(id: number, role: TokenRole | undefined): string {
  if (isSpecial(id)) return ' special'
  return role ? ' r-' + role : ''
}

/**
 * Legend for the chip colours; only roles that occur are listed. With `counts` (Home) each role shows how many
 * tokens it has, followed by the total the model reads as input (the generated answer is not part of it).
 */
export function RoleLegend({ roles, ids, counts }: { roles: TokenRole[] | null; ids: number[]; counts?: boolean }) {
  const t = useT()
  const has = new Set<TokenRole>(roles ?? [])
  if (ids.some(isSpecial)) has.add('special')
  const order: TokenRole[] = ['special', 'format', 'system', 'user', 'assistant']
  const shown = order.filter(r => has.has(r))
  const n = counts ? roleCounts(ids, roles) : null
  if (!shown.length && !n) return null
  return (
    <span className="legend" id={n ? 'role-counts' : undefined}>
      {shown.map(r => (
        <span key={r} className={'lg' + (r === 'special' ? ' special' : ' r-' + r)} data-role={r}
          title={n ? t.roleCount.tip(t.roles[r], n.counts[r] ?? 0) : undefined}>
          {t.roles[r]}{n && <b className="lgn">{n.counts[r] ?? 0}</b>}
        </span>
      ))}
      {n && <span className="lg total" data-role="total" title={t.roleCount.totalTip}>{t.roleCount.total}<b className="lgn">{n.total}</b></span>}
    </span>
  )
}

/** A read-only row of token chips (Home preview). `className` adds classes, e.g. a height cap. */
export function TokenChips({ ids, roles, className }: { ids: number[]; roles: TokenRole[] | null; className?: string }) {
  const t = useT()
  return (
    <div className={'chips' + (className ? ' ' + className : '')}>
      {ids.map((id, i) => (
        <span key={i} className={'chip' + chipClass(id, roles?.[i])} title={roles?.[i] ? t.roles[isSpecial(id) ? 'special' : roles[i]] : undefined}>
          <b>{showToken(id)}</b><small>{id}</small>
        </span>
      ))}
    </div>
  )
}
