// ⓘ next to a value (CR007): hover or focus shows a one-line definition; a click opens the help at its section.
import { useT } from './i18n'
import { MEASURES, MEASURES_SECTION, openHelpAt, type Measure } from './help/helpLink'

export function Info({ k }: { k: Measure }) {
  const t = useT()
  const d = t.defs[k]
  return (
    <button type="button" className="infobtn" data-measure={k} aria-label={t.defs.open(d.name)} title={`${d.name}: ${d.line}\n${t.defs.click}`}
      onClick={e => { e.stopPropagation(); openHelpAt(MEASURES_SECTION, MEASURES.indexOf(k)) }}>ⓘ</button>
  )
}
