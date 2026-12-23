// EN | ES | 中文 | 日本語 switch for the UI language (header and Settings page).
import { setLang, useLang, useT, type Lang } from './i18n'
import { log } from '../log'

// Each label is written in its own language, so it reads the same whatever language is shown.
const CHOICES: [Lang, string, string][] = [['en', 'EN', 'English'], ['es', 'ES', 'Español'], ['zh', '中文', '简体中文'], ['ja', '日本語', '日本語']]

export function LangSwitch() {
  const lang = useLang()
  const t = useT()
  return (
    <span className="langsw" role="radiogroup" aria-label={t.lang.label} title={t.lang.title}>
      {CHOICES.map(([l, label, name]) => (
        <button key={l} id={'lang-' + l} role="radio" title={name} lang={l === 'zh' ? 'zh-Hans' : l} aria-checked={lang === l} className={lang === l ? 'on' : ''}
          onClick={() => { if (l !== lang) { log.info('ui', `Language: ${l}`); setLang(l) } }}>{label}</button>
      ))}
    </span>
  )
}
