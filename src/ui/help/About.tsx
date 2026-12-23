// "About this app" in the help: version and running code, copyright, license (with the full text and the extra permission for content creators), source code, official accounts, a note
// on commercial use (English UI only), the pull-request policy (Issues only), and the third-party software, models and fonts (the same list as THIRD_PARTY_NOTICES.md).
import { useState } from 'react'
import build from 'virtual:build-info'
import pkgText from '../../../package.json?raw'
import { useLang, useT } from '../i18n'
import { REPO_URL } from './docs'

const COPYRIGHT = 'Copyright (c) 2026 Daisuke-US'
const LICENSE_NAME = 'PolyForm Noncommercial License 1.0.0'
const LICENSE_URL = 'https://polyformproject.org/licenses/noncommercial/1.0.0'

/** Licenses of the runtime dependencies in package.json. Keep in step with THIRD_PARTY_NOTICES.md. */
const LIB_LICENSES: Record<string, { license: string; url: string }> = {
  react: { license: 'MIT', url: 'https://github.com/facebook/react' },
  'react-dom': { license: 'MIT', url: 'https://github.com/facebook/react' },
  three: { license: 'MIT', url: 'https://github.com/mrdoob/three.js' },
  'js-tiktoken': { license: 'MIT', url: 'https://github.com/dqbd/tiktoken' },
}
const MODELS = [
  { name: 'GPT-2 small (OpenAI, 2019)', license: 'MIT', url: 'https://huggingface.co/openai-community/gpt2' },
  { name: 'SmolLM2-135M-Instruct (Hugging Face, 2024)', license: 'Apache License 2.0', url: 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct' },
]
// Official X and YouTube accounts. Placeholders until the accounts exist: a value that is not an https URL is shown as
// plain text, and scripts/export-public.mjs refuses to export while a placeholder is left. README (4 languages) has the same line.
const OFFICIAL_ACCOUNTS = [
  { name: 'X', url: 'https://x.com/LLMStepDebugger' },
  { name: 'YouTube', url: 'https://www.youtube.com/@LLMStepDebugger' },
]
const FONTS = [
  { name: 'Figtree', license: 'SIL OFL 1.1', url: 'https://fonts.google.com/specimen/Figtree' },
  { name: 'JetBrains Mono', license: 'SIL OFL 1.1', url: 'https://fonts.google.com/specimen/JetBrains+Mono' },
]

// A note on commercial use and transfer of rights. Shown only when the UI is in English (the owner's decision), so it is
// not translated. The details are to be published from April 2027.
const COMMERCIAL_NOTE = 'Commercial licensing and transfer of rights: details are planned to be published from April 2027.'

const deps = (JSON.parse(pkgText) as { dependencies?: Record<string, string> }).dependencies ?? {}

export function About() {
  const t = useT()
  const lang = useLang()
  const a = t.help.about
  const [licenseText, setLicenseText] = useState<string | null>(null)
  const [showLicense, setShowLicense] = useState(false)
  const ext = (href: string, label: string) => <a href={href} target="_blank" rel="noopener noreferrer">{label}</a>

  const toggleLicense = () => {
    setShowLicense(s => !s)
    if (licenseText == null) import('../../../LICENSE?raw').then(m => setLicenseText(m.default), () => setLicenseText(''))
  }

  return (
    <div className="hlp-about">
      <h2 className="hlp-h hlp-h1">LLM Visual Step Debugger</h2>
      <table className="hlp-kv"><tbody>
        <tr><th>{a.version}</th><td className="mn">{build.version || '—'}</td></tr>
        <tr><th>{a.running}</th><td><span className="mn">{[build.branch, build.commit, build.date].filter(Boolean).join(' · ') || '—'}</span> <span className="muted small">{a.runningNote}</span></td></tr>
        <tr><th>{a.copyright}</th><td>{COPYRIGHT}</td></tr>
        <tr><th>{a.license}</th><td>
          {ext(LICENSE_URL, LICENSE_NAME)}
          <p className="muted small">{a.licenseSummary}</p>
          <p className="small">{a.creatorsNote}</p>
          <p className="small">{a.researchNote}</p>
          <button className="lnk" aria-expanded={showLicense} onClick={toggleLicense}>{showLicense ? a.hideLicense : a.showLicense}</button>
        </td></tr>
        <tr><th>{a.source}</th><td>{ext(REPO_URL, REPO_URL.replace('https://', ''))}</td></tr>
        <tr><th>{a.official}</th><td>
          {OFFICIAL_ACCOUNTS.map((o, i) => <span key={o.name}>{i > 0 && ' · '}{o.name} {o.url.startsWith('https://') ? ext(o.url, o.url.replace(/^https:\/\/(www\.)?/, '')) : <span className="mn muted">{o.url}</span>}</span>)}
          <p className="muted small">{a.officialNote}</p>
        </td></tr>
      </tbody></table>
      {showLicense && <pre className="hlp-license">{licenseText ?? '…'}</pre>}

      {lang === 'en' && <p className="small">{COMMERCIAL_NOTE}</p>}

      <h3 className="hlp-h hlp-h2">{a.contribTitle}</h3>
      <p>{a.contribText}</p>
      <p>{ext(REPO_URL + '/issues', a.issuesLink)}</p>

      <h3 className="hlp-h hlp-h2">{a.thirdParty}</h3>
      <p className="muted small">{a.thirdPartyNote}</p>
      <div className="hlp-table"><table>
        <thead><tr><th>{a.colName}</th><th>{a.colLicense}</th></tr></thead>
        <tbody>
          <tr className="grp"><td colSpan={2}>{a.libraries}</td></tr>
          {Object.entries(deps).map(([name, ver]) => (
            <tr key={name}><td>{LIB_LICENSES[name] ? ext(LIB_LICENSES[name].url, `${name} ${ver}`) : `${name} ${ver}`}</td><td>{LIB_LICENSES[name]?.license ?? '—'}</td></tr>
          ))}
          <tr className="grp"><td colSpan={2}>{a.models}</td></tr>
          {MODELS.map(m => <tr key={m.name}><td>{ext(m.url, m.name)}</td><td>{m.license}</td></tr>)}
          <tr className="grp"><td colSpan={2}>{a.fonts}</td></tr>
          {FONTS.map(f => <tr key={f.name}><td>{ext(f.url, f.name)}</td><td>{f.license}</td></tr>)}
        </tbody>
      </table></div>
      <p>{ext(REPO_URL + '/blob/main/THIRD_PARTY_NOTICES.md', a.noticesLink)}</p>
    </div>
  )
}
