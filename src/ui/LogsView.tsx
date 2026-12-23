import { useMemo, useState, useSyncExternalStore } from 'react'
import { logStore, formatEntry, type Level } from '../log'
import { useT } from './i18n'

const LEVELS: Level[] = ['debug', 'info', 'warn', 'error']
const COLOR: Record<Level, string> = { debug: 'var(--am)', info: 'var(--at)', warn: 'var(--Y)', error: 'var(--R)' }

export function LogsView() {
  useSyncExternalStore(logStore.subscribe, logStore.version)
  const tl = useT().logs
  const [show, setShow] = useState<Level>('debug')
  const [q, setQ] = useState('')
  const [msg, setMsg] = useState('')
  const all = logStore.entries()
  const order = LEVELS.indexOf(show)
  const list = useMemo(
    () => all.filter(e => LEVELS.indexOf(e.level) >= order && (!q || formatEntry(e).toLowerCase().includes(q.toLowerCase()))).slice(-1500),
    [all, all.length, order, q], // eslint-disable-line react-hooks/exhaustive-deps
  )
  /** a level or text filter is on: the shown entries can be saved on their own */
  const filtered = order > 0 || q !== ''
  const shownText = () => list.map(formatEntry).join('\n')
  const download = (text: string, suffix = '') => {
    const blob = new Blob([text + '\n'], { type: 'text/plain' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `llm-step-debugger-${Date.now()}${suffix}.log`
    a.click()
    URL.revokeObjectURL(a.href)
  }
  const copy = async (text: string) => {
    try { await navigator.clipboard.writeText(text); setMsg(tl.copied) } catch { setMsg(tl.copyFailed) }
    setTimeout(() => setMsg(''), 2000)
  }
  return (
    <div style={{ display: 'grid', gridTemplateRows: 'auto minmax(0,1fr)', height: '100%' }}>
      <div className="toolbar">
        <span className="muted">{tl.recordLevel}</span>
        {LEVELS.map(l => <button key={l} className={'bt' + (logStore.level() === l ? ' on' : '')} onClick={() => logStore.setLevel(l)}>{l}</button>)}
        <span className="sep" />
        <span className="muted">{tl.show}</span>
        <select id="logShow" value={show} onChange={e => setShow(e.target.value as Level)}>
          {LEVELS.map(l => <option key={l} value={l}>{tl.andAbove(l)}</option>)}
        </select>
        <input id="logFilter" value={q} onChange={e => setQ(e.target.value)} placeholder={tl.filter} />
        <button className="bt" id="logCopyAll" onClick={() => copy(logStore.text())}>{tl.copyAll}</button>
        <button className="bt" id="logDownloadAll" onClick={() => download(logStore.text())}>{tl.download}</button>
        {filtered && <>
          <button className="bt" id="logCopyShown" disabled={!list.length} title={tl.shownTitle} onClick={() => copy(shownText())}>{tl.copyShown(list.length)}</button>
          <button className="bt" id="logDownloadShown" disabled={!list.length} title={tl.shownTitle} onClick={() => download(shownText(), '-filtered')}>{tl.downloadShown(list.length)}</button>
        </>}
        <button className="bt" onClick={() => logStore.clear()}>{tl.clear}</button>
        <span className="status">{msg || tl.status(list.length, all.length)}</span>
      </div>
      <div className="pn" style={{ margin: 10, overflow: 'auto', fontFamily: 'JetBrains Mono, monospace', fontSize: 12, lineHeight: 1.6 }}>
        {list.length === 0 && <div className="muted">{tl.none}</div>}
        {list.map((e, i) => (
          <div key={i} style={{ color: COLOR[e.level], whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{formatEntry(e)}</div>
        ))}
      </div>
    </div>
  )
}
