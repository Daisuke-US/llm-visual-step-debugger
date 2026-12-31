// The top bar's "Defaults / Changed (N)", the list of changed conditions it opens (with the reset) and the notice that
// earlier settings were restored at start-up (CR021). The list itself comes from changes.ts.
import { useEffect, useRef, useState } from 'react'
import type { Change } from './changes'
import { useT } from './i18n'

export function ConditionsChip({ count, onOpen }: { count: number; onOpen: () => void }) {
  const tc = useT().chg
  return (
    <button id="conditions" className={'chgchip' + (count ? ' on' : '')} title={tc.chipTitle} aria-haspopup="dialog" onClick={onOpen}>
      {count ? tc.changed(count) : tc.defaults}
    </button>
  )
}

interface DialogProps {
  changes: Change[]
  model: string
  /** the device the model is computed on, as the top bar shows it */
  compute: string
  onReset: () => void
  onClose: () => void
}

/** The changed conditions as a table. The reset asks once more under the list, so what goes back is in view. */
export function ConditionsDialog({ changes, model, compute, onReset, onClose }: DialogProps) {
  const t = useT()
  const tc = t.chg
  const [step, setStep] = useState<'list' | 'ask' | 'done'>('list')
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const back = document.activeElement as HTMLElement | null
    return () => back?.focus()
  }, [])
  // the focus stays in the dialog, so the page behind it gets no step keys
  useEffect(() => { box.current?.focus() }, [step])
  const onKeyDown = (e: React.KeyboardEvent) => {
    e.stopPropagation()
    if (e.key === 'Escape') { e.preventDefault(); onClose() }
    if (e.key !== 'Tab') return
    const stops = [...box.current!.querySelectorAll<HTMLElement>('button, summary')]
    const at = stops.indexOf(document.activeElement as HTMLElement)
    if (e.shiftKey ? at <= 0 : at === stops.length - 1) { e.preventDefault(); stops[e.shiftKey ? stops.length - 1 : 0]?.focus() }
  }
  return (
    <div className="dlback" onKeyDown={onKeyDown} onMouseDown={e => { if (e.target === e.currentTarget) onClose() }}>
      <div ref={box} tabIndex={-1} className="dlbox pn chgbox" role="dialog" aria-modal="true" aria-labelledby="chgtitle">
        <p id="chgtitle" className="dlt">{tc.title}: {changes.length ? tc.changed(changes.length) : tc.defaults}</p>
        <p className="muted">{tc.modelLine(model)} · {compute}</p>
        {step === 'done' && <p className="chgdone" role="status">✓ {tc.done}</p>}
        {changes.length === 0
          ? <p>{tc.none}</p>
          : (
            <div className="chgscroll">
              <table className="chgtable">
                <thead><tr><th>{tc.colName}</th><th>{tc.colDef}</th><th>{tc.colCur}</th><th>{tc.colScope}</th></tr></thead>
                <tbody>
                  {changes.map(c => (
                    <tr key={c.id} data-change={c.id}>
                      <th scope="row">{c.name}</th>
                      <td data-label={tc.colDef}><span className="chgval" title={c.def}>{c.def}</span></td>
                      <td data-label={tc.colCur}>
                        <span className="chgval cur" title={c.cur}>{c.cur}</span>
                        {c.text !== undefined && <details><summary>{tc.showText}</summary><div className="chgtext">{c.text}</div></details>}
                      </td>
                      <td data-label={tc.colScope}><span className={'chgscope ' + c.scope}>{tc.scopes[c.scope]}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        {step === 'ask' && changes.length > 0 && (
          <div className="dlrec">
            <p><b>{tc.ask(changes.length, model)}</b></p>
            <p>{tc.kept}</p>
            <p>{tc.nextRun}</p>
          </div>
        )}
        <div className="dlbtns">
          {step === 'ask' && changes.length > 0
            ? <>
              <button className="bt" onClick={() => setStep('list')}>{tc.cancel}</button>
              <button id="chgYes" className="bt p" onClick={() => { onReset(); setStep('done') }}>{tc.yes}</button>
            </>
            : <>
              {changes.length > 0 && <button id="chgReset" className="bt" onClick={() => setStep('ask')}>↺ {tc.reset}</button>}
              <button className="bt p" onClick={onClose}>{tc.close}</button>
            </>}
        </div>
      </div>
    </div>
  )
}

/** How long the start-up notice stays (ms); it waits while the mouse or the focus is on it. */
const NOTICE_MS = 8000

export function RestoredNotice({ count, onDetails, onClose }: { count: number; onDetails: () => void; onClose: () => void }) {
  const tc = useT().chg
  const [hold, setHold] = useState(false)
  const close = useRef(onClose)
  close.current = onClose
  useEffect(() => {
    if (hold) return
    const id = setTimeout(() => close.current(), NOTICE_MS)
    return () => clearTimeout(id)
  }, [hold])
  return (
    <div className="popwarn chgnotice" role="status" onMouseEnter={() => setHold(true)} onMouseLeave={() => setHold(false)} onFocus={() => setHold(true)} onBlur={() => setHold(false)}>
      <span>{tc.restored(count)}</span>
      <button className="bt small-bt" onClick={onDetails}>{tc.details}</button>
      <button className="bt small-bt" aria-label={tc.close} onClick={onClose}>✕</button>
    </div>
  )
}
