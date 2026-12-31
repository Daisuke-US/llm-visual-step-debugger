import { useEffect, useRef } from 'react'
import type { FileCheck, ModelSafetyError } from '../engine/integrity'
import type { ModelDef } from '../engine/models'
import type { LoadedModel } from '../engine/weights'
import { isLocalDev } from './DownloadConfirm'
import { useT, type Dict } from './i18n'

/** ✓ verified, ! unregistered or × blocked; nothing while no file has been checked. */
export function SafetyBadge({ checks, blocked = false }: { checks: FileCheck[]; blocked?: boolean }) {
  const ts = useT().safety
  if (blocked) return <span className="safety bad" title={ts.blockedHint}>× {ts.blocked}</span>
  if (!checks.length) return null
  return checks.every(c => c.status === 'verified')
    ? <span className="safety good" title={ts.verifiedHint}>✓ {ts.verified}</span>
    : <span className="safety warn" title={ts.unregisteredHint}>! {ts.unregistered}</span>
}

export const unregisteredReason = (ts: Dict['safety'], c: FileCheck) => ts.reasons[c.reason ?? 'unlisted']

/** Asks before a well-formed file of unknown origin is used. The safe answer has the focus. */
export function UnregisteredConfirm({ model, onUse, onCancel }: { model: LoadedModel; onUse: () => void; onCancel: () => void }) {
  const ts = useT().safety
  const no = useRef<HTMLButtonElement>(null)
  const cancel = useRef(onCancel)
  cancel.current = onCancel
  useEffect(() => {
    no.current?.focus()
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); cancel.current() } }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [])
  const unsure = model.checks.filter(c => c.status === 'unregistered')
  const main = unsure[unsure.length - 1]
  return (
    <div className="dlback">
      <div className="dlbox pn" role="alertdialog" aria-modal="true" aria-labelledby="sftitle" aria-describedby="sfbody">
        <p id="sftitle" className="dlt">{ts.askTitle(model.source)} <SafetyBadge checks={unsure} /></p>
        <p id="sfbody">{unregisteredReason(ts, main)}</p>
        <p className="dlrec">{ts.askTrust}</p>
        <dl className="safetyfacts">
          {main.sha256 && <><dt>SHA-256</dt><dd><code>{main.sha256}</code></dd></>}
          <dt>{ts.structure}</dt><dd>{ts.structureOk}</dd>
          <dt>{ts.numbers}</dt><dd>{ts.numbersOk}</dd>
        </dl>
        <div className="dlbtns">
          <button className="bt" onClick={onUse}>{ts.use}</button>
          <button ref={no} className="bt p" onClick={onCancel}>{ts.cancel}</button>
        </div>
      </div>
    </div>
  )
}

/** Why a file was refused, and how to replace it with the published one. */
export function BlockedPanel({ error, model, onRetry, onReloadFresh }: { error: ModelSafetyError; model: ModelDef; onRetry: () => void; onReloadFresh: () => void }) {
  const ts = useT().safety
  const { expected, actual, expectedBytes, actualBytes } = error.detail
  const otherSize = expectedBytes !== actualBytes // then the SHA-256 was not computed
  const cmd = `npm run download-model -- ${model.id} --replace`
  return (
    <div className="blocked" role="alert">
      <p className="blockedt">× {ts.blockedTitle}</p>
      <p>{ts.why[error.code](error.detail)}</p>
      {error.code === 'fingerprint-mismatch' && (
        <dl className="safetyfacts">
          <dt>{ts.expected}</dt><dd>{otherSize ? ts.bytes(expectedBytes.toLocaleString()) : <code>{expected}</code>}</dd>
          <dt>{ts.actual}</dt><dd>{otherSize ? ts.bytes(actualBytes.toLocaleString()) : <code>{actual}</code>}</dd>
        </dl>
      )}
      <p className="muted">{error.source === 'local' ? (isLocalDev ? ts.fixLocal(<code>{cmd}</code>) : ts.fixHosted)
        : error.source === 'cache' ? ts.fixCache : error.source === 'hf' ? ts.fixDownload : ts.fixPicked}</p>
      {error.source === 'cache' ? <button className="bt" onClick={onReloadFresh}>{ts.deleteAndReload}</button>
        : <button className="bt" onClick={onRetry}>{error.source === 'picked' ? ts.loadPublished(model.name) : ts.retry}</button>}
    </div>
  )
}
