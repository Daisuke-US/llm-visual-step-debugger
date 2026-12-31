import { useEffect, useRef } from 'react'
import type { ModelDef } from '../engine/models'
import type { DownloadPlan } from '../engine/weights'
import { useT } from './i18n'

/** true when the app runs from `npm start` or `npm run dev` on this PC; false on a hosted copy such as GitHub Pages */
export const isLocalDev = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname)

export const REPO_URL = 'https://github.com/daisuke-us/llm-visual-step-debugger'

/** Size for the dialog, in decimal MB like the model cards (at least 1 MB). */
export const downloadMB = (bytes: number) => Math.max(1, Math.round(bytes / 1e6)).toLocaleString()

/** Asks before a model's files are downloaded from Hugging Face (they are not in public/models or in the browser cache). */
export function DownloadConfirm({ model, plan, onYes, onNo }: { model: ModelDef; plan: DownloadPlan; onYes: () => void; onNo: () => void }) {
  const t = useT()
  const tl = t.download
  const yes = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    yes.current?.focus()
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); onNo() } }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onNo])
  const mb = downloadMB(plan.bytes)
  const cmd = 'npm run download-model' + (model.id === 'gpt2' ? '' : ' -- ' + model.id)
  return (
    <div className="dlback">
      <div className="dlbox pn" role="dialog" aria-modal="true" aria-labelledby="dltitle">
        <p id="dltitle" className="dlt">{tl.title(model.name)}</p>
        <p>{tl.body(model.name, mb)}</p>
        <p className="dlrec">{isLocalDev
          ? tl.localTip(<code>{cmd}</code>, <code>public/models/{model.dir}/</code>)
          : tl.hostedTip(<a href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>)}</p>
        <p className="muted small">{tl.files(plan.files.join(', '))} {tl.onlyOnce}</p>
        <div className="dlbtns">
          <button className="bt" onClick={onNo}>{tl.no}</button>
          <button ref={yes} className="bt p" onClick={onYes}>{tl.yes(mb)}</button>
        </div>
      </div>
    </div>
  )
}
