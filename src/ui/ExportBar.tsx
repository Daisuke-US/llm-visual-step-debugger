// Export of the Experiment page (in the tab row): the result of the tab shown as CSV or as a table on the clipboard,
// and the experiment log (one row per finished run) as CSV. See expExport.ts for the file layout.
import { useEffect, useRef, useState } from 'react'
import { decode, showToken } from '../engine/tokenizer'
import type { ModelDef } from '../engine/models'
import type { ExperimentStore, ExpTab } from './experiment'
import { useT, type Dict } from './i18n'
import {
  attrReport, dirReport, fileName, koReport, sinkReport, inductReport, logHeader, logRow, occlReport, offReport, patchReport, reportRows, steerReport, toCsv, toTsv, trajReport,
  type Ctx, type Report,
} from './expExport'
import { factReport, posReport } from './factPosExport'
import { sampleReport, tokensReport } from './sampExport'
import { log } from '../log'

/** The report of the last run of a tab, or null when the tab has no result yet. */
export function buildReport(store: ExperimentStore, tab: ExpTab, t: Dict, model: ModelDef, at = new Date()): Report | null {
  const c: Ctx = {
    w: t.csv, tabs: t.exp.tabs, tok: { decode, show: showToken }, model: model.name, at,
    ablationText: () => '',
  }
  switch (tab) {
    case 'off': {
      const r = store.result
      if (!r) return null
      c.ablationText = () => (r.ablation.empty ? t.csv.none : (r.ablation.onlyOff ? t.exp.off : t.exp.changed)(r.ablation.summary(Infinity, t.ablation)))
      return offReport(r, c)
    }
    case 'steer': return store.steer ? steerReport(store.steer, store.steerText, store.steerScores, c) : null
    case 'patch': return store.patch ? patchReport(store.patch, c) : null
    case 'attr': return store.attr ? attrReport(store.attr, c) : null
    case 'induct': return store.induct ? inductReport(store.induct, store.inductOff, c) : null
    case 'occl': return store.occl ? occlReport(store.occl, c) : null
    case 'traj': return store.traj ? trajReport(store.traj, c) : null
    case 'fact': return store.fact ? factReport(store.fact, store.factAttr, c, t.fact.csv, t.fact.kinds, store.weights.config.nLayer) : null
    case 'pos': return posReport(store.posWord, store.posOrder, c, t.pos.csv)
    case 'headko': return store.ko && store.ko.runs === store.ko.total ? koReport(store.ko, store.koAttr, c) : null
    case 'sink': return store.sink ? sinkReport(store.sink, c) : null
    case 'dir': {
      const o = store.opts
      return store.dir ? dirReport(store.dir, store.dirTestResult, { a: o.dirNameA.trim() || 'A', b: o.dirNameB.trim() || 'B' }, store.dirSel, c) : null
    }
    case 'sample': return store.samp ? sampleReport(store.samp, c) : null
    case 'tokens': return tokensReport(store.tokVar, store.tokSplit, c)
  }
}

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function ExportBar({ store, model }: { store: ExperimentStore; model: ModelDef }) {
  const t = useT()
  const w = t.csv
  const tab = store.opts.tab
  const [note, setNote] = useState('')
  const [confirm, setConfirm] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const flash = (s: string) => {
    setNote(s)
    if (timer.current) clearTimeout(timer.current)
    timer.current = setTimeout(() => { setNote(''); setConfirm(false) }, 2500)
  }
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current) }, [])

  // every finished run adds a row to the log (also when it finished while this page was not shown)
  useEffect(() => {
    if (store.finished <= store.logged) return
    store.logged = store.finished
    const r = buildReport(store, store.finishedTab, t, model)
    if (r) store.addLog(logRow(r, t.exp.tabs[store.finishedTab]))
  }, [store.finished]) // eslint-disable-line react-hooks/exhaustive-deps

  const busy = store.running
  const ready = !busy && buildReport(store, tab, t, model) !== null
  const rows = () => {
    const r = buildReport(store, tab, t, model)
    return r ? reportRows(r, w, t.exp.tabs[tab]) : null
  }
  const save = () => {
    const x = rows()
    if (!x) return
    const name = fileName(tab, model.name, new Date())
    download(name, toCsv(x))
    log.info('experiment', 'Result saved as CSV', { tab, rows: x.length, file: name })
  }
  const copy = async () => {
    const x = rows()
    if (!x) return
    try {
      await navigator.clipboard.writeText(toTsv(x))
      flash(w.copied)
    } catch (e) {
      log.warn('experiment', 'Copying the result failed', e)
      flash(w.copyFailed)
    }
  }
  const saveLog = () => {
    const n = store.expLog.length
    if (!n) return
    const name = fileName('log', model.name, new Date())
    download(name, toCsv([logHeader(w), ...store.expLog]))
    log.info('experiment', 'Experiment log saved as CSV', { rows: n, file: name })
  }
  const clear = () => {
    if (!confirm) { setConfirm(true); flash(''); return }
    setConfirm(false)
    store.clearLog()
  }
  const n = store.expLog.length
  return (
    <span className="expexport" role="group" aria-label={w.label}>
      {note && <span className="muted small" role="status">{note}</span>}
      <span title={ready ? w.saveTitle : w.noResult}><button className="bt" disabled={!ready} onClick={save}>⤓ {w.save}</button></span>
      <span title={ready ? w.copyTitle : w.noResult}><button className="bt" disabled={!ready} onClick={() => void copy()}>{w.copy}</button></span>
      <span title={n ? w.logTitle : w.logEmpty}><button className="bt" disabled={!n} onClick={saveLog}>⤓ {w.log(n)}</button></span>
      {n > 0 && <button className={'bt' + (confirm ? ' warnbt' : '')} title={w.clearLogTitle} onClick={clear}>{confirm ? w.clearLogConfirm : w.clearLog}</button>}
    </span>
  )
}
