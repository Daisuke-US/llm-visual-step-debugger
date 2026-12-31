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
import { distillReport } from './distillExport'
import { log } from '../log'
import { whatIfReport } from './whatIfExport'
import { whereText } from './FormulaEdit'
import { en } from './i18n/en'
import { computeLabel, conditionsText } from './conditions'
import buildInfo from 'virtual:build-info'
import { deviceStore, gpuName } from '../engine/gpu/device'
import type { GenSettings } from '../engine/session'
import type { Cell } from './expExport'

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
    case 'whatif': {
      const tw = t.wi
      return whatIfReport(store, c, { where: (layer, heads) => whereText(t, layer, heads), edits: tw.csvEdits, tSweep: tw.sweepTitle, cValue: tw.csvValue, cFormula: tw.formula,
        reference: tw.refLabel, refName: store.wi ? tw.ref[store.wi.reference] : '', sweepKey: tw.csvSweepKey })
    }
    case 'distill': return store.dist ? distillReport(store.dist, c, t.dist.csv, store.distSent) : null
  }
}

function download(name: string, text: string) { downloadText(name, text, 'text/csv;charset=utf-8') }

/** Save a text as a file (the browser's download). */
export function downloadText(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** The settings of the Experiment page now (for "Copy conditions" when the tab has no result yet). */
export interface CurrentSettings { settings: GenSettings; tokens: number[]; useChat: boolean }

export function ExportBar({ store, model, current }: { store: ExperimentStore; model: ModelDef; current?: CurrentSettings }) {
  const t = useT()
  const [withInput, setWithInput] = useState(true)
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
  // CR009: the conditions of the result shown (or the settings now), English keys, to the clipboard
  const copyConditions = async () => {
    const rep = busy ? null : buildReport(store, tab, en, model)
    const st = deviceStore.state()
    const gpuChosen = deviceStore.choice() === 'gpu'
    const cur: [string, Cell][] = current
      ? [[en.csv.prompt + ': ' + en.csv.tokenCount, current.tokens.length], [en.csv.temperature, current.settings.temperature], [en.csv.topK, current.settings.topK || null],
        [en.csv.topP, current.settings.topP], [en.csv.seed, current.settings.seed], [en.csv.maxNew, current.settings.maxNewTokens]]
      : []
    // only "Switch off or scale parts" and "Steering" can run on the GPU; without a result, they would on the device picked now
    const device = tab !== 'off' && tab !== 'steer' ? undefined : !rep ? (gpuChosen ? 'gpu' : 'cpu') : (tab === 'off' ? store.result : store.steer)?.device
    const promptText = rep ? rep.prompt : ''
    const format = !model.chat ? null : rep ? (promptText.startsWith('<|im_start|>') ? 'chat' : 'raw') : current?.useChat ? 'chat' : 'raw'
    const text = conditionsText({
      heading: w.condHeading, app: buildInfo, model: model.name, format,
      compute: computeLabel(device), deviceSetting: gpuChosen ? 'GPU' + (st.kind === 'ready' ? ` (${gpuName(st.info)})` : '') : null,
      experiment: en.exp.tabs[tab], tab, fromResult: !!rep, includeInput: withInput,
    }, rep, cur, { tokens: en.csv.tokens, tokenIds: en.csv.tokenIds, tokenCount: en.csv.tokenCount })
    try {
      await navigator.clipboard.writeText(text)
      flash(w.condCopied)
      log.info('experiment', 'Experiment conditions copied', { tab, fromResult: !!rep, withInput })
    } catch (e) {
      log.warn('experiment', 'Copying the conditions failed', e)
      flash(w.copyFailed)
    }
  }
  const cov = tab === 'steer' ? store.steerCoverage() : null
  const n = store.expLog.length
  return (
    <span className="expexport" role="group" aria-label={w.label}>
      {note && <span className="muted small" role="status">{note}</span>}
      {cov && <span className="csvcov" id="steerCoverage" title={w.coverageTitle}>{w.coverage(cov.gen, cov.genTotal, cov.cmp, cov.cmpTotal)}
        {cov.cmp < cov.cmpTotal && <button className="bt small-bt" disabled={busy} onClick={() => store.loadAllSteerScores()} title={w.computeRestTitle}>{w.computeRest}</button>}</span>}
      <span title={ready ? w.saveTitle : w.noResult}><button className="bt" disabled={!ready} onClick={save}>⤓ {w.save}</button></span>
      <span title={ready ? w.copyTitle : w.noResult}><button className="bt" disabled={!ready} onClick={() => void copy()}>{w.copy}</button></span>
      <button className="bt" id="copyConditions" disabled={busy} onClick={() => void copyConditions()} title={w.copyCondTitle}>{w.copyCond}</button>
      <label className="condin" title={w.withInputTitle}><input type="checkbox" checked={withInput} onChange={e => setWithInput(e.target.checked)} />{w.withInput}</label>
      <span title={n ? w.logTitle : w.logEmpty}><button className="bt" disabled={!n} onClick={saveLog}>⤓ {w.log(n)}</button></span>
      {n > 0 && <button className={'bt' + (confirm ? ' warnbt' : '')} title={w.clearLogTitle} onClick={clear}>{confirm ? w.clearLogConfirm : w.clearLog}</button>}
    </span>
  )
}
