// "Copy conditions" of the Experiment page (CR009): the conditions of the result shown, as plain text with one
// `key: value` per line and English keys, for a lesson note or a video description. Only the heading follows the UI
// language. Nothing is sent anywhere: the text goes to the clipboard.
import type { Cell, Report } from './expExport'
import type { JobDevice } from '../engine/compare'

export interface CondInfo {
  /** localized heading, e.g. "Experiment conditions" */
  heading: string
  app: { version: string; branch: string; commit: string; date: string }
  model: string
  /** 'chat' or 'raw' (null when the model has no chat template) */
  format: 'chat' | 'raw' | null
  /** where the result was computed (computeLabel), and the device chosen in Settings when it is the GPU */
  compute: string
  deviceSetting: string | null
  /** English name of the tab, and its id */
  experiment: string
  tab: string
  /** true: conditions of the result shown; false: no result yet, so the settings now */
  fromResult: boolean
  includeInput: boolean
}

/** The `compute` value: a result made before the device was recorded, and every CPU-only study, ran on the CPU. */
export function computeLabel(device: JobDevice | undefined): string {
  return device === 'gpu' ? 'GPU' : device === 'fallback' ? 'CPU (the GPU failed)' : 'CPU'
}

const cell = (c: Cell) => (c === null ? '' : String(c)).replace(/\r?\n/g, '\\n')

/**
 * The text. `report` is the tab's report built with the ENGLISH dictionary (so the keys are English), or null when
 * the tab has no result; `current` are the settings now (used when there is no result).
 * `inputLabels` are the English labels of the prompt items (the prompt text, its tokens and token ids), left out
 * when includeInput is false (the token count stays).
 */
export function conditionsText(info: CondInfo, report: Report | null, current: [string, Cell][], inputKeys: { tokens: string; tokenIds: string; tokenCount: string }): string {
  const lines: string[] = [`# ${info.heading}`]
  const kv = (k: string, v: Cell) => lines.push(`${k}: ${cell(v)}`)
  kv('app_version', info.app.version)
  kv('commit', info.app.commit + (info.app.branch ? ` (${info.app.branch})` : ''))
  kv('build_date', info.app.date)
  kv('model', info.model)
  if (info.format) kv('prompt_format', info.format)
  kv('compute', info.compute)
  if (info.deviceSetting) kv('debugger_device_setting', info.deviceSetting)
  kv('experiment', `${info.experiment} (${info.tab})`)
  kv('conditions_of', info.fromResult ? 'result shown' : 'current settings (no result yet)')
  const items = report ? report.input : current
  // a prompt item is a label L that also has "L: number of tokens"
  const promptLabels = new Set(items.map(([k]) => k).filter(k => k.endsWith(': ' + inputKeys.tokenCount)).map(k => k.slice(0, -(': '.length + inputKeys.tokenCount.length))))
  for (const [k, v] of items) {
    if (!info.includeInput && (promptLabels.has(k) || k.endsWith(': ' + inputKeys.tokens) || k.endsWith(': ' + inputKeys.tokenIds))) continue
    kv(k, v)
  }
  if (report) {
    if (report.change) kv('Change', report.change)
    for (const [k, v] of report.changeItems) kv(k, v)
  }
  return lines.join('\n') + '\n'
}
