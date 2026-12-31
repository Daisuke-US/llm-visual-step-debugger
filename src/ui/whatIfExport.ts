// Export of the "What if" tab.
//
// 1. The human report (Experiment CSV / clipboard, see expExport.ts): the same four blocks as the other tabs.
// 2. The analysis export, for programs: a JSON file (schema_version; the source to restore a run from) and flat CSV
//    tables made from it. Keys are English and fixed, numbers are not rounded (shortest text that gives the same
//    number back), indices are 0-based unless the key says 1based, tokens carry their id, raw text, display text and
//    bytes. A number that is not finite is written as an empty cell (null in JSON) and the row's status says why.
import buildInfo from 'virtual:build-info'
import { decode, decodeToken, showToken, tokenBytes } from '../engine/tokenizer'
import { editSpec, scopeBlocks, type EditScope } from '../engine/formulaOps'
import { KL_FLOOR, SCHEMA_VERSION, SWEEP_NAME, type InsideRow, type SweepResult, type WhatIfResult } from '../engine/whatIf'
import type { ModelDef } from '../engine/models'
import type { ExperimentStore } from './experiment'
import { num, promptItems, scoreRows, settingsItems, stamp, type Cell, type Ctx, type Report, type Table } from './expExport'
import { opInfo } from './opinfo'

// ---------- human report ----------

/** One edit as text: "Block 3 · Softmax: A = softmax( s / 2 )". */
function editText(store: ExperimentStore, e: WhatIfResult['edits'][number], whereOf: (layer: EditScope, heads?: number[]) => string): string {
  const cfg = store.weights.config
  const spec = editSpec(e.kind, cfg.arch, cfg)
  const where = whereOf(e.layer, e.heads)
  return `${where ? where + ' · ' : ''}${opInfo(e.kind, cfg.arch).title}: ${spec ? `${spec.lhs} ${e.expr}${spec.rhs ? ' ' + spec.rhs : ''}` : e.expr}`
}

export interface WiWords { where: (layer: EditScope, heads?: number[]) => string; edits: string; tSweep: string; cValue: string; cFormula: string; reference: string; refName: string; sweepKey: (n: number) => string }

export function whatIfReport(store: ExperimentStore, c: Ctx, ww: WiWords): Report | null {
  const r = store.wi, sw = store.wiSweep
  if (!r && !sw) return null
  const { w, tok } = c
  const tables: Table[] = []
  let output: [string, Cell][] = [], base = '', changed = '', key = '', change = '', changeItems: [string, Cell][] = []
  let prompt: number[] = [], settings = r?.settings ?? sw!.settings.settings
  if (r) {
    prompt = r.prompt
    const texts = r.edits.map(e => editText(store, e, ww.where))
    change = `${ww.edits}: ${texts.join(' | ')}`
    changeItems = texts.map((x, i) => [`${ww.edits} ${i + 1}`, x])
    changeItems.push([ww.reference, ww.refName])
    const meanKL = r.scores.reduce((a, s) => a + s.kl, 0) / (r.scores.length || 1)
    base = tok.decode(r.base.ids); changed = r.edit ? tok.decode(r.edit.ids) : ''
    output = [[w.outBase, base], [w.outChanged, changed], [w.firstDiff, !r.edit ? null : r.firstDiff < 0 ? w.none : r.firstDiff + 1], [w.meanKL, num(meanKL)]]
    key = `${w.meanKL} ${meanKL.toFixed(4)}`
    if (r.scores.length) tables.push({
      title: w.tPerToken,
      columns: [w.cStep, w.cTokenId, w.cToken, w.cPBase, w.cPChanged, w.cPDiff, w.cKL, w.cTopBase, w.cTopBaseP, w.cTopChanged, w.cTopChangedP],
      rows: scoreRows(r.scores, tok),
    })
  }
  if (sw) {
    prompt = prompt.length ? prompt : sw.settings.prompt
    settings = r?.settings ?? sw.settings.settings
    tables.push({
      title: ww.tSweep, columns: [ww.cValue, ww.cFormula, w.cKL, w.cTopBase, w.cTopBaseP, w.cPChanged, w.cTopChanged, w.cTopChangedP, w.firstDiff],
      rows: sw.points.map(p => [num(p.value), p.expr, num(p.kl), tok.show(p.topBase), num(p.pTopBase), num(p.pTopBaseEdited), p.topEdit >= 0 ? tok.show(p.topEdit) : null, num(p.pTopEdit),
        p.firstDiff === undefined ? null : p.firstDiff < 0 ? w.none : p.firstDiff + 1]),
    })
    if (!r) { change = ww.sweepKey(sw.points.length); key = change }
  }
  return {
    tab: 'whatif', at: c.at, model: c.model, prompt: tok.decode(prompt),
    input: [...promptItems(w.prompt, prompt, tok, w), ...settingsItems(settings, w)],
    change, changeItems, output, base, changed, key, tables,
  }
}

// ---------- analysis export ----------

export type AnalysisTable = 'next_token' | 'inside' | 'generation' | 'sweep'

type Val = string | number | boolean | null

/** Numbers unrounded (null when not finite). */
const n = (v: number): number | null => (Number.isFinite(v) ? v : null)
const hex = (id: number) => Array.from(tokenBytes(id), b => b.toString(16).padStart(2, '0')).join('')
/** A token in four forms: id (the key), raw text (decoded alone, leading space kept), display text, UTF-8 bytes. */
const token = (id: number, prefix = 'token') => ({ [`${prefix}_id`]: id, [`${prefix}_raw`]: decodeToken(id), [`${prefix}_display`]: showToken(id), [`${prefix}_bytes_hex`]: hex(id) })

/** Run ids: one per finished run of the tab, kept with the result. */
const runIds = new WeakMap<object, string>()
function runId(x: object, at: Date): string {
  let id = runIds.get(x)
  if (!id) {
    id = `${stamp(at).replace(/[-: ]/g, '')}-${Math.random().toString(36).slice(2, 8)}`
    runIds.set(x, id)
  }
  return id
}

function nextTokenRows(r: WhatIfResult, rid: string): Record<string, Val>[] {
  return r.scores.map((s, i) => {
    const bt = s.baseTop[0], at = s.ablTop[0]
    return {
      run_id: rid, condition_id: 'c0', reference_sequence: r.reference, generated_index_0based: i, position_0based: r.prompt.length + i,
      ...token(s.target), p_original: n(s.pBase), p_edited: n(s.pAbl), p_delta: n(s.pAbl - s.pBase),
      kl_original_to_edited_nats: n(s.kl), entropy_original_nats: n(s.entBase), entropy_edited_nats: n(s.entAbl),
      rank_original_1based: s.rankBase ?? null, rank_edited_1based: s.rankAbl ?? null,
      top_original_id: bt.id, top_original_raw: decodeToken(bt.id), p_top_original: n(bt.p),
      top_edited_id: at.id, top_edited_raw: decodeToken(at.id), p_top_edited: n(at.p),
    }
  })
}

function insideRows(r: WhatIfResult, rid: string): Record<string, Val>[] {
  return r.insideRows.map((x: InsideRow) => ({
    run_id: rid, condition_id: 'c0', reference_sequence: r.reference,
    generated_index_0based: x.pos >= r.prompt.length ? x.pos - r.prompt.length : null, position_0based: x.pos,
    operation: x.kind, block_0based: x.layer >= 0 ? x.layer : null, query_head_0based: x.head >= 0 ? x.head : null,
    reduction_axes: x.head >= 0 ? 'key_positions_0_to_position' : 'channels', n_values: x.n,
    cosine_similarity: x.cos === null ? null : n(x.cos), l2_original: n(x.l2Orig), l2_edited: n(x.l2Edit), l2_delta_norm: n(x.l2Delta), max_abs_delta: n(x.maxAbsDelta),
    mean_original: n(x.meanOrig), mean_edited: n(x.meanEdit), std_original: n(x.stdOrig), std_edited: n(x.stdEdit),
    min_original: n(x.minOrig), min_edited: n(x.minEdit), max_original: n(x.maxOrig), max_edited: n(x.maxEdit),
    status: x.cos === null ? 'zero_vector_no_cosine' : 'ok',
  }))
}

function generationRows(r: WhatIfResult, rid: string): Record<string, Val>[] {
  const rows: Record<string, Val>[] = []
  const add = (variant: string, out: { ids: number[]; probs: Float32Array[] }) =>
    out.ids.forEach((id, i) => rows.push({ run_id: rid, condition_id: 'c0', variant, generated_index_0based: i, position_0based: r.prompt.length + i, ...token(id), p_selected: n(out.probs[i]?.[id] ?? NaN) }))
  add('original', r.base)
  if (r.edit) add('edited', r.edit)
  return rows
}

function sweepRows(sw: SweepResult, rid: string): Record<string, Val>[] {
  return sw.points.map((p, i) => ({
    run_id: rid, sweep_id: rid, condition_id: `s${i}`, parameter_name: SWEEP_NAME, parameter_value: p.value, formula_edited: p.expr,
    kl_original_to_edited_nats: n(p.kl), entropy_original_nats: n(p.entBase), entropy_edited_nats: n(p.entAbl),
    ...token(p.topBase, 'top_original'), p_top_original: n(p.pTopBase), p_top_original_edited: n(p.pTopBaseEdited),
    top_edited_id: p.topEdit >= 0 ? p.topEdit : null, top_edited_raw: p.topEdit >= 0 ? decodeToken(p.topEdit) : null, p_top_edited: n(p.pTopEdit),
    edited_token_ids: p.ids ? p.ids.join(' ') : null,
    first_diff_generated_index_0based: p.firstDiff === undefined || p.firstDiff < 0 ? null : p.firstDiff,
    status: p.error ? `formula_not_finite_at_${p.error.layer >= 0 ? `block_${p.error.layer}_` : ''}${p.error.kind}` : 'ok',
  }))
}

/** The whole state of the tab's results: the restore source. */
export function analysisObject(store: ExperimentStore, model: ModelDef, at: Date): Record<string, unknown> | null {
  const r = store.wi, sw = store.wiSweep
  if (!r && !sw) return null
  const cfg = store.weights.config
  const prompt = r?.prompt ?? sw!.settings.prompt
  const s = r?.settings ?? sw!.settings.settings
  const editsOf = (list: { kind: WhatIfResult['edits'][number]['kind']; layer: EditScope; heads?: number[]; expr: string }[]) => list.map(e => {
    const spec = editSpec(e.kind, cfg.arch, cfg)
    return {
      operation: e.kind, scope: e.layer === 'all' ? 'all_blocks' : Array.isArray(e.layer) ? 'blocks' : e.layer >= 0 ? 'block' : 'outside_blocks',
      block_ids_0based: scopeBlocks(e.layer, cfg.nLayer),
      query_head_ids_0based: e.heads ?? null, formula_original: spec?.def ?? null, formula_edited: e.expr, variables: spec?.vars ?? [],
    }
  })
  return {
    schema_version: SCHEMA_VERSION,
    exported_at: at.toISOString(),
    app: { version: buildInfo.version, branch: buildInfo.branch, app_commit: buildInfo.commit, build_date: buildInfo.date },
    model: { id: model.id, name: model.name, repo: model.repo, arch: cfg.arch, n_layer: cfg.nLayer, n_head: cfg.nHead, n_kv_head: cfg.nKvHead, d_model: cfg.nEmbd, n_vocab: cfg.nVocab },
    device: 'cpu',
    prompt: { text: decode(prompt), token_ids: prompt, tokens: prompt.map((id, i) => ({ position_0based: i, ...token(id) })) },
    generation_settings: { temperature: s.temperature, top_k: s.topK, top_k_zero_means_off: true, top_p: s.topP, repetition_penalty: s.repetitionPenalty, seed: s.seed, max_new_tokens: s.maxNewTokens },
    score_temperature: 1,
    kl: { direction: 'original_to_edited', unit: 'nats', floor: KL_FLOOR },
    comparison: r ? {
      run_id: runId(r, at), condition_id: 'c0', reference_sequence: r.reference, inside_ops: r.inside,
      edits: editsOf(r.edits),
      status: r.error ? `formula_not_finite_at_${r.error.layer >= 0 ? `block_${r.error.layer}_` : ''}${r.error.kind}_while_${r.error.phase === 'generate' ? 'generating' : 'reading'}` : 'ok',
      reference_token_ids: r.refIds,
      generation: {
        original: { token_ids: r.base.ids, text: decode(r.base.ids), finish_reason: r.base.finishReason },
        edited: r.edit ? { token_ids: r.edit.ids, text: decode(r.edit.ids), finish_reason: r.edit.finishReason } : null,
        first_diff_generated_index_0based: r.edit && r.firstDiff >= 0 ? r.firstDiff : null,
      },
      next_token: nextTokenRows(r, runId(r, at)),
      inside: insideRows(r, runId(r, at)),
      generation_tokens: generationRows(r, runId(r, at)),
    } : null,
    sweep: sw ? {
      run_id: runId(sw, at), parameter_name: SWEEP_NAME, values: sw.settings.values, compares: sw.settings.generate ? 'next_token_and_generation' : 'next_token_after_prompt',
      edits: editsOf(sw.settings.entries.filter(e => e.on)), swept_edit_index_0based: sw.settings.entries.filter(e => e.on).findIndex(e => e.id === sw.settings.entryId),
      complete: sw.points.length === sw.settings.values.length,
      points: sweepRows(sw, runId(sw, at)),
    } : null,
  }
}

const fileStamp = (d: Date) => stamp(d).replace(/[-:]/g, '').replace(' ', '-')
const safe = (s: string) => s.replace(/[^A-Za-z0-9.-]+/g, '-')

export function analysisJson(store: ExperimentStore, model: ModelDef, at = new Date()): { name: string; text: string } | null {
  const o = analysisObject(store, model, at)
  return o ? { name: `lsd_whatif_${safe(model.name)}_${fileStamp(at)}.json`, text: JSON.stringify(o, null, 1) + '\n' } : null
}

/** A CSV cell for programs: numbers as they are, text quoted when needed (no spreadsheet escaping). */
function cell(v: Val): string {
  if (v === null) return ''
  if (typeof v === 'number' || typeof v === 'boolean') return String(v)
  return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v
}

export function rowsToCsv(rows: Record<string, Val>[]): string {
  if (!rows.length) return ''
  const keys = Object.keys(rows[0])
  return [keys.join(','), ...rows.map(r => keys.map(k => cell(r[k] ?? null)).join(','))].join('\n') + '\n'
}

export function analysisCsv(store: ExperimentStore, model: ModelDef, table: AnalysisTable, at = new Date()): { name: string; text: string } | null {
  const r = store.wi, sw = store.wiSweep
  const rows = table === 'sweep' ? (sw ? sweepRows(sw, runId(sw, at)) : null)
    : !r ? null : table === 'next_token' ? nextTokenRows(r, runId(r, at)) : table === 'inside' ? insideRows(r, runId(r, at)) : generationRows(r, runId(r, at))
  return rows ? { name: `lsd_whatif_${table}_${safe(model.name)}_${fileStamp(at)}.csv`, text: rowsToCsv(rows) } : null
}
