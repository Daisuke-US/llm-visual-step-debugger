// Sampling study (Experiment page): the same prompt generated many times with up to three sampling settings, to see
// what the Debugger's single draw hides: how often each first token is drawn compared with its probability, how many
// different texts come out, and where the runs branch apart.
//
// Run s of a setting uses seed s (1, 2, 3, …) and the same sampling code as the Debugger, so the Debugger opened with
// that setting and seed writes the same text (on the CPU; a GPU pass can round differently and, rarely, draw another
// token). A setting at temperature 0 always writes the same text, so it is generated once and repeated.
//
// Speed: the model's logits depend only on the tokens, never on the sampling settings, so the prompt is run once and
// every run starts from a copy of it (copyPrefix) and only computes its own new tokens.

import { buildDistribution, mulberry32, type LanguageModel, type SampleInfo } from './model'
import { createModel } from './session'
import { stopIds } from './tokenizer'
import type { Weights } from './weights'
import { drive, type Control } from './compare'

/** One column of settings: what the Debugger's sampling uses (Home's generation settings without length and seed). */
export interface SampleColumn {
  temperature: number
  topK: number
  topP: number
  repetitionPenalty: number
}

export interface SamplingSettings {
  prompt: number[]
  columns: SampleColumn[]
  /** runs per column (seeds 1 … runs) */
  runs: number
  /** new tokens per run (a run also ends at a stop token or the context limit) */
  length: number
}

export type Finish = 'limit' | 'stop' | 'context'

export interface SampleRun {
  seed: number
  /** generated tokens, including the stop token when there is one */
  ids: number[]
  finish: Finish
}

/** Identical texts of one column, most frequent first. */
export interface OutputGroup {
  ids: number[]
  count: number
  seeds: number[]
}

/** A node of the branching tree of one column: the token, how many runs went through it, and the next tokens. */
export interface TreeNode {
  id: number
  count: number
  depth: number
  children: TreeNode[]
}

export interface ColumnResult {
  col: SampleColumn
  /** the distribution the first token is drawn from (after the repetition penalty, temperature, top-k and top-p) */
  first: SampleInfo
  /** how many runs drew each first token */
  firstCounts: Map<number, number>
  runs: SampleRun[]
  groups: OutputGroup[]
  /** distinct-2: different pairs of neighbouring tokens ÷ all pairs (null when the texts are too short) */
  distinct2: number | null
  meanLength: number
  /** root (the prompt, id −1) of the branching tree */
  tree: TreeNode
}

export interface SamplingResult {
  settings: SamplingSettings
  /** the model's own logits after the prompt (temperature 1, no penalty), for the temperature slider */
  logits: Float32Array
  columns: ColumnResult[]
  ms: number
}

const same = (a: SampleColumn, b: SampleColumn) =>
  a.temperature === b.temperature && a.topK === b.topK && a.topP === b.topP && a.repetitionPenalty === b.repetitionPenalty

/** distinct-2 of a set of texts: different neighbouring token pairs ÷ all pairs (Li et al. 2016). */
export function distinct2(texts: number[][]): number | null {
  const seen = new Set<string>()
  let total = 0
  for (const t of texts) for (let i = 0; i + 1 < t.length; i++) { seen.add(t[i] + ',' + t[i + 1]); total++ }
  return total ? seen.size / total : null
}

/** Identical token sequences grouped, most frequent first (ties: the smaller first seed first). */
export function groupOutputs(runs: SampleRun[]): OutputGroup[] {
  const map = new Map<string, OutputGroup>()
  for (const r of runs) {
    const k = r.ids.join(',')
    const g = map.get(k)
    if (g) { g.count++; g.seeds.push(r.seed) } else map.set(k, { ids: r.ids, count: 1, seeds: [r.seed] })
  }
  return [...map.values()].sort((a, b) => b.count - a.count || a.seeds[0] - b.seeds[0])
}

/** The prefix tree of the runs: children sorted by count (most travelled first). */
export function buildTree(runs: SampleRun[]): TreeNode {
  const root: TreeNode = { id: -1, count: runs.length, depth: 0, children: [] }
  for (const r of runs) {
    let n = root
    for (const id of r.ids) {
      let c = n.children.find(x => x.id === id)
      if (!c) { c = { id, count: 0, depth: n.depth + 1, children: [] }; n.children.push(c) }
      c.count++
      n = c
    }
  }
  const sort = (n: TreeNode) => { n.children.sort((a, b) => b.count - a.count); n.children.forEach(sort) }
  sort(root)
  return root
}

/** Generate one run from a copy of the prompt run. */
async function oneRun(weights: Weights, base: LanguageModel, s: SamplingSettings, col: SampleColumn, seed: number, ctl: Control): Promise<SampleRun> {
  const { prompt, length } = s
  const m = createModel(weights)
  m.copyPrefix(base, prompt.length - 1)
  const rng = mulberry32(seed)
  const stops = stopIds()
  const settings = { temperature: col.temperature, topK: col.topK, topP: col.topP, repetitionPenalty: col.repetitionPenalty }
  const ids: number[] = []
  let feed = [prompt[prompt.length - 1]]
  let finish: Finish = 'limit'
  while (ids.length < length) {
    if (m.T + feed.length > m.cfg.nCtx) { finish = 'context'; break }
    const id = await drive(m.forward(feed, ids.length, settings, rng), ctl)
    ids.push(id)
    if (stops.includes(id)) { finish = 'stop'; break }
    feed = [id]
  }
  return { seed, ids, finish }
}

/** The whole study: every column × every seed. `onColumn` sees the result grow (one column at a time). */
export async function sampleAll(weights: Weights, s: SamplingSettings, ctl: Control, onColumn?: (r: SamplingResult) => void): Promise<SamplingResult> {
  const t0 = performance.now()
  if (!s.prompt.length) throw new Error('The prompt is empty')
  if (s.prompt.length >= weights.config.nCtx) throw new Error('Context limit reached')
  const base = createModel(weights)
  ctl.onProgress?.('Running the prompt', 0, 1)
  await drive(base.forward(s.prompt, 0, { temperature: 0, topK: 0, topP: 1 }, mulberry32(0)), ctl)
  const logits = Float32Array.from(base.lastLogits!)
  const r: SamplingResult = { settings: s, logits, columns: [], ms: 0 }
  for (let c = 0; c < s.columns.length; c++) {
    const col = s.columns[c]
    const phase = `Sampling with setting ${String.fromCharCode(65 + c)}`
    const first = buildDistribution(logits, col, s.prompt)
    // a column with the same settings as an earlier one gives the same runs
    const twin = r.columns.find(x => same(x.col, col))
    let runs: SampleRun[]
    if (twin) runs = twin.runs
    else if (col.temperature <= 0) {
      // greedy: every seed writes the same text
      ctl.onProgress?.(phase, 0, 1)
      const one = await oneRun(weights, base, s, col, 1, ctl)
      runs = Array.from({ length: s.runs }, (_, i) => ({ ...one, seed: i + 1 }))
    } else {
      runs = []
      for (let i = 0; i < s.runs; i++) {
        ctl.onProgress?.(phase, i, s.runs)
        runs.push(await oneRun(weights, base, s, col, i + 1, ctl))
      }
    }
    const firstCounts = new Map<number, number>()
    for (const x of runs) if (x.ids.length) firstCounts.set(x.ids[0], (firstCounts.get(x.ids[0]) ?? 0) + 1)
    r.columns.push({
      col, first, firstCounts, runs, groups: groupOutputs(runs), distinct2: distinct2(runs.map(x => x.ids)),
      meanLength: runs.reduce((a, x) => a + x.ids.length, 0) / (runs.length || 1), tree: buildTree(runs),
    })
    r.ms = performance.now() - t0
    onColumn?.(r)
  }
  r.ms = performance.now() - t0
  return r
}

/**
 * Probabilities of the first token at another temperature, from the logits of the prompt run (no new run): the
 * `k` most likely tokens and what the rest add up to. Temperature 0 puts everything on the top token.
 */
export function atTemperature(logits: Float32Array, temperature: number, ids: number[]): { probs: number[]; rest: number } {
  let m = -Infinity
  for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i]
  if (temperature <= 0) {
    const probs: number[] = ids.map(id => (logits[id] === m ? 1 : 0))
    return { probs, rest: 1 - probs.reduce((a, b) => a + b, 0) }
  }
  let z = 0
  for (let i = 0; i < logits.length; i++) z += Math.exp((logits[i] - m) / temperature)
  const probs = ids.map(id => Math.exp((logits[id] - m) / temperature) / z)
  return { probs, rest: Math.max(0, 1 - probs.reduce((a, b) => a + b, 0)) }
}
