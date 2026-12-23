// The data behind the 3D page (KV cache and attention), on small random-weight models of both architectures:
// the attention row shown at each debugger step, the cached keys and values, and the meters.
// Run: npm run test:kv3d
import { Weights, type Tensor, type ModelConfig } from '../src/engine/weights'
import { Session } from '../src/engine/session'
import { snapshot, attentionRow, headRows, mixValues, rowAt, kvBytesPerToken, keyReads, contextLevel, formatBytes, softmaxDone, attnCalc, CALC_SHIFT_ABOVE } from '../src/engine/kv3d'
import { makeEdit } from '../src/engine/formulaOps'
import { Ablation } from '../src/engine/ablation'
import { topIndices, valueShares, blockRows } from '../src/engine/attn2d'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const close = (a: number, b: number, tol = 1e-5) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b))

let seed = 11
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400

function gpt2(): Weights {
  const d = 128
  const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < 2; l++) {
    t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  return new Weights(t)
}

function llama(): Weights {
  const d = 64, hd = 16, nH = 4, nKv = 2, ff = 96
  const t: Tensor[] = [T('embed_tokens.weight', [V, d]), T('norm.weight', [d])]
  for (let l = 0; l < 2; l++) {
    const P = (s: string) => `layers.${l}.${s}`
    t.push(T(P('input_layernorm.weight'), [d]), T(P('self_attn.q_proj.weight'), [nH * hd, d]), T(P('self_attn.k_proj.weight'), [nKv * hd, d]),
      T(P('self_attn.v_proj.weight'), [nKv * hd, d]), T(P('self_attn.o_proj.weight'), [d, nH * hd]), T(P('post_attention_layernorm.weight'), [d]),
      T(P('mlp.gate_proj.weight'), [ff, d]), T(P('mlp.up_proj.weight'), [ff, d]), T(P('mlp.down_proj.weight'), [d, ff]))
  }
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 128 })
}

const prompt = [11, 42, 7, 300, 5]
const settings = { maxNewTokens: 3, temperature: 0, topK: 0, topP: 1, seed: 1 }

/** Step until the current op is (layer, kind) of the current token. */
function stepTo(s: Session, layer: number, kind: string) {
  for (let i = 0; i < 2000; i++) { s.stepInto(); const c = s.current; if (c && c.layer === layer && c.kind === kind) return }
  throw new Error(`never reached ${layer}:${kind}`)
}

/** The query vector of head h at position i, read from the model's own buffers (after RoPE in Llama). */
function queryOf(s: Session, l: number, i: number, h: number): Float32Array {
  const m = s.model as unknown as { cfg: ModelConfig; layers: { qkv: { row(i: number): Float32Array }; rope?: { row(i: number): Float32Array } }[] }
  const hd = m.cfg.headDim
  const L = m.layers[l]
  const row = L.rope ? L.rope.row(i) : L.qkv.row(i)
  return row.subarray(h * hd, (h + 1) * hd)
}

function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const s = new Session(w, prompt, settings)
  const m = s.model
  const nH = m.cfg.nHead

  // first pass (the prompt): nothing to show before block 0's softmax, the last prompt token's row after it
  stepTo(s, 0, 'scores')
  check('prompt pass, before block 0 softmax: no row yet', snapshot(s, 0, 0) === null && !softmaxDone(s, 0))
  s.stepInto()
  const snap = snapshot(s, 0, 1)!
  check('after block 0 softmax: query is the last prompt token', snap?.query === prompt.length - 1 && !snap.stale && snap.newFrom === 0, `query ${snap?.query}`)
  const sum = snap.weights.reduce((a, b) => a + b, 0)
  check('weights sum to 1', close(sum, 1), sum.toFixed(6))
  // same numbers as the Softmax step's tensor [H, T, T]
  const st = s.current!
  const Tn = st.shape[1]
  let diff = 0
  for (let j = 0; j <= snap.query; j++) diff = Math.max(diff, Math.abs(snap.weights[j] - st.data[(1 * Tn + snap.query) * Tn + j]))
  check('weights equal the Softmax step of the Debugger', diff === 0, `max diff ${diff}`)
  check('block 1 is not computed yet in the first pass', snapshot(s, 1, 0) === null)

  // average over heads
  const avg = attentionRow(m, 0, 'avg', snap.query)!.weights
  let ad = 0
  for (let j = 0; j <= snap.query; j++) { let a = 0; for (let h = 0; h < nH; h++) a += m.attnProbs(0)[h][snap.query][j]; ad = Math.max(ad, Math.abs(avg[j] - a / nH)) }
  check('Avg is the mean of all heads', ad < 1e-7, `max diff ${ad}`)
  const avgOff = attentionRow(m, 0, 'avg', snap.query, [0])!.weights
  let od = 0
  for (let j = 0; j <= snap.query; j++) { let a = 0; for (let h = 1; h < nH; h++) a += m.attnProbs(0)[h][snap.query][j]; od = Math.max(od, Math.abs(avgOff[j] - a / (nH - 1))) }
  check('Avg leaves out heads switched off', od < 1e-7)

  // cached keys reproduce the scores: score = q·k / sqrt(headDim)
  const hd = m.cfg.headDim
  let sd = 0
  for (let h = 0; h < nH; h++) {
    const q = queryOf(s, 0, snap.query, h)
    for (let j = 0; j <= snap.query; j++) {
      const kv = m.kvAt(0, j, m.kvHeadOf(h))!
      let dot = 0
      for (let t = 0; t < hd; t++) dot += q[t] * kv.k[t]
      sd = Math.max(sd, Math.abs(dot / Math.sqrt(hd) - m.attnScores(0)[h][snap.query][j]))
    }
  }
  check('kvAt keys reproduce the attention scores', sd < 1e-4, `max diff ${sd.toExponential(2)}`)
  check('kvAt key and value have headDim values', m.kvAt(0, 0, 0)!.k.length === hd && m.kvAt(0, 0, 0)!.v.length === hd)
  check('kvAt is null past the cache', m.kvAt(0, 50, 0) === null)

  // second token: before its softmax the previous row is shown (stale), after it the new token's row
  stepTo(s, -1, 'sample')
  check('per-token compute time recorded', s.tokenMs.length === 1 && s.tokenMs[0] > 0, `${s.tokenMs[0]?.toFixed(1)} ms`)
  stepTo(s, 0, 'qkv')
  const stale = snapshot(s, 0, 0)!
  check('next token, before block 0 softmax: previous row, marked stale', stale.stale && stale.query === prompt.length - 1, `query ${stale.query}`)
  stepTo(s, 0, 'softmax')
  const fresh = snapshot(s, 0, 0)!
  check('next token, after block 0 softmax: the new token reads every cached key', !fresh.stale && fresh.query === prompt.length && fresh.weights.length === prompt.length + 1 && fresh.newFrom === prompt.length)
  check('block 1 still shows the previous token', snapshot(s, 1, 0)!.stale)
  // every head's row, and the head output Σ w·V equals the model's own attention output
  const rows = headRows(m, 0, fresh.query)
  check('headRows gives one row per head', rows.length === nH && rows.every((r, h) => r.length === fresh.query + 1 && r[0] === m.attnProbs(0)[h][fresh.query][0]))
  stepTo(s, 0, 'attn')
  const attnRow = (s.model as unknown as { layers: { attn: { row(i: number): Float32Array } }[] }).layers[0].attn.row(fresh.query)
  let md = 0
  for (let h = 0; h < nH; h++) {
    const mix = mixValues(m, 0, h, fresh.query, rows[h])
    for (let t = 0; t < hd; t++) md = Math.max(md, Math.abs(mix[t] - attnRow[h * hd + t]))
  }
  check('mixValues equals the attention output of every head', md < 1e-5, `max diff ${md.toExponential(2)}`)
  check('rowAt agrees with snapshot', rowAt(s, 0)?.query === fresh.query && rowAt(s, 1)?.stale === true)
  s.back() // attn → softmax
  // stepping back moves the view back too
  s.back()
  check('Back before the softmax shows the previous row again', snapshot(s, 0, 0)!.stale)

  // ablation: heads switched off are reported
  const off = new Session(w, prompt, settings, undefined, null, { ablation: Ablation.of({ heads: [[0, 1]] }) })
  stepTo(off, 0, 'softmax')
  check('switched-off heads listed', snapshot(off, 0, 1)!.offHeads.join() === '1')

  // 2D views: ranking, value shares, one row per block
  const s2 = new Session(w, prompt, settings, undefined, null, {})
  stepTo(s2, 0, 'softmax')
  const q2 = rowAt(s2, 0)!.query
  const m2 = s2.model
  const w0 = attentionRow(m2, 0, 0, q2)!.weights
  const top = topIndices(w0, q2 + 1)
  check('topIndices is sorted, highest first, covers every position', top.length === q2 + 1 && top.every((j, i) => i === 0 || w0[top[i - 1]] >= w0[j]) && new Set(top).size === q2 + 1)
  check('topIndices k', topIndices(w0, q2 + 1, 3).join() === top.slice(0, 3).join() && topIndices([0.2, 0.5, 0.5], 3).join() === '1,2,0')
  const sh = valueShares(m2, 0, 0, q2, w0)
  let shSum = 0, shOk = true
  for (let j = 0; j <= q2; j++) {
    shSum += sh[j]
    const kv = m2.kvAt(0, j, m2.kvHeadOf(0))!
    const n = Math.hypot(...kv.v)
    shOk &&= close(sh[j] / sh[0], (w0[j] * n) / (w0[0] * Math.hypot(...m2.kvAt(0, 0, m2.kvHeadOf(0))!.v)), 1e-4)
  }
  check('valueShares sum to 1 and follow w·|V|', close(shSum, 1, 1e-5) && shOk)
  const br = blockRows(s2, 0, q2)
  check('blockRows: computed block has its row, later block not yet', br.length === m2.cfg.nLayer && !!br[0] && br[1] === null && close(br[0]![0], w0[0]))
  stepTo(s2, 1, 'softmax')
  const br2 = blockRows(s2, 'avg', q2)
  check('blockRows: both blocks after block 1 softmax (avg)', !!br2[0] && !!br2[1] && close(br2[1]!.reduce((a, b) => a + b, 0), 1, 1e-4))
}

suite('GPT-2 (random weights)', gpt2())
suite('Llama / SmolLM2 shape (random weights, GQA)', llama())

/** "Show calculation": q·k ÷ √d_k = score, exp ÷ sum = the model's weight, and the cases where it is not shown. */
function calcSuite(name: string, w: Weights) {
  console.log(`\nShow calculation · ${name}`)
  const s = new Session(w, prompt, settings)
  const m = s.model
  stepTo(s, 1, 'softmax')
  const q = prompt.length - 1
  let worst = 0, sumOk = true, n = 0
  for (let h = 0; h < m.cfg.nHead; h++) {
    let total = 0
    for (let j = 0; j <= q; j++) {
      const c = attnCalc(s, 1, h, q, j, false)
      if ('blocked' in c) { sumOk = false; continue }
      n++
      worst = Math.max(worst, Math.abs(c.scaled - c.score) / Math.max(1, Math.abs(c.score)), Math.abs(c.weight - c.modelWeight))
      total += c.weight
      sumOk &&= c.n === q + 1 && c.dk === m.cfg.headDim && c.shift === 0 && c.kvHead === m.kvHeadOf(h)
    }
    sumOk &&= close(total, 1, 1e-9)
  }
  check('q·k ÷ √d_k equals the stored score and exp ÷ sum the model weight, every head and position', worst < 1e-5 && n === m.cfg.nHead * (q + 1), `worst ${worst.toExponential(2)}`)
  check('weights of a row from the calculation sum to 1; positions, d_k and kv-head as the model', sumOk)
  const c0 = attnCalc(s, 1, 0, q, 0, false)
  check('Llama marks RoPE and GQA, GPT-2 does not', !('blocked' in c0) && c0.rope === (m.arch.id === 'llama') && c0.gqa === (m.cfg.nKvHead < m.cfg.nHead))
  check('Avg is not explained', (attnCalc(s, 1, 'avg', q, 0, false) as { blocked: string }).blocked === 'avg')
  check('previous token\'s row is not explained', (attnCalc(s, 1, 0, q, 0, true) as { blocked: string }).blocked === 'stale')
  check('a position after the query is not computed', (attnCalc(s, 1, 0, q, q + 1, false) as { blocked: string }).blocked === 'notComputed')
  // a large score row: shown with the row's largest score subtracted; the weight is the same
  const row = m.attnScores(1)[0][q]
  const keep = row.slice()
  row[0] = CALC_SHIFT_ABOVE + 20
  const big = attnCalc(s, 1, 0, q, 0, false)
  check('large scores: exp(score − max), weight unchanged by the shift', !('blocked' in big) && big.shift === row[0] && close(big.exp, 1) &&
    close(big.weight, 1 / Array.from(keep.subarray(0, q + 1)).reduce((a, x, j) => a + Math.exp((j ? x : row[0]) - row[0]), 0), 1e-9))
  row.set(keep)
  // an edited Scores or Softmax formula: not the standard formula any more
  for (const kind of ['scores', 'softmax'] as const) {
    const e = makeEdit(kind, 1, kind === 'scores' ? '2 * s' : 's / 2', m.arch.id, w.config)
    const se = new Session(w, prompt, settings, undefined, null, { edits: e.ok ? [e.edit] : [] })
    stepTo(se, 1, 'softmax')
    const other = attnCalc(se, 0, 0, q, 0, false)
    check(`edited ${kind} of block 1: block 1 not explained, block 0 still is`, (attnCalc(se, 1, 0, q, 0, false) as { blocked: string }).blocked === 'edited' && !('blocked' in other) && close(other.weight, other.modelWeight, 1e-6))
  }
}
calcSuite('GPT-2', gpt2())
calcSuite('Llama (RoPE, GQA)', llama())

console.log('\nmeters')
const gptCfg = { arch: 'gpt2', nLayer: 12, nHead: 12, nKvHead: 12, headDim: 64, nEmbd: 768, nInner: 3072, nVocab: 50257, nCtx: 1024, ropeTheta: 0, eps: 1e-5 } as ModelConfig
const smolCfg = { arch: 'llama', nLayer: 30, nHead: 9, nKvHead: 3, headDim: 64, nEmbd: 576, nInner: 1536, nVocab: 49152, nCtx: 8192, ropeTheta: 1e5, eps: 1e-5 } as ModelConfig
check('GPT-2 small: 72 KB of K and V per token', kvBytesPerToken(gptCfg) === 73728)
check('SmolLM2-135M: 45 KB per token (3 key/value heads)', kvBytesPerToken(smolCfg) === 46080)
check('key reads = tokens × heads × blocks', keyReads(gptCfg, 16) === 2304)
check('context level ok / warn / full', contextLevel(100, 1024) === 'ok' && contextLevel(820, 1024) === 'warn' && contextLevel(973, 1024) === 'full')
check('formatBytes', formatBytes(73728 * 16) === '1.13 MB' && formatBytes(73728) === '72 KB' && formatBytes(73728 * 1024) === '72.0 MB', `${formatBytes(73728 * 16)} · ${formatBytes(73728)} · ${formatBytes(73728 * 1024)}`)

console.log(failures ? `\n${failures} FAILED` : '\nall passed')
process.exit(failures ? 1 : 0)
