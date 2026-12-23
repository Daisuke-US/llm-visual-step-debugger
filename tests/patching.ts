// Activation patching on small random-weight models of both architectures. Run: npm run test:patching
import { Weights, type Tensor } from '../src/engine/weights'
import { mulberry32, type Step, type LanguageModel, type PatchSite } from '../src/engine/model'
import { createModel } from '../src/engine/session'
import { patchAll, patchSites } from '../src/engine/patching'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m }

let seed = 23
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.4
const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
const V = 400
const NL = 3

function gpt2(): Weights {
  const d = 128
  const t: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [64, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < NL; l++) {
    t.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  return new Weights(t)
}
function llama(): Weights {
  const d = 64, hd = 16, nH = 4, nKv = 2, ff = 96
  const t: Tensor[] = [T('embed_tokens.weight', [V, d]), T('norm.weight', [d])]
  for (let l = 0; l < NL; l++) {
    const P = (s: string) => `layers.${l}.${s}`
    t.push(T(P('input_layernorm.weight'), [d]), T(P('self_attn.q_proj.weight'), [nH * hd, d]), T(P('self_attn.k_proj.weight'), [nKv * hd, d]),
      T(P('self_attn.v_proj.weight'), [nKv * hd, d]), T(P('self_attn.o_proj.weight'), [d, nH * hd]), T(P('post_attention_layernorm.weight'), [d]),
      T(P('mlp.gate_proj.weight'), [ff, d]), T(P('mlp.up_proj.weight'), [ff, d]), T(P('mlp.down_proj.weight'), [d, ff]))
  }
  return new Weights(t, { num_attention_heads: nH, num_key_value_heads: nKv, head_dim: hd, max_position_embeddings: 128 })
}

const clean = [11, 42, 7, 300, 5, 9]
const corrupt = [11, 42, 7, 301, 5, 9]
const greedy = { temperature: 0, topK: 0, topP: 1 }
const ctl = { cancelled: false }

function run(m: LanguageModel, toks: number[]): Step[] {
  const steps: Step[] = []
  const g = m.forward(toks, 0, greedy, mulberry32(1))
  for (let r = g.next(); !r.done; r = g.next()) steps.push({ ...r.value, data: Float32Array.from(r.value.data) })
  return steps
}
const find = (steps: Step[], l: number, kind: Step['kind']) => steps.find(s => s.layer === l && s.kind === kind)!

async function suite(name: string, w: Weights) {
  console.log(`\n${name}`)
  const { nEmbd: d, nHead, headDim: hd, nLayer } = w.config
  const W = w.config.arch === 'llama' ? nHead * hd : d
  const mc = createModel(w), mx = createModel(w)
  const sc = run(mc, clean), sx = run(mx, corrupt)
  const patched = (site: PatchSite, below = 0) => { const m = createModel(w); m.patch = { site, src: mc }; if (below) m.resume = { src: mx, below }; return { m, steps: run(m, corrupt) } }

  // resume: copying blocks from the corrupted run gives the same result as computing them
  const rs = createModel(w); rs.resume = { src: mx, below: 2 }; run(rs, corrupt)
  check('resume (blocks 0-1 copied) = computing everything', maxDiff(rs.lastLogits!, mx.lastLogits!) < 1e-5, maxDiff(rs.lastLogits!, mx.lastLogits!).toExponential(1))

  // residual at the differing position, block 0: the whole run becomes the clean run
  const r0 = patched({ kind: 'resid', layer: 0, pos: 3 })
  check('resid block 0 at the differing position = clean run', maxDiff(r0.m.lastLogits!, mc.lastLogits!) < 1e-5)
  check('resid: the step is marked', JSON.stringify(find(r0.steps, -1, 'embed').patched) === JSON.stringify({ kind: 'resid', layer: 0, pos: 3 }))
  // residual after the last block at the last position: the output is the clean one there
  const rl = patched({ kind: 'resid', layer: nLayer, pos: clean.length - 1 }, nLayer)
  check('resid after the last block, last position = clean logits', maxDiff(rl.m.lastLogits!, mc.lastLogits!) < 1e-5)
  const rm = patched({ kind: 'resid', layer: 2, pos: 4 }, 2)
  const rm2 = patched({ kind: 'resid', layer: 2, pos: 4 })
  check('resid block 2 with resume = without', maxDiff(rm.m.lastLogits!, rm2.m.lastLogits!) < 1e-5)
  const res2 = rm2.m.residualRows(2)
  check('resid block 2, position 4: that row is the clean row, the others the corrupted rows',
    maxDiff(res2.row(4), mc.residualRows(2).row(4)) === 0 && maxDiff(res2.row(3), mx.residualRows(2).row(3)) === 0)

  // one head, every position: its columns come from the clean run, the other heads' do not
  const h = patched({ kind: 'head', layer: 1, head: 1, pos: null })
  const a = find(h.steps, 1, 'attn'), ac = find(sc, 1, 'attn'), ax = find(sx, 1, 'attn')
  let mine = 0, other = 0
  for (let i = 0; i < clean.length; i++) {
    mine = Math.max(mine, maxDiff(a.data.subarray(i * W + hd, i * W + 2 * hd), ac.data.subarray(i * W + hd, i * W + 2 * hd)))
    other = Math.max(other, maxDiff(a.data.subarray(i * W, i * W + hd), ax.data.subarray(i * W, i * W + hd)))
  }
  check('head 1.1: its columns are the clean run\'s', mine === 0)
  check('head 1.1: the other heads are the corrupted run\'s', other === 0)
  check('head: the step is marked', a.patched?.kind === 'head')
  const hl = patched({ kind: 'head', layer: 1, head: 1, pos: clean.length - 1 })
  const al = find(hl.steps, 1, 'attn')
  check('head at the last position only: earlier rows unchanged', maxDiff(al.data.subarray(0, 3 * W), ax.data.subarray(0, 3 * W)) === 0)

  // whole attention output and MLP output
  const at = patched({ kind: 'attn', layer: 2, pos: null }, 2)
  check('attention output of block 2 = clean', maxDiff(find(at.steps, 2, 'attn_proj').data, find(sc, 2, 'attn_proj').data) === 0 && find(at.steps, 2, 'attn_proj').patched?.kind === 'attn')
  const ml = patched({ kind: 'mlp', layer: 0, pos: 5 })
  const mp = find(ml.steps, 0, 'mlp_proj').data
  check('MLP output of block 0 at position 5 = clean, other rows corrupted', maxDiff(mp.subarray(5 * d), find(sc, 0, 'mlp_proj').data.subarray(5 * d)) === 0 && maxDiff(mp.subarray(0, 5 * d), find(sx, 0, 'mlp_proj').data.subarray(0, 5 * d)) === 0)

  // the whole sweep
  const s = { clean, corrupt, cleanAnswer: 7, corruptAnswer: 9, direction: 'restore' as const, resid: true, heads: true, parts: true, lastOnly: false }
  let calls = 0
  const r = await patchAll(w, s, ctl, () => { calls++ })
  check('sweep: runs = sites', r.runs === patchSites(s, nLayer, nHead, clean.length, 3).length && calls === r.runs, `${r.runs}`)
  check('sweep: first difference', r.firstDiff === 3)
  check('sweep: resid block 0 at the difference restores all', Math.abs(r.resid[0][3]!.share - 1) < 1e-4, r.resid[0][3]!.share.toFixed(4))
  check('sweep: resid after the last block at the last position restores all', Math.abs(r.resid[nLayer][clean.length - 1]!.share - 1) < 1e-4)
  check('sweep: positions before the difference change nothing', r.resid.every(row => row.slice(0, 3).every(c => c!.share === 0)))
  check('sweep: every head and part has a cell', r.heads.every(row => row.every(c => c && Number.isFinite(c.share))) && r.attn.every(Boolean) && r.mlp.every(Boolean))
  check('sweep: LD of clean and corrupted', Math.abs(r.clean.ld - (mc.lastLogits![7] - mc.lastLogits![9])) < 1e-5 && Math.abs(r.corrupt.ld - (mx.lastLogits![7] - mx.lastLogits![9])) < 1e-5)
  // the sweep starts each run at the patched position (copyPrefix): same LD as computing every position
  const ldOf = (m: { lastLogits: Float32Array | null }) => m.lastLogits![7] - m.lastLogits![9]
  let worst = 0
  for (const site of [{ kind: 'resid', layer: 1, pos: 4 }, { kind: 'resid', layer: nLayer, pos: clean.length - 1 }, { kind: 'head', layer: 2, head: 0, pos: null }, { kind: 'mlp', layer: 1, pos: null }] as PatchSite[]) {
    const full = patched(site, site.layer).m
    const cell = site.kind === 'resid' ? r.resid[site.layer][site.pos] : site.kind === 'head' ? r.heads[site.layer][site.head] : r[site.kind][site.layer]
    worst = Math.max(worst, Math.abs(cell!.ld - ldOf(full)))
  }
  const lastOnly = await patchAll(w, { ...s, resid: false, parts: false, lastOnly: true }, ctl)
  worst = Math.max(worst, Math.abs(lastOnly.heads[1][1]!.ld - ldOf(patched({ kind: 'head', layer: 1, head: 1, pos: clean.length - 1 }).m)))
  check('sweep: starting at the patched position = computing every position', worst < 1e-5, worst.toExponential(1))
  const br = await patchAll(w, { ...s, direction: 'break', heads: false, parts: false }, ctl)
  check('break: resid block 0 at the difference breaks all', Math.abs(br.resid[0][3]!.share - 1) < 1e-4)
  check('break: no heads tried', br.heads.every(row => row.every(c => c === null)))
  const last = await patchAll(w, { ...s, resid: false, lastOnly: true }, ctl)
  check('last position only: heads at the last position', last.heads[0][0]!.site.kind === 'head' && (last.heads[0][0]!.site as { pos: number | null }).pos === clean.length - 1)
  let threw = false
  try { await patchAll(w, { ...s, corrupt: [1, 2] }, ctl) } catch { threw = true }
  check('different lengths are refused', threw)
}

await suite('GPT-2 shape (3 blocks)', gpt2())
await suite('Llama shape (3 blocks, GQA)', llama())

if (failures) { console.log(`\n${failures} check(s) failed`); process.exit(1) }
console.log('\nall patching checks passed')
