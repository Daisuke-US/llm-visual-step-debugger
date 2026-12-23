// Draw bar of the Debugger's Probabilities / Sampling view (CR020-1): the shares cover 0–100% in rank order,
// the draw line falls inside the chosen candidate's share, and merging into "other" keeps the chosen share.
// Run: npm run test:drawbar
import { buildDistribution, mulberry32, pickByDraw, type SampleInfo } from '../src/engine/model'
import { bandDigits, bandPct, drawBar, DRAW_BAR_SINGLES } from '../src/ui/drawBar'

let failures = 0
function check(label: string, ok: boolean, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' · ' + detail : ''}`)
  if (!ok) failures++
}

const V = 3000
function logits(seed: number): Float32Array {
  const r = mulberry32(seed)
  return Float32Array.from({ length: V }, () => (r.next() - 0.5) * 12)
}
function sampled(seed: number, s: { temperature: number; topK: number; topP: number }): SampleInfo {
  const info = buildDistribution(logits(seed), { ...s, repetitionPenalty: 1 })
  const draw = mulberry32(seed * 7 + 1).next()
  return { ...info, draw, chosen: pickByDraw(info, draw) }
}

const settings = [
  { temperature: 0.8, topK: 40, topP: 0.95 },
  { temperature: 1, topK: 0, topP: 1 },
  { temperature: 1.5, topK: 200, topP: 0.9 },
  { temperature: 0.3, topK: 5, topP: 1 },
]
let runs = 0, inside = 0, cover = 0, order = 0, merged = 0, chosenKept = 0
for (const s of settings) {
  for (let seed = 1; seed <= 50; seed++) {
    const info = sampled(seed, s)
    const bar = drawBar(info, true)
    runs++
    const segs = bar.segments
    // contiguous from 0 to 1, in rank order
    let ok = Math.abs(segs[0].start) < 1e-9 && Math.abs(segs[segs.length - 1].end - 1) < 1e-5
    for (let k = 1; k < segs.length; k++) ok = ok && Math.abs(segs[k].start - segs[k - 1].end) < 1e-9
    if (ok) cover++
    const ranks = segs.filter(g => g.rank >= 0).map(g => g.rank)
    if (ranks.every((r, k) => k === 0 || r > ranks[k - 1])) order++
    if (info.kept > DRAW_BAR_SINGLES) merged++
    const hit = bar.chosenSeg !== undefined ? segs[bar.chosenSeg] : undefined
    if (hit && hit.id === info.chosen && hit.count === 1) chosenKept++
    if (hit && bar.draw! >= hit.start && bar.draw! < hit.end) inside++
  }
}
check('shares cover 0–100% without gaps', cover === runs, `${cover}/${runs}`)
check('single candidates stay in rank order', order === runs, `${order}/${runs}`)
check('the chosen candidate keeps its own share', chosenKept === runs, `${chosenKept}/${runs}`)
check('the draw line falls inside the chosen share', inside === runs, `${inside}/${runs}`)
check('some cases merge candidates into "other"', merged > 0, `${merged} runs`)

// a chosen candidate far down the list keeps its exact place and width after merging
{
  const info = buildDistribution(logits(5), { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1 })
  let acc = 0
  for (let i = 0; i < 30; i++) acc += info.probs[i]
  const draw = acc + info.probs[30] / 2
  const done = { ...info, draw, chosen: pickByDraw(info, draw) }
  const bar = drawBar(done, true)
  const hit = bar.segments[bar.chosenSeg!]
  check('a deep chosen candidate (rank 31) keeps its interval', hit.rank === 30 && Math.abs(hit.start - acc) < 1e-9 && Math.abs(hit.end - hit.start - info.probs[30]) < 1e-9)
  check('merged segments sit before and after it', bar.segments[bar.chosenSeg! - 1].rank === -1 && bar.segments[bar.chosenSeg! + 1].rank === -1)
}

// Probabilities op: band only; temperature 0: no line
{
  const info = sampled(3, settings[0])
  const before = drawBar(info, false)
  check('Probabilities op has no draw line', before.draw === undefined && before.chosenSeg === undefined && before.segments.every(g => !g.chosen))
  const g = sampled(3, { temperature: 0, topK: 40, topP: 0.95 })
  const greedy = drawBar(g, true)
  check('temperature 0 has no draw line, one full share', greedy.draw === undefined && greedy.segments.length === 1 && Math.abs(greedy.segments[0].end - 1) < 1e-9)
}

// a very narrow share (a deep candidate) still shows two different ends
{
  const a = 0.923612, b = 0.9236181
  const d = bandDigits(a, b)
  check('a narrow share gets more decimals so its ends differ', d > 2 && bandPct(a, d) !== bandPct(b, d), `${bandPct(a, d)}–${bandPct(b, d)}`)
  check('a normal share keeps two decimals', bandDigits(0.5893, 0.6684) === 2)
}

if (failures) { console.log(`${failures} failed`); process.exit(1) }
console.log('all passed')
