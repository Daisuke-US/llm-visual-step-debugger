// Repetition penalty: the logits of tokens already in the context are divided by the penalty (multiplied when
// negative), other logits are left alone, 1 changes nothing, and the Debugger gets both the before and after values.
import { applyRepetitionPenalty, buildDistribution } from '../src/engine/model'

let failed = 0
function check(name: string, ok: boolean, detail?: unknown) {
  if (!ok) failed++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok || detail === undefined ? '' : ` (${JSON.stringify(detail)})`}`)
}
const near = (a: number, b: number) => Math.abs(a - b) < 1e-6

const logits = Float32Array.from([4, 2, -1, 0.5, 3])
const context = [0, 2, 0, 0, 2] // ids 0 and 2, several times each

{
  const { logits: out, seen } = applyRepetitionPenalty(logits, context, 2)
  check('positive logit of a seen token is divided', near(out[0], 2), out[0])
  check('negative logit of a seen token is multiplied', near(out[2], -2), out[2])
  check('unseen tokens keep their logits', near(out[1], 2) && near(out[3], 0.5) && near(out[4], 3), Array.from(out))
  check('a token seen many times is penalised once', seen.size === 2 && near(out[0], 2))
  check('input logits are left unchanged', logits[0] === 4 && logits[2] === -1)
}

{
  const off = buildDistribution(logits, { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1 }, context)
  const none = buildDistribution(logits, { temperature: 1, topK: 0, topP: 1 }, context)
  check('penalty 1: no before/after columns', off.penalizedProbs === undefined && off.penalized === undefined)
  check('penalty 1: same as no penalty', JSON.stringify(off.probs) === JSON.stringify(none.probs) && off.ids[0] === 0)
}

{
  const on = buildDistribution(logits, { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 2 }, context)
  check('penalty 2: candidates ranked after the penalty (id 4 first, id 0 dropped)', on.ids[0] === 4 && on.ids.indexOf(0) > 0, on.ids)
  const i0 = on.ids.indexOf(0)
  check('penalty 2: before > after for a seen token', on.rawProbs[i0] > on.penalizedProbs![i0], [on.rawProbs[i0], on.penalizedProbs![i0]])
  check('penalty 2: seen tokens are marked', on.penalized![i0] && !on.penalized![on.ids.indexOf(4)])
  check('penalty 2: count of penalised tokens', on.penalizedCount === 2)
  check('penalty 2: at temperature 1 with no filter, p equals the after column', on.probs.every((p, i) => near(p, on.penalizedProbs![i])))
  const sum = (a: number[]) => a.reduce((x, y) => x + y, 0)
  check('before and after each sum to 1 over the vocabulary', near(sum(on.rawProbs), 1) && near(sum(on.penalizedProbs!), 1))
  const top = on.penaltyTop!
  check('penalty 2: the most-lowered list holds every penalised token', top.length === 2 && top.every(r => r.id === 0 || r.id === 2), top)
  check('penalty 2: largest change first', Math.abs(top[0].before - top[0].after) >= Math.abs(top[1].before - top[1].after))
  check('penalty 2: list values match the before/after columns', near(top.find(r => r.id === 0)!.before, on.rawProbs[i0]) && near(top.find(r => r.id === 0)!.after, on.penalizedProbs![i0]))
  // a penalised token pushed below the candidate list is still listed
  const wide = Float32Array.from({ length: 200 }, (_, i) => (i === 7 ? 6 : 5 - i * 0.001))
  const far = buildDistribution(wide, { temperature: 1, topK: 40, topP: 1, repetitionPenalty: 3 }, [7])
  check('a token pushed out of the candidates stays in the most-lowered list', !far.ids.includes(7) && far.penaltyTop![0].id === 7, far.ids.indexOf(7))
  const off1 = buildDistribution(logits, { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1 }, context)
  check('penalty 1: no most-lowered list', off1.penaltyTop === undefined)
  const greedy = buildDistribution(logits, { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 2 }, context)
  check('greedy picks the top token after the penalty', greedy.ids[0] === 4)
}

{
  const below = buildDistribution(logits, { temperature: 1, topK: 0, topP: 1, repetitionPenalty: 0.4 }, [1])
  check('penalty below 1 makes a seen token more likely', below.ids[0] === 1, below.ids)
}

if (failed) { console.log(`${failed} failed`); process.exit(1) }
console.log('all passed')
