// Run conditions that differ from the defaults (CR021): what is counted, with which values and scope, what a reset puts
// back, and that both survive a restart (localStorage is a stub; only the model's config is needed, not its weights).
import type { Weights } from '../src/engine/weights'
import { Ablation } from '../src/engine/ablation'
import type { DirHandoff } from '../src/engine/direction'
import type { EditEntry } from '../src/engine/formulaOps'
import { MODELS, type ModelDef } from '../src/engine/models'
import { en } from '../src/ui/i18n/en'
import { ja } from '../src/ui/i18n/ja'
import { zh } from '../src/ui/i18n/zh'
import { es } from '../src/ui/i18n/es'

let failed = 0
function check(name: string, ok: boolean, detail?: unknown) {
  if (!ok) failed++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok || detail === undefined ? '' : ` (${JSON.stringify(detail)})`}`)
}

const mem = new Map<string, string>()
globalThis.localStorage = {
  getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => { mem.set(k, v) }, removeItem: (k: string) => { mem.delete(k) },
} as Storage
const { listChanges } = await import('../src/ui/changes')
const { ExperimentStore, defaultOpts } = await import('../src/ui/experiment')
const { defaultChat, readChat, readSettings, savedStore, writeChat, writeSettings } = await import('../src/ui/saved')

const gpt2 = MODELS.gpt2, smol = MODELS['smollm2-135m-instruct']
const weights = (m: ModelDef) => ({ config: m.id === 'gpt2'
  ? { arch: 'gpt2', nLayer: 12, nHead: 12, nKvHead: 12, headDim: 64, nEmbd: 768, nInner: 3072, nVocab: 50257, nCtx: 1024, ropeTheta: 0, eps: 1e-5 }
  : { arch: 'llama', nLayer: 30, nHead: 9, nKvHead: 3, headDim: 64, nEmbd: 576, nInner: 1536, nVocab: 49152, nCtx: 8192, ropeTheta: 100000, eps: 1e-5 } }) as unknown as Weights
/** A fresh start of the app: everything is read from the storage again. */
const open = (m: ModelDef) => new ExperimentStore(weights(m), m.id)
const list = (m: ModelDef, store = open(m), formulas: EditEntry[] = [], t = en) => listChanges(t, {
  model: m, config: store.weights.config, settings: readSettings(m), chat: readChat(m), ablation: store.ablation, opts: store.opts,
  steerDir: store.steerDir, trajDir: store.trajDir, formulas,
})

for (const m of [gpt2, smol]) check(`${m.name}: nothing saved, no change`, list(m).length === 0, list(m))

// two generation settings, then a restart
writeSettings(gpt2, { ...gpt2.defaults, temperature: 1.2, maxNewTokens: 50 })
let c = list(gpt2)
check('two generation settings are two changes with default and current value', c.map(x => [x.id, x.def, x.cur, x.scope].join()).join(' ') === 'maxNewTokens,20,50,runs temperature,0.8,1.2,runs', c)
check('another model is not affected', list(smol).length === 0)
check('defaults differ per model', (writeSettings(smol, { ...smol.defaults, maxNewTokens: 20 }), list(smol).map(x => x.def).join() === '128'))
writeSettings(smol, smol.defaults)

// parts, one line each; experiment options; formulas
let s = open(gpt2)
s.setAblation(Ablation.of({ heads: [[9, 6], [9, 9, 0.5]], attn: [3], mlp: [[5, 2]] }))
c = list(gpt2, s).slice(2)
check('one change per part, in block order', c.map(x => `${x.name} ${x.def} ${x.cur}`).join(' | ') === 'Block 3 · whole attention ×1 ×0 | Block 5 · MLP ×1 ×2 | Block 9 · Head 6 ×1 ×0 | Block 9 · Head 9 ×1 ×0.5', c)
check('parts apply to every run', c.every(x => x.scope === 'runs'))
s.setOpts({ steerA: 'Wedding', tab: 'steer' })
c = list(gpt2, s)
check('an Experiment option applies to that page only; the open tab does not count', c.length === 7 && c[6].id === 'steerA' && c[6].scope === 'experiment' && c[6].cur === '“Wedding”', c)
const relu: EditEntry = { id: 1, kind: 'gelu', layer: 4, expr: 'max(0, h)', on: true }
c = list(gpt2, s, [relu, { ...relu, id: 2, layer: 5, on: false }])
check('a formula that is on counts for the Debugger run, one that is off does not', c.filter(x => x.scope === 'debugger').length === 1, c)
s.setOpts({ wiEntries: [relu] })
s.steerDir = { label: 'P − N', layer: 6 } as DirHandoff
check('What if formulas and a handed-over direction count', list(gpt2, s).filter(x => ['whatif.1', 'steerDir'].includes(x.id)).length === 2)
const before = list(gpt2, s)
s.steerDir = null
check('a restart finds the same changes', JSON.stringify(list(gpt2)) === JSON.stringify(before.filter(x => x.id !== 'steerDir')))
for (const [n, t] of [['ja', ja], ['zh', zh], ['es', es]] as const) {
  const l = list(gpt2, s, [relu], t)
  check(`${n}: same changes, all with a name and values`, l.length === before.length && l.every(x => x.name && x.def && x.cur && !/undefined/.test(x.name + x.def + x.cur)), l)
}

// every option can be shown: change each one in turn
const other: Record<string, unknown> = { patchDir: 'break', occMode: 'remove', trajWhich: 'all', factKind: 'attn', dirPool: 'mean', tokMode: 'byte', koMode: 'mean', wiRef: 'edited', wiInside: 'all', sampCols: [{ temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1 }] }
const def = defaultOpts('gpt2', 12)
const bad: string[] = []
const clean = new ExperimentStore(weights(gpt2), 'gpt2')
clean.resetConditions()
writeSettings(gpt2, gpt2.defaults)
for (const [k, v] of Object.entries(def)) {
  if (k === 'tab' || k === 'wiEntries') continue
  clean.opts = { ...def, [k]: other[k] ?? (typeof v === 'boolean' ? !v : typeof v === 'number' ? v + 1 : v + 'x') }
  const l = list(gpt2, clean)
  if (l.length !== 1 || l[0].id !== k || l[0].def === l[0].cur || !l[0].def || /undefined/.test(l[0].name + l[0].def + l[0].cur)) bad.push(k)
}
check('every Experiment option is listed with two different values', bad.length === 0, bad)

// chat model: format and system message, whose text stays out of the value
writeChat(smol, { mode: 'raw', system: 'Secret words' })
c = list(smol)
check('format and system message', c.map(x => x.id).join() === 'mode,system' && c[1].text === 'Secret words' && !c[1].cur.includes('Secret') && c[1].cur.includes('12'), c)

// reset
s = open(gpt2)
s.setAblation(Ablation.of({ mlp: [5] }))
s.setOpts({ tab: 'steer', steerA: 'Wedding', wiEntries: [relu] })
s.addLog({} as never)
s.steerDir = { label: 'P − N', layer: 6 } as DirHandoff
s.resetConditions()
check('reset: nothing differs any more', list(gpt2, s).length === 0, list(gpt2, s))
check('reset keeps the open tab, the log and the formulas (switched off)', s.opts.tab === 'steer' && s.expLog.length === 1 && s.opts.wiEntries.length === 1 && !s.opts.wiEntries[0].on)
check('reset survives a restart', list(gpt2).length === 0)
check('reset leaves the other model alone', list(smol).length === 2)
writeChat(smol, defaultChat(smol))
check('default format and system message', list(smol).length === 0)

// writes that change nothing do not wake the listeners
const v = savedStore.version()
writeChat(smol, defaultChat(smol))
check('an unchanged write is silent', savedStore.version() === v)

// the first versions had one key
mem.clear()
mem.set('lsd.settings', JSON.stringify({ ...gpt2.defaults, seed: 7 }))
check('settings of the first versions still count for GPT-2 only', list(gpt2).map(x => x.id).join() === 'seed' && list(smol).length === 0)

if (failed) { console.log(`\n${failed} check(s) failed`); process.exit(1) }
console.log('\nall condition checks passed')
