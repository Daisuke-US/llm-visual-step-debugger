// Direction tab of the Experiment page: two groups of sentences, the difference of their means at every block
// boundary, how well it separates them, a 3D picture, a test on a new sentence, and hand-offs to the Steering and
// Trajectory tabs (src/engine/direction.ts).
import { useMemo, useSyncExternalStore } from 'react'
import { encode, showToken } from '../engine/tokenizer'
import type { ModelDef } from '../engine/models'
import type { DirBlock, DirResult } from '../engine/direction'
import { dirLines, type ExperimentStore } from './experiment'
import { useT } from './i18n'
import { pct, ResultPane, RunProgress, type OpenDebugger, type PromptState } from './ExperimentView'
import { Study3D, usePick } from './StudyViews'
import { DirScene, type DirData } from './three/dirScene'

/** Example groups (names and test sentences are in the dictionaries, dir.presets, same order). Sentences stay English. */
export const DIR_PRESETS: { a: string[]; b: string[]; test: string }[] = [
  {
    a: ['I love this movie.', 'What a wonderful day.', 'The food was great.', 'She is a kind and generous person.', 'This is the best book I have ever read.', 'The view from the hill was beautiful.', 'I am so happy with the result.', 'Our trip was fantastic.'],
    b: ['I hate this movie.', 'What a terrible day.', 'The food was awful.', 'She is a cruel and selfish person.', 'This is the worst book I have ever read.', 'The view from the hill was ugly.', 'I am so unhappy with the result.', 'Our trip was a disaster.'],
    test: 'The concert last night was amazing.',
  },
  {
    a: ['She walked to school.', 'He played the piano.', 'They cooked dinner together.', 'I opened the window.', 'We watched a film.', 'The dog barked at the cat.', 'She wrote a long letter.', 'He drank a cup of coffee.'],
    b: ['She walks to school.', 'He plays the piano.', 'They cook dinner together.', 'I open the window.', 'We watch a film.', 'The dog barks at the cat.', 'She writes a long letter.', 'He drinks a cup of coffee.'],
    test: 'My sister painted the fence.',
  },
  {
    a: ['Where is the station?', 'Do you like coffee?', 'What time is it?', 'Can you help me?', 'Is it raining outside?', 'Why did he leave?', 'How old are you?', 'Have you seen my keys?'],
    b: ['The station is over there.', 'I like coffee.', 'It is five o\'clock.', 'I can help you.', 'It is raining outside.', 'He left early.', 'I am twenty years old.', 'I have seen your keys.'],
    test: 'Are you coming tonight?',
  },
  {
    a: ['The cat is sleeping on the sofa.', 'I would like a glass of water.', 'We are going to the beach tomorrow.', 'My brother lives in a small town.', 'The weather is very nice today.', 'She is reading a book in the garden.', 'Where is the train station?', 'I have two children.'],
    b: ['Le chat dort sur le canapé.', 'Je voudrais un verre d\'eau.', 'Nous allons à la plage demain.', 'Mon frère habite dans une petite ville.', 'Il fait très beau aujourd\'hui.', 'Elle lit un livre dans le jardin.', 'Où est la gare ?', 'J\'ai deux enfants.'],
    test: 'Le livre est sur la table.',
  },
]

const BLUE = '#4c8dff', RED = '#ff5a4f'
const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '∞')
const sideText = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`

type TabProps = { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }

export function DirTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const td = t.dir
  const { opts, dir: r } = store
  const linesA = useMemo(() => dirLines(opts.dirA), [opts.dirA])
  const linesB = useMemo(() => dirLines(opts.dirB), [opts.dirB])
  const settings = useMemo(() => ({ a: linesA.map(s => encode(s)), b: linesB.map(s => encode(s)), pool: opts.dirPool }), [linesA, linesB, opts.dirPool])
  const stale = r && JSON.stringify(r.settings) !== JSON.stringify(settings)
  const canRun = linesA.length >= 2 && linesB.length >= 2
  const bl = r ? r.blocks[store.dirSel] : null
  const test = store.dirTestResult
  const testIds = useMemo(() => encode(opts.dirTest.trim()), [opts.dirTest])
  const nameA = opts.dirNameA.trim() || 'A', nameB = opts.dirNameB.trim() || 'B'
  const sentences = r ? [...r.settings.a, ...r.settings.b] : []
  const textOf = (i: number) => (r ? (i < r.settings.a.length ? linesA[i] : linesB[i - r.settings.a.length]) ?? '' : '')
  const pick = usePick((i: number) => store.pickDirSentence(i < 0 ? null : store.dirPick === i ? null : i))
  const data = useMemo<DirData | null>(() => r && bl ? {
    key: `${r.ms}`, xyz: bl.xyz, nA: r.settings.a.length, half: bl.gap / 2, nameA, nameB,
    test: test ? test.xyz[store.dirSel] : null, testLabel: td.testPoint, axis: td.axis, midLabel: td.midpoint, sel: store.dirPick,
    tip: i => (i < 0 ? `${td.testPoint}: ${opts.dirTest}` : `${i < r.settings.a.length ? 'A' : 'B'} · ${textOf(i)} · ${sideText(i < r.settings.a.length ? bl.projA[i] / (bl.gap / 2 || 1) : bl.projB[i - r.settings.a.length] / (bl.gap / 2 || 1))}`),
  } : null, [r, bl, test, store.dirSel, store.dirPick, nameA, nameB, td, opts.dirTest]) // eslint-disable-line react-hooks/exhaustive-deps
  const usePreset = (i: number) => {
    const x = DIR_PRESETS[i]
    store.setOpts({ dirA: x.a.join('\n'), dirB: x.b.join('\n'), dirNameA: td.presets[i].a, dirNameB: td.presets[i].b, dirTest: x.test })
  }
  const openIds = test ? test.ids : store.dirPick !== null && sentences[store.dirPick] ? sentences[store.dirPick] : r ? r.settings.a[0] : null
  const nLayer = store.weights.config.nLayer
  return (
    <>
      <div className="toolbar">
        {store.running
          ? <button className="bt p" onClick={() => store.cancel()}>{t.exp.cancel}</button>
          : <button className="bt p" id="dirRun" disabled={!canRun} onClick={() => store.runDir(settings)} title={canRun ? td.runTitle : td.needTwo}>{td.run}</button>}
        <span className="sep" />
        <span title={!openIds ? td.openNeedRun : td.openTitle}>
          <button className="bt dbgbtn" disabled={!openIds || store.running} onClick={() => openIds && onOpenDebugger(openIds, { ...p.settings, temperature: 0, maxNewTokens: Math.min(p.settings.maxNewTokens, 10) }, null, null)}>{t.exp.openDebugger}</button>
        </span>
        <span className="status">{store.running ? <>{t.engine(store.phase)}{store.total > 1 ? ` ${Math.min(store.done + 1, store.total)} / ${store.total}` : ''}…</> : r ? t.study.doneRuns(sentences.length, (r.ms / 1000).toFixed(1)) : ''}</span>
        <RunProgress store={store} />
      </div>
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{td.groups}<span>{td.groupsHint}</span></p>
            <div className="dirgroup">
              <label className="dirname" style={{ color: BLUE }}>A <input id="dirNameA" value={opts.dirNameA} spellCheck={false} onChange={e => store.setOpts({ dirNameA: e.target.value })} aria-label={td.nameA} /><span className="muted">{td.count(linesA.length)}</span></label>
              <textarea id="dirA" className="expprompt small dirlines" value={opts.dirA} spellCheck={false} placeholder={td.phA} onChange={e => store.setOpts({ dirA: e.target.value })} />
            </div>
            <div className="dirgroup">
              <label className="dirname" style={{ color: RED }}>B <input id="dirNameB" value={opts.dirNameB} spellCheck={false} onChange={e => store.setOpts({ dirNameB: e.target.value })} aria-label={td.nameB} /><span className="muted">{td.count(linesB.length)}</span></label>
              <textarea id="dirB" className="expprompt small dirlines" value={opts.dirB} spellCheck={false} placeholder={td.phB} onChange={e => store.setOpts({ dirB: e.target.value })} />
            </div>
            {!canRun && <p className="muted small" style={{ margin: '0 0 6px' }}>{td.needTwo}</p>}
            <p className="h">{td.pool}</p>
            <div className="modes" role="radiogroup" aria-label={td.pool}>
              <button className={'bt' + (opts.dirPool === 'last' ? ' on' : '')} role="radio" aria-checked={opts.dirPool === 'last'} title={td.lastTitle} onClick={() => store.setOpts({ dirPool: 'last' })}>{td.last}</button>
              <button className={'bt' + (opts.dirPool === 'mean' ? ' on' : '')} role="radio" aria-checked={opts.dirPool === 'mean'} title={td.meanTitle} onClick={() => store.setOpts({ dirPool: 'mean' })}>{td.mean}</button>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{td.examples}</p>
            {td.presets.map((x, i) => (
              <button key={i} className="sample" onClick={() => usePreset(i)} title={x.note}>{x.label}</button>
            ))}
            {model.id !== 'gpt2' && <p className="muted small" style={{ margin: '4px 0 0' }}>{t.study.exampleOther}</p>}
          </div>
          <div className="pn">
            <p className="h">{td.testTitle}<span>{td.testHint}</span></p>
            <input id="dirTest" className="steerin" value={opts.dirTest} spellCheck={false} placeholder={td.phTest} onChange={e => store.setOpts({ dirTest: e.target.value })} />
            <button className="bt" id="dirTestRun" disabled={!r || !!stale || store.running || !testIds.length} onClick={() => store.runDirTest(testIds)}
              title={!r || stale ? td.testNeedRun : td.testRunTitle}>{td.testRun}</button>
            {test && r && <TestLine side={test.side[store.dirSel]} nameA={nameA} nameB={nameB} />}
            {test && r && <p className="muted small" style={{ margin: '6px 0 0' }}>{td.testAll(test.side.filter(v => v > 0).length, test.side.length, nameA)}</p>}
          </div>
          <div className="pn"><details className="how" open><summary>{t.study.howTitle}</summary><p className="muted small">{td.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="dir" stale={!!stale} has={!!r}>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{t.study.stale}</p>}
          {r && bl ? <>
            <div className="pmaps2">
              <ScoreChart store={store} r={r} />
              <div className="pn">
                <p className="h">{td.picked(blockName(td, bl.layer, nLayer))}</p>
                <table className="t5"><tbody>
                  <tr><td>{td.colScore}</td><td className="n">{fmt(bl.score)}</td></tr>
                  <tr><td>{td.colAcc}</td><td className="n">{pct(bl.acc)}</td></tr>
                  <tr><td>{td.colHeld}</td><td className="n">{pct(bl.heldOut)}</td></tr>
                  <tr><td>{td.gap}</td><td className="n">{bl.gap.toFixed(2)}</td></tr>
                  <tr><td>{td.resid}</td><td className="n">{bl.residNorm.toFixed(2)}</td></tr>
                </tbody></table>
                <div className="vtoks" style={{ marginTop: 8 }}><span className="muted">{td.raises}</span>{bl.up.map(x => <span key={x.id} className="up" title={x.v.toFixed(2)}>{showToken(x.id)}</span>)}</div>
                <div className="vtoks"><span className="muted">{td.lowers}</span>{bl.down.map(x => <span key={x.id} className="dn" title={x.v.toFixed(2)}>{showToken(x.id)}</span>)}</div>
                <p className="muted small" style={{ margin: '4px 0 8px' }}>{td.projNote}</p>
                <div style={{ display: 'grid', gap: 6 }}>
                  <span title={bl.layer >= nLayer ? td.steerLast : td.steerTitle}>
                    <button className="bt bt-wrap" id="dirSteer" disabled={store.running || !!stale || bl.layer >= nLayer} onClick={() => store.steerWithDir()}>{td.toSteer}</button>
                  </span>
                  <span title={td.trajTitle}><button className="bt bt-wrap" id="dirTraj" disabled={store.running || !!stale} onClick={() => store.trajWithDir()}>{td.toTraj}</button></span>
                </div>
              </div>
            </div>
            <Strip store={store} r={r} bl={bl} textOf={textOf} nameA={nameA} nameB={nameB} />
          </> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{td.wait()}</div></div>}
          {r && (
            <div className="dirstep" role="group" aria-label={td.boundary}>
              <button className="bt" disabled={store.dirSel <= 0} onClick={() => store.pickDirBlock(store.dirSel - 1)} aria-label={td.prev}>◀</button>
              <b>{blockName(td, store.dirSel, nLayer)}</b>
              <button className="bt" disabled={store.dirSel >= r.blocks.length - 1} onClick={() => store.pickDirBlock(store.dirSel + 1)} aria-label={td.next}>▶</button>
              <span className="muted small">{td.stepHint}</span>
            </div>
          )}
          <Study3D make={h => new DirScene(h, hit => pick(hit ? hit.pos : -1))} data={data} title={td.title3d} hint={bl ? blockName(td, bl.layer, nLayer) : ''} note={td.note3d} />
        </ResultPane>
      </div>
    </>
  )
}

export function blockName(td: ReturnType<typeof useT>['dir'], l: number, nLayer: number) {
  return l === 0 ? td.embedBoundary : l >= nLayer ? td.endBoundary : td.enters(l)
}

/** Separation score per boundary (bars), held-out accuracy next to it; a click shows that boundary. */
function ScoreChart({ store, r }: { store: ExperimentStore; r: DirResult }) {
  const td = useT().dir
  const nLayer = store.weights.config.nLayer
  const finite = r.blocks.map(b => b.score).filter(Number.isFinite)
  const max = Math.max(1e-9, ...finite)
  return (
    <div className="pn">
      <p className="h">{td.chartTitle}<span>{td.chartHint}</span></p>
      <div className="dirchart" role="listbox" aria-label={td.chartTitle}>
        <div className="dirrow head"><span>{td.boundary}</span><span>{td.colScore}</span><span className="n">{td.colHeldShort}</span></div>
        {r.blocks.map(b => (
          <button key={b.layer} role="option" aria-selected={store.dirSel === b.layer} className={'dirrow' + (store.dirSel === b.layer ? ' sel' : '')} onClick={() => store.pickDirBlock(b.layer)}
            title={`${blockName(td, b.layer, nLayer)} · ${td.colScore} ${fmt(b.score)} · ${td.colHeld} ${pct(b.heldOut)}`}>
            <span className="mn">{b.layer === 0 ? td.embedShort : b.layer >= nLayer ? td.endShort : b.layer}{b.layer === r.best ? ' ★' : ''}</span>
            <span className="bar"><i style={{ width: `${Math.max(1, (Number.isFinite(b.score) ? Math.max(0, b.score) / max : 1) * 100)}%` }} /><b className="mn">{fmt(b.score)}</b></span>
            <span className="n mn">{pct(b.heldOut)}</span>
          </button>
        ))}
      </div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{td.chartNote}</p>
    </div>
  )
}

/** The sentences along the direction (2D): A above the line, B below, the midpoint in the middle. */
function Strip({ store, r, bl, textOf, nameA, nameB }: { store: ExperimentStore; r: DirResult; bl: DirBlock; textOf: (i: number) => string; nameA: string; nameB: string }) {
  const td = useT().dir
  const half = bl.gap / 2 || 1
  const test = store.dirTestResult
  const vals = [...bl.projA, ...bl.projB].map(v => v / half)
  const tv = test ? test.side[store.dirSel] : null
  const m = Math.max(1.5, ...vals.map(Math.abs), tv !== null ? Math.abs(tv) : 0) * 1.08
  const W = 600, H = 96, X = (v: number) => W / 2 + (v / m) * (W / 2 - 14)
  const nA = r.settings.a.length
  const picked = store.dirPick
  return (
    <div className="pn">
      <p className="h">{td.stripTitle}<span>{td.stripHint}</span></p>
      <svg className="dirstrip" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={td.stripTitle}>
        <line x1={6} y1={H / 2} x2={W - 6} y2={H / 2} stroke="#3a4660" />
        <line x1={X(0)} y1={8} x2={X(0)} y2={H - 8} stroke="#8a93a6" strokeDasharray="3 3" />
        <line x1={X(-1)} y1={H / 2 - 6} x2={X(-1)} y2={H / 2 + 6} stroke={RED} strokeWidth={2} />
        <line x1={X(1)} y1={H / 2 - 6} x2={X(1)} y2={H / 2 + 6} stroke={BLUE} strokeWidth={2} />
        <text x={X(1)} y={H - 4} fill={BLUE} className="vp-l" textAnchor="middle">A {nameA}</text>
        <text x={X(-1)} y={H - 4} fill={RED} className="vp-l" textAnchor="middle">B {nameB}</text>
        <text x={X(0)} y={10} fill="#8a93a6" className="vp-l" textAnchor="middle">{td.midpoint}</text>
        {vals.map((v, i) => (
          <circle key={i} cx={X(v)} cy={H / 2 + (i < nA ? -14 : 14) + ((i % 3) - 1) * 5} r={i === picked ? 6 : 4.5} fill={i < nA ? BLUE : RED}
            stroke={i === picked ? '#fff' : 'none'} strokeWidth={1.5} style={{ cursor: 'pointer' }} onClick={() => store.pickDirSentence(i === picked ? null : i)}>
            <title>{`${i < nA ? 'A' : 'B'} · ${textOf(i)} · ${sideText(v)}`}</title>
          </circle>
        ))}
        {tv !== null && <g><path d={`M${X(tv)},${H / 2 - 26} l-6,-9 h12 z`} fill="#fff" /><title>{`${td.testPoint} · ${sideText(tv)}`}</title></g>}
      </svg>
      {picked !== null && <p className="small" style={{ margin: '4px 0 0' }}><b style={{ color: picked < nA ? BLUE : RED }}>{picked < nA ? 'A' : 'B'}</b> “{textOf(picked)}” · {sideText(vals[picked])}{(picked < nA ? vals[picked] <= 0 : vals[picked] >= 0) ? ` · ${td.wrongSide}` : ''}</p>}
      <p className="muted small" style={{ margin: '4px 0 0' }}>{td.stripNote}</p>
    </div>
  )
}

function TestLine({ side, nameA, nameB }: { side: number; nameA: string; nameB: string }) {
  const td = useT().dir
  return (
    <p style={{ margin: '8px 0 0' }}>
      <b style={{ color: side >= 0 ? BLUE : RED }}>{side >= 0 ? td.fallsA(nameA) : td.fallsB(nameB)}</b> <span className="mn">{sideText(side)}</span>
      <span className="muted small"> · {td.sideScale}</span>
    </p>
  )
}
