// Steering tab of the Experiment page: build a direction from two prompts (A − B), add it at one block with several
// strengths, and show the texts one above the other.
import { useMemo, useSyncExternalStore } from 'react'
import { Info } from './Info'
import { decode, encode, isSpecial, showToken } from '../engine/tokenizer'
import type { ModelDef } from '../engine/models'
import { scaleText } from '../engine/ablation'
import { steerPlane, sweepScales } from '../engine/steering'
import { steerLabel, type ExperimentStore } from './experiment'
import { useT } from './i18n'
import { DeviceTag, PromptBox, ResultPane, RunProgress, ScoreView, type OpenDebugger, type PromptState } from './ExperimentView'

/** Examples (labels and notes are in the dictionaries, steer.presets, same order). Chosen on GPT-2 small. */
const PRESETS: { a: string; b: string; layer: number; max: number; prompt: string }[] = [
  { a: 'Love', b: 'Hate', layer: 6, max: 1, prompt: 'I think that you are' },
  { a: 'Happy', b: 'Sad', layer: 4, max: 1, prompt: 'Today I feel' },
  { a: ' weddings', b: '', layer: 4, max: 0.5, prompt: 'I went up to my friend and said' },
]

const num = (s: number) => scaleText(s).slice(1)

export function SteerTab({ store, model, p, onOpenDebugger }: { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const te = t.exp
  const ts = t.steer
  const { opts, running, steer: r } = store
  const { tokens, roles, settings, empty } = p
  const nLayer = store.weights.config.nLayer
  const scales = sweepScales(opts.steerMax, opts.steerFive)
  const aTok = encode(opts.steerA), bTok = encode(opts.steerB)
  // a direction handed over from the Direction tab replaces A − B (and fixes the block) until it is cleared
  const dir = store.steerDir
  const layer = dir ? dir.layer : opts.steerLayer
  const noA = !dir && opts.steerA.trim() === ''
  const stale = r && (r.prompt.join() !== tokens.join() || JSON.stringify(r.settings) !== JSON.stringify(settings) || r.vec.layer !== layer
    || store.steerUsed !== dir || (!dir && (store.steerText.a !== opts.steerA || store.steerText.b !== opts.steerB)) || r.runs.map(x => x.scale).join() !== scales.join())

  const usePreset = (i: number) => {
    const x = PRESETS[i]
    store.setOpts({ steerA: x.a, steerB: x.b, steerLayer: Math.min(x.layer, nLayer - 1), steerMax: x.max, steerFive: true })
    p.setText(x.prompt)
    if (model.chat) p.setMode('raw')
  }
  const openDebugger = () => {
    const { steer, base } = store.steerPicked()
    if (r && base) onOpenDebugger(r.prompt, r.settings, roles && roles.length === r.prompt.length ? roles : null, base, steer)
  }

  return (
    <>
      <div className="toolbar">
        {running
          ? <button className="bt p" onClick={() => store.cancel()}>{te.cancel}</button>
          : <button className="bt p" id="steerRun" disabled={empty || noA} onClick={() => store.runSteer(tokens, settings)} title={noA ? ts.emptyA : ts.runTitle}>{ts.run}</button>}
        <button className={'bt' + (opts.greedy ? ' on' : '')} onClick={() => store.setOpts({ greedy: !opts.greedy })} title={te.greedyTitle}>{opts.greedy ? '✓ ' : ''}{te.temp0}</button>
        <label className="bt" style={{ fontWeight: 400 }}>{te.newTokens}
          <input type="number" min={1} max={200} value={opts.newTokens} onChange={e => store.setOpts({ newTokens: +e.target.value })} style={{ width: 64, padding: '2px 6px' }} />
        </label>
        <span className="sep" />
        {(() => {
          const why = running ? te.openWait : !r ? ts.openNeedRun : stale ? ts.openStale : null
          return <span title={why ?? ts.openTitle}><button className="bt dbgbtn" id="steerDbg" disabled={!!why} onClick={openDebugger}>{te.openDebugger}</button></span>
        })()}
        <span className="status">
          {running ? <>{t.engine(store.phase)}{store.total > 1 ? te.tokenOf(store.done + 1, store.total) : ''}…</> : r ? <>{(r.ms / 1000).toFixed(1)} s<DeviceTag device={r.device} /></> : ''}
        </span>
        <RunProgress store={store} />
      </div>
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn steerset">
            {dir ? (
              <div className="steerdir" id="steerDir">
                <p className="h">{ts.fromDir}<span>{ts.fromDirHint}</span></p>
                <p style={{ margin: '0 0 6px' }}><b>{dir.label}</b> · {t.dbg.block} {dir.layer}</p>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button className="bt" disabled={running} onClick={() => store.setOpts({ tab: 'dir' })}>{ts.dirBack}</button>
                  <button className="bt" disabled={running} onClick={() => store.clearSteerDir()} title={ts.dirClearTitle}>{ts.dirClear}</button>
                </div>
              </div>
            ) : <>
              <p className="h">{ts.a}<span>{ts.tokens(aTok.length)}</span></p>
              <input id="steerA" className="steerin" value={opts.steerA} spellCheck={false} onChange={e => store.setOpts({ steerA: e.target.value })} />
              <p className="h">{ts.b}<span>{opts.steerB === '' ? ts.bEmpty : ts.tokens(bTok.length)}</span></p>
              <input id="steerB" className="steerin" value={opts.steerB} spellCheck={false} onChange={e => store.setOpts({ steerB: e.target.value })} />
              {(aTok.length > 12 || bTok.length > 12) && <p className="muted small" style={{ margin: '0 0 6px' }}>{ts.longPrompt}</p>}
            </>}
            <p className="h">{ts.layer}<span>{dir ? ts.layerFixed : ts.layerHint(layer)}</span></p>
            <div className="layerpick" role="radiogroup" aria-label={ts.layer}>
              {Array.from({ length: nLayer }, (_, l) => (
                <button key={l} role="radio" aria-checked={layer === l} className={layer === l ? 'on' : ''} disabled={!!dir && l !== layer} title={ts.layerTitle(l)} onClick={() => store.setOpts({ steerLayer: l })}>{l}</button>
              ))}
            </div>
            <p className="h" style={{ marginTop: 10 }}>{ts.strength}<span>{ts.strengthHint(scales.map(s => (s > 0 ? '+' : '') + num(s)).join(', '))}</span></p>
            <div className="strength">
              <span className="mn">−4</span>
              <input id="steerMax" type="range" min={-4} max={4} step={0.05} value={opts.steerMax} onChange={e => store.setOpts({ steerMax: +e.target.value })} aria-label={ts.strength} />
              <span className="mn">+4</span>
              <input type="number" min={-20} max={20} step={0.05} value={opts.steerMax} onChange={e => { const v = +e.target.value; if (Number.isFinite(v)) store.setOpts({ steerMax: Math.max(-20, Math.min(20, v)) }) }} style={{ width: 64, padding: '2px 6px' }} aria-label={ts.strength} />
            </div>
            <p className="muted small" style={{ margin: '4px 0 0' }}>{ts.signHint}</p>
            <div className="modes" role="radiogroup" aria-label={ts.strength} style={{ marginTop: 6 }}>
              <button className={'bt' + (opts.steerFive ? ' on' : '')} role="radio" aria-checked={opts.steerFive} title={ts.fiveTitle} onClick={() => store.setOpts({ steerFive: true })}>{ts.five}</button>
              <button className={'bt' + (!opts.steerFive ? ' on' : '')} role="radio" aria-checked={!opts.steerFive} title={ts.oneTitle} onClick={() => store.setOpts({ steerFive: false })}>{ts.one}</button>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{ts.vector}{r && <span>{steerLabel(store.steerText.a, r.vec.bPadded ? '' : store.steerText.b)} · {t.dbg.block} {r.vec.layer}</span>}</p>
            {r ? <VectorCard store={store} /> : <p className="muted small" style={{ margin: 0 }}>{ts.vecWait}</p>}
            {r && <VectorPlane store={store} />}
            <details className="how"><summary>{ts.howTitle}</summary><p className="muted small">{ts.how()}</p></details>
          </div>
          <PromptBox model={model} p={p} title={ts.prompt}>
            <p className="h" style={{ marginTop: 6 }}>{ts.examples}</p>
            {PRESETS.map((x, i) => (
              <button key={i} className="sample" onClick={() => usePreset(i)} title={ts.presets[i].note}>
                {ts.presets[i].label} · “{x.prompt}”
              </button>
            ))}
            {model.id !== 'gpt2' && <p className="muted small" style={{ margin: '4px 0 6px' }}>{ts.exampleOther}</p>}
          </PromptBox>
        </div>
        <ResultPane store={store} tab="steer" stale={!!stale} has={!!r}>
          {r ? <SteerResults store={store} stale={!!stale && !store.running} /> : <div className="pn"><p className="h">{ts.results}</p><div className="muted">{ts.wait()}</div></div>}
        </ResultPane>
      </div>
    </>
  )
}

function VectorCard({ store }: { store: ExperimentStore }) {
  const ts = useT().steer
  const v = store.steer!.vec
  const max = Math.max(v.norm, v.residNorm) || 1
  return (
    <div className="veccard">
      <div className="vbar"><span>{ts.vecLen}<Info k="l2" /></span><i style={{ width: `${(v.norm / max) * 100}%`, background: 'var(--Y)' }} /><b className="mn">{v.norm.toFixed(1)}</b></div>
      <div className="vbar"><span>{ts.residLen}</span><i style={{ width: `${(v.residNorm / max) * 100}%`, background: '#5a6578' }} /><b className="mn">{v.residNorm.toFixed(1)}</b></div>
      <div className="vtoks"><span className="muted">{ts.raises}</span>{v.up.map(x => <span key={x.id} className="up" title={x.v.toFixed(2)}>{showToken(x.id)}</span>)}</div>
      <div className="vtoks"><span className="muted">{ts.lowers}</span>{v.down.map(x => <span key={x.id} className="dn" title={x.v.toFixed(2)}>{showToken(x.id)}</span>)}</div>
      <p className="muted small" style={{ margin: '4px 0 0' }}>{ts.projNote}</p>
    </div>
  )
}

/** Colour of a strength: blue for positive (toward A), red for negative (toward B), white for 0. */
const scaleColor = (s: number) => (s > 0 ? '#7fb0ff' : s < 0 ? '#ff8a82' : '#e6e9ef')

/** A, B, A − B and the prompt's steered positions in a 2D plane of the residual stream (see steerPlane). */
function VectorPlane({ store }: { store: ExperimentStore }) {
  const ts = useT().steer
  const r = store.steer!
  const pl = useMemo(() => steerPlane(r.vec, r.promptRow), [r])
  const W = 360, H = 200, padX = 72, padY = 34
  const steered = pl.prompt ? r.runs.map((run, i) => ({ i, s: run.scale, p: [pl.prompt![0] + run.scale * pl.step, pl.prompt![1]] as [number, number] })) : []
  const pts: [number, number][] = [pl.a, pl.b, ...steered.map(x => x.p)]
  const x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]))
  const y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]))
  const k = Math.min((W - 2 * padX) / (x1 - x0 || 1), (H - 2 * padY) / (y1 - y0 || 1))
  const cx = (W - k * (x1 - x0)) / 2, cy = (H - k * (y1 - y0)) / 2
  const X = (p: [number, number]) => cx + (p[0] - x0) * k
  // the prompt is above the line A–B (its vertical coordinate is a distance, never below 0)
  const Y = (p: [number, number]) => H - cy - (p[1] - y0) * k
  const aName = `A “${store.steerText.a}”`, bName = r.vec.bPadded ? 'B “␣…”' : `B “${store.steerText.b}”`
  const sel = store.steerSel
  const lineY = Y(pl.a)
  return (
    <>
      <p className="h" style={{ marginTop: 10 }}>{ts.plane}<span>{ts.planeHint}</span></p>
      <svg className="vplane" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ts.plane}>
        <defs>
          <marker id="vp-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#ffbf3c" /></marker>
        </defs>
        {pl.prompt && <>
          <line x1={X(pl.b)} y1={lineY} x2={X(steered.find(x => x.s === 0)?.p ?? pl.prompt)} y2={Y(pl.prompt)} stroke="#ff8a82" strokeOpacity={0.35} strokeDasharray="2 3" />
          <line x1={X(pl.a)} y1={lineY} x2={X(steered.find(x => x.s === 0)?.p ?? pl.prompt)} y2={Y(pl.prompt)} stroke="#7fb0ff" strokeOpacity={0.35} strokeDasharray="2 3" />
        </>}
        <line x1={X(pl.b)} y1={lineY} x2={X(pl.a)} y2={lineY} stroke="#ffbf3c" strokeWidth={3} markerEnd="url(#vp-v)" />
        <circle cx={X(pl.b)} cy={lineY} r={5} fill="#ff8a82" />
        <circle cx={X(pl.a)} cy={lineY} r={5} fill="#7fb0ff" />
        <text x={X(pl.b) + 4} y={lineY + 18} className="vp-l" fill="#ff8a82" textAnchor="end">{bName}</text>
        <text x={X(pl.a) - 4} y={lineY + 18} className="vp-l" fill="#7fb0ff" textAnchor="start">{aName}</text>
        <text x={(X(pl.a) + X(pl.b)) / 2} y={lineY - 9} className="vp-l" fill="#ffbf3c" textAnchor="middle">A − B</text>
        {steered.length > 1 && <line x1={X(steered[0].p)} y1={Y(steered[0].p)} x2={X(steered[steered.length - 1].p)} y2={Y(steered[steered.length - 1].p)} stroke="#5a6578" strokeDasharray="4 3" />}
        {steered.map(x => (
          <g key={x.i} style={{ cursor: 'pointer' }} onClick={() => !store.running && store.selectSteer(x.i)}>
            <circle cx={X(x.p)} cy={Y(x.p)} r={x.i === sel ? 6 : 4} fill={scaleColor(x.s)} stroke={x.i === sel ? '#fff' : 'none'} strokeWidth={1.5} />
            <text x={X(x.p)} y={Y(x.p) - 10} className="vp-l mn" fill={scaleColor(x.s)} textAnchor="middle">{x.s > 0 ? '+' : ''}{num(x.s)}</text>
          </g>
        ))}
        {pl.prompt && <text x={X(pl.prompt)} y={Y(pl.prompt) - 24} className="vp-l" fill="#e6e9ef" textAnchor="middle">{ts.planePrompt}</text>}
      </svg>
      <p className="muted small" style={{ margin: '4px 0 0' }}>{ts.planeNote(r.vec.vector.length, r.vec.layer, !!pl.prompt)}</p>
    </>
  )
}

function SteerResults({ store, stale }: { store: ExperimentStore; stale: boolean }) {
  const t = useT()
  const ts = t.steer
  const r = store.steer!
  const sel = store.steerSel
  const picked = r.runs[sel]
  const scores = store.steerScores.get(sel)
  const plain = (ids: number[]) => decode(ids.filter(id => !isSpecial(id)))
  const promptText = plain(r.prompt)
  return (
    <>
      {stale && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
      <div className="pn">
        <p className="h">{ts.results}<span>{ts.resultsHint}</span></p>
        <div className="sweep" role="listbox" aria-label={ts.results}>
          {r.runs.map((run, i) => (
            <button key={i} role="option" aria-selected={i === sel} className={'swrow' + (i === sel ? ' sel' : '')} onClick={() => store.selectSteer(i)} disabled={store.running}>
              <span className={'k mn' + (run.scale > 0 ? ' pos' : run.scale < 0 ? ' neg' : '')}>{run.scale > 0 ? '+' : ''}{num(run.scale)}</span>
              <span className="tx"><em>{promptText}</em>{plain(run.ids)}{run.scale === 0 && <small> · {ts.unmodified}</small>}</span>
            </button>
          ))}
        </div>
      </div>
      {picked && picked.scale !== 0
        ? scores
          ? <ScoreView scores={scores} title={<>{ts.cmpTitle((picked.scale > 0 ? '+' : '') + num(picked.scale))} <span className="muted">· {ts.cmpHint}</span></>}
            legBase={ts.legBase} legOther={ts.legSteer} note={ts.cmpNote} colBase={ts.colBase} colOther={ts.colSteer}
            modelId={store.modelId} prompt={r.prompt} tab="steer"
            label={`${steerLabel(store.steerText.a, r.vec.bPadded ? '' : store.steerText.b)} · ${t.dbg.block} ${r.vec.layer} · ${(picked.scale > 0 ? '+' : '') + num(picked.scale)}`} />
          : <div className="pn"><p className="h">{ts.cmpTitle((picked.scale > 0 ? '+' : '') + num(picked.scale))}</p><div className="muted">…</div></div>
        : <div className="pn"><div className="muted small">{ts.cmpPick}</div></div>}
    </>
  )
}
