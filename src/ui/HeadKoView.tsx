// Two tabs of the Experiment page built on per-head tables: head knockout (switch every part off in turn and rank
// them, with a 3D head tower) and attention sink (how much each head attends to the first token, and what happens
// when the first token changes or is hidden; 2D only).
import { useMemo, useSyncExternalStore } from 'react'
import { showToken } from '../engine/tokenizer'
import { rankParts, type KnockoutResult, type KoCell, type KoPart } from '../engine/headKnockout'
import type { SinkResult } from '../engine/attnSink'
import type { AttribResult } from '../engine/attribution'
import type { ExperimentStore } from './experiment'
import { useT } from './i18n'
import { IOI_PROMPT, pct, PromptBox, ResultPane } from './ExperimentView'
import { Bar, bosId, debugSettings, EIFFEL, HeadMap, pts, sgn, signBg, Study3D, usePick, yellowBg, type TabProps } from './StudyViews'
import { answerToken } from './answerToken'
import { AttribScene, type AttribData } from './three/studyScenes'

const sameSel = (a: KoPart | null, b: KoPart) => !!a && a.kind === b.kind && a.layer === b.layer && (a.kind !== 'head' || (b.kind === 'head' && a.head === b.head))
/** The head index the 3D tower uses for a part: the head, −2 for the whole attention, −1 for the MLP. */
const towerHead = (p: KoPart) => (p.kind === 'head' ? p.head : p.kind === 'attn' ? -2 : -1)
const partOf = (layer: number, head: number): KoPart => (head >= 0 ? { kind: 'head', layer, head } : head === -2 ? { kind: 'attn', layer } : { kind: 'mlp', layer })
const cellAt = (r: KnockoutResult, p: KoPart): KoCell | null => (p.kind === 'head' ? r.heads[p.layer]?.[p.head] : p.kind === 'attn' ? r.attn[p.layer] : r.mlp[p.layer]) ?? null

/** The value drawn for a part: change of the logit difference with an other answer, else of the probability in points. */
function useValue(r: KnockoutResult | null) {
  const byMetric = !!r && r.other !== null
  return { byMetric, v: (c: KoCell | null) => (!r || !c ? NaN : byMetric ? c.metric - r.base.metric : (c.p - r.base.p) * 100) }
}

/** Direct share of a part in the attribution run (logit units), for the comparison column. */
function directShare(a: AttribResult, p: KoPart): number {
  if (p.kind === 'head') return a.heads[p.layer][p.head]
  if (p.kind === 'mlp') return a.mlp[p.layer]
  return a.heads[p.layer].reduce((x, y) => x + y, 0) + a.attnBias[p.layer]
}

// ---------- head knockout ----------

export function KoTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.study
  const tk = ts.ko
  const { opts, ko: r } = store
  const { nLayer, nHead } = store.weights.config
  const ans = answerToken(opts.koAnswer, p.text, p.useChat), oth = answerToken(opts.koOther, p.text, p.useChat)
  const settings = { tokens: p.tokens, answer: ans, other: oth, mode: opts.koMode }
  const stale = r && JSON.stringify(r.settings) !== JSON.stringify(settings)
  const runs = nLayer * nHead + 2 * nLayer
  const example = (text: string, answer: string, other: string) => () => { p.setText(text); if (model.chat) p.setMode('raw'); store.setOpts({ koAnswer: answer, koOther: other }) }
  const { v } = useValue(r)
  const pick = usePick((layer: number, head: number) => store.pickKo(partOf(layer, head)))
  const name = (x: KoPart) => (x.kind === 'head' ? tk.headName(x.layer, x.head) : x.kind === 'attn' ? tk.attnName(x.layer) : tk.mlpName(x.layer))
  const unit = r && r.other !== null ? '' : ` ${tk.unitPts}`
  const data = useMemo<AttribData | null>(() => {
    if (!r) return null
    const z = (c: KoCell | null) => (c ? v(c) : 0)
    return {
      key: `${r.settings.tokens.join()}|${r.settings.mode}|${r.answer}|${r.other}`,
      heads: r.heads.map(row => row.map(z)), attn: r.attn.map(z), mlp: r.mlp.map(z),
      sel: store.koSel ? { layer: store.koSel.layer, head: towerHead(store.koSel) } : null,
      tip: (l, h) => { const part = partOf(l, h), c = cellAt(r, part); return `${name(part)} · ${c ? (r.other !== null ? sgn(v(c)) : pts(v(c))) + unit : tk.notYet}` },
    }
  }, [r, r?.runs, store.koSel, tk]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <Bar store={store} run={() => store.runKo(settings)} canRun={!p.empty} runLabel={tk.run} runTitle={tk.runTitle(runs)}
        openWhy={p.empty ? t.exp.openNeedPrompt : null} onOpen={() => onOpenDebugger(p.tokens, debugSettings(p), p.roles, null)}
        done={r && !store.running ? ts.doneRuns(r.runs, (r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings>
            <p className="h" style={{ marginTop: 6 }}>{ts.attr.answers}<span>{ts.attr.answersHint}</span></p>
            <div className="ansrow">
              <label>{ts.attr.answer}<input id="koAnswer" value={opts.koAnswer} placeholder={ts.auto} spellCheck={false} onChange={e => store.setOpts({ koAnswer: e.target.value })} /><span className="mn">{ans !== null ? showToken(ans) : ''}</span></label>
              <label>{ts.attr.other}<input id="koOther" value={opts.koOther} placeholder={ts.attr.none} spellCheck={false} onChange={e => store.setOpts({ koOther: e.target.value })} /><span className="mn">{oth !== null ? showToken(oth) : ''}</span></label>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{tk.mode}</p>
            <div className="modes" role="radiogroup" aria-label={tk.mode}>
              {(['zero', 'mean'] as const).map(m => (
                <button key={m} className={'bt' + (opts.koMode === m ? ' on' : '')} role="radio" aria-checked={opts.koMode === m} title={tk.modeTitle[m]}
                  onClick={() => store.setOpts({ koMode: m })}>{tk.modes[m]}</button>
              ))}
            </div>
            <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.runsLine(runs)}</p>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            <button className="sample" onClick={example(IOI_PROMPT, ' Mary', ' John')} title={tk.exampleNote}>“{IOI_PROMPT}” → “ Mary” − “ John”</button>
            <button className="sample" onClick={example(EIFFEL, ' Paris', '')}>“{EIFFEL}” → “ Paris”</button>
            {model.id !== 'gpt2' && <p className="muted small" style={{ margin: '4px 0 0' }}>{ts.exampleOther}</p>}
          </PromptBox>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{tk.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="headko" stale={!!stale} has={!!r} live>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <KoResult store={store} r={r} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tk.wait()}</div></div>}
          <Study3D make={h => new AttribScene(h, hit => { if (hit) pick(hit.pos, hit.head ?? -1) })} data={data} title={tk.title3d} hint={tk.hint3d} />
        </ResultPane>
      </div>
    </>
  )
}

function KoMap({ r, sel, onPick, v, tip }: { r: KnockoutResult; sel: KoPart | null; onPick: (p: KoPart) => void; v: (c: KoCell | null) => number; tip: (p: KoPart, c: KoCell | null) => string }) {
  const L = r.heads.length, H = r.heads[0]?.length ?? 0
  let max = 0
  const see = (c: KoCell | null) => { const x = v(c); if (Number.isFinite(x)) max = Math.max(max, Math.abs(x)) }
  r.heads.forEach(row => row.forEach(see)); r.attn.forEach(see); r.mlp.forEach(see)
  const cell = (part: KoPart, key: string) => {
    const c = cellAt(r, part)
    const x = v(c)
    return <button key={key} className={'pc' + (sameSel(sel, part) ? ' sel' : '')} style={{ background: Number.isFinite(x) ? signBg(x, max) : 'transparent' }}
      title={tip(part, c)} onClick={() => c && onPick(part)} />
  }
  return (
    <div className="pmap" style={{ gridTemplateColumns: `34px repeat(${H}, minmax(14px, 1fr)) 6px 30px 30px` }}>
      <span />
      {Array.from({ length: H }, (_, h) => <i key={h}>{h}</i>)}
      <span /><i>Attn</i><i>MLP</i>
      {Array.from({ length: L }, (_, l) => [
        <i key={'l' + l}>B{l}</i>,
        ...Array.from({ length: H }, (_, h) => cell({ kind: 'head', layer: l, head: h }, `${l}.${h}`)),
        <span key={'s' + l} />,
        cell({ kind: 'attn', layer: l }, 'a' + l),
        cell({ kind: 'mlp', layer: l }, 'm' + l),
      ])}
    </div>
  )
}

function KoResult({ store, r }: { store: ExperimentStore; r: KnockoutResult }) {
  const t = useT()
  const ts = t.study
  const tk = ts.ko
  const { byMetric, v } = useValue(r)
  const a = showToken(r.answer), o = r.other !== null ? showToken(r.other) : null
  const name = (x: KoPart) => (x.kind === 'head' ? tk.headName(x.layer, x.head) : x.kind === 'attn' ? tk.attnName(x.layer) : tk.mlpName(x.layer))
  const fmt = (x: number) => (byMetric ? sgn(x) : pts(x))
  const unit = byMetric ? '' : ` ${tk.unitPts}`
  const tip = (part: KoPart, c: KoCell | null) => (c ? `${name(part)}: ${fmt(v(c))}${unit} · ${tk.topThen(showToken(c.top.id), pct(c.top.p))}` : `${name(part)}: ${tk.notYet}`)
  const ranked = rankParts(r, byMetric).slice(0, 12)
  const attr = store.koAttr && store.koAttr.settings.tokens.join() === r.settings.tokens.join() && store.koAttr.answer === r.answer && store.koAttr.other === r.other ? store.koAttr : null
  const sel = store.koSel
  const selCell = sel ? cellAt(r, sel) : null
  const done = r.runs === r.total
  return (
    <div className="pmaps2 ko">
      <div className="pn">
        <p className="h">{o ? tk.titleLD(a, o) : tk.titleP(a)}<span>{tk.baseLine(o ? r.base.metric.toFixed(2) : pct(r.base.p))}{!done ? ` · ${r.runs} / ${r.total}` : ''}</span></p>
        <KoMap r={r} sel={sel} onPick={x => store.pickKo(x)} v={v} tip={tip} />
        <div className="leg" style={{ marginTop: 8 }}><span><i style={{ background: '#ff5a4f' }} />{tk.legendDown(a)}</span><span><i style={{ background: '#4c8dff' }} />{tk.legendUp(a)}</span></div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.mapNote(r.settings.mode === 'zero' ? tk.modes.zero : tk.modes.mean)}</p>
      </div>
      <div className="pn">
        <p className="h">{tk.rankTitle}<span>{byMetric ? tk.unitLogit : tk.unitPts}</span></p>
        <div className="tblscroll"><table className="t5 kotable">
          {attr && <thead><tr><th>{tk.colPart}</th><th className="n">{tk.colChange}</th><th className="n" title={tk.colDirectTitle}>{tk.colDirect}</th><th className="n" title={tk.colTotalTitle}>{tk.colTotal}</th></tr></thead>}
          <tbody>
            {ranked.map(x => {
              const d = byMetric ? x.dm : x.dp * 100
              return (
                <tr key={`${x.part.kind}${x.part.layer}.${x.part.kind === 'head' ? x.part.head : ''}`} className={sameSel(sel, x.part) ? 'on' : ''} style={{ cursor: 'pointer' }} title={tk.rowTitle} onClick={() => store.pickKo(x.part)}>
                  <td>{name(x.part)}</td>
                  <td className={'n ' + (d >= 0 ? 'up' : 'dn')}>{fmt(d)}</td>
                  {attr && <><td className="n">{sgn(directShare(attr, x.part))}</td><td className="n">{sgn(-x.dm)}</td></>}
                </tr>
              )
            })}
          </tbody>
        </table></div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.rankNote}</p>
        {done && !attr && <button className="bt bt-wrap" style={{ marginTop: 8 }} disabled={store.running} onClick={() => store.runKoAttr()} title={tk.compareTitle}>{tk.compare}</button>}
        {attr && <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.compareNote(r.settings.mode === 'mean')}</p>}
        {sel && selCell && <>
          <p className="h" style={{ marginTop: 10 }}>{ts.picked(name(sel))}</p>
          <p style={{ margin: '0 0 6px' }}><b className={v(selCell) >= 0 ? 'up' : 'dn'}>{fmt(v(selCell))}{unit}</b> <span className="muted small">{tk.pickedLine(pct(selCell.p), showToken(selCell.top.id))}</span></p>
          <button className="bt bt-wrap" disabled={store.running} onClick={() => store.switchOffPart(sel)} title={tk.switchOffTitle}>{tk.switchOff}</button>
          {r.settings.mode === 'mean' && <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.switchOffMeanNote}</p>}
        </>}
      </div>
    </div>
  )
}

// ---------- attention sink ----------

export function SinkTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.study
  const tn = ts.sink
  const { opts, sink: r } = store
  const ans = answerToken(opts.sinkAnswer, p.text, p.useChat)
  const bos = bosId()
  const settings = { tokens: p.tokens, answer: ans, bos }
  const stale = r && JSON.stringify({ ...r.settings }) !== JSON.stringify(settings)
  const example = (text: string, answer: string) => () => { p.setText(text); if (model.chat) p.setMode('raw'); store.setOpts({ sinkAnswer: answer }) }
  return (
    <>
      <Bar store={store} run={() => store.runSink(settings)} canRun={!p.empty} runLabel={tn.run} runTitle={tn.runTitle}
        openWhy={p.empty ? t.exp.openNeedPrompt : null} onOpen={() => onOpenDebugger(p.tokens, debugSettings(p), p.roles, null)}
        done={r ? ts.doneIn((r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings>
            <p className="h" style={{ marginTop: 6 }}>{ts.attr.answers}<span>{ts.attr.answersHint}</span></p>
            <div className="ansrow">
              <label>{ts.attr.answer}<input id="sinkAnswer" value={opts.sinkAnswer} placeholder={ts.auto} spellCheck={false} onChange={e => store.setOpts({ sinkAnswer: e.target.value })} /><span className="mn">{ans !== null ? showToken(ans) : ''}</span></label>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            <button className="sample" onClick={example(IOI_PROMPT, ' Mary')}>“{IOI_PROMPT}” → “ Mary”</button>
            <button className="sample" onClick={example(EIFFEL, ' Paris')}>“{EIFFEL}” → “ Paris”</button>
          </PromptBox>
          <div className="pn"><details className="how" open><summary>{ts.howTitle}</summary><p className="muted small">{tn.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="sink" stale={!!stale} has={!!r}>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{ts.stale}</p>}
          {r ? <SinkResultView store={store} r={r} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tn.wait()}</div></div>}
        </ResultPane>
      </div>
    </>
  )
}

function SinkResultView({ store, r }: { store: ExperimentStore; r: SinkResult }) {
  const t = useT()
  const ts = t.study
  const tn = ts.sink
  const max = Math.max(...r.share.flat(), 1e-9)
  const all = r.share.flat()
  const mean = all.reduce((x, y) => x + y, 0) / (all.length || 1)
  const sel = store.sinkSel
  const a = showToken(r.answer)
  const first = showToken(r.settings.tokens[0])
  const normMax = Math.max(...r.normFirst, ...r.normOthers.filter(Number.isFinite), 1e-9)
  return (
    <>
      <div className="pmaps2 ko">
        <div className="pn">
          <p className="h">{tn.mapTitle}<span>{tn.meanLine(pct(mean))}</span></p>
          {r.settings.tokens.length < 2
            ? <p className="muted small">{tn.oneToken}</p>
            : <HeadMap values={r.share} color={x => yellowBg(x, max)} sel={sel} onPick={(layer, head) => store.pickSink({ layer, head })}
              cellTitle={(l, h, x) => tn.cellTip(tn.headName(l, h), pct(x))} />}
          <p className="muted small" style={{ margin: '6px 0 0' }}>{tn.mapNote(first)}</p>
        </div>
        <div className="pn">
          <p className="h">{tn.runsTitle(a)}</p>
          <div className="tblscroll"><table className="t5 kotable">
            <thead><tr><th>{tn.colRun}</th><th className="n">{tn.colP}</th><th>{tn.colTop}</th><th className="n" title={tn.colSinkTitle}>{tn.colSink}</th></tr></thead>
            <tbody>{r.runs.map(x => (
              <tr key={x.variant} title={tn.variantTitles[x.variant]}>
                <td>{tn.variants[x.variant]}</td>
                {x.p === null
                  ? <td colSpan={3} className="muted small">{x.variant === 'prepend' && r.settings.bos === null ? tn.noBos : tn.notRun[x.variant === 'prepend' ? 'prepend' : 'hide']}</td>
                  : <><td className="n">{pct(x.p)}</td><td className="toptok">{x.top[0] ? <>{showToken(x.top[0].id)}<small>{pct(x.top[0].p)}</small></> : ''}</td><td className="n">{x.sinkMean === null ? '' : pct(x.sinkMean)}</td></>}
              </tr>
            ))}</tbody>
          </table></div>
          <p className="muted small" style={{ margin: '6px 0 0' }}>{tn.runsNote}</p>
        </div>
      </div>
      {sel && <HeadAttention r={r} layer={sel.layer} head={sel.head} />}
      <div className="pn">
        <p className="h">{tn.normTitle}<span>{tn.normHint}</span></p>
        <div className="tblscroll"><table className="t5 sinknorm">
          <thead><tr><th>{tn.colWhere}</th><th>{tn.colFirst(first)}</th><th>{tn.colOthers}</th><th className="n">{tn.colRatio}</th></tr></thead>
          <tbody>{r.normFirst.map((f, l) => {
            const o = r.normOthers[l]
            return (
              <tr key={l}>
                <td>{l === 0 ? tn.embed : tn.after(l - 1)}</td>
                <td><span className="nbar"><i style={{ width: `${(f / normMax) * 100}%`, background: '#ffbf3c' }} /></span><span className="n">{f.toFixed(1)}</span></td>
                <td>{Number.isFinite(o) && <><span className="nbar"><i style={{ width: `${(o / normMax) * 100}%`, background: '#4c8dff' }} /></span><span className="n">{o.toFixed(1)}</span></>}</td>
                <td className="n">{Number.isFinite(o) && o > 0 ? `×${(f / o).toFixed(1)}` : ''}</td>
              </tr>
            )
          })}</tbody>
        </table></div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{tn.normNote}</p>
      </div>
    </>
  )
}

/** One head's attention as a lower-triangular grid: rows = query, columns = key (as in the Debugger). */
function HeadAttention({ r, layer, head }: { r: SinkResult; layer: number; head: number }) {
  const tn = useT().study.sink
  const rows = r.model.attnProbs(layer)[head]
  const toks = r.settings.tokens
  const T = toks.length
  const labels = useMemo(() => toks.map(showToken), [toks])
  const cell = Math.max(6, Math.min(22, Math.floor(560 / Math.max(1, T))))
  const lw = Math.min(110, Math.max(...labels.map(l => l.length)) * 6.5 + 8)
  const W = lw + T * cell + 4, H = 16 + T * cell + 4
  return (
    <div className="pn">
      <p className="h">{tn.headTitle(tn.headName(layer, head))}<span>{tn.headHint(pct(r.share[layer][head]))}</span></p>
      <div className="sinkattn">
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={tn.headTitle(tn.headName(layer, head))}>
          <text x={lw + cell / 2} y={11} className="a2d-cap" textAnchor="middle">0</text>
          {T > 1 && <text x={lw + (T - 0.5) * cell} y={11} className="a2d-cap" textAnchor="middle">{T - 1}</text>}
          {labels.map((l, i) => (
            <g key={i}>
              {cell >= 10 && <text x={lw - 4} y={16 + i * cell + cell * 0.7} className="a2d-cap" textAnchor="end">{l.length > 14 ? l.slice(0, 13) + '…' : l}</text>}
              {Array.from({ length: i + 1 }, (_, j) => {
                const w = rows[i]?.[j] ?? 0
                return <rect key={j} x={lw + j * cell} y={16 + i * cell} width={cell - 1} height={cell - 1} fill={j === 0 ? `rgba(255,191,60,${0.06 + 0.94 * w})` : `rgba(76,141,255,${0.06 + 0.94 * w})`}>
                  <title>{tn.cellAttn(i, labels[i], j, labels[j], pct(w))}</title>
                </rect>
              })}
            </g>
          ))}
        </svg>
      </div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{tn.headNote}</p>
    </div>
  )
}
