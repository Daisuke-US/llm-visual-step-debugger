// Two input/output studies of the Experiment page that do not look inside the model:
//  - Sampling: the same prompt generated many times with up to three sampling settings (engine/sampling.ts).
//  - Tokenization: how ways of writing the same thing are cut into tokens, and an unusual cut (engine/tokenization.ts).
import { useMemo, useState, useSyncExternalStore } from 'react'
import { decode, decodeToken, showToken, tokenBytes } from '../engine/tokenizer'
import { atTemperature, type ColumnResult, type SampleColumn, type SamplingResult } from '../engine/sampling'
import { byteMap, variantLines, type NextToken, type SplitMode, type SplitResult, type VariantRow } from '../engine/tokenization'
import { cleanColumn, SAMPLE_COLUMNS, SAMPLE_LEN, SAMPLE_RUNS, type ExperimentStore } from './experiment'
import { useT } from './i18n'
import { pct, PromptBox, ResultPane, stored, type OpenDebugger, type PromptState } from './ExperimentView'
import { Bar, Study3D, usePick } from './StudyViews'
import { SamplingScene, type SampleTreeData } from './three/samplingScene'
import type { ModelDef } from '../engine/models'
import type { GenSettings } from '../engine/session'

type TabProps = { store: ExperimentStore; model: ModelDef; p: PromptState; onOpenDebugger: OpenDebugger }

/** Colour of each settings column (A, B, C), the same in the bars, the outputs and the 3D trees. */
export const COL_COLORS = ['#4c8dff', '#ffbf3c', '#2fc47a']
export const colName = (i: number) => String.fromCharCode(65 + i)

/** Short description of a column: "temperature 0.7 · top-p 0.9". */
function useColText() {
  const ts = useT().samp
  return (c: SampleColumn) => {
    if (c.temperature <= 0) return ts.greedy + (c.repetitionPenalty !== 1 ? ` · ${ts.penaltyShort} ${c.repetitionPenalty}` : '')
    const parts = [`${ts.tempShort} ${c.temperature}`]
    if (c.topK > 0) parts.push(`top-k ${c.topK}`)
    if (c.topP < 1) parts.push(`top-p ${c.topP}`)
    if (c.repetitionPenalty !== 1) parts.push(`${ts.penaltyShort} ${c.repetitionPenalty}`)
    return parts.join(' · ')
  }
}

const textOf = (ids: number[]) => ids.map(showToken).join('')
/** Generated text as people read it: real spaces, line breaks as ↵ (the token chips elsewhere show ␣). */
const plainText = (ids: number[]) => decode(ids).replace(/\r?\n/g, '↵')

// ---------- Sampling ----------

export function SampleTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const ts = t.samp
  const colText = useColText()
  const { opts, samp: r } = store
  const settings = { prompt: p.tokens, columns: opts.sampCols, runs: opts.sampRuns, length: opts.sampLen }
  const stale = r && JSON.stringify(r.settings) !== JSON.stringify(settings)
  const sel = store.sampSel
  const group = r && sel ? r.columns[sel.col]?.groups[sel.group] : undefined
  const home: GenSettings = { ...model.defaults, ...stored<GenSettings>('lsd.settings.' + model.id) }
  const setCol = (i: number, c: Partial<SampleColumn>) => store.setOpts({ sampCols: opts.sampCols.map((x, k) => (k === i ? { ...x, ...c } : x)) })
  const clean = (i: number) => store.setOpts({ sampCols: opts.sampCols.map((x, k) => (k === i ? cleanColumn(x) : x)) })
  const total = opts.sampCols.reduce((a, c) => a + (c.temperature <= 0 ? 1 : opts.sampRuns), 0)
  const open = () => {
    if (!r || !sel || !group) return
    const c = r.columns[sel.col].col
    const roles = r.settings.prompt.join() === p.tokens.join() ? p.roles : null
    onOpenDebugger(r.settings.prompt, { ...p.settings, ...c, maxNewTokens: r.settings.length, seed: group.seeds[0] }, roles, null)
  }
  const example = (s: string) => () => { p.setText(s); if (model.chat) p.setMode('raw') }
  const pick = usePick((col: number, path: number[]) => {
    const g = store.samp?.columns[col]?.groups.findIndex(x => path.every((id, i) => x.ids[i] === id))
    if (g !== undefined && g >= 0) store.pickSample(col, g)
  })
  const data = useMemo<SampleTreeData | null>(() => r && r.columns.length ? {
    key: `${r.ms > 0 ? r.settings.prompt.join() : ''}|${r.columns.length}|${JSON.stringify(r.settings.columns)}|${r.settings.runs}|${r.settings.length}`,
    trees: r.columns.map((c, i) => ({ root: c.tree, color: COL_COLORS[i], title: `${colName(i)} · ${colText(c.col)}`, runs: c.runs.length })),
    tokenText: showToken,
    sel: sel && group ? { col: sel.col, ids: group.ids } : null,
    tip: (col, path, count) => `${colName(col)} · ${path.length ? textOf(path) : ts.promptNode} · ${ts.runsThrough(count, r.columns[col].runs.length)}`,
  } : null, [r, r?.columns.length, sel, group, ts]) // eslint-disable-line react-hooks/exhaustive-deps
  const num = (v: number, min: number, max: number, set: (n: number) => void, id: string) => (
    <input id={id} type="number" min={min} max={max} value={v} style={{ width: 64, padding: '2px 6px' }}
      onChange={e => set(Math.min(max, Math.max(0, Math.trunc(+e.target.value) || 0)))} onBlur={() => { if (v < min) set(min) }} />
  )
  return (
    <>
      <Bar store={store} run={() => store.runSampling(settings)} canRun={!p.empty} runLabel={ts.run} runTitle={ts.runTitle}
        openWhy={p.empty ? t.exp.openNeedPrompt : !r ? ts.openNeedRun : !group ? ts.pickOutput : null} onOpen={open}
        done={r && !store.running ? t.study.doneRuns(r.columns.reduce((a, c) => a + c.runs.length, 0), (r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <PromptBox model={model} p={p} noSettings>
            <p className="h" style={{ marginTop: 6 }}>{t.exp.example}</p>
            <button className="sample" onClick={example('Once upon a time,')}>“Once upon a time,”</button>
            <button className="sample" onClick={example('My favourite food is')}>“My favourite food is”</button>
          </PromptBox>
          <div className="pn">
            <p className="h">{ts.colsTitle}<span>{ts.colsHint}</span></p>
            <div className="sampcols" style={{ gridTemplateColumns: `minmax(0, auto) repeat(${opts.sampCols.length}, minmax(0, 1fr))` }}>
              <span />
              {opts.sampCols.map((_, i) => (
                <b key={i} style={{ color: COL_COLORS[i] }}>{colName(i)}
                  {opts.sampCols.length > 1 && <button className="bt sampx" title={ts.removeCol} aria-label={ts.removeCol} onClick={() => store.setOpts({ sampCols: opts.sampCols.filter((_, k) => k !== i) })}>×</button>}
                </b>
              ))}
              <span className="muted">{ts.temperature}</span>
              {opts.sampCols.map((c, i) => <input key={i} id={`sampT${i}`} type="number" min={0} max={2} step={0.1} value={c.temperature} onChange={e => setCol(i, { temperature: +e.target.value })} onBlur={() => clean(i)} />)}
              <span className="muted" title={ts.topKTitle}>top-k</span>
              {opts.sampCols.map((c, i) => <input key={i} type="number" min={0} max={1000} step={1} value={c.topK} title={ts.topKTitle} onChange={e => setCol(i, { topK: +e.target.value })} onBlur={() => clean(i)} />)}
              <span className="muted" title={ts.topPTitle}>top-p</span>
              {opts.sampCols.map((c, i) => <input key={i} type="number" min={0.01} max={1} step={0.05} value={c.topP} title={ts.topPTitle} onChange={e => setCol(i, { topP: +e.target.value })} onBlur={() => clean(i)} />)}
              <span className="muted">{ts.penalty}</span>
              {opts.sampCols.map((c, i) => <input key={i} type="number" min={1} max={2} step={0.05} value={c.repetitionPenalty} onChange={e => setCol(i, { repetitionPenalty: +e.target.value })} onBlur={() => clean(i)} />)}
              <span />
              {opts.sampCols.map((_, i) => <button key={i} className="bt sampsmall" title={ts.fromHomeTitle} onClick={() => setCol(i, cleanColumn(home))}>{ts.fromHome}</button>)}
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8 }}>
              {opts.sampCols.length < 3 && <button className="bt" onClick={() => store.setOpts({ sampCols: [...opts.sampCols, SAMPLE_COLUMNS[opts.sampCols.length]] })}>{ts.addCol}</button>}
              <button className="bt" onClick={() => store.setOpts({ sampCols: SAMPLE_COLUMNS })}>{ts.resetCols}</button>
            </div>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', marginTop: 10 }}>
              <label className="muted">{ts.runs} {num(opts.sampRuns, SAMPLE_RUNS.min, SAMPLE_RUNS.max, n => store.setOpts({ sampRuns: n }), 'sampRuns')}</label>
              <label className="muted">{ts.length} {num(opts.sampLen, SAMPLE_LEN.min, SAMPLE_LEN.max, n => store.setOpts({ sampLen: n }), 'sampLen')}</label>
            </div>
            <p className="muted small" style={{ margin: '8px 0 0' }}>{ts.estimate(total, opts.sampLen)}</p>
          </div>
          <div className="pn"><details className="how" open><summary>{t.study.howTitle}</summary><p className="muted small">{ts.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="sample" stale={!!stale} has={!!r} live>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{t.study.stale}</p>}
          {r ? <SampleResult store={store} r={r} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{ts.wait()}</div></div>}
          {r && <TempSlider r={r} />}
          <Study3D make={h => { const s: SamplingScene = new SamplingScene(h, hit => { const n = hit && s.nodeAt(hit.pos); if (n) pick(n.col, n.path) }); return s }}
            data={data} title={ts.title3d} hint={ts.hint3d} />
        </ResultPane>
      </div>
    </>
  )
}

/** The first token of one column: its probability (bar) and how often the runs drew it (tick and count). */
function FirstBars({ c, i }: { c: ColumnResult; i: number }) {
  const ts = useT().samp
  const colText = useColText()
  const n = c.runs.length
  const rows = c.first.ids.slice(0, 8).map((id, k) => ({ id, p: c.first.probs[k], cut: k >= c.first.kept, drawn: c.firstCounts.get(id) ?? 0 }))
  const shownP = rows.reduce((a, x) => a + x.p, 0)
  const shownDrawn = rows.reduce((a, x) => a + x.drawn, 0)
  return (
    <div className="sbcol">
      <p className="h" style={{ color: COL_COLORS[i] }}>{colName(i)}<span>{colText(c.col)}</span></p>
      <table className="sbars"><tbody>
        {rows.map(x => (
          <tr key={x.id} className={x.cut ? 'cut' : ''} title={x.cut ? ts.cutTitle : ts.barTitle(showToken(x.id), pct(x.p), x.drawn, n)}>
            <td className="tk">{showToken(x.id)}</td>
            <td className="bar"><span><i style={{ width: `${x.p * 100}%`, background: x.cut ? undefined : COL_COLORS[i] }} />{n > 0 && <em style={{ left: `${(x.drawn / n) * 100}%` }} />}</span></td>
            <td className="n">{x.cut ? '—' : pct(x.p)}</td>
            <td className="n">{x.drawn ? `×${x.drawn}` : ''}</td>
          </tr>
        ))}
        {(1 - shownP > 0.0005 || n - shownDrawn > 0) && (
          <tr className="rest"><td className="tk">{ts.others}</td><td className="bar"><span><i style={{ width: `${Math.max(0, 1 - shownP) * 100}%` }} />{n > 0 && <em style={{ left: `${((n - shownDrawn) / n) * 100}%` }} />}</span></td>
            <td className="n">{pct(Math.max(0, 1 - shownP))}</td><td className="n">{n - shownDrawn ? `×${n - shownDrawn}` : ''}</td></tr>
        )}
      </tbody></table>
    </div>
  )
}

function SampleResult({ store, r }: { store: ExperimentStore; r: SamplingResult }) {
  const ts = useT().samp
  const colText = useColText()
  const sel = store.sampSel
  const [shown, setShown] = useState<number | null>(null)
  const col = Math.min(shown ?? sel?.col ?? 0, r.columns.length - 1)
  const c = r.columns[col]
  return (
    <>
      <div className="pn">
        <p className="h">{ts.firstTitle}<span>{ts.firstHint}</span></p>
        <div className="sbcols">{r.columns.map((c, i) => <FirstBars key={i} c={c} i={i} />)}</div>
        <p className="muted small" style={{ margin: '6px 0 0' }}>{ts.firstNote}</p>
      </div>
      {c && (
        <div className="pn">
          <p className="h">{ts.outTitle(c.runs.length)}<span>{ts.outHint}</span></p>
          <div className="modes" role="radiogroup" aria-label={ts.outTitle(c.runs.length)} style={{ marginBottom: 8 }}>
            {r.columns.map((x, i) => (
              <button key={i} className={'bt' + (i === col ? ' on' : '')} role="radio" aria-checked={i === col} onClick={() => setShown(i)}>
                <b style={{ color: COL_COLORS[i] }}>{colName(i)}</b> {colText(x.col)}
              </button>
            ))}
          </div>
          <p className="small" style={{ margin: '0 0 6px' }}>
            {ts.stats(c.groups.length, c.runs.length, c.meanLength.toFixed(1), c.distinct2 === null ? '—' : c.distinct2.toFixed(2))}
          </p>
          <div className="sgroups">
            {c.groups.map((g, k) => {
              const on = sel?.col === col && sel.group === k
              const stop = r.columns[col].runs.find(x => x.seed === g.seeds[0])?.finish === 'stop'
              return (
                <button key={k} className={'sgroup' + (on ? ' on' : '')} onClick={() => store.pickSample(col, k)} title={ts.groupTitle(g.seeds.join(', '))}>
                  <b>×{g.count}</b>
                  <span className="txt">{plainText(stop ? g.ids.slice(0, -1) : g.ids)}{stop && <i className="stopmark">{ts.stopMark}</i>}</span>
                  <small>{ts.seedsShort(g.seeds.slice(0, 3).join(', ') + (g.seeds.length > 3 ? '…' : ''))}</small>
                </button>
              )
            })}
          </div>
          <p className="muted small" style={{ margin: '6px 0 0' }}>{ts.distinctNote}</p>
        </div>
      )}
    </>
  )
}

/** The first token's probabilities at another temperature, from the same logits (no new run). */
function TempSlider({ r }: { r: SamplingResult }) {
  const ts = useT().samp
  const [temp, setTemp] = useState(1)
  const ids = useMemo(() => {
    const order = Array.from(r.logits.keys()).sort((a, b) => r.logits[b] - r.logits[a])
    return order.slice(0, 8)
  }, [r.logits])
  const at = useMemo(() => atTemperature(r.logits, temp, ids), [r.logits, temp, ids])
  const one = useMemo(() => atTemperature(r.logits, 1, ids), [r.logits, ids])
  return (
    <div className="pn">
      <p className="h">{ts.sliderTitle}<span>{ts.sliderHint}</span></p>
      <label className="tslider">
        <span className="muted">{ts.temperature}</span>
        <input id="sampTemp" type="range" min={0} max={2} step={0.05} value={temp} onChange={e => setTemp(+e.target.value)} aria-label={ts.temperature} />
        <b>{temp === 0 ? ts.greedy : temp.toFixed(2)}</b>
        <button className="bt sampsmall" onClick={() => setTemp(1)}>{ts.back1}</button>
      </label>
      <table className="sbars"><tbody>
        {ids.map((id, k) => (
          <tr key={id}>
            <td className="tk">{showToken(id)}</td>
            <td className="bar"><span><i className="t1" style={{ width: `${one.probs[k] * 100}%` }} /><i style={{ width: `${at.probs[k] * 100}%`, background: '#c7b6ff' }} /></span></td>
            <td className="n">{pct(at.probs[k])}</td>
          </tr>
        ))}
        <tr className="rest"><td className="tk">{ts.others}</td><td className="bar"><span><i className="t1" style={{ width: `${one.rest * 100}%` }} /><i style={{ width: `${at.rest * 100}%`, background: '#c7b6ff' }} /></span></td><td className="n">{pct(at.rest)}</td></tr>
      </tbody></table>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{ts.sliderNote}</p>
    </div>
  )
}

// ---------- Tokenization ----------

/** Example sets of lines: [lines, answer]. Their names are in the dictionaries (tokz.presets, same order). */
const TOK_PRESETS: [string, string][] = [
  ['2 + 3 =\n2+3=\ntwo plus three is\n2 plus 3 equals', '5'],
  ['1000 + 1000 =\n1,000 + 1,000 =\n1 000 + 1 000 =\n1k + 1k =', ''],
  ['The capital of France is\nThe capital of France is ', 'Paris'],
  ['The capital of France is\nTHE CAPITAL OF FRANCE IS\nthe capital of france is', 'Paris'],
  ['The capital of Japan is\n日本の首都は\n日本的首都是\nLa capital de Japón es', ''],
]
const SPLIT_PRESETS: { text: string; mode: SplitMode; part: string; answer: string }[] = [
  { text: 'Paris is the capital of', mode: 'char', part: 'Paris', answer: 'France' },
  { text: 'I could not hide my unhappiness. I was very', mode: 'char', part: 'unhappiness', answer: 'sad' },
  { text: 'The Eif|fel To|wer is in the city of', mode: 'mine', part: '', answer: 'Paris' },
]

/** A token's text; a token that holds only part of a character shows its bytes instead (‹E6 97›). */
function chipText(id: number) {
  if (!decodeToken(id).includes('\uFFFD')) return showToken(id)
  return '‹' + Array.from(tokenBytes(id), b => b.toString(16).toUpperCase().padStart(2, '0')).join(' ') + '›'
}

function Chips({ ids, cut }: { ids: number[]; cut?: boolean[] }) {
  return <span className="tkchips">{ids.map((id, i) => <span key={i} className={'chip' + (cut?.[i] ? ' cutchip' : '')}><b>{chipText(id)}</b></span>)}</span>
}

export function TokenizeTab({ store, model, p, onOpenDebugger }: TabProps) {
  useSyncExternalStore(store.subscribe, store.getVersion)
  const t = useT()
  const tz = t.tokz
  const { opts, tokVar: r, tokSplit: sr } = store
  const lines = variantLines(opts.tokLines)
  const stale = r && (r.lines.join('\n') !== lines.join('\n') || r.answerText !== opts.tokAnswer)
  const row = r?.rows[store.tokSel]
  const greedy = { ...p.settings, temperature: 0, maxNewTokens: Math.min(p.settings.maxNewTokens, 10) }
  const splitSettings = { text: opts.tokText, mode: opts.tokMode, part: opts.tokMode === 'mine' ? '' : opts.tokPart, answerText: opts.tokSplitAnswer }
  const splitStale = sr && JSON.stringify(sr.settings) !== JSON.stringify(splitSettings)
  return (
    <>
      <Bar store={store} run={() => store.runTokVariants(lines, opts.tokAnswer)} canRun={lines.length > 0} runLabel={tz.run} runTitle={tz.runTitle}
        openWhy={!row ? tz.openNeedRun : null} onOpen={() => row && onOpenDebugger(row.ids, greedy, null, null)}
        done={r && !store.running ? t.study.doneRuns(r.rows.length, (r.ms / 1000).toFixed(1)) : ''} />
      <div className="exp">
        <div style={{ display: 'grid', gap: 10, alignContent: 'start' }}>
          <div className="pn">
            <p className="h">{tz.linesTitle}<span>{tz.linesHint}</span></p>
            <textarea id="tokLines" className="expprompt" rows={5} style={{ minHeight: 110 }} value={opts.tokLines} spellCheck={false} onChange={e => store.setOpts({ tokLines: e.target.value })} />
            <div className="ansrow" style={{ marginTop: 8 }}>
              <label>{tz.answer}<input id="tokAnswer" value={opts.tokAnswer} placeholder={tz.noAnswer} spellCheck={false} onChange={e => store.setOpts({ tokAnswer: e.target.value })} /></label>
            </div>
            <p className="muted small" style={{ margin: '4px 0 0' }}>{tz.answerHint}</p>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            {TOK_PRESETS.map(([l, a], i) => <button key={i} className="sample" onClick={() => store.setOpts({ tokLines: l, tokAnswer: a })}>{tz.presets[i]}</button>)}
            {model.chat && <p className="muted small" style={{ margin: '6px 0 0' }}>{tz.rawNote}</p>}
          </div>
          <div className="pn">
            <p className="h">{tz.splitTitle}<span>{tz.splitHint}</span></p>
            <input id="tokText" className="tokinput" value={opts.tokText} spellCheck={false} onChange={e => store.setOpts({ tokText: e.target.value })} />
            <div className="modes" role="radiogroup" aria-label={tz.modeLabel} style={{ marginTop: 8 }}>
              {(['char', 'byte', 'mine'] as SplitMode[]).map(m => (
                <button key={m} className={'bt' + (opts.tokMode === m ? ' on' : '')} role="radio" aria-checked={opts.tokMode === m} title={tz.modeTitles[m]} onClick={() => store.setOpts({ tokMode: m })}>{tz.modes[m]}</button>
              ))}
            </div>
            <div className="ansrow" style={{ marginTop: 8 }}>
              {opts.tokMode !== 'mine' && <label>{tz.part}<input id="tokPart" value={opts.tokPart} placeholder={tz.wholeText} spellCheck={false} onChange={e => store.setOpts({ tokPart: e.target.value })} /></label>}
              <label>{tz.answer}<input id="tokSplitAnswer" value={opts.tokSplitAnswer} placeholder={tz.noAnswer} spellCheck={false} onChange={e => store.setOpts({ tokSplitAnswer: e.target.value })} /></label>
            </div>
            <p className="muted small" style={{ margin: '4px 0 0' }}>{opts.tokMode === 'mine' ? tz.mineHint : opts.tokPart && !opts.tokText.includes(opts.tokPart) ? tz.partMissing : tz.partHint}</p>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8 }}>
              <button className="bt p" disabled={store.running || !opts.tokText.replace(/\|/g, '').trim()} onClick={() => store.runTokSplit(splitSettings)}>{tz.splitRun}</button>
            </div>
            <p className="h" style={{ marginTop: 10 }}>{t.exp.example}</p>
            {SPLIT_PRESETS.map((x, i) => (
              <button key={i} className="sample" onClick={() => store.setOpts({ tokText: x.text, tokMode: x.mode, tokPart: x.part, tokSplitAnswer: x.answer })}>
                “{x.text}”{x.part ? ` · ${tz.modes[x.mode]}: “${x.part}”` : ''} → “{x.answer}”
              </button>
            ))}
          </div>
          <div className="pn"><details className="how" open><summary>{t.study.howTitle}</summary><p className="muted small">{tz.how()}</p></details></div>
        </div>
        <ResultPane store={store} tab="tokens" stale={!!stale || !!splitStale} has={!!r || !!sr} live>
          {stale && !store.running && <p className="warn" style={{ margin: 0 }}>{t.study.stale}</p>}
          {r ? <VariantsTable store={store} rows={r.rows} answerText={r.answerText} /> : <div className="pn"><p className="h">{t.exp.results}</p><div className="muted">{tz.wait()}</div></div>}
          {row && <BytesView row={row} />}
          {splitStale && !store.running && <p className="warn" style={{ margin: 0 }}>{tz.splitStale}</p>}
          {sr && <SplitView r={sr} onOpen={() => onOpenDebugger(sr.unusual, greedy, null, null)} busy={store.running} />}
        </ResultPane>
      </div>
    </>
  )
}

const top3 = (x: NextToken) => x.top.slice(0, 3).map(y => `${showToken(y.id)} ${pct(y.p)}`).join(' · ')

function VariantsTable({ store, rows, answerText }: { store: ExperimentStore; rows: VariantRow[]; answerText: string }) {
  const tz = useT().tokz
  return (
    <div className="pn">
      <p className="h">{tz.tableTitle}<span>{tz.tableHint}</span></p>
      <div className="tokwrap">
        <table className="t5 toktable">
          <thead><tr><th>{tz.colText}</th><th>{tz.colTokens}</th><th className="n">{tz.colCount}</th><th>{tz.colTop}</th>{answerText.trim() && <th className="n">{tz.colAnswer}</th>}</tr></thead>
          <tbody>{rows.map((x, i) => (
            <tr key={i} className={i === store.tokSel ? 'on' : ''} style={{ cursor: 'pointer' }} onClick={() => store.pickTokLine(i)}>
              <td>{x.text.replace(/ /g, '␣')}</td>
              <td><Chips ids={x.ids} /></td>
              <td className="n">{x.ids.length}</td>
              <td>{top3(x)}</td>
              {answerText.trim() && <td className="n" title={x.answer !== null ? showToken(x.answer) : ''}>{x.pAnswer === null ? '—' : <>{pct(x.pAnswer)}<br /><small className="muted">{showToken(x.answer!)}</small></>}</td>}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{tz.tableNote}</p>
    </div>
  )
}

const MAX_BYTES = 96

/** Characters → UTF-8 bytes → tokens of one line, lined up byte by byte. */
function BytesView({ row }: { row: VariantRow }) {
  const tz = useT().tokz
  const m = useMemo(() => byteMap(row.ids), [row.ids])
  const n = Math.min(m.cells.length, MAX_BYTES)
  const partial = m.tokens.filter(x => x.partial).length
  const span = (row: number, start: number, len: number) => ({ gridRow: row, gridColumn: `${start + 2} / span ${Math.max(1, Math.min(len, n - start))}` })
  return (
    <div className="pn">
      <p className="h">{tz.bytesTitle(row.text.replace(/ /g, '␣'))}<span>{tz.bytesLine(m.chars.length, m.cells.length, m.tokens.length)}</span></p>
      <div className="bytemap" style={{ gridTemplateColumns: `auto repeat(${n}, minmax(26px, auto))` }}>
        <span className="lbl" style={{ gridRow: 1 }}>{tz.rowChars}</span>
        {m.chars.filter(c => c.start < n).map((c, i) => <span key={'c' + i} className="ch" style={span(1, c.start, c.len)}>{c.text === ' ' ? '␣' : c.text}</span>)}
        <span className="lbl" style={{ gridRow: 2 }}>{tz.rowBytes}</span>
        {m.cells.slice(0, n).map((c, i) => <span key={'b' + i} className="by" style={span(2, i, 1)}>{c.byte.toString(16).toUpperCase().padStart(2, '0')}</span>)}
        <span className="lbl" style={{ gridRow: 3 }}>{tz.rowTokens}</span>
        {m.tokens.filter(x => x.start < n).map((x, i) => (
          <span key={'t' + i} className={'tk' + (x.partial ? ' part' : '')} style={span(3, x.start, x.len)} title={x.partial ? `${tz.partialTitle} · #${x.id}` : `#${x.id}`}>{x.partial ? `#${x.id}` : showToken(x.id)}</span>
        ))}
      </div>
      {m.cells.length > n && <p className="muted small" style={{ margin: '6px 0 0' }}>{tz.bytesCut(n)}</p>}
      <p className="muted small" style={{ margin: '6px 0 0' }}>{partial ? tz.partialNote(partial) : tz.wholeNote}</p>
    </div>
  )
}

function SplitView({ r, onOpen, busy }: { r: SplitResult; onOpen: () => void; busy: boolean }) {
  const tz = useT().tokz
  const sameTop = r.a.top[0]?.id === r.b.top[0]?.id
  const pIn = (x: NextToken, id: number) => x.probs[id]
  return (
    <div className="pn">
      <p className="h">{tz.splitResult}<span>KL {r.kl.toFixed(3)} · {(r.ms / 1000).toFixed(1)} s</span></p>
      <div className="trow"><span className="muted">{tz.usual(r.usual.length)}</span><div className="chips"><Chips ids={r.usual} /></div></div>
      <div className="trow"><span className="muted" style={{ color: '#ffb3ad' }}>{tz.unusual(r.unusual.length)}</span><div className="chips"><Chips ids={r.unusual} cut={r.cut} /></div></div>
      <table className="t5" style={{ marginTop: 8 }}>
        <thead><tr><th>{tz.rank}</th><th>{tz.usualCol}</th><th className="n">p</th><th>{tz.unusualCol}</th><th className="n">p</th></tr></thead>
        <tbody>{r.a.top.map((x, i) => {
          const y = r.b.top[i]
          return <tr key={i}><td>{i + 1}</td><td className={x.id === r.answer ? 'tg' : ''}>{showToken(x.id)}</td><td className="n">{pct(x.p)}</td><td className={y.id === r.answer ? 'tg' : ''}>{showToken(y.id)}</td><td className="n">{pct(y.p)}</td></tr>
        })}</tbody>
      </table>
      <p className="small" style={{ margin: '8px 0 0' }}>
        {r.answer !== null ? tz.answerLine(showToken(r.answer), pct(pIn(r.a, r.answer)), pct(pIn(r.b, r.answer))) : tz.topLine(showToken(r.a.top[0].id), pct(r.a.top[0].p), pct(pIn(r.b, r.a.top[0].id)))}
        {' '}{sameTop ? tz.sameTop : tz.otherTop}
      </p>
      <p className="muted small" style={{ margin: '6px 0 0' }}>{tz.splitNote(decode(r.unusual) === decode(r.usual))}</p>
      <button className="bt dbgbtn" style={{ marginTop: 8 }} disabled={busy} onClick={onOpen} title={tz.openUnusualTitle}>{tz.openUnusual}</button>
    </div>
  )
}

