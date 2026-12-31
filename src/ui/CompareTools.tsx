// Tools of the comparison views: track one token (CR010, CR002) and hold one result for comparison (CR012).
// The state lives in track.ts; these are the controls and tables.
import { useState } from 'react'
import { showToken } from '../engine/tokenizer'
import { distsOf, type PosScore } from '../engine/compare'
import { TokText } from './SpecialToken'
import { useT } from './i18n'
import { clearReleasedNote, heldFor, hold, parseTrack, pctTrack, rankIn, releaseHeld, setTracked, trackedId, useTrack, wasReleasedByModel, type Held } from './track'

/** Input for the token to track, with the token tracked now and a button to stop. */
export function TrackInput({ modelId, nVocab, id: idInput }: { modelId: string; nVocab: number; id: string }) {
  useTrack()
  const tk = useT().track
  const id = trackedId(modelId)
  const [text, setText] = useState('')
  const [err, setErr] = useState('')
  const go = () => {
    const r = parseTrack(text, nVocab)
    if ('id' in r) { setTracked(r.id, modelId); setErr(''); setText('') }
    else setErr(r.error === 'many' ? tk.errMany(r.n) : r.error === 'range' ? tk.errRange(nVocab - 1) : tk.errEmpty)
  }
  return (
    <div className="trackin">
      <input id={idInput} value={text} spellCheck={false} placeholder={tk.placeholder} aria-label={tk.inputLabel}
        onChange={e => { setText(e.target.value); setErr('') }} onKeyDown={e => { if (e.key === 'Enter') go() }} />
      <button className="bt" onClick={go} title={tk.trackTitleTyped}>{tk.track}</button>
      {id !== null && <span className="trackcur">{tk.tracking}<b className="mn"><TokText id={id} /></b><span className="muted small">#{id}</span>
        <button className="bt small-bt" onClick={() => setTracked(null, modelId)}>{tk.stop}</button></span>}
      {err && <span className="err small" role="alert">{err}</span>}
    </div>
  )
}

/** Small button next to a token: track it. */
export function TrackBtn({ id, modelId }: { id: number; modelId: string }) {
  useTrack()
  const tk = useT().track
  const on = trackedId(modelId) === id
  return (
    <button className={'trkbtn' + (on ? ' on' : '')} title={on ? tk.stopTitle : tk.trackTitle(showToken(id))} aria-pressed={on}
      onClick={e => { e.stopPropagation(); setTracked(on ? null : id, modelId) }}>⌖</button>
  )
}

const pts = (d: number) => {
  const r = (d * 100).toFixed(2)
  return (d > 0 && r !== '0.00' ? '+' : '') + r.replace('-', '−').replace(/^−0\.00$/, '0.00')
}

/** Probability and rank of a token in the held result at position i (null when the held result has no such position). */
function heldAt(h: Held, i: number, id: number): { p: number; rank: number } | null {
  const d = h.dists?.[i]
  if (d) return { p: d[id], rank: rankIn(d, id) }
  const s = h.scores[i]
  return s && s.target === id ? { p: s.pAbl, rank: s.rankAbl ?? NaN } : null
}

/**
 * The tracked token at every position of a comparison: its probability and rank in the unmodified run and in the
 * changed run (and in the held result). Shown only while a token is tracked and the full distributions are kept.
 */
export function TrackTable({ scores, modelId, sel, onSel, colBase, colOther }: {
  scores: PosScore[]; modelId: string; sel: number; onSel: (i: number) => void; colBase: string; colOther: string
}) {
  useTrack()
  const t = useT()
  const tk = t.track
  const id = trackedId(modelId)
  const d = distsOf(scores)
  const h = heldFor(modelId)
  return (
    <div className="pn" id="trackPanel">
      <p className="h">{tk.title}<span>{tk.hint}</span></p>
      <TrackInput modelId={modelId} nVocab={d?.base[0]?.length ?? 0} id="trackTok" />
      {id === null ? null : !d ? <p className="muted small">{tk.notKept}</p> : (
        <>
          <div style={{ overflowX: 'auto' }}><table className="t5 trk">
            <thead><tr><th>#</th><th>{tk.colHere}</th><th className="n">{colBase}</th><th className="n">{tk.colRank}</th><th className="n">{colOther}</th><th className="n">{tk.colRank}</th><th className="n">{tk.colDiff}</th>
              {h && <><th className="n">{tk.colHeld}</th><th className="n">{tk.colRank}</th></>}</tr></thead>
            <tbody>{scores.map((s, i) => {
              const pb = d.base[i][id], pa = d.other[i][id]
              const hv = h ? heldAt(h, i, id) : null
              return (
                <tr key={i} className={i === sel ? 'on' : ''} onClick={() => onSel(i)} style={{ cursor: 'pointer' }}>
                  <td>{i + 1}</td><td className={s.target === id ? 'tg' : ''}><TokText id={s.target} noLabel /></td>
                  <td className="n">{pctTrack(pb)}</td><td className="n">{tk.rankN(rankIn(d.base[i], id))}</td>
                  <td className="n">{pctTrack(pa)}</td><td className="n">{tk.rankN(rankIn(d.other[i], id))}</td>
                  <td className="n">{tk.pts(pts(pa - pb))}</td>
                  {h && <><td className="n">{hv ? pctTrack(hv.p) : '—'}</td><td className="n">{hv && Number.isFinite(hv.rank) ? tk.rankN(hv.rank) : '—'}</td></>}
                </tr>
              )
            })}</tbody>
          </table></div>
          <p className="muted small" style={{ margin: '6px 0 0' }}>{tk.note}</p>
        </>
      )}
    </div>
  )
}

/**
 * Hold one result (CR012): a button while nothing is held; while a result is held, a card with its label and, for
 * the position picked, the same token's probability in the held result and now, and the difference.
 */
export function HoldCard({ scores, modelId, prompt, tab, tabName, label, sel }: {
  scores: PosScore[]; modelId: string; prompt: number[]; tab: string; tabName: (tab: string) => string; label: string; sel: number
}) {
  useTrack()
  const t = useT()
  const hd = t.hold
  const h = heldFor(modelId)
  const released = wasReleasedByModel()
  const isThis = h?.scores === scores
  const doHold = () => {
    const s0 = scores[0]
    const lbl = s0 ? `${label} · “${showToken(s0.target)}” ${pctTrack(s0.pAbl)}` : label
    hold({ modelId, tab, label: lbl, prompt: [...prompt], scores, dists: distsOf(scores)?.other ?? null })
  }
  if (!h) {
    return (
      <div className="holdbar">
        <button className="bt" id="holdBtn" onClick={doHold} title={hd.holdTitle}>{hd.hold}</button>
        {released && <span className="warn small" role="status">{hd.released} <button className="lnk" onClick={clearReleasedNote}>{hd.ok}</button></span>}
      </div>
    )
  }
  const s = scores[sel]
  const hv = s ? heldAt(h, sel, s.target) : null
  const samePrompt = h.prompt.join() === prompt.join()
  return (
    <div className="holdcard" id="holdCard">
      <div className="holdtop">
        <b>{hd.held}</b><span className="mn">{h.label}</span>
        {h.tab !== tab && <span className="muted small">{hd.otherTab(tabName(h.tab))}</span>}
        <span className="grow" />
        {!isThis && <button className="bt small-bt" onClick={doHold} title={hd.holdTitle}>{hd.replace}</button>}
        <button className="bt small-bt" onClick={releaseHeld}>{hd.release}</button>
      </div>
      {isThis ? <p className="muted small" style={{ margin: '4px 0 0' }}>{hd.isThis}</p>
        : s && (
          <p style={{ margin: '4px 0 0' }} id="holdCmp">
            {hv
              ? <>{hd.cmpLine(sel + 1, showToken(s.target))} <b className="mn">{pctTrack(hv.p)}</b> → <b className="mn">{pctTrack(s.pAbl)}</b> <span className="mn">({t.cmp.pts(pts(s.pAbl - hv.p))})</span>
                {Number.isFinite(hv.rank) && s.rankAbl !== undefined && <span className="muted small"> · {t.cmp.rankLine(t.cmp.rankN(hv.rank), t.cmp.rankN(s.rankAbl))}</span>}</>
              : <span className="muted">{hd.notAt(sel + 1)}</span>}
          </p>
        )}
      {!samePrompt && <p className="warn small" style={{ margin: '4px 0 0' }}>{hd.otherPrompt}</p>}
    </div>
  )
}

/** Height (0–100) of the held result's probability of the token at position i, for the mark on the bars. */
export function heldMark(modelId: string, scores: PosScore[], i: number): number | null {
  const h = heldFor(modelId)
  if (!h || h.scores === scores) return null
  const s = scores[i]
  const v = s ? heldAt(h, i, s.target) : null
  return v ? v.p * 100 : null
}
