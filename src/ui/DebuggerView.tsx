import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Info } from './Info'
import { topIndices, type OpKind, type Step, type SampleInfo } from '../engine/model'
import { ropeAngle } from '../engine/llama'
import { bpKey, opAt, opIndex, type Session } from '../engine/session'
import { showToken } from '../engine/tokenizer'
import { scaleText, type Ablation } from '../engine/ablation'
import { chipClass, RoleLegend } from './TokenChips'
import { Heatmap, fmt } from './Heatmap'
import { dataRef } from './dataRef'
import { opInfo, GROUP_COLOR, KV_COLORS } from './opinfo'
import { useSession } from './App'
import { MiniNetwork } from './MiniNetwork'
import { tr, useT } from './i18n'
import { FormulaBox, EditPanelList, CompareBar, viewStep, relChange, pctText, type FxControl, type CompareView } from './FormulaEdit'
import { editCovers } from '../engine/formulaOps'
import { TokText } from './SpecialToken'
import { siteLabel } from './PatchView'
import { drawBar, bandPct, bandDigits, widthPct } from './drawBar'

interface Props { session: Session | null; openWeight: (n: string) => void; goHome: () => void; openNetwork?: () => void; fx?: FxControl }

export function DebuggerView({ session, openWeight, goHome, openNetwork, fx }: Props) {
  useSession(session)
  const t = useT()
  const td = t.dbg
  const [sel, setSel] = useState<{ r: number; c: number }>({ r: -1, c: 0 })
  const [head, setHead] = useState(0)
  const [allHeads, setAllHeads] = useState(false)

  if (!session) {
    return <div className="empty"><div><b>{td.noSession}</b><p>{td.noSessionText}</p><button className="bt p" onClick={goHome}>{td.goHome}</button></div></div>
  }

  const step = session.current
  const T = step ? (step.shape.length === 3 ? step.shape[1] : step.shape.length === 2 ? step.shape[0] : session.model.T) : 0
  const r = sel.r >= 0 && sel.r < T ? sel.r : T - 1
  const selection = { r, c: sel.c }
  const running = session.running

  return (
    <div className="dbgpage">
      <div className="toolbar">
        {running
          ? <button className="bt p" onClick={() => session.pause()}>{td.pause} <kbd>Esc</kbd></button>
          : <button className="bt p" disabled={session.finished && session.cursor >= session.steps.length - 1} onClick={() => session.continue()}>{td.cont} <kbd>F8</kbd></button>}
        <button className="bt" disabled={running} onClick={() => session.stepInto()}>{td.stepInto} <kbd>→</kbd></button>
        <button className="bt" disabled={running} onClick={() => session.stepOver()}>{td.stepOver} <kbd>↓</kbd></button>
        <button className="bt" disabled={running} onClick={() => session.stepOut()}>{td.stepOut} <kbd>↑</kbd></button>
        <span className="sep" />
        <button className="bt" disabled={!session.canBack()} onClick={() => session.back()}>{td.back} <kbd>←</kbd></button>
        <button className="bt" disabled={running} onClick={() => session.nextToken()}>{td.nextToken} <kbd>N</kbd></button>
        <button className="bt" disabled={running} onClick={() => session.runToEnd()}>{td.runToEnd}</button>
        {session.autoStep
          ? <button className="bt auto-bt on" onClick={() => session.stopAuto()}>{td.stopAuto} <kbd>A</kbd></button>
          : <button className="bt auto-bt" disabled={session.atEnd} onClick={() => session.startAuto()} title={td.autoTitle}>{td.auto} <kbd>A</kbd></button>}
        <button className="bt" onClick={goHome}>{td.newRun}</button>
        {!session.ablation.empty && <span className="ablbadge" title={`${(session.ablation.onlyOff ? td.off : td.changed)(session.ablation.summary(Infinity, t.ablation))}\n${td.offTitle}`}>{(session.ablation.onlyOff ? td.off : td.changed)(session.ablation.summary(4, t.ablation))}</span>}
        {session.steer && <span className="ablbadge steerbadge" title={td.steerTitle}>{td.steered(session.steer.label ?? '', session.steer.layer, session.steer.scale)}</span>}
        {session.patch && <span className="ablbadge patchbadge" title={td.patchTitle}>{td.patched(siteLabel(t.patch, session.patch.site, session.prompt, session.model.cfg.nLayer))}</span>}
      </div>

      {fx && <EditPanelList session={session} fx={fx} />}
      <div className="dbg">
        <OpTree session={session} />
        <div className="pn center">
          {step ? <StepView session={session} step={step} sel={selection} setSel={(r, c) => setSel({ r, c })} head={head} setHead={setHead} allHeads={allHeads} setAllHeads={setAllHeads} openWeight={openWeight} openNetwork={openNetwork} fx={fx} />
            : <div className="empty">{td.pressStep}</div>}
        </div>
        <Watch session={session} step={step} sel={selection} head={head} openWeight={openWeight} />
        <div className="pn bottom">
          <p className="h" style={{ margin: 0 }}>{td.text}<span>{session.promptRoles && <RoleLegend roles={session.roles} ids={session.tokens} />}{td.settingsLine(session.settings.temperature, String(session.settings.topK || td.offWord), session.settings.topP, session.settings.seed, session.settings.repetitionPenalty)}</span></p>
          <TokenStrip session={session} selRow={r} onPick={i => setSel(s => ({ ...s, r: i }))} />
          <Timeline session={session} />
        </div>
        <Candidates session={session} step={step} />
      </div>
    </div>
  )
}

function OpTree({ session }: { session: Session }) {
  const t = useT()
  const td = t.dbg
  const offWord = t.ablation.off
  const step = session.current
  const nLayer = session.model.cfg.nLayer
  const patchOp = patchedOp(session)
  const arch = session.model.arch
  const info = (k: Parameters<typeof opInfo>[0]) => opInfo(k, arch.id)
  const curIdx = step?.index ?? -1
  const done = session.steps.length - 1
  const [open, setOpen] = useState<Set<number>>(new Set())
  const curLayer = step?.layer ?? -1
  // the block being run opens by itself; a click can still fold it (until the run moves to another block)
  const [shut, setShut] = useState<number | null>(null)
  useEffect(() => { setShut(null) }, [curLayer])

  const mark = (idx: number) => idx === curIdx ? <span className="mark" style={{ color: 'var(--R)' }}>▶</span> : idx <= done ? <span className="mark ok">✓</span> : <span className="mark" />
  const Bp = ({ k }: { k: string }) => <span className={'bpd' + (session.breakpoints.has(k) ? ' on' : '')} title={td.toggleBp} onClick={e => { e.stopPropagation(); session.toggleBreakpoint(k) }} />
  const ab = session.ablation
  const offTag = (text: string, title: string) => <span className="offtag" title={title}>{text}</span>
  /** BP tag for block l: breakpoints set on the block, on its ops, or on an op in every block */
  const bpTag = (l: number) => {
    const own = [bpKey(l, '*'), ...arch.layerOps.map(k => bpKey(l, k))].filter(k => session.breakpoints.has(k)).length
    const every = arch.layerOps.filter(k => session.breakpoints.has(bpKey('*', k))).length
    const n = own + every
    if (!n) return null
    const ops = arch.layerOps.filter(k => session.breakpoints.has(bpKey(l, k)) || session.breakpoints.has(bpKey('*', k))).map(k => info(k).title)
    const title = [session.breakpoints.has(bpKey(l, '*')) ? td.bpBlock(l) : '', ...ops].filter(Boolean).join(' · ')
    return <span className="bptag" title={td.bpTitle(title, every > 0)}>BP {n}</span>
  }
  /** OFF tag for an op of block l whose output is (partly) replaced by 0, × tag for one that is multiplied, STEER for the op whose output is steered */
  const opOff = (l: number, k: string) => {
    if (k === 'attn' && ab.headsIn(l).length) return ab.offHeadsIn(l).length === ab.headsIn(l).length ? offTag('OFF', td.headsOff(ab.headsIn(l).join(', '))) : offTag('×', td.headsChanged(headList(ab, l, offWord)))
    if (k === 'attn_proj' && ab.attn(l)) return ab.attnScale(l) === 0 ? offTag('OFF', td.attnOff) : offTag(scaleText(ab.attnScale(l)), td.attnScaled(ab.attnScale(l)))
    if (k === 'mlp_proj' && ab.mlp(l)) return ab.mlpScale(l) === 0 ? offTag('OFF', td.mlpOff) : offTag(scaleText(ab.mlpScale(l)), td.mlpScaled(ab.mlpScale(l)))
    if (session.steer && ((k === 'resid2' && session.steer.layer === l + 1) || (k === 'embed' && session.steer.layer === 0))) return <span className="offtag steertag" title={td.steerTag(session.steer.layer)}>STEER</span>
    if (patchOp && patchOp.l === l && patchOp.k === k) return <span className="offtag patchtag" title={td.patchTag}>PATCH</span>
    if (editCovers(session.edits, k as OpKind, l)) return <span className="offtag edittag" title={t.fx.tagTitle}>{t.fx.tag}</span>
    return null
  }
  /** edited runs: how much op idx of this token differs from the original model (a small bar) */
  const change = (idx: number) => {
    if (!session.compared || idx > done) return null
    const e = session.steps[idx], o = session.shadowAt(idx)
    if (!e || !o) return null
    const r = relChange(e, o)
    if (r === 0) return null
    return <span className="chg" title={t.fx.changeTitle(pctText(r))}><i style={{ width: `${Math.max(8, Math.min(100, 20 + 20 * Math.log10(r * 1000)))}%` }} /></span>
  }
  const row = (idx: number, label: string, k: string, indent: boolean, color?: string, off?: React.ReactNode) => (
    <div key={idx} className={`row${indent ? ' in' : ''}${idx === curIdx ? ' cur' : ''}${idx > done ? ' future' : ''}`} onClick={() => session.goTo(idx)}>
      <Bp k={k} />{mark(idx)}<span style={{ width: 3, height: 12, background: color, borderRadius: 2, flex: 'none' }} />{off ? <><span className="lbl">{label}</span>{off}</> : label}{change(idx)}
    </div>
  )

  const rows: React.ReactNode[] = [row(0, info('embed').title, bpKey(-1, 'embed'), false, GROUP_COLOR.embed, opOff(-1, 'embed'))]
  for (let l = 0; l < nLayer; l++) {
    const first = opIndex(nLayer, l, arch.layerOps[0], arch), last = opIndex(nLayer, l, 'resid2', arch)
    const isOpen = curLayer === l ? shut !== l : open.has(l)
    rows.push(
      <div key={'b' + l} className={`row${curIdx >= first && curIdx <= last && !isOpen ? ' cur' : ''}${first > done ? ' future' : ''}`}
        onClick={() => curLayer === l
          ? setShut(s => (s === l ? null : l))
          : setOpen(o => { const n = new Set(o); if (n.has(l)) n.delete(l); else n.add(l); return n })}>
        <Bp k={bpKey(l, '*')} />
        {last <= done && curIdx > last ? <span className="mark ok">✓</span> : <span className="mark">{isOpen ? '▾' : '▸'}</span>}
        {td.block} {l}{change(last)}<span className="tags">{bpTag(l)}{ab.countIn(l) > 0 && offTag(`${blockOnlyOff(ab, l) ? 'OFF' : '×'} ${ab.countIn(l)}`, [ab.headsIn(l).length ? td.headsList(headList(ab, l, blockOnlyOff(ab, l) ? '' : offWord)) : '', ab.attn(l) ? td.attention + fac(ab.attnScale(l), blockOnlyOff(ab, l) ? '' : offWord) : '', ab.mlp(l) ? 'MLP' + fac(ab.mlpScale(l), blockOnlyOff(ab, l) ? '' : offWord) : ''].filter(Boolean).join(' · '))}{session.steer?.layer === l + 1 && !isOpen && <span className="offtag steertag" title={td.steerTag(l + 1)}>STEER</span>}{patchOp?.l === l && !isOpen && <span className="offtag patchtag" title={td.patchTag}>PATCH</span>}</span>
      </div>,
    )
    if (isOpen) arch.layerOps.forEach(k => rows.push(row(opIndex(nLayer, l, k, arch), info(k).title, bpKey(l, k), true, GROUP_COLOR[info(k).group], opOff(l, k))))
  }
  arch.finalOps.forEach(k => rows.push(row(opIndex(nLayer, -1, k, arch), info(k).title, bpKey(-1, k), false, GROUP_COLOR.out)))
  return (
    <div className="pn tree">
      <p className="h">{td.tree}<span>{td.treeHint}</span></p>
      {rows}
      <p className="h" style={{ marginTop: 10 }}>{td.breakEvery}</p>
      <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
        {arch.quickBreaks.map(k => {
          const key = bpKey('*', k)
          return <button key={k} className={'bt' + (session.breakpoints.has(key) ? ' on' : '')} style={{ minHeight: 26, padding: '2px 8px', fontSize: 11 }} onClick={() => session.toggleBreakpoint(key)}>{info(k).title}</button>
        })}
      </div>
    </div>
  )
}

function labelsFor(session: Session, T: number) {
  return session.model.tokens.slice(0, T).map((t, i) => `${showToken(t)} ${i}`)
}

interface SVProps {
  session: Session; step: Step; sel: { r: number; c: number }; setSel: (r: number, c: number) => void
  head: number; setHead: (h: number) => void; allHeads: boolean; setAllHeads: (b: boolean) => void; openWeight: (n: string) => void; openNetwork?: () => void
  fx?: FxControl
  /** the step shows edited − original values (edited formula runs) */
  diff?: boolean
}

function StepView(p: SVProps) {
  const { session, step } = p
  const t = useT()
  const td = t.dbg
  const info = opInfo(step.kind, session.model.arch.id)
  // edited formula runs: show the edited values, the original model's, or their difference
  const [view, setView] = useState<CompareView>('edited')
  const { shown, twin, canDiff } = viewStep(session, step, view)
  const vp: SVProps = { ...p, step: shown, diff: view === 'diff' && canDiff }
  const where = step.layer >= 0 ? `${td.block} ${step.layer}` : ''
  return (
    <>
      <div className="optitle">
        <h2 style={{ color: GROUP_COLOR[info.group] }}>{info.title}</h2>
        {step.edited && <span className="fxbadge">{t.fx.edited}</span>}
        <span className="muted">{where}{where && ' · '}{td.shape} [{step.shape.join(', ')}] · {step.gpu ? td.gpuTime(step.gpu.passMs.toFixed(1)) : `${step.ms.toFixed(1)} ms`}</span>
        <span style={{ marginLeft: 'auto', display: 'flex', gap: 4 }}>
          {step.params.filter(n => n.endsWith('weight')).map(n => <button key={n} className="bt" style={{ minHeight: 24, padding: '1px 8px', fontSize: 11 }} onClick={() => p.openWeight(n)}>{n} ↗</button>)}
        </span>
      </div>
      <FormulaBox session={session} step={step} formula={info.formula} fx={p.fx} />
      <div className="opgrid">
        <div className="opmain">
          {step.off && <OffNote session={session} step={step} />}
          {step.steered && <SteerNote session={session} step={step} />}
          {step.patched && <p className="offnote patchnote">{td.patchNote(siteLabel(t.patch, step.patched, session.prompt, session.model.cfg.nLayer), step.patched.pos)}</p>}
          {twin && <CompareBar step={step} twin={twin} view={canDiff || view !== 'diff' ? view : 'edited'} setView={setView} canDiff={canDiff} />}
          {(step.kind === 'scores' || step.kind === 'softmax') ? <AttentionView {...vp} />
            : step.kind === 'logits' ? <LogitsView step={shown} nVocab={session.model.cfg.nVocab} />
              : (step.kind === 'probs' || step.kind === 'sample') ? <SampleView info={shown.sample!} final={step.kind === 'sample'} />
                : <RowView {...vp} />}
        </div>
        <div className="sidecol">
          <MiniNetwork session={session} step={step} openNetwork={p.openNetwork} />
          <div className="explain"><b>{td.whatHappens}</b><br />{info.explain}{session.model.T > 0 && step.shape.length === 2 && <><br /><br />{td.rowsCols()}</>}</div>
        </div>
      </div>
    </>
  )
}

/** The op of the tree whose output a patch replaces (block -1 = the embedding). */
function patchedOp(session: Session): { l: number; k: string } | null {
  const s = session.patch?.site
  if (!s) return null
  if (s.kind === 'resid') return s.layer === 0 ? { l: -1, k: 'embed' } : { l: s.layer - 1, k: 'resid2' }
  return { l: s.layer, k: s.kind === 'head' ? 'attn' : s.kind === 'attn' ? 'attn_proj' : 'mlp_proj' }
}

/** " ×0.5" for a factor; for 0 (switched off) the given word, e.g. " off", or nothing when off is empty */
const fac = (s: number, off = '') => (s === 0 ? (off && ' ' + off) : ' ' + scaleText(s))
/** "3 ×0.5, 5 off": the heads changed in block l with their factors */
const headList = (ab: Ablation, l: number, off = '') => ab.headsIn(l).map(h => `${h}${fac(ab.headScale(l, h), off)}`).join(', ')
const blockOnlyOff = (ab: Ablation, l: number) => ab.offHeadsIn(l).length === ab.headsIn(l).length && (!ab.attn(l) || ab.attnScale(l) === 0) && (!ab.mlp(l) || ab.mlpScale(l) === 0)

/** Explains what an op with parts switched off or scaled did. */
function OffNote({ session, step }: { session: Session; step: Step }) {
  const td = useT().dbg
  const hd = session.model.cfg.headDim
  const off = step.off!
  if (off.heads) {
    const scales = off.scales ?? off.heads.map(() => 0)
    return <p className="offnote">{scales.every(s => s === 0) ? td.offHeads(off.heads, step.layer, hd) : td.scaledHeads(off.heads, scales, step.layer, hd)}</p>
  }
  const gpt2 = session.model.arch.id === 'gpt2'
  if (off.scale !== undefined && off.scale !== 0) return <p className="offnote">{td.scaledPart(step.kind === 'mlp_proj', step.layer, off.scale, gpt2)}</p>
  return <p className="offnote">{td.offPart(step.kind === 'mlp_proj', step.layer, gpt2)}</p>
}

/** Explains the step whose output got the steering vector. */
function SteerNote({ session, step }: { session: Session; step: Step }) {
  const td = useT().dbg
  return <p className="offnote steernote">{td.steerNote(session.steer?.label ?? '', step.steered!.scale, step.steered!.enters)}</p>
}

function RowView({ session, step, sel, setSel }: SVProps) {
  const td = useT().dbg
  const [T, C] = step.shape
  const { marks, markLabels } = columnMarks(session, step)
  const neurons = ['gelu', 'mlp_fc', 'swiglu', 'gate_up'].includes(step.kind)
  const row = step.data.subarray(sel.r * C, (sel.r + 1) * C)
  const top = useMemo(() => {
    const a = new Float32Array(row.length)
    for (let i = 0; i < row.length; i++) a[i] = neurons ? row[i] : Math.abs(row[i])
    return topIndices(a, 10)
  }, [row, neurons])
  return (
    <>
      <Heatmap data={dataRef(step.data)} rows={T} cols={C} rowLabels={labelsFor(session, T)} height={Math.min(460, Math.max(140, T * 24 + (markLabels ? 16 : 0)))}
        colMarks={marks} colMarkLabels={markLabels} selected={sel} onSelect={setSel} cachedRows={step.newFrom} />
      <CacheNote step={step} />
      <div className="muted small" style={{ marginTop: 6 }}>{td.heatNote}</div>
      {step.kind === 'rope' && <RopeAngles session={session} T={T} />}
      <p className="h" style={{ marginTop: 10 }}>{neurons ? td.mostActive : td.largestDims}{td.forToken(showToken(session.model.tokens[sel.r]), sel.r)}</p>
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
        {top.map(i => <button key={i} className={'chip' + (sel.c === i ? ' sel' : '')} onClick={() => setSel(sel.r, i)}><b>#{i}</b><small>{fmt(row[i], 2)}</small></button>)}
      </div>
    </>
  )
}

function AttentionView({ session, step, sel, setSel, head, setHead, allHeads, setAllHeads, diff }: SVProps) {
  const td = useT().dbg
  const [H, T] = step.shape
  const soft = step.kind === 'softmax' && !diff
  const labels = labelsFor(session, T)
  const group = H / session.model.cfg.nKvHead
  const kvStyle = (h: number) => group > 1 ? { '--kv': KV_COLORS[Math.floor(h / group) % KV_COLORS.length] } as React.CSSProperties : undefined
  return (
    <>
      <div className="heads">
        {Array.from({ length: H }, (_, h) => {
          const off = session.ablation.headOff(step.layer, h)
          const scaled = !off && session.ablation.head(step.layer, h)
          return <button key={h} className={(!allHeads && h === head ? 'on' : '') + (group > 1 ? ' kvb' : '') + (off ? ' offh' : '') + (scaled ? ' scaledh' : '')} style={kvStyle(h)}
            title={(group > 1 ? td.queryReads(h, Math.floor(h / group)) : td.head(h)) + (off ? td.headOffTitle : scaled ? td.headScaledTitle(session.ablation.headScale(step.layer, h)) : '')} onClick={() => { setHead(h); setAllHeads(false) }}>H{h}</button>
        })}
        <button className={allHeads ? 'on' : ''} onClick={() => setAllHeads(!allHeads)} style={{ marginLeft: 8 }}>{td.allHeads}</button>
      </div>
      <CacheNote step={step} attention />
      {session.ablation.head(step.layer, head) && !allHeads && <p className="offnote">{session.ablation.headOff(step.layer, head) ? td.headOffNote(head) : td.headScaledNote(head, session.ablation.headScale(step.layer, head))}</p>}
      {group > 1 && <div className="muted small" style={{ marginBottom: 6 }}>{td.gqaNote(H, H / group, head, <b>{Math.floor(head / group)}</b>)}</div>}
      {allHeads ? (
        <div className="headgrid">
          {Array.from({ length: H }, (_, h) => (
            <div key={h} className={group > 1 ? 'kvgroup' : undefined} style={kvStyle(h)} onClick={() => { setHead(h); setAllHeads(false) }}>
              <div className="muted small">{td.head(h)}{group > 1 && <> · K/V {Math.floor(h / group)}</>}</div>
              <Heatmap data={dataRef(step.data)} offset={h * T * T} rows={T} cols={T} height={120} scale={soft ? 'sequential' : 'diverging'} range={soft ? 1 : undefined} maskNegInf cachedRows={step.newFrom} />
            </div>
          ))}
        </div>
      ) : (
        <>
          <Heatmap data={dataRef(step.data)} offset={head * T * T} rows={T} cols={T} rowLabels={labels} height={Math.min(480, Math.max(160, T * 30))}
            scale={soft ? 'sequential' : 'diverging'} range={soft ? 1 : undefined} showValues maskNegInf selected={sel} onSelect={setSel} cachedRows={step.newFrom} />
          <div className="muted small" style={{ marginTop: 6 }}>{td.attnNote}</div>
        </>
      )}
    </>
  )
}

/** Column separators for wide row tensors (Q|K|V, heads, gate|up). */
function columnMarks(session: Session, step: Step): { marks?: number[]; markLabels?: string[] } {
  const { nEmbd: d, nHead, nKvHead, headDim: hd, nInner } = session.model.cfg
  const llama = session.model.arch.id === 'llama'
  const q = nHead * hd, kv = nKvHead * hd
  switch (step.kind) {
    case 'qkv': return llama ? { marks: [q, q + kv], markLabels: ['Q', 'K', 'V'] } : { marks: [d, 2 * d], markLabels: ['Q', 'K', 'V'] }
    case 'rope': return { marks: [q], markLabels: [tr().dbg.qRot, tr().dbg.kRot] }
    case 'attn': return { marks: Array.from({ length: nHead - 1 }, (_, i) => (i + 1) * hd), markLabels: Array.from({ length: nHead }, (_, i) => 'H' + i) }
    case 'gate_up': return { marks: [nInner], markLabels: ['gate', 'up'] }
    default: return {}
  }
}

/** RoPE: the rotation angle of every dimension pair at every position, shown as cos θ. */
function RopeAngles({ session, T }: { session: Session; T: number }) {
  const td = useT().dbg
  const { headDim, ropeTheta } = session.model.cfg
  const half = headDim / 2
  const data = useMemo(() => {
    const a = new Float32Array(T * half)
    for (let p = 0; p < T; p++) for (let i = 0; i < half; i++) a[p * half + i] = Math.cos(ropeAngle(p, i, headDim, ropeTheta))
    return a
  }, [T, half, headDim, ropeTheta])
  return (
    <>
      <p className="h" style={{ marginTop: 12 }}>{td.ropeTitle(half)}<span>θ = position / {ropeTheta.toLocaleString()}^(2i/{headDim})</span></p>
      <Heatmap data={dataRef(data)} rows={T} cols={half} rowLabels={labelsFor(session, T)} range={1} height={Math.min(260, Math.max(90, T * 18))} />
      <div className="muted small" style={{ marginTop: 6 }}>{td.ropeNote}</div>
    </>
  )
}

/** Explains the grey rows: earlier tokens are reused from the cache, only the new row is computed. */
function CacheNote({ step, attention }: { step: Step; attention?: boolean }) {
  const td = useT().dbg
  if (step.newFrom <= 0) return null
  return (
    <div className="cachenote muted small">
      <i /> <span>{td.cacheNote(step.newFrom - 1, !!attention)}</span>
    </div>
  )
}

function LogitsView({ step, nVocab }: { step: Step; nVocab: number }) {
  const td = useT().dbg
  const ids = useMemo(() => topIndices(step.data, 20), [step.data])
  const max = step.data[ids[0]], min = step.data[ids[ids.length - 1]]
  return (
    <>
      <p className="h">{td.highest(nVocab.toLocaleString())} <Info k="logit" /></p>
      <div className="cand">
        {ids.map(id => (
          <Frag key={id}>
            <span className="tok"><TokText id={id} focusable /></span>
            <span className="bar"><i style={{ width: `${10 + (90 * (step.data[id] - min)) / (max - min || 1)}%`, background: 'var(--G)' }} /></span>
            <span className="p">{step.data[id].toFixed(2)}</span>
          </Frag>
        ))}
      </div>
    </>
  )
}

function Frag({ children }: { children: React.ReactNode }) { return <>{children}</> }

/** a percentage that keeps two significant digits below 0.1% (a penalised token can drop that low);
 *  below 0.001% it is shown as "almost 0%" instead of exponent notation */
const smallPct = (p: number, zero: string) => (p >= 0.001 ? (p * 100).toFixed(1) + '%' : p >= 0.00001 ? (p * 100).toPrecision(2) + '%' : zero)

function SampleView({ info, final }: { info: SampleInfo; final: boolean }) {
  const td = useT().dbg
  const n = Math.min(info.ids.length, 20)
  // with a repetition penalty: two temperature-1 columns, the model's own probability and the one after the penalty
  const pen = info.penalizedProbs && info.penalized ? { after: info.penalizedProbs, marked: info.penalized } : null
  let acc = 0
  return (
    <>
      <p className="h">
        {info.temperature <= 0 ? td.greedy : td.sampling(info.temperature, String(info.topK || td.offWord), info.topP, info.kept)}
        {final && info.draw !== undefined && info.temperature > 0 && <span>{td.draw}<b>{info.draw.toFixed(4)}</b></span>}
      </p>
      {pen && <p className="muted small" id="penaltyLine" style={{ margin: '0 0 6px' }}>{td.penaltyLine(info.repetitionPenalty, info.penalizedCount ?? 0)}</p>}
      {pen && info.penaltyTop && info.penaltyTop.length > 0 && (
        <div id="penaltyTop" className="pentop">
          <p className="h" style={{ margin: '0 0 4px' }}>{td.penaltyTopTitle}</p>
          <div className="cand" style={{ gridTemplateColumns: '88px 64px 64px 72px' }}>
            <span className="muted">{td.colToken}</span><span className="muted p" title={td.colBeforeTitle}>{td.colBefore}</span><span className="muted p" title={td.colAfterTitle}>{td.colAfter}</span><span className="muted p" title={td.colRankTitle}>{td.colRank}</span>
            {info.penaltyTop.map(r => {
              const rank = info.ids.indexOf(r.id)
              return (
                <Frag key={r.id}>
                  <span className="tok"><span className="penmark" title={td.penalizedMark}>↺</span><TokText id={r.id} focusable /></span>
                  <span className="p muted">{smallPct(r.before, td.almostZero)}</span>
                  <span className="p pendown">{smallPct(r.after, td.almostZero)}</span>
                  <span className="p muted" style={{ whiteSpace: 'nowrap' }} title={td.colRankTitle}>{rank >= 0 ? '#' + (rank + 1) : td.offTable}</span>
                </Frag>
              )
            })}
          </div>
          {info.penaltyTop.some(r => !info.ids.includes(r.id)) && <p className="muted small" style={{ margin: '4px 0 0', maxWidth: 312 }}>{td.offTableNote}</p>}
        </div>
      )}
      <DrawBarView info={info} final={final} />
      <div className="cand" style={{ gridTemplateColumns: pen ? '88px minmax(0,1fr) 54px 54px 54px 54px' : '88px minmax(0,1fr) 54px 54px 54px' }}>
        <span className="muted">{td.colToken}</span><span className="muted">{td.colProb}</span><span className="muted p">p</span>
        {pen
          ? <><span className="muted p" title={td.colBeforeTitle}>{td.colBefore}</span><span className="muted p" title={td.colAfterTitle}>{td.colAfter}</span></>
          : <span className="muted p">T=1</span>}
        <span className="muted p">{td.colCum}</span>
        {info.ids.slice(0, n).map((id, i) => {
          acc += info.probs[i]
          const chosen = final && id === info.chosen
          const marked = pen?.marked[i]
          return (
            <Frag key={id}>
              <span className={'tok' + (chosen ? ' chosen' : '')} style={{ opacity: i < info.kept ? 1 : 0.4 }}>{chosen ? '▶' : ''}{marked && <span className="penmark" title={td.penalizedMark}>↺</span>}<TokText id={id} focusable /></span>
              <span className="bar"><i style={{ width: `${100 * info.probs[i] / (info.probs[0] || 1)}%`, background: chosen ? 'var(--G)' : i < info.kept ? '#2fc47a99' : '#2fc47a33' }} /></span>
              <span className="p">{(info.probs[i] * 100).toFixed(1)}%</span>
              <span className="p muted">{(info.rawProbs[i] * 100).toFixed(1)}%</span>
              {pen && <span className={'p' + (marked ? ' pendown' : ' muted')}>{(pen.after[i] * 100).toFixed(1)}%</span>}
              <span className="p muted">{i < info.kept ? (acc * 100).toFixed(0) + '%' : '–'}</span>
            </Frag>
          )
        })}
      </div>
      {final && <p style={{ marginTop: 10 }}>{td.chosen}<b className="mn" style={{ color: 'var(--G)' }}><TokText id={info.chosen!} focusable /></b> (id {info.chosen}). {info.temperature > 0 ? td.chosenWhy : ''}</p>}
    </>
  )
}

/** The 0–100% band split into one share per kept candidate, with the draw r marked on the Sampling op (CR020-1). */
function DrawBarView({ info, final }: { info: SampleInfo; final: boolean }) {
  const td = useT().dbg
  const bar = useMemo(() => drawBar(info, final), [info, final])
  const hit = bar.chosenSeg !== undefined ? bar.segments[bar.chosenSeg] : undefined
  let single = 0
  return (
    <div className="drawbar" id="drawBar">
      <p className="h" style={{ margin: '0 0 2px' }}>{td.drawBarTitle}</p>
      <div className="db-track">
        {bar.segments.map((s, k) => {
          const w = (s.end - s.start) * 100
          const dg = bandDigits(s.start, s.end)
          const span = `${bandPct(s.start, dg)}–${bandPct(s.end, dg)}`
          const name = s.rank >= 0 ? showToken(s.id) : td.drawBarOther(s.count)
          const title = s.rank >= 0 ? td.drawBarSeg(name, s.rank + 1, widthPct(s.end - s.start), bandPct(s.start, dg), bandPct(s.end, dg)) : `${name} · ${span}`
          const tone = s.rank >= 0 ? single++ % 2 : 0
          return (
            <span key={k} className={'db-seg' + (s.chosen ? ' chosen' : s.rank < 0 ? ' other' : tone ? ' alt' : '')} style={{ left: `${s.start * 100}%`, width: `${w}%` }} title={title}>
              {w >= 6 && <span className="db-lab">{name}</span>}
            </span>
          )
        })}
        {bar.draw !== undefined && <i className="db-line" style={{ left: `${Math.min(100, bar.draw * 100)}%` }} title={'r = ' + bar.draw.toFixed(4)}><b>r</b></i>}
      </div>
      <div className="db-axis muted"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
      <p className="small" id="drawBarNote" style={{ margin: '2px 0 0' }}>
        {info.temperature <= 0 ? td.drawBarGreedy
          : !final ? <span className="muted">{td.drawBarProbs(Math.min(info.kept, info.ids.length))}</span>
          : hit && bar.draw !== undefined ? td.drawBarHit(`${bar.draw.toFixed(Math.max(4, bandDigits(hit.start, hit.end) + 2))} (${bandPct(bar.draw, bandDigits(hit.start, hit.end))})`, <TokText id={hit.id} focusable />, hit.rank + 1, bandPct(hit.start, bandDigits(hit.start, hit.end)), bandPct(hit.end, bandDigits(hit.start, hit.end)))
          : null}
      </p>
    </div>
  )
}

function stats(a: Float32Array) {
  let n = 0, s = 0, s2 = 0, mn = Infinity, mx = -Infinity
  for (let i = 0; i < a.length; i++) {
    const v = a[i]
    if (!Number.isFinite(v)) continue
    n++; s += v; s2 += v * v; if (v < mn) mn = v; if (v > mx) mx = v
  }
  const mean = s / (n || 1)
  return { n, mean, std: Math.sqrt(Math.max(0, s2 / (n || 1) - mean * mean)), min: mn, max: mx }
}

function Watch({ session, step, sel, head, openWeight }: { session: Session; step?: Step; sel: { r: number; c: number }; head: number; openWeight: (n: string) => void }) {
  const td = useT().dbg
  const [page, setPage] = useState(0)
  // a selected cell (click in the heatmap or a "Largest dimensions" chip) opens the page that holds it
  useEffect(() => { setPage(Math.floor(sel.c / 64)) }, [sel.c])
  const st = useMemo(() => (step ? stats(step.data) : null), [step])
  if (!step || !st) return <div className="pn watch"><p className="h">{td.watch}</p></div>
  const isAttn = step.shape.length === 3
  const cols = isAttn ? step.shape[2] : step.shape.length === 2 ? step.shape[1] : step.shape[0]
  const rowOff = isAttn ? (head * step.shape[1] + sel.r) * cols : step.shape.length === 2 ? sel.r * cols : 0
  const per = 64
  const pages = Math.ceil(cols / per)
  const pg = Math.min(page, pages - 1)
  const name = step.layer >= 0 ? `${session.model.arch.id === 'llama' ? 'layers' : 'h'}.${step.layer}.${step.kind}` : step.kind
  const group = session.model.cfg.nHead / session.model.cfg.nKvHead
  const val = step.data[rowOff + Math.min(sel.c, cols - 1)]
  const tok = session.model.tokens[sel.r]
  return (
    <div className="pn watch">
      <p className="h" style={{ fontFamily: 'Figtree' }}>{td.watch}</p>
      <div className="kv"><b>{name}</b><span>[{step.shape.join(', ')}]</span>
        <div>mean {fmt(st.mean, 3)} · std {fmt(st.std, 3)}</div>
        <div>min {fmt(st.min, 3)} · max {fmt(st.max, 3)}</div>
      </div>
      {step.shape.length >= 2 && (
        <div className="kv"><b>{td.selected}</b><span>{isAttn ? `[${head}, ${sel.r}, ${sel.c}]` : `[${sel.r}, ${sel.c}]`}</span>
          <div>{td.tokenValue(tok !== undefined ? showToken(tok) : '', <b style={{ color: 'var(--at)' }}>{fmt(val, 5)}</b>)}</div>
          {isAttn && group > 1 && <div>{td.queryReadsKv(head, <b>{Math.floor(head / group)}</b>)}</div>}
        </div>
      )}
      {step.shape.length === 1 && <TopValues step={step} />}
      {step.shape.length >= 2 && <div className="kv"><b>{td.row(sel.r)}</b><span>{td.rangeOf(pg * per, Math.min(cols, (pg + 1) * per) - 1, cols)}</span>
        <div className="watch-pager">
          <button className="bt" disabled={pg === 0} onClick={() => setPage(pg - 1)} title={td.prevTitle}>{td.prev}</button>
          <button className="bt" disabled={pg >= pages - 1} onClick={() => setPage(pg + 1)} title={td.nextTitle}>{td.nextPage}</button>
        </div>
        <div className="vals" style={{ gridColumn: '1 / -1' }}>
          {Array.from({ length: Math.min(per, cols - pg * per) }, (_, i) => {
            const c = pg * per + i
            const v = step.data[rowOff + c]
            const a = Number.isFinite(v) ? Math.min(1, Math.abs(v) / (Math.max(Math.abs(st.min), Math.abs(st.max)) || 1)) : 0
            return <span key={c} style={{ background: `color-mix(in srgb, ${v < 0 ? 'var(--B)' : 'var(--R)'} ${Math.round(a * 60)}%, transparent)`, outline: c === sel.c ? '1px solid #fff' : undefined }}><i>{c}</i>{fmt(v, 3)}</span>
          })}
        </div>
      </div>}
      {step.params.length > 0 && (
        <div className="kv"><b>{td.weightsUsed}</b><span />
          {step.params.map(n => { const t = session.model.w.get(n); return <div key={n}><a href="#" onClick={e => { e.preventDefault(); openWeight(n) }}>{n}</a> [{t.shape.join(', ')}]</div> })}
        </div>
      )}
    </div>
  )
}

function TokenStrip({ session, selRow, onPick }: { session: Session; selRow: number; onPick: (i: number) => void }) {
  const t = useT()
  const toks = session.tokens
  const roles = session.roles
  const np = session.prompt.length
  const answer = roles && session.generated.length ? session.answerText : ''
  const box = useRef<HTMLDivElement>(null)
  const atBottom = useRef(true)
  // Follow new tokens while the reader is at the bottom; scrolling up stops that.
  useLayoutEffect(() => {
    const el = box.current
    if (el && atBottom.current) el.scrollTop = el.scrollHeight
  }, [toks.length])
  // Keep the selected token visible, moving only this box (not the page).
  useLayoutEffect(() => {
    const el = box.current
    const chip = el?.children[selRow] as HTMLElement | undefined
    if (!el || !chip) return
    const top = chip.offsetTop
    if (top < el.scrollTop) el.scrollTop = top - 4
    else if (top + chip.offsetHeight > el.scrollTop + el.clientHeight) el.scrollTop = top + chip.offsetHeight - el.clientHeight + 4
  }, [selRow])
  return (
    <>
      <div className="chips strip" ref={box}
        onScroll={e => { const el = e.currentTarget; atBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 8 }}>
        {toks.map((id, i) => (
          <button key={i} className={'chip' + chipClass(id, roles?.[i]) + (i >= np ? ' gen' : '') + (i === selRow ? ' sel' : '')} onClick={() => onPick(i)} style={{ cursor: 'pointer' }}
            title={roles ? t.roles[roles[i]] : undefined}>
            <b>{showToken(id)}</b><small>{id}</small>
          </button>
        ))}
        {!session.finished && <span className="chip next"><b>?</b><small>{t.dbg.next}</small></span>}
      </div>
      {answer && <AnswerBox label={t.dbg.answerSoFar} text={answer} />}
    </>
  )
}

/** Whether the answer is shown. Kept while the app is open, so changing the page does not fold it again. */
let answerOpen = false

/**
 * The answer so far, folded at first (the chips above show the same text). Opened, it grows to about five lines, then
 * scrolls; while the reader is at the bottom it follows new text.
 */
function AnswerBox({ label, text }: { label: string; text: string }) {
  const td = useT().dbg
  const [open, setOpen] = useState(answerOpen)
  const box = useRef<HTMLDivElement>(null)
  const atBottom = useRef(true)
  useLayoutEffect(() => {
    const el = box.current
    if (el && atBottom.current) el.scrollTop = el.scrollHeight
  }, [text, open])
  const toggle = () => { answerOpen = !open; atBottom.current = true; setOpen(!open) }
  return (
    <div className={'answer' + (open ? '' : ' folded')}>
      <button className="foldbt" aria-expanded={open} title={open ? td.answerFold : td.answerOpen} onClick={toggle}><i>{open ? '▾' : '▸'}</i> <b>{label}</b></button>
      {open && <div className="answer-text" ref={box}
        onScroll={e => { const el = e.currentTarget; atBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 8 }}>{text}</div>}
    </div>
  )
}

function Timeline({ session }: { session: Session }) {
  const td = useT().dbg
  const n = session.perToken
  const nLayer = session.model.cfg.nLayer
  const arch = session.model.arch
  const cur = session.current?.index ?? -1
  const done = session.steps.length - 1
  return (
    <div>
      <p className="h" style={{ margin: '4px 0' }}>{td.opsOfToken(n)}<span>{td.opsLegend}</span></p>
      <div className="tl">
        {Array.from({ length: n }, (_, i) => {
          const { layer, kind } = opAt(nLayer, i, arch)
          const info = opInfo(kind, arch.id)
          const g = info.group
          const bp = session.breakpoints.has(bpKey(layer, kind)) || session.breakpoints.has(bpKey('*', kind)) || (kind === arch.layerOps[0] && session.breakpoints.has(bpKey(layer, '*')))
          return <i key={i} title={`${i + 1}. ${layer >= 0 ? `${td.block} ${layer} · ` : ''}${info.title}`} className={(i === cur ? 'cur' : '') + (bp ? ' bp' : '')}
            onClick={() => session.goTo(i)}
            style={{ height: kind === 'embed' || g === 'out' ? 20 : kind === 'softmax' || kind === 'gelu' || kind === 'swiglu' || kind === 'rope' ? 16 : 11, background: GROUP_COLOR[g], opacity: i <= done ? 1 : 0.25 }} />
        })}
      </div>
    </div>
  )
}

function Candidates({ session, step }: { session: Session; step?: Step }) {
  const td = useT().dbg
  const live = step && (step.kind === 'probs' || step.kind === 'sample') ? step.sample : undefined
  const last = session.generated[session.generated.length - 1]
  const info = live ?? last?.sample
  const ti = live ? step!.tokenIndex : last?.tokenIndex ?? 0
  // with a baseline (run started from the Experiment page): the unmodified model's probability, both at temperature 1
  const base = (session.baseline || session.compared) && info ? session.baselineAt(ti) : null
  const fx = useT().fx
  const pct = (p: number) => (p * 100).toFixed(1) + '%'
  return (
    <div className="pn">
      <p className="h">{live ? td.candidates : last ? td.lastSampled(last.tokenIndex + 1) : td.candidates}<span>{base ? (session.compared ? fx.baseCols : session.steer ? td.baseColsSteer : td.baseCols) : info ? td.kept(info.kept) : ''}</span></p>
      {info ? (
        <div className="cand" style={base ? { gridTemplateColumns: '80px minmax(0,1fr) 50px 50px' } : undefined}>
          {info.ids.slice(0, 8).map((id, i) => {
            const p = base ? info.rawProbs[i] : info.probs[i]
            const top = base ? info.rawProbs[0] : info.probs[0]
            return (
              <Frag key={id}>
                <span className={'tok' + (id === info.chosen ? ' chosen' : '')}>{info.penalized?.[i] && <span className="penmark" title={td.penalizedMark}>↺</span>}<TokText id={id} focusable /></span>
                <span className="bar"><i style={{ width: `${100 * p / (top || 1)}%`, background: i < info.kept ? 'var(--G)' : '#2fc47a44' }} /></span>
                <span className="p">{pct(p)}</span>
                {base && <span className="p muted" title={session.compared ? fx.baseTitle : session.steer ? td.baseTitleSteer : td.baseTitle}>{pct(base[id])}</span>}
              </Frag>
            )
          })}
        </div>
      ) : <div className="muted">{td.candWait(session.perToken)}</div>}
      {session.baseline && !session.compared && info && !base && <div className="muted small" style={{ marginTop: 6 }}>{session.steer ? td.divergedSteer : td.diverged}</div>}
    </div>
  )
}

function TopValues({ step }: { step: Step }) {
  const td = useT().dbg
  const data = step.data
  const ids = useMemo(() => topIndices(data, 24), [data])
  return (
    <div className="kv"><b>{td.largestValues}</b><span>{td.idValue}</span>
      <div className="vals" style={{ gridTemplateColumns: 'minmax(0,1fr) auto' }}>
        {ids.map(id => <Frag key={id}><span style={{ textAlign: 'left' }}><i>{id}</i>{showToken(id)}</span><span>{fmt(data[id], 4)}</span></Frag>)}
      </div>
    </div>
  )
}
