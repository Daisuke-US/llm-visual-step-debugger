import { useState } from 'react'
import type { Weights } from '../engine/weights'
import type { Session } from '../engine/session'
import type { OpKind } from '../engine/model'
import { useSession } from './App'
import { KV_COLORS } from './opinfo'
import { Ablation, scaleText } from '../engine/ablation'
import { useT } from './i18n'

const fac = (s: number, off = '') => (s === 0 ? (off && ' ' + off) : ' ' + scaleText(s))
const headList = (ab: Ablation, l: number, off = '') => ab.headsIn(l).map(h => `${h}${fac(ab.headScale(l, h), off)}`).join(', ')
const onlyOffIn = (ab: Ablation, l: number) => ab.offHeadsIn(l).length === ab.headsIn(l).length && (!ab.attn(l) || ab.attnScale(l) === 0) && (!ab.mlp(l) || ab.mlpScale(l) === 0)

const M = (n: number) => (n < 1e4 ? n.toLocaleString() : (n / 1e6).toFixed(2) + 'M')

export function NetworkView({ weights, session, openWeight }: { weights: Weights; session: Session | null; openWeight: (n: string) => void }) {
  useSession(session)
  const t = useT()
  const tn = t.net
  const offWord = t.ablation.off
  const cfg = weights.config
  const cur = session?.current
  // follows the debugger's current block until the user picks one; "Follow" returns to following
  const [pinned, setPinned] = useState<number | null>(null)
  const [lastLayer, setLastLayer] = useState(0)
  if (cur && cur.layer >= 0 && cur.layer !== lastLayer) setLastLayer(cur.layer)
  const following = pinned === null
  const shownBlock = pinned ?? (cur && cur.layer >= 0 ? cur.layer : lastLayer)
  const setBlk = (l: number) => setPinned(l)
  const size = (n: string) => weights.get(n).data.length
  const llama = cfg.arch === 'llama'
  const prefix = (l: number) => (llama ? `layers.${l}.` : `h.${l}.`)
  const blockParams = (l: number) => [...weights.tensors.keys()].filter(k => k.startsWith(prefix(l))).reduce((a, k) => a + size(k), 0)
  const done = (l: number) => !!cur && (cur.layer > l || (cur.layer < 0 && cur.index > 0))
  const T = session?.model.T ?? 0
  const attnOps = (session?.model.arch.attnOps ?? []) as OpKind[]
  const ab = session?.ablation ?? Ablation.none
  const shownOff = onlyOffIn(ab, shownBlock) ? '' : offWord
  const attnOff = (l: number) => ab.attn(l) || ab.headsIn(l).length > 0
  const offStyle = { backgroundImage: 'repeating-linear-gradient(135deg, #8b95a5 0 3px, transparent 3px 6px)', backgroundColor: '#2a2f38' }

  const Comp = ({ label, shape, n, color, w }: { label: string; shape: string; n: string; color: string; w?: string }) => (
    <div className="comp" style={{ '--c': color } as React.CSSProperties} onClick={() => w && openWeight(w)}>
      <span>{label}</span><span className="mn muted">{shape}</span><span className="mn muted" style={{ textAlign: 'right' }}>{n}</span>
    </div>
  )

  return (
    <div style={{ display: 'grid', gridTemplateRows: 'auto minmax(0,1fr)', height: '100%' }}>
      <div className="toolbar">
        <span>{tn.total(<b>{weights.totalParams().toLocaleString()}</b>, <b>{cfg.nLayer}</b>, <b>{cfg.nEmbd}</b>, <b>{cfg.nHead}</b>)}{cfg.nKvHead !== cfg.nHead && tn.gqa(<b>{cfg.nKvHead}</b>)}{tn.vocabCtx(<b>{cfg.nVocab.toLocaleString()}</b>, <b>{cfg.nCtx.toLocaleString()}</b>)}</span>
        <button className={'bt' + (following ? ' on' : '')} onClick={() => setPinned(null)} title={tn.followTitle}>{tn.follow}</button>
      </div>
      <div className="net">
        <div className="pn" style={{ overflow: 'auto' }}>
          <p className="h">{tn.whole}<span>{tn.parameters}</span></p>
          <Comp label={tn.tokenSeq} shape={`[${T || 'T'}]`} n="" color="var(--am)" />
          {llama ? <>
            <Comp label={'embed_tokens · ' + tn.tokEmb} shape={weights.get('embed_tokens.weight').shape.join('×')} n={M(size('embed_tokens.weight'))} color="var(--B)" w="embed_tokens.weight" />
            <div className="comp" style={{ '--c': 'var(--B)', cursor: 'default', opacity: 0.7 } as React.CSSProperties}><span>{tn.noPos}</span><span className="mn muted">{tn.ropeInAttn}</span><span className="mn muted" style={{ textAlign: 'right' }}>0</span></div>
          </> : <>
            <Comp label={'wte · ' + tn.tokEmb} shape={weights.get('wte.weight').shape.join('×')} n={M(size('wte.weight'))} color="var(--B)" w="wte.weight" />
            <Comp label={'wpe · ' + tn.posEmb} shape={weights.get('wpe.weight').shape.join('×')} n={M(size('wpe.weight'))} color="var(--B)" w="wpe.weight" />
          </>}
          <div className="blk muted small" style={{ cursor: 'default' }}><span /><span>{tn.attention}</span><span>MLP</span><span style={{ textAlign: 'right' }}>{tn.perBlock}</span></div>
          {Array.from({ length: cfg.nLayer }, (_, l) => {
            const isCur = cur?.layer === l
            const attnOn = done(l) || (isCur && attnOps.includes(cur!.kind))
            return (
              <div key={l} className={'blk' + (l === shownBlock ? ' on' : '')} onClick={() => setBlk(l)}>
                <span className="mn" style={{ color: done(l) ? 'var(--G)' : isCur ? 'var(--at)' : 'var(--am)' }}>{tn.block} {l}</span>
                <i style={attnOff(l) ? offStyle : { background: attnOn || isCur ? 'var(--R)' : '#ff5a4f44' }} title={attnOff(l) ? (ab.attn(l) ? (ab.attnScale(l) === 0 ? tn.attnOffTitle : tn.attnScaledTitle(ab.attnScale(l))) : ab.offHeadsIn(l).length === ab.headsIn(l).length ? tn.headsOffTitle(ab.headsIn(l).join(', ')) : tn.headsChangedTitle(headList(ab, l, offWord))) : undefined} />
                <i style={ab.mlp(l) ? offStyle : { background: done(l) || (isCur && !attnOps.includes(cur!.kind)) ? 'var(--Y)' : '#ffbf3c44' }} title={ab.mlp(l) ? (ab.mlpScale(l) === 0 ? tn.mlpOffTitle : tn.mlpScaledTitle(ab.mlpScale(l))) : undefined} />
                <span className="mn muted" style={{ textAlign: 'right' }}>{M(blockParams(l))}</span>
              </div>
            )
          })}
          {llama
            ? <Comp label={'norm · ' + tn.finalRms} shape={`${cfg.nEmbd}`} n={M(size('norm.weight'))} color="var(--G)" w="norm.weight" />
            : <Comp label={'ln_f · ' + tn.finalLn} shape={`${cfg.nEmbd}×2`} n={M(size('ln_f.weight') + size('ln_f.bias'))} color="var(--G)" w="ln_f.weight" />}
          <Comp label={tn.logits(llama ? 'embed_tokens' : 'wte')} shape={`${cfg.nEmbd}×${cfg.nVocab}`} n={tn.shared} color="var(--G)" w={llama ? 'embed_tokens.weight' : 'wte.weight'} />
          <div className="comp wrap" style={{ '--c': 'var(--G)', cursor: 'default' } as React.CSSProperties}><span>{tn.sampling}</span><span className="mn muted">repetition penalty · temperature · top-k · top-p</span></div>
        </div>
        <div className="pn netdetail">
          <p className="h">{tn.detail(shownBlock, following)}<span>{tn.detailHint(blockParams(shownBlock).toLocaleString())}</span></p>
          {llama
            ? <LlamaBlockDiagram l={shownBlock} weights={weights} cur={cur && cur.layer === shownBlock ? cur.kind : null} T={T} openWeight={openWeight} ab={ab} />
            : <BlockDiagram l={shownBlock} weights={weights} cur={cur && cur.layer === shownBlock ? cur.kind : null} T={T} openWeight={openWeight} ab={ab} />}
          {ab.countIn(shownBlock) > 0 && <p className="offnote" style={{ marginTop: 8 }}>{(onlyOffIn(ab, shownBlock) ? tn.offIn : tn.changedIn)([ab.headsIn(shownBlock).length ? tn.offHeads(headList(ab, shownBlock, shownOff)) : '', ab.attn(shownBlock) ? tn.offAttn + fac(ab.attnScale(shownBlock), shownOff) : '', ab.mlp(shownBlock) ? tn.offMlp + fac(ab.mlpScale(shownBlock), shownOff) : ''].filter(Boolean).join(', '))}</p>}
        </div>
      </div>
    </div>
  )
}

/**
 * Inside-attention steps as their own row of boxes: Scores -> Softmax -> Attention × Value.
 * Softmax gets a thicker frame, a tinted fill and a probability-bar glyph so it stands out
 * even when the debugger is somewhere else.
 */
function AttnSteps({ cx, y, hd, cur, marker, toY }: { cx: number; y: number; hd: number; cur: OpKind | null; marker: string; toY: number }) {
  const tn = useT().net
  const R = '#ff5a4f'
  const h = 40, gap = 14
  const boxes: { kind: OpKind; w: number; title: string; sub: string }[] = [
    { kind: 'scores', w: 80, title: tn.stepScores, sub: `QKᵀ/√${hd}` },
    { kind: 'softmax', w: 104, title: 'Softmax', sub: tn.stepSoftmaxSub },
    { kind: 'attn', w: 124, title: tn.stepAv, sub: tn.stepAvSub },
  ]
  const total = boxes.reduce((a, b) => a + b.w, 0) + gap * (boxes.length - 1)
  let x = cx - total / 2
  return (
    <g>
      {boxes.map((b, i) => {
        const bx = x
        x += b.w + gap
        const on = cur === b.kind
        const sm = b.kind === 'softmax'
        return (
          <g key={b.kind}>
            {i > 0 && <line x1={bx - gap + 1} y1={y + h / 2} x2={bx - 1} y2={y + h / 2} stroke="#4c5566" strokeWidth={2} markerEnd={`url(#${marker})`} />}
            {sm && <rect x={bx - 4} y={y - 4} width={b.w + 8} height={h + 8} rx={10} fill="none" stroke={R} strokeOpacity={0.35} strokeWidth={1.5} strokeDasharray="3 3" />}
            <rect x={bx} y={y} width={b.w} height={h} rx={7} fill={on ? R : sm ? '#ff5a4f26' : '#1b212b'} stroke={R} strokeWidth={sm ? 3 : 1.5} />
            {sm && [5, 9, 3, 12, 4].map((bh, k) => (
              <rect key={k} x={bx + 6 + k * 4} y={y + 15 - bh} width={3} height={bh} fill={on ? '#0f1218' : R} />
            ))}
            <text x={bx + b.w / 2 + (sm ? 9 : 0)} y={y + 17} textAnchor="middle" style={{ font: `${sm ? 800 : 700} ${sm ? 13 : 11}px Figtree, sans-serif`, fill: on ? '#0f1218' : '#e6e9ef' }}>{b.title}</text>
            <text x={bx + b.w / 2} y={y + 32} textAnchor="middle" style={{ fontSize: 9, fill: on ? '#0f1218' : '#8b95a5' }}>{b.sub}</text>
          </g>
        )
      })}
      {/* Attention × Value result flows down into the output projection */}
      <line x1={x - gap - boxes[2].w / 2} y1={y + h} x2={cx + 20} y2={toY} stroke="#4c5566" strokeWidth={2} markerEnd={`url(#${marker})`} />
    </g>
  )
}

function BlockDiagram({ l, weights, cur, T, openWeight, ab }: { l: number; weights: Weights; cur: OpKind | null; T: number; openWeight: (n: string) => void; ab: Ablation }) {
  const tn = useT().net
  const P = (s: string) => `h.${l}.${s}`
  const n = (s: string) => weights.get(P(s)).data.length
  const t = T || 'T'
  const node = (x: number, y: number, w: number, h: number, color: string, title: string, sub: string, kinds: OpKind[], weight?: string, off = false) => {
    const on = cur !== null && kinds.includes(cur)
    return (
      <g className="node" onClick={() => weight && openWeight(weight)}>
        <rect x={x} y={y} width={w} height={h} rx={8} fill={on ? color : '#1b212b'} stroke={off ? '#8b95a5' : color} strokeWidth={2} strokeDasharray={off ? '6 4' : undefined} />
        {off && <text x={x + w - 8} y={y + 14} textAnchor="end" style={{ font: '800 10px Figtree, sans-serif', fill: '#ff5a4f' }}>OFF</text>}
        <text x={x + w / 2} y={y + h / 2 - 3} textAnchor="middle" style={{ font: "700 13px Figtree, sans-serif", fill: on ? '#0f1218' : '#e6e9ef' }}>{title}</text>
        <text x={x + w / 2} y={y + h / 2 + 14} textAnchor="middle" style={{ fontSize: 10, fill: on ? '#0f1218' : '#8b95a5' }}>{sub}</text>
      </g>
    )
  }
  const arrow = (x1: number, y1: number, x2: number, y2: number) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#4c5566" strokeWidth={2} markerEnd="url(#ah)" />
  const R = '#ff5a4f', Y = '#ffbf3c'
  const plus = (y: number, on: boolean) => (
    <g><circle cx={60} cy={y} r={13} fill={on ? '#4c8dff' : '#0f1218'} stroke="#4c8dff" strokeWidth={3} /><text x={60} y={y + 5} textAnchor="middle" style={{ fontSize: 14 }}>+</text></g>
  )
  return (
    <svg className="netsvg" viewBox="0 0 780 470" preserveAspectRatio="xMidYMin meet">
      <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#4c5566" /></marker></defs>
      <text x={8} y={20} style={{ fill: '#8b95a5' }}>{tn.residual} [{t}, 768]</text>
      <line x1={60} y1={30} x2={60} y2={460} stroke="#4c8dff" strokeWidth={8} strokeLinecap="round" />
      <path d="M60 65 H 110" stroke="#4c5566" strokeWidth={2} />
      {node(110, 40, 140, 50, R, 'LN1', tn.each768, ['ln1'], P('ln_1.weight'))}
      {arrow(250, 65, 290, 65)}
      {node(290, 40, 180, 50, R, tn.qkvProj, `768 → 2304 · ${M(n('attn.c_attn.weight') + n('attn.c_attn.bias'))}`, ['qkv'], P('attn.c_attn.weight'))}
      {arrow(470, 65, 505, 65)}
      {Array.from({ length: 12 }, (_, h) => (
        <g key={h}>
          <rect x={510 + (h % 6) * 36} y={30 + Math.floor(h / 6) * 36} width={32} height={32} rx={5} fill={ab.head(l, h) ? '#2a2f38' : cur === 'scores' || cur === 'softmax' ? R : '#1b212b'} stroke={ab.head(l, h) ? '#8b95a5' : R} />
          <text x={526 + (h % 6) * 36} y={51 + Math.floor(h / 6) * 36} textAnchor="middle" style={{ fontSize: 10, fill: ab.head(l, h) ? '#8b95a5' : cur === 'scores' || cur === 'softmax' ? '#0f1218' : '#e6e9ef' }}>{h}</text>
          {ab.head(l, h) && <path d={`M${512 + (h % 6) * 36} ${32 + Math.floor(h / 6) * 36} l28 28 M${540 + (h % 6) * 36} ${32 + Math.floor(h / 6) * 36} l-28 28`} stroke="#ff5a4f" strokeWidth={2} />}
        </g>
      ))}
      <text x={618} y={114} textAnchor="middle" style={{ fill: R, fontSize: 11 }}>{tn.headsCaption}</text>
      <AttnSteps cx={606} y={122} hd={64} cur={cur} marker="ah" toY={186} />
      {node(530, 186, 180, 46, R, tn.outProj, `768 → 768 · ${M(n('attn.c_proj.weight') + n('attn.c_proj.bias'))}`, ['attn_proj'], P('attn.c_proj.weight'), ab.attn(l))}
      <path d="M530 209 H 74" stroke="#4c5566" strokeWidth={2} fill="none" markerEnd="url(#ah)" />
      {plus(209, cur === 'resid1')}
      <path d="M60 295 H 110" stroke="#4c5566" strokeWidth={2} />
      {node(110, 270, 140, 50, Y, 'LN2', tn.each768, ['ln2'], P('ln_2.weight'))}
      {arrow(250, 295, 290, 295)}
      {node(290, 270, 180, 50, Y, 'MLP up (fc)', `768 → 3072 · ${M(n('mlp.c_fc.weight') + n('mlp.c_fc.bias'))}`, ['mlp_fc'], P('mlp.c_fc.weight'))}
      {arrow(470, 295, 510, 295)}
      {node(510, 270, 130, 50, Y, 'GELU', tn.neurons3072, ['gelu'])}
      {arrow(575, 320, 575, 360)}
      {node(490, 360, 180, 50, Y, 'MLP down (proj)', `3072 → 768 · ${M(n('mlp.c_proj.weight') + n('mlp.c_proj.bias'))}`, ['mlp_proj'], P('mlp.c_proj.weight'), ab.mlp(l))}
      <path d="M490 385 H 74" stroke="#4c5566" strokeWidth={2} fill="none" markerEnd="url(#ah)" />
      {plus(385, cur === 'resid2')}
      <text x={110} y={450} style={{ font: '12px Figtree, sans-serif', fill: '#8b95a5' }}>{tn.gpt2Legend}</text>
    </svg>
  )
}

/** SmolLM2 (Llama) block: RMSNorm, Q/K/V, RoPE, grouped-query attention, o_proj, RMSNorm, SwiGLU MLP. */
function LlamaBlockDiagram({ l, weights, cur, T, openWeight, ab }: { l: number; weights: Weights; cur: OpKind | null; T: number; openWeight: (n: string) => void; ab: Ablation }) {
  const tn = useT().net
  const cfg = weights.config
  const P = (s: string) => `layers.${l}.${s}`
  const n = (s: string) => weights.get(P(s)).data.length
  const shape = (s: string) => weights.get(P(s)).shape
  const t = T || 'T'
  const d = cfg.nEmbd, hd = cfg.headDim, H = cfg.nHead, KV = cfg.nKvHead, group = H / KV
  const R = '#ff5a4f', Y = '#ffbf3c', V = '#a777ff'
  const node = (x: number, y: number, w: number, h: number, color: string, title: string, sub: string, kinds: OpKind[], weight?: string, off = false) => {
    const on = cur !== null && kinds.includes(cur)
    return (
      <g className="node" onClick={() => weight && openWeight(weight)}>
        <rect x={x} y={y} width={w} height={h} rx={8} fill={on ? color : '#1b212b'} stroke={off ? '#8b95a5' : color} strokeWidth={2} strokeDasharray={off ? '6 4' : undefined} />
        {off && <text x={x + w - 8} y={y + 14} textAnchor="end" style={{ font: '800 10px Figtree, sans-serif', fill: '#ff5a4f' }}>OFF</text>}
        <text x={x + w / 2} y={y + h / 2 - 3} textAnchor="middle" style={{ font: '700 13px Figtree, sans-serif', fill: on ? '#0f1218' : '#e6e9ef' }}>{title}</text>
        <text x={x + w / 2} y={y + h / 2 + 14} textAnchor="middle" style={{ fontSize: 10, fill: on ? '#0f1218' : '#8b95a5' }}>{sub}</text>
      </g>
    )
  }
  const arrow = (x1: number, y1: number, x2: number, y2: number) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#4c5566" strokeWidth={2} markerEnd="url(#ahl)" />
  const plus = (y: number, on: boolean) => (
    <g><circle cx={60} cy={y} r={13} fill={on ? '#4c8dff' : '#0f1218'} stroke="#4c8dff" strokeWidth={3} /><text x={60} y={y + 5} textAnchor="middle" style={{ fontSize: 14 }}>+</text></g>
  )
  const attnOn = cur === 'scores' || cur === 'softmax' || cur === 'attn'
  // query heads drawn in KV groups: each group frame holds `group` query heads and the K/V head they share
  const gw = 27 * group + 8
  return (
    <svg className="netsvg" viewBox="0 0 900 490" preserveAspectRatio="xMidYMin meet">
      <defs><marker id="ahl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#4c5566" /></marker></defs>
      <text x={8} y={20} style={{ fill: '#8b95a5' }}>{tn.residual} [{t}, {d}]</text>
      <line x1={60} y1={30} x2={60} y2={430} stroke="#4c8dff" strokeWidth={8} strokeLinecap="round" />
      <path d="M60 75 H 100" stroke="#4c5566" strokeWidth={2} />
      {node(100, 50, 130, 50, V, 'RMSNorm 1', tn.noBeta(d), ['ln1'], P('input_layernorm.weight'))}
      {arrow(230, 75, 262, 78)}
      {node(265, 16, 150, 38, R, `Q  ${d}→${shape('self_attn.q_proj.weight')[0]}`, M(n('self_attn.q_proj.weight')), ['qkv'], P('self_attn.q_proj.weight'))}
      {node(265, 59, 150, 38, R, `K  ${d}→${shape('self_attn.k_proj.weight')[0]}`, M(n('self_attn.k_proj.weight')), ['qkv'], P('self_attn.k_proj.weight'))}
      {node(265, 102, 150, 38, R, `V  ${d}→${shape('self_attn.v_proj.weight')[0]}`, M(n('self_attn.v_proj.weight')), ['qkv'], P('self_attn.v_proj.weight'))}
      {arrow(415, 78, 447, 78)}
      {node(450, 53, 110, 50, V, 'RoPE', tn.rotate, ['rope'])}
      {arrow(560, 78, 588, 64)}
      {Array.from({ length: KV }, (_, g) => {
        const x = 594 + g * (gw + 6)
        const c = KV_COLORS[g % KV_COLORS.length]
        return (
          <g key={g}>
            <rect x={x - 4} y={14} width={gw} height={100} rx={8} fill="none" stroke={c} strokeDasharray="4 3" />
            {Array.from({ length: group }, (_, i) => {
              const h = g * group + i
              return (
                <g key={h}>
                  <rect x={x + i * 27} y={22} width={24} height={24} rx={4} fill={ab.head(l, h) ? '#2a2f38' : attnOn ? c : '#1b212b'} stroke={ab.head(l, h) ? '#8b95a5' : c} />
                  <text x={x + i * 27 + 12} y={38} textAnchor="middle" style={{ fontSize: 9, fill: ab.head(l, h) ? '#8b95a5' : attnOn ? '#0f1218' : '#e6e9ef' }}>Q{h}</text>
                  {ab.head(l, h) && <path d={`M${x + i * 27 + 2} 24 l20 20 M${x + i * 27 + 22} 24 l-20 20`} stroke="#ff5a4f" strokeWidth={2} />}
                </g>
              )
            })}
            <line x1={x + gw / 2 - 4} y1={48} x2={x + gw / 2 - 4} y2={70} stroke={c} strokeWidth={1.5} />
            <rect x={x + 4} y={72} width={gw - 16} height={32} rx={5} fill={attnOn ? c : '#1b212b'} stroke={c} />
            <text x={x + gw / 2 - 4} y={92} textAnchor="middle" style={{ fontSize: 10, fill: attnOn ? '#0f1218' : '#e6e9ef' }}>K{g} · V{g}</text>
          </g>
        )
      })}
      {(() => {
        // long translations (ja/es) would run past the right edge: squeeze them into the width of the head groups
        const cap = tn.gqaCaption(H, hd, group)
        return <text x={732} y={130} textAnchor="middle" style={{ fill: R, fontSize: 11 }} {...([...cap].reduce((a, ch) => a + (ch.charCodeAt(0) > 0x2e80 ? 2 : 1), 0) > 46 ? { textLength: 296, lengthAdjust: 'spacingAndGlyphs' } : {})}>{cap}</text>
      })()}
      <AttnSteps cx={724} y={138} hd={hd} cur={cur} marker="ahl" toY={198} />
      {node(642, 198, 180, 44, R, 'Output (o_proj)', `${d} → ${d} · ${M(n('self_attn.o_proj.weight'))}`, ['attn_proj'], P('self_attn.o_proj.weight'), ab.attn(l))}
      <path d="M642 220 H 74" stroke="#4c5566" strokeWidth={2} fill="none" markerEnd="url(#ahl)" />
      {plus(220, cur === 'resid1')}
      <path d="M60 295 H 100" stroke="#4c5566" strokeWidth={2} />
      {node(100, 270, 130, 50, V, 'RMSNorm 2', tn.noBeta(d), ['ln2'], P('post_attention_layernorm.weight'))}
      {arrow(230, 295, 262, 295)}
      {node(265, 248, 160, 42, Y, `gate  ${d}→${cfg.nInner}`, M(n('mlp.gate_proj.weight')), ['gate_up'], P('mlp.gate_proj.weight'))}
      {node(265, 300, 160, 42, Y, `up  ${d}→${cfg.nInner}`, M(n('mlp.up_proj.weight')), ['gate_up'], P('mlp.up_proj.weight'))}
      {arrow(425, 269, 466, 288)}
      {arrow(425, 321, 466, 304)}
      {node(468, 270, 170, 50, V, 'SwiGLU', `SiLU(gate) × up · ${cfg.nInner}`, ['swiglu'])}
      {arrow(553, 320, 553, 352)}
      {node(463, 354, 180, 50, Y, 'MLP down', `${cfg.nInner} → ${d} · ${M(n('mlp.down_proj.weight'))}`, ['mlp_proj'], P('mlp.down_proj.weight'), ab.mlp(l))}
      <path d="M463 379 H 74" stroke="#4c5566" strokeWidth={2} fill="none" markerEnd="url(#ahl)" />
      {plus(379, cur === 'resid2')}
      <text x={100} y={452} style={{ font: '12px Figtree, sans-serif', fill: '#8b95a5' }}>{tn.llamaLegend1}</text>
      <text x={100} y={472} style={{ font: '12px Figtree, sans-serif', fill: '#8b95a5' }}>{tn.llamaLegend2}</text>
    </svg>
  )
}
