import { useState } from 'react'
import type { OpKind, Step } from '../engine/model'
import { opIndex, type Session } from '../engine/session'
import { KV_COLORS, opInfo } from './opinfo'
import { useT } from './i18n'

const R = '#ff5a4f', Y = '#ffbf3c', V = '#a777ff', B = '#4c8dff', G = '#2fc47a'
const DIM = '#1b212b', INK = '#0f1218', TXT = '#e6e9ef', MUTED = '#8b95a5', LINE = '#4c5566'

/**
 * Small version of the Network page's block diagram, for the Debugger.
 * Top: the whole model as a strip (embedding, every block, output). Below: the current block.
 * The box of the current op is filled; clicking a box jumps to that op.
 */
export function MiniNetwork({ session, step, openNetwork }: { session: Session; step: Step; openNetwork?: () => void }) {
  const tm = useT().mini
  const cfg = session.model.cfg
  const arch = session.model.arch
  const llama = arch.id === 'llama'
  const nLayer = cfg.nLayer
  const inBlock = step.layer >= 0
  // outside the blocks, show the block next to where we are (block 0 before, the last block after)
  const l = inBlock ? step.layer : step.kind === 'embed' ? 0 : nLayer - 1
  const cur: OpKind | null = inBlock ? step.kind : null
  const ab = session.ablation
  const [hover, setHover] = useState<number | null>(null) // block tick under the mouse
  const done = session.steps.length - 1
  const go = (layer: number, kind: OpKind) => { if (!session.running) session.goTo(opIndex(nLayer, layer, kind, arch)) }
  const title = (layer: number, kind: OpKind) => `${layer >= 0 ? `${tm.block} ${layer} · ` : ''}${opInfo(kind, arch.id).title}${tm.clickGo}`
  const isDone = (layer: number, kind: OpKind) => opIndex(nLayer, layer, kind, arch) <= done

  const node = (x: number, y: number, w: number, h: number, color: string, label: string, kinds: OpKind[], off = false, emph = false) => {
    const on = cur !== null && kinds.includes(cur)
    const reached = kinds.some(k => isDone(l, k))
    return (
      <g className="node" onClick={() => go(l, kinds[0])}>
        <title>{title(l, kinds[0])}</title>
        <rect x={x} y={y} width={w} height={h} rx={4} fill={on ? color : emph ? color + '26' : DIM} stroke={off ? MUTED : color} strokeWidth={on || emph ? 2 : 1.3}
          strokeDasharray={off ? '3 2' : undefined} opacity={on || reached ? 1 : 0.45} />
        <text x={x + w / 2} y={y + h / 2 + 3.5} textAnchor="middle" style={{ font: `${on ? 800 : 600} 10.5px Figtree, sans-serif`, fill: on ? INK : off ? MUTED : TXT }}>{label}</text>
      </g>
    )
  }
  const arrow = (x1: number, y1: number, x2: number, y2: number) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={LINE} strokeWidth={1.2} markerEnd="url(#mah)" />
  const plus = (y: number, kind: OpKind) => {
    const on = cur === kind
    return (
      <g className="node" onClick={() => go(l, kind)}>
        <title>{title(l, kind)}</title>
        <circle cx={14} cy={y} r={7} fill={on ? B : INK} stroke={B} strokeWidth={2} />
        <text x={14} y={y + 3.5} textAnchor="middle" style={{ font: '700 10px Figtree, sans-serif', fill: on ? INK : TXT }}>+</text>
      </g>
    )
  }

  // whole-model strip: [Emb] [block ticks...] [Out]
  const stripX = 32, stripW = 186
  const tw = stripW / nLayer
  const finalOn = !inBlock && step.kind !== 'embed'

  // heads
  const H = cfg.nHead, KV = cfg.nKvHead, group = H / KV
  const headsOn = cur === 'scores' || cur === 'softmax' || cur === 'attn'
  const cols = H <= 12 ? H : Math.ceil(H / 2)
  const rows = Math.ceil(H / cols)
  const hx = 164, hw = 84, gap = 1.5
  const sq = Math.min(10, (hw - (cols - 1) * gap) / cols)
  const hy = 40

  const mid = llama ? 'RoPE' : null
  const normLabel = llama ? 'RMSNorm' : 'LN'

  return (
    <div className="mininet">
      <p className="h" style={{ margin: '0 0 4px' }}>
        {tm.where}
        {openNetwork && <a href="#" onClick={e => { e.preventDefault(); openNetwork() }} style={{ fontWeight: 400 }}>{tm.network}</a>}
      </p>
      <svg viewBox="0 0 250 236" width="100%" style={{ display: 'block' }}>
        <defs><marker id="mah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill={LINE} /></marker></defs>

        {/* whole model */}
        <g className="node" onClick={() => go(-1, 'embed')}>
          <title>{title(-1, 'embed')}</title>
          <rect x={1} y={2} width={28} height={14} rx={3} fill={step.kind === 'embed' ? B : DIM} stroke={B} />
          <text x={15} y={12} textAnchor="middle" style={{ font: '700 8px Figtree, sans-serif', fill: step.kind === 'embed' ? INK : TXT }}>Emb</text>
        </g>
        {Array.from({ length: nLayer }, (_, b) => {
          const off = ab.countIn(b) > 0
          const fill = b === step.layer ? '#fff' : isDone(b, 'resid2') ? '#5b6a82' : '#262d39'
          return (
            <g key={b} className="node" onClick={() => go(b, arch.layerOps[0])} onMouseEnter={() => setHover(b)} onMouseLeave={() => setHover(h => (h === b ? null : h))}>
              {/* invisible hit area over the full strip height, so thin ticks are easy to point at */}
              <rect x={stripX + b * tw} y={0} width={tw} height={18} fill="transparent" />
              <rect x={stripX + b * tw + 0.4} y={b === step.layer || b === hover ? 1 : 4} width={Math.max(1, tw - 0.8)} height={b === step.layer || b === hover ? 16 : 10} rx={1}
                fill={b === hover && b !== step.layer ? Y : fill} stroke={off ? R : 'none'} strokeWidth={off ? 0.8 : 0} />
            </g>
          )
        })}
        <g className="node" onClick={() => go(-1, arch.finalOps[0])}>
          <title>{title(-1, arch.finalOps[0])}</title>
          <rect x={221} y={2} width={28} height={14} rx={3} fill={finalOn ? G : DIM} stroke={G} />
          <text x={235} y={12} textAnchor="middle" style={{ font: '700 8px Figtree, sans-serif', fill: finalOn ? INK : TXT }}>Out</text>
        </g>
        <text x={125} y={28} textAnchor="middle" style={{ font: `${hover !== null ? 700 : 400} 9px JetBrains Mono, monospace`, fill: hover !== null ? Y : MUTED }}>
          {hover !== null ? tm.hover(hover, ab.countIn(hover) > 0) : inBlock ? tm.blockOf(l, nLayer) : finalOn ? tm.afterLast(opInfo(step.kind, arch.id).title) : tm.beforeFirst}
        </text>

        <g opacity={inBlock ? 1 : 0.55}>
          {/* residual stream */}
          <line x1={14} y1={36} x2={14} y2={230} stroke={B} strokeWidth={4} strokeLinecap="round" />

          {/* attention half */}
          <path d="M14 56 H 24" stroke={LINE} strokeWidth={1.2} />
          {node(24, 46, 50, 20, llama ? V : R, normLabel, ['ln1'])}
          {arrow(74, 56, 80, 56)}
          {node(80, 46, 36, 20, R, 'QKV', ['qkv'])}
          {mid ? <>
            {arrow(116, 56, 122, 56)}
            {node(122, 46, 34, 20, V, mid, ['rope'])}
            {arrow(156, 56, hx - 2, 56)}
          </> : arrow(116, 56, hx - 2, 56)}
          <g className="node" onClick={() => go(l, 'scores')}>
            <title>{title(l, 'scores')}</title>
            <rect x={hx - 2} y={hy - 4} width={hw + 4} height={rows * (sq + gap) + 18} rx={4} fill="none" stroke={R} strokeDasharray="3 2" opacity={headsOn || isDone(l, 'scores') ? 1 : 0.45} />
            {Array.from({ length: H }, (_, h) => {
              const c = group > 1 ? KV_COLORS[Math.floor(h / group) % KV_COLORS.length] : R
              const off = ab.head(l, h)
              const x = hx + (h % cols) * (sq + gap), y = hy + Math.floor(h / cols) * (sq + gap)
              return <rect key={h} x={x} y={y} width={sq} height={sq} rx={1.5} fill={off ? '#2a2f38' : headsOn ? c : DIM} stroke={off ? MUTED : c} strokeWidth={1} />
            })}
            <text x={hx + hw / 2} y={hy + rows * (sq + gap) + 10} textAnchor="middle" style={{ font: `${headsOn ? 800 : 600} 9px Figtree, sans-serif`, fill: headsOn ? R : TXT }}>
              {tm.heads(H)}{group > 1 ? ` · ${KV} K/V` : ''}
            </text>
          </g>
          {arrow(hx + hw / 2, hy + rows * (sq + gap) + 14, hx + hw / 2, 70)}
          {/* Softmax gets its own box (tinted, thicker frame), as on the Network page */}
          {node(hx, 70, hw, 20, R, 'Softmax', ['softmax'], false, true)}
          {arrow(hx + hw / 2, 90, hx + hw / 2, 98)}
          {node(hx, 98, hw, 20, R, 'Out proj', ['attn_proj'], ab.attn(l))}
          <path d={`M${hx} 108 H 22`} stroke={LINE} strokeWidth={1.2} fill="none" markerEnd="url(#mah)" />
          {plus(108, 'resid1')}

          {/* MLP half */}
          <path d="M14 148 H 24" stroke={LINE} strokeWidth={1.2} />
          {node(24, 138, 50, 20, llama ? V : Y, normLabel, ['ln2'])}
          {arrow(74, 148, 80, 148)}
          {llama ? <>
            {node(80, 138, 54, 20, Y, 'gate · up', ['gate_up'])}
            {arrow(134, 148, 140, 148)}
            {node(140, 138, 52, 20, V, 'SwiGLU', ['swiglu'])}
          </> : <>
            {node(80, 138, 54, 20, Y, 'MLP up', ['mlp_fc'])}
            {arrow(134, 148, 140, 148)}
            {node(140, 138, 52, 20, Y, 'GELU', ['gelu'])}
          </>}
          {arrow(166, 158, 166, 180)}
          {node(128, 180, 76, 20, Y, 'MLP down', ['mlp_proj'], ab.mlp(l))}
          <path d="M128 190 H 22" stroke={LINE} strokeWidth={1.2} fill="none" markerEnd="url(#mah)" />
          {plus(190, 'resid2')}
        </g>
        <text x={24} y={226} style={{ font: '9px Figtree, sans-serif', fill: MUTED }}>{tm.legend}</text>
      </svg>
    </div>
  )
}
