// Filter view ② Focus: the ops of the block being computed, one cloth each. The current op is the big cloth at
// the bottom; the ops already done in this block stay above it, faint, like paper filters stacked in the dripper.
// The final ops (logits, probabilities, sampling) have one value per vocabulary entry: they are drawn as bars of
// the top candidates instead of a cloth.

import * as THREE from 'three'
import { Scene3D, type Hit } from './scene3d'
import { cloth, cellAt, frame, drop, colSpan } from './filterCloth'
import type { Candidate, Grid } from '../../engine/filter3d'
import { fmt } from '../Heatmap'
import { tr } from '../i18n'

export interface FocusSheet {
  title: string
  grid: Grid | null
  /** what the columns are: dimensions, or keys (attention) */
  colKind: 'dim' | 'key'
}

export interface FocusData {
  /** oldest first; the last one is the current op */
  sheets: FocusSheet[]
  labels: string[]
  /** final ops: the top candidates (probabilities, or raw logits) */
  bars: { cands: Candidate[]; labels: string[]; isProb: boolean; chosen: number | null } | null
  animate: boolean
  selected: { row: number; col: number } | null
}

const W = 10
const D = 5
const AMP = 1.3
const AMP_OLD = 0.55
const GAP = 2.2

export class FilterFocusScene extends Scene3D {
  private data: FocusData | null = null
  private framedOnce = false
  private lastCount = 0
  private lastTitle = ''

  constructor(host: HTMLElement, onPick: (hit: Hit | null) => void) {
    super(host, onPick)
    this.labelSlant = 35
  }

  update(d: FocusData) {
    this.data = d
    this.clear()
    const n = d.sheets.length
    const last = n - 1
    d.sheets.forEach((s, i) => {
      const isCur = i === last
      const y = (last - i) * GAP
      const grp = new THREE.Group()
      grp.position.y = y
      this.content.add(grp)
      if (s.grid && !(isCur && d.bars)) {
        const m = cloth(s.grid, { width: W, depth: D, amp: isCur ? AMP : AMP_OLD, range: s.grid.range, opacity: isCur ? 1 : 0.14 + 0.06 * (i - (last - 3)), markLast: isCur, dim: isCur ? 0 : 0.35 })
        grp.add(m)
        if (isCur) {
          const g = s.grid
          this.pickable(m, (_id, at) => { const c = cellAt(m, at.point, g, W, D); return { pos: g.firstRow + c.row, sheet: i, col: c.col } })
          if (d.animate && this.lastTitle !== s.title && this.lastCount > 0) this.animate(350, t => { grp.position.y = GAP * (1 - t) })
        }
      }
      grp.add(frame(W, D, isCur ? 0xffbf3c : 0x3a4866, isCur ? 1 : 0.6))
      this.label(isCur ? `▶ ${s.title}` : s.title, 'kv3d-sheet' + (isCur ? ' on big' : ''), new THREE.Vector3(W / 2 + 1.0, y + 0.2, 0))
    })

    const cur = d.sheets[last]
    if (d.bars) this.drawBars(d.bars)
    else if (cur?.grid) {
      const g = cur.grid
      for (let r = 0; r < g.rows; r++) {
        const x = -W / 2 + (r + 0.5) * (W / g.rows)
        this.tokenLabel(d.labels[g.firstRow + r] ?? '', r === g.rows - 1 ? 'new' : '', new THREE.Vector3(x, -0.1, D / 2 + 0.3), r === g.rows - 1)
      }
      this.label(cur.colKind === 'key' ? tr().filter.keysAxis : tr().filter.dimsAxis, 'kv3d-axis', new THREE.Vector3(W / 2 + 0.4, 0, D / 2 - 0.4))
      if (g.firstRow > 0) this.label(tr().filter.earlier(g.firstRow), 'kv3d-sheet off', new THREE.Vector3(-W / 2 - 0.3, 0, D / 2))
      const sel = d.selected
      if (sel) {
        const r = sel.row - g.firstRow
        if (r >= 0 && r < g.rows) {
          const v = g.data[r * g.cols + sel.col]
          const x = -W / 2 + (r + 0.5) * (W / g.rows), z = -D / 2 + (g.cols > 1 ? (sel.col / (g.cols - 1)) * D : 0)
          const top = Math.max(-1, Math.min(1, v / g.range)) * AMP
          const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.8, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }))
          pin.position.set(x, top + 0.9, z)
          this.content.add(pin)
          this.label(`“${d.labels[sel.row] ?? ''}” ${this.colText(cur, sel.col)} = ${fmt(v)}`, 'kv3d-pin', new THREE.Vector3(x, top + 2, z))
        }
      }
    }
    if (!this.framedOnce || this.lastCount === 0) this.frame()
    this.framedOnce = true
    this.lastCount = n
    this.lastTitle = cur?.title ?? ''
    this.dirty = true
  }

  private colText(s: FocusSheet, col: number): string {
    const g = s.grid!
    const [c0, c1] = colSpan(g, col)
    const tf = tr().filter
    if (s.colKind === 'key') return g.cols === g.colsFull ? tf.keyArrow(this.data?.labels[col] ?? '') : tf.keys(c0, c1)
    return c0 === c1 ? tf.dim(c0) : tf.dims(c0, c1)
  }

  /** Top candidates as bars (height = probability or logit), the chosen one as a drop above its bar. */
  private drawBars(b: NonNullable<FocusData['bars']>) {
    const n = b.cands.length
    if (!n) return
    const vals = b.cands.map(c => c.p)
    const max = Math.max(...vals.map(Math.abs), 1e-9)
    const min = b.isProb ? 0 : Math.min(...vals)
    const H = 4
    const bw = W / n
    const m = this.boxes(n, (i, pos, size, c) => {
      const h = b.isProb ? (vals[i] / max) * H : ((vals[i] - min) / (max - min || 1)) * H * 0.9 + 0.1 * H
      pos.set(-W / 2 + (i + 0.5) * bw, h / 2, 0)
      size.set(bw * 0.7, Math.max(0.02, h), 0.7)
      c.set(b.chosen === b.cands[i].id || (b.chosen === null && i === 0) ? '#ffbf3c' : '#ff6a5c')
    })
    this.pickable(m, id => ({ pos: id, col: -1 }))
    b.cands.forEach((c, i) => {
      const x = -W / 2 + (i + 0.5) * bw
      this.tokenLabel(b.labels[i] ?? '', b.chosen === c.id ? 'new' : '', new THREE.Vector3(x + 0.2, -0.1, 0.6), i < 5 || b.chosen === c.id)
    })
    const ci = b.cands.findIndex(c => c.id === b.chosen)
    if (ci >= 0) {
      const h = b.isProb ? (vals[ci] / max) * H : H
      const dr = drop(0.3, 0xffc15e)
      dr.position.set(-W / 2 + (ci + 0.5) * bw, h + 0.6, 0)
      this.content.add(dr)
    }
  }

  private frame() {
    const n = this.data?.sheets.length ?? 1
    const top = (n - 1) * GAP
    // as close as the width allows (the big cloth fills most of the canvas); further back as earlier ops stack up
    const k = Math.max(0.5, Math.min(1.6, this.fitDistance(7.8, 1) / 22.9))
    const target = new THREE.Vector3(1.2, top * 0.3, 0)
    this.look(target.clone().add(new THREE.Vector3(10.8, 9 + top * 0.25, 18).multiplyScalar(k)), target)
  }

  protected resized() { if (this.framedOnce) this.frame() }

  view(v: 'front' | 'side' | 'top') {
    const n = this.data?.sheets.length ?? 1
    const top = (n - 1) * GAP
    if (v === 'front') this.frame()
    else if (v === 'side') this.look(new THREE.Vector3(0, top / 2 + 1, 18), new THREE.Vector3(0, top / 2, 0))
    else this.look(new THREE.Vector3(0, 16, 1.5), new THREE.Vector3(0, 0, 0))
  }

  protected tipText(hit: Hit): string {
    const d = this.data
    if (!d) return ''
    if (d.bars && hit.col === -1) {
      const c = d.bars.cands[hit.pos]
      return c ? `“${d.bars.labels[hit.pos]}” · ${d.bars.isProb ? `${(c.p * 100).toFixed(2)}%` : `logit ${fmt(c.p)}`}` : ''
    }
    if (hit.sheet === undefined || hit.col === undefined) return ''
    const s = d.sheets[hit.sheet]
    const g = s.grid
    if (!g) return ''
    const v = g.data[(hit.pos - g.firstRow) * g.cols + hit.col]
    return `${s.title}\n“${d.labels[hit.pos] ?? ''}” ${this.colText(s, hit.col)}\n${tr().filter.valueLine(fmt(v))}`
  }
}
