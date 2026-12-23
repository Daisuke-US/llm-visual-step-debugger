// "KV spiral": the cache winds upward around a vertical axis, one step per token (newest on top); each step is
// a K cube (blue) over a V cube (green). The query sits on the axis above the newest token and links to every
// key (width and brightness = attention weight). The values read most strongly flow down into the output
// vector, the head's attention-weighted sum of V, shown as bars on a plate.

import { tr } from '../i18n'
import * as THREE from 'three'
import { Scene3D, COLORS, sameArray, type Hit } from './scene3d'

export interface SpiralData {
  labels: string[]
  promptLen: number
  query: number
  /** weights over positions 0..query (one head or the average) */
  weights: Float32Array
  /** the head's output Σ w·V (headDim values); null for the average */
  out: Float32Array | null
  headName: string
  stale: boolean
  /** the head is switched off: its links are grey */
  unused: boolean
  selPos: number | null
  showFlow: boolean
  hideBelow: number
  animate: boolean
}

/** radius of the spiral: wide, so that the canvas's width is used and neighbouring steps are far apart */
const R = 9.5
const STEP = (2 * Math.PI) / 18
const RISE = 0.5
const CUBE = 0.56
const MAX_TUBES = 200
const FLOWS = 6

export function spiralPlace(j: number) {
  const a = -Math.PI / 2 + j * STEP
  return new THREE.Vector3(R * Math.cos(a), j * RISE, -R * Math.sin(a))
}

export class SpiralScene extends Scene3D {
  private data: SpiralData | null = null
  private framed = -1
  /** the user moved the camera since the last framing: a resize then leaves it where it is */
  private moved = false

  constructor(host: HTMLElement, onPick: (hit: Hit | null) => void) {
    super(host, onPick)
    this.labelSlant = 0
    this.controls.addEventListener('start', () => { this.moved = true })
  }

  protected resized() {
    if (this.data && !this.moved) this.frame()
  }

  update(d: SpiralData) {
    const p = this.data
    if (p && p.query === d.query && p.selPos === d.selPos && p.stale === d.stale && p.unused === d.unused && p.showFlow === d.showFlow &&
      p.hideBelow === d.hideBelow && p.headName === d.headName && p.labels.length === d.labels.length && sameArray(p.weights, d.weights)) return
    const grow = d.animate && (!p || p.query !== d.query || !sameArray(p.weights, d.weights))
    this.data = d
    this.clear()
    const n = d.query + 1
    const top = d.query * RISE
    const qPos = new THREE.Vector3(0, top + 1.8, 0)
    const outY = top - 4.2
    let max = 0
    for (let j = 0; j < d.query; j++) max = Math.max(max, d.weights[j])

    // axis and helix guide
    const axis = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -0.6, 0), new THREE.Vector3(0, top + 2.6, 0)])
    const axisLine = new THREE.Line(axis, new THREE.LineDashedMaterial({ color: COLORS.grid, dashSize: 0.25, gapSize: 0.25 }))
    axisLine.computeLineDistances()
    this.content.add(axisLine)
    const guide: THREE.Vector3[] = []
    for (let k = 0; k <= d.query * 6; k++) guide.push(spiralPlace(k / 6).add(new THREE.Vector3(0, -0.36, 0)))
    if (guide.length > 1) this.content.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(guide), new THREE.LineBasicMaterial({ color: COLORS.grid })))

    // K and V cubes
    const kMesh = this.boxes(n, (j, pos, size, c) => { pos.copy(spiralPlace(j)).y += CUBE / 2 + 0.04; size.set(CUBE, CUBE, CUBE); c.copy(j === d.query ? COLORS.Q : COLORS.K) })
    const vMesh = this.boxes(n, (j, pos, size, c) => { pos.copy(spiralPlace(j)).y -= CUBE / 2 + 0.04; size.set(CUBE, CUBE, CUBE); c.copy(j === d.query ? COLORS.Q : COLORS.V).multiplyScalar(j === d.query ? 0.85 : 1) })
    this.pickable(kMesh, id => ({ pos: id }))
    this.pickable(vMesh, id => ({ pos: id }))
    if (d.selPos !== null && d.selPos < n) {
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(CUBE + 0.2, CUBE * 2 + 0.3, CUBE + 0.2)), new THREE.LineBasicMaterial({ color: 0xffffff }))
      e.position.copy(spiralPlace(d.selPos))
      this.content.add(e)
    }

    // the query
    const q = new THREE.Mesh(new THREE.SphereGeometry(0.42, 28, 18), new THREE.MeshLambertMaterial({ color: COLORS.Q, emissive: 0x4a3300 }))
    q.position.copy(qPos)
    this.content.add(q)
    this.label('Q', 'kv3d-qs', qPos)

    // links Q → K
    const linkColor = d.unused ? COLORS.off : COLORS.Q
    const order = Array.from({ length: d.query }, (_, j) => j).filter(j => d.weights[j] >= d.hideBelow).sort((a, b) => d.weights[b] - d.weights[a])
    const mats = Array.from({ length: 8 }, (_, b) => new THREE.MeshBasicMaterial({ color: linkColor, transparent: true, opacity: 0.15 + 0.85 * ((b + 0.5) / 8), depthWrite: false }))
    const tubes: THREE.TubeGeometry[] = []
    for (const j of order.slice(0, MAX_TUBES)) {
      const wr = max > 0 ? d.weights[j] / max : 0
      const end = spiralPlace(j); end.y += CUBE / 2 + 0.04
      const geo = new THREE.TubeGeometry(new THREE.LineCurve3(qPos, end), 16, 0.01 + 0.08 * wr, 6, false)
      this.content.add(new THREE.Mesh(geo, mats[Math.min(7, Math.floor(Math.sqrt(wr) * 8))]))
      tubes.push(geo)
    }
    const rest = order.slice(MAX_TUBES)
    if (rest.length) {
      const pts: THREE.Vector3[] = []
      for (const j of rest) { const e = spiralPlace(j); e.y += CUBE / 2; pts.push(qPos, e) }
      this.content.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: linkColor, transparent: true, opacity: 0.15 })))
    }

    // output plate: Σ w·V of the head, and the values that flow into it
    if (d.out) {
      const hd = d.out.length
      const W = 6.4
      const plate = new THREE.Mesh(new THREE.BoxGeometry(W + 0.4, 0.08, 1.0), new THREE.MeshLambertMaterial({ color: 0x1b2436 }))
      plate.position.set(0, outY, 0)
      this.content.add(plate)
      let om = 0
      for (let t = 0; t < hd; t++) om = Math.max(om, Math.abs(d.out[t]))
      this.boxes(hd, (t, pos, size, c) => {
        const v = om > 0 ? d.out![t] / om : 0
        const h = Math.max(0.02, Math.abs(v) * 1.3)
        pos.set(-W / 2 + (t + 0.5) * (W / hd), outY + 0.04 + (v >= 0 ? h / 2 : -h / 2), 0)
        size.set((W / hd) * 0.7, h, 0.3)
        c.copy(COLORS.out).lerp(new THREE.Color(v >= 0 ? '#ff5a4f' : '#ff9a8f'), 0.6)
      })
      this.label(tr().kv.outLabel(d.headName, hd), 'kv3d-out', new THREE.Vector3(0, outY - 1.0, 0))
      if (d.showFlow) {
        const flowMat = new THREE.LineDashedMaterial({ color: COLORS.V, dashSize: 0.18, gapSize: 0.12, transparent: true, opacity: 0.85 })
        for (const j of order.slice(0, FLOWS)) {
          const from = spiralPlace(j); from.y -= CUBE / 2
          const mid = from.clone().multiplyScalar(0.35); mid.y = Math.min(from.y, outY) - 0.8
          const curve = new THREE.QuadraticBezierCurve3(from, mid, new THREE.Vector3(0, outY, 0))
          const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(32)), flowMat)
          line.computeLineDistances()
          this.content.add(line)
        }
      }
    }

    // token labels, outside the spiral; horizontal, so they collide only when they share a line
    const strong = new Set(order.slice(0, 3))
    for (let j = 0; j < n; j++) {
      const p = spiralPlace(j)
      const out = new THREE.Vector3(p.x, 0, p.z).normalize().multiplyScalar(0.75)
      const at = p.clone().add(out)
      const cls = 'flat ' + (p.x >= 0 ? 'r' : 'l') + (j === d.query ? ' new' : '') + (j === d.selPos ? ' sel' : '') + (strong.has(j) ? ' hot' : '') + (j >= d.promptLen ? ' gen' : '')
      this.tokenLabel(d.labels[j] ?? '', cls, at, j === d.query || j === d.selPos || strong.has(j))
    }

    if (grow && tubes.length) this.animate(450, t => { for (const g of tubes) g.setDrawRange(0, Math.floor((g.index?.count ?? 0) * t / 3) * 3) })
    if (this.framed !== n) { this.frame(); this.framed = n }
    this.dirty = true
  }

  /** Camera slightly above the newest turn of the spiral, as close as lets the spiral and its labels fill the width. */
  frame() {
    const d = this.data
    if (!d) return
    const top = d.query * RISE
    const turns = Math.min(d.query / 18, 1.6)
    const target = new THREE.Vector3(0, top - 2.2 - turns * 0.6, 0)
    const dist = Math.max(24, this.fitDistance(R + 2.6, 0.92))
    const dir = new THREE.Vector3(0, 0.3, 1).normalize()
    this.look(target.clone().addScaledVector(dir, dist), target)
    this.moved = false
  }

  view(v: 'front' | 'side' | 'top') {
    const d = this.data
    if (!d) return
    const top = d.query * RISE
    if (v === 'front') this.frame()
    else if (v === 'side') this.look(new THREE.Vector3(Math.max(30, this.fitDistance(R + 2.6, 0.92)), top - 2, 0), new THREE.Vector3(0, top - 3, 0))
    else this.look(new THREE.Vector3(0.01, top + Math.max(34, (R + 3) / Math.tan((this.camera.fov * Math.PI) / 360)), 0.5), new THREE.Vector3(0, top - 2, 0))
    this.moved = v !== 'front'
  }

  protected tipText(hit: Hit): string {
    const d = this.data!
    const w = d.weights[hit.pos]
    return `“${d.labels[hit.pos] ?? ''}” (pos ${hit.pos})${hit.pos === d.query ? tr().kv.tipQuery : ` · ${(w * 100).toFixed(w < 0.001 ? 3 : 1)}% (${d.headName})`}`
  }
}
