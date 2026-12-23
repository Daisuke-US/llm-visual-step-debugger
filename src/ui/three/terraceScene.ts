// "Attention terrace": a floor of lanes, one per head (plus an optional average lane), with one pillar per
// cached position whose height is the head's attention weight on it. Along the front runs the KV rail: a
// K tile (blue) and a V tile (green) per cached token, with the token labels. The query token's column is
// marked in yellow.

import { tr } from '../i18n'
import * as THREE from 'three'
import { Scene3D, COLORS, attnColor, sameArray, type Hit } from './scene3d'

export interface TerraceData {
  labels: string[]
  promptLen: number
  query: number
  /** attention rows of every head over positions 0..query */
  rows: Float32Array[]
  /** mean over the heads that are switched on */
  avg: Float32Array
  offHeads: number[]
  /** selected lane: a head, or -1 for the average lane */
  selHead: number
  selPos: number | null
  stale: boolean
  showAvg: boolean
  showRail: boolean
  animate: boolean
}

const DX = 1.0
const DZ = 1.25
const PILLAR = 0.62
const HMAX = 6 // height of a pillar with weight 1

export class TerraceScene extends Scene3D {
  private data: TerraceData | null = null
  private framed = -1

  /** z of lane k (0 = front lane) */
  private laneZ(k: number) { return -k * DZ }

  update(d: TerraceData) {
    const p = this.data
    if (p && p.query === d.query && p.selHead === d.selHead && p.selPos === d.selPos && p.stale === d.stale && p.showAvg === d.showAvg &&
      p.showRail === d.showRail && p.offHeads.join() === d.offHeads.join() && p.labels.length === d.labels.length && sameArray(p.avg, d.avg)) return
    const grow = d.animate && (!p || p.query !== d.query || !sameArray(p.avg, d.avg))
    this.data = d
    this.clear()
    const n = d.query + 1
    const H = d.rows.length
    // lanes from the front: [avg], H0, H1, …
    const lanes: number[] = (d.showAvg ? [-1] : []).concat(Array.from({ length: H }, (_, h) => h))
    const row = (lane: number) => (lane < 0 ? d.avg : d.rows[lane])
    let max = 0
    for (const r of d.rows) for (let j = 0; j < n; j++) max = Math.max(max, r[j])
    const xEnd = (n - 1) * DX
    const zBack = this.laneZ(lanes.length - 1)
    const railZ = 1.7

    // floor and lane lines
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(n * DX + 6, lanes.length * DZ + 6), new THREE.MeshBasicMaterial({ color: COLORS.floor }))
    floor.rotation.x = -Math.PI / 2
    floor.position.set(xEnd / 2, -0.01, (zBack + railZ) / 2)
    this.content.add(floor)
    const lines: number[] = []
    for (let k = 0; k <= lanes.length; k++) { const z = this.laneZ(k) + DZ / 2; lines.push(-DX, 0, z, xEnd + DX, 0, z) }
    const step = n > 200 ? 10 : 1
    for (let j = 0; j <= n; j += step) { const x = j * DX - DX / 2; lines.push(x, 0, DZ / 2, x, 0, zBack - DZ / 2) }
    const lg = new THREE.BufferGeometry()
    lg.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3))
    this.content.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: COLORS.grid })))

    // query column on the floor
    const qcol = new THREE.Mesh(new THREE.PlaneGeometry(DX * 0.9, lanes.length * DZ), new THREE.MeshBasicMaterial({ color: COLORS.Q, transparent: true, opacity: d.stale ? 0.1 : 0.2 }))
    qcol.rotation.x = -Math.PI / 2
    qcol.position.set(xEnd, 0.005, zBack / 2)
    this.content.add(qcol)

    // pillars
    const count = lanes.length * n
    const heights = new Float32Array(count)
    const color = new THREE.Color()
    const pillars = this.boxes(count, (i, pos, size, c) => {
      const k = Math.floor(i / n), j = i % n, lane = lanes[k]
      const w = row(lane)[j]
      const h = 0.03 + w * HMAX
      heights[i] = h
      pos.set(j * DX, h / 2, this.laneZ(k))
      size.set(PILLAR, h, PILLAR * 0.9)
      if (lane >= 0 && d.offHeads.includes(lane)) c.copy(COLORS.off)
      else if (lane < 0) c.copy(attnColor(w, max, color)).lerp(COLORS.Q, 0.25)
      else attnColor(w, max, c)
    })
    this.pickable(pillars, id => ({ pos: id % n, head: lanes[Math.floor(id / n)] }))
    if (grow) {
      const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), pos = new THREE.Vector3(), size = new THREE.Vector3()
      this.animate(500, t => {
        for (let i = 0; i < count; i++) {
          const k = Math.floor(i / n), j = i % n, h = Math.max(0.01, heights[i] * t)
          pillars.setMatrixAt(i, m4.compose(pos.set(j * DX, h / 2, this.laneZ(k)), q, size.set(PILLAR, h, PILLAR * 0.9)))
        }
        pillars.instanceMatrix.needsUpdate = true
      })
    }

    // KV rail
    if (d.showRail) {
      const k = this.boxes(n, (j, pos, size, c) => { pos.set(j * DX - 0.17, 0.3, railZ); size.set(0.3, 0.6, 0.7); c.copy(j === d.query ? COLORS.Q : COLORS.K) })
      const v = this.boxes(n, (j, pos, size, c) => { pos.set(j * DX + 0.17, 0.3, railZ); size.set(0.3, 0.6, 0.7); c.copy(j === d.query ? COLORS.Q : COLORS.V).multiplyScalar(j === d.query ? 0.85 : 1) })
      this.pickable(k, id => ({ pos: id }))
      this.pickable(v, id => ({ pos: id }))
      this.label('K V', 'kv3d-lane', new THREE.Vector3(-1.3, 0.2, railZ))
    }
    this.label('Q', 'kv3d-q', new THREE.Vector3(xEnd, 1.3, railZ))

    // selected lane outline and selected pillar
    const selK = lanes.indexOf(d.selHead)
    if (selK >= 0) {
      const z = this.laneZ(selK)
      const pts = [new THREE.Vector3(-0.55, 0.01, z - DZ * 0.45), new THREE.Vector3(xEnd + 0.55, 0.01, z - DZ * 0.45), new THREE.Vector3(xEnd + 0.55, 0.01, z + DZ * 0.45), new THREE.Vector3(-0.55, 0.01, z + DZ * 0.45)]
      this.content.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: COLORS.attnHigh })))
      if (d.selPos !== null && d.selPos < n) {
        const h = 0.03 + row(d.selHead)[d.selPos] * HMAX
        const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(PILLAR + 0.14, h + 0.14, PILLAR + 0.1)), new THREE.LineBasicMaterial({ color: 0xffffff }))
        e.position.set(d.selPos * DX, h / 2, z)
        this.content.add(e)
      }
    }

    // lane names
    lanes.forEach((lane, k) => this.label(lane < 0 ? tr().kv.avgLaneLabel : `H${lane}`, 'kv3d-lane' + (lane === d.selHead ? ' on' : '') + (lane >= 0 && d.offHeads.includes(lane) ? ' off' : ''), new THREE.Vector3(-1.3, 0.05, this.laneZ(k))))

    // token labels along the front of the rail; the query, the selected token and the 3 most-read go first
    const sel = row(d.selHead)
    const strong = new Set(Array.from({ length: d.query }, (_, j) => j).sort((a, b) => sel[b] - sel[a]).slice(0, 3))
    for (let j = 0; j < n; j++) {
      const cls = (j === d.query ? 'new' : '') + (j === d.selPos ? ' sel' : '') + (strong.has(j) ? ' hot' : '') + (j >= d.promptLen ? ' gen' : '')
      this.tokenLabel(d.labels[j] ?? '', cls, new THREE.Vector3(j * DX + 0.25, 0, railZ + 0.55), j === d.query || j === d.selPos || strong.has(j))
    }

    if (this.framed !== n) { this.frame(); this.framed = n }
    this.dirty = true
  }

  /** Camera in front of the newest tokens, looking back over the lanes. */
  frame() {
    const d = this.data
    if (!d) return
    const n = d.query + 1
    const lanes = d.rows.length + (d.showAvg ? 1 : 0)
    const span = Math.min(n, 36)
    const cx = (n - span / 2) * DX
    const cz = -(lanes - 1) * DZ / 2 + 0.6
    const dist = 11 + span * 0.6 + lanes * 0.5
    this.look(new THREE.Vector3(cx + span * 0.12, dist * 0.62, cz + dist * 0.95), new THREE.Vector3(cx - 0.6, 0.6, cz + 1.4))
  }

  view(v: 'front' | 'side' | 'top') {
    const d = this.data
    if (!d) return
    if (v === 'front') { this.frame(); return }
    const n = d.query + 1
    const lanes = d.rows.length + (d.showAvg ? 1 : 0)
    const span = Math.min(n, 36)
    const cx = (n - span / 2) * DX, cz = -(lanes - 1) * DZ / 2
    const dist = 12 + span * 0.7 + lanes * 0.3
    if (v === 'side') this.look(new THREE.Vector3(cx + 1, 2.4, cz + dist * 1.05), new THREE.Vector3(cx + 1, 1.8, cz))
    else this.look(new THREE.Vector3(cx, dist * 1.4, cz + 0.6), new THREE.Vector3(cx, 0, cz))
  }

  protected tipText(hit: Hit): string {
    const d = this.data!
    const tk = tr().kv
    const tok = `“${d.labels[hit.pos] ?? ''}” (pos ${hit.pos})`
    if (hit.head === undefined) return `${tok}${hit.pos === d.query ? tk.tipQuery : hit.pos >= d.promptLen ? tk.tipGenerated : tk.tipPrompt}`
    const w = hit.head < 0 ? d.avg[hit.pos] : d.rows[hit.head][hit.pos]
    return `${hit.head < 0 ? tk.avgLaneLabel : 'H' + hit.head} · ${tok} · ${(w * 100).toFixed(w < 0.001 ? 3 : 1)}%`
  }
}
