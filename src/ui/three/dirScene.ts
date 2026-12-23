// 3D view of the Direction tab: one point per sentence at one block boundary. The horizontal axis is the direction
// mean(A) − mean(B) itself (0 = the midpoint between the groups), the other two are the main directions of what is
// left. The arrow goes from group B's centre to group A's. A sentence tested on its own is a white point.

import * as THREE from 'three'
import { StudyScene } from './studyScenes'
import type { Hit } from './scene3d'

export interface DirData {
  /** a new key frames the camera again (a new run); a new boundary keeps the user's camera */
  key: string
  /** points of group A, then group B: [along the direction, PC1, PC2 of the rest] */
  xyz: [number, number, number][]
  nA: number
  /** where the group centres sit along the direction (± half the gap) */
  half: number
  nameA: string
  nameB: string
  /** the new sentence's point, if one was tested */
  test: [number, number, number] | null
  testLabel: string
  axis: string
  midLabel: string
  sel: number | null
  tip: (i: number) => string
}

const BLUE = '#4c8dff', RED = '#ff5a4f', YEL = 0xffbf3c
const SPAN = 5, STRETCH = 4

/** Hit: pos = sentence index (A then B), −1 = the tested sentence. */
export class DirScene extends StudyScene {
  private data: DirData | null = null
  private fit: THREE.Vector3[] = []

  protected fitPoints() { return this.fit }

  update(d: DirData) {
    this.data = d
    this.clear()
    const all = d.test ? [...d.xyz, d.test] : d.xyz
    const m = [d.half, 0, 0]
    for (const p of all) for (let a = 0; a < 3; a++) m[a] = Math.max(m[a], Math.abs(p[a]))
    // the direction fills ±SPAN; the other two axes fill it too, but are not stretched more than STRETCH times the first
    const kx = m[0] > 0 ? SPAN / m[0] : 1
    const k = [kx, ...m.slice(1).map(v => (v > 0 ? Math.min(SPAN / v, kx * STRETCH) : kx))]
    const at = (p: [number, number, number]) => new THREE.Vector3(p[0] * k[0], p[2] * k[2], -p[1] * k[1])
    const ext = [0, 1, 2].map(a => Math.max(m[a] * k[a], 0.8) * 1.12)
    const [ax, ay, az] = [ext[0], ext[2], ext[1]]
    // axes, floor grid and the midpoint plane (where a sentence switches sides)
    this.lines([-ax, 0, 0, ax, 0, 0, 0, -ay, 0, 0, ay, 0, 0, 0, az, 0, 0, -az], 0x3a4660)
    this.label(d.axis, 'kv3d-axis', new THREE.Vector3(ax + 0.4, 0, 0))
    this.label('PC1', 'kv3d-axis', new THREE.Vector3(0, 0, -az - 0.4))
    this.label('PC2', 'kv3d-axis', new THREE.Vector3(0, ay + 0.4, 0))
    const grid = new THREE.GridHelper(2 * Math.max(ax, az), 10, 0x22304c, 0x1a2438)
    grid.position.y = -ay
    this.content.add(grid)
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(2 * az, 2 * ay), new THREE.MeshBasicMaterial({ color: 0x8a93a6, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false }))
    plane.rotation.y = Math.PI / 2
    this.content.add(plane)
    this.label(d.midLabel, 'kv3d-lane', new THREE.Vector3(0, ay + 0.1, az))
    // group centres (their average point) and the arrow from B to A
    const centre = (from: number, to: number) => {
      const c: [number, number, number] = [0, 0, 0]
      for (let i = from; i < to; i++) for (let a = 0; a < 3; a++) c[a] += d.xyz[i][a] / Math.max(1, to - from)
      return c
    }
    const cA = at(centre(0, d.nA)), cB = at(centre(d.nA, d.xyz.length))
    const dirV = cA.clone().sub(cB)
    const len = dirV.length()
    if (len > 1e-6) {
      const head = Math.min(0.7, len * 0.3)
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, len - head, 10), new THREE.MeshLambertMaterial({ color: YEL, emissive: 0x3a2a00 }))
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dirV.clone().normalize())
      shaft.quaternion.copy(q)
      shaft.position.copy(cB.clone().add(dirV.clone().multiplyScalar((len - head) / 2 / len)))
      this.content.add(shaft)
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.22, head, 14), new THREE.MeshLambertMaterial({ color: YEL, emissive: 0x3a2a00 }))
      cone.quaternion.copy(q)
      cone.position.copy(cA.clone().sub(dirV.clone().multiplyScalar(head / 2 / len)))
      this.content.add(cone)
    }
    this.label(`A · ${d.nameA}`, 'kv3d-out', cA.clone().add(new THREE.Vector3(0, 0.45, 0))).element.style.color = BLUE
    this.label(`B · ${d.nameB}`, 'kv3d-out', cB.clone().add(new THREE.Vector3(0, 0.45, 0))).element.style.color = RED
    // the sentences, and the tested one
    const n = d.xyz.length + (d.test ? 1 : 0)
    const dots = this.boxes(n, (i, pos, size, c) => {
      const test = i === d.xyz.length
      pos.copy(at(test ? d.test! : d.xyz[i]))
      const r = test ? 0.42 : 0.3
      size.set(r, r, r)
      c.set(test || i === d.sel ? '#ffffff' : i < d.nA ? BLUE : RED)
    })
    this.pickable(dots, j => ({ pos: j === d.xyz.length ? -1 : j }))
    if (d.test) this.label(d.testLabel, 'kv3d-out', at(d.test).add(new THREE.Vector3(0, 0.5, 0))).element.style.color = '#ffffff'
    this.fit = all.map(p => at(p))
    // room for the axis name at the right end
    this.fit.push(new THREE.Vector3(ax + 1.8, 0, 0), new THREE.Vector3(-ax, 0, 0))
    for (const q of [...this.fit, cA, cB]) this.fit.push(q.clone().add(new THREE.Vector3(0, 0.9, 0)), q.clone().add(new THREE.Vector3(0, -0.4, 0)))
    this.frameOnce(d.key, new THREE.Vector3(0.35, 0.45, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.pos) : '' }
}
