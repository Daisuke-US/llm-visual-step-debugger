// 3D views of the four studies on the Experiment page (attribution, induction, occlusion, trajectories).
// Each scene takes its data from the study's result and rebuilds itself on update; picking goes back to the tab
// through onPick (Hit.pos / Hit.head, as described on each scene).

import * as THREE from 'three'
import { Scene3D, COLORS, type Hit } from './scene3d'

const BLUE = new THREE.Color('#4c8dff')
const RED = new THREE.Color('#ff5a4f')
const DIM = new THREE.Color('#26314a')
const YEL = new THREE.Color('#ffbf3c')
const GREY = new THREE.Color('#5b6577')

/** Blue for positive, red for negative, dim for ~0 (|v| relative to max). */
function signColor(v: number, max: number, out: THREE.Color) {
  const t = max > 0 ? Math.min(1, Math.sqrt(Math.abs(v) / max)) : 0
  return out.copy(DIM).lerp(v >= 0 ? BLUE : RED, t)
}

const STUDY_FOV = 18

/** A floor under the content, and a camera that frames everything from the front-right, slightly above. */
export abstract class StudyScene extends Scene3D {
  protected framedKey = ''

  protected floor(x0: number, x1: number, z0: number, z1: number) {
    const f = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, z1 - z0), new THREE.MeshBasicMaterial({ color: COLORS.floor }))
    f.rotation.x = -Math.PI / 2
    f.position.set((x0 + x1) / 2, -0.02, (z0 + z1) / 2)
    this.content.add(f)
  }

  /** Frame the content once per key (a new result), so the user's camera is kept while they pick things. */
  protected frameOnce(key: string, dir?: THREE.Vector3) {
    if (dir) this.frameDir.copy(dir)
    if (this.framedKey === key) return
    this.framedKey = key
    this.frameAll()
  }

  /** Direction from the content to the camera used by frameAll (Reset view goes back to it). */
  protected frameDir = new THREE.Vector3(0.55, 0.5, 1)

  /** Points that must be in view; by default the corners of the content's bounding box. */
  protected fitPoints(): THREE.Vector3[] {
    const box = new THREE.Box3().setFromObject(this.content)
    if (box.isEmpty()) return []
    const pts: THREE.Vector3[] = []
    for (let i = 0; i < 8; i++) pts.push(new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z))
    return pts
  }

  /**
   * Look along frameDir and fit the fit points to the panel: the camera is moved back until every point is
   * inside the view (width and height, at their real depth), and the target is moved so they are centred.
   */
  frameAll() {
    const pts = this.fitPoints()
    if (!pts.length) return
    // a narrow lens (from further away) keeps near and far parts at about the same size on screen
    if (this.camera.fov !== STUDY_FOV) { this.camera.fov = STUDY_FOV; this.camera.updateProjectionMatrix() }
    const c = new THREE.Vector3()
    for (const q of pts) c.add(q)
    c.multiplyScalar(1 / pts.length)
    const back = this.frameDir.clone().normalize()
    const right = new THREE.Vector3(0, 1, 0).cross(back).normalize()
    const up = back.clone().cross(right).normalize()
    const vfov = (this.camera.fov * Math.PI) / 180
    const tv = Math.tan(vfov / 2) * 0.92, th = Math.tan(vfov / 2) * this.camera.aspect * 0.94
    let target = c.clone(), dist = 1
    for (let pass = 0; pass < 3; pass++) {
      dist = 1
      for (const q of pts) {
        const d = q.clone().sub(target)
        const x = d.dot(right), y = d.dot(up), z = d.dot(back)
        dist = Math.max(dist, z + Math.abs(x) / th, z + Math.abs(y) / tv)
      }
      // centre the projected extents
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
      for (const q of pts) {
        const d = q.clone().sub(target)
        const k = dist / (dist - d.dot(back))
        const x = d.dot(right) * k, y = d.dot(up) * k
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y)
      }
      target = target.add(right.clone().multiplyScalar((x0 + x1) / 2)).add(up.clone().multiplyScalar((y0 + y1) / 2))
    }
    dist = 1
    for (const q of pts) {
      const d = q.clone().sub(target)
      dist = Math.max(dist, d.dot(back) + Math.abs(d.dot(right)) / th, d.dot(back) + Math.abs(d.dot(up)) / tv)
    }
    this.look(target.clone().add(back.multiplyScalar(dist)), target)
  }

  protected lines(pts: number[], color: number | THREE.Color, opacity = 1) {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
    const m = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }))
    this.content.add(m)
    return m
  }
}

// ---------- 1. Attribution: a tower of blocks, each a row of head tiles and an MLP tile ----------

export interface AttribData {
  key: string
  /** [block][head] shares, and [block] MLP shares */
  heads: number[][]
  mlp: number[]
  /** optional [block] whole-attention values, drawn between the heads and the MLP (head index −2) */
  attn?: number[]
  sel: { layer: number; head: number } | null
  tip: (layer: number, head: number) => string
}

const TX = 1.0, TGAP = 0.12, LY = 1.1, HAMP = 2.4

/**
 * How far each block is shifted right of the one below (a staircase from bottom-left to top-right), so a
 * wide panel is used across its width and the bars of a block hide less of the block above.
 */
function stairStep(L: number, width: number, aspect: number) {
  const { n, G } = stairGroups(L, aspect)
  if (n < 2) return 0
  const want = ((aspect * n * LY * 0.85 - (G - 1) * GROUP_GAP) / G - width) / (n - 1)
  return Math.min(Math.max(want, 0.35), Math.max(2.5, width / n))
}

/** On a wide panel, more than 12 blocks are split into staircases of 10, side by side (B0–9, B10–19, …), so a deep model is not one thin band. */
function stairGroups(L: number, aspect: number) {
  // a narrow (phone) panel keeps one staircase: side by side they would be too small
  const n = L > 12 && aspect >= 1.3 ? 10 : Math.max(L, 1)
  return { n, G: Math.ceil(L / n) }
}
const GROUP_GAP = 3

/** Hit: pos = block, head = head (−1 = MLP, −2 = whole attention). Also the head tower of the knockout tab. */
export class AttribScene extends StudyScene {
  private data: AttribData | null = null
  private step = 0
  private fit: THREE.Vector3[] = []

  protected fitPoints() { return this.fit }

  protected resized() {
    // a new panel shape changes the staircase: rebuild it, keeping the camera unless the shape changed a lot
    const d = this.data
    if (!d) return
    const L = d.heads.length, H = d.heads[0]?.length ?? 0
    const next = stairStep(L, (H + 1.6 + (d.attn ? 1 : 0)) * TX, this.camera.aspect)
    if (Math.abs(next - this.step) > 0.15 * Math.max(this.step, 0.35)) { this.framedKey = ''; this.update(d) }
  }

  update(d: AttribData) {
    this.data = d
    this.clear()
    const L = d.heads.length, H = d.heads[0]?.length ?? 0
    let max = 0
    for (const r of d.heads) for (const v of r) max = Math.max(max, Math.abs(v))
    for (const v of d.mlp) max = Math.max(max, Math.abs(v))
    for (const v of d.attn ?? []) max = Math.max(max, Math.abs(v))
    const A = d.attn ? 1 : 0
    // columns of a block: heads 0..H−1, then the whole attention (−2, optional), then the MLP (−1)
    const C = H + A + 1
    const headAt = (k: number) => (k < H ? k : k === H && A ? -2 : -1)
    const valueOf = (l: number, h: number) => (h === -1 ? d.mlp[l] : h === -2 ? d.attn![l] : d.heads[l][h])
    const xOf = (h: number) => (h === -2 ? (H + 0.6) * TX : h === -1 ? (H + 0.6 + A) * TX : h * TX)
    const xEnd = xOf(-1)
    const step = (this.step = stairStep(L, xEnd + 1.2, this.camera.aspect))
    const { n: perGroup } = stairGroups(L, this.camera.aspect)
    const groupW = xEnd + 1.2 + (perGroup - 1) * step + GROUP_GAP
    const sx = (l: number) => Math.floor(l / perGroup) * groupW + (l % perGroup) * step
    const sy = (l: number) => (l % perGroup) * LY
    const amp = HAMP * (L > 16 ? 0.5 : 1)
    const hOf = (v: number) => 0.04 + (max > 0 ? Math.abs(v) / max : 0) * amp
    // slabs
    this.boxes(L, (l, pos, size, c) => { pos.set(sx(l) + xEnd / 2, sy(l) - 0.06, 0); size.set(xEnd + 1.2, 0.08, 1.5); c.set('#1b2436') }, { opacity: 0.85 })
    const n = L * C
    const tiles = this.boxes(n, (i, pos, size, c) => {
      const l = Math.floor(i / C), h = headAt(i % C)
      const v = valueOf(l, h)
      const ht = hOf(v)
      pos.set(sx(l) + xOf(h), sy(l) + ht / 2, 0)
      size.set(TX - TGAP, ht, 0.9)
      signColor(v, max, c)
    })
    this.pickable(tiles, id => ({ pos: Math.floor(id / C), head: headAt(id % C) }))
    // selection outline
    if (d.sel) {
      const v = d.sel.layer < L ? valueOf(d.sel.layer, d.sel.head) : undefined
      if (v !== undefined) {
        const ht = hOf(v)
        const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(TX + 0.05, ht + 0.12, 1.05)), new THREE.LineBasicMaterial({ color: 0xffffff }))
        e.position.set(sx(d.sel.layer) + xOf(d.sel.head), sy(d.sel.layer) + ht / 2, 0)
        this.content.add(e)
      }
    }
    // labels: block numbers on the left of each step (every block when few, else every 5th and the top of each
    // staircase), head numbers under the first slab of each staircase
    const every = L > 16 ? 5 : 1
    for (let l = 0; l < L; l++) {
      if (l % every && (l + 1) % perGroup && l !== L - 1) continue
      this.label(`B${l}`, 'kv3d-lane' + (d.sel?.layer === l ? ' on' : ''), new THREE.Vector3(sx(l) - 1.2, sy(l) + 0.1, 0))
    }
    for (let l0 = 0; l0 < L; l0 += perGroup) {
      for (let h = 0; h < H; h++) this.label(String(h), 'kv3d-axis', new THREE.Vector3(sx(l0) + xOf(h), -0.45, 0.6))
      if (A) this.label('Attn', 'kv3d-axis', new THREE.Vector3(sx(l0) + xOf(-2), -0.45, 0.6))
      this.label('MLP', 'kv3d-axis', new THREE.Vector3(sx(l0) + xOf(-1), -0.45, 0.6))
    }
    // what must stay in view: each step with its tallest bar, and the labels around it
    this.fit = []
    for (let l = 0; l < L; l++) {
      let top = hOf(d.mlp[l])
      for (const v of d.heads[l]) top = Math.max(top, hOf(v))
      if (d.attn) top = Math.max(top, hOf(d.attn[l]))
      for (const x of [sx(l) - 1.6, sx(l) + xEnd + 0.6]) for (const y of [sy(l) - 0.1, sy(l) + top]) for (const z of [-0.75, 0.75]) this.fit.push(new THREE.Vector3(x, y, z))
    }
    for (let l0 = 0; l0 < L; l0 += perGroup) this.fit.push(new THREE.Vector3(sx(l0) - 0.5, -0.7, 0.75), new THREE.Vector3(sx(l0) + xEnd + 0.6, -0.7, 0.75))
    // several staircases: look straight from the front so they are all at about the same distance (and the
    // same size on screen); one staircase: from a little to the right, so its depth shows
    this.frameOnce(d.key, L > perGroup ? new THREE.Vector3(0, 0.35, 1) : new THREE.Vector3(0.3, 0.35, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.pos, hit.head ?? -1) : '' }
}

// ---------- 2. Induction: the repeated sequence on the floor, arcs of one head, and a wall of head scores ----------

export interface InductData {
  key: string
  labels: string[]
  /** first token of the first copy, and the copy length */
  start: number
  n: number
  /** attention rows of the picked head: rows[i] = weights over positions 0..i */
  rows: Float32Array[]
  /** [block][head] induction scores (the wall), and the picked head */
  scores: number[][]
  sel: { layer: number; head: number }
  /** position whose arcs are emphasised, or null for all of the second copy */
  selPos: number | null
  tip: (hit: Hit) => string
}

const PX = 1.0

/** Hits: a token on the floor → pos; a tile of the wall → pos = −1 − block, head. */
export class InductScene extends StudyScene {
  private data: InductData | null = null

  update(d: InductData) {
    this.data = d
    this.clear()
    const T = d.labels.length
    const second = d.start + d.n
    this.floor(-2, T * PX + 1, -6, 3)
    // tokens: first copy grey, second copy blue, bos dark
    const toks = this.boxes(T, (i, pos, size, c) => {
      pos.set(i * PX, 0.18, 0)
      size.set(PX * 0.86, 0.36, 1.1)
      c.copy(i < d.start ? DIM : i < second ? GREY : BLUE)
      if (i === d.selPos) c.copy(YEL)
    })
    this.pickable(toks, id => ({ pos: id }))
    for (let i = 0; i < T; i++) {
      const pr = i === d.selPos || i === d.start || i === second
      this.tokenLabel(d.labels[i], (i === d.selPos ? 'sel' : '') + (i >= second ? ' gen' : ''), new THREE.Vector3(i * PX + 0.2, 0, 0.8), pr)
    }
    // arcs of the picked head: from each position of the second copy to the positions it attends to (weight ≥ 5%, and
    // always the strongest one)
    const shown = d.selPos !== null ? [d.selPos] : Array.from({ length: T - second }, (_, k) => second + k)
    for (const i of shown) {
      const row = d.rows[i]
      if (!row) continue
      let top = 0
      for (let j = 1; j < i; j++) if (row[j] > row[top]) top = j
      for (let j = 0; j < i; j++) {
        const w = row[j]
        if (w < 0.05 && j !== top) continue
        const ind = j === i - d.n + 1
        const a = new THREE.Vector3(i * PX, 0.4, 0), b = new THREE.Vector3(j * PX, 0.4, 0)
        const h = 0.8 + (i - j) * 0.22
        const curve = new THREE.QuadraticBezierCurve3(a, new THREE.Vector3((i + j) / 2 * PX, h, -0.2), b)
        // thin and see-through when every position is shown (the arcs of an induction head all span the same
        // distance, so thick ones merge into one band); thicker for one picked position
        const one = d.selPos !== null
        const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 24, (one ? 0.05 : 0.022) + (one ? 0.1 : 0.04) * w, 6, false),
          new THREE.MeshLambertMaterial({ color: ind ? YEL : new THREE.Color('#9aa3b5'), transparent: true, depthWrite: false,
            opacity: one ? (ind ? 0.55 + 0.45 * w : 0.35 + 0.5 * w) : (ind ? 0.2 + 0.5 * w : 0.12 + 0.35 * w), emissive: ind ? 0x3a2a00 : 0 }))
        this.content.add(tube)
      }
    }
    // wall of head scores behind the floor: x = head, y = block, depth = score
    const L = d.scores.length, H = d.scores[0]?.length ?? 0
    // the wall is about half as wide as the floor, so its tiles can be read and picked
    const wx = Math.max(H, 1), sx = Math.min(2.5, (T * PX * 0.45) / wx), sy = Math.min(sx * 0.6, 14 / Math.max(L, 1))
    const x0 = (T * PX - wx * sx) / 2
    const max = 1 // scores are shares of attention: the same scale as the 2D map
    const wall = this.boxes(L * H, (i, pos, size, c) => {
      const l = Math.floor(i / H), h = i % H, v = d.scores[l][h]
      const depth = 0.05 + (max > 0 ? v / max : 0) * 1.2 * Math.max(1, sx)
      pos.set(x0 + h * sx, 0.4 + l * sy, -4 + depth / 2)
      size.set(sx * 0.9, sy * 0.88, depth)
      c.copy(DIM).lerp(YEL, max > 0 ? Math.sqrt(v / max) : 0)
      if (l === d.sel.layer && h === d.sel.head) c.set('#ffffff')
    })
    this.pickable(wall, id => ({ pos: -1 - Math.floor(id / H), head: id % H }))
    this.label(`B0`, 'kv3d-lane', new THREE.Vector3(x0 - 0.6 - sx / 2, 0.4, -4))
    this.label(`B${L - 1}`, 'kv3d-lane', new THREE.Vector3(x0 - 0.6 - sx / 2, 0.4 + (L - 1) * sy, -4))
    this.frameOnce(d.key, new THREE.Vector3(0.15, 0.6, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit) : '' }
}

// ---------- 3. Occlusion: a terrain of how much the residual stream changed, block × position ----------

export interface OcclData {
  key: string
  labels: string[]
  /** [block boundary 0 … L][position] relative change, for the picked occluded token */
  change: Float32Array[]
  occluded: number
  /** shared maximum (all occluded tokens), so heights compare across tokens */
  max: number
  tip: (layer: number, pos: number) => string
}

const OX = 1.0, OZ = 0.8, OAMP = 4

/** Hit: pos = position, head = block boundary. */
export class OcclScene extends StudyScene {
  private data: OcclData | null = null

  update(d: OcclData) {
    this.data = d
    this.clear()
    const L1 = d.change.length, T = d.labels.length
    this.floor(-1.5, T * OX + 0.5, -L1 * OZ - 0.5, 1.6)
    const lo = new THREE.Color('#ffd39a'), hi = new THREE.Color('#ff5a4f')
    const cols = this.boxes(L1 * T, (i, pos, size, c) => {
      const l = Math.floor(i / T), p = i % T, v = d.change[l][p] ?? 0
      const t = d.max > 0 ? Math.min(1, v / d.max) : 0
      const h = 0.03 + t * OAMP
      pos.set(p * OX, h / 2, -l * OZ)
      size.set(OX * 0.88, h, OZ * 0.86)
      if (t < 0.01) c.set('#26314a'); else c.copy(lo).lerp(hi, Math.sqrt(t))
    })
    this.pickable(cols, id => ({ pos: id % T, head: Math.floor(id / T) }))
    for (let p = 0; p < T; p++) this.tokenLabel(d.labels[p], p === d.occluded ? 'sel' : '', new THREE.Vector3(p * OX + 0.2, 0, 0.7), p === d.occluded)
    const every = L1 > 16 ? 5 : 2
    for (let l = 0; l < L1; l += every) this.label(l === 0 ? 'emb' : `B${l - 1}`, 'kv3d-lane', new THREE.Vector3(-1.1, 0.05, -l * OZ))
    // the occluded column on the floor
    const strip = new THREE.Mesh(new THREE.PlaneGeometry(OX * 0.95, L1 * OZ), new THREE.MeshBasicMaterial({ color: COLORS.Q, transparent: true, opacity: 0.18 }))
    strip.rotation.x = -Math.PI / 2
    strip.position.set(d.occluded * OX, 0.005, -(L1 - 1) * OZ / 2)
    this.content.add(strip)
    this.frameOnce(d.key, new THREE.Vector3(0.7, 0.75, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.head ?? 0, hit.pos) : '' }
}

// ---------- 4. Trajectories: points per block boundary, joined into paths, on three principal axes ----------

export interface TrajData {
  key: string
  /** one path per token (or prompt): its points (block boundary order) as indexes into xyz */
  paths: { pts: number[]; color: string; label: string }[]
  xyz: [number, number, number][]
  /** points that get a text label (logit lens tokens), by point index */
  marks: Map<number, string>
  /** words for the first and last point of a path, e.g. "Start (embedding)" and "End (last block)" */
  start: string
  end: string
  sel: number | null
  tip: (i: number) => string
  /**
   * A direction from the Direction tab: an arrow from group B's centre to group A's (same axes as the points), and
   * every point coloured by its side (−1 = B's centre, red; +1 = A's centre, blue).
   */
  dir?: { a: [number, number, number]; b: [number, number, number]; nameA: string; nameB: string; side: number[] } | null
}

const SPAN = 5, STRETCH = 4

/** Hit: pos = point index. */
export class TrajScene extends StudyScene {
  private data: TrajData | null = null
  private fit: THREE.Vector3[] = []

  protected fitPoints() { return this.fit }

  update(d: TrajData) {
    this.data = d
    this.clear()
    // scale each axis to ±SPAN, but stretch a minor axis at most STRETCH times more than the main one, so a
    // path along one direction still has depth without blowing noise up
    const m = [0, 0, 0]
    for (const p of d.dir ? [...d.xyz, d.dir.a, d.dir.b] : d.xyz) for (let a = 0; a < 3; a++) m[a] = Math.max(m[a], Math.abs(p[a]))
    const k0 = m[0] > 0 ? SPAN / m[0] : 1
    const k = m.map(v => (v > 0 ? Math.min(SPAN / v, k0 * STRETCH) : k0))
    const toV = (p: [number, number, number]) => new THREE.Vector3(p[0] * k[0], p[2] * k[2], -p[1] * k[1])
    const at = (i: number) => toV(d.xyz[i])
    // axes and grid over the data's extent only
    const ext = [0, 1, 2].map(a => Math.max(m[a] * k[a], 0.8) * 1.12)
    const [ax, ay, az] = [ext[0], ext[2], ext[1]]
    this.lines([-ax, 0, 0, ax, 0, 0, 0, -ay, 0, 0, ay, 0, 0, 0, az, 0, 0, -az], 0x3a4660)
    this.label('PC1', 'kv3d-axis', new THREE.Vector3(ax + 0.4, 0, 0))
    this.label('PC2', 'kv3d-axis', new THREE.Vector3(0, 0, -az - 0.4))
    this.label('PC3', 'kv3d-axis', new THREE.Vector3(0, ay + 0.4, 0))
    const grid = new THREE.GridHelper(2 * Math.max(ax, az), 10, 0x22304c, 0x1a2438)
    grid.position.y = -ay
    this.content.add(grid)
    // paths
    const color = new THREE.Color()
    for (const p of d.paths) {
      if (p.pts.length < 2) continue
      const curve = new THREE.CatmullRomCurve3(p.pts.map(at), false, 'centripetal')
      color.set(p.color)
      this.content.add(new THREE.Mesh(new THREE.TubeGeometry(curve, p.pts.length * 8, 0.05, 6, false), new THREE.MeshLambertMaterial({ color: color.clone(), transparent: true, opacity: 0.85 })))
      // arrowheads halfway between block boundaries, pointing from the embedding toward the last block
      const cone = new THREE.ConeGeometry(0.13, 0.36, 10)
      const n = p.pts.length - 1
      for (let s = 0; s < n; s++) {
        const u = (s + 0.5) / n
        const head = new THREE.Mesh(cone, new THREE.MeshLambertMaterial({ color: color.clone() }))
        head.position.copy(curve.getPointAt(u))
        head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), curve.getTangentAt(u).normalize())
        this.content.add(head)
      }
    }
    // points: bigger toward the last block; the picked one white
    const order: { i: number; c: string; t: number }[] = []
    for (const p of d.paths) p.pts.forEach((i, s) => order.push({ i, c: p.color, t: p.pts.length > 1 ? s / (p.pts.length - 1) : 1 }))
    const dots = this.boxes(order.length, (j, pos, size, c) => {
      const o = order[j]
      pos.copy(at(o.i))
      const r = 0.16 + 0.16 * o.t
      size.set(r, r, r)
      if (d.dir) {
        // the side of the direction: red (B) … dim (midpoint) … blue (A)
        const sd = d.dir.side[o.i] ?? 0
        signColor(Math.max(-1.5, Math.min(1.5, sd)), 1.5, c)
        if (o.i === d.sel) c.set('#ffffff')
        return
      }
      c.set(o.i === d.sel ? '#ffffff' : o.c)
      if (o.i !== d.sel) c.lerp(DIM, 0.45 * (1 - o.t))
    })
    if (d.dir) {
      const a = toV(d.dir.a), b = toV(d.dir.b)
      const v = a.clone().sub(b), len = v.length()
      if (len > 1e-6) {
        const head = Math.min(0.6, len * 0.3)
        const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.clone().normalize())
        const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, len - head, 10), new THREE.MeshLambertMaterial({ color: YEL, emissive: 0x3a2a00 }))
        shaft.quaternion.copy(q)
        shaft.position.copy(b.clone().add(v.clone().multiplyScalar((len - head) / 2 / len)))
        this.content.add(shaft)
        const cone = new THREE.Mesh(new THREE.ConeGeometry(0.2, head, 14), new THREE.MeshLambertMaterial({ color: YEL, emissive: 0x3a2a00 }))
        cone.quaternion.copy(q)
        cone.position.copy(a.clone().sub(v.clone().multiplyScalar(head / 2 / len)))
        this.content.add(cone)
      }
      // the centres are often close together next to the paths: a faint line along the direction through their
      // midpoint, across the whole view, shows which way it points
      if (len > 1e-6) {
        const u = v.clone().normalize(), c = a.clone().add(b).multiplyScalar(0.5)
        const reach = Math.max(ax, ay, az) * 1.2
        const p0 = c.clone().addScaledVector(u, -reach), p1 = c.clone().addScaledVector(u, reach)
        this.lines([p0.x, p0.y, p0.z, p1.x, p1.y, p1.z], YEL, 0.45)
      }
      this.label(`A · ${d.dir.nameA}`, 'kv3d-out', a.clone().add(new THREE.Vector3(0, 0.4, 0))).element.style.color = '#4c8dff'
      this.label(`B · ${d.dir.nameB}`, 'kv3d-out', b.clone().add(new THREE.Vector3(0, -0.45, 0))).element.style.color = '#ff5a4f'
    }
    this.pickable(dots, j => ({ pos: order[j].i }))
    // the end of each path gets one label right above its point: "A · End (last block): ␣the"; the start one
    // right below its first point. Lens labels elsewhere skip one that would sit on top of an earlier label.
    const placed: THREE.Vector3[] = []
    const ends = new Set<number>()
    // in the path's colour; when two would overlap (paths A and B close together) the second goes on the other side
    const starts: THREE.Vector3[] = []
    const near = (list: THREE.Vector3[], q: THREE.Vector3) => list.some(o => o.distanceTo(q) < 1.0)
    for (const p of d.paths) if (p.pts.length) {
      const first = p.pts[0], last = p.pts[p.pts.length - 1]
      let q = at(first).add(new THREE.Vector3(0, -0.4, 0))
      if (near(starts, q)) q = at(first).add(new THREE.Vector3(0, 0.4, 0))
      starts.push(q)
      this.label(`${p.label} · ${d.start}`, 'kv3d-lane', q).element.style.color = p.color
      if (p.pts.length > 1) {
        ends.add(last)
        let e = at(last).add(new THREE.Vector3(0, 0.38, 0))
        if (near(placed, e)) e = at(last).add(new THREE.Vector3(0, -0.45, 0))
        const lens = d.marks.get(last)
        this.label(`${p.label} · ${d.end}${lens ? `: ${lens}` : ''}`, 'kv3d-out', e).element.style.color = p.color
        placed.push(e)
      }
    }
    for (const [i, text] of d.marks) {
      if (ends.has(i)) continue
      const q = at(i).add(new THREE.Vector3(0, 0.35, 0))
      if (placed.some(o => o.distanceTo(q) < 0.9)) continue
      placed.push(q)
      this.label(text, 'kv3d-out', q)
    }
    // fit the paths (not the grid) to the panel
    this.fit = order.map(o => at(o.i))
    if (d.dir) this.fit.push(toV(d.dir.a), toV(d.dir.b))
    for (const q of [...this.fit]) this.fit.push(q.clone().add(new THREE.Vector3(0, 1.1, 0)), q.clone().add(new THREE.Vector3(0, -0.6, 0)))
    this.frameOnce(d.key, new THREE.Vector3(0.8, 0.55, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.pos) : '' }
}
