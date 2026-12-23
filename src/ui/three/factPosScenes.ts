// 3D views of the Factual recall and Position tabs of the Experiment page.
// - TraceScene: causal tracing as a terrain over tokens × blocks; a mountain = a place that brings the answer back.
// - WpeScene: GPT-2's learned position embeddings on their three main directions (a helix).
// - RopeScene: SmolLM2's RoPE: three pairs of dimensions, each turning by its own angle per position (three helices).

import * as THREE from 'three'
import { COLORS, type Hit } from './scene3d'
import { StudyScene } from './studyScenes'

const DIM = new THREE.Color('#26314a')
const LOW = new THREE.Color('#3b4d7a')
const MID = new THREE.Color('#ffbf3c')
const HIGH = new THREE.Color('#ff5a4f')

/** Colour of a share of the answer restored (0 … 1): dark blue → yellow → red. */
function shareColor(v: number, out: THREE.Color) {
  if (!Number.isFinite(v) || v <= 0.01) return out.copy(DIM)
  const t = Math.min(1, v)
  return t < 0.5 ? out.copy(LOW).lerp(MID, t / 0.5) : out.copy(MID).lerp(HIGH, (t - 0.5) / 0.5)
}

// ---------- causal tracing terrain ----------

export interface TraceData {
  key: string
  labels: string[]
  /** [position][block] share restored (NaN = not run yet) */
  share: number[][]
  /** subject positions [from, to) */
  subject: [number, number]
  sel: { pos: number; layer: number } | null
  tip: (pos: number, layer: number) => string
}

const GX = 1.0, GZ = 0.85, AMP = 4

/** Hit: pos = position, head = block. */
export class TraceScene extends StudyScene {
  private data: TraceData | null = null

  update(d: TraceData) {
    this.data = d
    this.clear()
    const T = d.labels.length, L = d.share[0]?.length ?? 0
    if (!T || !L) return
    const h = (p: number, l: number) => { const v = d.share[p][l]; return Number.isFinite(v) ? Math.max(0, Math.min(1.1, v)) * AMP : 0 }
    this.floor(-1.6, (T - 1) * GX + 0.8, -(L - 1) * GZ - 0.8, 1.8)
    // the subject's columns on the floor
    const s0 = d.subject[0], s1 = d.subject[1]
    const strip = new THREE.Mesh(new THREE.PlaneGeometry((s1 - s0) * GX, L * GZ + 0.4), new THREE.MeshBasicMaterial({ color: COLORS.Q, transparent: true, opacity: 0.16 }))
    strip.rotation.x = -Math.PI / 2
    strip.position.set(((s0 + s1 - 1) / 2) * GX, 0.004, -((L - 1) * GZ) / 2)
    this.content.add(strip)
    // the surface: one vertex per cell, coloured by its share
    if (T > 1 && L > 1) {
      const g = new THREE.BufferGeometry()
      const pos: number[] = [], col: number[] = [], idx: number[] = []
      const c = new THREE.Color()
      for (let l = 0; l < L; l++) for (let p = 0; p < T; p++) {
        pos.push(p * GX, h(p, l), -l * GZ)
        shareColor(d.share[p][l], c)
        col.push(c.r, c.g, c.b)
      }
      for (let l = 0; l < L - 1; l++) for (let p = 0; p < T - 1; p++) {
        const a = l * T + p, b = a + 1, e = a + T, f = e + 1
        idx.push(a, e, b, b, e, f)
      }
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
      g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
      g.setIndex(idx)
      g.computeVertexNormals()
      const surf = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: 0.92 }))
      this.content.add(surf)
      // grid lines over the surface, so the cells can be counted
      const ln: number[] = []
      for (let l = 0; l < L; l++) for (let p = 0; p < T - 1; p++) ln.push(p * GX, h(p, l) + 0.01, -l * GZ, (p + 1) * GX, h(p + 1, l) + 0.01, -l * GZ)
      for (let p = 0; p < T; p++) for (let l = 0; l < L - 1; l++) ln.push(p * GX, h(p, l) + 0.01, -l * GZ, p * GX, h(p, l + 1) + 0.01, -(l + 1) * GZ)
      this.lines(ln, 0x0d1220, 0.35)
    }
    // one small post per cell (for picking and the picked cell)
    const posts = this.boxes(T * L, (i, at, size, c) => {
      const p = i % T, l = Math.floor(i / T), y = h(p, l)
      const sel = d.sel && d.sel.pos === p && d.sel.layer === l
      at.set(p * GX, y / 2, -l * GZ)
      size.set(sel ? 0.3 : 0.16, Math.max(0.04, y), sel ? 0.3 : 0.16)
      if (sel) c.set('#ffffff'); else shareColor(d.share[p][l], c)
    }, { opacity: 0.85 })
    this.pickable(posts, id => ({ pos: id % T, head: Math.floor(id / T) }))
    for (let p = 0; p < T; p++) {
      const inSubj = p >= s0 && p < s1
      this.tokenLabel(d.labels[p] + (inSubj ? '*' : ''), d.sel?.pos === p ? 'sel' : '', new THREE.Vector3(p * GX + 0.2, 0, 0.8), inSubj || p === T - 1 || d.sel?.pos === p)
    }
    const every = L > 16 ? 5 : L > 8 ? 2 : 1
    for (let l = 0; l < L; l += every) this.label(`B${l}`, 'kv3d-lane', new THREE.Vector3(-1.1, 0.05, -l * GZ))
    this.frameOnce(d.key, new THREE.Vector3(0.75, 0.8, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.pos, hit.head ?? 0) : '' }
}

// ---------- GPT-2 position embeddings ----------

export interface WpeData {
  key: string
  /** [position] → 3 coordinates */
  xyz: [number, number, number][]
  /** positions marked (the positions of the word test), shown as bigger dots */
  marks: number[]
  /** text of an axis label, e.g. "PC1" */
  axis: (a: number) => string
  /** label of a position, e.g. "position 64" */
  posLabel: (p: number) => string
  tip: (p: number) => string
}

const SPAN = 5

/** Hit: pos = position. */
export class WpeScene extends StudyScene {
  private data: WpeData | null = null
  private fit: THREE.Vector3[] = []

  protected fitPoints() { return this.fit }

  update(d: WpeData) {
    this.data = d
    this.clear()
    const n = d.xyz.length
    if (!n) return
    const m = [0, 0, 0]
    for (const p of d.xyz) for (let a = 0; a < 3; a++) m[a] = Math.max(m[a], Math.abs(p[a]))
    const k = m.map(v => (v > 0 ? SPAN / v : 1))
    const at = (i: number) => new THREE.Vector3(d.xyz[i][0] * k[0], d.xyz[i][2] * k[2], -d.xyz[i][1] * k[1])
    const ax = SPAN * 1.12
    this.lines([-ax, 0, 0, ax, 0, 0, 0, -ax, 0, 0, ax, 0, 0, 0, ax, 0, 0, -ax], 0x3a4660)
    this.label(d.axis(1), 'kv3d-axis', new THREE.Vector3(ax + 0.4, 0, 0))
    this.label(d.axis(2), 'kv3d-axis', new THREE.Vector3(0, 0, -ax - 0.4))
    this.label(d.axis(3), 'kv3d-axis', new THREE.Vector3(0, ax + 0.4, 0))
    // the path through every position, coloured from blue (position 0) to red (the last)
    const pts: number[] = [], cols: number[] = []
    const c = new THREE.Color()
    const hue = (i: number) => c.setHSL((210 - 210 * (i / Math.max(1, n - 1))) / 360, 0.8, 0.6)
    for (let i = 0; i < n - 1; i++) {
      const a = at(i), b = at(i + 1)
      pts.push(a.x, a.y, a.z, b.x, b.y, b.z)
      hue(i); cols.push(c.r, c.g, c.b); hue(i + 1); cols.push(c.r, c.g, c.b)
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
    g.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3))
    this.content.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true })))
    // dots: every 8th position small, the marked ones big and white
    const every = n > 256 ? 8 : 1
    const list: number[] = []
    for (let i = 0; i < n; i += every) list.push(i)
    for (const p of d.marks) if (p < n && !list.includes(p)) list.push(p)
    const marks = new Set(d.marks)
    const dots = this.boxes(list.length, (j, pos, size, col) => {
      const i = list[j], big = marks.has(i)
      pos.copy(at(i))
      const r = big ? 0.32 : 0.11
      size.set(r, r, r)
      if (big) col.set('#ffffff'); else { hue(i); col.copy(c) }
    })
    this.pickable(dots, j => ({ pos: list[j] }))
    const lab = [0, 1, 2, 4, 8, 16, 64, 256, 512, n - 1].filter(p => p < n)
    for (const p of new Set([...lab, ...d.marks.filter(p => p < n)])) this.label(d.posLabel(p), marks.has(p) ? 'kv3d-out' : 'kv3d-lane', at(p).add(new THREE.Vector3(0, 0.35, 0)))
    this.fit = list.map(at)
    this.frameOnce(d.key, new THREE.Vector3(0.8, 0.6, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.pos) : '' }
}

// ---------- SmolLM2 RoPE ----------

export interface RopeData {
  key: string
  /** one helix per pair of dimensions: its angle at each position, and its title */
  pairs: { title: string; angles: number[] }[]
  /** marked positions (bigger dots) */
  marks: number[]
  posLabel: (p: number) => string
  tip: (pair: number, pos: number) => string
}

const R = 1.6, GAP = 5, RISE = 0.04

/** Hit: pos = position, head = pair index. */
export class RopeScene extends StudyScene {
  private data: RopeData | null = null

  update(d: RopeData) {
    this.data = d
    this.clear()
    const c = new THREE.Color()
    const marks = new Set(d.marks)
    d.pairs.forEach((pr, k) => {
      const x0 = k * GAP
      const n = pr.angles.length
      const at = (p: number) => new THREE.Vector3(x0 + R * Math.cos(pr.angles[p]), p * RISE, R * Math.sin(pr.angles[p]))
      // the axis and the start direction (angle 0)
      this.lines([x0, 0, 0, x0, (n - 1) * RISE, 0, x0, 0, 0, x0 + R, 0, 0], 0x3a4660)
      const pts: number[] = [], cols: number[] = []
      for (let p = 0; p < n - 1; p++) {
        const a = at(p), b = at(p + 1)
        pts.push(a.x, a.y, a.z, b.x, b.y, b.z)
        c.setHSL((210 - 210 * (p / Math.max(1, n - 1))) / 360, 0.8, 0.6); cols.push(c.r, c.g, c.b, c.r, c.g, c.b)
      }
      const g = new THREE.BufferGeometry()
      g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
      g.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3))
      this.content.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true })))
      const dots = this.boxes(n, (p, pos, size, col) => {
        pos.copy(at(p))
        const r = marks.has(p) ? 0.26 : 0.09
        size.set(r, r, r)
        if (marks.has(p)) col.set('#ffffff'); else col.setHSL((210 - 210 * (p / Math.max(1, n - 1))) / 360, 0.8, 0.6)
      })
      this.pickable(dots, p => ({ pos: p, head: k }))
      this.label(pr.title, 'kv3d-out', new THREE.Vector3(x0, (n - 1) * RISE + 0.7, 0))
      for (const p of d.marks) if (p < n) this.label(d.posLabel(p), 'kv3d-lane', at(p).add(new THREE.Vector3(0, 0.3, 0)))
    })
    this.label(d.posLabel(0), 'kv3d-lane', new THREE.Vector3(-R - 0.8, 0, 0))
    const n = d.pairs[0]?.angles.length ?? 1
    this.label(d.posLabel(n - 1), 'kv3d-lane', new THREE.Vector3(-R - 0.8, (n - 1) * RISE, 0))
    this.frameOnce(d.key, new THREE.Vector3(0.25, 0.45, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) { return this.data ? this.data.tip(hit.head ?? 0, hit.pos) : '' }
}
