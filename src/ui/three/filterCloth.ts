// A "cloth": a heatmap drawn as a surface whose height and colour are the values (red positive, blue negative,
// the same colours as the Debugger's heatmaps). Used by both Filter scenes (Tower and Focus).
// Tokens run along x (left to right, oldest to newest), dimensions along z (front to back).

import * as THREE from 'three'
import type { Grid } from '../../engine/filter3d'

const BG = new THREE.Color('#1a2130')
const NEG = new THREE.Color('#4c8dff')
const POS = new THREE.Color('#ff5a4f')
const CLIP = new THREE.Color('#ffffff')
const CUR_ROW = new THREE.Color('#ffbf3c')
const EFF_UP = new THREE.Color('#2fc47a')
const EFF_DOWN = new THREE.Color('#b07cff')
const EFF_NONE = new THREE.Color('#5a6375')

export interface ClothOpts {
  width: number
  depth: number
  /** height of a value equal to the range */
  amp: number
  /** values beyond ±range are clipped (and their peaks drawn white) */
  range: number
  opacity?: number
  /** tint the last row (the token being computed) yellow */
  markLast?: boolean
  /** grey out (pending / far away) */
  dim?: number
  /**
   * Colour by effect instead of by value: the block's score divided by the largest |score| (−1 … 1). Green pushed
   * the output word up, violet down, grey hardly mattered (|tint| < negligible); the values still shade the colour.
   */
  tint?: number
  negligible?: number
}

/** Colour of a value: blue (negative) – dark – red (positive); a clipped value turns white at the peak. */
export function valueColor(v: number, range: number, out: THREE.Color) {
  const t = Math.max(-1, Math.min(1, v / range))
  out.copy(BG).lerp(t < 0 ? NEG : POS, Math.sqrt(Math.abs(t)))
  if (Math.abs(v) > range) out.lerp(CLIP, 0.6)
  return out
}

/**
 * The surface of a grid. Each token gets a band of two vertex rows (a plateau), so neighbouring tokens read as
 * separate ridges; each dimension one vertex column. The mesh is centred on (0, 0, 0) of its group.
 */
export function cloth(g: Grid, o: ClothOpts): THREE.Mesh {
  const R = g.rows, C = g.cols
  const vr = R * 2, vc = Math.max(2, C)
  const pos = new Float32Array(vr * vc * 3)
  const col = new Float32Array(vr * vc * 3)
  const c = new THREE.Color()
  const dx = o.width / R
  for (let i = 0; i < vr; i++) {
    const r = i >> 1
    const x = -o.width / 2 + r * dx + (i & 1 ? dx * 0.92 : dx * 0.08)
    for (let j = 0; j < vc; j++) {
      const k = Math.min(C - 1, j)
      const v = g.data[r * C + k]
      const z = -o.depth / 2 + (C > 1 ? (k / (C - 1)) * o.depth : (j / (vc - 1)) * o.depth)
      const y = (Math.max(-1, Math.min(1, v / o.range)) * o.amp)
      const at = (i * vc + j) * 3
      pos[at] = x; pos[at + 1] = y; pos[at + 2] = z
      if (o.tint !== undefined) {
        const t = Math.sqrt(Math.min(1, Math.abs(v) / o.range)), a = Math.abs(o.tint)
        c.copy(BG)
        if (a < (o.negligible ?? 0.1)) c.lerp(EFF_NONE, 0.25 + 0.35 * t)
        else c.lerp(o.tint > 0 ? EFF_UP : EFF_DOWN, (0.3 + 0.7 * a) * (0.45 + 0.55 * t))
      } else valueColor(v, o.range, c)
      if (o.markLast && r === R - 1) c.lerp(CUR_ROW, 0.3)
      if (o.dim) c.lerp(BG, o.dim)
      col[at] = c.r; col[at + 1] = c.g; col[at + 2] = c.b
    }
  }
  const idx: number[] = []
  for (let i = 0; i < vr - 1; i++) for (let j = 0; j < vc - 1; j++) {
    const a = i * vc + j, b = a + 1, d = a + vc, e = d + 1
    idx.push(a, d, b, b, d, e)
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3))
  geo.setIndex(idx)
  geo.computeVertexNormals()
  const op = o.opacity ?? 1
  const mat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: op < 1, opacity: op, depthWrite: op >= 1 })
  return new THREE.Mesh(geo, mat)
}

/** The cell (row = token row of the grid, col) under a point of a cloth built with these sizes. */
export function cellAt(mesh: THREE.Object3D, world: THREE.Vector3, g: Grid, width: number, depth: number): { row: number; col: number } {
  const p = mesh.worldToLocal(world.clone())
  const row = Math.max(0, Math.min(g.rows - 1, Math.floor(((p.x + width / 2) / width) * g.rows)))
  const col = Math.max(0, Math.min(g.cols - 1, Math.round(((p.z + depth / 2) / depth) * (g.cols - 1))))
  return { row, col }
}

/** Outline of a sheet (a flat rectangle) at height 0. */
export function frame(width: number, depth: number, color: THREE.ColorRepresentation, opacity: number): THREE.LineSegments {
  const geo = new THREE.EdgesGeometry(new THREE.PlaneGeometry(width, depth).rotateX(-Math.PI / 2))
  return new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }))
}

/** A drop of coffee: a sphere pulled up into a point. */
/** `opacity` < 1 lets the cloth behind the drop show through. */
export function drop(radius: number, color: THREE.ColorRepresentation, opacity = 1): THREE.Mesh {
  const g = new THREE.SphereGeometry(radius, 28, 20)
  const p = g.attributes.position
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i)
    if (y > 0) { const k = y / radius; p.setX(i, p.getX(i) * (1 - k * 0.75)); p.setZ(i, p.getZ(i) * (1 - k * 0.75)); p.setY(i, y * 1.7) }
  }
  g.computeVertexNormals()
  return new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color, emissive: color, emissiveIntensity: 0.45, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 }))
}

/** Range of the columns of the original tensor that one drawn column stands for. */
export function colSpan(g: Grid, col: number): [number, number] {
  const c0 = Math.floor((col * g.colsFull) / g.cols)
  const c1 = Math.max(c0 + 1, Math.floor(((col + 1) * g.colsFull) / g.cols))
  return [c0, c1 - 1]
}
