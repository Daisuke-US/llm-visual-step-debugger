// 3D view of the sampling study: one tree per settings column, standing on the floor side by side. The root is the
// prompt; going up is one more generated token; a fork is where the runs drew different tokens. A branch is as thick
// as the number of runs that went through it. A chain that never forks rises straight up, so a greedy column is a
// single pole, and a hot column spreads out like a bush.

import * as THREE from 'three'
import { StudyScene } from './studyScenes'
import type { Hit } from './scene3d'
import type { TreeNode } from '../../engine/sampling'

export interface SampleTree {
  root: TreeNode
  color: string
  /** shown at the foot of the tree, e.g. "A · temperature 0" */
  title: string
  /** runs in this column (the root's count) */
  runs: number
}

export interface SampleTreeData {
  key: string
  trees: SampleTree[]
  /** text of a token, as shown in the rest of the app (␣ for spaces) */
  tokenText: (id: number) => string
  /** the picked output: its column and tokens (its branch is drawn white) */
  sel: { col: number; ids: number[] } | null
  /** tooltip of a node: its column, the tokens from the root to it, how many runs went through it */
  tip: (col: number, path: number[], count: number) => string
}

const RISE = 0.75, STEP = 0.7, GAP = 2.5
const WHITE = new THREE.Color('#ffffff')

interface Placed { col: number; node: TreeNode; path: number[]; at: THREE.Vector3; parent: THREE.Vector3 | null; onSel: boolean }

/** Number of leaves under a node (at least 1): the share of the circle its branches get. */
function leaves(n: TreeNode): number {
  return n.children.length ? n.children.reduce((a, c) => a + leaves(c), 0) : 1
}

export class SamplingScene extends StudyScene {
  private data: SampleTreeData | null = null
  private placed: Placed[] = []

  update(d: SampleTreeData) {
    this.data = d
    this.clear()
    this.placed = []
    const lists: Placed[][] = []
    // place each tree around its own root, then line them up along x by their widths
    d.trees.forEach((t, col) => {
      const out: Placed[] = []
      const sel = d.sel && d.sel.col === col ? d.sel.ids : null
      const walk = (n: TreeNode, at: THREE.Vector3, parent: THREE.Vector3 | null, a0: number, a1: number, path: number[], onSel: boolean) => {
        out.push({ col, node: n, path, at, parent, onSel })
        const total = leaves(n)
        let a = a0
        const fork = n.children.length > 1
        for (const c of n.children) {
          const share = ((a1 - a0) * leaves(c)) / total
          const mid = a + share / 2
          // a fork steps out toward the branch's angle; a single next token goes straight up
          // the step out grows with the number of branches, so neighbours on the arc stay apart
          const reach = Math.max(STEP, (0.55 * n.children.length) / Math.max(0.3, a1 - a0))
          const q = at.clone().add(new THREE.Vector3(fork ? Math.cos(mid) * reach : 0, RISE, fork ? Math.sin(mid) * reach : 0))
          const p2 = [...path, c.id]
          walk(c, q, at, a, a + share, p2, onSel && !!sel && sel[p2.length - 1] === c.id)
          a += share
        }
      }
      walk(t.root, new THREE.Vector3(0, 0, 0), null, 0, Math.PI * 2, [], !!sel)
      lists.push(out)
    })
    let x = 0
    const feet: { x: number; t: SampleTree }[] = []
    lists.forEach((out, col) => {
      let x0 = Infinity, x1 = -Infinity
      for (const p of out) { x0 = Math.min(x0, p.at.x); x1 = Math.max(x1, p.at.x) }
      const w = Math.max(1, x1 - x0)
      const shift = x - x0
      // a node's parent vector is the parent's own position object, so moving every node moves the joins too
      for (const p of out) p.at.x += shift
      feet.push({ x: shift, t: d.trees[col] })
      x += w + GAP
      this.placed.push(...out)
    })

    // floor
    let fx0 = Infinity, fx1 = -Infinity, fz0 = Infinity, fz1 = -Infinity
    for (const p of this.placed) { fx0 = Math.min(fx0, p.at.x); fx1 = Math.max(fx1, p.at.x); fz0 = Math.min(fz0, p.at.z); fz1 = Math.max(fz1, p.at.z) }
    this.floor(fx0 - 1, fx1 + 1, fz0 - 1, fz1 + 1.6)

    // branches: a cylinder from parent to child, as thick as the runs that went through it
    const col = new THREE.Color()
    for (const p of this.placed) {
      if (!p.parent) continue
      const t = d.trees[p.col]
      const share = p.node.count / Math.max(1, t.runs)
      const r = 0.025 + 0.11 * Math.sqrt(share)
      const a = p.parent, b = p.at
      const len = a.distanceTo(b)
      const g = new THREE.CylinderGeometry(r, r, len, 8)
      col.set(t.color)
      if (p.onSel) col.copy(WHITE)
      const m = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color: col.clone() }))
      m.position.copy(a).add(b).multiplyScalar(0.5)
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize())
      this.content.add(m)
    }
    // nodes: small boxes (pickable), sized by their share of the runs
    const nodes = this.boxes(this.placed.length, (i, pos, size, c) => {
      const p = this.placed[i]
      const t = d.trees[p.col]
      const share = p.node.count / Math.max(1, t.runs)
      const s = p.node.id < 0 ? 0.42 : 0.1 + 0.22 * Math.sqrt(share)
      pos.copy(p.at)
      size.set(s, s, s)
      c.set(t.color)
      if (p.onSel) c.copy(WHITE)
    })
    this.pickable(nodes, i => ({ pos: i }))
    // labels: the tree's name at its foot; the tokens of busy branches (and every first token), so the main paths read
    for (const f of feet) {
      const root = this.placed.find(p => p.node === f.t.root)
      if (root) this.label(f.t.title, 'kv3d-lane', root.at.clone().add(new THREE.Vector3(0, -0.15, 1.2))).element.style.color = f.t.color
    }
    for (const p of this.placed) {
      if (p.node.id < 0) continue
      const t = d.trees[p.col]
      const share = p.node.count / Math.max(1, t.runs)
      // the picked text always; otherwise busy branches and first tokens, where they fit without overlapping
      if (!(p.onSel || p.node.depth === 1 || share >= 0.2)) continue
      this.tokenLabel(d.tokenText(p.node.id), (p.onSel ? 'hot' : 'gen') + ' flat r', p.at.clone().add(new THREE.Vector3(0.18, 0, 0)), p.onSel)
    }
    this.frameOnce(d.key, new THREE.Vector3(0.35, 0.55, 1))
    this.dirty = true
  }

  protected tipText(hit: Hit) {
    const p = this.placed[hit.pos]
    if (!p || !this.data) return ''
    return this.data.tip(p.col, p.path, p.node.count)
  }

  /** The output a click picks: the column, and the tokens from the root to the node. */
  nodeAt(i: number): { col: number; path: number[] } | null {
    const p = this.placed[i]
    return p ? { col: p.col, path: p.path } : null
  }
}
