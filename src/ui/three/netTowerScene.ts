// Neural net view: the whole network as a tower, one floor per block. Each floor holds the newest token's
// attention heads (cylinders, height = size of the head's output), its residual stream (one cell per dimension)
// and every MLP neuron (one cell per neuron, height and colour = activation). The embedding is the ground floor,
// the next-token candidates stand on the roof. Floors light up from the bottom as the debugger steps; the block
// being computed is framed in yellow and floors not computed yet are grey. Clicking a neuron draws its strongest
// connections: inputs from the residual stream below, outputs into this block's residual stream.
// The meshes are built once per model and floor spacing; a step only rewrites their colours and heights.

import * as THREE from 'three'
import { Scene3D, COLORS, type Hit } from './scene3d'
import type { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js'
import type { Net, NeuronLinks, Part } from '../../engine/net3d'
import { scaleOf } from '../../engine/net3d'
import { fmt } from '../Heatmap'
import { tr } from '../i18n'
import { PIN_MAX } from '../netPins'

export interface NetData {
  net: Net
  nHead: number
  nEmbd: number
  nInner: number
  /** heads switched off on the Experiment page: offHeads[layer][head] */
  offHeads: boolean[][]
  /** connections of the selected neuron */
  links: NeuronLinks | null
  /** one colour scale for every floor instead of one per floor */
  shared: boolean
  /** floor spacing (1 = default) */
  spacing: number
  /** move the camera to the block being computed */
  follow: boolean
  /** title of the current op, shown next to the current part */
  opTitle: string
  /** labels of the candidates (same order as net.candidates) */
  candLabels: string[]
  /** pinned neurons; a pin with links draws its connections in its own colour */
  pins: { layer: number; neuron: number; color: string; links: NeuronLinks | null }[]
  /** show only the floors up to this block, so its neurons can be reached; null = every floor */
  focus: number | null
  /** the floor that offers the 2D Select button (the focused or selected block); null = none */
  flatAt: number | null
  /** the floor shown flat, seen from straight above, for picking neurons as on a 2D grid; null = 3D */
  flat: number | null
  /** the selected neuron's pin state, for the button on its label: on = pinned, full = no room for another pin */
  selPin: 'on' | 'off' | 'full'
  /**
   * Most active neurons lit up in the tower: the top neurons of every computed block (best first); card = the block
   * listed in the card (its ranks are drawn), hot = its neuron under the mouse in the card
   */
  glow: { floors: { layer: number; neurons: number[] }[]; card: number; hot: { neuron: number; rank: number } | null } | null
}

/** Part codes used in hits (Hit.col): which part of a floor was picked. */
export const PART_CODE: Record<Part, number> = { attn: 0, resid: 1, mlp: 2 }

const CELL = 0.18
const PITCH = 0.23
const AMP_MLP = 0.9
const AMP_RES = 0.45
const NEG = new THREE.Color('#4c8dff')
const POS = new THREE.Color('#ff6a5c')
const MID = new THREE.Color('#1a2236')
const GREY = new THREE.Color('#2a303c')
const YELLOW = 0xffbf3c
/** light of the Most active neurons: a pale cyan-white, apart from the yellow selection and the pin colours' rings */
const GLOW = 0xbff6ff
/** Least height of the roof above the top floor, so the candidate list clears the part names there. */
const ROOF_GAP = 3.6

/** Columns × rows of a near 4:3 grid holding n cells. */
export function gridShape(n: number): [number, number] {
  const cols = Math.ceil(Math.sqrt((n * 4) / 3))
  return [cols, Math.ceil(n / cols)]
}

/** Colour of a value relative to its scale: dark near 0, coral for positive, blue for negative. */
function valueColor(v: number, range: number, out: THREE.Color) {
  const t = Math.max(-1, Math.min(1, range > 0 ? v / range : 0))
  return out.copy(MID).lerp(t >= 0 ? POS : NEG, Math.pow(Math.abs(t), 0.7))
}

interface FloorMeshes { heads: THREE.InstancedMesh; resid: THREE.InstancedMesh; mlp: THREE.InstancedMesh | null; slabs: THREE.Mesh[] }

export class NetTowerScene extends Scene3D {
  private data: NetData | null = null
  private builtKey = ''
  private floors: FloorMeshes[] = []
  private embedMesh: THREE.InstancedMesh | null = null
  /** things redrawn on every update (frames, roof, selection, links) */
  private dyn = new THREE.Group()
  private fh = 4.6
  private rw = 0; private rd = 0; private mw = 0; private md = 0
  private xA = 0; private xM = 0
  private rCols = 1; private mCols = 1; private hCols = 1
  private lastFloor = -2
  private framedOnce = false
  private focus: number | null = null
  /** called with a block when its label is clicked */
  onBlockLabel: (l: number) => void = () => {}
  /** called with a block when its 2D Select button is clicked */
  onFlat: (l: number) => void = () => {}
  /** called when the pin button on the selected neuron's label is clicked */
  onSelPin: () => void = () => {}
  private flat: number | null = null
  /** camera before 2D Select, restored when going back to 3D */
  private saved3d: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null
  /** the column names above the top floor, with their short forms, fitted to the zoom in beforeLabels */
  private parts: { obj: CSS2DObject; long: string; short: string }[] = []
  /** the candidate list on the roof, faded where it would run under the page's title overlay */
  private roofLabel: CSS2DObject | null = null

  constructor(host: HTMLElement, onPick: (hit: Hit | null) => void) {
    super(host, onPick)
    this.content.add(this.dyn)
  }

  /** Whether floor l is drawn: only the flat floor in 2D Select, else the floors up to the focused block. */
  private floorShown(l: number) { return this.flat !== null ? l === this.flat : this.focus === null || l <= this.focus }
  /** Height of floor l (-1 = embedding, nLayer = roof). */
  private y(l: number) { return (l + 1) * this.fh }
  /** Base of the roof: at least ROOF_GAP above the top floor, so the candidate labels clear the part names there. */
  private roofY(nLayer: number) { return this.y(nLayer - 1) + Math.max(this.fh, ROOF_GAP) + 0.6 }

  /** Centre of residual cell i on floor l. */
  residAt(l: number, i: number) {
    return new THREE.Vector3(-this.rw / 2 + (i % this.rCols) * PITCH + PITCH / 2, this.y(l), -this.rd / 2 + Math.floor(i / this.rCols) * PITCH + PITCH / 2)
  }
  /** Height of the top of MLP neuron i's bar on floor l, as drawn now. */
  private barTop(l: number, i: number) {
    const mesh = this.floors[l]?.mlp
    if (!mesh) return this.y(l) + 0.06
    const m4 = new THREE.Matrix4(), pos = new THREE.Vector3(), q = new THREE.Quaternion(), size = new THREE.Vector3()
    mesh.getMatrixAt(i, m4)
    m4.decompose(pos, q, size)
    return pos.y + size.y / 2
  }
  /** Centre of MLP neuron i on floor l. */
  neuronAt(l: number, i: number) {
    return new THREE.Vector3(this.xM - this.mw / 2 + (i % this.mCols) * PITCH + PITCH / 2, this.y(l), -this.md / 2 + Math.floor(i / this.mCols) * PITCH + PITCH / 2)
  }
  private headAt(l: number, h: number) {
    return new THREE.Vector3(this.xA + ((h % this.hCols) - (this.hCols - 1) / 2) * 1.1, this.y(l), (Math.floor(h / this.hCols) - (Math.ceil(this.ccount / this.hCols) - 1) / 2) * 1.1)
  }
  private ccount = 1

  private build(d: NetData) {
    this.clear()
    this.dyn = new THREE.Group()
    this.content.add(this.dyn)
    this.floors = []
    const nLayer = d.net.floors.length
    this.fh = (nLayer > 16 ? 2.2 : 4.6) * d.spacing
    const [rc, rr] = gridShape(d.nEmbd), [mc, mr] = gridShape(d.nInner)
    this.rCols = rc; this.mCols = mc
    this.rw = rc * PITCH; this.rd = rr * PITCH; this.mw = mc * PITCH; this.md = mr * PITCH
    this.hCols = Math.ceil(Math.sqrt(d.nHead))
    this.ccount = d.nHead
    const aw = this.hCols * 1.1
    this.xA = -(this.rw / 2 + 1.4 + aw / 2)
    this.xM = this.rw / 2 + 1.4 + this.mw / 2

    const slabMat = new THREE.MeshBasicMaterial({ color: 0x1a2338, transparent: true, opacity: 0.6, depthWrite: false })
    const slab = (cx: number, y: number, w: number, dd: number) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.04, dd), slabMat)
      m.position.set(cx, y - 0.08, 0)
      this.content.add(m)
      return m
    }
    const cell = (n: number) => new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({ color: 0xffffff }), n)

    // ground floor: the embedding
    this.embedMesh = cell(d.nEmbd)
    this.content.add(this.embedMesh)
    slab(0, this.y(-1), this.rw + 0.4, this.rd + 0.4)
    this.pickable(this.embedMesh, id => ({ pos: id, sheet: -1, col: PART_CODE.resid }))

    for (let l = 0; l < nLayer; l++) {
      const y = this.y(l)
      const heads = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.45, 0.45, 1, 20), new THREE.MeshLambertMaterial({ color: 0xffffff }), d.nHead)
      const resid = cell(d.nEmbd)
      const mlp = cell(d.nInner)
      this.content.add(heads, resid, mlp)
      const slabs = [slab(this.xA, y, aw + 0.6, Math.ceil(d.nHead / this.hCols) * 1.1 + 0.6), slab(0, y, this.rw + 0.4, this.rd + 0.4), slab(this.xM, y, this.mw + 0.4, this.md + 0.4)]
      // floors hidden by the block focus cannot be picked (the ray would otherwise still hit them)
      const shown = () => this.floorShown(l)
      this.pickable(heads, id => (shown() ? { pos: id, sheet: l, col: PART_CODE.attn, head: id } : null))
      this.pickable(resid, id => (shown() ? { pos: id, sheet: l, col: PART_CODE.resid } : null))
      this.pickable(mlp, id => (shown() ? { pos: id, sheet: l, col: PART_CODE.mlp } : null))
      this.floors.push({ heads, resid, mlp, slabs })
    }

    this.framedOnce = false
  }

  update(d: NetData) {
    const nLayer = d.net.floors.length
    const key = `${nLayer}:${d.nHead}:${d.nEmbd}:${d.nInner}:${d.spacing}`
    if (key !== this.builtKey) { this.build(d); this.builtKey = key }
    this.data = d
    const net = d.net
    const focusChanged = d.focus !== this.focus
    this.focus = d.focus !== null && d.focus >= 0 && d.focus < nLayer ? d.focus : null
    const flat = d.flat !== null && d.flat >= 0 && d.flat < nLayer ? d.flat : null
    const flatChanged = flat !== this.flat
    this.flat = flat
    if (this.embedMesh) this.embedMesh.visible = flat === null
    this.floors.forEach((fm, l) => {
      const vis = this.floorShown(l)
      // 2D Select keeps only the MLP neurons of its floor: the heads and residual stream beside them would
      // read as part of another floor
      const side = vis && this.flat === null
      fm.heads.visible = fm.resid.visible = side
      if (fm.mlp) fm.mlp.visible = vis
      fm.slabs.forEach((s, k) => { s.visible = k === 2 ? vis : side })
    })

    // colour scales: per floor and part, or one per part over every computed floor
    const shRes = d.shared ? Math.max(scaleOf(net.embed), ...net.floors.map(f => (f.resid ? scaleOf(f.resid) : 0))) : 0
    const shMlp = d.shared ? Math.max(1e-6, ...net.floors.map(f => (f.mlp ? scaleOf(f.mlp) : 0))) : 0
    const shHead = Math.max(1e-6, ...net.floors.map(f => (f.heads ? Math.max(...f.heads) : 0)))

    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), pos = new THREE.Vector3(), size = new THREE.Vector3(), c = new THREE.Color()
    const fill = (mesh: THREE.InstancedMesh, n: number, vals: Float32Array | null, range: number, amp: number, at: (i: number) => THREE.Vector3) => {
      for (let i = 0; i < n; i++) {
        const v = vals ? vals[i] : 0
        const h = vals ? 0.06 + Math.min(1, Math.abs(v) / range) * amp : 0.06
        pos.copy(at(i)); pos.y += h / 2
        size.set(CELL, h, CELL)
        mesh.setMatrixAt(i, m4.compose(pos, q, size))
        mesh.setColorAt(i, vals ? valueColor(v, range, c) : GREY)
      }
      mesh.instanceMatrix.needsUpdate = true
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
      mesh.computeBoundingSphere()
    }
    // bars stay well below the next floor (SmolLM2's 30 floors are packed closer)
    const ampMlp = Math.min(AMP_MLP, this.fh * 0.3), ampRes = Math.min(AMP_RES, this.fh * 0.15), ampHead = Math.min(1.6, this.fh * 0.4)
    if (this.embedMesh) fill(this.embedMesh, d.nEmbd, net.embed, shRes || scaleOf(net.embed), ampRes, i => this.residAt(-1, i))
    net.floors.forEach((f, l) => {
      const fm = this.floors[l]
      if (!fm) return
      fill(fm.resid, d.nEmbd, f.resid, shRes || scaleOf(f.resid), ampRes, i => this.residAt(l, i))
      if (fm.mlp) fill(fm.mlp, d.nInner, f.mlp, shMlp || scaleOf(f.mlp), ampMlp, i => this.neuronAt(l, i))
      for (let h = 0; h < d.nHead; h++) {
        const off = d.offHeads[l]?.[h]
        const v = f.heads ? f.heads[h] : 0
        const hh = f.heads && !off ? 0.15 + (v / shHead) * ampHead : 0.15
        pos.copy(this.headAt(l, h)); pos.y += hh / 2
        size.set(1, hh, 1)
        fm.heads.setMatrixAt(h, m4.compose(pos, q, size))
        fm.heads.setColorAt(h, !f.heads ? GREY : off ? COLORS.off : valueColor(v, shHead, c))
      }
      fm.heads.instanceMatrix.needsUpdate = true
      if (fm.heads.instanceColor) fm.heads.instanceColor.needsUpdate = true
      fm.heads.computeBoundingSphere()
    })

    this.redrawDynamic(d)

    // camera: the whole tower the first time; then, when following, slide up and down with the current block
    const cur = net.floors.findIndex(f => f.state === 'current')
    const at = cur >= 0 ? cur : net.op && net.op.kind !== 'embed' ? nLayer : -1
    if (flatChanged) this.flatCamera()
    else if (this.flat !== null) { /* the camera stays on the flat floor */ }
    else if (!this.framedOnce) { this.frameFloor(this.focus ?? at); this.framedOnce = true }
    else if (focusChanged && this.focus !== null) this.frameFloor(this.focus)
    else if (d.follow && at !== this.lastFloor && this.focus === null) this.slideTo(at)
    this.framedOnce = true
    this.lastFloor = at
    this.dirty = true
  }

  /** Frames, labels, roof, selection and links: rebuilt on every update (few objects). */
  private redrawDynamic(d: NetData) {
    for (const o of [...this.dyn.children]) {
      this.dyn.remove(o)
      o.traverse(x => { const m = x as THREE.Mesh; m.geometry?.dispose(); (m.material as THREE.Material | undefined)?.dispose?.() })
    }
    for (const o of [...this.labels.children]) { this.labels.remove(o); (o as unknown as { element?: HTMLElement }).element?.remove() }
    const t = tr().net3d
    const net = d.net
    const nLayer = net.floors.length
    const aw = this.hCols * 1.1, ad = Math.ceil(d.nHead / this.hCols) * 1.1
    const frame = (cx: number, y: number, w: number, dd: number, opacity: number) => {
      const l = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w, 0.05, dd)), new THREE.LineBasicMaterial({ color: YELLOW, transparent: true, opacity }))
      l.position.set(cx, y, 0)
      this.dyn.add(l)
    }
    const every = nLayer > 16 ? 3 : 1
    const compact = this.fh < 3
    // with a block focused, the floors above it are hidden: everything that sat on top moves down to it
    const topL = this.flat ?? this.focus ?? nLayer - 1
    const flat = this.flat
    this.parts = []
    this.roofLabel = null
    const curL = net.floors.findIndex(x => x.state === 'current')
    this.drawGlow(d, topL)
    if (flat !== null) { this.drawFlat(d, flat, frame); return }
    net.floors.forEach((f, l) => {
      if (l > topL) return
      const y = this.y(l)
      const isCur = f.state === 'current'
      if (isCur) {
        const part = f.part ?? 'attn'
        frame(this.xA, y, aw + 0.9, ad + 0.9, part === 'attn' ? 1 : 0.3)
        frame(0, y, this.rw + 0.7, this.rd + 0.7, part === 'resid' ? 1 : 0.3)
        frame(this.xM, y, this.mw + 0.7, this.md + 0.7, part === 'mlp' ? 1 : 0.3)
        // the current op's name, in front of its part
        const at = new THREE.Vector3(part === 'attn' ? this.xA : part === 'resid' ? 0 : this.xM, y + 0.3, (part === 'attn' ? ad : part === 'resid' ? this.rd : this.md) / 2 + 1.6)
        this.label(`▶ ${d.opTitle}`, 'kv3d-sheet on', at)
      }
      const nearCur = every > 1 && curL >= 0 && Math.abs(l - curL) === 1
      // on packed floors the top block's label would sit on the part names above it, so it follows the every-3rd rule
      const isTop = l === topL && (!compact || this.focus !== null)
      if ((l % every === 0 && !nearCur) || isCur || isTop) {
        const cls = 'kv3d-sheet kv3d-blk' + (isCur ? ' on' : f.state === 'pending' ? ' off' : '') + (this.focus === l ? ' focus' : '')
        const o = this.label(t.block(l), cls, new THREE.Vector3(this.xA - aw / 2 - 3, y + 0.2, 0))
        // the label is a button: it shows only the floors up to this block (and back); the pointer does not reach the scene
        o.element.title = this.focus === l ? t.unfocusTip : t.focusTip
        o.element.addEventListener('pointerdown', e => e.stopPropagation())
        o.element.addEventListener('click', e => { e.stopPropagation(); this.onBlockLabel(l) })
      }
    })
    this.label(t.embedFloor, 'kv3d-sheet' + (net.embed ? '' : ' off'), new THREE.Vector3(0, this.y(-1) - 0.4, this.rd / 2 + 1.2))
    if (net.op?.kind === 'embed') frame(0, this.y(-1), this.rw + 0.7, this.rd + 0.7, 1)
    // the residual stream runs up through the floors: four faint vertical lines at the corners of its grid
    const vpts: THREE.Vector3[] = []
    const [rc, rr] = [this.rCols, Math.ceil(d.nEmbd / this.rCols)]
    for (const i of [0, rc - 1, rc * (rr - 1), d.nEmbd - 1]) {
      const p = this.residAt(-1, Math.min(i, d.nEmbd - 1))
      vpts.push(p.clone(), p.clone().setY(this.y(topL)))
    }
    this.dyn.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(vpts), new THREE.LineBasicMaterial({ color: 0x5a6a86, transparent: true, opacity: 0.35 })))
    // part names above the top floor (left out while a block is focused: seen close up they cover its label)
    if (this.focus === null) {
      const top = this.y(topL) + 1.9
      const part = (long: string, short: string, x: number) => this.parts.push({ obj: this.label(long, 'kv3d-sheet', new THREE.Vector3(x, top, 0)), long, short })
      part(t.partAttn(d.nHead), t.partAttnShort, this.xA)
      part(t.partResid(d.nEmbd), t.partResidShort, 0)
      part(t.partMlp(d.nInner), t.partMlpShort, this.xM)
    }

    // roof: the next-token candidates as bars, left to right from the most likely, named in one list above them
    // (one label per bar crowds when the tower is seen whole); hidden while a block is focused
    if (this.focus === null) {
      const roof = this.roofY(nLayer)
      const cands = net.candidates
      if (cands) {
        let hMax = 0
        const lines: string[] = []
        cands.forEach((cd, k) => {
          const h = 0.2 + cd.p * 6
          hMax = Math.max(hMax, h)
          const chosen = net.chosen === cd.id
          const bar = new THREE.Mesh(new THREE.BoxGeometry(0.9, h, 0.9), new THREE.MeshLambertMaterial({ color: chosen || (net.chosen === null && k === 0) ? YELLOW : 0x7d8794 }))
          bar.position.set((k - (cands.length - 1) / 2) * 1.5, roof + h / 2, 0)
          this.dyn.add(bar)
          lines.push(`${k + 1}. ${d.candLabels[k] ?? ''}  ${(cd.p * 100).toFixed(cd.p < 0.1 ? 1 : 0)}%${chosen ? ' ✓' : ''}`)
        })
        const o = this.label(`${t.roofTitle}\n${lines.join('\n')}`, 'kv3d-sheet kv3d-roof', new THREE.Vector3(0, roof + hMax + 0.6, 0))
        o.center.set(0.5, 1) // grow upwards from just above the bars
        this.roofLabel = o
      } else this.label(t.roofWait, 'kv3d-sheet off', new THREE.Vector3(0, roof, 0))
      if (net.op && net.op.layer < 0 && net.op.kind !== 'embed') frame(0, roof - 0.5, 8.5, 2.4, 1)
    }

    // connections: one set per neuron, inputs from the residual stream entering the block (the floor below),
    // outputs into this block's stream. The selection uses red/blue by sign, a pin its own colour.
    const drawLinks = (L: NeuronLinks, color: THREE.Color | null) => {
      const p = this.neuronAt(L.layer, L.neuron)
      const maxIn = Math.max(1e-9, ...L.inputs.map(x => Math.abs(x.contrib)))
      const maxOut = Math.max(1e-9, ...L.outputs.map(x => Math.abs(x.contrib)))
      const pts: number[] = [], cols: number[] = []
      const add = (a: THREE.Vector3, b: THREE.Vector3, v: number, max: number) => {
        pts.push(a.x, a.y, a.z, b.x, b.y, b.z)
        const k = 0.35 + 0.65 * Math.min(1, Math.abs(v) / max)
        const col = (color ?? (v >= 0 ? POS : NEG)).clone().multiplyScalar(k)
        cols.push(col.r, col.g, col.b, col.r, col.g, col.b)
      }
      // inputs arrive at and outputs leave from the top of the neuron's own bar, so the light comes out of the bar
      const top = p.clone().setY(this.barTop(L.layer, L.neuron))
      for (const x of L.inputs) add(this.residAt(L.layer - 1, x.dim).setY(this.y(L.layer - 1) + 0.1), top, x.contrib, maxIn)
      for (const x of L.outputs) add(top, this.residAt(L.layer, x.dim).setY(this.y(L.layer) + 0.1), x.contrib, maxOut)
      if (!pts.length) return
      const g = new THREE.BufferGeometry()
      g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
      g.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3))
      this.dyn.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false })))
    }
    // a ring at the foot of the bar and a thin stick standing just above its top (stickH above it)
    const marker = (l: number, n: number, ringColor: THREE.ColorRepresentation, stick: THREE.ColorRepresentation, above: number) => {
      const p = this.neuronAt(l, n)
      const stickH = this.barTop(l, n) - p.y + above
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.05, 8, 32), new THREE.MeshBasicMaterial({ color: ringColor }))
      ring.rotation.x = Math.PI / 2
      ring.position.copy(p).setY(p.y + 0.05)
      const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, stickH, 8), new THREE.MeshBasicMaterial({ color: stick }))
      pin.position.copy(p).setY(p.y + stickH / 2)
      this.dyn.add(ring, pin)
      return p
    }
    const L = d.links
    for (const pin of d.pins) {
      if (pin.layer > topL || (L && L.layer === pin.layer && L.neuron === pin.neuron)) continue
      const p = marker(pin.layer, pin.neuron, pin.color, pin.color, 0.35)
      if (pin.links) {
        drawLinks(pin.links, new THREE.Color(pin.color))
        const o = this.label(t.neuronTag(pin.neuron, pin.links.act === null ? '–' : fmt(pin.links.act)), 'kv3d-droplab kv3d-pinlab', p.clone().setY(this.barTop(pin.layer, pin.neuron) + 0.45))
        o.center.set(0.5, 1) // sits on the stick's tip
        o.element.style.borderColor = pin.color
      }
    }
    // the selected neuron
    if (L && L.layer <= topL) {
      const p = marker(L.layer, L.neuron, YELLOW, 0xffffff, 0.5)
      drawLinks(L, null)
      this.selLabel(d, L, p.clone().setY(this.barTop(L.layer, L.neuron) + 0.6)).center.set(0.5, 1)
    }
    // 2D Select: a button on the far right corner of the focused or selected block's MLP neurons
    const fa = d.flatAt
    if (fa !== null && fa >= 0 && fa <= topL) {
      const o = this.label(t.flatBtn, 'kv3d-flatbtn', new THREE.Vector3(this.xM + this.mw / 2, this.y(fa) + 0.4, -this.md / 2))
      o.center.set(0, 1)
      o.element.title = t.flatTip(fa)
      o.element.addEventListener('pointerdown', e => e.stopPropagation())
      o.element.addEventListener('click', e => { e.stopPropagation(); this.onFlat(fa) })
    }
  }

  /** 2D Select: the one floor left, seen from above. Its rows are numbered so a neuron can be found by its id. */
  private drawFlat(d: NetData, l: number, frame: (cx: number, y: number, w: number, dd: number, opacity: number) => void) {
    const t = tr().net3d
    const y = this.y(l)
    frame(this.xM, y, this.mw + 0.7, this.md + 0.7, 0.8)
    const o = this.label(t.flatTitle(l), 'kv3d-sheet on', new THREE.Vector3(this.xM, y, -this.md / 2 - 0.5))
    o.center.set(0.5, 1)
    // the first neuron of every 4th row (and the last row), left of the grid
    const rows = Math.ceil(d.nInner / this.mCols)
    for (let r = 0; r < rows; r += 4) this.label(`#${r * this.mCols}`, 'kv3d-sheet kv3d-rowno', this.neuronAt(l, r * this.mCols).setX(this.xM - this.mw / 2 - 0.25)).center.set(1, 0.5)
    const ring = (n: number, color: THREE.ColorRepresentation, r = 0.2) => {
      const m = new THREE.Mesh(new THREE.TorusGeometry(r, 0.04, 8, 32), new THREE.MeshBasicMaterial({ color }))
      m.rotation.x = Math.PI / 2
      m.position.copy(this.neuronAt(l, n)).setY(y + 1.2)
      this.dyn.add(m)
    }
    for (const pin of d.pins) if (pin.layer === l) ring(pin.neuron, pin.color)
    if (d.links && d.links.layer === l) {
      ring(d.links.neuron, YELLOW, 0.26)
      const p = this.neuronAt(l, d.links.neuron)
      this.selLabel(d, d.links, p.setY(y + 1.2).setZ(p.z - 0.4)).center.set(0.5, 1)
    }
  }

  /**
   * Most active neurons: a glow laid over the top bars (the same box, no bigger) of every computed block, brighter for a higher rank
   * (the 1st most, the last barely). All shells are one instanced, additive mesh, so even 30 floors cost one draw.
   * The block shown in the card also gets the ranks on top, and its row under the mouse glows brightest.
   */
  private drawGlow(d: NetData, topL: number) {
    const g = d.glow
    if (!g) return
    const floors = g.floors.filter(f => f.layer <= topL && this.floorShown(f.layer) && this.floors[f.layer]?.mlp)
    // a row of the card below the lit ones still lights its bar while the mouse is on it
    const hot = g.hot
    const extra = hot && floors.some(f => f.layer === g.card && !f.neurons.includes(hot.neuron)) ? 1 : 0
    const n = floors.reduce((a, f) => a + f.neurons.length, 0) + extra
    if (!n) return
    const shells = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }), n)
    shells.renderOrder = 2
    const m4 = new THREE.Matrix4(), pos = new THREE.Vector3(), q = new THREE.Quaternion(), size = new THREE.Vector3(), c = new THREE.Color()
    const flat = this.flat !== null
    let at = 0
    for (const f of floors) {
      const mesh = this.floors[f.layer].mlp
      if (!mesh) continue
      const card = f.layer === g.card
      const list = card && extra ? [...f.neurons, hot!.neuron] : f.neurons
      list.forEach((nr, k) => {
        mesh.getMatrixAt(nr, m4)
        m4.decompose(pos, q, size)
        const hot = card && g.hot?.neuron === nr
        const k01 = Math.min(1, f.neurons.length > 1 ? k / (f.neurons.length - 1) : 0)
        // exactly the bar's own box, never bigger: the light sits on the bar's faces (pulled forward in depth so it
        // does not flicker against them) and the rank shows only in how bright it is
        shells.setMatrixAt(at, m4)
        // additive: a darker colour is a fainter light
        shells.setColorAt(at, c.set(GLOW).multiplyScalar(hot ? 1 : 0.8 - 0.68 * k01))
        at++
        if (!card) return
        // the rank, just above the bar (in 2D Select the bars point at the camera: beside their foot instead, which
        // stays next to the cell however tall the bar is)
        const p = flat ? pos.clone().setY(pos.y - size.y / 2 + 0.1).setX(pos.x + 0.5) : pos.clone().setY(pos.y + size.y / 2 + 0.35)
        const o = this.label(String(hot ? g.hot!.rank : k + 1), 'kv3d-glowrank' + (hot ? ' hot' : ''), p)
        if (!hot) o.element.style.opacity = String(1 - 0.55 * k01)
        if (flat) o.center.set(0, 0.5)
      })
    }
    shells.instanceMatrix.needsUpdate = true
    if (shells.instanceColor) shells.instanceColor.needsUpdate = true
    shells.computeBoundingSphere()
    this.dyn.add(shells)
  }

  /** The selected neuron's label, with a button that pins it there (or takes its pin off) without leaving the tower. */
  private selLabel(d: NetData, L: NeuronLinks, at: THREE.Vector3) {
    const t = tr().net3d
    const o = this.label(t.neuronTag(L.neuron, L.act === null ? '–' : fmt(L.act)), 'kv3d-droplab kv3d-selpop', at)
    const b = this.host.ownerDocument.createElement('button')
    b.type = 'button'
    b.className = 'kv3d-selpin' + (d.selPin === 'on' ? ' on' : '')
    b.textContent = d.selPin === 'on' ? t.popUnpin : t.popPin
    b.title = d.selPin === 'full' ? t.pinFull(PIN_MAX) : d.selPin === 'on' ? t.unpin : t.pinTip
    // the pointer stays on the button: a press here must not start a camera drag or pick what is behind it
    b.addEventListener('pointerdown', e => e.stopPropagation())
    b.addEventListener('pointerup', e => e.stopPropagation())
    b.addEventListener('click', e => { e.stopPropagation(); this.onSelPin() })
    o.element.append(' ', b)
    return o
  }

  /** Into 2D Select: fly to straight above the flat floor's neurons (the floor seems to turn to face you); back: the saved 3D camera. */
  private flatCamera() {
    const goTo = (pos: THREE.Vector3, target: THREE.Vector3) => {
      const p0 = this.camera.position.clone(), t0 = this.controls.target.clone()
      this.animate(700, k => {
        this.controls.target.copy(t0.clone().lerp(target, k))
        this.camera.position.copy(p0.clone().lerp(pos, k))
      })
    }
    if (this.flat === null) {
      this.controls.enableRotate = true
      if (this.saved3d) goTo(this.saved3d.pos, this.saved3d.target)
      this.saved3d = null
      return
    }
    if (!this.saved3d) this.saved3d = { pos: this.camera.position.clone(), target: this.controls.target.clone() }
    this.controls.enableRotate = false
    // fit the grid inside the canvas, leaving pixels for what is drawn around it: the Back to 3D button and the
    // floor's title above, the row numbers on the left, a small margin elsewhere
    const wpx = Math.max(1, this.host.clientWidth), hpx = Math.max(1, this.host.clientHeight)
    const top = 84, bottom = 14, left = 56, right = 14
    const tv = Math.tan(((this.camera.fov * Math.PI) / 180) / 2), th = tv * this.camera.aspect
    const gw = this.mw + 0.5, gd = this.md + 0.5
    const dist = Math.max(gd / (2 * tv * (1 - (top + bottom) / hpx)), gw / (2 * th * (1 - (left + right) / wpx)))
    // the bars stand up to the camera: measure from their tops so the nearest ones fit too
    const yTop = this.y(this.flat) + Math.min(AMP_MLP, this.fh * 0.3)
    const viewH = 2 * dist * tv, viewW = 2 * dist * th
    // move the grid's centre to the centre of the free area (screen up is −z, screen right is +x)
    const target = new THREE.Vector3(this.xM - ((left - right) / 2 / wpx) * viewW, yTop, -((top - bottom) / 2 / hpx) * viewH)
    goTo(target.clone().add(new THREE.Vector3(0, dist, 0.02)), target)
  }

  /** In 2D Select a click picks the grid cell under the mouse, gaps between the bars included. */
  protected pickRay(ray: THREE.Ray): Hit | null | undefined {
    const d = this.data
    if (this.flat === null || !d) return undefined
    const p = ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -(this.y(this.flat) + 0.3)), new THREE.Vector3())
    if (!p) return null
    const c = Math.floor((p.x - (this.xM - this.mw / 2)) / PITCH), r = Math.floor((p.z + this.md / 2) / PITCH)
    const i = r * this.mCols + c
    return c >= 0 && c < this.mCols && r >= 0 && i < d.nInner ? { pos: i, sheet: this.flat, col: PART_CODE.mlp } : null
  }

  /** The candidate list fades out where it would sit under the title and description drawn over the stage. */
  private fadeRoof() {
    const el = this.roofLabel?.element
    const title = this.host.parentElement?.querySelector('.kv3d-title')
    if (!el || !title || !this.roofLabel) return
    // where the list will be: its bottom edge is at the projected anchor, its height is known from the last frame
    const v = this.roofLabel.position.clone().project(this.camera)
    const hr = this.host.getBoundingClientRect()
    const top = hr.top + ((1 - v.y) / 2) * hr.height - el.offsetHeight
    el.style.opacity = top < title.getBoundingClientRect().bottom - 8 ? '0.12' : ''
  }

  /** The column names: full when there is room between them, short when the tower is far, hidden when even those collide. */
  protected beforeLabels() {
    // the base class draws a first frame from its constructor, before these fields exist
    if (!this.parts) return
    this.fadeRoof()
    if (this.parts.length < 2) return
    const w = this.host.clientWidth, h = this.host.clientHeight
    const v = new THREE.Vector3()
    const at = this.parts.map(p => { v.copy(p.obj.position).project(this.camera); return { x: ((v.x + 1) / 2) * w, y: ((1 - v.y) / 2) * h } })
    // the labels are monospace: about 7 px per character, 12 px for CJK ones
    const width = (s: string) => [...s].reduce((a, c) => a + (c.charCodeAt(0) > 0x2e80 ? 12 : 7), 0) + 8
    const fits = (texts: string[]) => at.every((a, i) => at.every((b, j) => j <= i || Math.abs(a.y - b.y) > 16 || Math.abs(a.x - b.x) > (width(texts[i]) + width(texts[j])) / 2 + 6))
    const long = this.parts.map(p => p.long), short = this.parts.map(p => p.short)
    const texts = fits(long) ? long : fits(short) ? short : null
    this.parts.forEach((p, i) => {
      p.obj.visible = texts !== null
      if (texts && p.obj.element.textContent !== texts[i]) p.obj.element.textContent = texts[i]
    })
  }

  private center(y: number) { return new THREE.Vector3((this.xA - this.hCols * 0.55 + this.xM + this.mw / 2) / 2 - 2, y, 0) }
  private dir = new THREE.Vector3(0.42, 0.42, 0.8).normalize()

  /** The whole tower. */
  private frameAll() {
    const d = this.data
    if (!d) return
    const nLayer = d.net.floors.length
    // room above the roof for the candidate list
    const h = this.roofY(nLayer) + 4.5
    const vfov = (this.camera.fov * Math.PI) / 180
    const dist = Math.max(this.fitDistance(this.halfWidth(), 0.95), (h * 0.56) / Math.tan(vfov / 2))
    // a little above the middle: the title covers the top of the stage
    const target = this.center(h * 0.56)
    this.look(target.clone().addScaledVector(this.dir, dist), target)
  }

  // half the width of a floor, with room for the block labels on the left
  private halfWidth() { return (this.xM + this.mw / 2 - this.xA + this.hCols * 0.55) / 2 + 3.5 }
  /** Where the camera looks when it is on floor l: a little above it, so the finished floors below stay in view. */
  private floorTarget(l: number) { return this.center(this.y(l) + this.fh * 0.35) }

  /** Close enough that a floor fills the width, on floor l. */
  private frameFloor(l: number) {
    const target = this.floorTarget(l)
    this.look(target.clone().addScaledVector(this.dir, this.fitDistance(this.halfWidth(), 0.9)), target)
  }

  /** Keep the user's angle and distance, move up or down to floor l. */
  private slideTo(l: number) {
    const target = this.controls.target.clone()
    const off = this.camera.position.clone().sub(target)
    const goal = this.floorTarget(l)
    const from = target.clone()
    this.animate(400, k => {
      const t2 = from.clone().lerp(goal, k)
      this.controls.target.copy(t2)
      this.camera.position.copy(t2.clone().add(off))
    })
  }

  view(v: 'front' | 'side' | 'top') {
    const d = this.data
    if (!d) return
    const nLayer = d.net.floors.length
    const cur = d.net.floors.findIndex(f => f.state === 'current')
    if (v === 'front' && this.focus === null) { this.frameAll(); return }
    if (v === 'front') { this.frameFloor(this.focus!); return }
    const dist = this.fitDistance(this.halfWidth(), 0.95)
    if (v === 'side') { const target = this.center(this.y(this.focus ?? Math.max(0, cur))); this.look(target.clone().add(new THREE.Vector3(0, 2, dist)), target); return }
    // from above only the highest floor shown can be seen: look at it (the focused block, or the top of the tower)
    const l = this.focus ?? nLayer - 1
    const target = this.center(this.y(l))
    this.look(target.clone().add(new THREE.Vector3(0, dist, 0.5)), target)
  }

  protected tipText(hit: Hit): string {
    const d = this.data
    if (!d || hit.sheet === undefined) return ''
    const t = tr().net3d
    const l = hit.sheet
    if (l < 0) return `${t.embedFloor}\n${t.dimLine(hit.pos, d.net.embed ? fmt(d.net.embed[hit.pos]) : '–')}`
    const f = d.net.floors[l]
    if (!f) return ''
    if (hit.col === PART_CODE.attn) {
      const off = d.offHeads[l]?.[hit.pos]
      return `${t.block(l)} · ${t.headTip(hit.pos)}\n${off ? t.headOff : t.headSize(f.heads ? fmt(f.heads[hit.pos]) : '–')}`
    }
    if (hit.col === PART_CODE.resid) return `${t.block(l)} · ${t.residTip(f.residHalf)}\n${t.dimLine(hit.pos, f.resid ? fmt(f.resid[hit.pos]) : '–')}`
    return `${t.block(l)} · ${t.neuronTip(hit.pos)}\n${t.valueLine(f.mlp ? fmt(f.mlp[hit.pos]) : '–')}`
  }

  /** On an MLP neuron, the mouse and key controls, kept out of the tooltip itself. */
  protected tipHint(hit: Hit): string {
    if (hit.sheet === undefined || hit.sheet < 0 || hit.col !== PART_CODE.mlp) return ''
    const t = tr().net3d
    return `${t.clickLinks}\n${t.clickPin}`.replace(/ · /g, '\n')
  }
}
