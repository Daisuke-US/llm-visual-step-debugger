// Filter view ① Tower: the forward pass of one token as a coffee dripper. Each block's output is a cloth
// (a heatmap with height), stacked from Embedding at the top to Final norm at the bottom. The block being
// computed shows the Debugger's current op instead, framed in yellow. A drop (the next token) sits on that
// cloth; under the tower the candidates hang as drops sized by probability, and the chosen one falls into
// a glass latte mug (the jar) that holds the text so far. Clicking the current cloth opens Focus (handled by the page).

import * as THREE from 'three'
import { Scene3D, type Hit } from './scene3d'
import { cloth, cellAt, frame, drop, colSpan } from './filterCloth'
import type { Tower } from '../../engine/filter3d'
import { fmt } from '../Heatmap'
import { tr } from '../i18n'
import { signed } from '../FilterEffect'
import { NEGLIGIBLE } from '../../engine/filterEffect'

/**
 * How the camera follows the drop (like a game camera following a character):
 * - smooth: from the front, gliding continuously with a slight lag; frames the drop, the blocks above and the next one
 * - chase: close behind and above the drop, trailing it as it moves across and down the cloths
 * - wide: farther away, and only moves when the drop leaves the middle of the picture (a dead zone)
 * - orbit: from the front, slowly turning around the tower as the drop goes down
 * - cinema: like a film. A telephoto lens and a hard cut (the page fades through black and shows letterbox bars and
 *   a caption) to a new shot at every block: low angle looking up, crane from above, sweeping side dolly or push-in
 *   on the drop, each moving slowly while it lasts, and a slow reveal of the jar at the end
 */
export type FollowMode = 'smooth' | 'chase' | 'wide' | 'orbit' | 'cinema'
export const FOLLOW_MODES: FollowMode[] = ['smooth', 'chase', 'wide', 'orbit', 'cinema']

export interface TowerData {
  tower: Tower
  /** label of every token in the context */
  labels: string[]
  /** title of the op shown on each sheet (null for pending sheets) */
  opTitles: (string | null)[]
  /** labels of the candidates (same order as tower.candidates) */
  candLabels: string[]
  /** generated text so far (in the jar) */
  jarText: string
  /** tokens generated so far (fills the jar) */
  generated: number
  sharedScale: boolean
  animate: boolean
  selected: { sheet: number; row: number; col: number } | null
  /** colour by effect: each part's score for the output word (null = colour by value) */
  effects?: { embed: number; attn: number[]; mlp: number[]; steer: number } | null
  /** routes of earlier tokens (oldest first), drawn faintly; empty when hidden */
  pastRoutes: RoutePoint[][]
}

/** One spot of a drop's route: a sheet, the token read most there and the dimension changed most. */
export interface RoutePoint { sheet: number; token: number; dim: number }

const W = 8
const D = 3.2
const AMP = 0.5
const AMP_CUR = 0.85
const NEAR = 2

export class FilterTowerScene extends Scene3D {
  private data: TowerData | null = null
  private ys: number[] = []
  private follow = true
  private mode: FollowMode = 'smooth'
  /** the drop as drawn now (it moves while animating), for the chase camera */
  private dropMesh: THREE.Object3D | null = null
  /** cinematic: the block the current shot is on, and when the shot began */
  private shot = { sheet: -1, start: 0 }
  /** a new cinematic shot was chosen: cut to it on the next frame */
  private cutPending = false
  /** told when the cinematic camera cuts to a new shot (the page fades through black and shows a caption) */
  onCut: ((sheet: number) => void) | null = null
  /** dead-zone centre of the wide camera */
  private wideY: number | null = null
  /** follow continuously (tick); false while animations are off */
  private smoothFollow = true
  /** told when following starts or stops, so the page can show it on the Follow button */
  onFollowChange: ((on: boolean) => void) | null = null
  /** camera view when the user started a drag, to tell a real move from a click */
  private dragFrom: string | null = null
  /** the user moved the camera: following waits until the next step (Follow itself stays on) */
  private paused = false
  private lastDrop = -1
  private lastPos: THREE.Vector3 | null = null
  private framedOnce = false
  /** the user locked the camera: steps and new tokens never move it */
  private locked = false
  /** while locked: the camera stays put but turns to look at the drop */
  private aim = false
  /** where the drop is now (or the coffee surface in the cup once the token is chosen) */
  private dropAt: THREE.Vector3 | null = null
  /** called when the user moves a locked camera, so the page can save the view */
  onLockedMove: (() => void) | null = null

  constructor(host: HTMLElement, onPick: (hit: Hit | null) => void) {
    super(host, onPick)
    this.labelSlant = 35
    // Only the Follow button turns following on or off. When the user drags or zooms, the camera is theirs until the
    // next step, then following picks up again smoothly.
    this.controls.addEventListener('start', () => { this.stopGlide(); this.dragFrom = JSON.stringify(this.getView()) })
    this.controls.addEventListener('change', () => {
      if (this.dragFrom !== null && JSON.stringify(this.getView()) !== this.dragFrom) this.paused = true
    })
    this.controls.addEventListener('end', () => { this.dragFrom = null; if (this.locked) this.onLockedMove?.() })
  }

  update(d: TowerData) {
    const prev = this.data
    this.data = d
    // a new step: a camera the user moved goes back to following (when Follow is on); so does switching the colouring
    if (prev && (prev.tower !== d.tower || !!prev.effects !== !!d.effects) && this.dragFrom === null) this.paused = false
    this.clear()
    const sheets = d.tower.sheets
    const cur = Math.min(d.tower.dropAt, sheets.length - 1)
    // even spacing, the same at every step, so the tower stays still and the camera travels down it (a long model gets
    // a tighter gap so the tower stays short enough to frame)
    const gap = Math.max(1.3, Math.min(1.9, 30 / Math.max(1, sheets.length - 1)))
    this.ys = sheets.map((_, i) => -i * gap)
    // colouring by effect: each block's score for the output word (null = colour by value)
    const eff = d.effects ?? null
    const effOf = (layer: number): number | null => !eff ? null : layer < 0 ? eff.embed : layer < eff.attn.length ? eff.attn[layer] + eff.mlp[layer] : null
    let effMax = 0
    if (eff) for (const s of sheets) { const v = effOf(s.layer); if (v !== null) effMax = Math.max(effMax, Math.abs(v)) }
    let shared = 0
    if (d.sharedScale) for (const s of sheets) if (s.grid && s.state === 'done') shared = Math.max(shared, s.grid.range)

    sheets.forEach((s, i) => {
      const yy = this.ys[i]
      const near = Math.abs(i - cur) <= NEAR
      const isCur = s.state === 'current'
      const grp = new THREE.Group()
      grp.position.y = yy
      this.content.add(grp)
      const ev = effOf(s.layer)
      const tint = ev === null || !effMax ? undefined : ev / effMax
      if (s.grid) {
        const range = d.sharedScale && shared > 0 && !isCur ? shared : s.grid.range
        const opacity = tint !== undefined ? (Math.abs(tint) < NEGLIGIBLE ? 0.35 : 0.95) : isCur ? 1 : near ? 0.9 : 0.55
        const m = cloth(s.grid, { width: W, depth: D, amp: isCur ? AMP_CUR : AMP, range, opacity, markLast: true, dim: eff ? 0 : isCur ? 0 : near ? 0.15 : 0.45, tint, negligible: NEGLIGIBLE })
        grp.add(m)
        const g = s.grid
        this.pickable(m, (_id, at) => { const c = cellAt(m, at.point, g, W, D); return { pos: g.firstRow + c.row, sheet: i, col: c.col } })
      }
      grp.add(frame(W, D, isCur ? 0xffbf3c : s.state === 'done' ? 0x5a6a86 : 0x2a3550, isCur ? 1 : 0.8))
      if (isCur) { const f2 = frame(W + 0.22, D + 0.22, 0xffbf3c, 0.7); f2.position.y = -0.02; grp.add(f2) }
      if (eff) {
        // every sheet: its name and the scores of its attention (A) and MLP (M)
        const parts = s.layer < 0 ? signed(eff.embed) : s.layer < eff.attn.length ? `A ${signed(eff.attn[s.layer])} · M ${signed(eff.mlp[s.layer])}` : ''
        const cls = tint === undefined ? '' : Math.abs(tint) < NEGLIGIBLE ? ' none' : tint > 0 ? ' up' : ' down'
        this.label(parts ? `${s.label}   ${parts}` : s.label, 'kv3d-sheet eff' + cls, new THREE.Vector3(W / 2 + 1.4, yy + 0.2, D / 2))
      } else if (near || i === 0 || i === sheets.length - 1 || i % 4 === 0) {
        const t = s.state === 'done' ? `${s.label} ✓` : isCur ? (d.opTitles[i] && d.opTitles[i] !== s.label ? `${s.label} ▶ ${d.opTitles[i]}` : `▶ ${s.label}`) : s.label
        this.label(t, 'kv3d-sheet' + (isCur ? ' on' : s.state === 'pending' ? ' off' : ''), new THREE.Vector3(W / 2 + 1.0, yy + 0.2, 0))
      }
    })

    // token labels along the front edge of the current sheet
    const cs = sheets[cur]
    if (cs?.grid) {
      const g = cs.grid
      for (let r = 0; r < g.rows; r++) {
        const x = -W / 2 + (r + 0.5) * (W / g.rows)
        this.tokenLabel(d.labels[g.firstRow + r] ?? '', r === g.rows - 1 ? 'new' : '', new THREE.Vector3(x, this.ys[cur] - 0.1, D / 2 + 0.25), r === g.rows - 1)
      }
      if (g.firstRow > 0) this.label(tr().filter.earlier(g.firstRow), 'kv3d-sheet off', new THREE.Vector3(-W / 2 - 0.3, this.ys[cur], D / 2))
    }

    // the drop and its trail, on the newest token's column; on a cloth with values it lands on the peak of
    // that column (the dimension, or for attention the cached token, where the new token reacts most)
    const lastX = cs?.grid ? -W / 2 + (cs.grid.rows - 0.5) * (W / cs.grid.rows) : W / 2 - 0.4
    const top = this.ys[0] + 1.6
    const pos = new THREE.Vector3(lastX, this.ys[cur] + AMP_CUR + 0.9, D / 2 - 0.2)
    const g = cs?.grid
    if (g) {
      const isCur = cs.state === 'current'
      const range = d.sharedScale && shared > 0 && !isCur ? shared : g.range
      const amp = isCur ? AMP_CUR : AMP
      pos.z = -D / 2 + (g.cols > 1 ? (g.peak.col / (g.cols - 1)) * D : D / 2)
      pos.y = this.ys[cur] + Math.max(0, Math.max(-1, Math.min(1, g.peak.value / range)) * amp) + 0.3
    }
    // the route: through the spot of every finished sheet (where the newest token reacted most), then to the drop.
    // Drawn over the cloths (no depth test) so it is never hidden.
    const spotAt = (sp: RoutePoint): THREE.Vector3 | null => {
      // a pending sheet has no cloth yet: place the spot on the layout of the current cloth, at the sheet's height
      const own = sheets[sp.sheet]?.grid ?? null
      const sg = own ?? cs?.grid ?? null
      if (!sg || sp.sheet >= this.ys.length) return null
      const r = sp.token - sg.firstRow
      const x = r >= 0 ? -W / 2 + (r + 0.5) * (W / sg.rows) : -W / 2 - 0.15
      let c = sg.cols - 1
      for (let k = 0; k < sg.cols; k++) if (Math.floor(((k + 1) * sg.colsFull) / sg.cols) > sp.dim) { c = k; break }
      const z = -D / 2 + (sg.cols > 1 ? (c / (sg.cols - 1)) * D : D / 2)
      const isCur = sheets[sp.sheet].state === 'current'
      const range = d.sharedScale && shared > 0 && !isCur ? shared : sg.range
      const v = own && r >= 0 ? sg.data[r * sg.cols + c] : 0
      return new THREE.Vector3(x, this.ys[sp.sheet] + Math.max(0, Math.max(-1, Math.min(1, v / range)) * (isCur ? AMP_CUR : AMP)) + 0.12, z)
    }
    const line = (pts: THREE.Vector3[], color: number, opacity: number, radius: number) => {
      for (let k = 0; k < pts.length - 1; k++) {
        const a = pts[k], b = pts[k + 1]
        if (a.distanceTo(b) < 1e-3) continue
        const tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(a, b), 1, radius, 6), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false }))
        tube.renderOrder = 5
        this.content.add(tube)
      }
    }
    d.pastRoutes.forEach((r, k) => {
      const pts = r.map(spotAt).filter((p): p is THREE.Vector3 => !!p)
      if (pts.length > 1) line(pts, 0x8fb8ff, 0.3 + 0.12 * (k + 3 - d.pastRoutes.length), 0.025)
    })
    const route: THREE.Vector3[] = []
    sheets.forEach((s, i) => {
      if (i >= cur || !s.spot) return
      const p = spotAt({ sheet: i, token: s.spot.token, dim: s.spot.dim })
      if (!p) return
      route.push(p)
      const near = Math.abs(i - cur) <= NEAR
      const dot = new THREE.Mesh(new THREE.SphereGeometry(near ? 0.12 : 0.09, 16, 12), new THREE.MeshBasicMaterial({ color: 0xff7a3c, depthTest: false }))
      dot.position.copy(p)
      dot.renderOrder = 6
      this.content.add(dot)
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.17, 0.23, 24), new THREE.MeshBasicMaterial({ color: 0xffbf3c, transparent: true, opacity: 0.7, side: THREE.DoubleSide, depthTest: false }))
      ring.rotation.x = -Math.PI / 2
      ring.position.set(p.x, p.y - 0.05, p.z)
      ring.renderOrder = 6
      this.content.add(ring)
    })
    const first = route[0] ?? pos
    line([new THREE.Vector3(first.x, top, first.z), ...route, pos.clone()], 0xffbf3c, 0.85, 0.035)
    const dr = drop(0.26, 0xffc15e, 0.6)
    dr.position.copy(pos)
    this.dropMesh = dr
    if (d.tower.chosen === null) {
      this.content.add(dr)
      if (g && g.peak.value !== 0) {
        const what = g.keys ? `→ ${(d.labels[g.peak.full] ?? '').trim() || '·'}` : `#${g.peak.full}`
        // the drop sits on the newest (rightmost) token, next to the block names: the tag ends at the drop and
        // extends to the left, over the cloth, so it never covers a block name
        const tag = this.label(`${what} · ${fmt(g.peak.value)}`, 'kv3d-droplab', new THREE.Vector3(pos.x - 0.25, pos.y + 0.75, pos.z))
        tag.center.set(1, 0.5)
      }
    }
    const from = this.lastPos
    if (d.animate && prev && from && !from.equals(pos) && Math.abs(this.lastDrop - cur) <= 1) {
      const start = from.clone()
      this.animate(350, t => { dr.position.lerpVectors(start, pos, t) })
    }
    this.lastPos = pos.clone()
    this.dropAt = pos.clone()
    this.lastDrop = cur

    // candidates under the tower, then the jar
    const yLast = this.ys[this.ys.length - 1]
    const candY = yLast - 2.1
    const cands = d.tower.candidates
    if (cands) {
      const n = cands.length
      cands.forEach((c, k) => {
        const x = -W / 2 + ((k + 0.5) / n) * W
        const chosen = d.tower.chosen === c.id
        const m = drop(0.12 + 0.42 * Math.sqrt(c.p), chosen || (d.tower.chosen === null && k === 0) ? 0xffc15e : 0x7d8794)
        m.position.set(x, candY, D / 2 - 0.2)
        if (!chosen) this.content.add(m)
        this.label(`${d.candLabels[k] ?? ''}\n${(c.p * 100).toFixed(c.p < 0.1 ? 1 : 0)}%${k === 5 ? tr().filter.sampled : ''}`, 'kv3d-cand' + (chosen ? ' on' : ''), new THREE.Vector3(x, candY - 0.75, D / 2 - 0.2))
      })
    }
    const jarY = candY - 4.4
    const jx = 0, jz = D / 2 - 0.2, R = 1.5, H = 2.3
    const fill = Math.min(0.85, 0.12 + d.generated * 0.025)
    this.content.add(glassMug(R, H, fill, jx, jarY, jz))
    if (d.tower.chosen !== null) {
      // the chosen drop falls from its place among the candidates, touches the coffee and is swallowed by it, and the
      // ripples it makes spread and settle back into a calm surface
      const surf = jarY + coffeeTop(H, fill)
      const r = 0.3
      const touch = surf + r
      const m = drop(r, 0xffc15e)
      m.position.set(jx, touch, jz)
      m.visible = false
      this.dropMesh = m
      this.dropAt = new THREE.Vector3(jx, surf, jz)
      this.content.add(m)
      const rings = [0, 1, 2].map(() => {
        const mat = new THREE.MeshBasicMaterial({ color: 0xfff0d8, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false })
        const ring = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.29, 48), mat)
        ring.rotation.x = -Math.PI / 2
        ring.position.set(jx, surf + 0.012, jz)
        this.content.add(ring)
        return { ring, mat }
      })
      if (d.animate && cands) {
        const k = cands.findIndex(c => c.id === d.tower.chosen)
        const sx = -W / 2 + ((k + 0.5) / cands.length) * W
        m.visible = true
        m.position.set(sx, candY, jz)
        // phases (fractions of the whole): fall with gravity, then sink while shrinking until the tip is under the
        // surface, ripples from the touch on; animate() hands over eased progress, so undo the easing first
        const FALL = 0.36, SINK = 0.18
        this.animate(2600, e => {
          const u = 1 - Math.cbrt(1 - e)
          if (u < FALL) {
            const a = u / FALL
            m.position.set(sx + (jx - sx) * Math.min(1, a * 1.6), candY + (touch - candY) * a * a, jz)
            m.scale.setScalar(1)
          } else {
            const b = Math.min(1, (u - FALL) / SINK)
            const sc = 1 - b
            // the bottom goes into the coffee first and the tip last; the drop shrinks as it sinks, so it never
            // reaches the bottom of a shallow cup, and is gone once the tip is under
            m.scale.setScalar(Math.max(0.001, sc))
            m.position.set(jx, surf + r * sc * (1 - 2.7 * b), jz)
            m.visible = b < 1
          }
          rings.forEach(({ ring, mat }, i) => {
            const start = FALL + i * 0.1, span = 1 - FALL - 0.2
            const q = (u - start) / span
            if (q <= 0 || q >= 1) { mat.opacity = 0; return }
            ring.scale.setScalar(1 + (3.6 - i * 0.6) * q)
            mat.opacity = (0.7 - i * 0.18) * (1 - q) * Math.min(1, q * 6)
          })
        })
      }
    }
    this.label(d.jarText, 'kv3d-jar', new THREE.Vector3(jx, jarY - 1.6, jz))

    // selection pin
    const sel = d.selected
    if (sel && sheets[sel.sheet]?.grid) {
      const g = sheets[sel.sheet].grid!
      const r = sel.row - g.firstRow
      if (r >= 0 && r < g.rows) {
        const x = -W / 2 + (r + 0.5) * (W / g.rows), z = -D / 2 + (g.cols > 1 ? (sel.col / (g.cols - 1)) * D : 0)
        const yy = this.ys[sel.sheet]
        const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.6, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }))
        pin.position.set(x, yy + 0.4, z)
        this.content.add(pin)
      }
    }

    this.smoothFollow = d.animate
    if (!this.locked && ((this.follow && !this.paused) || !this.framedOnce)) this.frame(d.animate && this.framedOnce)
    else if (this.locked && this.aim) this.aimAtDrop(d.animate)
    this.framedOnce = true
    this.dirty = true
  }

  /** Where the camera wants to be in the current follow mode. */
  private desired(): { pos: THREE.Vector3; target: THREE.Vector3; tauPos: number; tauTarget: number } | null {
    const d = this.data
    if (!d) return null
    const n = d.tower.sheets.length
    // (cinema keeps its own landing shot, which fits between its black bars)
    if (d.effects && !(d.tower.chosen !== null && this.mode === 'cinema')) {
      // colouring by effect: the whole tower, slightly from the side so every cloth and its scores show. Once the
      // token is chosen the cup and the answer under its saucer come into the frame too, so the drop is seen landing.
      const top = this.ys[0] + 1.5
      const bottom = d.tower.chosen !== null ? this.ys[n - 1] - 2.1 - 4.4 - 0.8 - 1.6 : this.ys[n - 1] - 1.5
      const mid = (top + bottom) / 2
      const span = top - bottom
      const vfov = (this.camera.fov * Math.PI) / 180
      const dist = Math.max(this.fitDistance(9, 0.95), span / 2 / Math.tan(vfov / 2) * 1.05)
      const dir = new THREE.Vector3(5, 3.2, 20).normalize()
      const target = new THREE.Vector3(2.4, mid, 0)
      return { pos: target.clone().addScaledVector(dir, dist), target, tauPos: 0.5, tauTarget: 0.5 }
    }
    const cur = Math.min(d.tower.dropAt, n - 1)
    const atEnd = cur >= n - 1
    const jarBottom = this.ys[n - 1] - 2.1 - 4.4 - 0.8
    const vfov = (this.camera.fov * Math.PI) / 180
    // distance that shows a vertical span (the camera looks down a little, so a span shows slightly shorter)
    const fitSpan = (span: number) => ((span / 2) * 0.85) / 0.9 / Math.tan(vfov / 2)
    const front = new THREE.Vector3(9.8, 9.1, 20).normalize()
    const mode = this.mode
    const drop = this.dropMesh?.position ?? new THREE.Vector3(0, this.ys[cur], 0)

    // Once the token is chosen every mode ends on the same kind of picture, from its own side: the last cloth, the
    // candidates, the whole cup with the drop landing in the coffee, and the answer under the saucer. Extra room at the
    // top keeps the title and description over the canvas clear of the cup.
    const landing = (dir: THREE.Vector3) => {
      const top = this.ys[n - 1] + 2, bottom = jarBottom - 1
      const target = new THREE.Vector3(1.2, (top + bottom) / 2, 0)
      const dist = Math.max(12, Math.min(70, Math.max(this.fitDistance(7.7, 1), fitSpan(top - bottom))))
      return { pos: target.clone().addScaledVector(dir.clone().normalize(), dist), target }
    }
    const chosen = d.tower.chosen !== null
    if (atEnd && chosen && mode === 'chase') {
      // still a little behind and to the side of the drop's path, as while chasing it
      return { ...landing(new THREE.Vector3(5, 2.4, 13)), tauPos: 0.45, tauTarget: 0.3 }
    }
    if (atEnd && chosen && mode === 'cinema') {
      // the reveal settles on the cup from a slightly low angle
      // (a little farther: the letterbox bars cover part of the picture)
      const l = landing(new THREE.Vector3(4, 4, 20))
      l.pos.sub(l.target).multiplyScalar(1.2).add(l.target)
      return { ...l, tauPos: 0.6, tauTarget: 0.4 }
    }
    if (mode === 'chase') {
      // behind and a little above the drop (in front of the tower, so never inside a cloth), looking a little below it
      // low enough that the cloths above stay out of the line of sight
      const target = drop.clone().add(new THREE.Vector3(-2, -0.7, -0.3))
      const pos = drop.clone().add(new THREE.Vector3(5, 2.4, 13))
      return { pos, target, tauPos: 0.45, tauTarget: 0.18 }
    }
    if (mode === 'cinema') {
      // a new shot whenever the drop reaches another block; inside a shot the camera keeps moving slowly
      if (this.shot.sheet !== cur) { this.shot = { sheet: cur, start: performance.now() }; this.cutPending = true }
      const t = Math.min(8, (performance.now() - this.shot.start) / 1000)
      const D = drop.clone()
      // telephoto (narrow lens, see setMode): the same picture needs the camera farther away
      const L = 1.5
      if (atEnd) {
        // reveal: from close on the last cloth, rising and pulling back to show the candidates and the cup (once the
        // token is chosen, the landing picture above takes over)
        const k = Math.min(1, t / 5), e = k * k * (3 - 2 * k)
        const target = new THREE.Vector3(1.2, this.ys[n - 1] - 1.2 - 2.4 * e, 0)
        const dist = (13 + 11 * e) * L
        return { pos: target.clone().addScaledVector(new THREE.Vector3(6 - 4 * e, 6 + 4 * e, 20).normalize(), dist), target, tauPos: 0.6, tauTarget: 0.4 }
      }
      const kind = cur % 4
      let pos: THREE.Vector3, target: THREE.Vector3
      if (kind === 0) {
        // low angle: from below the cloth, looking up at the drop, drifting sideways
        pos = D.clone().add(new THREE.Vector3(6 - 0.5 * t, -3.2, 9.5).multiplyScalar(L))
        target = D.clone().add(new THREE.Vector3(-1, 0.8, 0))
      } else if (kind === 1) {
        // crane: high above, slowly coming down toward the drop
        pos = D.clone().add(new THREE.Vector3(2.5, Math.max(4.5, 10 - 0.8 * t), 7.5).multiplyScalar(L))
        target = D.clone().add(new THREE.Vector3(-1, -0.5, 0))
      } else if (kind === 2) {
        // side dolly: sweeping around the front of the cloth
        const a = 1.0 - 0.17 * t
        pos = D.clone().add(new THREE.Vector3(Math.sin(a) * 12, 2.2, Math.max(6, Math.cos(a) * 12)).multiplyScalar(L))
        target = D.clone().add(new THREE.Vector3(-1.5, -0.3, 0))
      } else {
        // push-in: closing in on the drop
        const dist = Math.max(5.5, 11 - 0.9 * t)
        pos = D.clone().addScaledVector(new THREE.Vector3(0.45, 0.35, 1).normalize(), dist * L)
        target = D.clone()
      }
      return { pos, target, tauPos: 0.5, tauTarget: 0.25 }
    }
    if (mode === 'wide') {
      // dead zone: the centre only moves when the drop gets near the top or bottom of the picture
      const band = 3.2
      if (this.wideY === null || Math.abs(this.wideY - drop.y) > 40) this.wideY = drop.y - 1
      if (drop.y < this.wideY - band) this.wideY = drop.y + band
      if (drop.y > this.wideY + band) this.wideY = drop.y - band
      const ty = atEnd ? Math.min(this.wideY, this.ys[n - 1] - 2) : this.wideY
      const target = new THREE.Vector3(1.2, ty, 0)
      const dist = Math.max(this.fitDistance(9, 1), fitSpan(16))
      return { pos: target.clone().addScaledVector(front, dist), target, tauPos: 0.7, tauTarget: 0.7 }
    }
    // front framing (smooth, orbit): the current cloth low in the picture with up to 3 finished blocks above
    // it and the next one below (look-ahead). At the end, see below. Extra room
    // at the top: the title and description sit over the upper part of the canvas.
    // At the end the camera keeps going down with the drop: the last blocks above, then (once the token is chosen)
    // the last cloth, the candidates and the cup, so the drop is seen landing in the coffee.
    const top = atEnd ? (chosen ? this.ys[n - 1] + 2 : this.ys[Math.max(0, n - 4)] + 3) : this.ys[Math.max(0, cur - 3)] + 3
    const bottom = atEnd ? jarBottom - 1 : (this.ys[cur + 1] ?? this.ys[cur]) - 1
    const target = new THREE.Vector3(1.2, (top + bottom) / 2, 0)
    const dist = Math.max(12, Math.min(atEnd ? 70 : 40, Math.max(this.fitDistance(7.7, 1), fitSpan(top - bottom))))
    let dir = front
    if (mode === 'orbit') {
      // turn around the tower as the drop goes down: from the front-right to the front-left
      const ang = Math.atan2(front.x, front.z) - (cur / Math.max(1, n - 1)) * 1.1
      const flat = Math.hypot(front.x, front.z)
      dir = new THREE.Vector3(Math.sin(ang) * flat, front.y, Math.cos(ang) * flat)
    }
    return { pos: target.clone().addScaledVector(dir, dist), target, tauPos: mode === 'orbit' ? 0.6 : 0.4, tauTarget: mode === 'orbit' ? 0.5 : 0.3 }
  }

  /** Camera to the follow position: at once, or (smooth) let tick() glide there. */
  private frame(smooth = false) {
    const w = this.desired()
    if (!w) return
    if (!smooth) this.look(w.pos, w.target)
    else this.stopGlide()
  }

  protected tick(dt: number): boolean {
    if (!this.follow || this.paused || this.locked || !this.smoothFollow) return false
    const w = this.desired()
    if (!w) return false
    if (this.cutPending) {
      // a hard cut, hidden by the page's fade through black
      this.cutPending = false
      this.look(w.pos, w.target)
      this.onCut?.(this.shot.sheet)
      return true
    }
    return this.approach(w.pos, w.target, dt, w.tauPos, w.tauTarget)
  }

  /** Choose how the camera follows the drop (and follow it again). */
  setMode(m: FollowMode) {
    this.mode = m
    this.wideY = null
    this.shot = { sheet: -1, start: 0 }
    // a long lens for the cinematic camera
    const fov = m === 'cinema' ? 22 : 32
    if (this.camera.fov !== fov) { this.camera.fov = fov; this.camera.updateProjectionMatrix() }
    this.paused = false
    if (!this.locked && this.follow) this.frame(true)
  }

  private setFollow(on: boolean) {
    if (this.follow === on) return
    this.follow = on
    this.onFollowChange?.(on)
  }

  protected resized() { if (this.follow && !this.paused && !this.locked) this.frame() }

  /** Locked camera: turn (without moving) to look at the drop. */
  private aimAtDrop(smooth: boolean) {
    if (!this.dropAt || this.controls.target.distanceTo(this.dropAt) < 1e-3) return
    if (smooth) this.glide(this.camera.position.clone(), this.dropAt, 500)
    else this.look(this.camera.position.clone(), this.dropAt)
  }

  /** While locked, keep looking at the drop (the camera does not move, only turns). */
  setAim(on: boolean) {
    this.aim = on
    if (on && this.locked) this.aimAtDrop(true)
  }

  /**
   * Lock the camera where it is (or at `view`, a view saved earlier): stepping and new tokens no longer move it.
   * Unlocking goes back to following the drop.
   */
  setLocked(on: boolean, view?: { pos: number[]; target: number[] } | null) {
    this.locked = on
    if (on) {
      this.stopGlide()
      if (view) { this.setView(view); this.framedOnce = true }
      if (this.aim) this.aimAtDrop(true)
    } else { this.paused = false; if (this.follow) this.frame(true) }
  }

  /** Turn following on or off (the Follow button). Off leaves the camera where it is. */
  setFollowOn(on: boolean) {
    this.setFollow(on)
    this.paused = false
    if (on && !this.locked) this.frame(true)
  }

  isFollowing() { return this.follow }

  /** Camera on one sheet (opened from the Attention terrace on that block); stops following the drop. A locked camera stays put. */
  showSheet(i: number) {
    if (this.ys[i] === undefined || this.locked) return
    this.setFollow(false)
    const dist = Math.max(12, Math.min(40, this.fitDistance(7.7, 1)))
    const dir = new THREE.Vector3(9.8, 9.1, 20).normalize()
    const target = new THREE.Vector3(1.2, this.ys[i] - 0.6, 0)
    this.look(target.clone().addScaledVector(dir, dist), target)
  }

  view(v: 'front' | 'side' | 'top') {
    if (this.locked) return
    if (v === 'front') { this.setFollowOn(true); return }
    const d = this.data
    if (!d) return
    this.setFollow(false)
    const n = d.tower.sheets.length
    const mid = (this.ys[0] + this.ys[n - 1]) / 2
    const span = this.ys[0] - this.ys[n - 1] + 12
    if (v === 'side') this.look(new THREE.Vector3(0, mid, span * 1.25), new THREE.Vector3(0, mid - 3, 0))
    else { const cur = Math.min(d.tower.dropAt, n - 1); this.look(new THREE.Vector3(0, this.ys[cur] + 13, 1.5), new THREE.Vector3(0, this.ys[cur], 0)) }
  }

  protected tipText(hit: Hit): string {
    const d = this.data
    if (!d || hit.sheet === undefined || hit.col === undefined) return ''
    const s = d.tower.sheets[hit.sheet]
    const g = s.grid
    if (!g) return ''
    const v = g.data[(hit.pos - g.firstRow) * g.cols + hit.col]
    const [c0, c1] = colSpan(g, hit.col)
    const tf = tr().filter
    const cols = s.op && ['scores', 'softmax'].includes(s.op) ? (g.cols === g.colsFull ? tf.keyName(d.labels[hit.col] ?? '') : tf.keys(c0, c1)) : c0 === c1 ? tf.dim(c0) : tf.dimsLargest(c0, c1)
    return `${s.label} · ${d.opTitles[hit.sheet] ?? ''}\n“${d.labels[hit.pos] ?? ''}” · ${cols}\n${tf.valueLine(fmt(v))}${s.state === 'current' ? '\n' + tf.clickFocusTip : ''}`
  }
}

/**
 * The jar: a double-walled glass latte mug on a saucer, with a handle. The coffee inside is layered
 * (espresso, milk, foam with a heart) and its height is `fill` (0..1) of the mug, so it rises as text is generated.
 */
const COFFEE_BASE = 0.3
/** Height of the coffee surface above the bottom of the mug (the layers below add up to this). */
function coffeeTop(H: number, fill: number) {
  const total = (H - COFFEE_BASE - 0.08) * fill
  return COFFEE_BASE + [0.45, 0.35, 0.2].reduce((a, p) => a + Math.max(0.01, total * p), 0)
}

function glassMug(R: number, H: number, fill: number, x: number, y: number, z: number): THREE.Group {
  const g = new THREE.Group()
  const glassMat = new THREE.MeshLambertMaterial({ color: 0xcfe8ff, transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false })
  // outer wall: slightly narrower at the base, with a rounded heel
  const wall = [[0, 0], [R * 0.83, 0], [R * 0.93, 0.13], [R * 0.99, H * 0.45], [R * 1.03, H]].map(([a, b]) => new THREE.Vector2(a, b))
  g.add(new THREE.Mesh(new THREE.LatheGeometry(wall, 64), glassMat))
  const rim = new THREE.Mesh(new THREE.TorusGeometry(R * 1.02, 0.04, 10, 64), new THREE.MeshBasicMaterial({ color: 0xdff1ff }))
  rim.rotation.x = Math.PI / 2
  rim.position.y = H
  g.add(rim)
  // handle on the right, a little toward the camera
  const hp = [[0.99, 0.85], [1.48, 0.83], [1.62, 0.55], [1.46, 0.26], [0.98, 0.22]].map(([a, b]) => new THREE.Vector3(R * a, H * b, 0))
  g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(hp), 40, 0.12, 12, false), glassMat))
  // layered coffee: espresso, milk, foam
  const base = COFFEE_BASE, total = (H - base - 0.08) * fill
  const layers: [number, number, number, number][] = [[0.45, 0x4a2612, 0x1e0c04, 0.88], [0.35, 0xb07a4c, 0x2a1408, 0.91], [0.2, 0xeedfc8, 0x302518, 0.93]]
  let y0 = base
  for (const [part, color, emissive, rr] of layers) {
    const h = Math.max(0.01, total * part)
    const m = new THREE.Mesh(new THREE.CylinderGeometry(R * rr, R * rr * 0.98, h, 48), new THREE.MeshLambertMaterial({ color, emissive }))
    m.position.y = y0 + h / 2
    g.add(m)
    y0 += h
  }
  // latte-art heart on the foam
  const s = R * 0.5
  const heart = new THREE.Shape()
  heart.moveTo(0, -s * 0.9)
  heart.bezierCurveTo(s * 1.1, -s * 0.1, s * 0.9, s * 0.9, 0, s * 0.45)
  heart.bezierCurveTo(-s * 0.9, s * 0.9, -s * 1.1, -s * 0.1, 0, -s * 0.9)
  const art = new THREE.Mesh(new THREE.ShapeGeometry(heart, 24), new THREE.MeshLambertMaterial({ color: 0xc69466, emissive: 0x2a1408 }))
  art.rotation.x = -Math.PI / 2
  art.position.y = y0 + 0.004
  g.add(art)
  // saucer
  const plate = [[0, -0.1], [R * 1.55, -0.05], [R * 1.75, 0.08], [R * 1.6, 0.02], [0, 0]].map(([a, b]) => new THREE.Vector2(a, b))
  g.add(new THREE.Mesh(new THREE.LatheGeometry(plate, 64), new THREE.MeshLambertMaterial({ color: 0x2b3348, side: THREE.DoubleSide })))
  g.position.set(x, y, z)
  g.rotation.y = -0.35
  return g
}
