// Shared base of the 3D views (three.js): renderer, camera with orbit controls, HTML labels, picking and
// tooltips on instanced meshes, token labels that are shown only where they fit, and on-demand rendering.
// The views (Attention terrace, KV spiral, Filter) build their meshes on top of it.

import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js'
import { winOf } from '../win'

/**
 * What is under the mouse: a cached position, and for the terrace also a head (-1 = average lane).
 * The Filter view also gives the cloth (sheet) and the cell (row = token, col = dimension).
 */
export interface Hit { pos: number; head?: number; sheet?: number; col?: number }

/** Maps an instance (instanced meshes) or a face (plain meshes) to what it shows. */
type Mapper = (id: number, at: THREE.Intersection) => Hit | null

export const COLORS = {
  bg: 0x0d1220,
  floor: 0x121a2c,
  grid: 0x22304c,
  K: new THREE.Color('#4c8dff'),
  V: new THREE.Color('#2fc47a'),
  Q: new THREE.Color('#ffbf3c'),
  attnLow: new THREE.Color('#26314a'),
  attnHigh: new THREE.Color('#ff6a5c'),
  out: new THREE.Color('#ff5a4f'),
  off: new THREE.Color('#3a4150'),
}

export abstract class Scene3D {
  protected renderer: THREE.WebGLRenderer
  protected labelRenderer: CSS2DRenderer
  protected scene = new THREE.Scene()
  protected camera: THREE.PerspectiveCamera
  protected controls: OrbitControls
  /** everything rebuilt on each update */
  protected content = new THREE.Group()
  protected labels = new THREE.Group()
  /** token labels; which ones are visible is decided whenever the camera moves */
  protected tokLabels: { obj: CSS2DObject; priority: boolean }[] = []
  /** slant of the token labels in degrees (0 = horizontal) */
  protected labelSlant = 35
  protected pickables: { mesh: THREE.Object3D; map: Mapper }[] = []
  protected dirty = true
  private tip: HTMLDivElement
  /** faint second box under the tooltip with what a click, double-click etc. would do (see tipHint) */
  private tipHintEl: HTMLDivElement
  private hoverAt: { x: number; y: number } | null = null
  /** where the mouse rests over the canvas, so the tooltip is redone when the scene changes under it */
  private lastAt: { x: number; y: number } | null = null
  private down: { x: number; y: number; button: number } | null = null
  /** a press has moved far enough to be a camera drag (the tooltip stays hidden) */
  private dragging = false
  /** the last plain click, to tell a double-click from two single ones */
  private lastClick: { t: number; x: number; y: number } | null = null
  /** Views that offer more than a pick set these: a double-click (after its first click was picked) and a right-click
   * without a drag, with the point in the canvas's own pixels. Unset, a right-click picks like a left one. */
  onDouble?: (hit: Hit | null) => void
  onMenu?: (hit: Hit | null, at: { x: number; y: number }) => void
  private ray = new THREE.Raycaster()
  private raf = 0
  /** the window the scene is shown in (the main window or a pop-out) */
  protected win: Window & typeof globalThis
  private ro: ResizeObserver
  private anim: { start: number; ms: number; step: (t: number) => void } | null = null

  constructor(protected host: HTMLElement, protected onPick: (hit: Hit | null) => void) {
    this.win = winOf(host)
    this.renderer = new THREE.WebGLRenderer({ antialias: true })
    this.renderer.setPixelRatio(Math.min(this.win.devicePixelRatio, 2))
    this.renderer.setClearColor(COLORS.bg)
    host.appendChild(this.renderer.domElement)
    this.labelRenderer = new CSS2DRenderer()
    this.labelRenderer.domElement.className = 'kv3d-labels'
    host.appendChild(this.labelRenderer.domElement)

    this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 5000)
    this.scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x1a2236, 1.4))
    const sun = new THREE.DirectionalLight(0xffffff, 1.8)
    sun.position.set(-6, 14, -10)
    const fill = new THREE.DirectionalLight(0x9fb8ff, 0.6)
    fill.position.set(8, 6, 12)
    this.scene.add(sun, fill, this.content, this.labels)

    this.controls = new OrbitControls(this.camera, this.labelRenderer.domElement)
    this.controls.enableDamping = true
    this.setDrag('rotate')
    this.controls.addEventListener('change', () => { this.dirty = true })

    const el = this.labelRenderer.domElement
    this.tip = host.ownerDocument.createElement('div')
    this.tip.className = 'kv3d-tip'
    host.appendChild(this.tip)
    this.tipHintEl = host.ownerDocument.createElement('div')
    this.tipHintEl.className = 'kv3d-tiphint'
    host.appendChild(this.tipHintEl)
    el.addEventListener('pointermove', e => {
      const d = this.down
      // dragging the camera: no tooltip while it moves, and none after the drag until the pointer moves again
      if (d && e.buttons !== 0 && (this.dragging || Math.hypot(e.clientX - d.x, e.clientY - d.y) >= 5)) {
        this.dragging = true
        this.hoverAt = this.lastAt = null
        this.tip.style.display = this.tipHintEl.style.display = 'none'
        return
      }
      this.hoverAt = this.lastAt = { x: e.clientX, y: e.clientY }
    })
    el.addEventListener('pointerleave', () => { this.hoverAt = this.lastAt = null; this.tip.style.display = this.tipHintEl.style.display = 'none' })
    el.addEventListener('pointerdown', e => { this.down = { x: e.clientX, y: e.clientY, button: e.button } })
    el.addEventListener('pointerup', e => {
      const d = this.down
      this.down = null
      this.dragging = false
      // a press that moved is a drag of the camera, not a click
      if (!d || Math.hypot(e.clientX - d.x, e.clientY - d.y) >= 5) return
      const hit = this.hitAt(e.clientX, e.clientY)
      if (d.button === 2 && this.onMenu) {
        const r = el.getBoundingClientRect()
        this.onMenu(hit, { x: e.clientX - r.left, y: e.clientY - r.top })
        return
      }
      const now = performance.now(), last = this.lastClick
      const double = d.button === 0 && last !== null && now - last.t < 400 && Math.hypot(e.clientX - last.x, e.clientY - last.y) < 6
      this.lastClick = double ? null : { t: now, x: e.clientX, y: e.clientY }
      if (double && this.onDouble) this.onDouble(hit)
      else this.onPick(hit)
    })
    this.ro = new this.win.ResizeObserver(() => this.resize())
    this.ro.observe(host)
    this.resize()
    let last = performance.now()
    const loop = () => {
      this.raf = this.win.requestAnimationFrame(loop)
      const now = performance.now()
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      if (this.tick(dt)) this.dirty = true
      this.controls.update()
      if (this.anim) {
        const t = Math.min(1, (performance.now() - this.anim.start) / this.anim.ms)
        this.anim.step(1 - Math.pow(1 - t, 3))
        if (t >= 1) this.anim = null
        this.dirty = true
      }
      if (this.glideAnim) {
        const g = this.glideAnim
        const t = Math.min(1, (performance.now() - g.start) / g.ms)
        const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2
        this.camera.position.lerpVectors(g.fromPos, g.toPos, e)
        this.controls.target.lerpVectors(g.fromTarget, g.toTarget, e)
        this.controls.update()
        if (t >= 1) this.glideAnim = null
        this.dirty = true
      }
      if (this.hoverAt) { this.hover(this.hoverAt); this.hoverAt = null }
      if (this.dirty) {
        this.dirty = false
        this.renderer.render(this.scene, this.camera)
        // the scene moved or was rebuilt (a step): redo the tooltip for what is under the resting mouse now
        if (this.lastAt) this.hoverAt = this.lastAt
        this.beforeLabels()
        this.layoutLabels()
        this.labelRenderer.render(this.scene, this.camera)
      }
    }
    loop()
  }

  dispose() {
    this.win.cancelAnimationFrame(this.raf)
    this.ro.disconnect()
    this.controls.dispose()
    this.clear()
    this.renderer.dispose()
    this.host.replaceChildren()
  }

  private resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight
    if (!w || !h) return
    this.renderer.setSize(w, h)
    this.labelRenderer.setSize(w, h)
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
    this.dirty = true
    this.resized()
  }

  /** Called after the canvas changed size. */
  /** Views that pick by position instead of by mesh return a hit (or null) here; undefined = pick the meshes. */
  protected pickRay(_ray: THREE.Ray): Hit | null | undefined { return undefined }
  /** Called before the labels are drawn, with the camera where it is now: views can shorten or hide labels. */
  protected beforeLabels() { /* overridden by views with labels that may collide */ }
  protected resized() { /* overridden by views that frame to the width */ }

  /**
   * What a left-drag does: 'rotate' orbits the camera, 'move' slides the whole scene across the screen.
   * The right button does the other one, and Shift/Ctrl + left-drag swaps them (OrbitControls).
   */
  setDrag(mode: 'rotate' | 'move') {
    const move = mode === 'move'
    this.controls.mouseButtons = { LEFT: move ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: move ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN }
    this.controls.touches = { ONE: move ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN }
    this.labelRenderer.domElement.dataset.drag = mode
  }

  /** Distance at which a scene `halfWidth` wide on each side of the target fills `fill` of the canvas width. */
  protected fitDistance(halfWidth: number, fill = 0.9) {
    const vfov = (this.camera.fov * Math.PI) / 180
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * this.camera.aspect)
    return halfWidth / fill / Math.tan(hfov / 2)
  }

  private glideAnim: { start: number; ms: number; fromPos: THREE.Vector3; toPos: THREE.Vector3; fromTarget: THREE.Vector3; toTarget: THREE.Vector3 } | null = null

  /** Move the camera smoothly (ease in and out) from where it is to `pos`, looking at `target`. */
  protected glide(pos: THREE.Vector3, target: THREE.Vector3, ms = 600) {
    this.glideAnim = { start: performance.now(), ms, fromPos: this.camera.position.clone(), toPos: pos.clone(), fromTarget: this.controls.target.clone(), toTarget: target.clone() }
    this.dirty = true
  }

  /** Called every frame with the seconds since the last one; return true when something moved (a camera that follows). */
  protected tick(_dt: number): boolean { return false }

  /** Move the camera a step toward `pos` / `target`, smoothed so the speed does not depend on the frame rate. */
  protected approach(pos: THREE.Vector3, target: THREE.Vector3, dt: number, tauPos: number, tauTarget: number): boolean {
    const cp = this.camera.position, ct = this.controls.target
    if (cp.distanceToSquared(pos) < 1e-6 && ct.distanceToSquared(target) < 1e-6) return false
    cp.lerp(pos, 1 - Math.exp(-dt / tauPos))
    ct.lerp(target, 1 - Math.exp(-dt / tauTarget))
    return true
  }

  /** The camera's position and the point it looks at. */
  getView(): { pos: number[]; target: number[] } {
    return { pos: this.camera.position.toArray(), target: this.controls.target.toArray() }
  }

  /** Put the camera back to a view from getView(). */
  setView(v: { pos: number[]; target: number[] }) {
    this.look(new THREE.Vector3().fromArray(v.pos), new THREE.Vector3().fromArray(v.target))
  }

  /** Stop a camera glide where it is (the user took the camera). */
  protected stopGlide() { this.glideAnim = null }

  /** Point the camera from `pos` at `target`. */
  protected look(pos: THREE.Vector3, target: THREE.Vector3) {
    this.glideAnim = null
    this.camera.position.copy(pos)
    this.controls.target.copy(target)
    this.controls.update()
    this.dirty = true
  }

  /** Remove and free everything built by the last update. */
  protected clear() {
    const free = (o: THREE.Object3D) => {
      o.traverse(c => {
        const m = c as THREE.Mesh
        m.geometry?.dispose()
        const mat = m.material as THREE.Material | THREE.Material[] | undefined
        if (Array.isArray(mat)) mat.forEach(x => x.dispose()); else mat?.dispose()
      })
    }
    for (const o of [...this.content.children]) { this.content.remove(o); free(o) }
    for (const o of [...this.labels.children]) { this.labels.remove(o); (o as CSS2DObject).element?.remove() }
    this.tokLabels = []
    this.pickables = []
    this.anim = null
  }

  /** An HTML label at a point of the scene. `slanted` puts the text in an inner span that CSS rotates. */
  protected label(text: string, cls: string, p: THREE.Vector3, slanted = false): CSS2DObject {
    const doc = this.host.ownerDocument
    const el = doc.createElement('div')
    el.className = cls
    if (slanted) { const sp = doc.createElement('span'); sp.textContent = text; el.appendChild(sp) } else el.textContent = text
    const o = new CSS2DObject(el)
    o.position.copy(p)
    this.labels.add(o)
    return o
  }

  protected tokenLabel(text: string, cls: string, p: THREE.Vector3, priority: boolean) {
    this.tokLabels.push({ obj: this.label(text, 'kv3d-tok ' + cls, p, true), priority })
  }

  /** Instanced boxes: one per item, from its centre and size; returns the mesh (added to the scene). */
  protected boxes(n: number, place: (i: number, pos: THREE.Vector3, size: THREE.Vector3, color: THREE.Color) => void, opts: { opacity?: number; emissive?: number } = {}) {
    const mat = new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: (opts.opacity ?? 1) < 1, opacity: opts.opacity ?? 1, emissive: opts.emissive ?? 0x000000 })
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mat, Math.max(1, n))
    const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), pos = new THREE.Vector3(), size = new THREE.Vector3(), c = new THREE.Color()
    for (let i = 0; i < n; i++) {
      place(i, pos, size, c)
      mesh.setMatrixAt(i, m4.compose(pos, q, size))
      mesh.setColorAt(i, c)
    }
    mesh.count = n
    this.content.add(mesh)
    return mesh
  }

  protected pickable(mesh: THREE.Object3D, map: Mapper) { this.pickables.push({ mesh, map }) }

  /** Animate something over `ms` milliseconds; step gets the eased progress 0…1. */
  protected animate(ms: number, step: (t: number) => void) {
    this.anim = { start: performance.now(), ms, step }
    step(0)
  }

  private hitAt(x: number, y: number): Hit | null {
    if (!this.pickables.length) return null
    const r = this.labelRenderer.domElement.getBoundingClientRect()
    const p = new THREE.Vector2(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1)
    this.ray.setFromCamera(p, this.camera)
    const own = this.pickRay(this.ray.ray)
    if (own !== undefined) return own
    const hits = this.ray.intersectObjects(this.pickables.map(p => p.mesh), false)
    for (const h of hits) {
      const pk = this.pickables.find(p => p.mesh === h.object)
      const id = h.instanceId ?? h.faceIndex
      if (pk && id !== undefined && id !== null) { const hit = pk.map(id, h); if (hit) return hit }
    }
    return null
  }

  /** Text of the tooltip for what is under the mouse. */
  protected abstract tipText(hit: Hit): string

  private hover(at: { x: number; y: number }) {
    const hit = this.hitAt(at.x, at.y)
    const hint = this.tipHintEl
    if (!hit) { this.tip.style.display = hint.style.display = 'none'; return }
    const r = this.host.getBoundingClientRect()
    this.tip.textContent = this.tipText(hit)
    this.tip.style.display = 'block'
    const help = this.tipHint(hit)
    hint.textContent = help
    hint.style.display = help ? 'block' : 'none'
    // below and right of the pointer; flipped to the other side where the boxes would leave the canvas
    const W = this.host.clientWidth, H = this.host.clientHeight
    const x = at.x - r.left, y = at.y - r.top
    const w = Math.max(this.tip.offsetWidth, help ? hint.offsetWidth : 0)
    const h = this.tip.offsetHeight + (help ? hint.offsetHeight + 3 : 0)
    const left = x + 12 + w > W - 4 ? Math.max(4, x - 12 - w) : x + 12
    const top = y + 12 + h > H - 4 ? Math.max(4, y - 12 - h) : y + 12
    this.tip.style.left = hint.style.left = `${left}px`
    this.tip.style.top = `${top}px`
    hint.style.top = `${top + this.tip.offsetHeight + 3}px`
  }

  /** What the pointer can do with the thing under it, shown small and faint under the tooltip; '' = nothing. */
  protected tipHint(_hit: Hit): string { return '' }

  /**
   * Show as many token labels as fit. The labels are slanted, so two collide when the distance across
   * the slant is under one line of text. Priority labels go first, then the rest from the end of the list
   * (the newest token) back.
   */
  private layoutLabels() {
    const w = this.host.clientWidth, h = this.host.clientHeight
    if (!this.tokLabels.length || !w) return
    const ang = (this.labelSlant * Math.PI) / 180, sn = Math.sin(ang), cs = Math.cos(ang)
    const LINE = 12
    const v = new THREE.Vector3()
    const scr = this.tokLabels.map(l => {
      v.copy(l.obj.position).project(this.camera)
      const on = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05
      return { l, x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h, on }
    })
    const kept: { x: number; y: number }[] = []
    const fits = (p: { x: number; y: number }) => kept.every(k => {
      const dx = p.x - k.x, dy = p.y - k.y
      if (Math.hypot(dx, dy) > 260) return true
      return sn ? Math.abs(dx * sn + dy * cs) >= LINE : Math.abs(dy) >= LINE || Math.abs(dx) > 90
    })
    for (const s of scr) s.l.obj.visible = false
    for (const s of scr) if (s.l.priority && s.on) { s.l.obj.visible = true; kept.push(s) }
    for (let k = scr.length - 1; k >= 0; k--) {
      const s = scr[k]
      if (s.l.priority || !s.on) continue
      if (fits(s)) { s.l.obj.visible = true; kept.push(s) }
    }
  }
}

/** Colour of an attention weight: dim navy for ~0, coral for the strongest (relative to `max`). */
export function attnColor(w: number, max: number, out: THREE.Color) {
  const t = max > 0 ? Math.min(1, Math.sqrt(w / max)) : 0
  return out.copy(COLORS.attnLow).lerp(COLORS.attnHigh, t)
}

export function sameArray(a: ArrayLike<number> | null, b: ArrayLike<number> | null) {
  if (a === b) return true
  if (!a || !b || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}
