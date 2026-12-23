// Pinned neurons of the 3D Neural net view. Pins belong to a model architecture (a neuron id means the same thing
// in every run of that model), so they survive steps, new selections and resets, and are saved in localStorage.
// Other panels can read and change them through usePins().
import { useEffect, useState } from 'react'

export interface Pin {
  layer: number
  neuron: number
  /** CSS colour of the pin's marker, list swatch and connection lines */
  color: string
  /** draw the pin's connections in the tower */
  show: boolean
}

export const PIN_MAX = 20
/** Pins drawn with their connections when they are added, while fewer are shown (more lines get hard to read). */
export const PIN_SHOW_DEFAULT = 3
/** Distinct from the red/blue value scale and the yellow of the selection. */
export const PIN_COLORS = ['#2fc47a', '#c77dff', '#22d3ee', '#ff9f1c', '#ff5fa2', '#a3e635', '#f5f5f5', '#8b7dff', '#e0b070', '#5eead4',
  '#86efac', '#f0abfc', '#0e9f8e', '#fdba74', '#be185d', '#65a30d', '#94a3b8', '#c4b5fd', '#a16207', '#7dd3fc']

const key = (arch: string) => `lsd.net3d.pins.${arch}`
const listeners = new Set<(arch: string) => void>()
const cache = new Map<string, Pin[]>()

function valid(v: unknown): v is Pin[] {
  return Array.isArray(v) && v.every(p => p && typeof p.layer === 'number' && typeof p.neuron === 'number' && typeof p.color === 'string' && typeof p.show === 'boolean')
}

export function getPins(arch: string): Pin[] {
  const c = cache.get(arch)
  if (c) return c
  let pins: Pin[] = []
  try { const raw = localStorage.getItem(key(arch)); if (raw) { const v = JSON.parse(raw); if (valid(v)) pins = v.slice(0, PIN_MAX) } } catch { /* no storage */ }
  cache.set(arch, pins)
  return pins
}

export function setPins(arch: string, pins: Pin[]) {
  const next = pins.slice(0, PIN_MAX)
  cache.set(arch, next)
  try { localStorage.setItem(key(arch), JSON.stringify(next)) } catch { /* no storage */ }
  for (const f of listeners) f(arch)
}

export const samePin = (a: { layer: number; neuron: number }, b: { layer: number; neuron: number }) => a.layer === b.layer && a.neuron === b.neuron

/** Pin a neuron with the first free colour; does nothing when it is already pinned or the list is full. */
export function addPin(arch: string, at: { layer: number; neuron: number }) {
  const pins = getPins(arch)
  if (pins.length >= PIN_MAX || pins.some(p => samePin(p, at))) return
  const color = PIN_COLORS.find(c => !pins.some(p => p.color === c)) ?? PIN_COLORS[0]
  const show = pins.filter(p => p.show).length < PIN_SHOW_DEFAULT
  setPins(arch, [...pins, { layer: at.layer, neuron: at.neuron, color, show }])
}

/**
 * Pin several neurons at once, in order, skipping those already pinned. Returns the ones that did not fit
 * because the list was full, so the caller can say so (and offer makeRoom).
 */
export function addPins(arch: string, list: { layer: number; neuron: number }[]): { layer: number; neuron: number }[] {
  const want = list.filter((x, i) => !getPins(arch).some(p => samePin(p, x)) && list.findIndex(y => samePin(x, y)) === i)
  const room = Math.max(0, PIN_MAX - getPins(arch).length)
  for (const x of want.slice(0, room)) addPin(arch, x)
  return want.slice(room)
}

/** Take off the oldest pins (the top of the list) to make room, then pin the given neurons. */
export function makeRoom(arch: string, list: { layer: number; neuron: number }[]) {
  const pins = getPins(arch)
  const want = list.filter(x => !pins.some(p => samePin(p, x)))
  const drop = Math.max(0, pins.length + want.length - PIN_MAX)
  // the pins that stay keep their colours; a new one takes a colour freed by a removed pin
  setPins(arch, pins.slice(drop))
  addPins(arch, want)
}

export function removePin(arch: string, at: { layer: number; neuron: number }) {
  setPins(arch, getPins(arch).filter(p => !samePin(p, at)))
}

/** The pins of one architecture, re-rendering when any panel changes them. */
export function usePins(arch: string): Pin[] {
  const [pins, set] = useState(() => getPins(arch))
  useEffect(() => {
    set(getPins(arch))
    const f = (a: string) => { if (a === arch) set(getPins(arch)) }
    listeners.add(f)
    return () => { listeners.delete(f) }
  }, [arch])
  return pins
}

/**
 * Reads a block and a neuron number from free text: "17 1353", "17,1353" or the list format "block 17 · #1353"
 * (in any language), so entries can be copied and pasted. Exactly two whole numbers are expected.
 */
export function parseCoord(text: string, nLayer: number, nInner: number): { layer: number; neuron: number } | 'format' | 'range' {
  const nums = text.match(/\d+(?:\.\d+)?/g) ?? []
  if (nums.length !== 2 || nums.some(x => x.includes('.')) || /-\s*\d/.test(text)) return 'format'
  const [layer, neuron] = nums.map(Number)
  return layer < nLayer && neuron < nInner ? { layer, neuron } : 'range'
}

export type PinStep = 'left' | 'right' | 'up' | 'down' | 'blockUp' | 'blockDown'

/**
 * The neighbour of a neuron on its floor's grid (cols neurons per row, as drawn in the tower: ← → along a row,
 * ↑ ↓ across rows), or the same neuron one block up or down. Cells for which taken() is true (other pins) are
 * jumped over; at the edge of the grid, or when only taken cells are left, null.
 */
export function stepNeuron(at: { layer: number; neuron: number }, dir: PinStep, nLayer: number, nInner: number, cols: number,
  taken: (x: { layer: number; neuron: number }) => boolean = () => false): { layer: number; neuron: number } | null {
  let { layer, neuron } = at
  for (;;) {
    const r = Math.floor(neuron / cols), c = neuron % cols
    if (dir === 'left') { if (c === 0) return null; neuron-- }
    else if (dir === 'right') { if (c === cols - 1 || neuron + 1 >= nInner) return null; neuron++ }
    else if (dir === 'up') { if (r === 0) return null; neuron -= cols }
    else if (dir === 'down') { if (neuron + cols >= nInner) return null; neuron += cols }
    else if (dir === 'blockUp') { if (layer + 1 >= nLayer) return null; layer++ }
    else { if (layer === 0) return null; layer-- }
    if (!taken({ layer, neuron })) return { layer, neuron }
  }
}
