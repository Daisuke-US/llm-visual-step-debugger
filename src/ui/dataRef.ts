// Large typed arrays must never be passed to React components as props (or inside objects in props).
// In development, React 19 records every component render in the browser's Performance panel and
// lists the props that changed. For a Float32Array it lists every element, and with tensors of
// millions of values this ran the tab out of memory ("DataCloneError … out of memory").
// DataRef hides the array in a private field: React only sees an object with no keys.

export class DataRef {
  readonly #array: Float32Array
  constructor(array: Float32Array) { this.#array = array }
  get array(): Float32Array { return this.#array }
  get length(): number { return this.#array.length }
}

const cache = new WeakMap<Float32Array, DataRef>()

/** The same DataRef for the same array, so React memo/effect dependencies stay stable. */
export function dataRef(a: Float32Array): DataRef {
  let r = cache.get(a)
  if (!r) { r = new DataRef(a); cache.set(a, r) }
  return r
}

/** Makes a property invisible to `for … in` (and so to React's prop listing), keeping normal access. */
export function hide<T extends object, K extends keyof T>(obj: T, key: K): T {
  Object.defineProperty(obj, key, { value: obj[key], enumerable: false, writable: true, configurable: true })
  return obj
}
