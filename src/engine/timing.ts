// Timers that keep their pace while the main window is hidden. With pop-out windows the main window can be minimized
// or fully covered, and browsers then slow its setTimeout/setInterval down to once a second (and much less after a few
// minutes). The pop-outs show the run, so it must keep going at full speed.

/** Lets the browser handle events and paint. A MessageChannel message is not slowed down like setTimeout(0). */
export function yieldToUi(): Promise<void> {
  if (typeof MessageChannel === 'undefined') return new Promise(r => setTimeout(r, 0))
  return new Promise(r => {
    const c = new MessageChannel()
    c.port1.onmessage = () => { c.port1.close(); c.port2.close(); r() }
    c.port2.postMessage(null)
  })
}

export interface Ticker { stop(): void }

/** Calls `fn` every `ms` ms from a worker's timer, which a hidden window does not slow down. Falls back to setInterval. */
export function startTicker(fn: () => void, ms: number): Ticker {
  if (typeof Worker !== 'undefined' && typeof Blob !== 'undefined' && typeof URL !== 'undefined' && URL.createObjectURL) {
    try {
      const url = URL.createObjectURL(new Blob(['onmessage=e=>{setInterval(()=>postMessage(0),e.data)}'], { type: 'text/javascript' }))
      const w = new Worker(url)
      URL.revokeObjectURL(url)
      w.onmessage = () => fn()
      w.postMessage(ms)
      return { stop: () => w.terminate() }
    } catch { /* workers not allowed: use a plain timer */ }
  }
  const id = setInterval(fn, ms)
  return { stop: () => clearInterval(id) }
}
