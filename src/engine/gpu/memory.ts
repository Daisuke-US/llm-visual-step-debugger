// GPU memory this app holds: every buffer made on the shared device is counted when it is created and when it is
// destroyed (WebGPU has no way to ask how much memory a device uses, so the app keeps its own count).

let live = 0
let weights = 0

/** Wraps device.createBuffer so that the size of each buffer is counted until its destroy(). */
export function trackGpuMemory(dev: GPUDevice) {
  const create = dev.createBuffer.bind(dev)
  dev.createBuffer = (desc: GPUBufferDescriptor) => {
    const b = create(desc)
    const size = b.size
    live += size
    let alive = true
    const destroy = b.destroy.bind(b)
    b.destroy = () => {
      if (alive) { alive = false; live -= size }
      destroy()
    }
    return b
  }
  dev.lost.then(() => { live = 0; weights = 0 })
}

export const gpuMemory = {
  /** bytes of all buffers the app holds on the GPU now */
  total: () => live,
  /** bytes of the model weights on the GPU (0 when none are uploaded) */
  weights: () => weights,
  setWeights(bytes: number) { weights = bytes },
}
