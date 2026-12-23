// Machine monitor: CPU use from os.cpus() counters, the Windows GPU counters and nvidia-smi output, the adapter shown,
// and the app's own memory (weights, KV cache, kept results).
import { cpuUsage, memAvailableLinux, windowsGpu, nvidiaSmi } from '../server/perf-parse'
import { mainAdapter } from '../src/ui/perf'
import { Weights, type Tensor } from '../src/engine/weights'
import { Session } from '../src/engine/session'
import { appMemory, weightBytes } from '../src/engine/memory'

let failures = 0
function ok(label: string, cond: boolean, detail?: unknown) { if (!cond) failures++; console.log(`${cond ? 'ok  ' : 'FAIL'} ${label}${cond || detail === undefined ? '' : ` (${JSON.stringify(detail)})`}`) }
const near = (a: number, b: number) => Math.abs(a - b) < 1e-6

// ----- CPU -----
{
  const t = (user: number, idle: number) => ({ user, nice: 0, sys: 0, idle, irq: 0 })
  const u = cpuUsage([t(0, 0), t(0, 0)], [t(900, 100), t(100, 900)])
  ok('core busy share', near(u.cores[0], 90) && near(u.cores[1], 10), u)
  ok('total is busy time over all time', near(u.total, 50), u)
  ok('no time passed: 0, not NaN', cpuUsage([t(5, 5)], [t(5, 5)]).total === 0)
}

// ----- memory (Linux) -----
ok('MemAvailable in bytes', memAvailableLinux('MemTotal: 100 kB\nMemFree: 10 kB\nMemAvailable:   2048 kB\n') === 2048 * 1024)
ok('no MemAvailable: null', memAvailableLinux('MemTotal: 100 kB\n') === null)

// ----- Windows GPU counters -----
{
  const dGpu = 'luid_0x00000000_0x0000C3A5', iGpu = 'luid_0x00000000_0x0000B111'
  const engines = [
    { Name: `pid_100_${dGpu}_phys_0_eng_0_engtype_3D`, UtilizationPercentage: 20 },
    { Name: `pid_200_${dGpu}_phys_0_eng_0_engtype_3D`, UtilizationPercentage: 15 },
    { Name: `pid_200_${dGpu}_phys_0_eng_3_engtype_Compute_0`, UtilizationPercentage: 60 },
    { Name: `pid_300_${iGpu}_phys_0_eng_0_engtype_VideoDecode`, UtilizationPercentage: 5 },
    { Name: 'garbage', UtilizationPercentage: 99 },
  ]
  const memory = [{ Name: `${dGpu}_phys_0`, DedicatedUsage: 2e9 }, { Name: `${iGpu}_phys_0`, DedicatedUsage: 1e8 }]
  const cards = [{ name: 'Intel(R) UHD Graphics', bytes: 128 * 2 ** 20 }, { name: 'NVIDIA GeForce RTX 4060', bytes: 8 * 2 ** 30 }]
  const g = windowsGpu(engines, memory, cards)
  ok('two adapters', g.length === 2, g)
  ok('busiest engine type is the adapter use (3D summed over processes: 35, Compute 60)', g[0].util === 60, g[0])
  ok('the adapter using the most memory gets the largest card', g[0].name === 'NVIDIA GeForce RTX 4060' && g[0].memTotal === 8 * 2 ** 30 && g[0].memUsed === 2e9, g[0])
  ok('the other one gets the smaller card', g[1].name === 'Intel(R) UHD Graphics' && g[1].util === 5, g[1])
  ok('use is capped at 100 %', windowsGpu([{ Name: `pid_1_${dGpu}_phys_0_eng_0_engtype_3D`, UtilizationPercentage: 70 }, { Name: `pid_2_${dGpu}_phys_0_eng_0_engtype_3D`, UtilizationPercentage: 70 }], [], [])[0].util === 100)
  ok('no counters: no adapters', windowsGpu([], [], cards).length === 0)
  ok('the adapter shown is the one with the most memory in use', mainAdapter(g)?.name === 'NVIDIA GeForce RTX 4060')
}

// ----- nvidia-smi -----
{
  const g = nvidiaSmi('NVIDIA GeForce RTX 3060, 42, 1024, 12288\r\n\nbad line\n')
  ok('nvidia-smi line', g.length === 1 && g[0].name === 'NVIDIA GeForce RTX 3060' && g[0].util === 42 && g[0].memUsed === 1024 * 2 ** 20 && g[0].memTotal === 12288 * 2 ** 20, g)
  ok('[N/A] utilisation reads as 0', nvidiaSmi('Tesla, [N/A], 1, 2')[0].util === 0)
}

// ----- the app's memory -----
{
  let seed = 1
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.2
  const T = (name: string, shape: number[]): Tensor => ({ name, shape, data: Float32Array.from({ length: shape.reduce((a, b) => a * b) }, rnd) })
  const d = 64, V = 50257, L = 2
  const tensors: Tensor[] = [T('wte.weight', [V, d]), T('wpe.weight', [1024, d]), T('ln_f.weight', [d]), T('ln_f.bias', [d])]
  for (let l = 0; l < L; l++) {
    tensors.push(T(`h.${l}.ln_1.weight`, [d]), T(`h.${l}.ln_1.bias`, [d]), T(`h.${l}.attn.c_attn.weight`, [d, 3 * d]), T(`h.${l}.attn.c_attn.bias`, [3 * d]),
      T(`h.${l}.attn.c_proj.weight`, [d, d]), T(`h.${l}.attn.c_proj.bias`, [d]), T(`h.${l}.ln_2.weight`, [d]), T(`h.${l}.ln_2.bias`, [d]),
      T(`h.${l}.mlp.c_fc.weight`, [d, 4 * d]), T(`h.${l}.mlp.c_fc.bias`, [4 * d]), T(`h.${l}.mlp.c_proj.weight`, [4 * d, d]), T(`h.${l}.mlp.c_proj.bias`, [d]))
  }
  const w = new Weights(tensors)
  const params = tensors.reduce((a, t) => a + t.data.length, 0)
  ok('weights: 4 bytes per parameter', weightBytes(w) === params * 4)
  ok('no run: only the weights', (() => { const m = appMemory(w, null); return m.kv === 0 && m.kept === 0 })())
  const s = new Session(w, [464, 3797, 3332], { maxNewTokens: 3, temperature: 0.8, topK: 40, topP: 0.95, seed: 1 })
  s.runToEnd()
  const m = appMemory(w, s)
  ok('KV cache: tokens × blocks × (K + V) × dims × 4 bytes', m.kv === s.model.T * L * 2 * d * 4, { kv: m.kv, T: s.model.T })
  ok('kept results are counted and larger than the KV cache', m.kept > m.kv, m)
  ok('weights are not counted as kept results', m.kept < weightBytes(w))
  const before = m.kv + m.kept
  const s2 = new Session(w, [464, 3797, 3332, 464, 3797, 3332, 464, 3797], { maxNewTokens: 3, temperature: 0.8, topK: 40, topP: 0.95, seed: 1 })
  s2.runToEnd()
  const m2 = appMemory(w, s2)
  ok('a longer context keeps more', m2.kv > m.kv && m2.kv + m2.kept >= before, { m, m2 })
  s.dispose(); s2.dispose()
}

if (failures) { console.log(`\n${failures} failed`); process.exit(1) }
console.log('\nall perf checks passed')
