// WGSL compute shaders for the forward pass on the GPU (WebGPU).
// Each shader does the same math as the CPU code in model.ts, one op at a time, so every
// intermediate result can be copied back and shown exactly like a CPU step.
// All tensors are row-major f32 arrays; every shader reads its sizes from a uniform block `p`.

// WGSL has no infinity (and implementations may assume there is none): masked scores are written as 0 here and
// set to -Infinity on the CPU, which knows the mask; softmax starts its maximum at the lowest finite f32.

/** LayerNorm (GPT-2) over rows of width d: one workgroup per row. */
export const LAYER_NORM = /* wgsl */ `
struct P { n: u32, d: u32, eps: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

fn reduce(t: u32) {
  for (var k = 128u; k > 0u; k = k >> 1u) {
    if (t < k) { red[t] = red[t] + red[t + k]; }
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let t = li.x;
  let o = wg.x * p.d;
  var s = 0.0;
  for (var j = t; j < p.d; j = j + 256u) { s = s + x[o + j]; }
  red[t] = s;
  workgroupBarrier();
  reduce(t);
  let mean = red[0] / f32(p.d);
  workgroupBarrier();
  var v = 0.0;
  for (var j = t; j < p.d; j = j + 256u) { let q = x[o + j] - mean; v = v + q * q; }
  red[t] = v;
  workgroupBarrier();
  reduce(t);
  let inv = inverseSqrt(red[0] / f32(p.d) + p.eps);
  for (var j = t; j < p.d; j = j + 256u) { y[o + j] = (x[o + j] - mean) * inv * g[j] + b[j]; }
}`

/** RMSNorm (Llama) over rows of width d: y = x / sqrt(mean(x²) + eps) · g. One workgroup per row. */
export const RMS_NORM = /* wgsl */ `
struct P { n: u32, d: u32, eps: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let t = li.x;
  let o = wg.x * p.d;
  var s = 0.0;
  for (var j = t; j < p.d; j = j + 256u) { s = s + x[o + j] * x[o + j]; }
  red[t] = s;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k = k >> 1u) {
    if (t < k) { red[t] = red[t] + red[t + k]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(red[0] / f32(p.d) + p.eps);
  for (var j = t; j < p.d; j = j + 256u) { y[o + j] = x[o + j] * inv * g[j]; }
}`

/**
 * out[outRow0 + i, j] = x[i, :] · W[:, j] + b[j], with W stored [inDim, outDim] (GPT-2 Conv1D layout).
 * Each thread computes one column for up to 4 rows, so a weight read is reused across rows.
 */
export const MATMUL = /* wgsl */ `
struct P { n: u32, inDim: u32, outDim: u32, outRow0: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  let i0 = id.y * 4u;
  if (j >= p.outDim || i0 >= p.n) { return; }
  let rows = min(4u, p.n - i0);
  var acc = vec4f(b[j]);
  for (var k = 0u; k < p.inDim; k = k + 1u) {
    let wk = w[k * p.outDim + j];
    acc.x = acc.x + x[i0 * p.inDim + k] * wk;
    if (rows > 1u) { acc.y = acc.y + x[(i0 + 1u) * p.inDim + k] * wk; }
    if (rows > 2u) { acc.z = acc.z + x[(i0 + 2u) * p.inDim + k] * wk; }
    if (rows > 3u) { acc.w = acc.w + x[(i0 + 3u) * p.inDim + k] * wk; }
  }
  for (var r = 0u; r < rows; r = r + 1u) { y[(p.outRow0 + i0 + r) * p.outDim + j] = acc[r]; }
}`

/**
 * out[outRow0 + i, outOff + j] (row stride outStride) = x[row0 + i, :] · W[j, :], with W stored [outDim, inDim]
 * (PyTorch nn.Linear layout; also the tied output matrix). One workgroup per output column and up to 4 rows: its 64
 * threads split the dot products and add up their parts, so the weight row is read once for the 4 rows.
 * Dispatch: x·y = columns (x at most 32768), z = ceil(n / 4).
 */
export const MATMUL_T = /* wgsl */ `
struct P { n: u32, inDim: u32, outDim: u32, row0: u32, outStride: u32, outOff: u32, outRow0: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec4f, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let j = wg.x + wg.y * 32768u;
  let i0 = wg.z * 4u;
  let t = li.x;
  let valid = j < p.outDim && i0 < p.n;
  let rows = select(0u, min(4u, p.n - i0), valid);
  var s = vec4f(0.0);
  if (valid) {
    let wo = j * p.inDim;
    let x0 = (p.row0 + i0) * p.inDim;
    for (var k = t; k < p.inDim; k = k + 64u) {
      let wk = w[wo + k];
      s.x = s.x + x[x0 + k] * wk;
      if (rows > 1u) { s.y = s.y + x[x0 + p.inDim + k] * wk; }
      if (rows > 2u) { s.z = s.z + x[x0 + 2u * p.inDim + k] * wk; }
      if (rows > 3u) { s.w = s.w + x[x0 + 3u * p.inDim + k] * wk; }
    }
  }
  red[t] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k = k >> 1u) {
    if (t < k) { red[t] = red[t] + red[t + k]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    for (var r = 0u; r < rows; r = r + 1u) { y[(p.outRow0 + i0 + r) * p.outStride + p.outOff + j] = red[0][r]; }
  }
}`

/**
 * Attention scores for the new rows: s[h, ii, j] = q(p0 + ii, h) · k(j, kvHead(h)) / sqrt(hd) for j ≤ p0 + ii,
 * 0 after it (the causal mask; the CPU turns these into -Infinity). Layout [H, n, T]. q and k are read from a row-major cache with the given
 * row stride and column offset, so the same shader serves GPT-2 (q|k|v rows) and grouped-query attention.
 */
export const SCORES = /* wgsl */ `
struct P { n: u32, T: u32, p0: u32, hd: u32, qStride: u32, qOff: u32, kStride: u32, kOff: u32, group: u32, scale: f32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read_write> s: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  let r = id.y; // h * n + ii
  if (j >= p.T) { return; }
  let h = r / p.n;
  let ii = r % p.n;
  let i = p.p0 + ii;
  if (j > i) { s[r * p.T + j] = 0.0; return; }
  let qo = i * p.qStride + p.qOff + h * p.hd;
  let ko = j * p.kStride + p.kOff + (h / p.group) * p.hd;
  var acc = 0.0;
  for (var t = 0u; t < p.hd; t = t + 1u) { acc = acc + q[qo + t] * k[ko + t]; }
  s[r * p.T + j] = acc * p.scale;
}`

/** Softmax of each score row over positions 0..p0+ii (later positions get probability 0). One workgroup per row. */
export const SOFTMAX = /* wgsl */ `
struct P { n: u32, T: u32, p0: u32, _a: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> pr: array<f32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) li: vec3u) {
  let r = wg.x;
  let t = li.x;
  let len = p.p0 + (r % p.n) + 1u;
  let o = r * p.T;
  var m = -3.4028234e38;
  for (var j = t; j < len; j = j + 64u) { m = max(m, s[o + j]); }
  red[t] = m;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k = k >> 1u) {
    if (t < k) { red[t] = max(red[t], red[t + k]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();
  var z = 0.0;
  for (var j = t; j < len; j = j + 64u) { z = z + exp(s[o + j] - mx); }
  red[t] = z;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k = k >> 1u) {
    if (t < k) { red[t] = red[t] + red[t + k]; }
    workgroupBarrier();
  }
  let sum = red[0];
  for (var j = t; j < p.T; j = j + 64u) {
    if (j < len) { pr[o + j] = exp(s[o + j] - mx) / sum; } else { pr[o + j] = 0.0; }
  }
}`

/**
 * Weighted sum of values: out[ii, h·hd + c] = Σ_j probs[h, ii, j] · v(j, kvHead(h))[c], times the head's factor
 * `scale[h]` (ablation: 1 = unchanged, 0 = switched off, which skips the sum).
 */
export const ATTN_V = /* wgsl */ `
struct P { n: u32, T: u32, p0: u32, hd: u32, nHead: u32, vStride: u32, vOff: u32, group: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pr: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> scale: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let col = id.x;
  let ii = id.y;
  let width = p.nHead * p.hd;
  if (col >= width || ii >= p.n) { return; }
  let h = col / p.hd;
  let c = col % p.hd;
  var acc = 0.0;
  if (scale[h] != 0.0) {
    let i = p.p0 + ii;
    let po = (h * p.n + ii) * p.T;
    let vo = p.vOff + (h / p.group) * p.hd + c;
    for (var j = 0u; j <= i; j = j + 1u) { acc = acc + pr[po + j] * v[j * p.vStride + vo]; }
    acc = acc * scale[h];
  }
  y[ii * width + col] = acc;
}`

/** y = a + b (residual connection) */
export const ADD = /* wgsl */ `
struct P { len: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65535u * 256u;
  if (i < p.len) { y[i] = a[i] + b[i]; }
}`

/** GELU, tanh approximation (GPT-2). The tanh argument is clamped: some GPUs return NaN for tanh of large values. */
export const GELU = /* wgsl */ `
struct P { len: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65535u * 256u;
  if (i >= p.len) { return; }
  let v = x[i];
  let u = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -15.0, 15.0);
  y[i] = 0.5 * v * (1.0 + tanh(u));
}`

/** y = y · s, in place (ablation factor of a whole attention or MLP output) */
export const SCALE = /* wgsl */ `
struct P { len: u32, s: f32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65535u * 256u;
  if (i < p.len) { y[i] = y[i] * p.s; }
}`

/** Steering: y[i, :] += s · vector for the new rows i, except the one at position 0 (in place). */
export const STEER = /* wgsl */ `
struct P { len: u32, d: u32, p0: u32, s: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> v: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65535u * 256u;
  if (i >= p.len || p.p0 + i / p.d == 0u) { return; }
  y[i] = y[i] + p.s * v[i % p.d];
}`


/**
 * SwiGLU (Llama MLP): y[i, k] = SiLU(gate[i, k]) · up[i, k], where each input row is gate | up (width 2F).
 * The exponent is clamped so that exp never overflows (SiLU of -80 or less is 0 in f32 anyway).
 */
export const SWIGLU = /* wgsl */ `
struct P { len: u32, F: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> gu: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 65535u * 256u;
  if (i >= p.len) { return; }
  let r = i / p.F;
  let k = i % p.F;
  let g = gu[r * 2u * p.F + k];
  y[i] = g / (1.0 + exp(min(-g, 80.0))) * gu[r * 2u * p.F + p.F + k];
}`

/**
 * RoPE (Llama), Hugging Face "rotate_half" convention: copies the q | k part (width W) of the new rows of the q|k|v
 * cache (row stride xStride) to the rope cache (row stride W) and rotates every head of size hd, pairing dimension c
 * with c + hd/2. cos and sin of each new row are computed on the CPU ([n, hd/2]), like the CPU pass does.
 */
export const ROPE = /* wgsl */ `
struct P { n: u32, W: u32, xStride: u32, p0: u32, hd: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read> sn: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let col = id.x;
  let ii = id.y;
  if (col >= p.W || ii >= p.n) { return; }
  let hh = p.hd / 2u;
  let c = col % p.hd;
  let xo = (p.p0 + ii) * p.xStride + col - c;
  var res: f32;
  if (c < hh) {
    let a = x[xo + c];
    let b = x[xo + c + hh];
    res = a * cs[ii * hh + c] - b * sn[ii * hh + c];
  } else {
    let k = c - hh;
    let a = x[xo + k];
    let b = x[xo + c];
    res = b * cs[ii * hh + k] + a * sn[ii * hh + k];
  }
  y[(p.p0 + ii) * p.W + col] = res;
}`
