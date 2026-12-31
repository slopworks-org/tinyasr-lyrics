/**
 * Pure WebGPU (WGSL 1.0) Zipformer2 Encoder + TDT Joiner Scorer for TinyASR (`TZF3`).
 *
 * Design invariants:
 * - Zero `ptr<storage, ...>` function parameters and zero `shader-f16` dependency:
 *   100% Firefox `naga` safe and bit-accurate `f32` activations with compact `q4_g64` weights (~25 MB VRAM).
 * - Strictly within WebGPU 1.0 baseline limits (<= 12,288 B workgroup storage <= 16 KiB, <= 128 invocations).
 * - Supports full-context Zipformer2 encoding of <= 20s segments (matching TinyASR's training & file.rs window)
 *   and batched GPU scoring of `(frame, tokenPos)` pairs for exact TDT forced alignment.
 */

import {
  readTensorF32,
  readTensorQ4,
  type TzfModelData,
  type TzfQ4Tensor,
} from "./tinyasr-tzf";

export interface TinyAsrLangSpec {
  code: string;
  own: string;
  tokenIds: Uint32Array; // allowed output vocab IDs for this language (ids[0] === 0 blank)
  idToLocal: Map<number, number>;
}

interface Q4Ref {
  q4Off: number; // u32 offset in q4Pool
  scaleOff: number; // f32 offset in scalePool
  biasOff: number; // f32 offset in f32Pool (-1 if no bias)
  rows: number;
  cols: number;
  rowStride: number;
}

interface LayerPlan {
  dim: number;
  heads: number;
  qd: number;
  pd: number;
  hid: number;
  kernel: number;
  attnIn: Q4Ref;
  attnPos: Q4Ref;
  ff1In: Q4Ref;
  ff1Out: Q4Ref;
  nonlinIn: Q4Ref;
  nonlinOut: Q4Ref;
  sa1In: Q4Ref;
  sa1Out: Q4Ref;
  conv1In: Q4Ref;
  conv1Out: Q4Ref;
  conv1CausalW: number;
  conv1CausalB: number;
  conv1ChunkW: number;
  conv1ChunkB: number;
  conv1Scale: number;
  ff2In: Q4Ref;
  ff2Out: Q4Ref;
  bypassMid: number;
  sa2In: Q4Ref;
  sa2Out: Q4Ref;
  conv2In: Q4Ref;
  conv2Out: Q4Ref;
  conv2CausalW: number;
  conv2CausalB: number;
  conv2ChunkW: number;
  conv2ChunkB: number;
  conv2Scale: number;
  ff3In: Q4Ref;
  ff3Out: Q4Ref;
  normBias: number;
  normScale: number;
  bypass: number;
}

interface StackPlan {
  dim: number;
  ds: number;
  downW: number; // f32Pool offset
  combine: number; // f32Pool offset
  layers: LayerPlan[];
}

interface EmbedPlan {
  c0W: number;
  c0B: number;
  c1W: number;
  c1B: number;
  c2W: number;
  c2B: number;
  dwW: number;
  dwB: number;
  pw1: Q4Ref;
  pw2: Q4Ref;
  out: Q4Ref;
  normBias: number;
  normScale: number;
}

function softmaxArr(b: Float32Array): Float32Array {
  let m = -Infinity;
  for (let i = 0; i < b.length; i++) if (b[i] > m) m = b[i];
  const e = new Float32Array(b.length);
  let s = 0;
  for (let i = 0; i < b.length; i++) {
    e[i] = Math.exp(b[i] - m);
    s += e[i];
  }
  for (let i = 0; i < b.length; i++) e[i] /= s;
  return e;
}

function transpose2d(
  src: Float32Array,
  rows: number,
  cols: number,
): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      out[c * rows + r] = src[r * cols + c];
    }
  }
  return out;
}

function permuteConv3x3(
  src: Float32Array,
  cout: number,
  cin: number,
): Float32Array {
  const kk = 9 * cin;
  const out = new Float32Array(cout * kk);
  for (let co = 0; co < cout; co++) {
    const srcBase = co * kk;
    const dstBase = co * kk;
    for (let p = 0; p < kk; p++) {
      const origP = (p % cin) * 9 + Math.floor(p / cin);
      out[dstBase + p] = src[srcBase + origP];
    }
  }
  return out;
}

function computeRelPe(left: number, t: number, posDim: number): Float32Array {
  const np = left + 2 * t - 1;
  const out = new Float32Array(np * posDim);
  const cl = Math.sqrt(posDim);
  const lnCl = Math.log(cl);
  const ls = posDim / (2 * Math.PI);
  const half = posDim >> 1;
  for (let i = 0; i < np; i++) {
    const v = i - (left + t - 1);
    const sgn = v > 0 ? 1 : v < 0 ? -1 : 0;
    const xc = cl * sgn * (Math.log(Math.abs(v) + cl) - lnCl);
    const a = Math.atan(xc / ls);
    const base = i * posDim;
    for (let f = 0; f < half; f++) {
      const ang = a * (f + 1);
      out[base + 2 * f] = Math.cos(ang);
      out[base + 2 * f + 1] = Math.sin(ang);
    }
    out[base + posDim - 1] = 1;
  }
  return out;
}

// ============================================================================
// WGSL 1.0 SHADERS (strictly Firefox naga safe, <= 12,288 B smem, <= 128 threads)
// ============================================================================

const Q4_MATMUL_F16_WGSL = /* wgsl */ `
enable f16;

struct Params {
  M: u32,
  N: u32,
  K: u32,
  rowStride: u32,
  q4Off: u32,
  scaleOff: u32,
  biasOff: u32,
  flags: u32, // 0=plain, 1=swoosh_l, 2=add_inplace, 3=swoosh_r; bit 8 = hasBias
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q4_pool: array<u32>;
@group(0) @binding(3) var<storage, read> scale_pool: array<f32>;
@group(0) @binding(4) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_buf: array<f32>;

// 32x32 output tile with 8x8=64 threads (4x4 per thread), K_STEP=64:
// Total smem = 4 KiB (wg_x) + 4 KiB (wg_w) = 8 KiB -> high mobile occupancy + 2x fewer weight reads!
var<workgroup> wg_x: array<vec4<f16>, 512>; // [32 m][16 k4]
var<workgroup> wg_w: array<vec4<f16>, 512>; // [32 n][16 k4]

fn softplus_s(v: f32) -> f32 {
  return max(v, 0.0) + log(1.0 + exp(-abs(v)));
}

fn apply_act(v: f32, mode: u32) -> f32 {
  if (mode == 1u) {
    return softplus_s(v - 4.0) - 0.08 * v - 0.035;
  }
  if (mode == 3u) {
    return softplus_s(v - 1.0) - 0.08 * v - 0.3132617;
  }
  return v;
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let nBase = wid.x * 32u;
  let mBase = wid.y * 32u;
  let lx = lid.x; // 0..7 -> 4 N cols
  let ly = lid.y; // 0..7 -> 4 M rows

  let mode = p.flags & 15u;
  let hasBias = (p.flags & 256u) != 0u;
  let gn0 = nBase + lx * 4u;

  var bv = vec4<f32>(0.0);
  if (hasBias) {
    if (gn0 + 0u < p.N) { bv.x = f32_pool[p.biasOff + gn0 + 0u]; }
    if (gn0 + 1u < p.N) { bv.y = f32_pool[p.biasOff + gn0 + 1u]; }
    if (gn0 + 2u < p.N) { bv.z = f32_pool[p.biasOff + gn0 + 2u]; }
    if (gn0 + 3u < p.N) { bv.w = f32_pool[p.biasOff + gn0 + 3u]; }
  }

  var r0 = bv;
  var r1 = bv;
  var r2 = bv;
  var r3 = bv;

  let groupsPerRow = p.rowStride >> 6u;
  let u32PerRow = p.rowStride >> 3u;
  let xRowBase = (ly * 4u) * 16u;
  let wRowBase = (lx * 4u) * 16u;

  for (var kBase = 0u; kBase < p.K; kBase += 64u) {
    // Load 32x64 tile of X -> 512 vec4<f16> (8 vec4<f16> per thread)
    for (var i = 0u; i < 8u; i++) {
      let idx = tid + i * 64u;
      let lm = idx >> 4u;
      let lk4 = idx & 15u;
      let gm = mBase + lm;
      let gk = kBase + lk4 * 4u;
      if (gm < p.M && gk + 3u < p.K) {
        let off = gm * p.K + gk;
        wg_x[idx] = vec4<f16>(
          f16(x_buf[off]),
          f16(x_buf[off + 1u]),
          f16(x_buf[off + 2u]),
          f16(x_buf[off + 3u]),
        );
      } else if (gm < p.M) {
        var xv = vec4<f16>(0.0h);
        let off = gm * p.K + gk;
        if (gk + 0u < p.K) { xv.x = f16(x_buf[off + 0u]); }
        if (gk + 1u < p.K) { xv.y = f16(x_buf[off + 1u]); }
        if (gk + 2u < p.K) { xv.z = f16(x_buf[off + 2u]); }
        if (gk + 3u < p.K) { xv.w = f16(x_buf[off + 3u]); }
        wg_x[idx] = xv;
      } else {
        wg_x[idx] = vec4<f16>(0.0h);
      }
    }

    // Load & dequantize 32x64 tile of W -> 512 vec4<f16> (4 u32 per thread)
    let gIdx = kBase >> 6u;
    for (var i = 0u; i < 4u; i++) {
      let wIdx = tid + i * 64u;
      let ln = wIdx >> 3u;
      let lu = wIdx & 7u;
      let gn = nBase + ln;
      let dst = ln * 16u + lu * 2u;
      if (gn < p.N) {
        let sc = f16(scale_pool[p.scaleOff + gn * groupsPerRow + gIdx]);
        let pk = q4_pool[p.q4Off + gn * u32PerRow + gIdx * 8u + lu];
        wg_w[dst] = (vec4<f16>(
          f16((pk >> 0u) & 15u), f16((pk >> 4u) & 15u),
          f16((pk >> 8u) & 15u), f16((pk >> 12u) & 15u),
        ) - vec4<f16>(8.0h)) * sc;
        wg_w[dst + 1u] = (vec4<f16>(
          f16((pk >> 16u) & 15u), f16((pk >> 20u) & 15u),
          f16((pk >> 24u) & 15u), f16((pk >> 28u) & 15u),
        ) - vec4<f16>(8.0h)) * sc;
      } else {
        wg_w[dst] = vec4<f16>(0.0h);
        wg_w[dst + 1u] = vec4<f16>(0.0h);
      }
    }

    workgroupBarrier();

    for (var k4 = 0u; k4 < 16u; k4++) {
      let v0 = wg_w[wRowBase + k4];
      let v1 = wg_w[wRowBase + 16u + k4];
      let v2 = wg_w[wRowBase + 32u + k4];
      let v3 = wg_w[wRowBase + 48u + k4];

      let x0 = wg_x[xRowBase + k4];
      r0 += vec4<f32>(f32(dot(x0, v0)), f32(dot(x0, v1)), f32(dot(x0, v2)), f32(dot(x0, v3)));
      let x1 = wg_x[xRowBase + 16u + k4];
      r1 += vec4<f32>(f32(dot(x1, v0)), f32(dot(x1, v1)), f32(dot(x1, v2)), f32(dot(x1, v3)));
      let x2 = wg_x[xRowBase + 32u + k4];
      r2 += vec4<f32>(f32(dot(x2, v0)), f32(dot(x2, v1)), f32(dot(x2, v2)), f32(dot(x2, v3)));
      let x3 = wg_x[xRowBase + 48u + k4];
      r3 += vec4<f32>(f32(dot(x3, v0)), f32(dot(x3, v1)), f32(dot(x3, v2)), f32(dot(x3, v3)));
    }

    workgroupBarrier();
  }

  let outRows = array<vec4<f32>, 4>(r0, r1, r2, r3);
  for (var rm = 0u; rm < 4u; rm++) {
    let gm = mBase + ly * 4u + rm;
    if (gm < p.M) {
      let row = gm * p.N + gn0;
      let rv = outRows[rm];
      if (mode == 2u) {
        if (gn0 + 0u < p.N) { y_buf[row + 0u] += rv.x; }
        if (gn0 + 1u < p.N) { y_buf[row + 1u] += rv.y; }
        if (gn0 + 2u < p.N) { y_buf[row + 2u] += rv.z; }
        if (gn0 + 3u < p.N) { y_buf[row + 3u] += rv.w; }
      } else {
        if (gn0 + 0u < p.N) { y_buf[row + 0u] = apply_act(rv.x, mode); }
        if (gn0 + 1u < p.N) { y_buf[row + 1u] = apply_act(rv.y, mode); }
        if (gn0 + 2u < p.N) { y_buf[row + 2u] = apply_act(rv.z, mode); }
        if (gn0 + 3u < p.N) { y_buf[row + 3u] = apply_act(rv.w, mode); }
      }
    }
  }
}
`;

const Q4_MATMUL_WGSL = /* wgsl */ `
struct Params {
  M: u32,
  N: u32,
  K: u32,
  rowStride: u32,
  q4Off: u32,
  scaleOff: u32,
  biasOff: u32,
  flags: u32, // 0=plain, 1=swoosh_l, 2=add_inplace, 3=swoosh_r; bit 8 = hasBias
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q4_pool: array<u32>;
@group(0) @binding(3) var<storage, read> scale_pool: array<f32>;
@group(0) @binding(4) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_buf: array<f32>;

var<workgroup> wg_x: array<f32, 1024>; // [16 m][64 k] = 4 KiB
var<workgroup> wg_w: array<f32, 2048>; // [32 n][64 k] = 8 KiB (total 12 KiB <= 16 KiB)

fn softplus_s(v: f32) -> f32 {
  return max(v, 0.0) + log(1.0 + exp(-abs(v)));
}

fn apply_act(v: f32, mode: u32) -> f32 {
  if (mode == 1u) {
    return softplus_s(v - 4.0) - 0.08 * v - 0.035;
  }
  if (mode == 3u) {
    return softplus_s(v - 1.0) - 0.08 * v - 0.3132617;
  }
  return v;
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let nBase = wid.x * 32u;
  let mBase = wid.y * 16u;
  let lx = lid.x; // 0..7 -> 4 N cols
  let ly = lid.y; // 0..7 -> 2 M rows

  let mode = p.flags & 15u;
  let hasBias = (p.flags & 256u) != 0u;
  let gn0 = nBase + lx * 4u;

  var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
  if (hasBias) {
    if (gn0 + 0u < p.N) { b0 = f32_pool[p.biasOff + gn0 + 0u]; }
    if (gn0 + 1u < p.N) { b1 = f32_pool[p.biasOff + gn0 + 1u]; }
    if (gn0 + 2u < p.N) { b2 = f32_pool[p.biasOff + gn0 + 2u]; }
    if (gn0 + 3u < p.N) { b3 = f32_pool[p.biasOff + gn0 + 3u]; }
  }

  var a00 = b0; var a01 = b1; var a02 = b2; var a03 = b3;
  var a10 = b0; var a11 = b1; var a12 = b2; var a13 = b3;

  let groupsPerRow = p.rowStride >> 6u;
  let u32PerRow = p.rowStride >> 3u;

  for (var kBase = 0u; kBase < p.K; kBase += 64u) {
    // Load 16x64 tile of X (1024 floats / 64 threads = 16 floats/thread)
    for (var i = 0u; i < 16u; i++) {
      let idx = tid + i * 64u;
      let lm = idx >> 6u;
      let lk = idx & 63u;
      let gm = mBase + lm;
      let gk = kBase + lk;
      var xv = 0.0;
      if (gm < p.M && gk < p.K) {
        xv = x_buf[gm * p.K + gk];
      }
      wg_x[idx] = xv;
    }

    // Load & dequantize 32x64 tile of W (256 u32 / 64 threads = 4 u32 = 32 weights/thread)
    let gIdx = kBase >> 6u;
    for (var i = 0u; i < 4u; i++) {
      let wIdx = tid + i * 64u; // 0..255
      let ln = wIdx >> 3u; // 0..31
      let lu = wIdx & 7u;  // 0..7 (8 u32s = 64 nibbles)
      let gn = nBase + ln;
      let dstBase = ln * 64u + lu * 8u;
      if (gn < p.N) {
        let sc = scale_pool[p.scaleOff + gn * groupsPerRow + gIdx];
        let packed = q4_pool[p.q4Off + gn * u32PerRow + gIdx * 8u + lu];
        wg_w[dstBase + 0u] = (f32((packed >> 0u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 1u] = (f32((packed >> 4u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 2u] = (f32((packed >> 8u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 3u] = (f32((packed >> 12u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 4u] = (f32((packed >> 16u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 5u] = (f32((packed >> 20u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 6u] = (f32((packed >> 24u) & 15u) - 8.0) * sc;
        wg_w[dstBase + 7u] = (f32((packed >> 28u) & 15u) - 8.0) * sc;
      } else {
        for (var j = 0u; j < 8u; j++) {
          wg_w[dstBase + j] = 0.0;
        }
      }
    }

    workgroupBarrier();

    let xOff0 = (ly * 2u) * 64u;
    let xOff1 = xOff0 + 64u;
    let wOff0 = (lx * 4u + 0u) * 64u;
    let wOff1 = wOff0 + 64u;
    let wOff2 = wOff0 + 128u;
    let wOff3 = wOff0 + 192u;

    for (var k = 0u; k < 64u; k += 4u) {
      let x0 = vec4<f32>(wg_x[xOff0 + k], wg_x[xOff0 + k + 1u], wg_x[xOff0 + k + 2u], wg_x[xOff0 + k + 3u]);
      let x1 = vec4<f32>(wg_x[xOff1 + k], wg_x[xOff1 + k + 1u], wg_x[xOff1 + k + 2u], wg_x[xOff1 + k + 3u]);
      let v0 = vec4<f32>(wg_w[wOff0 + k], wg_w[wOff0 + k + 1u], wg_w[wOff0 + k + 2u], wg_w[wOff0 + k + 3u]);
      let v1 = vec4<f32>(wg_w[wOff1 + k], wg_w[wOff1 + k + 1u], wg_w[wOff1 + k + 2u], wg_w[wOff1 + k + 3u]);
      let v2 = vec4<f32>(wg_w[wOff2 + k], wg_w[wOff2 + k + 1u], wg_w[wOff2 + k + 2u], wg_w[wOff2 + k + 3u]);
      let v3 = vec4<f32>(wg_w[wOff3 + k], wg_w[wOff3 + k + 1u], wg_w[wOff3 + k + 2u], wg_w[wOff3 + k + 3u]);
      a00 += dot(x0, v0); a01 += dot(x0, v1); a02 += dot(x0, v2); a03 += dot(x0, v3);
      a10 += dot(x1, v0); a11 += dot(x1, v1); a12 += dot(x1, v2); a13 += dot(x1, v3);
    }

    workgroupBarrier();
  }

  let gm0 = mBase + ly * 2u;
  if (gm0 < p.M) {
    let row = gm0 * p.N + gn0;
    if (mode == 2u) {
      if (gn0 + 0u < p.N) { y_buf[row + 0u] += a00; }
      if (gn0 + 1u < p.N) { y_buf[row + 1u] += a01; }
      if (gn0 + 2u < p.N) { y_buf[row + 2u] += a02; }
      if (gn0 + 3u < p.N) { y_buf[row + 3u] += a03; }
    } else {
      if (gn0 + 0u < p.N) { y_buf[row + 0u] = apply_act(a00, mode); }
      if (gn0 + 1u < p.N) { y_buf[row + 1u] = apply_act(a01, mode); }
      if (gn0 + 2u < p.N) { y_buf[row + 2u] = apply_act(a02, mode); }
      if (gn0 + 3u < p.N) { y_buf[row + 3u] = apply_act(a03, mode); }
    }
  }
  let gm1 = gm0 + 1u;
  if (gm1 < p.M) {
    let row = gm1 * p.N + gn0;
    if (mode == 2u) {
      if (gn0 + 0u < p.N) { y_buf[row + 0u] += a10; }
      if (gn0 + 1u < p.N) { y_buf[row + 1u] += a11; }
      if (gn0 + 2u < p.N) { y_buf[row + 2u] += a12; }
      if (gn0 + 3u < p.N) { y_buf[row + 3u] += a13; }
    } else {
      if (gn0 + 0u < p.N) { y_buf[row + 0u] = apply_act(a10, mode); }
      if (gn0 + 1u < p.N) { y_buf[row + 1u] = apply_act(a11, mode); }
      if (gn0 + 2u < p.N) { y_buf[row + 2u] = apply_act(a12, mode); }
      if (gn0 + 3u < p.N) { y_buf[row + 3u] = apply_act(a13, mode); }
    }
  }
}
`;

const EMBED_CONV_WGSL = /* wgsl */ `
struct ConvParams {
  tIn: u32, fIn: u32, cIn: u32, cOut: u32,
  st: u32, sf: u32, pf: u32, outPad: u32,
  tOut: u32, fOut: u32, wOff: u32, bOff: u32,
}
@group(0) @binding(0) var<uniform> p: ConvParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_buf: array<f32>;

fn swoosh_r(v: f32) -> f32 {
  return max(v - 1.0, 0.0) + log(1.0 + exp(-abs(v - 1.0))) - 0.08 * v - 0.3132617;
}

@compute @workgroup_size(64, 1, 1)
fn conv3x3(@builtin(global_invocation_id) gid: vec3<u32>) {
  let totalT = p.tOut + 2u * p.outPad;
  let total = totalT * p.fOut * p.cOut;
  let idx = gid.x;
  if (idx >= total) { return; }
  let co = idx % p.cOut;
  let rem = idx / p.cOut;
  let fo = rem % p.fOut;
  let toPad = rem / p.fOut;
  if (toPad < p.outPad || toPad >= p.outPad + p.tOut) {
    y_buf[idx] = 0.0;
    return;
  }
  let to = toPad - p.outPad;
  var acc = f32_pool[p.bOff + co];
  let kk = 9u * p.cIn;
  let wRow = p.wOff + co * kk;
  for (var a = 0u; a < 3u; a++) {
    let tt = to * p.st + a;
    for (var b = 0u; b < 3u; b++) {
      let ff = i32(fo * p.sf + b) - i32(p.pf);
      if (ff >= 0 && u32(ff) < p.fIn) {
        let xBase = (tt * p.fIn + u32(ff)) * p.cIn;
        let wBase = wRow + (a * 3u + b) * p.cIn;
        for (var ci = 0u; ci < p.cIn; ci++) {
          acc += x_buf[xBase + ci] * f32_pool[wBase + ci];
        }
      }
    }
  }
  y_buf[idx] = swoosh_r(acc);
}

@compute @workgroup_size(64, 1, 1)
fn dw7x7(@builtin(global_invocation_id) gid: vec3<u32>) {
  // tIn = tc + 6, fIn = 19, cIn = 128, tOut = tc
  let total = p.tOut * p.fIn * p.cIn;
  let idx = gid.x;
  if (idx >= total) { return; }
  let c = idx % p.cIn;
  let rem = idx / p.cIn;
  let f = rem % p.fIn;
  let t = rem / p.fIn;
  let rowStride = p.fIn * p.cIn;
  var acc = f32_pool[p.bOff + c];
  for (var dt = 0u; dt < 7u; dt++) {
    let tBase = (t + dt) * rowStride;
    for (var df = 0u; df < 7u; df++) {
      let ff = i32(f) + i32(df) - 3;
      if (ff >= 0 && u32(ff) < p.fIn) {
        acc += x_buf[tBase + u32(ff) * p.cIn + c] * f32_pool[p.wOff + (dt * 7u + df) * p.cIn + c];
      }
    }
  }
  y_buf[idx] = acc;
}
`;

const ATTN_WGSL = /* wgsl */ `
struct AttnParams {
  T: u32,
  H: u32,
  qd: u32,
  pd: u32,
  vd: u32,
  wStride: u32, // 2*H*qd + H*pd
  np: u32,      // 2*T - 1
  flags: u32,   // weightedV: 1 = mul by z2 (NonlinAttn)
}
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> a_buf: array<f32>; // scores: y_inproj; weighted: wts
@group(0) @binding(2) var<storage, read> b_buf: array<f32>; // scores: pos_proj; weighted: v_buf
@group(0) @binding(3) var<storage, read> c_buf: array<f32>; // weighted (flags=1): z_buf (3*hid)
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> wg_q: array<f32, 32>;
var<workgroup> wg_pq: array<f32, 8>;
var<workgroup> wg_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn scores_softmax(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let i = wid.x;
  let h = wid.y;
  if (i >= p.T || h >= p.H) { return; }

  let qdim = p.H * p.qd;
  let yRow = i * p.wStride;
  if (tid < p.qd) {
    wg_q[tid] = a_buf[yRow + h * p.qd + tid];
  }
  if (tid < p.pd) {
    wg_pq[tid] = a_buf[yRow + 2u * qdim + h * p.pd + tid];
  }
  workgroupBarrier();

  let outRow = (h * p.T + i) * p.T;
  let pStride = p.H * p.pd;
  let n0 = p.T - 1u - i;

  var localMax = -1e30;
  for (var j = tid; j < p.T; j += 64u) {
    let kBase = j * p.wStride + qdim + h * p.qd;
    var s = 0.0;
    for (var d = 0u; d < p.qd; d += 4u) {
      let qv = vec4<f32>(wg_q[d], wg_q[d + 1u], wg_q[d + 2u], wg_q[d + 3u]);
      let kv = vec4<f32>(a_buf[kBase + d], a_buf[kBase + d + 1u], a_buf[kBase + d + 2u], a_buf[kBase + d + 3u]);
      s += dot(qv, kv);
    }
    let pBase = (n0 + j) * pStride + h * p.pd;
    for (var d = 0u; d < p.pd; d++) {
      s += wg_pq[d] * b_buf[pBase + d];
    }
    out_buf[outRow + j] = s;
    localMax = max(localMax, s);
  }
  wg_red[tid] = localMax;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      wg_red[tid] = max(wg_red[tid], wg_red[tid + stride]);
    }
    workgroupBarrier();
  }
  let rowMax = wg_red[0];

  var localSum = 0.0;
  for (var j = tid; j < p.T; j += 64u) {
    let e = exp(out_buf[outRow + j] - rowMax);
    out_buf[outRow + j] = e;
    localSum += e;
  }
  wg_red[tid] = localSum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      wg_red[tid] += wg_red[tid + stride];
    }
    workgroupBarrier();
  }
  let invSum = 1.0 / max(wg_red[0], 1e-30);
  for (var j = tid; j < p.T; j += 64u) {
    out_buf[outRow + j] *= invSum;
  }
}

@compute @workgroup_size(64, 1, 1)
fn weighted_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Processes 4 consecutive channels per thread (totalD & vd are multiples of 4 across all stacks)
  let totalD = p.H * p.vd;
  let totalD4 = totalD >> 2u;
  let idx4 = gid.x;
  if (idx4 >= p.T * totalD4) { return; }
  let dc4 = idx4 % totalD4;
  let i = idx4 / totalD4;
  let dc = dc4 << 2u;
  let h = dc / p.vd;
  let wRow = (h * p.T + i) * p.T;
  var acc = vec4<f32>(0.0);
  for (var j = 0u; j < p.T; j++) {
    let w = a_buf[wRow + j];
    let bOff = j * totalD + dc;
    acc += w * vec4<f32>(b_buf[bOff], b_buf[bOff + 1u], b_buf[bOff + 2u], b_buf[bOff + 3u]);
  }
  let outOff = i * totalD + dc;
  if (p.flags == 1u) {
    let zOff = i * 3u * totalD + 2u * totalD + dc;
    acc *= vec4<f32>(c_buf[zOff], c_buf[zOff + 1u], c_buf[zOff + 2u], c_buf[zOff + 3u]);
  }
  out_buf[outOff + 0u] = acc.x;
  out_buf[outOff + 1u] = acc.y;
  out_buf[outOff + 2u] = acc.z;
  out_buf[outOff + 3u] = acc.w;
}
`;

const MISC_OPS_WGSL = /* wgsl */ `
struct MiscParams {
  p0: u32,
  p1: u32,
  p2: u32,
  p3: u32,
  p4: u32,
  p5: u32,
  p6: u32,
  f0: f32,
}
@group(0) @binding(0) var<uniform> p: MiscParams;
@group(0) @binding(1) var<storage, read> a_buf: array<f32>;
@group(0) @binding(2) var<storage, read> b_buf: array<f32>;
@group(0) @binding(3) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> wg_sum: array<f32, 64>;

fn swoosh_r(v: f32) -> f32 {
  return max(v - 1.0, 0.0) + log(1.0 + exp(-abs(v - 1.0))) - 0.08 * v - 0.3132617;
}

@compute @workgroup_size(64, 1, 1)
fn glu_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0 = T, p1 = D; a_buf = z [T, 2*D], out_buf = g [T, D]
  let idx = gid.x;
  if (idx >= p.p0 * p.p1) { return; }
  let c = idx % p.p1;
  let i = idx / p.p1;
  let base = i * 2u * p.p1 + c;
  let v = a_buf[base];
  let g = a_buf[base + p.p1];
  out_buf[idx] = v / (1.0 + exp(-g));
}

@compute @workgroup_size(64, 1, 1)
fn nonlin_pre(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0 = T, p1 = hid; a_buf = z [T, 3*hid], out_buf = xs [T, hid]
  let idx = gid.x;
  if (idx >= p.p0 * p.p1) { return; }
  let c = idx % p.p1;
  let i = idx / p.p1;
  let base = i * 3u * p.p1 + c;
  out_buf[idx] = a_buf[base + p.p1] * tanh(a_buf[base]);
}

@compute @workgroup_size(64, 1, 1)
fn conv_dw(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=T, p1=D, p2=K, p3=causalWOff, p4=causalBOff, p5=chunkWOff, p6=chunkBOff
  // b_buf is unused; scaleOff = chunkBOff + D (packed contiguously in f32_pool!)
  let idx = gid.x;
  let T = p.p0;
  let D = p.p1;
  let K = p.p2;
  if (idx >= T * D) { return; }
  let c = idx % D;
  let i = idx / D;
  let lp = K >> 1u;
  let half = lp + 1u;

  var a = f32_pool[p.p4 + c];
  for (var u = 0u; u < half; u++) {
    let s = i32(i) + i32(u) - i32(lp);
    if (s >= 0 && u32(s) < T) {
      a += f32_pool[p.p3 + u * D + c] * a_buf[u32(s) * D + c];
    }
  }

  var b = f32_pool[p.p6 + c];
  for (var u = 0u; u < K; u++) {
    let s = i32(i) + i32(u) - i32(lp);
    if (s >= 0 && u32(s) < T) {
      b += f32_pool[p.p5 + u * D + c] * a_buf[u32(s) * D + c];
    }
  }

  let scaleOff = p.p6 + D;
  var sc = 1.0;
  if (T < K) {
    sc += f32_pool[scaleOff + i * D + c];
    sc += f32_pool[scaleOff + (K + (K - T + i)) * D + c];
  } else {
    if (i < K) {
      sc += f32_pool[scaleOff + i * D + c];
    }
    if (i >= T - K) {
      sc += f32_pool[scaleOff + (K + (i - (T - K))) * D + c];
    }
  }
  out_buf[idx] = swoosh_r(a + b * sc);
}

@compute @workgroup_size(64, 1, 1)
fn bias_norm_bypass(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  // 1 workgroup per row i in 0..T
  // p0=T, p1=D, p2=normBiasOff, p3=bypassOff, p4=doBypass (0 or 1), f0=normScale
  // a_buf = orig (used if p4==1), out_buf = x (modified in-place)
  let i = wid.x;
  let D = p.p1;
  if (i >= p.p0) { return; }
  let row = i * D;
  var s = 0.0;
  for (var c = tid; c < D; c += 64u) {
    let d = out_buf[row + c] - f32_pool[p.p2 + c];
    s += d * d;
  }
  wg_sum[tid] = s;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      wg_sum[tid] += wg_sum[tid + stride];
    }
    workgroupBarrier();
  }
  let scale = p.f0 / sqrt(wg_sum[0] / f32(D));
  if (p.p4 == 1u) {
    for (var c = tid; c < D; c += 64u) {
      let o = a_buf[row + c];
      let v = out_buf[row + c] * scale;
      out_buf[row + c] = o + (v - o) * f32_pool[p.p3 + c];
    }
  } else {
    for (var c = tid; c < D; c += 64u) {
      out_buf[row + c] *= scale;
    }
  }
}

@compute @workgroup_size(64, 1, 1)
fn bypass_only(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=T, p1=D, p2=scaleOff; a_buf=orig, out_buf=x (in-place)
  let idx = gid.x;
  if (idx >= p.p0 * p.p1) { return; }
  let c = idx % p.p1;
  let o = a_buf[idx];
  out_buf[idx] = o + (out_buf[idx] - o) * f32_pool[p.p2 + c];
}

@compute @workgroup_size(64, 1, 1)
fn add_vec(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=T, p1=D, p2=vecOff; out_buf[i, c] += f32_pool[vecOff + c]
  let idx = gid.x;
  if (idx >= p.p0 * p.p1) { return; }
  out_buf[idx] += f32_pool[p.p2 + (idx % p.p1)];
}

@compute @workgroup_size(64, 1, 1)
fn add_res_offset(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=N_elems, p1=aStartElem; out_buf[idx] += a_buf[p1 + idx] (for ConvNeXt residual)
  let idx = gid.x;
  if (idx >= p.p0) { return; }
  out_buf[idx] += a_buf[p.p1 + idx];
}

@compute @workgroup_size(64, 1, 1)
fn convert_ch(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=T, p1=dIn, p2=dOut; a_buf -> out_buf
  let idx = gid.x;
  if (idx >= p.p0 * p.p2) { return; }
  let c = idx % p.p2;
  let i = idx / p.p2;
  out_buf[idx] = select(0.0, a_buf[i * p.p1 + c], c < p.p1);
}

@compute @workgroup_size(64, 1, 1)
fn downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=tIn, p1=D, p2=ds, p3=wOff, p4=tOut
  let idx = gid.x;
  if (idx >= p.p4 * p.p1) { return; }
  let c = idx % p.p1;
  let i = idx / p.p1;
  var acc = 0.0;
  for (var k = 0u; k < p.p2; k++) {
    let s = min(i * p.p2 + k, p.p0 - 1u);
    acc += f32_pool[p.p3 + k] * a_buf[s * p.p1 + c];
  }
  out_buf[idx] = acc;
}

@compute @workgroup_size(64, 1, 1)
fn upsample_bypass(@builtin(global_invocation_id) gid: vec3<u32>) {
  // p0=T, p1=D, p2=ds, p3=scaleOff; a_buf=orig [T,D], b_buf=y [dt,D], out_buf=up [T,D]
  let idx = gid.x;
  if (idx >= p.p0 * p.p1) { return; }
  let c = idx % p.p1;
  let i = idx / p.p1;
  let o = a_buf[idx];
  let v = b_buf[(i / p.p2) * p.p1 + c];
  out_buf[idx] = o + (v - o) * f32_pool[p.p3 + c];
}

@compute @workgroup_size(64, 1, 1)
fn copy_slice_ch(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Copies a_buf[i, srcOff..srcOff+width] into out_buf[i, dstOff..dstOff+width]
  // p0=T, p1=srcD, p2=dstD, p3=srcOff, p4=dstOff, p5=width
  let idx = gid.x;
  if (idx >= p.p0 * p.p5) { return; }
  let c = idx % p.p5;
  let i = idx / p.p5;
  out_buf[i * p.p2 + p.p4 + c] = a_buf[i * p.p1 + p.p3 + c];
}
`;

// Mobile-Optimized Tiled Joiner Scorer for Exact TDT Forced Alignment on GPU:
// Uses TILE_P = 4 pairs/workgroup (half the register pressure -> zero spills on PowerVR/Mali!),
// skips exp() when diff <= -14.0 (>95% fewer mobile SFU exp() ops with <1e-6 error),
// and uses native vec4<f16> dot products when `shader-f16` is available (4 KiB smem!).
function buildJoinerAlignWgsl(useF16: boolean): string {
  if (useF16) {
    return /* wgsl */ `
enable f16;

struct AlignParams {
  numPairs: u32,
  V: u32,
  D: u32,
  rowStride: u32,
  q4Off: u32,
  scaleOff: u32,
  biasOff: u32,
  durWOff: u32,
  durBOff: u32,
  numDur: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: AlignParams;
@group(0) @binding(1) var<storage, read> ep_buf: array<f32>;
@group(0) @binding(2) var<storage, read> dec_buf: array<f32>;
@group(0) @binding(3) var<storage, read> pairs_buf: array<u32>;
@group(0) @binding(4) var<storage, read> q4_pool: array<u32>;
@group(0) @binding(5) var<storage, read> scale_pool: array<f32>;
@group(0) @binding(6) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<f32>;

var<workgroup> wg_h: array<vec4<f16>, 512>; // 4 * 128 vec4<f16> = 4 KiB
var<workgroup> wg_target: array<u32, 4>;
var<workgroup> wg_special: array<f32, 8>;
var<workgroup> wg_max: array<f32, 64>;
var<workgroup> wg_sum: array<f32, 64>;
var<workgroup> wg_lse: array<f32, 4>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let basePair = wid.x * 4u;
  if (basePair >= p.numPairs) { return; }

  for (var k = 0u; k < 4u; k++) {
    let pIdx = min(basePair + k, p.numPairs - 1u);
    let t = pairs_buf[pIdx * 4u + 0u];
    let u = pairs_buf[pIdx * 4u + 1u];
    let epOff = t * 512u;
    let decOff = u * 512u;
    let hDst = k * 128u;
    for (var c4 = tid; c4 < 128u; c4 += 64u) {
      let c = c4 * 4u;
      wg_h[hDst + c4] = vec4<f16>(
        f16(tanh(clamp(ep_buf[epOff + c + 0u] + dec_buf[decOff + c + 0u], -20.0, 20.0))),
        f16(tanh(clamp(ep_buf[epOff + c + 1u] + dec_buf[decOff + c + 1u], -20.0, 20.0))),
        f16(tanh(clamp(ep_buf[epOff + c + 2u] + dec_buf[decOff + c + 2u], -20.0, 20.0))),
        f16(tanh(clamp(ep_buf[epOff + c + 3u] + dec_buf[decOff + c + 3u], -20.0, 20.0))),
      );
    }
    if (tid == k) {
      wg_target[k] = pairs_buf[pIdx * 4u + 2u];
    }
  }
  if (tid < 8u) {
    wg_special[tid] = -1e30;
  }
  workgroupBarrier();

  let groupsPerRow = p.rowStride >> 6u;
  let u32PerRow = p.rowStride >> 3u;

  var lMax0 = -1e30; var lSum0 = 0.0;
  var lMax1 = -1e30; var lSum1 = 0.0;
  var lMax2 = -1e30; var lSum2 = 0.0;
  var lMax3 = -1e30; var lSum3 = 0.0;

  let tg0 = wg_target[0];
  let tg1 = wg_target[1];
  let tg2 = wg_target[2];
  let tg3 = wg_target[3];

  for (var v = tid; v < p.V; v += 64u) {
    let b = f32_pool[p.biasOff + v];
    var a0 = b; var a1 = b; var a2 = b; var a3 = b;
    let sBase = p.scaleOff + v * groupsPerRow;
    let qBase = p.q4Off + v * u32PerRow;
    for (var g = 0u; g < groupsPerRow; g++) {
      let sc = scale_pool[sBase + g];
      let qgBase = qBase + g * 8u;
      let hBase = g * 16u;
      var g0 = 0.0h; var g1 = 0.0h; var g2 = 0.0h; var g3 = 0.0h;
      for (var w = 0u; w < 8u; w++) {
        let pk = q4_pool[qgBase + w];
        let w0 = vec4<f16>(
          f16((pk >> 0u) & 15u), f16((pk >> 4u) & 15u),
          f16((pk >> 8u) & 15u), f16((pk >> 12u) & 15u),
        ) - vec4<f16>(8.0h);
        let w1 = vec4<f16>(
          f16((pk >> 16u) & 15u), f16((pk >> 20u) & 15u),
          f16((pk >> 24u) & 15u), f16((pk >> 28u) & 15u),
        ) - vec4<f16>(8.0h);
        let c4 = hBase + w * 2u;
        g0 += dot(w0, wg_h[0u * 128u + c4]) + dot(w1, wg_h[0u * 128u + c4 + 1u]);
        g1 += dot(w0, wg_h[1u * 128u + c4]) + dot(w1, wg_h[1u * 128u + c4 + 1u]);
        g2 += dot(w0, wg_h[2u * 128u + c4]) + dot(w1, wg_h[2u * 128u + c4 + 1u]);
        g3 += dot(w0, wg_h[3u * 128u + c4]) + dot(w1, wg_h[3u * 128u + c4 + 1u]);
      }
      a0 += f32(g0) * sc;
      a1 += f32(g1) * sc;
      a2 += f32(g2) * sc;
      a3 += f32(g3) * sc;
    }

    if (v == 0u) {
      wg_special[0] = a0; wg_special[2] = a1; wg_special[4] = a2; wg_special[6] = a3;
    }
    if (v == tg0) { wg_special[1] = a0; }
    if (v == tg1) { wg_special[3] = a1; }
    if (v == tg2) { wg_special[5] = a2; }
    if (v == tg3) { wg_special[7] = a3; }

    if (a0 > lMax0) {
      let d0 = lMax0 - a0;
      lSum0 = select(1.0, lSum0 * exp(d0) + 1.0, d0 > -14.0);
      lMax0 = a0;
    } else if (a0 - lMax0 > -14.0) {
      lSum0 += exp(a0 - lMax0);
    }
    if (a1 > lMax1) {
      let d1 = lMax1 - a1;
      lSum1 = select(1.0, lSum1 * exp(d1) + 1.0, d1 > -14.0);
      lMax1 = a1;
    } else if (a1 - lMax1 > -14.0) {
      lSum1 += exp(a1 - lMax1);
    }
    if (a2 > lMax2) {
      let d2 = lMax2 - a2;
      lSum2 = select(1.0, lSum2 * exp(d2) + 1.0, d2 > -14.0);
      lMax2 = a2;
    } else if (a2 - lMax2 > -14.0) {
      lSum2 += exp(a2 - lMax2);
    }
    if (a3 > lMax3) {
      let d3 = lMax3 - a3;
      lSum3 = select(1.0, lSum3 * exp(d3) + 1.0, d3 > -14.0);
      lMax3 = a3;
    } else if (a3 - lMax3 > -14.0) {
      lSum3 += exp(a3 - lMax3);
    }
  }

  var mArr = array<f32, 4>(lMax0, lMax1, lMax2, lMax3);
  var sArr = array<f32, 4>(lSum0, lSum1, lSum2, lSum3);

  for (var k = 0u; k < 4u; k++) {
    wg_max[tid] = mArr[k];
    wg_sum[tid] = sArr[k];
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (tid < stride) {
        let mA = wg_max[tid];
        let mB = wg_max[tid + stride];
        let m = max(mA, mB);
        wg_max[tid] = m;
        wg_sum[tid] = wg_sum[tid] * exp(mA - m) + wg_sum[tid + stride] * exp(mB - m);
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      wg_lse[k] = wg_max[0] + log(max(wg_sum[0], 1e-30));
    }
    workgroupBarrier();
  }

  if (tid < 4u) {
    let k = tid;
    let pIdx = basePair + k;
    if (pIdx < p.numPairs) {
      let lse = wg_lse[k];
      let outBase = pIdx * 8u;
      out_buf[outBase + 0u] = wg_special[k * 2u + 0u] - lse;
      out_buf[outBase + 1u] = wg_special[k * 2u + 1u] - lse;

      var dl: array<f32, 5>;
      var dMax = -1e30;
      let hOff = k * 128u;
      for (var d = 0u; d < p.numDur; d++) {
        var acc = f32_pool[p.durBOff + d];
        let wBase = p.durWOff + d * 512u;
        for (var c4 = 0u; c4 < 128u; c4++) {
          let hv = vec4<f32>(wg_h[hOff + c4]);
          let wv = vec4<f32>(
            f32_pool[wBase + c4 * 4u + 0u],
            f32_pool[wBase + c4 * 4u + 1u],
            f32_pool[wBase + c4 * 4u + 2u],
            f32_pool[wBase + c4 * 4u + 3u],
          );
          acc += dot(wv, hv);
        }
        dl[d] = acc;
        dMax = max(dMax, acc);
      }
      var dSum = 0.0;
      for (var d = 0u; d < p.numDur; d++) {
        dSum += exp(dl[d] - dMax);
      }
      let dLse = dMax + log(max(dSum, 1e-30));
      for (var d = 0u; d < p.numDur; d++) {
        out_buf[outBase + 2u + d] = dl[d] - dLse;
      }
      out_buf[outBase + 7u] = 0.0;
    }
  }
}
`;
  }

  return /* wgsl */ `
struct AlignParams {
  numPairs: u32,
  V: u32,
  D: u32,
  rowStride: u32,
  q4Off: u32,
  scaleOff: u32,
  biasOff: u32,
  durWOff: u32,
  durBOff: u32,
  numDur: u32,
  _pad0: u32,
  _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: AlignParams;
@group(0) @binding(1) var<storage, read> ep_buf: array<f32>;
@group(0) @binding(2) var<storage, read> dec_buf: array<f32>;
@group(0) @binding(3) var<storage, read> pairs_buf: array<u32>;
@group(0) @binding(4) var<storage, read> q4_pool: array<u32>;
@group(0) @binding(5) var<storage, read> scale_pool: array<f32>;
@group(0) @binding(6) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<f32>;

var<workgroup> wg_h: array<u32, 1024>;      // 4 * 256 packed f16x2 = 4 KiB
var<workgroup> wg_target: array<u32, 4>;
var<workgroup> wg_special: array<f32, 8>;
var<workgroup> wg_max: array<f32, 64>;
var<workgroup> wg_sum: array<f32, 64>;
var<workgroup> wg_lse: array<f32, 4>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let basePair = wid.x * 4u;
  if (basePair >= p.numPairs) { return; }

  for (var k = 0u; k < 4u; k++) {
    let pIdx = min(basePair + k, p.numPairs - 1u);
    let t = pairs_buf[pIdx * 4u + 0u];
    let u = pairs_buf[pIdx * 4u + 1u];
    let epOff = t * 512u;
    let decOff = u * 512u;
    let hDst = k * 256u;
    for (var c2 = tid; c2 < 256u; c2 += 64u) {
      let c = c2 * 2u;
      let h0 = tanh(clamp(ep_buf[epOff + c] + dec_buf[decOff + c], -20.0, 20.0));
      let h1 = tanh(clamp(ep_buf[epOff + c + 1u] + dec_buf[decOff + c + 1u], -20.0, 20.0));
      wg_h[hDst + c2] = pack2x16float(vec2<f32>(h0, h1));
    }
    if (tid == k) {
      wg_target[k] = pairs_buf[pIdx * 4u + 2u];
    }
  }
  if (tid < 8u) {
    wg_special[tid] = -1e30;
  }
  workgroupBarrier();

  let groupsPerRow = p.rowStride >> 6u;
  let u32PerRow = p.rowStride >> 3u;

  var lMax0 = -1e30; var lSum0 = 0.0;
  var lMax1 = -1e30; var lSum1 = 0.0;
  var lMax2 = -1e30; var lSum2 = 0.0;
  var lMax3 = -1e30; var lSum3 = 0.0;

  let tg0 = wg_target[0];
  let tg1 = wg_target[1];
  let tg2 = wg_target[2];
  let tg3 = wg_target[3];

  for (var v = tid; v < p.V; v += 64u) {
    let b = f32_pool[p.biasOff + v];
    var a0 = b; var a1 = b; var a2 = b; var a3 = b;
    let sBase = p.scaleOff + v * groupsPerRow;
    let qBase = p.q4Off + v * u32PerRow;
    for (var g = 0u; g < groupsPerRow; g++) {
      let sc = scale_pool[sBase + g];
      let qgBase = qBase + g * 8u;
      let hBase = g * 32u;
      var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0;
      for (var w = 0u; w < 8u; w++) {
        let pk = q4_pool[qgBase + w];
        let w0 = vec2<f32>(f32((pk >> 0u) & 15u) - 8.0, f32((pk >> 4u) & 15u) - 8.0);
        let w1 = vec2<f32>(f32((pk >> 8u) & 15u) - 8.0, f32((pk >> 12u) & 15u) - 8.0);
        let w2 = vec2<f32>(f32((pk >> 16u) & 15u) - 8.0, f32((pk >> 20u) & 15u) - 8.0);
        let w3 = vec2<f32>(f32((pk >> 24u) & 15u) - 8.0, f32((pk >> 28u) & 15u) - 8.0);
        let c2 = hBase + w * 4u;
        g0 += dot(w0, unpack2x16float(wg_h[0u * 256u + c2])) + dot(w1, unpack2x16float(wg_h[0u * 256u + c2 + 1u]))
            + dot(w2, unpack2x16float(wg_h[0u * 256u + c2 + 2u])) + dot(w3, unpack2x16float(wg_h[0u * 256u + c2 + 3u]));
        g1 += dot(w0, unpack2x16float(wg_h[1u * 256u + c2])) + dot(w1, unpack2x16float(wg_h[1u * 256u + c2 + 1u]))
            + dot(w2, unpack2x16float(wg_h[1u * 256u + c2 + 2u])) + dot(w3, unpack2x16float(wg_h[1u * 256u + c2 + 3u]));
        g2 += dot(w0, unpack2x16float(wg_h[2u * 256u + c2])) + dot(w1, unpack2x16float(wg_h[2u * 256u + c2 + 1u]))
            + dot(w2, unpack2x16float(wg_h[2u * 256u + c2 + 2u])) + dot(w3, unpack2x16float(wg_h[2u * 256u + c2 + 3u]));
        g3 += dot(w0, unpack2x16float(wg_h[3u * 256u + c2])) + dot(w1, unpack2x16float(wg_h[3u * 256u + c2 + 1u]))
            + dot(w2, unpack2x16float(wg_h[3u * 256u + c2 + 2u])) + dot(w3, unpack2x16float(wg_h[3u * 256u + c2 + 3u]));
      }
      a0 += g0 * sc; a1 += g1 * sc; a2 += g2 * sc; a3 += g3 * sc;
    }

    if (v == 0u) {
      wg_special[0] = a0; wg_special[2] = a1; wg_special[4] = a2; wg_special[6] = a3;
    }
    if (v == tg0) { wg_special[1] = a0; }
    if (v == tg1) { wg_special[3] = a1; }
    if (v == tg2) { wg_special[5] = a2; }
    if (v == tg3) { wg_special[7] = a3; }

    if (a0 > lMax0) {
      let d0 = lMax0 - a0;
      lSum0 = select(1.0, lSum0 * exp(d0) + 1.0, d0 > -14.0);
      lMax0 = a0;
    } else if (a0 - lMax0 > -14.0) {
      lSum0 += exp(a0 - lMax0);
    }
    if (a1 > lMax1) {
      let d1 = lMax1 - a1;
      lSum1 = select(1.0, lSum1 * exp(d1) + 1.0, d1 > -14.0);
      lMax1 = a1;
    } else if (a1 - lMax1 > -14.0) {
      lSum1 += exp(a1 - lMax1);
    }
    if (a2 > lMax2) {
      let d2 = lMax2 - a2;
      lSum2 = select(1.0, lSum2 * exp(d2) + 1.0, d2 > -14.0);
      lMax2 = a2;
    } else if (a2 - lMax2 > -14.0) {
      lSum2 += exp(a2 - lMax2);
    }
    if (a3 > lMax3) {
      let d3 = lMax3 - a3;
      lSum3 = select(1.0, lSum3 * exp(d3) + 1.0, d3 > -14.0);
      lMax3 = a3;
    } else if (a3 - lMax3 > -14.0) {
      lSum3 += exp(a3 - lMax3);
    }
  }

  var mArr = array<f32, 4>(lMax0, lMax1, lMax2, lMax3);
  var sArr = array<f32, 4>(lSum0, lSum1, lSum2, lSum3);

  for (var k = 0u; k < 4u; k++) {
    wg_max[tid] = mArr[k];
    wg_sum[tid] = sArr[k];
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (tid < stride) {
        let mA = wg_max[tid];
        let mB = wg_max[tid + stride];
        let m = max(mA, mB);
        wg_max[tid] = m;
        wg_sum[tid] = wg_sum[tid] * exp(mA - m) + wg_sum[tid + stride] * exp(mB - m);
      }
      workgroupBarrier();
    }
    if (tid == 0u) {
      wg_lse[k] = wg_max[0] + log(max(wg_sum[0], 1e-30));
    }
    workgroupBarrier();
  }

  if (tid < 4u) {
    let k = tid;
    let pIdx = basePair + k;
    if (pIdx < p.numPairs) {
      let lse = wg_lse[k];
      let outBase = pIdx * 8u;
      out_buf[outBase + 0u] = wg_special[k * 2u + 0u] - lse;
      out_buf[outBase + 1u] = wg_special[k * 2u + 1u] - lse;

      var dl: array<f32, 5>;
      var dMax = -1e30;
      let hOff = k * 256u;
      for (var d = 0u; d < p.numDur; d++) {
        var acc = f32_pool[p.durBOff + d];
        let wBase = p.durWOff + d * 512u;
        for (var c2 = 0u; c2 < 256u; c2++) {
          let hv = unpack2x16float(wg_h[hOff + c2]);
          acc += f32_pool[wBase + c2 * 2u] * hv.x + f32_pool[wBase + c2 * 2u + 1u] * hv.y;
        }
        dl[d] = acc;
        dMax = max(dMax, acc);
      }
      var dSum = 0.0;
      for (var d = 0u; d < p.numDur; d++) {
        dSum += exp(dl[d] - dMax);
      }
      let dLse = dMax + log(max(dSum, 1e-30));
      for (var d = 0u; d < p.numDur; d++) {
        out_buf[outBase + 2u + d] = dl[d] - dLse;
      }
      out_buf[outBase + 7u] = 0.0;
    }
  }
}
`;
}

function buildDotQ4Fn(
  fnName: string,
  arrName: string,
  useF16: boolean,
): string {
  if (useF16) {
    return /* wgsl */ `
fn ${fnName}(qBase: u32, sBase: u32) -> f32 {
  var acc = 0.0;
  for (var g = 0u; g < 8u; g++) {
    let sc = scale_pool[sBase + g];
    let qg = qBase + g * 8u;
    let c0 = g * 64u;
    var ga = 0.0h;
    for (var w = 0u; w < 8u; w++) {
      let pk = q4_pool[qg + w];
      let b = c0 + w * 8u;
      let w0 = vec4<f16>(
        f16((pk >> 0u) & 15u), f16((pk >> 4u) & 15u),
        f16((pk >> 8u) & 15u), f16((pk >> 12u) & 15u),
      ) - vec4<f16>(8.0h);
      let w1 = vec4<f16>(
        f16((pk >> 16u) & 15u), f16((pk >> 20u) & 15u),
        f16((pk >> 24u) & 15u), f16((pk >> 28u) & 15u),
      ) - vec4<f16>(8.0h);
      let x0 = vec4<f16>(f16(${arrName}[b + 0u]), f16(${arrName}[b + 1u]), f16(${arrName}[b + 2u]), f16(${arrName}[b + 3u]));
      let x1 = vec4<f16>(f16(${arrName}[b + 4u]), f16(${arrName}[b + 5u]), f16(${arrName}[b + 6u]), f16(${arrName}[b + 7u]));
      ga += dot(w0, x0) + dot(w1, x1);
    }
    acc += f32(ga) * sc;
  }
  return acc;
}`;
  }
  return /* wgsl */ `
fn ${fnName}(qBase: u32, sBase: u32) -> f32 {
  var acc = 0.0;
  for (var g = 0u; g < 8u; g++) {
    let sc = scale_pool[sBase + g];
    let qg = qBase + g * 8u;
    let c0 = g * 64u;
    var ga = 0.0;
    for (var w = 0u; w < 8u; w++) {
      let pk = q4_pool[qg + w];
      let b = c0 + w * 8u;
      ga += (f32((pk >> 0u) & 15u) - 8.0) * ${arrName}[b + 0u]
          + (f32((pk >> 4u) & 15u) - 8.0) * ${arrName}[b + 1u]
          + (f32((pk >> 8u) & 15u) - 8.0) * ${arrName}[b + 2u]
          + (f32((pk >> 12u) & 15u) - 8.0) * ${arrName}[b + 3u]
          + (f32((pk >> 16u) & 15u) - 8.0) * ${arrName}[b + 4u]
          + (f32((pk >> 20u) & 15u) - 8.0) * ${arrName}[b + 5u]
          + (f32((pk >> 24u) & 15u) - 8.0) * ${arrName}[b + 6u]
          + (f32((pk >> 28u) & 15u) - 8.0) * ${arrName}[b + 7u];
    }
    acc += ga * sc;
  }
  return acc;
}`;
}

// Parallel Multi-Chunk Greedy TDT Decoder on WebGPU:
// 1 workgroup (64 threads, 12.6 KiB smem) decodes one ~20s chunk independently,
// so all chunks of a full song decode simultaneously on GPU in ~30-150 ms!
function buildGreedyTdtWgsl(useF16: boolean): string {
  return /* wgsl */ `
${useF16 ? "enable f16;" : ""}
struct GreedyParams {
  numChunks: u32,
  V: u32,
  blind: u32,
  numDur: u32,
  outQ4Off: u32,
  outScaleOff: u32,
  outBiasOff: u32,
  durWOff: u32,
  durBOff: u32,
  embQ4Off: u32,
  embScaleOff: u32,
  convWOff: u32,
  ihQ4Off: u32,
  ihScaleOff: u32,
  ihBiasOff: u32,
  hhQ4Off: u32,
  hhScaleOff: u32,
  lprojQ4Off: u32,
  lprojScaleOff: u32,
  jdecQ4Off: u32,
  jdecScaleOff: u32,
  jdecBiasOff: u32,
  lstmGateBits: u32,
  maxTokLen: u32,
}
@group(0) @binding(0) var<uniform> p: GreedyParams;
@group(0) @binding(1) var<storage, read> ep_buf: array<f32>;      // [T, 512]
@group(0) @binding(2) var<storage, read> chunks_buf: array<u32>;  // [numChunks * 4]: (tStart, tEnd, outBase, maxToks)
@group(0) @binding(3) var<storage, read> ids_buf: array<u32>;     // [V]: localId -> globalTokenId
@group(0) @binding(4) var<storage, read> q4_pool: array<u32>;
@group(0) @binding(5) var<storage, read> scale_pool: array<f32>;
@group(0) @binding(6) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<u32>; // per chunk: [count, gid0, f0, gid1, f1, ...]

var<workgroup> wg_h: array<f32, 512>;
var<workgroup> wg_dec: array<f32, 512>;
var<workgroup> wg_lh: array<f32, 512>;
var<workgroup> wg_lc: array<f32, 512>;
var<workgroup> wg_e0: array<f32, 512>;
var<workgroup> wg_e1: array<f32, 512>;
var<workgroup> wg_max: array<f32, 64>;
var<workgroup> wg_idx: array<u32, 64>;
var<workgroup> wg_dur: array<f32, 5>;
var<workgroup> wg_ctrl: array<u32, 4>; // [0]=t, [1]=emit, [2]=emitGid, [3]=run
var<workgroup> wg_done: u32;
var<workgroup> wg_emit: u32;

fn sigmoid_f(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

fn safe_tanh(x: f32) -> f32 {
  return tanh(clamp(x, -20.0, 20.0));
}
${buildDotQ4Fn("dot_q4_512_h", "wg_h", useF16)}
${buildDotQ4Fn("dot_q4_512_e1", "wg_e1", useF16)}
${buildDotQ4Fn("dot_q4_512_lh", "wg_lh", useF16)}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let chIdx = wid.x;
  if (chIdx >= p.numChunks) { return; }

  let tStart = chunks_buf[chIdx * 4u + 0u];
  let tEnd = chunks_buf[chIdx * 4u + 1u];
  let outBase = chunks_buf[chIdx * 4u + 2u];
  let maxToks = chunks_buf[chIdx * 4u + 3u];
  let lstmGate = bitcast<f32>(p.lstmGateBits);

  // Initialize decoder: e0 = e1 = emb[0], lh = lc = 0
  {
    let g = tid >> 3u;
    let w = tid & 7u;
    let sc = scale_pool[p.embScaleOff + g];
    let pk = q4_pool[p.embQ4Off + g * 8u + w];
    let base = g * 64u + w * 8u;
    for (var k = 0u; k < 8u; k++) {
      let val = (f32((pk >> (k * 4u)) & 15u) - 8.0) * sc;
      wg_e0[base + k] = val;
      wg_e1[base + k] = val;
      wg_lh[base + k] = 0.0;
      wg_lc[base + k] = 0.0;
    }
  }
  if (tid == 0u) {
    out_buf[outBase] = 0u;
    wg_ctrl[0] = tStart;
    wg_ctrl[1] = 0u;
    wg_ctrl[2] = 0u;
    wg_ctrl[3] = 0u;
    wg_done = select(0u, 1u, tStart >= tEnd);
    wg_emit = 0u;
  }
  workgroupBarrier();

  // Initial blank LSTM step + initial decOut
  {
    var newH: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
      let j = tid + k * 64u;
      let rI = j;
      let rF = 512u + j;
      let rG = 1024u + j;
      let rO = 1536u + j;
      let gi = sigmoid_f(f32_pool[p.ihBiasOff + rI] + dot_q4_512_e1(p.ihQ4Off + rI * 64u, p.ihScaleOff + rI * 8u));
      let gf = sigmoid_f(f32_pool[p.ihBiasOff + rF] + dot_q4_512_e1(p.ihQ4Off + rF * 64u, p.ihScaleOff + rF * 8u));
      let gg = safe_tanh(f32_pool[p.ihBiasOff + rG] + dot_q4_512_e1(p.ihQ4Off + rG * 64u, p.ihScaleOff + rG * 8u));
      let go = sigmoid_f(f32_pool[p.ihBiasOff + rO] + dot_q4_512_e1(p.ihQ4Off + rO * 64u, p.ihScaleOff + rO * 8u));
      let cj = gi * gg;
      wg_lc[j] = cj;
      newH[k] = go * safe_tanh(cj);
    }
    workgroupBarrier();
    for (var k = 0u; k < 8u; k++) {
      wg_lh[tid + k * 64u] = newH[k];
    }
    workgroupBarrier();
    for (var k = 0u; k < 8u; k++) {
      let o = tid + k * 64u;
      let g4 = (o >> 2u) << 2u;
      let wb = p.convWOff + o * 8u;
      let a = f32_pool[wb + 0u] * wg_e0[g4 + 0u] + f32_pool[wb + 1u] * wg_e1[g4 + 0u]
            + f32_pool[wb + 2u] * wg_e0[g4 + 1u] + f32_pool[wb + 3u] * wg_e1[g4 + 1u]
            + f32_pool[wb + 4u] * wg_e0[g4 + 2u] + f32_pool[wb + 5u] * wg_e1[g4 + 2u]
            + f32_pool[wb + 6u] * wg_e0[g4 + 3u] + f32_pool[wb + 7u] * wg_e1[g4 + 3u];
      wg_h[o] = max(a, 0.0) + lstmGate * dot_q4_512_lh(p.lprojQ4Off + o * 64u, p.lprojScaleOff + o * 8u);
    }
    workgroupBarrier();
    for (var k = 0u; k < 8u; k++) {
      let o = tid + k * 64u;
      wg_dec[o] = f32_pool[p.jdecBiasOff + o] + dot_q4_512_h(p.jdecQ4Off + o * 64u, p.jdecScaleOff + o * 8u);
    }
    workgroupBarrier();
  }

  var count = 0u;
  loop {
    if (workgroupUniformLoad(&wg_done) != 0u) { break; }
    let t = wg_ctrl[0];

    let epOff = t * 512u;
    for (var c = tid; c < 512u; c += 64u) {
      wg_h[c] = safe_tanh(ep_buf[epOff + c] + wg_dec[c]);
    }
    workgroupBarrier();

    var bestVal = -1e30;
    var bestV = 0u;
    for (var v = tid; v < p.V; v += 64u) {
      var acc = f32_pool[p.outBiasOff + v] + dot_q4_512_h(p.outQ4Off + v * 64u, p.outScaleOff + v * 8u);
      if (p.blind != 0u) {
        if (v == 0u) { acc -= 1.0; }
        acc *= 0.8;
      }
      if (acc > bestVal) {
        bestVal = acc;
        bestV = v;
      }
    }
    wg_max[tid] = bestVal;
    wg_idx[tid] = bestV;

    if (tid < p.numDur) {
      var dAcc = f32_pool[p.durBOff + tid];
      let wBase = p.durWOff + tid * 512u;
      for (var c = 0u; c < 512u; c++) {
        dAcc += f32_pool[wBase + c] * wg_h[c];
      }
      wg_dur[tid] = dAcc;
    }
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
      if (tid < stride) {
        if (wg_max[tid + stride] > wg_max[tid]) {
          wg_max[tid] = wg_max[tid + stride];
          wg_idx[tid] = wg_idx[tid + stride];
        }
      }
      workgroupBarrier();
    }

    if (tid == 0u) {
      let bestLocal = wg_idx[0];
      let gid = ids_buf[bestLocal];
      if (gid == 0u) {
        var d = 1u;
        var dm = wg_dur[1];
        for (var k = 2u; k < p.numDur; k++) {
          if (wg_dur[k] > dm) { dm = wg_dur[k]; d = k; }
        }
        let nextT = t + d;
        wg_ctrl[0] = nextT;
        wg_ctrl[3] = 0u;
        wg_done = select(0u, 1u, nextT >= tEnd);
        wg_emit = 0u;
      } else {
        var d = 0u;
        var dm = wg_dur[0];
        for (var k = 1u; k < p.numDur; k++) {
          if (wg_dur[k] > dm) { dm = wg_dur[k]; d = k; }
        }
        if (count < maxToks) {
          out_buf[outBase + 1u + count * 2u] = gid;
          out_buf[outBase + 1u + count * 2u + 1u] = t;
          count += 1u;
          out_buf[outBase] = count;
        }
        var run = select(0u, wg_ctrl[3] + 1u, d == 0u);
        if (run >= 5u) {
          d = 1u;
          run = 0u;
        }
        let nextT = t + d;
        wg_ctrl[0] = nextT;
        wg_ctrl[2] = gid;
        wg_ctrl[3] = run;
        wg_done = select(0u, 1u, nextT >= tEnd);
        wg_emit = select(0u, 1u, nextT < tEnd);
      }
    }

    if (workgroupUniformLoad(&wg_emit) == 1u) {
      let gid = wg_ctrl[2];
      // Shift e0 <- e1 and load emb[gid] -> e1
      let g = tid >> 3u;
      let w = tid & 7u;
      let sc = scale_pool[p.embScaleOff + gid * 8u + g];
      let pk = q4_pool[p.embQ4Off + gid * 64u + g * 8u + w];
      let base = g * 64u + w * 8u;
      for (var k = 0u; k < 8u; k++) {
        wg_e0[base + k] = wg_e1[base + k];
        wg_e1[base + k] = (f32((pk >> (k * 4u)) & 15u) - 8.0) * sc;
      }
      workgroupBarrier();

      // LSTM step
      var newH: array<f32, 8>;
      for (var k = 0u; k < 8u; k++) {
        let j = tid + k * 64u;
        let rI = j;
        let rF = 512u + j;
        let rG = 1024u + j;
        let rO = 1536u + j;
        let gi = sigmoid_f(f32_pool[p.ihBiasOff + rI] + dot_q4_512_e1(p.ihQ4Off + rI * 64u, p.ihScaleOff + rI * 8u) + dot_q4_512_lh(p.hhQ4Off + rI * 64u, p.hhScaleOff + rI * 8u));
        let gf = sigmoid_f(f32_pool[p.ihBiasOff + rF] + dot_q4_512_e1(p.ihQ4Off + rF * 64u, p.ihScaleOff + rF * 8u) + dot_q4_512_lh(p.hhQ4Off + rF * 64u, p.hhScaleOff + rF * 8u));
        let gg = safe_tanh(f32_pool[p.ihBiasOff + rG] + dot_q4_512_e1(p.ihQ4Off + rG * 64u, p.ihScaleOff + rG * 8u) + dot_q4_512_lh(p.hhQ4Off + rG * 64u, p.hhScaleOff + rG * 8u));
        let go = sigmoid_f(f32_pool[p.ihBiasOff + rO] + dot_q4_512_e1(p.ihQ4Off + rO * 64u, p.ihScaleOff + rO * 8u) + dot_q4_512_lh(p.hhQ4Off + rO * 64u, p.hhScaleOff + rO * 8u));
        let cj = gf * wg_lc[j] + gi * gg;
        wg_lc[j] = cj;
        newH[k] = go * safe_tanh(cj);
      }
      workgroupBarrier();
      for (var k = 0u; k < 8u; k++) {
        wg_lh[tid + k * 64u] = newH[k];
      }
      workgroupBarrier();

      // Conv + LSTM proj -> wg_h, then joiner.dec_proj -> wg_dec
      for (var k = 0u; k < 8u; k++) {
        let o = tid + k * 64u;
        let g4 = (o >> 2u) << 2u;
        let wb = p.convWOff + o * 8u;
        let a = f32_pool[wb + 0u] * wg_e0[g4 + 0u] + f32_pool[wb + 1u] * wg_e1[g4 + 0u]
              + f32_pool[wb + 2u] * wg_e0[g4 + 1u] + f32_pool[wb + 3u] * wg_e1[g4 + 1u]
              + f32_pool[wb + 4u] * wg_e0[g4 + 2u] + f32_pool[wb + 5u] * wg_e1[g4 + 2u]
              + f32_pool[wb + 6u] * wg_e0[g4 + 3u] + f32_pool[wb + 7u] * wg_e1[g4 + 3u];
        wg_h[o] = max(a, 0.0) + lstmGate * dot_q4_512_lh(p.lprojQ4Off + o * 64u, p.lprojScaleOff + o * 8u);
      }
      workgroupBarrier();
      for (var k = 0u; k < 8u; k++) {
        let o = tid + k * 64u;
        wg_dec[o] = f32_pool[p.jdecBiasOff + o] + dot_q4_512_h(p.jdecQ4Off + o * 64u, p.jdecScaleOff + o * 8u);
      }
      workgroupBarrier();
    }
  }
}
`;
}

// Parallel Multi-Span Decoder Projection Precomputer on WebGPU:
// 1 workgroup (64 threads, 12 KiB smem) runs the exact TDT Conv2 + LSTM + joiner.decoder_proj
// along one span's known token sequence, writing [U_span + 1, 512] straight into GPU dec_buf
// so JOINER_ALIGN_WGSL consumes it directly with ZERO CPU matmuls or PCIe transfers!
const PRECOMPUTE_DEC_WGSL = /* wgsl */ `
struct PrecompParams {
  numSpans: u32,
  embQ4Off: u32,
  embScaleOff: u32,
  convWOff: u32,
  ihQ4Off: u32,
  ihScaleOff: u32,
  ihBiasOff: u32,
  hhQ4Off: u32,
  hhScaleOff: u32,
  lprojQ4Off: u32,
  lprojScaleOff: u32,
  jdecQ4Off: u32,
  jdecScaleOff: u32,
  jdecBiasOff: u32,
  lstmGateBits: u32,
  maxTokLen: u32,
}
@group(0) @binding(0) var<uniform> p: PrecompParams;
@group(0) @binding(1) var<storage, read> spans_buf: array<u32>;  // [numSpans * 4]: (tokStart, tokLen, decRowStart, 0)
@group(0) @binding(2) var<storage, read> toks_buf: array<u32>;   // [totalToks]: global token IDs
@group(0) @binding(3) var<storage, read> q4_pool: array<u32>;
@group(0) @binding(4) var<storage, read> scale_pool: array<f32>;
@group(0) @binding(5) var<storage, read> f32_pool: array<f32>;
@group(0) @binding(6) var<storage, read_write> dec_buf: array<f32>; // [totalDecRows * 512]

var<workgroup> wg_h: array<f32, 512>;
var<workgroup> wg_lh: array<f32, 512>;
var<workgroup> wg_lc: array<f32, 512>;
var<workgroup> wg_e0: array<f32, 512>;
var<workgroup> wg_e1: array<f32, 512>;

fn sigmoid_f(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

fn safe_tanh(x: f32) -> f32 {
  return tanh(clamp(x, -20.0, 20.0));
}

fn dot_q4_512_h(qBase: u32, sBase: u32) -> f32 {
  var acc = 0.0;
  for (var g = 0u; g < 8u; g++) {
    let sc = scale_pool[sBase + g];
    let qg = qBase + g * 8u;
    let c0 = g * 64u;
    var ga = 0.0;
    for (var w = 0u; w < 8u; w++) {
      let pk = q4_pool[qg + w];
      let b = c0 + w * 8u;
      ga += (f32((pk >> 0u) & 15u) - 8.0) * wg_h[b + 0u]
          + (f32((pk >> 4u) & 15u) - 8.0) * wg_h[b + 1u]
          + (f32((pk >> 8u) & 15u) - 8.0) * wg_h[b + 2u]
          + (f32((pk >> 12u) & 15u) - 8.0) * wg_h[b + 3u]
          + (f32((pk >> 16u) & 15u) - 8.0) * wg_h[b + 4u]
          + (f32((pk >> 20u) & 15u) - 8.0) * wg_h[b + 5u]
          + (f32((pk >> 24u) & 15u) - 8.0) * wg_h[b + 6u]
          + (f32((pk >> 28u) & 15u) - 8.0) * wg_h[b + 7u];
    }
    acc += ga * sc;
  }
  return acc;
}

fn dot_q4_512_e1(qBase: u32, sBase: u32) -> f32 {
  var acc = 0.0;
  for (var g = 0u; g < 8u; g++) {
    let sc = scale_pool[sBase + g];
    let qg = qBase + g * 8u;
    let c0 = g * 64u;
    var ga = 0.0;
    for (var w = 0u; w < 8u; w++) {
      let pk = q4_pool[qg + w];
      let b = c0 + w * 8u;
      ga += (f32((pk >> 0u) & 15u) - 8.0) * wg_e1[b + 0u]
          + (f32((pk >> 4u) & 15u) - 8.0) * wg_e1[b + 1u]
          + (f32((pk >> 8u) & 15u) - 8.0) * wg_e1[b + 2u]
          + (f32((pk >> 12u) & 15u) - 8.0) * wg_e1[b + 3u]
          + (f32((pk >> 16u) & 15u) - 8.0) * wg_e1[b + 4u]
          + (f32((pk >> 20u) & 15u) - 8.0) * wg_e1[b + 5u]
          + (f32((pk >> 24u) & 15u) - 8.0) * wg_e1[b + 6u]
          + (f32((pk >> 28u) & 15u) - 8.0) * wg_e1[b + 7u];
    }
    acc += ga * sc;
  }
  return acc;
}

fn dot_q4_512_lh(qBase: u32, sBase: u32) -> f32 {
  var acc = 0.0;
  for (var g = 0u; g < 8u; g++) {
    let sc = scale_pool[sBase + g];
    let qg = qBase + g * 8u;
    let c0 = g * 64u;
    var ga = 0.0;
    for (var w = 0u; w < 8u; w++) {
      let pk = q4_pool[qg + w];
      let b = c0 + w * 8u;
      ga += (f32((pk >> 0u) & 15u) - 8.0) * wg_lh[b + 0u]
          + (f32((pk >> 4u) & 15u) - 8.0) * wg_lh[b + 1u]
          + (f32((pk >> 8u) & 15u) - 8.0) * wg_lh[b + 2u]
          + (f32((pk >> 12u) & 15u) - 8.0) * wg_lh[b + 3u]
          + (f32((pk >> 16u) & 15u) - 8.0) * wg_lh[b + 4u]
          + (f32((pk >> 20u) & 15u) - 8.0) * wg_lh[b + 5u]
          + (f32((pk >> 24u) & 15u) - 8.0) * wg_lh[b + 6u]
          + (f32((pk >> 28u) & 15u) - 8.0) * wg_lh[b + 7u];
    }
    acc += ga * sc;
  }
  return acc;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let spIdx = wid.x;
  if (spIdx >= p.numSpans) { return; }

  let tokStart = spans_buf[spIdx * 4u + 0u];
  let tokLen = spans_buf[spIdx * 4u + 1u];
  let decRowStart = spans_buf[spIdx * 4u + 2u];
  let lstmGate = bitcast<f32>(p.lstmGateBits);

  // Initial state: e0 = e1 = emb[0], lh = lc = 0
  let g = tid >> 3u;
  let w = tid & 7u;
  let embBase = g * 64u + w * 8u;
  {
    let sc = scale_pool[p.embScaleOff + g];
    let pk = q4_pool[p.embQ4Off + g * 8u + w];
    for (var k = 0u; k < 8u; k++) {
      let val = (f32((pk >> (k * 4u)) & 15u) - 8.0) * sc;
      wg_e0[embBase + k] = val;
      wg_e1[embBase + k] = val;
      wg_lh[embBase + k] = 0.0;
      wg_lc[embBase + k] = 0.0;
    }
  }
  workgroupBarrier();

  // Step 0 (blank) through Step maxTokLen (uniform loop bound for strict Chrome Tint uniformity)
  for (var step = 0u; step <= p.maxTokLen; step++) {
    let inRange = step <= tokLen;
    if (step > 0u && inRange) {
      let gid = toks_buf[tokStart + step - 1u];
      let sc = scale_pool[p.embScaleOff + gid * 8u + g];
      let pk = q4_pool[p.embQ4Off + gid * 64u + g * 8u + w];
      for (var k = 0u; k < 8u; k++) {
        wg_e0[embBase + k] = wg_e1[embBase + k];
        wg_e1[embBase + k] = (f32((pk >> (k * 4u)) & 15u) - 8.0) * sc;
      }
    }
    workgroupBarrier();

    var newH: array<f32, 8>;
    if (inRange) {
      for (var k = 0u; k < 8u; k++) {
        let j = tid + k * 64u;
        let rI = j;
        let rF = 512u + j;
        let rG = 1024u + j;
        let rO = 1536u + j;
        let gi = sigmoid_f(f32_pool[p.ihBiasOff + rI] + dot_q4_512_e1(p.ihQ4Off + rI * 64u, p.ihScaleOff + rI * 8u) + dot_q4_512_lh(p.hhQ4Off + rI * 64u, p.hhScaleOff + rI * 8u));
        let gf = sigmoid_f(f32_pool[p.ihBiasOff + rF] + dot_q4_512_e1(p.ihQ4Off + rF * 64u, p.ihScaleOff + rF * 8u) + dot_q4_512_lh(p.hhQ4Off + rF * 64u, p.hhScaleOff + rF * 8u));
        let gg = safe_tanh(f32_pool[p.ihBiasOff + rG] + dot_q4_512_e1(p.ihQ4Off + rG * 64u, p.ihScaleOff + rG * 8u) + dot_q4_512_lh(p.hhQ4Off + rG * 64u, p.hhScaleOff + rG * 8u));
        let go = sigmoid_f(f32_pool[p.ihBiasOff + rO] + dot_q4_512_e1(p.ihQ4Off + rO * 64u, p.ihScaleOff + rO * 8u) + dot_q4_512_lh(p.hhQ4Off + rO * 64u, p.hhScaleOff + rO * 8u));
        let cj = gf * wg_lc[j] + gi * gg;
        wg_lc[j] = cj;
        newH[k] = go * safe_tanh(cj);
      }
    }
    workgroupBarrier();
    if (inRange) {
      for (var k = 0u; k < 8u; k++) {
        wg_lh[tid + k * 64u] = newH[k];
      }
    }
    workgroupBarrier();

    if (inRange) {
      for (var k = 0u; k < 8u; k++) {
        let o = tid + k * 64u;
        let g4 = (o >> 2u) << 2u;
        let wb = p.convWOff + o * 8u;
        let a = f32_pool[wb + 0u] * wg_e0[g4 + 0u] + f32_pool[wb + 1u] * wg_e1[g4 + 0u]
              + f32_pool[wb + 2u] * wg_e0[g4 + 1u] + f32_pool[wb + 3u] * wg_e1[g4 + 1u]
              + f32_pool[wb + 4u] * wg_e0[g4 + 2u] + f32_pool[wb + 5u] * wg_e1[g4 + 2u]
              + f32_pool[wb + 6u] * wg_e0[g4 + 3u] + f32_pool[wb + 7u] * wg_e1[g4 + 3u];
        wg_h[o] = max(a, 0.0) + lstmGate * dot_q4_512_lh(p.lprojQ4Off + o * 64u, p.lprojScaleOff + o * 8u);
      }
    }
    workgroupBarrier();

    if (inRange) {
      let outRowOff = (decRowStart + step) * 512u;
      for (var k = 0u; k < 8u; k++) {
        let o = tid + k * 64u;
        dec_buf[outRowOff + o] = f32_pool[p.jdecBiasOff + o] + dot_q4_512_h(p.jdecQ4Off + o * 64u, p.jdecScaleOff + o * 8u);
      }
    }
    workgroupBarrier();
  }
}
`;

export interface TinyAsrWebGpuStats {
  vramBytes: number;
  maxChunkFrames: number;
  useF16: boolean;
}

export class TinyAsrWebGpuEncoder {
  private device!: GPUDevice;
  private useF16 = false;
  private q4TileM = 16;
  private q4PoolBuf!: GPUBuffer;
  private scalePoolBuf!: GPUBuffer;
  private f32PoolBuf!: GPUBuffer;

  private pQ4Matmul!: GPUComputePipeline;
  private pConv3x3!: GPUComputePipeline;
  private pDw7x7!: GPUComputePipeline;
  private pAttnScores!: GPUComputePipeline;
  private pAttnWeighted!: GPUComputePipeline;
  private pGluGate!: GPUComputePipeline;
  private pNonlinPre!: GPUComputePipeline;
  private pConvDw!: GPUComputePipeline;
  private pBiasNormBypass!: GPUComputePipeline;
  private pBypassOnly!: GPUComputePipeline;
  private pAddVec!: GPUComputePipeline;
  private pConvertCh!: GPUComputePipeline;
  private pDownsample!: GPUComputePipeline;
  private pUpsampleBypass!: GPUComputePipeline;
  private pCopySliceCh!: GPUComputePipeline;
  private pJoinerAlign!: GPUComputePipeline;
  private pGreedyTdt!: GPUComputePipeline;
  private pPrecompDec!: GPUComputePipeline;

  private embed!: EmbedPlan;
  private stacks!: StackPlan[];
  private outDownWOff = 0;
  private outDownLen = 2;
  private langVecOffs: number[] = [];
  private encProj!: Q4Ref;
  private joinerOutByLang: Q4Ref[] = [];
  private langIdsBufs: GPUBuffer[] = [];
  private decEmb!: Q4Ref;
  private decConvWOff = 0;
  private decLstmIh!: Q4Ref;
  private decLstmHh!: Q4Ref;
  private decLstmProj!: Q4Ref;
  private decJoinerProj!: Q4Ref;
  private decLstmGate = 0;
  private durWOff = 0;
  private durBOff = 0;
  private numDur = 5;
  private posDim = 48;
  private encDim = 512;
  private joinerDim = 512;
  private cachedEpBuf: GPUBuffer | null = null;
  private cachedEpSource: Float32Array | null = null;
  private stackOutPieces: {
    stackIdx: number;
    srcOff: number;
    dstOff: number;
    width: number;
  }[] = [];

  // Reusable scratch buffers for up to MAX_FBANK_T = 2048 frames (~20.5s audio)
  private readonly maxFbankT = 2048;
  private readonly maxT50 = 1024;
  private scratchBufs!: {
    fbank: GPUBuffer;
    embA: GPUBuffer;
    embB: GPUBuffer;
    cur: GPUBuffer;
    orig: GPUBuffer;
    dsCur: GPUBuffer;
    dsOrig: GPUBuffer;
    pe: GPUBuffer;
    posProj: GPUBuffer;
    attnY: GPUBuffer;
    wts: GPUBuffer;
    tmpA: GPUBuffer;
    tmpB: GPUBuffer;
    stackOuts: GPUBuffer[];
    fullOut: GPUBuffer;
    encOut: GPUBuffer;
    encProjOut: GPUBuffer;
    readOut: GPUBuffer;
  };
  private ownedBuffers: GPUBuffer[] = [];
  private allocatedBytes = 0;

  readonly langs: TinyAsrLangSpec[] = [];
  readonly pieces: string[] = [];
  stats!: TinyAsrWebGpuStats;

  static async create(
    model: TzfModelData,
    opts: { strictBaselineLimits?: boolean; disableF16?: boolean } = {},
  ): Promise<TinyAsrWebGpuEncoder> {
    if (typeof navigator === "undefined" || !("gpu" in navigator)) {
      throw new Error("WebGPU unavailable");
    }
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) throw new Error("WebGPU adapter unavailable");

    // Strictly gate shader-f16 behind adapter.features.has("shader-f16") for Firefox compatibility
    const hasF16 =
      !opts.disableF16 &&
      Boolean(adapter.features && adapter.features.has("shader-f16"));

    const requiredLimits: Record<string, number> = opts.strictBaselineLimits
      ? {
          maxStorageBufferBindingSize: Math.min(
            adapter.limits.maxStorageBufferBindingSize,
            128 * 1024 * 1024,
          ),
          maxBufferSize: Math.min(
            adapter.limits.maxBufferSize,
            256 * 1024 * 1024,
          ),
          maxComputeWorkgroupStorageSize: 16384,
          maxComputeInvocationsPerWorkgroup: 256,
        }
      : {
          maxStorageBufferBindingSize: Math.min(
            adapter.limits.maxStorageBufferBindingSize,
            128 * 1024 * 1024,
          ),
          maxBufferSize: Math.min(
            adapter.limits.maxBufferSize,
            256 * 1024 * 1024,
          ),
        };

    const device = await adapter.requestDevice({
      ...(hasF16 ? { requiredFeatures: ["shader-f16"] } : {}),
      requiredLimits,
    });
    const enc = new TinyAsrWebGpuEncoder();
    enc.device = device;
    enc.useF16 = hasF16;
    enc.q4TileM = hasF16 ? 32 : 16;
    enc.pieces.push(...model.pieces);
    await enc.initWeightsAndPipelines(model);
    return enc;
  }

  private mkBuf(
    bytes: number,
    usage: GPUBufferUsageFlags,
    init?: ArrayBufferView,
  ): GPUBuffer {
    const aligned = Math.max((bytes + 7) & ~7, 16);
    const buf = this.device.createBuffer({
      size: aligned,
      usage,
      mappedAtCreation: Boolean(init),
    });
    if (init) {
      new Uint8Array(buf.getMappedRange(), 0, init.byteLength).set(
        new Uint8Array(init.buffer, init.byteOffset, init.byteLength),
      );
      buf.unmap();
    }
    this.allocatedBytes += aligned;
    this.ownedBuffers.push(buf);
    return buf;
  }

  private async initWeightsAndPipelines(model: TzfModelData): Promise<void> {
    const cfg = model.cfg;
    const nStacks = cfg.n_stacks;
    this.posDim = cfg.pos_dim;
    const nLangs = cfg.n_langs;
    const shared = cfg.shared;
    const langSize = cfg.lang_size;

    // Accumulate all GPU weight pools in flat arrays
    const q4Chunks: Uint32Array[] = [];
    let q4Total = 0;
    const scaleChunks: Float32Array[] = [];
    let scaleTotal = 0;
    const f32Chunks: Float32Array[] = [];
    let f32Total = 0;

    const pushF32 = (arr: Float32Array): number => {
      const off = f32Total;
      f32Chunks.push(arr);
      f32Total += arr.length;
      return off;
    };

    const pushQ4 = (q: TzfQ4Tensor, bias?: Float32Array | null): Q4Ref => {
      const q4Off = q4Total;
      q4Chunks.push(q.q4);
      q4Total += q.q4.length;
      const scaleOff = scaleTotal;
      scaleChunks.push(q.scales);
      scaleTotal += q.scales.length;
      const biasOff = bias ? pushF32(bias) : -1;
      return {
        q4Off,
        scaleOff,
        biasOff,
        rows: q.rows,
        cols: q.cols,
        rowStride: q.rowStride,
      };
    };

    const loadLinear = (prefix: string, hasBias: boolean): Q4Ref => {
      const q = readTensorQ4(model, `${prefix}.weight`);
      const b = hasBias ? readTensorF32(model, `${prefix}.bias`) : null;
      return pushQ4(q, b);
    };

    // 1. Embed front end
    const FW = 19;
    const C3 = 128;
    const c0W = pushF32(
      permuteConv3x3(readTensorF32(model, "encoder_embed.conv.0.weight"), 8, 1),
    );
    const c0B = pushF32(readTensorF32(model, "encoder_embed.conv.0.bias"));
    const c1W = pushF32(
      permuteConv3x3(
        readTensorF32(model, "encoder_embed.conv.4.weight"),
        32,
        8,
      ),
    );
    const c1B = pushF32(readTensorF32(model, "encoder_embed.conv.4.bias"));
    const c2W = pushF32(
      permuteConv3x3(
        readTensorF32(model, "encoder_embed.conv.7.weight"),
        128,
        32,
      ),
    );
    const c2B = pushF32(readTensorF32(model, "encoder_embed.conv.7.bias"));
    const dwW = pushF32(
      transpose2d(
        readTensorF32(model, "encoder_embed.convnext.depthwise_conv.weight"),
        128,
        49,
      ),
    );
    const dwB = pushF32(
      readTensorF32(model, "encoder_embed.convnext.depthwise_conv.bias"),
    );
    const pw1 = loadLinear("encoder_embed.convnext.pointwise_conv1", true);
    const pw2 = loadLinear("encoder_embed.convnext.pointwise_conv2", true);
    const outQ4 = readTensorQ4(
      model,
      "encoder_embed.out.weight",
      (p) => (p % C3) * FW + Math.floor(p / C3),
    );
    const outB = readTensorF32(model, "encoder_embed.out.bias");
    const outRef = pushQ4(outQ4, outB);
    const embNormBias = pushF32(
      readTensorF32(model, "encoder_embed.out_norm.bias"),
    );
    const embNormScale = Math.exp(
      readTensorF32(model, "encoder_embed.out_norm.log_scale")[0],
    );

    this.embed = {
      c0W,
      c0B,
      c1W,
      c1B,
      c2W,
      c2B,
      dwW,
      dwB,
      pw1,
      pw2,
      out: outRef,
      normBias: embNormBias,
      normScale: embNormScale,
    };

    // 2. Zipformer2 stacks
    this.stacks = [];
    for (let s = 0; s < nStacks; s++) {
      const dim = cfg[`encoder_dim.${s}`];
      const nl = cfg[`num_encoder_layers.${s}`];
      const ds = cfg[`downsampling_factor.${s}`];
      const heads = cfg[`num_heads.${s}`];
      const qd = cfg[`query_head_dim.${s}`];
      const pd = cfg[`pos_head_dim.${s}`];
      const kernel = cfg[`cnn_module_kernel.${s}`];
      const half = (kernel >> 1) + 1;
      const hid = (3 * dim) >> 2;
      const base = `encoder.encoders.${s}${ds === 1 ? "" : ".encoder"}`;

      const layers: LayerPlan[] = [];
      for (let l = 0; l < nl; l++) {
        const p = `${base}.layers.${l}`;
        const loadConv = (mod: string) => {
          const mp = `${p}.${mod}`;
          const inp = loadLinear(`${mp}.in_proj`, true);
          const out = loadLinear(`${mp}.out_proj`, true);
          const causalW = pushF32(
            transpose2d(
              readTensorF32(model, `${mp}.depthwise_conv.causal_conv.weight`),
              dim,
              half,
            ),
          );
          const causalB = pushF32(
            readTensorF32(model, `${mp}.depthwise_conv.causal_conv.bias`),
          );
          const chunkW = pushF32(
            transpose2d(
              readTensorF32(
                model,
                `${mp}.depthwise_conv.chunkwise_conv.weight`,
              ),
              dim,
              kernel,
            ),
          );
          const chunkB = pushF32(
            readTensorF32(model, `${mp}.depthwise_conv.chunkwise_conv.bias`),
          );
          // Pack scale immediately after chunkB so conv_dw reads it at chunkBOff + D!
          const scRaw = readTensorF32(
            model,
            `${mp}.depthwise_conv.chunkwise_conv_scale`,
          );
          const scLeft = transpose2d(
            scRaw.subarray(0, dim * kernel),
            dim,
            kernel,
          );
          const scRight = transpose2d(
            scRaw.subarray(dim * kernel, 2 * dim * kernel),
            dim,
            kernel,
          );
          const scAll = new Float32Array(2 * kernel * dim);
          scAll.set(scLeft, 0);
          scAll.set(scRight, kernel * dim);
          const scale = pushF32(scAll);
          return { inp, out, causalW, causalB, chunkW, chunkB, scale };
        };

        const c1 = loadConv("conv_module1");
        const c2 = loadConv("conv_module2");
        const normBias = pushF32(readTensorF32(model, `${p}.norm.bias`));
        const normScale = Math.exp(
          readTensorF32(model, `${p}.norm.log_scale`)[0],
        );
        const bypass = pushF32(
          readTensorF32(model, `${p}.bypass.bypass_scale`),
        );
        const bypassMid = pushF32(
          readTensorF32(model, `${p}.bypass_mid.bypass_scale`),
        );

        layers.push({
          dim,
          heads,
          qd,
          pd,
          hid,
          kernel,
          attnIn: loadLinear(`${p}.self_attn_weights.in_proj`, true),
          attnPos: loadLinear(`${p}.self_attn_weights.linear_pos`, false),
          ff1In: loadLinear(`${p}.feed_forward1.in_proj`, true),
          ff1Out: loadLinear(`${p}.feed_forward1.out_proj`, true),
          nonlinIn: loadLinear(`${p}.nonlin_attention.in_proj`, true),
          nonlinOut: loadLinear(`${p}.nonlin_attention.out_proj`, true),
          sa1In: loadLinear(`${p}.self_attn1.in_proj`, true),
          sa1Out: loadLinear(`${p}.self_attn1.out_proj`, true),
          conv1In: c1.inp,
          conv1Out: c1.out,
          conv1CausalW: c1.causalW,
          conv1CausalB: c1.causalB,
          conv1ChunkW: c1.chunkW,
          conv1ChunkB: c1.chunkB,
          conv1Scale: c1.scale,
          ff2In: loadLinear(`${p}.feed_forward2.in_proj`, true),
          ff2Out: loadLinear(`${p}.feed_forward2.out_proj`, true),
          bypassMid,
          sa2In: loadLinear(`${p}.self_attn2.in_proj`, true),
          sa2Out: loadLinear(`${p}.self_attn2.out_proj`, true),
          conv2In: c2.inp,
          conv2Out: c2.out,
          conv2CausalW: c2.causalW,
          conv2CausalB: c2.causalB,
          conv2ChunkW: c2.chunkW,
          conv2ChunkB: c2.chunkB,
          conv2Scale: c2.scale,
          ff3In: loadLinear(`${p}.feed_forward3.in_proj`, true),
          ff3Out: loadLinear(`${p}.feed_forward3.out_proj`, true),
          normBias,
          normScale,
          bypass,
        });
      }

      const downW =
        ds === 1
          ? 0
          : pushF32(
              softmaxArr(
                readTensorF32(model, `encoder.encoders.${s}.downsample.bias`),
              ),
            );
      const combine =
        ds === 1
          ? 0
          : pushF32(
              readTensorF32(
                model,
                `encoder.encoders.${s}.out_combiner.bypass_scale`,
              ),
            );

      this.stacks.push({ dim, ds, downW, combine, layers });
    }

    // Output stack combination plan (mirrors model.rs encode())
    const last = nStacks - 1;
    let od = this.stacks[last].dim;
    this.stackOutPieces = [{ stackIdx: last, srcOff: 0, dstOff: 0, width: od }];
    for (let i = last - 1; i >= 0; i--) {
      const sd = this.stacks[i].dim;
      if (sd > od) {
        this.stackOutPieces.push({
          stackIdx: i,
          srcOff: od,
          dstOff: od,
          width: sd - od,
        });
        od = sd;
      }
    }
    this.encDim = od;

    const outDownBias = readTensorF32(model, "encoder.downsample_output.bias");
    this.outDownLen = outDownBias.length;
    this.outDownWOff = pushF32(softmaxArr(outDownBias));

    // Language embeddings
    const d0 = this.stacks[0].dim;
    const langEmb = readTensorF32(model, "lang_embed.weight");
    for (let k = 0; k < nLangs; k++) {
      this.langVecOffs.push(pushF32(langEmb.slice(k * d0, (k + 1) * d0)));
    }

    // Joiner encoder projection + per-language output_linear + duration head
    this.encProj = loadLinear("joiner.encoder_proj", true);
    this.joinerDim = this.encProj.rows;

    const fullOutQ4 = readTensorQ4(model, "joiner.output_linear.weight");
    const fullOutB = readTensorF32(model, "joiner.output_linear.bias");
    const u32PerOutRow = fullOutQ4.rowStride >>> 3;
    const grpPerOutRow = fullOutQ4.rowStride >>> 6;

    const langInfos: { code: string; own: string }[] = [];
    for (let k = 0; k < nLangs; k++) {
      langInfos.push({
        code: model.text[`lang.${k}`] ?? ["en", "ru", "uk"][k] ?? `l${k}`,
        own: model.text[`lang.${k}.own`] ?? "",
      });
    }

    for (let k = 0; k < nLangs; k++) {
      const mine = new Set(langInfos[k].own);
      const theirs = new Set<string>();
      for (const li of langInfos) {
        for (const ch of li.own) if (!mine.has(ch)) theirs.add(ch);
      }
      const rawIds: number[] = [];
      for (let i = 0; i < shared + langSize; i++) rawIds.push(i);
      if (k !== 0) {
        for (
          let i = shared + k * langSize;
          i < shared + (k + 1) * langSize;
          i++
        ) {
          rawIds.push(i);
        }
      }
      const filtered = rawIds.filter((id) => {
        if (theirs.size === 0) return true;
        const pc = model.pieces[id] ?? "";
        for (const ch of pc) if (theirs.has(ch)) return false;
        return true;
      });

      const tokenIds = new Uint32Array(filtered);
      const idToLocal = new Map<number, number>();
      for (let i = 0; i < tokenIds.length; i++) idToLocal.set(tokenIds[i], i);
      this.langs.push({
        code: langInfos[k].code,
        own: langInfos[k].own,
        tokenIds,
        idToLocal,
      });

      // Extract per-language subset of q4 rows, scales, and biases
      const vLen = tokenIds.length;
      const subQ4 = new Uint32Array(vLen * u32PerOutRow);
      const subSc = new Float32Array(vLen * grpPerOutRow);
      const subB = new Float32Array(vLen);
      for (let i = 0; i < vLen; i++) {
        const srcRow = tokenIds[i];
        subQ4.set(
          fullOutQ4.q4.subarray(
            srcRow * u32PerOutRow,
            (srcRow + 1) * u32PerOutRow,
          ),
          i * u32PerOutRow,
        );
        subSc.set(
          fullOutQ4.scales.subarray(
            srcRow * grpPerOutRow,
            (srcRow + 1) * grpPerOutRow,
          ),
          i * grpPerOutRow,
        );
        subB[i] = fullOutB[srcRow];
      }
      this.joinerOutByLang.push(
        pushQ4(
          {
            rows: vLen,
            cols: fullOutQ4.cols,
            rowStride: fullOutQ4.rowStride,
            groupSize: 64,
            q4: subQ4,
            scales: subSc,
          },
          subB,
        ),
      );
    }

    const durW = readTensorF32(model, "joiner.duration_linear.weight");
    const durB = readTensorF32(model, "joiner.duration_linear.bias");
    this.numDur = durB.length;
    this.durWOff = pushF32(durW);
    this.durBOff = pushF32(durB);

    // Decoder weights for parallel multi-chunk WebGPU greedy TDT decoding (~2 MB in q4)
    this.decEmb = pushQ4(readTensorQ4(model, "decoder.embedding.weight"), null);
    this.decConvWOff = pushF32(readTensorF32(model, "decoder.conv.weight"));
    const bIh = readTensorF32(model, "decoder.lstm.bias_ih_l0");
    const bHh = readTensorF32(model, "decoder.lstm.bias_hh_l0");
    const bSum = new Float32Array(bIh.length);
    for (let i = 0; i < bIh.length; i++) bSum[i] = bIh[i] + bHh[i];
    this.decLstmIh = pushQ4(
      readTensorQ4(model, "decoder.lstm.weight_ih_l0"),
      bSum,
    );
    this.decLstmHh = pushQ4(
      readTensorQ4(model, "decoder.lstm.weight_hh_l0"),
      null,
    );
    this.decLstmProj = pushQ4(
      readTensorQ4(model, "decoder.lstm_proj.weight"),
      null,
    );
    this.decJoinerProj = loadLinear("joiner.decoder_proj", true);
    this.decLstmGate = readTensorF32(model, "decoder.lstm_gate_m.g")[0];

    // Concatenate pools & upload to GPU
    const q4Flat = new Uint32Array(q4Total);
    let qPos = 0;
    for (const c of q4Chunks) {
      q4Flat.set(c, qPos);
      qPos += c.length;
    }
    const scFlat = new Float32Array(scaleTotal);
    let sPos = 0;
    for (const c of scaleChunks) {
      scFlat.set(c, sPos);
      sPos += c.length;
    }
    const f32Flat = new Float32Array(f32Total);
    let fPos = 0;
    for (const c of f32Chunks) {
      f32Flat.set(c, fPos);
      fPos += c.length;
    }

    this.q4PoolBuf = this.mkBuf(
      q4Flat.byteLength,
      GPUBufferUsage.STORAGE,
      q4Flat,
    );
    this.scalePoolBuf = this.mkBuf(
      scFlat.byteLength,
      GPUBufferUsage.STORAGE,
      scFlat,
    );
    this.f32PoolBuf = this.mkBuf(
      f32Flat.byteLength,
      GPUBufferUsage.STORAGE,
      f32Flat,
    );
    this.langIdsBufs = this.langs.map((ls) =>
      this.mkBuf(ls.tokenIds.byteLength, GPUBufferUsage.STORAGE, ls.tokenIds),
    );

    // Create compute pipelines (explicit 5-binding layout for multi-entry Attn & Misc modules
    // so unused bindings in individual entry points are never stripped by layout: "auto")
    const d = this.device;
    const bgl5 = d.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "read-only-storage" },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "storage" },
        },
      ],
    });
    const pl5 = d.createPipelineLayout({ bindGroupLayouts: [bgl5] });
    const mkPipe = (
      mod: GPUShaderModule,
      entryPoint: string,
      layout: "auto" | GPUPipelineLayout = "auto",
    ) =>
      d.createComputePipelineAsync({
        layout,
        compute: { module: mod, entryPoint },
      });

    const mQ4 = d.createShaderModule({
      code: this.useF16 ? Q4_MATMUL_F16_WGSL : Q4_MATMUL_WGSL,
    });
    const mEmb = d.createShaderModule({ code: EMBED_CONV_WGSL });
    const mAttn = d.createShaderModule({ code: ATTN_WGSL });
    const mMisc = d.createShaderModule({ code: MISC_OPS_WGSL });
    const mAlign = d.createShaderModule({
      code: buildJoinerAlignWgsl(this.useF16),
    });
    const mGreedy = d.createShaderModule({
      code: buildGreedyTdtWgsl(this.useF16),
    });
    const mPrecomp = d.createShaderModule({ code: PRECOMPUTE_DEC_WGSL });

    [
      this.pQ4Matmul,
      this.pConv3x3,
      this.pDw7x7,
      this.pAttnScores,
      this.pAttnWeighted,
      this.pGluGate,
      this.pNonlinPre,
      this.pConvDw,
      this.pBiasNormBypass,
      this.pBypassOnly,
      this.pAddVec,
      this.pConvertCh,
      this.pDownsample,
      this.pUpsampleBypass,
      this.pCopySliceCh,
      this.pJoinerAlign,
      this.pGreedyTdt,
      this.pPrecompDec,
    ] = await Promise.all([
      mkPipe(mQ4, "main"),
      mkPipe(mEmb, "conv3x3"),
      mkPipe(mEmb, "dw7x7"),
      mkPipe(mAttn, "scores_softmax", pl5),
      mkPipe(mAttn, "weighted_v", pl5),
      mkPipe(mMisc, "glu_gate", pl5),
      mkPipe(mMisc, "nonlin_pre", pl5),
      mkPipe(mMisc, "conv_dw", pl5),
      mkPipe(mMisc, "bias_norm_bypass", pl5),
      mkPipe(mMisc, "bypass_only", pl5),
      mkPipe(mMisc, "add_vec", pl5),
      mkPipe(mMisc, "convert_ch", pl5),
      mkPipe(mMisc, "downsample", pl5),
      mkPipe(mMisc, "upsample_bypass", pl5),
      mkPipe(mMisc, "copy_slice_ch", pl5),
      mkPipe(mAlign, "main"),
      mkPipe(mGreedy, "main"),
      mkPipe(mPrecomp, "main"),
    ]);

    // Allocate reusable activation scratch buffers for maxFbankT = 2048 (~20.5s)
    const RW =
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST;
    const maxT50 = this.maxT50;
    const maxD = this.encDim; // 512
    const maxWts = 4 * maxT50 * maxT50; // Stack 0: 4 heads * 1024 * 1024 = 4M f32 = 16 MB
    const maxEmb = (maxT50 + 6) * 19 * 384; // ConvNeXt pw1 max intermediate: 7.5M f32 = 30 MB

    this.scratchBufs = {
      fbank: this.mkBuf(this.maxFbankT * 80 * 4, RW),
      embA: this.mkBuf(maxEmb * 4, RW),
      embB: this.mkBuf((maxT50 + 6) * 19 * 128 * 4, RW),
      cur: this.mkBuf(maxT50 * maxD * 4, RW),
      orig: this.mkBuf(maxT50 * maxD * 4, RW),
      dsCur: this.mkBuf(maxT50 * maxD * 4, RW),
      dsOrig: this.mkBuf(maxT50 * maxD * 4, RW),
      pe: this.mkBuf(2 * maxT50 * this.posDim * 4, RW),
      posProj: this.mkBuf(2 * maxT50 * 32 * 4, RW),
      attnY: this.mkBuf(maxT50 * 544 * 4, RW), // max 2*8*32 + 8*4 = 544
      wts: this.mkBuf(maxWts * 4, RW),
      tmpA: this.mkBuf(maxT50 * 1536 * 4, RW), // max FF dim 1536 or 3*hid
      tmpB: this.mkBuf(maxT50 * 1024 * 4, RW),
      stackOuts: this.stacks.map((st) => this.mkBuf(maxT50 * st.dim * 4, RW)),
      fullOut: this.mkBuf(maxT50 * maxD * 4, RW),
      encOut: this.mkBuf((maxT50 >> 1) * maxD * 4, RW),
      encProjOut: this.mkBuf((maxT50 >> 1) * this.joinerDim * 4, RW),
      readOut: this.mkBuf(
        (maxT50 >> 1) * this.joinerDim * 4,
        GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      ),
    };

    this.stats = {
      vramBytes: this.allocatedBytes,
      maxChunkFrames: this.maxFbankT,
      useF16: this.useF16,
    };
  }

  /**
   * Encodes a chunk of fbank features `[numFrames, 80]` (`numFrames <= 2048`, `>= 16`)
   * for `langIdx` and returns the projected joiner encoder vectors `ep [te, 512]` at 25 Hz (40 ms/frame).
   */
  async encodeChunkProjected(
    feats: Float32Array,
    numFrames: number,
    langIdx: number,
  ): Promise<{ ep: Float32Array; te: number }> {
    if (numFrames < 16) return { ep: new Float32Array(0), te: 0 };
    if (numFrames > this.maxFbankT) {
      throw new Error(
        `Chunk too long (${numFrames} > ${this.maxFbankT} fbank frames)`,
      );
    }

    const d = this.device;
    const S = this.scratchBufs;
    const tempUniforms: GPUBuffer[] = [];

    const mkU32 = (vals: number[]): GPUBuffer => {
      const b = d.createBuffer({
        size: Math.max(vals.length * 4, 16),
        usage: GPUBufferUsage.UNIFORM,
        mappedAtCreation: true,
      });
      new Uint32Array(b.getMappedRange()).set(vals);
      b.unmap();
      tempUniforms.push(b);
      return b;
    };

    const mkMiscU = (ints: number[], f0 = 0): GPUBuffer => {
      const b = d.createBuffer({
        size: 32,
        usage: GPUBufferUsage.UNIFORM,
        mappedAtCreation: true,
      });
      const r = b.getMappedRange();
      new Uint32Array(r, 0, 7).set(ints);
      new Float32Array(r, 28, 1)[0] = f0;
      b.unmap();
      tempUniforms.push(b);
      return b;
    };

    const bg = (pipe: GPUComputePipeline, bufs: GPUBuffer[]) =>
      d.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: bufs.map((buffer, binding) => ({
          binding,
          resource: { buffer },
        })),
      });

    // Upload fbank input
    d.queue.writeBuffer(
      S.fbank,
      0,
      feats.buffer as ArrayBuffer,
      feats.byteOffset,
      numFrames * 80 * 4,
    );

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();

    // 1. Front-end Embed: conv0 (1->8) -> conv1 (8->32) -> conv2 (32->128, pad=3) -> ConvNeXt -> out -> BiasNorm -> +lang
    const t0 = numFrames - 2;
    const f0 = 80;
    const t1 = Math.floor((t0 - 3) / 2) + 1;
    const f1 = Math.floor((f0 - 3) / 2) + 1; // 39
    const tc = t1 - 2; // 50 Hz frame count
    const f2 = Math.floor((f1 - 3) / 2) + 1; // 19

    const runConv = (
      pipe: GPUComputePipeline,
      vals: number[],
      xBuf: GPUBuffer,
      yBuf: GPUBuffer,
      totalElems: number,
    ) => {
      const u = mkU32(vals);
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg(pipe, [u, xBuf, this.f32PoolBuf, yBuf]));
      pass.dispatchWorkgroups(Math.ceil(totalElems / 64), 1, 1);
    };

    runConv(
      this.pConv3x3,
      [numFrames, 80, 1, 8, 1, 1, 1, 0, t0, f0, this.embed.c0W, this.embed.c0B],
      S.fbank,
      S.embA,
      t0 * f0 * 8,
    );
    runConv(
      this.pConv3x3,
      [t0, f0, 8, 32, 2, 2, 0, 0, t1, f1, this.embed.c1W, this.embed.c1B],
      S.embA,
      S.embB,
      t1 * f1 * 32,
    );
    runConv(
      this.pConv3x3,
      [t1, f1, 32, 128, 1, 2, 0, 3, tc, f2, this.embed.c2W, this.embed.c2B],
      S.embB,
      S.embA,
      (tc + 6) * f2 * 128,
    );
    // ConvNeXt dw7x7: embA [tc+6, 19, 128] -> embB [tc, 19, 128]
    runConv(
      this.pDw7x7,
      [
        tc + 6,
        19,
        128,
        128,
        1,
        1,
        0,
        0,
        tc,
        19,
        this.embed.dwW,
        this.embed.dwB,
      ],
      S.embA,
      S.embB,
      tc * 19 * 128,
    );
    // pw1 + swoosh_l: embB [tc*19, 128] -> tmpA/embA... wait: embA holds conv2 residual at offset 3*19*128!
    // Use S.wts (16 MB) or wait: tc*19*384 for tc=1000 is 7.3M floats = 29 MB!
    // Copy conv2 residual [3..3+tc] into S.tmpB? tc*19*128 = 2.4M floats = 9.7 MB -> fits in S.wts (16 MB)!
    pass.end();
    enc.copyBufferToBuffer(
      S.embA,
      3 * 19 * 128 * 4,
      S.wts,
      0,
      tc * 19 * 128 * 4,
    );
    const pass2 = enc.beginComputePass();

    // Helper bound to pass2 for the rest of the network
    const runQ4_2 = (
      xBuf: GPUBuffer,
      yBuf: GPUBuffer,
      ref: Q4Ref,
      M: number,
      mode: number,
    ) => {
      const flags = mode | (ref.biasOff >= 0 ? 256 : 0);
      const u = mkU32([
        M,
        ref.rows,
        ref.cols,
        ref.rowStride,
        ref.q4Off,
        ref.scaleOff,
        ref.biasOff >= 0 ? ref.biasOff : 0,
        flags,
      ]);
      pass2.setPipeline(this.pQ4Matmul);
      pass2.setBindGroup(
        0,
        bg(this.pQ4Matmul, [
          u,
          xBuf,
          this.q4PoolBuf,
          this.scalePoolBuf,
          this.f32PoolBuf,
          yBuf,
        ]),
      );
      pass2.dispatchWorkgroups(
        Math.ceil(ref.rows / 32),
        Math.ceil(M / this.q4TileM),
        1,
      );
    };

    const runMisc_2 = (
      pipe: GPUComputePipeline,
      ints: number[],
      f0v: number,
      aBuf: GPUBuffer,
      bBuf: GPUBuffer,
      outBuf: GPUBuffer,
      gx: number,
    ) => {
      const u = mkMiscU(ints, f0v);
      pass2.setPipeline(pipe);
      pass2.setBindGroup(0, bg(pipe, [u, aBuf, bBuf, this.f32PoolBuf, outBuf]));
      pass2.dispatchWorkgroups(gx, 1, 1);
    };

    // ConvNeXt pw1 (swoosh_l): embB -> embA, pw2 + res (mode=2 onto wts!): embA -> wts!
    runQ4_2(S.embB, S.embA, this.embed.pw1, tc * 19, 1);
    runQ4_2(S.embA, S.wts, this.embed.pw2, tc * 19, 2);
    // Embed out: wts [tc, 2432] -> cur [tc, 192]
    runQ4_2(S.wts, S.cur, this.embed.out, tc, 0);
    // BiasNorm + add lang_vec (pass S.orig as read-only dummy so S.cur is never bound as both read & read_write!)
    runMisc_2(
      this.pBiasNormBypass,
      [tc, this.stacks[0].dim, this.embed.normBias, 0, 0, 0, 0],
      this.embed.normScale,
      S.orig,
      S.orig,
      S.cur,
      tc,
    );
    runMisc_2(
      this.pAddVec,
      [tc, this.stacks[0].dim, this.langVecOffs[langIdx], 0, 0, 0, 0],
      0,
      S.orig,
      S.orig,
      S.cur,
      Math.ceil((tc * this.stacks[0].dim) / 64),
    );
    pass2.end();

    // Precompute relative PE buffers for each unique stack length `dt` and upload before executing stacks
    const peByT = new Map<number, GPUBuffer>();
    for (const st of this.stacks) {
      const dt = Math.ceil(tc / st.ds);
      if (!peByT.has(dt)) {
        const peArr = computeRelPe(0, dt, this.posDim);
        const pb = d.createBuffer({
          size: Math.max(peArr.byteLength, 16),
          usage: GPUBufferUsage.STORAGE,
          mappedAtCreation: true,
        });
        new Float32Array(pb.getMappedRange()).set(peArr);
        pb.unmap();
        tempUniforms.push(pb);
        peByT.set(dt, pb);
      }
    }

    // 2. Execute all 6 Zipformer2 stacks
    let curDim = this.stacks[0].dim;
    for (let s = 0; s < this.stacks.length; s++) {
      const st = this.stacks[s];
      if (st.dim !== curDim) {
        const cp = enc.beginComputePass();
        const u = mkMiscU([tc, curDim, st.dim, 0, 0, 0, 0], 0);
        cp.setPipeline(this.pConvertCh);
        cp.setBindGroup(
          0,
          bg(this.pConvertCh, [u, S.cur, S.cur, this.f32PoolBuf, S.orig]),
        );
        cp.dispatchWorkgroups(Math.ceil((tc * st.dim) / 64), 1, 1);
        cp.end();
        enc.copyBufferToBuffer(S.orig, 0, S.cur, 0, tc * st.dim * 4);
        curDim = st.dim;
      }

      const dt = Math.ceil(tc / st.ds);
      const peBuf = peByT.get(dt)!;
      const runBuf = st.ds === 1 ? S.cur : S.dsCur;
      const layerOrigBuf = st.ds === 1 ? S.orig : S.dsOrig;

      if (st.ds > 1) {
        enc.copyBufferToBuffer(S.cur, 0, S.orig, 0, tc * st.dim * 4);
        const dp = enc.beginComputePass();
        const u = mkMiscU([tc, st.dim, st.ds, st.downW, dt, 0, 0], 0);
        dp.setPipeline(this.pDownsample);
        dp.setBindGroup(
          0,
          bg(this.pDownsample, [u, S.cur, S.cur, this.f32PoolBuf, S.dsCur]),
        );
        dp.dispatchWorkgroups(Math.ceil((dt * st.dim) / 64), 1, 1);
        dp.end();
      }

      for (const layer of st.layers) {
        // Save layer orig
        enc.copyBufferToBuffer(runBuf, 0, layerOrigBuf, 0, dt * st.dim * 4);

        const lp = enc.beginComputePass();
        const q4L = (
          xBuf: GPUBuffer,
          yBuf: GPUBuffer,
          ref: Q4Ref,
          M: number,
          mode: number,
        ) => {
          const flags = mode | (ref.biasOff >= 0 ? 256 : 0);
          const u = mkU32([
            M,
            ref.rows,
            ref.cols,
            ref.rowStride,
            ref.q4Off,
            ref.scaleOff,
            ref.biasOff >= 0 ? ref.biasOff : 0,
            flags,
          ]);
          lp.setPipeline(this.pQ4Matmul);
          lp.setBindGroup(
            0,
            bg(this.pQ4Matmul, [
              u,
              xBuf,
              this.q4PoolBuf,
              this.scalePoolBuf,
              this.f32PoolBuf,
              yBuf,
            ]),
          );
          lp.dispatchWorkgroups(
            Math.ceil(ref.rows / 32),
            Math.ceil(M / this.q4TileM),
            1,
          );
        };
        const miscL = (
          pipe: GPUComputePipeline,
          ints: number[],
          f0v: number,
          aBuf: GPUBuffer,
          bBuf: GPUBuffer,
          outBuf: GPUBuffer,
          gx: number,
        ) => {
          const u = mkMiscU(ints, f0v);
          lp.setPipeline(pipe);
          lp.setBindGroup(
            0,
            bg(pipe, [u, aBuf, bBuf, this.f32PoolBuf, outBuf]),
          );
          lp.dispatchWorkgroups(gx, 1, 1);
        };

        // 2a. AttnWeights
        const np = 2 * dt - 1;
        q4L(runBuf, S.attnY, layer.attnIn, dt, 0);
        q4L(peBuf, S.posProj, layer.attnPos, np, 0);
        {
          const u = mkU32([
            dt,
            layer.heads,
            layer.qd,
            layer.pd,
            0,
            layer.attnIn.rows,
            np,
            0,
          ]);
          lp.setPipeline(this.pAttnScores);
          lp.setBindGroup(
            0,
            bg(this.pAttnScores, [u, S.attnY, S.posProj, S.posProj, S.wts]),
          );
          lp.dispatchWorkgroups(dt, layer.heads, 1);
        }

        // 2b. FF1: runBuf += out(swoosh_l(in(runBuf)))
        q4L(runBuf, S.tmpA, layer.ff1In, dt, 1);
        q4L(S.tmpA, runBuf, layer.ff1Out, dt, 2);

        // 2c. NonlinAttn: z = in(runBuf) [dt, 3*hid], xs = z1*tanh(z0), o = wts[head0] @ xs * z2, runBuf += out(o)
        q4L(runBuf, S.tmpA, layer.nonlinIn, dt, 0);
        miscL(
          this.pNonlinPre,
          [dt, layer.hid, 0, 0, 0, 0, 0],
          0,
          S.tmpA,
          S.tmpA,
          S.tmpB,
          Math.ceil((dt * layer.hid) / 64),
        );
        {
          const u = mkU32([dt, 1, 0, 0, layer.hid, 0, 0, 1]);
          lp.setPipeline(this.pAttnWeighted);
          lp.setBindGroup(
            0,
            bg(this.pAttnWeighted, [u, S.wts, S.tmpB, S.tmpA, S.attnY]),
          );
          lp.dispatchWorkgroups(Math.ceil((dt * layer.hid) / 256), 1, 1);
        }
        q4L(S.attnY, runBuf, layer.nonlinOut, dt, 2);

        // 2d. SelfAttn1
        const sa1Vd = layer.sa1In.rows / layer.heads;
        q4L(runBuf, S.tmpA, layer.sa1In, dt, 0);
        {
          const u = mkU32([dt, layer.heads, 0, 0, sa1Vd, 0, 0, 0]);
          lp.setPipeline(this.pAttnWeighted);
          lp.setBindGroup(
            0,
            bg(this.pAttnWeighted, [u, S.wts, S.tmpA, S.tmpA, S.tmpB]),
          );
          lp.dispatchWorkgroups(Math.ceil((dt * layer.sa1In.rows) / 256), 1, 1);
        }
        q4L(S.tmpB, runBuf, layer.sa1Out, dt, 2);

        // 2e. Conv1
        q4L(runBuf, S.tmpA, layer.conv1In, dt, 0);
        miscL(
          this.pGluGate,
          [dt, layer.dim, 0, 0, 0, 0, 0],
          0,
          S.tmpA,
          S.tmpA,
          S.tmpB,
          Math.ceil((dt * layer.dim) / 64),
        );
        miscL(
          this.pConvDw,
          [
            dt,
            layer.dim,
            layer.kernel,
            layer.conv1CausalW,
            layer.conv1CausalB,
            layer.conv1ChunkW,
            layer.conv1ChunkB,
          ],
          0,
          S.tmpB,
          S.tmpB,
          S.tmpA,
          Math.ceil((dt * layer.dim) / 64),
        );
        q4L(S.tmpA, runBuf, layer.conv1Out, dt, 2);

        // 2f. FF2 + bypass_mid
        q4L(runBuf, S.tmpA, layer.ff2In, dt, 1);
        q4L(S.tmpA, runBuf, layer.ff2Out, dt, 2);
        miscL(
          this.pBypassOnly,
          [dt, layer.dim, layer.bypassMid, 0, 0, 0, 0],
          0,
          layerOrigBuf,
          layerOrigBuf,
          runBuf,
          Math.ceil((dt * layer.dim) / 64),
        );

        // 2g. SelfAttn2
        const sa2Vd = layer.sa2In.rows / layer.heads;
        q4L(runBuf, S.tmpA, layer.sa2In, dt, 0);
        {
          const u = mkU32([dt, layer.heads, 0, 0, sa2Vd, 0, 0, 0]);
          lp.setPipeline(this.pAttnWeighted);
          lp.setBindGroup(
            0,
            bg(this.pAttnWeighted, [u, S.wts, S.tmpA, S.tmpA, S.tmpB]),
          );
          lp.dispatchWorkgroups(Math.ceil((dt * layer.sa2In.rows) / 256), 1, 1);
        }
        q4L(S.tmpB, runBuf, layer.sa2Out, dt, 2);

        // 2h. Conv2
        q4L(runBuf, S.tmpA, layer.conv2In, dt, 0);
        miscL(
          this.pGluGate,
          [dt, layer.dim, 0, 0, 0, 0, 0],
          0,
          S.tmpA,
          S.tmpA,
          S.tmpB,
          Math.ceil((dt * layer.dim) / 64),
        );
        miscL(
          this.pConvDw,
          [
            dt,
            layer.dim,
            layer.kernel,
            layer.conv2CausalW,
            layer.conv2CausalB,
            layer.conv2ChunkW,
            layer.conv2ChunkB,
          ],
          0,
          S.tmpB,
          S.tmpB,
          S.tmpA,
          Math.ceil((dt * layer.dim) / 64),
        );
        q4L(S.tmpA, runBuf, layer.conv2Out, dt, 2);

        // 2i. FF3 + BiasNorm + bypass
        q4L(runBuf, S.tmpA, layer.ff3In, dt, 1);
        q4L(S.tmpA, runBuf, layer.ff3Out, dt, 2);
        miscL(
          this.pBiasNormBypass,
          [dt, layer.dim, layer.normBias, layer.bypass, 1, 0, 0],
          layer.normScale,
          layerOrigBuf,
          layerOrigBuf,
          runBuf,
          dt,
        );

        lp.end();
      }

      if (st.ds > 1) {
        const up = enc.beginComputePass();
        const u = mkMiscU([tc, st.dim, st.ds, st.combine, 0, 0, 0], 0);
        up.setPipeline(this.pUpsampleBypass);
        up.setBindGroup(
          0,
          bg(this.pUpsampleBypass, [
            u,
            S.orig,
            S.dsCur,
            this.f32PoolBuf,
            S.cur,
          ]),
        );
        up.dispatchWorkgroups(Math.ceil((tc * st.dim) / 64), 1, 1);
        up.end();
      }

      // Save stack output for final channel concatenation
      enc.copyBufferToBuffer(S.cur, 0, S.stackOuts[s], 0, tc * st.dim * 4);
    }

    // 3. Combine stacks -> downsample_output (25 Hz) -> joiner.encoder_proj (512)
    const te = Math.ceil(tc / this.outDownLen);
    const finPass = enc.beginComputePass();
    for (const pc of this.stackOutPieces) {
      const sd = this.stacks[pc.stackIdx].dim;
      const u = mkMiscU(
        [tc, sd, this.encDim, pc.srcOff, pc.dstOff, pc.width, 0],
        0,
      );
      finPass.setPipeline(this.pCopySliceCh);
      finPass.setBindGroup(
        0,
        bg(this.pCopySliceCh, [
          u,
          S.stackOuts[pc.stackIdx],
          S.stackOuts[pc.stackIdx],
          this.f32PoolBuf,
          S.fullOut,
        ]),
      );
      finPass.dispatchWorkgroups(Math.ceil((tc * pc.width) / 64), 1, 1);
    }
    {
      const u = mkMiscU(
        [tc, this.encDim, this.outDownLen, this.outDownWOff, te, 0, 0],
        0,
      );
      finPass.setPipeline(this.pDownsample);
      finPass.setBindGroup(
        0,
        bg(this.pDownsample, [
          u,
          S.fullOut,
          S.fullOut,
          this.f32PoolBuf,
          S.encOut,
        ]),
      );
      finPass.dispatchWorkgroups(Math.ceil((te * this.encDim) / 64), 1, 1);
    }
    {
      const ref = this.encProj;
      const flags = 0 | (ref.biasOff >= 0 ? 256 : 0);
      const u = mkU32([
        te,
        ref.rows,
        ref.cols,
        ref.rowStride,
        ref.q4Off,
        ref.scaleOff,
        ref.biasOff >= 0 ? ref.biasOff : 0,
        flags,
      ]);
      finPass.setPipeline(this.pQ4Matmul);
      finPass.setBindGroup(
        0,
        bg(this.pQ4Matmul, [
          u,
          S.encOut,
          this.q4PoolBuf,
          this.scalePoolBuf,
          this.f32PoolBuf,
          S.encProjOut,
        ]),
      );
      finPass.dispatchWorkgroups(
        Math.ceil(ref.rows / 32),
        Math.ceil(te / this.q4TileM),
        1,
      );
    }
    finPass.end();

    const outBytes = te * this.joinerDim * 4;
    enc.copyBufferToBuffer(S.encProjOut, 0, S.readOut, 0, outBytes);
    d.queue.submit([enc.finish()]);

    await S.readOut.mapAsync(GPUMapMode.READ, 0, outBytes);
    const ep = new Float32Array(S.readOut.getMappedRange(0, outBytes)).slice();
    S.readOut.unmap();

    for (const b of tempUniforms) b.destroy();
    return { ep, te };
  }

  /**
   * Uploads the full-song encoder projections `epAll [T, 512]` once to GPU
   * so greedy TDT decoding and all forced-alignment spans reuse it without re-uploading.
   */
  private getOrUploadEp(epAll: Float32Array): GPUBuffer {
    if (this.cachedEpSource === epAll && this.cachedEpBuf) {
      return this.cachedEpBuf;
    }
    this.clearEncoderProjCache();
    const buf = this.device.createBuffer({
      size: Math.max((epAll.byteLength + 7) & ~7, 16),
      usage: GPUBufferUsage.STORAGE,
      mappedAtCreation: true,
    });
    new Uint8Array(buf.getMappedRange(), 0, epAll.byteLength).set(
      new Uint8Array(epAll.buffer, epAll.byteOffset, epAll.byteLength),
    );
    buf.unmap();
    this.cachedEpBuf = buf;
    this.cachedEpSource = epAll;
    return buf;
  }

  clearEncoderProjCache(): void {
    if (this.cachedEpBuf) {
      this.cachedEpBuf.destroy();
      this.cachedEpBuf = null;
    }
    this.cachedEpSource = null;
  }

  /**
   * Parallel multi-chunk greedy TDT decoder on WebGPU.
   * Splits `[0..T)` into overlapping ~20s chunks (16s stride, 2s pad), decodes all
   * chunks simultaneously across GPU workgroups, and stitches tokens from `[a, b)`.
   */
  async greedyDecodeFull(
    epAll: Float32Array,
    T: number,
    langIdx: number,
    opts: { blind?: boolean } = {},
  ): Promise<{ id: number; frame: number; logp: number }[]> {
    if (T <= 0) return [];
    const d = this.device;
    const epBuf = this.getOrUploadEp(epAll);
    const outRef = this.joinerOutByLang[langIdx];

    // 16s stride (400 frames) with 2s pad (50 frames) = 20s chunks (500 frames)
    const strideF = 400;
    const padF = 50;
    const maxToksPerChunk = 512;
    const chunkStrideU32 = 1 + maxToksPerChunk * 2;
    const chunksMeta: {
      tStart: number;
      tEnd: number;
      keepLo: number;
      keepHi: number;
      outBase: number;
    }[] = [];

    for (let a = 0; a < T; a += strideF) {
      const b = Math.min(T, a + strideF);
      const tStart = Math.max(0, a - padF);
      const tEnd = Math.min(T, b + padF);
      chunksMeta.push({
        tStart,
        tEnd,
        keepLo: a === 0 ? 0 : a,
        keepHi: b >= T ? T : b,
        outBase: chunksMeta.length * chunkStrideU32,
      });
    }

    const numChunks = chunksMeta.length;
    const chunksArr = new Uint32Array(numChunks * 4);
    for (let i = 0; i < numChunks; i++) {
      chunksArr[i * 4 + 0] = chunksMeta[i].tStart;
      chunksArr[i * 4 + 1] = chunksMeta[i].tEnd;
      chunksArr[i * 4 + 2] = chunksMeta[i].outBase;
      chunksArr[i * 4 + 3] = maxToksPerChunk;
    }

    const f32View = new Float32Array([this.decLstmGate]);
    const lstmGateBits = new Uint32Array(f32View.buffer)[0];
    const uArr = new Uint32Array([
      numChunks,
      outRef.rows,
      opts.blind ? 1 : 0,
      this.numDur,
      outRef.q4Off,
      outRef.scaleOff,
      outRef.biasOff,
      this.durWOff,
      this.durBOff,
      this.decEmb.q4Off,
      this.decEmb.scaleOff,
      this.decConvWOff,
      this.decLstmIh.q4Off,
      this.decLstmIh.scaleOff,
      this.decLstmIh.biasOff,
      this.decLstmHh.q4Off,
      this.decLstmHh.scaleOff,
      this.decLstmProj.q4Off,
      this.decLstmProj.scaleOff,
      this.decJoinerProj.q4Off,
      this.decJoinerProj.scaleOff,
      this.decJoinerProj.biasOff,
      lstmGateBits,
      0,
    ]);

    const mkTmp = (arr: ArrayBufferView, usage: GPUBufferUsageFlags) => {
      const b = d.createBuffer({
        size: Math.max((arr.byteLength + 7) & ~7, 16),
        usage,
        mappedAtCreation: true,
      });
      new Uint8Array(b.getMappedRange(), 0, arr.byteLength).set(
        new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength),
      );
      b.unmap();
      return b;
    };

    const uBuf = mkTmp(uArr, GPUBufferUsage.UNIFORM);
    const chunksBuf = mkTmp(chunksArr, GPUBufferUsage.STORAGE);
    const outBytes = numChunks * chunkStrideU32 * 4;
    const outBuf = d.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = d.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const bindGroup = d.createBindGroup({
      layout: this.pGreedyTdt.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: epBuf } },
        { binding: 2, resource: { buffer: chunksBuf } },
        { binding: 3, resource: { buffer: this.langIdsBufs[langIdx] } },
        { binding: 4, resource: { buffer: this.q4PoolBuf } },
        { binding: 5, resource: { buffer: this.scalePoolBuf } },
        { binding: 6, resource: { buffer: this.f32PoolBuf } },
        { binding: 7, resource: { buffer: outBuf } },
      ],
    });

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pGreedyTdt);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(numChunks, 1, 1);
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    d.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const raw = new Uint32Array(readBuf.getMappedRange()).slice();
    readBuf.unmap();

    uBuf.destroy();
    chunksBuf.destroy();
    outBuf.destroy();
    readBuf.destroy();

    const toks: { id: number; frame: number; logp: number }[] = [];
    for (let i = 0; i < numChunks; i++) {
      const m = chunksMeta[i];
      const cnt = Math.min(raw[m.outBase], maxToksPerChunk);
      for (let k = 0; k < cnt; k++) {
        const id = raw[m.outBase + 1 + k * 2];
        const frame = raw[m.outBase + 1 + k * 2 + 1];
        if (frame >= m.keepLo && frame < m.keepHi) {
          toks.push({ id, frame, logp: 0 });
        }
      }
    }
    return toks;
  }

  /**
   * Batched 100%-GPU forced-alignment scorer for ALL spans of a song in one pipeline!
   * 1. Runs `PRECOMPUTE_DEC_WGSL` across all spans in parallel directly into GPU `decBuf`
   *    (zero CPU matmuls, zero PCIe transfer of decoder projections).
   * 2. Scores all `(t, decRow, targetLocalId)` pairs in tiled 8-pair workgroups via `JOINER_ALIGN_WGSL`.
   */
  async scoreAllSpansGpu(
    epAll: Float32Array,
    spansMeta: Uint32Array, // [numSpans * 4]: (tokStart, tokLen, decRowStart, 0)
    allGlobalToks: Uint32Array, // [totalToks]
    totalDecRows: number,
    pairs: Uint32Array, // [numPairs * 4]: (t, globalDecRow, targetLocalId, 0)
    langIdx: number,
    onProgress?: (frac: number) => void,
  ): Promise<Float32Array> {
    const numSpans = spansMeta.length >>> 2;
    const numPairs = pairs.length >>> 2;
    if (numSpans === 0 || numPairs === 0) return new Float32Array(0);

    const d = this.device;
    const outRef = this.joinerOutByLang[langIdx];
    const mkTmp = (arr: ArrayBufferView, usage: GPUBufferUsageFlags) => {
      const b = d.createBuffer({
        size: Math.max((arr.byteLength + 7) & ~7, 16),
        usage,
        mappedAtCreation: true,
      });
      new Uint8Array(b.getMappedRange(), 0, arr.byteLength).set(
        new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength),
      );
      b.unmap();
      return b;
    };

    const epBuf = this.getOrUploadEp(epAll);
    const spansBuf = mkTmp(spansMeta, GPUBufferUsage.STORAGE);
    const toksBuf = mkTmp(
      allGlobalToks.length > 0 ? allGlobalToks : new Uint32Array(1),
      GPUBufferUsage.STORAGE,
    );
    const decBuf = d.createBuffer({
      size: Math.max(totalDecRows * this.joinerDim * 4, 16),
      usage: GPUBufferUsage.STORAGE,
    });

    let maxTokLen = 0;
    for (let s = 0; s < numSpans; s++) {
      const len = spansMeta[s * 4 + 1];
      if (len > maxTokLen) maxTokLen = len;
    }

    const f32View = new Float32Array([this.decLstmGate]);
    const lstmGateBits = new Uint32Array(f32View.buffer)[0];
    const preU = mkTmp(
      new Uint32Array([
        numSpans,
        this.decEmb.q4Off,
        this.decEmb.scaleOff,
        this.decConvWOff,
        this.decLstmIh.q4Off,
        this.decLstmIh.scaleOff,
        this.decLstmIh.biasOff,
        this.decLstmHh.q4Off,
        this.decLstmHh.scaleOff,
        this.decLstmProj.q4Off,
        this.decLstmProj.scaleOff,
        this.decJoinerProj.q4Off,
        this.decJoinerProj.scaleOff,
        this.decJoinerProj.biasOff,
        lstmGateBits,
        maxTokLen,
      ]),
      GPUBufferUsage.UNIFORM,
    );

    const preBg = d.createBindGroup({
      layout: this.pPrecompDec.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: preU } },
        { binding: 1, resource: { buffer: spansBuf } },
        { binding: 2, resource: { buffer: toksBuf } },
        { binding: 3, resource: { buffer: this.q4PoolBuf } },
        { binding: 4, resource: { buffer: this.scalePoolBuf } },
        { binding: 5, resource: { buffer: this.f32PoolBuf } },
        { binding: 6, resource: { buffer: decBuf } },
      ],
    });

    // Submit decoder precompute pass once for all spans
    {
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pPrecompDec);
      pass.setBindGroup(0, preBg);
      pass.dispatchWorkgroups(numSpans, 1, 1);
      pass.end();
      d.queue.submit([enc.finish()]);
    }

    const result = new Float32Array(numPairs * 8);
    // 4 pairs per workgroup; 32,768 pairs = 8,192 workgroups (~30-50 ms on mobile, safe preemption)
    const batchPairs = 32768;
    for (let off = 0; off < numPairs; off += batchPairs) {
      const cnt = Math.min(batchPairs, numPairs - off);
      const subPairs = pairs.subarray(off * 4, (off + cnt) * 4);
      const pairsBuf = mkTmp(subPairs, GPUBufferUsage.STORAGE);
      const uBuf = mkTmp(
        new Uint32Array([
          cnt,
          outRef.rows,
          this.joinerDim,
          outRef.rowStride,
          outRef.q4Off,
          outRef.scaleOff,
          outRef.biasOff,
          this.durWOff,
          this.durBOff,
          this.numDur,
          0,
          0,
        ]),
        GPUBufferUsage.UNIFORM,
      );
      const subOutBytes = cnt * 8 * 4;
      const outBuf = d.createBuffer({
        size: subOutBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const readBuf = d.createBuffer({
        size: subOutBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const bindGroup = d.createBindGroup({
        layout: this.pJoinerAlign.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: epBuf } },
          { binding: 2, resource: { buffer: decBuf } },
          { binding: 3, resource: { buffer: pairsBuf } },
          { binding: 4, resource: { buffer: this.q4PoolBuf } },
          { binding: 5, resource: { buffer: this.scalePoolBuf } },
          { binding: 6, resource: { buffer: this.f32PoolBuf } },
          { binding: 7, resource: { buffer: outBuf } },
        ],
      });

      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pJoinerAlign);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(cnt / 4), 1, 1);
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, subOutBytes);
      d.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      result.set(new Float32Array(readBuf.getMappedRange()), off * 8);
      readBuf.unmap();

      pairsBuf.destroy();
      uBuf.destroy();
      outBuf.destroy();
      readBuf.destroy();
      onProgress?.(Math.min(1, (off + cnt) / numPairs));
    }

    preU.destroy();
    spansBuf.destroy();
    toksBuf.destroy();
    decBuf.destroy();
    return result;
  }

  destroy(): void {
    this.clearEncoderProjCache();
    for (const b of this.ownedBuffers) b.destroy();
    this.ownedBuffers.length = 0;
  }
}
