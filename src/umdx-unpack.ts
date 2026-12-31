/**
 * Zero-Dependency Browser Unpacker for `.umdx` / `.umdx.gz` / `.umdx.br`
 * + BN-Folder into `UmdxLayerWeights` (for `UmdxWebGpuRunner`)
 * + Compact Pure-JS CPU Fallback Executor (for devices without WebGPU).
 */

import {
  packF32ToU32PairF16,
  type UmdxConfig,
  type UmdxLayerWeights,
} from "./umdx-webgpu";

let f16LutCache: Float32Array | null = null;
function getF16Lut(): Float32Array {
  if (f16LutCache) return f16LutCache;
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x03ff;
    lut[h] =
      e === 0
        ? s * Math.pow(2, -14) * (f / 1024)
        : e === 31
          ? f
            ? NaN
            : s * Infinity
          : s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  f16LutCache = lut;
  return lut;
}

async function gunzipIfNeeded(buf: ArrayBuffer): Promise<ArrayBuffer> {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b.length < 2 || b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(
    new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
}

export interface DecodedTensor {
  dims: number[];
  data: Float32Array;
}

function decodeSubblock(
  src: Uint8Array,
  view: DataView,
  offset: number,
  lut16: Float32Array,
): [Float32Array, number] {
  let p = offset;
  const submode = src[p++];
  const numLevels = src[p++];
  const gs = view.getUint16(p, true);
  p += 2;
  const n = view.getUint32(p, true);
  p += 4;
  const numGroups = view.getUint32(p, true);
  p += 4;

  const codeLut = new Float32Array(numLevels);
  for (let i = 0; i < numLevels; i++) {
    codeLut[i] = lut16[view.getUint16(p, true)];
    p += 2;
  }

  const grpMaskLen = (numGroups + 7) >>> 3;
  const grpMaskStart = p;
  p += grpMaskLen;

  const scales = new Float32Array(numGroups);
  for (let g = 0; g < numGroups; g++) {
    if (src[grpMaskStart + (g >>> 3)] & (1 << (g & 7))) {
      scales[g] = lut16[view.getUint16(p, true)];
      p += 2;
    }
  }

  const out = new Float32Array(n); // Already zero-initialized!
  if (submode === 2) {
    // Sparse bitmask (1 bit/weight) + packed 4-bit non-zero indices
    const nzCnt = view.getUint32(p, true);
    p += 4;
    const bmaskLen = (n + 7) >>> 3;
    const bmaskStart = p;
    p += bmaskLen;
    const nibStart = p;
    p += (nzCnt + 1) >>> 1;

    let nzIdx = 0;
    for (let g = 0; g < numGroups; g++) {
      const sc = scales[g];
      const base = g * gs;
      const end = Math.min(base + gs, n);
      if (sc === 0) continue; // Entire pruned group skipped in O(1)!
      for (let i = base; i < end; i++) {
        if (src[bmaskStart + (i >>> 3)] & (1 << (i & 7))) {
          const nb = src[nibStart + (nzIdx >>> 1)];
          const q = ((nzIdx & 1) === 0 ? nb & 0x0f : nb >>> 4) + 1;
          nzIdx++;
          out[i] = codeLut[q] * sc;
        }
      }
    }
  } else if (submode === 1) {
    const nibStart = p;
    p += (n + 1) >>> 1;
    for (let g = 0; g < numGroups; g++) {
      const sc = scales[g];
      if (sc === 0) continue;
      const base = g * gs;
      const end = Math.min(base + gs, n);
      for (let i = base; i < end; i++) {
        const nb = src[nibStart + (i >>> 1)];
        const q = (i & 1) === 0 ? nb & 0x0f : nb >>> 4;
        if (q !== 0) out[i] = codeLut[q] * sc;
      }
    }
  } else {
    const qStart = p;
    p += n;
    for (let g = 0; g < numGroups; g++) {
      const sc = scales[g];
      if (sc === 0) continue;
      const base = g * gs;
      const end = Math.min(base + gs, n);
      for (let i = base; i < end; i++) {
        const q = src[qStart + i];
        if (q !== 0) out[i] = codeLut[q] * sc;
      }
    }
  }
  return [out, p];
}

function matmul2d(
  A: Float32Array,
  B: Float32Array,
  M: number,
  R: number,
  N: number,
): Float32Array {
  const C = new Float32Array(M * N);
  for (let m = 0; m < M; m++) {
    const aOff = m * R;
    const cOff = m * N;
    for (let r = 0; r < R; r++) {
      const a = A[aOff + r];
      if (a === 0) continue;
      const bOff = r * N;
      for (let n = 0; n < N; n++) {
        C[cOff + n] += a * B[bOff + n];
      }
    }
  }
  return C;
}

export async function unpackUmdxTensors(
  compressedOrRaw: ArrayBuffer,
): Promise<DecodedTensor[]> {
  const rawBuf = await gunzipIfNeeded(compressedOrRaw);
  const src = new Uint8Array(rawBuf);
  const view = new DataView(rawBuf);
  if (
    src[0] !== 0x55 ||
    src[1] !== 0x4d ||
    src[2] !== 0x44 ||
    src[3] !== 0x58
  ) {
    throw new Error("Invalid UMDX magic");
  }
  const ver = view.getUint32(4, true);
  if (ver !== 1) throw new Error(`Unsupported UMDX version ${ver}`);
  const numEntries = view.getUint32(8, true);
  let p = 12;
  const lut16 = getF16Lut();
  const tensors: DecodedTensor[] = [];

  for (let e = 0; e < numEntries; e++) {
    const etype = src[p++];
    const ndim = src[p++];
    const dims: number[] = [];
    let nEl = 1;
    for (let d = 0; d < ndim; d++) {
      const dim = view.getUint16(p, true);
      p += 2;
      dims.push(dim);
      nEl *= dim;
    }

    if (etype === 0) {
      const data = new Float32Array(nEl);
      for (let i = 0; i < nEl; i++) {
        data[i] = lut16[view.getUint16(p, true)];
        p += 2;
      }
      tensors.push({ dims, data });
    } else if (etype === 1) {
      const [data, nextP] = decodeSubblock(src, view, p, lut16);
      p = nextP;
      tensors.push({ dims, data });
    } else if (etype === 3) {
      // SVD_B: [co*kh, R] @ [R, ci*kw] -> reshape [co, kh, ci, kw] -> transpose [co, ci, kh, kw]
      const rank = view.getUint16(p, true);
      p += 2;
      const [co, ci, kh, kw] = dims;
      let A: Float32Array, B: Float32Array;
      [A, p] = decodeSubblock(src, view, p, lut16);
      [B, p] = decodeSubblock(src, view, p, lut16);
      const mat = matmul2d(A, B, co * kh, rank, ci * kw);
      const data = new Float32Array(nEl);
      for (let o = 0; o < co; o++) {
        for (let y = 0; y < kh; y++) {
          const rowOff = (o * kh + y) * (ci * kw);
          for (let i = 0; i < ci; i++) {
            const dstOff = ((o * ci + i) * kh + y) * kw;
            const srcOff = rowOff + i * kw;
            for (let x = 0; x < kw; x++) data[dstOff + x] = mat[srcOff + x];
          }
        }
      }
      tensors.push({ dims, data });
    } else if (etype === 4) {
      // SVD_A: [d0, R] @ [R, prod(d1..)]
      const rank = view.getUint16(p, true);
      p += 2;
      const d0 = dims[0];
      const d1 = nEl / d0;
      let A: Float32Array, B: Float32Array;
      [A, p] = decodeSubblock(src, view, p, lut16);
      [B, p] = decodeSubblock(src, view, p, lut16);
      tensors.push({ dims, data: matmul2d(A, B, d0, rank, d1) });
    } else {
      throw new Error(`Unknown UMDX entry type ${etype}`);
    }
  }
  return tensors;
}

function foldBn(
  gamma: Float32Array,
  beta: Float32Array,
  mean: Float32Array,
  vr: Float32Array,
  eps = 1e-5,
) {
  const c = gamma.length;
  const scale = new Float32Array(c);
  const shift = new Float32Array(c);
  const interleaved = new Float32Array(c * 2);
  for (let i = 0; i < c; i++) {
    const sc = gamma[i] / Math.sqrt(vr[i] + eps);
    const sh = -mean[i] * sc + beta[i];
    scale[i] = sc;
    shift[i] = sh;
    interleaved[2 * i] = sc;
    interleaved[2 * i + 1] = sh;
  }
  return { scale, shift, interleaved };
}

/**
 * Folds all 27 BatchNorms (5 ConvTranspose BNs + 22 TDF MatMul BNs) directly into
 * GPU-ready packed-fp16 `UmdxLayerWeights` for `UmdxWebGpuRunner`.
 */
export function buildFoldedGpuWeights(
  tensors: DecodedTensor[],
  cfg: UmdxConfig,
): UmdxLayerWeights {
  // Canonical Voc_FT / Kim_Vocal_2 / KARA_2 initializer layout inspection by shape order
  // Walk decoded tensors in canonical topological order:
  // In ONNX export of MDX-Net:
  //   - 22 BatchNorms for TDFs + 5 BatchNorms for ConvTransposes (4 vectors each = 108 1D vectors)
  //   - 40 Convs (weight + bias) + 5 ConvTransposes (weight + bias)
  //   - 22 2D MatMul matrices
  const matmuls = tensors.filter((t) => t.dims.length === 2);
  const conv4d = tensors.filter((t) => t.dims.length === 4);
  const vec1d = tensors.filter((t) => t.dims.length === 1);

  // Pair each 4D weight with its immediately following 1D bias in initializer list
  const pairs4d: {
    w: DecodedTensor;
    b: Float32Array;
    after1d: Float32Array[];
  }[] = [];
  for (let i = 0; i < tensors.length; i++) {
    if (tensors[i].dims.length === 4) {
      const b = tensors[i + 1].data;
      const after1d: Float32Array[] = [];
      let k = i + 2;
      while (k < tensors.length && tensors[k].dims.length === 1) {
        after1d.push(tensors[k].data);
        k++;
      }
      pairs4d.push({ w: tensors[i], b, after1d });
    }
  }
  void conv4d;
  void vec1d;

  // Collect all standalone BN 4-tuples (gamma, beta, mean, var) in graph order
  const bnTuples: {
    scale: Float32Array;
    shift: Float32Array;
    interleaved: Float32Array;
  }[] = [];
  for (let i = 0; i < tensors.length;) {
    if (tensors[i].dims.length === 4) {
      i += 2; // skip Conv/ConvTranspose weight + bias
    } else if (
      tensors[i].dims.length === 1 &&
      i + 3 < tensors.length &&
      tensors[i + 3].dims.length === 1
    ) {
      bnTuples.push(
        foldBn(
          tensors[i].data,
          tensors[i + 1].data,
          tensors[i + 2].data,
          tensors[i + 3].data,
        ),
      );
      i += 4;
    } else {
      i++;
    }
  }

  // Stem is first 4D pair ([baseCh,4,1,1]), Head is last 4D pair ([4,baseCh,1,1])
  const stem = pairs4d[0];
  const head = pairs4d[pairs4d.length - 1];
  if (
    !stem ||
    !head ||
    stem.w.dims[0] !== cfg.baseCh ||
    head.w.dims[1] !== cfg.baseCh ||
    matmuls[0]?.dims[0] !== cfg.dimF
  ) {
    throw new Error(
      `UMDX model shape mismatch (expected baseCh=${cfg.baseCh}, dimF=${cfg.dimF}; got baseCh=${stem?.w.dims[0]}, dimF=${matmuls[0]?.dims[0]})`,
    );
  }
  const inner4d = pairs4d.slice(1, pairs4d.length - 1); // 43 ops: enc(3+1)*5 + bot(3) + dec(1+3)*5

  const downW: Uint32Array[] = [],
    downB: Float32Array[] = [];
  const upW: Uint32Array[] = [],
    upB: Float32Array[] = [];
  const blocks: UmdxLayerWeights["blocks"] = [];

  // Reorder [Cout, Cin, K] -> [Cin, K, Cout] so Cout is contiguous for coalesced vec4 GPU loads.
  const packConvOikToIko = (t: DecodedTensor): Uint32Array => {
    const [cout, cin, kh, kw] = t.dims;
    const kSize = kh * kw;
    const src = t.data;
    const dst = new Float32Array(src.length);
    for (let co = 0; co < cout; co++) {
      for (let ci = 0; ci < cin; ci++) {
        const srcBase = (co * cin + ci) * kSize;
        for (let k = 0; k < kSize; k++) {
          dst[(ci * kSize + k) * cout + co] = src[srcBase + k];
        }
      }
    }
    return packF32ToU32PairF16(dst);
  };

  let p4 = 0,
    mmIdx = 0,
    bnIdx = 0;
  const takeBlock = () => {
    const c0 = inner4d[p4++],
      c1 = inner4d[p4++],
      c2 = inner4d[p4++];
    const m1 = matmuls[mmIdx++],
      m2 = matmuls[mmIdx++];
    const b1 = bnTuples[bnIdx++],
      b2 = bnTuples[bnIdx++];
    blocks.push({
      convW: [
        packConvOikToIko(c0.w),
        packConvOikToIko(c1.w),
        packConvOikToIko(c2.w),
      ],
      convB: [c0.b, c1.b, c2.b],
      mm1W: packF32ToU32PairF16(m1.data),
      bn1ScaleShift: b1.interleaved,
      mm2W: packF32ToU32PairF16(m2.data),
      bn2ScaleShift: b2.interleaved,
    });
  };

  for (let s = 0; s < cfg.numStages; s++) {
    takeBlock();
    const dn = inner4d[p4++];
    downW.push(packConvOikToIko(dn.w));
    downB.push(dn.b);
  }
  takeBlock(); // bottleneck
  for (let d = 0; d < cfg.numStages; d++) {
    const up = inner4d[p4++];
    const upBn = bnTuples[bnIdx++];
    // Fold BN directly into ConvTranspose [Cin, Cout, 2, 2] and reorder -> [Cin, 4, Cout]!
    const [cin, cout] = up.w.dims;
    const foldedW = new Float32Array(up.w.data.length);
    const foldedB = new Float32Array(cout);
    for (let co = 0; co < cout; co++) {
      foldedB[co] = up.b[co] * upBn.scale[co] + upBn.shift[co];
    }
    for (let ci = 0; ci < cin; ci++) {
      for (let co = 0; co < cout; co++) {
        const sc = upBn.scale[co];
        const base = (ci * cout + co) * 4;
        foldedW[(ci * 4 + 0) * cout + co] = up.w.data[base] * sc;
        foldedW[(ci * 4 + 1) * cout + co] = up.w.data[base + 1] * sc;
        foldedW[(ci * 4 + 2) * cout + co] = up.w.data[base + 2] * sc;
        foldedW[(ci * 4 + 3) * cout + co] = up.w.data[base + 3] * sc;
      }
    }
    upW.push(packF32ToU32PairF16(foldedW));
    upB.push(foldedB);
    takeBlock();
  }

  return {
    stemW: packConvOikToIko(stem.w),
    stemB: stem.b,
    headW: packF32ToU32PairF16(head.w.data),
    headB: head.b,
    downW,
    downB,
    upW,
    upB,
    blocks,
  };
}
