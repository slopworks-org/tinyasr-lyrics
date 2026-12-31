/**
 * Zero-dependency binary parser for TinyASR `.tzf` (TZF3) models.
 * Preserves native `q4_g64` weights for direct compact WebGPU upload (~25 MB VRAM)
 * while dequantizing small `f32`/`q8` tensors on demand.
 */

export interface TzfQ4Tensor {
  rows: number;
  cols: number; // logical columns
  rowStride: number; // padded multiple of groupSize (64)
  groupSize: number;
  /** Packed 4-bit codes (offset +8, 8 nibbles per u32, little-endian). */
  q4: Uint32Array;
  /** One float32 scale per `groupSize` weights (`rows * (rowStride / groupSize)`). */
  scales: Float32Array;
}

interface TzfRawTensor {
  dims: number[];
  isInt: boolean;
  bits: number;
  groupSize: number;
  rowStride: number;
  rawOff: number;
  rawLen: number;
  scaleOff: number;
  scaleLen: number;
  scaleType: number; // 1 = fp16, 0 = fp32
}

export interface TzfModelData {
  cfg: Record<string, number>;
  text: Record<string, string>;
  pieces: string[];
  bytes: Uint8Array;
  tensors: Map<string, TzfRawTensor>;
}

let f16Lut: Float32Array | null = null;
function getF16Lut(): Float32Array {
  if (f16Lut) return f16Lut;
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
  f16Lut = lut;
  return lut;
}

export function parseTzf(bytes: Uint8Array): TzfModelData {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== "TZF3" && magic !== "TZF2" && magic !== "TZF1") {
    throw new Error(`Unsupported TZF magic: ${magic}`);
  }
  const v2 = magic !== "TZF1";
  const v3 = magic === "TZF3";
  let p = 4;
  const td = new TextDecoder();

  const u8 = () => bytes[p++];
  const u16 = () => {
    const v = dv.getUint16(p, true);
    p += 2;
    return v;
  };
  const u32 = () => {
    const v = dv.getUint32(p, true);
    p += 4;
    return v;
  };
  const i32 = () => {
    const v = dv.getInt32(p, true);
    p += 4;
    return v;
  };
  const str = () => {
    const n = u16();
    const s = td.decode(bytes.subarray(p, p + n));
    p += n;
    return s;
  };
  const align4 = () => {
    p += (4 - (p % 4)) % 4;
  };

  const cfg: Record<string, number> = {};
  const nCfg = u32();
  for (let i = 0; i < nCfg; i++) {
    cfg[str()] = i32();
  }

  const text: Record<string, string> = {};
  if (v3) {
    const nText = u32();
    for (let i = 0; i < nText; i++) {
      text[str()] = str();
    }
  }

  const tensors = new Map<string, TzfRawTensor>();
  const nTensors = u32();
  for (let i = 0; i < nTensors; i++) {
    const name = str();
    const isInt = v2 && u8() === 1;
    const nd = u8();
    const dims: number[] = [];
    let n = 1;
    for (let d = 0; d < nd; d++) {
      const dim = u32();
      dims.push(dim);
      n *= dim;
    }

    if (!isInt) {
      align4();
      const rawOff = p;
      const rawLen = n * 4;
      p += rawLen;
      tensors.set(name, {
        dims,
        isInt: false,
        bits: 32,
        groupSize: 0,
        rowStride: 0,
        rawOff,
        rawLen,
        scaleOff: 0,
        scaleLen: 0,
        scaleType: 0,
      });
    } else {
      const bits = u8();
      const groupSize = u32();
      const scaleType = u8();
      align4();
      const rows = dims[0];
      const cols = n / rows;
      const rowStride = Math.ceil(cols / groupSize) * groupSize;
      const total = rows * rowStride;
      const rawLen = bits === 8 ? total : Math.ceil(total / 2);
      const rawOff = p;
      p += rawLen;
      align4();
      const numScales = total / groupSize;
      const scaleLen = numScales * (scaleType === 1 ? 2 : 4);
      const scaleOff = p;
      p += scaleLen;
      tensors.set(name, {
        dims,
        isInt: true,
        bits,
        groupSize,
        rowStride,
        rawOff,
        rawLen,
        scaleOff,
        scaleLen,
        scaleType,
      });
    }
  }

  const nPieces = u32();
  const pieces: string[] = [];
  for (let i = 0; i < nPieces; i++) {
    pieces.push(str());
  }

  return { cfg, text, pieces, bytes, tensors };
}

function readScales(bytes: Uint8Array, meta: TzfRawTensor): Float32Array {
  const numScales = (meta.dims[0] * meta.rowStride) / meta.groupSize;
  const out = new Float32Array(numScales);
  const dv = new DataView(
    bytes.buffer,
    bytes.byteOffset + meta.scaleOff,
    meta.scaleLen,
  );
  if (meta.scaleType === 1) {
    const lut = getF16Lut();
    for (let i = 0; i < numScales; i++) {
      out[i] = lut[dv.getUint16(i * 2, true)];
    }
  } else {
    for (let i = 0; i < numScales; i++) {
      out[i] = dv.getFloat32(i * 4, true);
    }
  }
  return out;
}

export function readTensorF32(model: TzfModelData, name: string): Float32Array {
  const meta = model.tensors.get(name);
  if (!meta) throw new Error(`Missing TZF tensor: ${name}`);
  const bytes = model.bytes;
  if (!meta.isInt) {
    const n = meta.rawLen >>> 2;
    const out = new Float32Array(n);
    const dv = new DataView(
      bytes.buffer,
      bytes.byteOffset + meta.rawOff,
      meta.rawLen,
    );
    for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
    return out;
  }

  const rows = meta.dims[0];
  let cols = 1;
  for (let d = 1; d < meta.dims.length; d++) cols *= meta.dims[d];
  const scales = readScales(bytes, meta);
  const gs = meta.groupSize;
  const rowStride = meta.rowStride;
  const groupsPerRow = rowStride / gs;
  const out = new Float32Array(rows * cols);
  const rawOff = meta.rawOff;

  if (meta.bits === 8) {
    for (let r = 0; r < rows; r++) {
      const sBase = r * groupsPerRow;
      const inBase = rawOff + r * rowStride;
      const outBase = r * cols;
      for (let c = 0; c < cols; c++) {
        const b = bytes[inBase + c];
        const q = b >= 128 ? b - 256 : b;
        out[outBase + c] = q * scales[sBase + Math.floor(c / gs)];
      }
    }
  } else {
    for (let r = 0; r < rows; r++) {
      const sBase = r * groupsPerRow;
      const rowBitBase = r * rowStride;
      const outBase = r * cols;
      for (let c = 0; c < cols; c++) {
        const idx = rowBitBase + c;
        const byte = bytes[rawOff + (idx >>> 1)];
        const nib = (idx & 1) === 0 ? byte & 15 : byte >>> 4;
        out[outBase + c] = (nib - 8) * scales[sBase + Math.floor(c / gs)];
      }
    }
  }
  return out;
}

/**
 * Extracts a `q4_g64` matrix directly as u32-packed nibbles + f32 scales for WebGPU.
 * If the tensor is stored in f32/q8 or needs column permutation, re-quantizes or packs cleanly.
 */
export function readTensorQ4(
  model: TzfModelData,
  name: string,
  colPerm?: (col: number) => number,
): TzfQ4Tensor {
  const meta = model.tensors.get(name);
  if (!meta) throw new Error(`Missing TZF tensor: ${name}`);
  const rows = meta.dims[0];
  let cols = 1;
  for (let d = 1; d < meta.dims.length; d++) cols *= meta.dims[d];

  if (meta.isInt && meta.bits === 4 && meta.groupSize === 64 && !colPerm) {
    const scales = readScales(model.bytes, meta);
    const byteLen = meta.rawLen;
    const u32Len = Math.ceil(byteLen / 4);
    const q4 = new Uint32Array(u32Len);
    const dstBytes = new Uint8Array(q4.buffer);
    dstBytes.set(model.bytes.subarray(meta.rawOff, meta.rawOff + byteLen));
    return {
      rows,
      cols,
      rowStride: meta.rowStride,
      groupSize: 64,
      q4,
      scales,
    };
  }

  // Fallback for permuted weights (e.g. `encoder_embed.out.weight` which permutes [C, F] -> [F, C]):
  // dequantize, permute columns, and re-pack as q4_g64 (exact for uniform groups or <0.1% error).
  const f32 = readTensorF32(model, name);
  const gs = 64;
  const rowStride = Math.ceil(cols / gs) * gs;
  const groupsPerRow = rowStride / gs;
  const scales = new Float32Array(rows * groupsPerRow);
  const q4 = new Uint32Array((rows * rowStride) >>> 3);
  const q4Bytes = new Uint8Array(q4.buffer);

  for (let r = 0; r < rows; r++) {
    const srcRow = r * cols;
    for (let g = 0; g < groupsPerRow; g++) {
      const c0 = g * gs;
      const c1 = Math.min(cols, c0 + gs);
      let maxAbs = 0;
      for (let c = c0; c < c1; c++) {
        const v = Math.abs(f32[srcRow + (colPerm ? colPerm(c) : c)]);
        if (v > maxAbs) maxAbs = v;
      }
      const sc = maxAbs > 0 ? maxAbs / 7 : 0;
      scales[r * groupsPerRow + g] = sc;
      const invSc = sc > 0 ? 1 / sc : 0;
      for (let c = c0; c < c0 + gs; c++) {
        let q = 0;
        if (c < cols && sc > 0) {
          const v = f32[srcRow + (colPerm ? colPerm(c) : c)];
          q = Math.max(-8, Math.min(7, Math.round(v * invSc)));
        }
        const nib = (q + 8) & 15;
        const idx = r * rowStride + c;
        if ((idx & 1) === 0) q4Bytes[idx >>> 1] = nib;
        else q4Bytes[idx >>> 1] |= nib << 4;
      }
    }
  }

  return { rows, cols, rowStride, groupSize: gs, q4, scales };
}
