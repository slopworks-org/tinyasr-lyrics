/**
 * Dedicated Module Web Worker for UVR-MDX-NET Vocal Separation.
 *
 * Runs 100% off the main UI thread:
 * - Cached `.umdx.gz` fetch + gzip decompression + codebook weight unpacking
 * - `UmdxWebGpuRunner` (cost-balanced chunked WebGPU dispatches + compositor yields)
 * - `PffftSTFT` (NEON/SIMD WASM FFT forward/inverse) + zero-edge Tukey COLA overlap-add
 * - Zero-copy Transferable `Float32Array` stereo I/O (no WAV encode/decode, no DOM/AudioContext)
 */

import { PffftSTFT, SeparationStage } from "web-audio-separation";
import {
  formatFetchError,
  formatSepDemixing,
  formatSepLoadingModel,
  formatSepLoadingProgress,
  t,
  type Locale,
} from "./i18n";
import { buildFoldedGpuWeights, unpackUmdxTensors } from "./umdx-unpack";
import {
  UmdxWebGpuRunner,
  type UmdxConfig,
  type UmdxRunnerOptions,
} from "./umdx-webgpu";

const UMDX_CACHE = "umdx-models-v2";

const MDX1_9703_CFG: UmdxConfig = {
  dimF: 2048,
  dimT: 256,
  baseCh: 32,
  numStages: 5,
  tdfBottleneckDiv: 8,
};

const N_FFT = 6144;
const HOP_LENGTH = 1024;
const SEGMENT_SIZE = 256;
const TUKEY_FADE = 8192;
const NORM_THRESHOLD = 0.9;
const AMP_THRESHOLD = 0.6;

export interface SeparatorWorkerRequest {
  type: "separate";
  id: number;
  locale: Locale;
  modelUrl: string;
  expectedMb: number;
  sizeLabel: string;
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
  overlap?: number;
  runnerOptions?: UmdxRunnerOptions;
}

export type SeparatorWorkerResponse =
  | {
      type: "progress";
      id: number;
      stage: SeparationStage;
      fraction: number;
      chunk?: number;
      totalChunks?: number;
      message: string;
    }
  | {
      type: "done";
      id: number;
      left: Float32Array;
      right: Float32Array;
      sampleRate: number;
      totalChunks: number;
      demixMs: number;
    }
  | {
      type: "error";
      id: number;
      message: string;
      webgpuUnavailable?: boolean;
    };

let cachedRunner: UmdxWebGpuRunner | null = null;
let cachedStft: PffftSTFT | null = null;
let cachedModelUrl = "";
let inflightDownload: Promise<ArrayBuffer> | null = null;

async function fetchUmdxCached(
  url: string,
  expectedMb: number,
  locale: Locale,
  onProgress?: (fraction: number, loadedMb: number, totalMb: number) => void,
): Promise<ArrayBuffer> {
  let cache: Cache | undefined;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(UMDX_CACHE);
      const hit = await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        const mb = buf.byteLength / 1e6;
        onProgress?.(1, mb, mb);
        return buf;
      }
    }
  } catch {
    // ignore CacheStorage errors in restricted contexts
  }

  if (!inflightDownload) {
    inflightDownload = (async () => {
      const res = await fetch(url);
      if (!res.ok) throw new Error(formatFetchError(url, res.status, locale));
      const total =
        Number(res.headers.get("content-length")) || expectedMb * 1e6;
      if (!res.body) {
        const ab = await res.arrayBuffer();
        if (cache)
          await cache.put(url, new Response(ab.slice(0))).catch(() => {});
        return ab;
      }
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      onProgress?.(0, 0, total / 1e6);
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          loaded += value.byteLength;
          const denom = Math.max(total, loaded);
          onProgress?.(loaded / denom, loaded / 1e6, denom / 1e6);
        }
      }
      const ab = await new Blob(chunks as BlobPart[]).arrayBuffer();
      if (cache)
        await cache.put(url, new Response(ab.slice(0))).catch(() => {});
      return ab;
    })();
    inflightDownload.finally(() => {
      inflightDownload = null;
    });
  }

  return inflightDownload;
}

function maxAbsStereo(a: Float32Array, b: Float32Array): number {
  let peak = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Math.abs(a[i]);
    if (va > peak) peak = va;
  }
  for (let i = 0; i < b.length; i++) {
    const vb = Math.abs(b[i]);
    if (vb > peak) peak = vb;
  }
  return peak;
}

function scaleStereoInPlace(
  a: Float32Array,
  b: Float32Array,
  gain: number,
): void {
  if (gain === 1) return;
  for (let i = 0; i < a.length; i++) a[i] *= gain;
  for (let i = 0; i < b.length; i++) b[i] *= gain;
}

function gainForNormalize(
  peak: number,
  normThresh: number,
  ampThresh: number,
): number {
  if (peak > normThresh) return normThresh / peak;
  if (peak < ampThresh && peak > 0) return ampThresh / peak;
  return 1;
}

function tukeyColaWindowCpu(
  chunkSize: number,
  trim: number,
  fade: number,
): Float32Array {
  const w = new Float32Array(chunkSize);
  for (let i = 0; i < fade; i++) {
    const ramp = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    w[trim + i] = ramp;
    w[chunkSize - trim - fade + i] = 1 - ramp;
  }
  for (let i = trim + fade; i < chunkSize - trim - fade; i++) {
    w[i] = 1;
  }
  return w;
}

function hannWindowCpu(n: number): Float32Array {
  const isEven = 1 - (n % 2);
  const w = new Float32Array(n);
  const denom = n + isEven - 1;
  for (let r = 0; r < n; r++) {
    w[r] = 0.5 - 0.5 * Math.cos((2 * Math.PI * r) / denom);
  }
  return w;
}

function send(msg: SeparatorWorkerResponse, transfer?: Transferable[]): void {
  // Dedicated Worker postMessage does not take a targetOrigin argument.
  const workerGlobal = self as unknown as Worker;
  if (transfer && transfer.length > 0) {
    // oxlint-disable-next-line unicorn/require-post-message-target-origin
    workerGlobal.postMessage(msg, transfer);
  } else {
    // oxlint-disable-next-line unicorn/require-post-message-target-origin
    workerGlobal.postMessage(msg);
  }
}

async function ensureEngine(req: SeparatorWorkerRequest): Promise<{
  runner: UmdxWebGpuRunner;
  stft: PffftSTFT;
}> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    const err = new Error("WebGPU unavailable in Worker");
    (err as Error & { webgpuUnavailable?: boolean }).webgpuUnavailable = true;
    throw err;
  }

  if (
    cachedRunner &&
    cachedStft &&
    cachedModelUrl === req.modelUrl &&
    !req.runnerOptions
  ) {
    return { runner: cachedRunner, stft: cachedStft };
  }

  if (cachedRunner && req.runnerOptions) {
    cachedRunner.destroy();
    cachedRunner = null;
  }

  send({
    type: "progress",
    id: req.id,
    stage: SeparationStage.LoadingModel,
    fraction: 0.05,
    message: formatSepLoadingModel(req.sizeLabel, req.locale),
  });

  const compressed = await fetchUmdxCached(
    req.modelUrl,
    req.expectedMb,
    req.locale,
    (frac, loadedMb, totalMb) => {
      send({
        type: "progress",
        id: req.id,
        stage: SeparationStage.LoadingModel,
        fraction: frac * 0.65,
        message: formatSepLoadingProgress(loadedMb, totalMb, req.locale),
      });
    },
  );

  send({
    type: "progress",
    id: req.id,
    stage: SeparationStage.LoadingModel,
    fraction: 0.75,
    message: t("sepPreparingGraph", req.locale),
  });

  const tensors = await unpackUmdxTensors(compressed);
  const gpuWeights = buildFoldedGpuWeights(tensors, MDX1_9703_CFG);

  let runner: UmdxWebGpuRunner;
  try {
    runner = await UmdxWebGpuRunner.create(
      MDX1_9703_CFG,
      gpuWeights,
      req.runnerOptions,
    );
  } catch (e) {
    const err = e instanceof Error ? e : new Error(String(e));
    (err as Error & { webgpuUnavailable?: boolean }).webgpuUnavailable = true;
    throw err;
  }

  if (!cachedStft) {
    const stft = new PffftSTFT(N_FFT, HOP_LENGTH, MDX1_9703_CFG.dimF);
    await stft.init();
    cachedStft = stft;
  }

  cachedRunner = runner;
  cachedModelUrl = req.modelUrl;

  send({
    type: "progress",
    id: req.id,
    stage: SeparationStage.LoadingModel,
    fraction: 1,
    message: t("sepModelReady", req.locale),
  });

  return { runner, stft: cachedStft };
}

async function handleSeparate(req: SeparatorWorkerRequest): Promise<void> {
  const { runner, stft } = await ensureEngine(req);
  const { left, right, sampleRate } = req;
  const numSamples = left.length;
  const useTukey = req.overlap === undefined;
  const overlap = req.overlap ?? 0.25;

  // 1. Pre-demix peak normalization in-place (replicates MDXSeparator.separate)
  const mixPeak = maxAbsStereo(left, right);
  scaleStereoInPlace(
    left,
    right,
    gainForNormalize(mixPeak, NORM_THRESHOLD, AMP_THRESHOLD),
  );

  // 2. Chunk geometry:
  // Default mode uses a zero-edge Tukey COLA window (zero over the outer STFT `trim` samples,
  // smooth raised-cosine crossfade over `TUKEY_FADE`, flat 1.0 interior -> ~5.5% overlap,
  // 20% fewer chunks with zero STFT edge contamination).
  const trim = N_FFT >> 1; // 3072
  const chunkSize = HOP_LENGTH * (SEGMENT_SIZE - 1); // 261,120
  let padL: number;
  let paddedLen: number;
  const starts: number[] = [];

  if (useTukey) {
    padL = trim + TUKEY_FADE;
    const step = chunkSize - 2 * trim - TUKEY_FADE;
    paddedLen = padL + numSamples + trim + TUKEY_FADE + chunkSize;
    const endNeed = padL + numSamples;
    for (let s = 0; ; s += step) {
      starts.push(s);
      if (s + chunkSize - trim - TUKEY_FADE >= endNeed) break;
    }
  } else {
    padL = trim;
    const genSize = chunkSize - 2 * trim;
    const padEnd = genSize + trim - (numSamples % genSize);
    paddedLen = trim + numSamples + padEnd;
    const step = Math.floor((1 - overlap) * chunkSize);
    const effectiveLen = paddedLen - chunkSize;
    for (let s = 0; s <= effectiveLen && s < paddedLen; s += step) {
      if (Math.min(s + chunkSize, paddedLen) - s < N_FFT) break;
      starts.push(s);
    }
    const minRequiredEnd = Math.min(paddedLen, trim * 2 + numSamples);
    if (
      effectiveLen >= 0 &&
      (starts.length === 0 ||
        (starts[starts.length - 1] + chunkSize < minRequiredEnd &&
          starts[starts.length - 1] < effectiveLen))
    ) {
      starts.push(effectiveLen);
    }
  }
  const totalChunks = starts.length;

  const accL = new Float32Array(paddedLen);
  const accR = new Float32Array(paddedLen);
  const winSum = new Float32Array(paddedLen);
  const chunkIn = new Float32Array(2 * chunkSize);
  const tukeyWin = useTukey
    ? tukeyColaWindowCpu(chunkSize, trim, TUKEY_FADE)
    : null;
  const winCache = new Map<number, Float32Array>();
  const getWindow = (len: number): Float32Array => {
    if (tukeyWin && len === chunkSize) return tukeyWin;
    let w = winCache.get(len);
    if (!w) {
      w = overlap === 0 ? new Float32Array(len).fill(1) : hannWindowCpu(len);
      winCache.set(len, w);
    }
    return w;
  };

  const tDemix0 = performance.now();
  let doneChunks = 0;

  const prepareSpecIn = (
    start: number,
    actualChunkSize: number,
  ): Float32Array => {
    chunkIn.fill(0);
    const lo = Math.max(start, padL);
    const hi = Math.min(start + actualChunkSize, padL + numSamples);
    if (hi > lo) {
      const srcStart = lo - padL;
      const srcEnd = hi - padL;
      const dstOff = lo - start;
      chunkIn.set(left.subarray(srcStart, srcEnd), dstOff);
      chunkIn.set(right.subarray(srcStart, srcEnd), chunkSize + dstOff);
    }
    return stft.forward(chunkIn, 1, chunkSize);
  };

  const applySpecOut = (
    specOut: Float32Array,
    start: number,
    actualChunkSize: number,
  ): void => {
    const wavOut = stft.inverse(specOut, 1);
    const win = getWindow(actualChunkSize);
    for (let i = 0; i < actualChunkSize; i++) {
      const wi = win[i];
      if (wi === 0) continue;
      accL[start + i] += wavOut[i] * wi;
      accR[start + i] += wavOut[chunkSize + i] * wi;
      winSum[start + i] += wi;
    }

    doneChunks++;
    const fraction = Math.min(doneChunks / totalChunks, 1);
    const pct = Math.round(fraction * 100);
    send({
      type: "progress",
      id: req.id,
      stage: SeparationStage.Demixing,
      fraction,
      chunk: doneChunks,
      totalChunks,
      message: formatSepDemixing(pct, doneChunks, totalChunks, req.locale),
    });
  };

  // Pipeline CPU STFT forward(i+1) & inverse(i-1)+OLA concurrently with GPU chunk i.
  // `runner.runChunk()` uploads `specIn` synchronously before its first `await`.
  let nextSpecIn: Float32Array | null =
    totalChunks > 0
      ? prepareSpecIn(
          starts[0],
          Math.min(starts[0] + chunkSize, paddedLen) - starts[0],
        )
      : null;
  let prevResult: {
    specOut: Float32Array;
    start: number;
    actualChunkSize: number;
  } | null = null;

  for (let idx = 0; idx < totalChunks; idx++) {
    const start = starts[idx];
    const actualChunkSize = Math.min(start + chunkSize, paddedLen) - start;
    const gpuPromise = runner.runChunk(nextSpecIn!);
    nextSpecIn = null;

    if (prevResult) {
      applySpecOut(
        prevResult.specOut,
        prevResult.start,
        prevResult.actualChunkSize,
      );
      prevResult = null;
    }
    if (idx + 1 < totalChunks) {
      const nextStart = starts[idx + 1];
      const nextLen = Math.min(nextStart + chunkSize, paddedLen) - nextStart;
      nextSpecIn = prepareSpecIn(nextStart, nextLen);
    }

    const specOut = await gpuPromise;
    prevResult = { specOut, start, actualChunkSize };
  }
  if (prevResult) {
    applySpecOut(
      prevResult.specOut,
      prevResult.start,
      prevResult.actualChunkSize,
    );
  }

  const demixMs = performance.now() - tDemix0;

  // 3. Finalize valid [padL .. padL + numSamples), restore mixPeak, and output-normalize in-place
  // Reuse transferred `left` & `right` buffers directly to save another 74 MB allocation!
  const outL = left;
  const outR = right;
  let outPeak = 0;
  for (let i = 0; i < numSamples; i++) {
    const denom = winSum[padL + i] + 1e-8;
    const vl = (accL[padL + i] / denom) * mixPeak;
    const vr = (accR[padL + i] / denom) * mixPeak;
    outL[i] = vl;
    outR[i] = vr;
    const al = Math.abs(vl);
    const ar = Math.abs(vr);
    if (al > outPeak) outPeak = al;
    if (ar > outPeak) outPeak = ar;
  }
  scaleStereoInPlace(
    outL,
    outR,
    gainForNormalize(outPeak, NORM_THRESHOLD, AMP_THRESHOLD),
  );

  send(
    {
      type: "done",
      id: req.id,
      left: outL,
      right: outR,
      sampleRate,
      totalChunks: doneChunks,
      demixMs,
    },
    [outL.buffer, outR.buffer],
  );
}

self.addEventListener("message", (ev: MessageEvent<SeparatorWorkerRequest>) => {
  const msg = ev.data;
  if (!msg || msg.type !== "separate") return;
  handleSeparate(msg).catch((err) => {
    const webgpuUnavailable = Boolean(
      (err as { webgpuUnavailable?: boolean })?.webgpuUnavailable,
    );
    send({
      type: "error",
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
      webgpuUnavailable,
    });
  });
});
