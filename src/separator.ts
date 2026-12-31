import { SeparationStage } from "web-audio-separation";
import { formatMb, getLocale, t } from "./i18n";
import {
  DEFAULT_SEPARATION_MODEL,
  resolveAssetUrl,
  SEPARATION_MODEL,
  type SeparationPresetId,
} from "./models-meta";
import type {
  SeparatorWorkerRequest,
  SeparatorWorkerResponse,
} from "./separator-worker";
import type { SeparationResult } from "./types";

export { SeparationStage };

const UMDX_CACHE = "umdx-models-v2";
const TARGET_SAMPLE_RATE = 44100;

let sharedWorker: Worker | null = null;
let workerUnavailable = false;
let reqSeq = 1;
let inflightPrefetch: Promise<void> | null = null;

export async function detectWebGpuSupport(): Promise<boolean> {
  if (workerUnavailable) return false;
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    return Boolean(adapter);
  } catch {
    return false;
  }
}

export async function getAudioDuration(file: File): Promise<number> {
  const buf = await file.arrayBuffer();
  const decoded = await new OfflineAudioContext(
    2,
    1,
    TARGET_SAMPLE_RATE,
  ).decodeAudioData(buf);
  return decoded.duration;
}

async function decodeStereoForWorker(file: File): Promise<{
  left: Float32Array;
  right: Float32Array;
  durationSec: number;
  sampleRate: number;
}> {
  const buf = await file.arrayBuffer();
  const decoded = await new OfflineAudioContext(
    2,
    1,
    TARGET_SAMPLE_RATE,
  ).decodeAudioData(buf);
  // Copy into fresh standalone ArrayBuffers so Transferable transfer works across Chrome, Safari, and Firefox
  const left = new Float32Array(decoded.getChannelData(0));
  const right = new Float32Array(
    decoded.getChannelData(decoded.numberOfChannels > 1 ? 1 : 0),
  );
  return {
    left,
    right,
    durationSec: decoded.duration,
    sampleRate: decoded.sampleRate || TARGET_SAMPLE_RATE,
  };
}

function resolveModelUrl(rawUrl: string): string {
  return resolveAssetUrl(rawUrl);
}

export function prefetchSeparationModel(
  _presetId: SeparationPresetId = DEFAULT_SEPARATION_MODEL,
): void {
  if (inflightPrefetch) return;
  const url = resolveModelUrl(SEPARATION_MODEL.umdxUrl);
  inflightPrefetch = (async () => {
    try {
      if (typeof caches === "undefined") return;
      const cache = await caches.open(UMDX_CACHE);
      const hit = await cache.match(url);
      if (hit) return;
      const res = await fetch(url);
      if (res.ok) {
        const ab = await res.arrayBuffer();
        await cache.put(url, new Response(ab)).catch(() => {});
      }
    } catch {
      // ignore prefetch errors
    } finally {
      inflightPrefetch = null;
    }
  })();
}

function getOrCreateWorker(): Worker | null {
  if (workerUnavailable || typeof Worker === "undefined") return null;
  if (sharedWorker) return sharedWorker;
  try {
    const workerFile =
      typeof SEPARATOR_WORKER_FILE === "string"
        ? SEPARATOR_WORKER_FILE
        : "separator-worker.js";
    sharedWorker = new Worker(resolveAssetUrl(workerFile), {
      type: "module",
    });
    return sharedWorker;
  } catch {
    workerUnavailable = true;
    return null;
  }
}

function terminateBrokenWorker(): void {
  if (sharedWorker) {
    try {
      sharedWorker.terminate();
    } catch {
      // ignore
    }
    sharedWorker = null;
  }
}

export async function separateAudioFile(
  file: File,
  presetId: SeparationPresetId,
  onProgress: (info: {
    stage: SeparationStage;
    fraction: number;
    chunk?: number;
    totalChunks?: number;
    message: string;
  }) => void,
  opts?: { overlap?: number },
): Promise<SeparationResult> {
  const t0 = performance.now();
  const hasWebGpu = await detectWebGpuSupport();

  const locale = getLocale();
  const makeBandpassFallback = (durationSec: number): SeparationResult => {
    onProgress({
      stage: SeparationStage.WritingOutput,
      fraction: 1,
      message: t("sepBandpassFallback", locale),
    });
    return {
      originalFile: file,
      fileName: file.name,
      modelName: presetId,
      durationSec,
      elapsedSec: (performance.now() - t0) / 1000,
      backend: "bandpass",
    };
  };

  if (!hasWebGpu) {
    const durationSec = await getAudioDuration(file);
    return makeBandpassFallback(durationSec);
  }

  // Decode file ONCE on the main thread at 44.1 kHz, then transfer stereo buffers zero-copy to Worker!
  const { left, right, durationSec, sampleRate } =
    await decodeStereoForWorker(file);
  const worker = getOrCreateWorker();
  if (!worker) {
    return makeBandpassFallback(durationSec);
  }

  const id = reqSeq++;
  const modelUrl = resolveModelUrl(SEPARATION_MODEL.umdxUrl);

  try {
    const vocalsPcm = await new Promise<[Float32Array, Float32Array]>(
      (resolve, reject) => {
        const cleanup = () => {
          worker.removeEventListener("message", onMessage);
          worker.removeEventListener("error", onError);
        };

        const onMessage = (ev: MessageEvent<SeparatorWorkerResponse>) => {
          const m = ev.data;
          if (!m || m.id !== id) return;
          if (m.type === "progress") {
            onProgress({
              stage: m.stage,
              fraction: m.fraction,
              ...(m.chunk !== undefined ? { chunk: m.chunk } : {}),
              ...(m.totalChunks !== undefined
                ? { totalChunks: m.totalChunks }
                : {}),
              message: m.message,
            });
          } else if (m.type === "done") {
            cleanup();
            resolve([m.left, m.right]);
          } else if (m.type === "error") {
            cleanup();
            const err = new Error(m.message);
            if (m.webgpuUnavailable !== undefined) {
              (
                err as Error & { webgpuUnavailable?: boolean }
              ).webgpuUnavailable = m.webgpuUnavailable;
            }
            reject(err);
          }
        };

        const onError = (ev: ErrorEvent) => {
          cleanup();
          const err = new Error(ev.message || t("sepWorkerError", locale));
          (err as Error & { webgpuUnavailable?: boolean }).webgpuUnavailable =
            true;
          reject(err);
        };

        worker.addEventListener("message", onMessage);
        worker.addEventListener("error", onError);

        const req: SeparatorWorkerRequest = {
          type: "separate",
          id,
          locale,
          modelUrl,
          expectedMb: SEPARATION_MODEL.expectedMb,
          sizeLabel: formatMb(SEPARATION_MODEL.expectedMb, locale),
          left,
          right,
          sampleRate,
          ...(opts?.overlap !== undefined ? { overlap: opts.overlap } : {}),
        };
        worker.postMessage(req, [left.buffer, right.buffer]);
      },
    );

    return {
      originalFile: file,
      fileName: file.name,
      modelName: presetId,
      durationSec,
      elapsedSec: (performance.now() - t0) / 1000,
      backend: "webgpu",
      vocalsPcm,
      vocalsSampleRate: sampleRate,
    };
  } catch (err) {
    if ((err as { webgpuUnavailable?: boolean })?.webgpuUnavailable) {
      workerUnavailable = true;
      terminateBrokenWorker();
      return makeBandpassFallback(durationSec);
    }
    throw err;
  }
}
