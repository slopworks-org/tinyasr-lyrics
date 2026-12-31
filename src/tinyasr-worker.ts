/**
 * Dedicated Module Web Worker for WebGPU TinyASR Zipformer2 Encoding,
 * Parallel Multi-Chunk Greedy TDT Decoding, and Exact TDT Forced Alignment.
 *
 * Runs 100% off the main UI thread without downloading WASM or VAD binaries:
 * - Cached `tinyasr_en_ru_uk.pack.gz` fetch + gzip + TZF3 restore + Q4 GPU upload
 * - Single-pass 25 Hz Zipformer2 encoding on WebGPU (~1.9s for a 5-min song on Apple Silicon)
 * - Parallel GPU greedy TDT decoding (~0.15s) for anchor discovery or blind transcription
 * - Batched 100%-GPU TDT forced alignment when lyrics are known (LRCLIB / pasted text)
 */

import { alignLyricsToAsr, type AlignmentResult } from "./align";
import {
  formatAsrAligningProgress,
  formatAsrDownloading,
  formatAsrEncodingProgress,
  formatFetchError,
  t,
  type Locale,
} from "./i18n";
import { KaldiFbank } from "./tinyasr-fbank";
import { type AlignSpanRequest, TinyAsrTdtHelper } from "./tinyasr-tdt";
import { parseTzf } from "./tinyasr-tzf";
import { TinyAsrWebGpuEncoder } from "./tinyasr-webgpu";
import type { LyricLine, TimedWord } from "./types";
import { restoreTZF3 } from "./tzf-unpack";

const CACHE_NAME = "tinyasr-ultra-v2";

export interface TinyAsrWorkerRequest {
  type: "transcribe";
  id: number;
  locale: Locale;
  packUrl: string;
  expectedMb: number;
  pcm: Float32Array;
  durationSec: number;
  langCode: "en" | "ru" | "uk";
  plainLyrics?: string;
}

export interface SimpleWorkerWord {
  text: string;
  start: number;
  end: number;
}

export type TinyAsrWorkerResponse =
  | {
      type: "progress";
      id: number;
      phase: "boot" | "model" | "transcribe";
      fraction: number;
      message: string;
    }
  | {
      type: "done";
      id: number;
      words: SimpleWorkerWord[];
      preAligned?: AlignmentResult;
      detectedLang: string;
      rtf: number;
    }
  | {
      type: "error";
      id: number;
      message: string;
      webgpuUnavailable?: boolean;
    };

let cachedGpu: TinyAsrWebGpuEncoder | null = null;
let cachedTdt: TinyAsrTdtHelper | null = null;
let cachedFbank: KaldiFbank | null = null;
let cachedPackUrl = "";

function send(msg: TinyAsrWorkerResponse): void {
  const workerGlobal = self as unknown as Worker;
  // oxlint-disable-next-line unicorn/require-post-message-target-origin
  workerGlobal.postMessage(msg);
}

async function gunzipIfNeeded(buf: ArrayBuffer): Promise<ArrayBuffer> {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b.length < 2 || b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(
    new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
}

async function fetchPackCached(
  url: string,
  expectedMb: number,
  locale: Locale,
  onProgress?: (loaded: number, total: number) => void,
): Promise<ArrayBuffer> {
  let cache: Cache | undefined;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        onProgress?.(buf.byteLength, buf.byteLength);
        return buf;
      }
    }
  } catch {
    // ignore CacheStorage errors
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error(formatFetchError(url, res.status, locale));
  const total = Number(res.headers.get("content-length")) || expectedMb * 1e6;

  if (!res.body || !onProgress) {
    const ab = await res.arrayBuffer();
    if (cache) await cache.put(url, new Response(ab.slice(0))).catch(() => {});
    return ab;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  onProgress(0, total);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress(loaded, Math.max(total, loaded));
    }
  }
  const ab = await new Blob(chunks as BlobPart[]).arrayBuffer();
  if (cache) await cache.put(url, new Response(ab.slice(0))).catch(() => {});
  return ab;
}

async function ensureEngine(req: TinyAsrWorkerRequest): Promise<{
  gpu: TinyAsrWebGpuEncoder;
  tdt: TinyAsrTdtHelper;
  fbank: KaldiFbank;
}> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    const err = new Error("WebGPU unavailable in TinyASR Worker");
    (err as Error & { webgpuUnavailable?: boolean }).webgpuUnavailable = true;
    throw err;
  }

  if (cachedGpu && cachedTdt && cachedFbank && cachedPackUrl === req.packUrl) {
    return { gpu: cachedGpu, tdt: cachedTdt, fbank: cachedFbank };
  }

  send({
    type: "progress",
    id: req.id,
    phase: "boot",
    fraction: 0.25,
    message: t("asrPreparingWebgpu", req.locale),
  });

  const packGz = await fetchPackCached(
    req.packUrl,
    req.expectedMb,
    req.locale,
    (loaded, total) => {
      const frac = total > 0 ? Math.min(1, loaded / total) : 0;
      send({
        type: "progress",
        id: req.id,
        phase: "model",
        fraction: frac * 0.82,
        message: formatAsrDownloading(
          loaded / 1e6,
          Math.max(total, loaded) / 1e6,
          req.locale,
        ),
      });
    },
  );

  send({
    type: "progress",
    id: req.id,
    phase: "model",
    fraction: 0.88,
    message: t("asrUnpackingModel", req.locale),
  });

  const packBuf = await gunzipIfNeeded(packGz);
  const tzfBytes = restoreTZF3(new Uint8Array(packBuf));
  const model = parseTzf(tzfBytes);

  let gpu: TinyAsrWebGpuEncoder;
  try {
    gpu = await TinyAsrWebGpuEncoder.create(model);
  } catch (e) {
    const err = e instanceof Error ? e : new Error(String(e));
    (err as Error & { webgpuUnavailable?: boolean }).webgpuUnavailable = true;
    throw err;
  }

  cachedGpu?.destroy();
  cachedGpu = gpu;
  cachedTdt = new TinyAsrTdtHelper(model.pieces, gpu.langs);
  cachedFbank = new KaldiFbank();
  cachedPackUrl = req.packUrl;

  send({
    type: "progress",
    id: req.id,
    phase: "model",
    fraction: 1,
    message: t("asrPreparingWebgpu", req.locale),
  });

  return { gpu: cachedGpu, tdt: cachedTdt, fbank: cachedFbank };
}

function shiftAndClampWords(
  words: SimpleWorkerWord[],
  durationSec: number,
  shiftCenter: boolean,
): SimpleWorkerWord[] {
  const out: SimpleWorkerWord[] = [];
  for (const w of words) {
    const d = shiftCenter ? Math.min(0.1, (w.end - w.start) / 2) : 0;
    const prev = out.length > 0 ? out[out.length - 1] : null;
    const start = Math.min(
      Math.max(0, durationSec - 0.01),
      Math.max(w.start + d, (prev ? prev.start : -0.01) + 0.01),
    );
    if (prev) prev.end = Math.min(start, prev.end);
    out.push({
      text: w.text,
      start,
      end: Math.min(durationSec, Math.max(start + 0.01, w.end + d)),
    });
  }
  return out;
}

async function handleTranscribe(req: TinyAsrWorkerRequest): Promise<void> {
  const t0 = performance.now();
  const { gpu, tdt, fbank } = await ensureEngine(req);

  const { pcm, durationSec, langCode } = req;
  const sr = 16000;
  const langIdx = Math.max(
    0,
    gpu.langs.findIndex((l) => l.code === langCode),
  );
  const plainLyrics = (req.plainLyrics ?? "").trim();
  const hasLyrics = plainLyrics.length >= 12;

  const totalT = Math.max(1, Math.ceil(durationSec * 25));
  const epAll = new Float32Array(totalT * 512);
  const winSec = 20;
  const strideSec = 17;
  const padSec = (winSec - strideSec) / 2; // 1.5s guard on each side
  const totalChunks = Math.max(1, Math.ceil(durationSec / strideSec));

  try {
    // 1. Single-pass WebGPU Zipformer2 encoding across overlapping 20s chunks
    const encWeight = hasLyrics ? 0.65 : 0.9;
    let chunkIdx = 0;
    for (let a = 0; a < durationSec; a += strideSec) {
      const b = Math.min(durationSec, a + strideSec);
      const l = Math.max(0, a - padSec);
      const r = Math.min(durationSec, b + padSec);
      const s0 = Math.floor(l * sr);
      const s1 = Math.min(pcm.length, Math.ceil(r * sr));
      const { feats, numFrames } = fbank.compute(pcm.subarray(s0, s1));
      if (numFrames >= 16) {
        const { ep, te } = await gpu.encodeChunkProjected(
          feats,
          numFrames,
          langIdx,
        );
        const fKeepLo = a === 0 ? 0 : Math.round((a - l) * 25);
        const fKeepHi =
          b >= durationSec - 0.01 ? te : Math.min(te, Math.round((b - l) * 25));
        const gStart = Math.round(l * 25);
        for (let f = fKeepLo; f < fKeepHi; f++) {
          const gf = gStart + f;
          if (gf >= 0 && gf < totalT) {
            epAll.set(ep.subarray(f * 512, (f + 1) * 512), gf * 512);
          }
        }
      }
      chunkIdx++;
      const frac = Math.min(1, chunkIdx / totalChunks);
      send({
        type: "progress",
        id: req.id,
        phase: "transcribe",
        fraction: frac * encWeight,
        message: formatAsrEncodingProgress(Math.round(frac * 100), req.locale),
      });
    }

    // 2. Parallel multi-chunk GPU greedy blind decode (~0.15s)
    const greedyToks = await gpu.greedyDecodeFull(epAll, totalT, langIdx, {
      blind: true,
    });
    const rawGreedyWords = tdt.tokensToWords(greedyToks);
    const greedyDisplayWords = shiftAndClampWords(
      rawGreedyWords,
      durationSec,
      !hasLyrics,
    );

    let preAligned: AlignmentResult | undefined;

    // 3. When lyrics are known, run batched 100%-GPU TDT Forced Alignment anchored by greedy words
    if (hasLyrics) {
      send({
        type: "progress",
        id: req.id,
        phase: "transcribe",
        fraction: 0.72,
        message: formatAsrAligningProgress(0, req.locale),
      });

      const rough = alignLyricsToAsr(
        plainLyrics,
        rawGreedyWords.map((w, i) => ({ id: i, ...w })),
        durationSec,
        pcm,
      );

      if (rough.lines.length > 0 && rough.words.length > 0) {
        const W = rough.words.length;
        const spanReqs: AlignSpanRequest[] = [];
        let wCursor = 0;
        let spanStartW = 0;
        for (let li = 0; li < rough.lines.length; li++) {
          wCursor += rough.lines[li].words.length;
          const isLast = li === rough.lines.length - 1;
          if (wCursor - spanStartW >= 32 || isLast) {
            const tLoSec =
              spanStartW === 0
                ? 0
                : Math.max(0, rough.words[spanStartW].start - 2.5);
            const tHiSec =
              wCursor === W
                ? durationSec
                : Math.min(durationSec, rough.words[wCursor - 1].end + 2.5);
            const slice = rough.words.slice(spanStartW, wCursor);
            spanReqs.push({
              tStart: Math.max(0, Math.floor(tLoSec * 25)),
              tEnd: Math.min(totalT, Math.ceil(tHiSec * 25)),
              words: slice.map((w) => w.text),
              wordRoughTimes: slice.map((w) => ({
                start: w.start,
                end: w.end,
              })),
            });
            spanStartW = wCursor;
          }
        }

        const alignedSpans = await tdt.forceAlignSpans(
          gpu,
          epAll,
          spanReqs,
          langIdx,
          {
            skipPenalty: -12.0,
            onProgress: (f) => {
              send({
                type: "progress",
                id: req.id,
                phase: "transcribe",
                fraction: 0.72 + f * 0.26,
                message: formatAsrAligningProgress(
                  Math.round(f * 100),
                  req.locale,
                ),
              });
            },
          },
        );

        // Flatten spans, enforce global monotonicity, and preserve exact user line/join structure
        const flatWords: TimedWord[] = [];
        let matchedWords = 0;
        let idx = 0;
        for (const sp of alignedSpans) {
          for (const fw of sp) {
            const orig = rough.words[idx];
            const prev =
              flatWords.length > 0 ? flatWords[flatWords.length - 1] : null;
            const start = Math.min(
              Math.max(0, durationSec - 0.01),
              Math.max(fw.start, (prev ? prev.start : -0.01) + 0.01),
            );
            if (prev && prev.end > start) prev.end = start;
            const end = Math.min(durationSec, Math.max(start + 0.02, fw.end));
            flatWords.push({
              id: idx,
              text: orig.text,
              start,
              end,
              ...(orig.join ? { join: true } : {}),
            });
            if (fw.matched) matchedWords++;
            idx++;
          }
        }

        const alignedLines: LyricLine[] = [];
        let cursor = 0;
        for (let li = 0; li < rough.lines.length; li++) {
          const cnt = rough.lines[li].words.length;
          const lineWords = flatWords.slice(cursor, cursor + cnt);
          cursor += cnt;
          if (lineWords.length === 0) continue;
          alignedLines.push({
            id: li,
            start: lineWords[0].start,
            end: lineWords[lineWords.length - 1].end,
            words: lineWords,
          });
        }

        preAligned = {
          words: flatWords,
          lines: alignedLines,
          matchedWords,
          totalWords: flatWords.length,
          matchRate: flatWords.length > 0 ? matchedWords / flatWords.length : 0,
        };
      }
    }

    const elapsedSec = (performance.now() - t0) / 1000;
    send({
      type: "done",
      id: req.id,
      words: greedyDisplayWords,
      ...(preAligned ? { preAligned } : {}),
      detectedLang: langCode,
      rtf: durationSec > 0 ? elapsedSec / durationSec : 0,
    });
  } finally {
    gpu.clearEncoderProjCache();
  }
}

self.addEventListener("message", (ev: MessageEvent<TinyAsrWorkerRequest>) => {
  const msg = ev.data;
  if (!msg || msg.type !== "transcribe") return;
  handleTranscribe(msg).catch((err) => {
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
