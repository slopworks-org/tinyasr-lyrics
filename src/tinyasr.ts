import { alignLyricsToAsr, type AlignmentResult } from "./align";
import {
  formatAsrDownloading,
  formatAsrPass1Progress,
  formatAsrPass1Start,
  formatAsrPass2Progress,
  formatAsrProgress,
  formatAsrStart,
  formatFetchError,
  getLocale,
  t,
} from "./i18n";
import { buildLyricLines, type RawTinyAsrWord } from "./lyrics";
import { displayLangName, resolveAssetUrl } from "./models-meta";
import type {
  TinyAsrWorkerRequest,
  TinyAsrWorkerResponse,
} from "./tinyasr-worker";
import type { AsrResult } from "./types";
import { pickLangFromLyrics, restoreTZF3 } from "./tzf-unpack";

const WASM_BASE = resolveAssetUrl("tinyasr/");
const ASR_PACK_URL = resolveAssetUrl("models/tinyasr_en_ru_uk.pack.gz");
const ASR_PACK_MB = 20.29;
const VAD_URL = resolveAssetUrl("models/always_vad.onnx.gz");
const CACHE_NAME = "tinyasr-ultra-v2";

const SECTION_HEADER_RE = /^\s*[[(][^\]()]{1,40}[\])]\s*$/;
const LRC_TAG_RE =
  /\[(?:\d{1,2}:\d{2}(?:[.:]\d{1,3})?|[a-z]{2}:[^\]]*)\]|<\d{1,2}:\d{2}(?:[.:]\d{1,3})?>/gi;

interface SimpleWord {
  text: string;
  start: number;
  end: number;
}

// Single-thread file-only TinyASR worker with lazy stock/blind model switching (~15 ms, 0 extra RAM)
const ASR_WORKER_SRC = `
let x = null;
let MEM = null;
let M = 0;
let M_MODE = "";
let RAW_MODEL = null;
let RAW_VAD = null;

const mem = () => new Uint8Array(MEM.buffer);
function str(p) {
  if (!p) return null;
  const m = mem();
  let e = p;
  while (m[e]) e++;
  return new TextDecoder().decode(m.slice(p, e));
}
function put(b) { const p = x.tinyasr_alloc(b.length); mem().set(b, p); return [p, b.length]; }
function cstr(s) { return put(new TextEncoder().encode(s + "\\0")); }
function free([p, n]) { x.tinyasr_dealloc(p, n); }
function withPcm(a, f) {
  const p = x.tinyasr_alloc(a.length * 4);
  new Float32Array(MEM.buffer, p, a.length).set(a);
  try { return f(p); } finally { x.tinyasr_dealloc(p, a.length * 4); }
}

function patchBlindCopy(src) {
  const out = src.slice();
  if (out.length !== 25536473) return out;
  const b = new Float32Array(out.buffer, out.byteOffset + 24648920, 3104);
  const h = new Uint16Array(out.buffer, out.byteOffset + 25456008, 24832);
  if (b[0] !== 0.0157623291015625) return out;
  b[0] -= 1;
  for (let i = 0; i < b.length; i++) b[i] *= 0.8;
  for (let i = 0; i < h.length; i++) {
    const m = 1024 + (h[i] & 1023);
    let e = h[i] >> 10;
    const n = m < 1280 ? (e--, m * 1.6) : m * 0.8;
    h[i] = e * 1024 + Math.round(n) - 1024;
  }
  return out;
}

function ensureMode(mode) {
  const want = mode === "blind" ? "blind" : "stock";
  if (M && M_MODE === want) return;
  if (M && x.tinyasr_free) {
    x.tinyasr_free(M);
    M = 0;
  }
  const bytes = want === "blind" ? patchBlindCopy(RAW_MODEL) : RAW_MODEL;
  const a = put(bytes);
  const v = put(RAW_VAD);
  const err = x.tinyasr_alloc(256);
  M = x.tinyasr_load(a[0], a[1], v[0], v[1], err, 256);
  free(a); free(v);
  const e = str(err);
  x.tinyasr_dealloc(err, 256);
  if (!M) throw new Error(e || "Failed to load TinyASR model");
  M_MODE = want;
}

onmessage = ev => {
  const m = ev.data;
  try {
    if (m.type === "init") {
      const now = () => performance.now() / 1000;
      x = new WebAssembly.Instance(new WebAssembly.Module(m.wasm), { env: { now } }).exports;
      MEM = x.memory;
      RAW_MODEL = new Uint8Array(m.model);
      RAW_VAD = new Uint8Array(m.vad);
      postMessage({ type: "ready" });
    } else if (m.type === "file") {
      ensureMode(m.mode || "stock");
      const t = performance.now();
      const totalSec = m.x.length / 16000;
      const l = cstr(m.lang || "ru");
      const err = x.tinyasr_alloc(512);
      mem()[err] = 0;
      const beam = m.beam || 1;
      const f = x.tinyasr_file_new(M, l[0], beam, err, 512);
      const e = str(err);
      free(l); x.tinyasr_dealloc(err, 512);
      if (!f) throw new Error(e || "Failed to start TinyASR");

      if (m.context && x.tinyasr_file_set_context) {
        const c = cstr(m.context);
        x.tinyasr_file_set_context(f, c[0], 0, 0, m.contextScore || 2.0);
        free(c);
      }

      const all = [];
      const drain = () => {
        for (let r; (r = x.tinyasr_file_next(f));) {
          const words = JSON.parse(str(r));
          all.push(...words);
          if (m.stream) {
            postMessage({ type: "words", id: m.id, words });
            postMessage({
              type: "progress",
              id: m.id,
              done: totalSec > 0 ? Math.min(1, x.tinyasr_file_position(f) / totalSec) : 1,
            });
          }
        }
      };
      for (let off = 0; off < m.x.length; off += 80000) {
        const ch = m.x.subarray(off, Math.min(off + 80000, m.x.length));
        withPcm(ch, p => x.tinyasr_file_push(f, p, ch.length));
        drain();
      }
      x.tinyasr_file_finish(f);
      drain();
      const lang = str(x.tinyasr_file_lang(f)) || m.lang;
      x.tinyasr_file_free(f);
      postMessage({
        type: "filedone",
        id: m.id,
        words: all,
        rtf: totalSec > 0 ? (performance.now() - t) / 1000 / totalSec : 0,
        lang,
      });
    }
  } catch (err) {
    postMessage({ type: "error", id: m && m.id, text: String(err && err.stack || err) });
  }
};
`;

async function gunzipIfNeeded(buf: ArrayBuffer): Promise<ArrayBuffer> {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b.length < 2 || b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(
    new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
}

async function fetchCachedBinary(
  url: string,
  onProgress?: (loaded: number, total: number) => void,
  expectedMb?: number,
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
  if (!res.ok) throw new Error(formatFetchError(url, res.status));
  const total =
    Number(res.headers.get("content-length")) ||
    (expectedMb ? expectedMb * 1e6 : 0);

  if (!res.body || !onProgress) {
    const buf = await res.arrayBuffer();
    if (cache) await cache.put(url, new Response(buf.slice(0))).catch(() => {});
    return buf;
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
  const buf = await new Blob(chunks as BlobPart[]).arrayBuffer();
  if (cache) await cache.put(url, new Response(buf.slice(0))).catch(() => {});
  return buf;
}

async function pickWasm(): Promise<ArrayBuffer> {
  try {
    const relaxed = await fetchCachedBinary(
      `${WASM_BASE}tinyasr-relaxed.oz.wasm`,
    );
    if (WebAssembly.validate(relaxed)) return relaxed;
  } catch {
    // fallback to standard SIMD build
  }
  return fetchCachedBinary(`${WASM_BASE}tinyasr.oz.wasm`);
}

function createWorker(): Worker {
  const url = URL.createObjectURL(
    new Blob([ASR_WORKER_SRC], { type: "text/javascript" }),
  );
  const w = new Worker(url);
  const release = () => URL.revokeObjectURL(url);
  w.addEventListener("message", release, { once: true });
  w.addEventListener("error", release, { once: true });
  return w;
}

// --- Zero-byte timestamp & multi-pass fusion helpers (Astra) ---

function normWord(w: string): string {
  return w
    .toLowerCase()
    .replace(/ё/g, "е")
    .replace(/[^\p{L}\p{N}]+/gu, "");
}

function editDist(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    for (let j = 1; j <= n; j++) {
      const c = a[i - 1] === b[j - 1] ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + c);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function normDist(a: string, b: string): number {
  return editDist(a, b) / Math.max(1, a.length, b.length);
}

function medianNum(arr: number[]): number {
  const s = [...arr].toSorted((a, b) => a - b);
  return (s[s.length >> 1] + s[(s.length - 1) >> 1]) / 2;
}

function shiftToWordCenters(words: SimpleWord[]): SimpleWord[] {
  return words.map((w) => {
    const d = Math.min(0.1, (w.end - w.start) / 2);
    return { text: w.text, start: w.start + d, end: w.end + d };
  });
}

function clampMonotonicWords(
  words: SimpleWord[],
  duration: number,
): SimpleWord[] {
  const out: SimpleWord[] = [];
  for (const w of words) {
    const prev = out.length > 0 ? out[out.length - 1] : null;
    const start = Math.min(
      Math.max(0, duration - 0.01),
      Math.max(w.start, (prev ? prev.start : -0.01) + 0.01),
    );
    if (prev) prev.end = Math.min(start, prev.end);
    out.push({
      text: w.text,
      start,
      end: Math.min(duration, Math.max(start + 0.01, w.end)),
    });
  }
  return out;
}

function mergeSlotPass(
  slots: (SimpleWord | null)[][],
  pass: SimpleWord[],
): (SimpleWord | null)[][] {
  const n = slots.length;
  const m = pass.length;
  const F = Array.from({ length: n + 1 }, () => new Float64Array(m + 1));
  const T = Array.from({ length: n + 1 }, () => new Int8Array(m + 1));
  for (let i = 1; i <= n; i++) {
    F[i][0] = i;
    T[i][0] = 1;
  }
  for (let j = 1; j <= m; j++) {
    F[0][j] = j;
    T[0][j] = 2;
  }
  for (let i = 1; i <= n; i++) {
    const a = slots[i - 1].filter((w): w is SimpleWord => w !== null);
    const start = medianNum(a.map((w) => w.start));
    const keys = a.map((w) => normWord(w.text));
    for (let j = 1; j <= m; j++) {
      const b = pass[j - 1];
      const dt = Math.abs(start - b.start);
      let minD = 1;
      const bk = normWord(b.text);
      for (const k of keys) {
        const d = normDist(k, bk);
        if (d < minD) minD = d;
      }
      const d = dt > 3 ? 4 : minD * 1.25 + dt * 0.4;
      const diag = F[i - 1][j - 1] + d;
      const del = F[i - 1][j] + 1;
      const ins = F[i][j - 1] + 1;
      const best = Math.min(diag, del, ins);
      F[i][j] = best;
      T[i][j] = best === diag ? 0 : best === del ? 1 : 2;
    }
  }
  const out: (SimpleWord | null)[][] = [];
  let i = n;
  let j = m;
  while (i > 0 || j > 0) {
    const op = T[i][j];
    if (op === 2) {
      j--;
    } else {
      out.push([...slots[--i], op === 1 ? null : pass[--j]]);
    }
  }
  return out.toReversed();
}

function findLastLineIdxBefore(
  lines: { start: number }[],
  timeSec: number,
): number {
  for (let i = lines.length - 1; i >= 0; i--) {
    if (lines[i].start <= timeSec) return i;
  }
  return -1;
}

function extractPlainLyricsLines(rawLyrics: string): string[] {
  const out: string[] = [];
  for (const rawLine of rawLyrics.replace(/\r\n?/g, "\n").split("\n")) {
    const stripped = rawLine.replace(LRC_TAG_RE, " ").trim();
    if (!stripped || SECTION_HEADER_RE.test(stripped)) continue;
    out.push(stripped);
  }
  return out;
}

function rawToSimpleWords(raw: RawTinyAsrWord[]): SimpleWord[] {
  const out: SimpleWord[] = [];
  for (const w of raw) {
    const text = (w.text ?? "").trim();
    if (!text) continue;
    const start = w.start ?? 0;
    out.push({ text, start, end: w.end ?? start });
  }
  return out;
}

function simpleToRawWords(words: SimpleWord[]): RawTinyAsrWord[] {
  return words.map((w) => ({ text: w.text, start: w.start, end: w.end }));
}

export async function renderTo16kMono(
  input: { file: File } | { pcm: Float32Array[]; sampleRate: number },
  opts: { hp: number; lp?: number; preemph?: number } = {
    hp: 120,
    preemph: 0.25,
  },
): Promise<{ pcm: Float32Array; durationSec: number }> {
  let decoded: AudioBuffer;
  if ("file" in input) {
    const arr = await input.file.arrayBuffer();
    const ctx = new AudioContext();
    try {
      decoded = await ctx.decodeAudioData(arr);
    } finally {
      await ctx.close();
    }
  } else {
    const nCh = input.pcm.length;
    const len = input.pcm[0].length;
    decoded = new AudioBuffer({
      numberOfChannels: nCh,
      length: len,
      sampleRate: input.sampleRate,
    });
    for (let c = 0; c < nCh; c++) {
      decoded.copyToChannel(new Float32Array(input.pcm[c]), c);
    }
  }

  const targetLen = Math.max(1, Math.ceil(decoded.duration * 16000));
  const off = new OfflineAudioContext(1, targetLen, 16000);
  const src = off.createBufferSource();
  src.buffer = decoded;

  // High-pass removes sub-bass rumble; preserving 5.5–8 kHz keeps Russian sibilants crisp
  const hp = off.createBiquadFilter();
  hp.type = "highpass";
  hp.frequency.value = opts.hp;
  hp.Q.value = Math.SQRT1_2;

  let tail: AudioNode = hp;
  src.connect(hp);

  if (opts.lp && opts.lp > 0) {
    const lp = off.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = opts.lp;
    lp.Q.value = Math.SQRT1_2;
    tail.connect(lp);
    tail = lp;
  }

  tail.connect(off.destination);
  src.start();
  const rendered = await off.startRendering();
  const pcm = rendered.getChannelData(0).slice();

  // Mild first-order pre-emphasis lifts vocal consonants without adding model bytes
  if (opts.preemph && opts.preemph > 0) {
    const alpha = opts.preemph;
    let prev = 0;
    for (let i = 0; i < pcm.length; i++) {
      const cur = pcm[i];
      pcm[i] = cur - alpha * prev;
      prev = cur;
    }
  }

  return {
    pcm,
    durationSec: decoded.duration,
  };
}

class TinyAsrEngine {
  private worker: Worker | null = null;
  private initPromise: Promise<void> | null = null;
  private webgpuWorker: Worker | null = null;
  private webgpuUnavailable = false;
  private reqSeq = 1;

  private getOrCreateWebGpuWorker(): Worker | null {
    if (
      this.webgpuUnavailable ||
      typeof Worker === "undefined" ||
      typeof navigator === "undefined" ||
      !("gpu" in navigator)
    ) {
      return null;
    }
    if (this.webgpuWorker) return this.webgpuWorker;
    try {
      const workerFile =
        typeof TINYASR_WORKER_FILE === "string"
          ? TINYASR_WORKER_FILE
          : "tinyasr-worker.js";
      this.webgpuWorker = new Worker(resolveAssetUrl(workerFile), {
        type: "module",
      });
      return this.webgpuWorker;
    } catch {
      this.webgpuUnavailable = true;
      return null;
    }
  }

  private terminateWebGpuWorker(): void {
    if (this.webgpuWorker) {
      this.webgpuWorker.terminate();
      this.webgpuWorker = null;
    }
  }

  private runWebGpuWorker(
    pcm: Float32Array,
    durationSec: number,
    langCode: "en" | "ru" | "uk",
    plainLyrics: string,
    onProgress: (
      phase: "boot" | "lid" | "model" | "transcribe",
      fraction: number,
      message: string,
    ) => void,
  ): Promise<{
    words: SimpleWord[];
    preAligned?: AlignmentResult;
    detectedLang: string;
    rtf: number;
  }> {
    const worker = this.getOrCreateWebGpuWorker();
    if (!worker) {
      return Promise.reject(new Error("WebGPU TinyASR worker unavailable"));
    }
    const id = this.reqSeq++;
    const locale = getLocale();
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
      };
      const onMessage = (ev: MessageEvent<TinyAsrWorkerResponse>) => {
        const m = ev.data;
        if (!m || m.id !== id) return;
        if (m.type === "progress") {
          onProgress(m.phase, m.fraction, m.message);
        } else if (m.type === "done") {
          cleanup();
          resolve({
            words: m.words,
            ...(m.preAligned ? { preAligned: m.preAligned } : {}),
            detectedLang: m.detectedLang,
            rtf: m.rtf,
          });
        } else if (m.type === "error") {
          cleanup();
          if (m.webgpuUnavailable) {
            this.webgpuUnavailable = true;
            this.terminateWebGpuWorker();
          }
          reject(new Error(m.message));
        }
      };
      const onError = (ev: ErrorEvent) => {
        cleanup();
        this.webgpuUnavailable = true;
        this.terminateWebGpuWorker();
        reject(new Error(ev.message || "TinyASR WebGPU worker error"));
      };
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);
      const copy = pcm.slice();
      const req: TinyAsrWorkerRequest = {
        type: "transcribe",
        id,
        locale,
        packUrl: ASR_PACK_URL,
        expectedMb: ASR_PACK_MB,
        pcm: copy,
        durationSec,
        langCode,
        ...(plainLyrics.length >= 12 ? { plainLyrics } : {}),
      };
      worker.postMessage(req, [copy.buffer]);
    });
  }

  async ensureBooted(
    onProgress?: (
      phase: "boot" | "model",
      fraction: number,
      msg: string,
    ) => void,
  ): Promise<void> {
    if (this.initPromise) return this.initPromise;
    this.initPromise = (async () => {
      onProgress?.("boot", 0.2, t("asrLoadingWasm"));
      const [wasm, vadGz, packGz] = await Promise.all([
        pickWasm(),
        fetchCachedBinary(VAD_URL),
        fetchCachedBinary(
          ASR_PACK_URL,
          (loaded, total) => {
            const frac = total > 0 ? Math.min(1, loaded / total) : 0;
            onProgress?.(
              "model",
              frac * 0.85,
              formatAsrDownloading(loaded / 1e6, Math.max(total, loaded) / 1e6),
            );
          },
          ASR_PACK_MB,
        ),
      ]);

      onProgress?.("model", 0.9, t("asrUnpackingModel"));
      const [vadBuf, packBuf] = await Promise.all([
        gunzipIfNeeded(vadGz),
        gunzipIfNeeded(packGz),
      ]);
      const tzfBytes = restoreTZF3(new Uint8Array(packBuf));
      const modelBuf = tzfBytes.buffer as ArrayBuffer;

      const worker = createWorker();
      await new Promise<void>((resolve, reject) => {
        const onMsg = (ev: MessageEvent) => {
          const m = ev.data;
          if (m.type === "ready") {
            worker.removeEventListener("message", onMsg);
            resolve();
          } else if (m.type === "error") {
            worker.removeEventListener("message", onMsg);
            reject(new Error(m.text));
          }
        };
        worker.addEventListener("message", onMsg);
        worker.postMessage(
          { type: "init", wasm, vad: vadBuf, model: modelBuf },
          [wasm, vadBuf, modelBuf],
        );
      });
      this.worker = worker;
    })();

    try {
      await this.initPromise;
    } catch (err) {
      this.initPromise = null;
      throw err;
    }
  }

  private decodePcm(
    pcm: Float32Array,
    opts: {
      lang: string;
      mode: "stock" | "blind";
      beam: number;
      context?: string;
      contextScore?: number;
      stream?: boolean;
      onPartialWords?: ((rawWords: RawTinyAsrWord[]) => void) | undefined;
      onProgress?: ((done: number) => void) | undefined;
    },
  ): Promise<{ rawWords: RawTinyAsrWord[]; rtf: number; lang: string }> {
    const id = this.reqSeq++;
    const worker = this.worker!;
    const acc: RawTinyAsrWord[] = [];
    return new Promise((resolve, reject) => {
      const onMsg = (ev: MessageEvent) => {
        const m = ev.data;
        if (m.id !== id) return;
        if (m.type === "words" && Array.isArray(m.words)) {
          acc.push(...m.words);
          opts.onPartialWords?.([...acc]);
        } else if (m.type === "progress") {
          opts.onProgress?.(m.done || 0);
        } else if (m.type === "filedone") {
          worker.removeEventListener("message", onMsg);
          resolve({
            rawWords: Array.isArray(m.words) ? m.words : acc,
            rtf: m.rtf || 0,
            lang: m.lang || opts.lang,
          });
        } else if (m.type === "error") {
          worker.removeEventListener("message", onMsg);
          reject(new Error(m.text));
        }
      };
      worker.addEventListener("message", onMsg);
      const copy = pcm.slice();
      worker.postMessage(
        {
          type: "file",
          id,
          lang: opts.lang,
          mode: opts.mode,
          beam: opts.beam,
          context: opts.context || "",
          contextScore: opts.contextScore ?? 2.0,
          stream: Boolean(opts.stream),
          x: copy,
        },
        [copy.buffer],
      );
    });
  }

  async transcribeVocals(
    input: { file: File } | { pcm: Float32Array[]; sampleRate: number },
    languageChoice: string,
    callbacks: {
      customLyrics?: string;
      bandPassOnly?: boolean;
      onProgress: (
        phase: "boot" | "lid" | "model" | "transcribe",
        fraction: number,
        message: string,
      ) => void;
      onPartialWords?: (rawWords: RawTinyAsrWord[]) => void;
    },
  ): Promise<AsrResult> {
    const t0 = performance.now();
    const rawCustomLyrics = (callbacks.customLyrics ?? "").trim();
    const plainLines = rawCustomLyrics
      ? extractPlainLyricsLines(rawCustomLyrics)
      : [];
    const plainLyricsText = plainLines.join("\n");
    const globalContext = plainLines.join(" ").trim();
    const useContext = globalContext.length >= 12;

    callbacks.onProgress("boot", 0.35, t("asrPreparingAudio"));
    // Full 120–8000 Hz + pre-emphasis 0.25 on separated vocals or lyrics-guided fallback;
    // narrow 180–4500 Hz band-pass on blind no-WebGPU fallback.
    const filterOpts =
      callbacks.bandPassOnly && !useContext
        ? { hp: 180, lp: 4500 }
        : { hp: 120, preemph: 0.25 };
    const { pcm, durationSec } = await renderTo16kMono(input, filterOpts);

    const locale = getLocale();
    let langCode: "ru" | "en" | "uk" = locale === "ru" ? "ru" : "en";
    if (languageChoice === "auto") {
      const fromText = rawCustomLyrics
        ? pickLangFromLyrics(rawCustomLyrics)
        : null;
      langCode = fromText || (locale === "ru" ? "ru" : "en");
    } else if (
      languageChoice === "en" ||
      languageChoice === "uk" ||
      languageChoice === "ru"
    ) {
      langCode = languageChoice;
    }

    // Fast path: 100%-WebGPU Zipformer2 + GPU Greedy TDT + Batched GPU Forced Alignment
    // (skips downloading ~560 KB WASM and VAD binaries completely)
    if (
      !callbacks.bandPassOnly &&
      !this.webgpuUnavailable &&
      typeof navigator !== "undefined" &&
      "gpu" in navigator
    ) {
      try {
        const gpuRes = await this.runWebGpuWorker(
          pcm,
          durationSec,
          langCode,
          useContext ? plainLyricsText : "",
          callbacks.onProgress,
        );
        const { words, lines } = buildLyricLines(
          simpleToRawWords(gpuRes.words),
          durationSec,
        );
        return {
          words,
          lines,
          detectedLang: gpuRes.detectedLang,
          modelFile: "tinyasr_en_ru_uk.pack.gz",
          rtf: gpuRes.rtf,
          elapsedSec: (performance.now() - t0) / 1000,
          threads: 1,
          backend: "webgpu",
          vocalPcm16k: pcm,
          ...(gpuRes.preAligned
            ? {
                preAligned: {
                  sourceText: rawCustomLyrics,
                  result: gpuRes.preAligned,
                },
              }
            : {}),
        };
      } catch (err) {
        console.warn(
          "WebGPU TinyASR failed, falling back to WASM:",
          err instanceof Error ? err.message : err,
        );
        this.webgpuUnavailable = true;
        this.terminateWebGpuWorker();
      }
    }

    // Lazy WASM fallback (devices without WebGPU or if WebGPU init/dispatch fails)
    await this.ensureBooted((phase, frac, msg) =>
      callbacks.onProgress(phase, frac, msg),
    );

    let finalRawWords: RawTinyAsrWord[];
    let detectedLang: string = langCode;
    let totalRtf = 0;

    if (useContext) {
      // Pass 1: global context (beam=4, score=2) on stock weights
      callbacks.onProgress(
        "transcribe",
        0,
        formatAsrPass1Start(displayLangName(langCode)),
      );
      const p1 = await this.decodePcm(pcm, {
        lang: langCode,
        mode: "stock",
        beam: 4,
        context: globalContext,
        contextScore: 2.0,
        stream: true,
        onPartialWords: callbacks.onPartialWords,
        onProgress: (done) => {
          callbacks.onProgress(
            "transcribe",
            done * 0.45,
            formatAsrPass1Progress(Math.round(done * 100)),
          );
        },
      });
      detectedLang = p1.lang;
      totalRtf = p1.rtf;

      const pass1Simple = rawToSimpleWords(p1.rawWords);
      const rough = alignLyricsToAsr(
        plainLines.join("\n"),
        pass1Simple.map((w, i) => ({ id: i, ...w })),
        durationSec,
        pcm,
      );

      if (rough.lines.length > 0 && rough.words.length > 0) {
        // Pass 2: 16s local context windows (+/-2s guard, beam=4, score=3)
        const winSec = 16;
        const totalWindows = Math.max(1, Math.ceil(durationSec / winSec));
        const pass2Simple: SimpleWord[] = [];
        let winIdx = 0;

        for (let a = 0; a < durationSec; a += winSec) {
          const b = Math.min(durationSec, a + winSec);
          const l = Math.max(0, a - 2);
          const r = Math.min(durationSec, b + 2);
          const i = findLastLineIdxBefore(rough.lines, l);
          const j = findLastLineIdxBefore(rough.lines, r);
          const localCtx = rough.lines
            .slice(Math.max(0, i - 1), j + 2)
            .map((line) => line.words.map((w) => w.text).join(" "))
            .join(" ");

          callbacks.onProgress(
            "transcribe",
            0.45 + (winIdx / totalWindows) * 0.5,
            formatAsrPass2Progress(winIdx + 1, totalWindows),
          );

          const slice = pcm.subarray(
            Math.round(l * 16000),
            Math.round(r * 16000),
          );
          const res = await this.decodePcm(slice, {
            lang: langCode,
            mode: "stock",
            beam: 4,
            context: localCtx || globalContext,
            contextScore: 3.0,
          });
          totalRtf += res.rtf * ((r - l) / Math.max(1, durationSec));

          for (const w of rawToSimpleWords(res.rawWords)) {
            const start = w.start + l;
            if (start >= a && (b === durationSec || start < b)) {
              pass2Simple.push({ text: w.text, start, end: w.end + l });
            }
          }
          winIdx++;
        }

        // Select best candidate per slot between Pass 1 & Pass 2 and center/clamp timestamps
        let slots: (SimpleWord | null)[][] = rough.words.map((w) => [
          { text: w.text, start: w.start, end: w.end },
        ]);
        slots = mergeSlotPass(mergeSlotPass(slots, pass1Simple), pass2Simple);
        const fused: SimpleWord[] = [];
        for (const [target, x, y] of slots) {
          if (!target || (!x && !y)) continue;
          const tk = normWord(target.text);
          const win =
            !y ||
            (x &&
              normDist(normWord(x.text), tk) <= normDist(normWord(y.text), tk))
              ? x
              : y;
          if (!win) continue;
          const start = x && y ? (x.start + y.start) / 2 : win.start;
          const end = x && y ? (x.end + y.end) / 2 : win.end;
          fused.push({ text: win.text, start, end });
        }

        finalRawWords = simpleToRawWords(
          clampMonotonicWords(shiftToWordCenters(fused), durationSec),
        );
      } else {
        finalRawWords = p1.rawWords;
      }
    } else if (!callbacks.bandPassOnly) {
      // Blind mode on separated vocals: calibrated joiner (blank -1, scale *0.8) + beam=4
      callbacks.onProgress(
        "transcribe",
        0,
        formatAsrStart(displayLangName(langCode)),
      );
      const res = await this.decodePcm(pcm, {
        lang: langCode,
        mode: "blind",
        beam: 4,
        stream: true,
        onPartialWords: callbacks.onPartialWords,
        onProgress: (done) => {
          callbacks.onProgress(
            "transcribe",
            done,
            formatAsrProgress(Math.round(done * 100)),
          );
        },
      });
      detectedLang = res.lang;
      totalRtf = res.rtf;
      finalRawWords = simpleToRawWords(
        clampMonotonicWords(
          shiftToWordCenters(rawToSimpleWords(res.rawWords)),
          durationSec,
        ),
      );
    } else {
      // Band-pass fallback (devices without WebGPU): conservative greedy stock decoding
      callbacks.onProgress(
        "transcribe",
        0,
        formatAsrStart(displayLangName(langCode)),
      );
      const res = await this.decodePcm(pcm, {
        lang: langCode,
        mode: "stock",
        beam: 1,
        stream: true,
        onPartialWords: callbacks.onPartialWords,
        onProgress: (done) => {
          callbacks.onProgress(
            "transcribe",
            done,
            formatAsrProgress(Math.round(done * 100)),
          );
        },
      });
      detectedLang = res.lang;
      totalRtf = res.rtf;
      finalRawWords = res.rawWords;
    }

    const { words, lines } = buildLyricLines(finalRawWords, durationSec);
    return {
      words,
      lines,
      detectedLang,
      modelFile: "tinyasr_en_ru_uk.pack.gz",
      rtf: totalRtf,
      elapsedSec: (performance.now() - t0) / 1000,
      threads: 1,
      backend: "wasm",
      vocalPcm16k: pcm,
    };
  }
}

export const tinyAsrEngine = new TinyAsrEngine();
