import type { AlignmentResult } from "./align";
import type { SeparationPresetId } from "./models-meta";

export interface TimedWord {
  id: number;
  text: string;
  start: number;
  end: number;
  join?: boolean;
}

export interface LyricLine {
  id: number;
  start: number;
  end: number;
  words: TimedWord[];
}

export interface SeparationResult {
  originalFile: File;
  fileName: string;
  modelName: SeparationPresetId;
  durationSec: number;
  elapsedSec: number;
  backend: "webgpu" | "bandpass";
  /** In-memory 44.1 kHz separated vocals (skips WAV encode/decode round-trip) */
  vocalsPcm?: Float32Array[];
  vocalsSampleRate?: number;
}

export interface AsrResult {
  words: TimedWord[];
  lines: LyricLine[];
  detectedLang: string;
  modelFile: string;
  rtf: number;
  elapsedSec: number;
  threads: number;
  backend?: "webgpu" | "wasm";
  vocalPcm16k?: Float32Array;
  preAligned?: {
    sourceText: string;
    result: AlignmentResult;
  };
}
