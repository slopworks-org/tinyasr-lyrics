import type { LyricLine, TimedWord } from "./types";

export interface RawTinyAsrWord {
  text: string;
  start: number;
  end?: number;
  join?: boolean;
}

const SENTENCE_END_RE = /[.!?…。「」？！]$/;
const CLAUSE_END_RE = /[,;:—–]$/;

/**
 * Normalize raw TinyASR words (filling missing `end` timestamps cleanly) and
 * group them into karaoke-friendly lines based on line breaks, punctuation,
 * musical pauses, and readable line length.
 */
export function buildLyricLines(
  rawWords: RawTinyAsrWord[],
  trackDurationSec = 0,
): { words: TimedWord[]; lines: LyricLine[] } {
  const flat: TimedWord[] = [];
  const forcedBreakAfter = new Set<number>();

  let nextId = 0;
  for (const rw of rawWords) {
    if (!rw || typeof rw.text !== "string") continue;
    if (rw.text === "\n" || rw.text === "\n\n") {
      if (flat.length > 0) forcedBreakAfter.add(flat[flat.length - 1].id);
      continue;
    }
    const text = rw.text.trim();
    if (!text) continue;

    const start = Math.max(0, Number.isFinite(rw.start) ? rw.start : 0);
    const rawEnd =
      typeof rw.end === "number" && Number.isFinite(rw.end) ? rw.end : 0;
    flat.push({
      id: nextId++,
      text,
      start,
      end: rawEnd > start ? rawEnd : start,
      join: Boolean(rw.join),
    });
  }

  // Fill or clamp word end times using the next word's start time
  for (let i = 0; i < flat.length; i++) {
    const w = flat[i];
    const next = flat[i + 1];
    if (w.end <= w.start) {
      if (next && next.start > w.start) {
        w.end = Math.min(next.start, w.start + 0.9);
      } else {
        const fallbackEnd = w.start + 0.65;
        w.end =
          trackDurationSec > w.start
            ? Math.min(trackDurationSec, fallbackEnd)
            : fallbackEnd;
      }
    } else if (next && w.end > next.start && next.start > w.start) {
      w.end = next.start;
    }
  }

  const lines: LyricLine[] = [];
  let bucket: TimedWord[] = [];

  const flush = () => {
    if (bucket.length === 0) return;
    lines.push({
      id: lines.length,
      start: bucket[0].start,
      end: bucket[bucket.length - 1].end,
      words: bucket,
    });
    bucket = [];
  };

  for (let i = 0; i < flat.length; i++) {
    const w = flat[i];
    if (bucket.length > 0) {
      const prev = bucket[bucket.length - 1];
      const gap = w.start - prev.end;
      const startGap = w.start - prev.start;

      const shouldBreakBefore =
        forcedBreakAfter.has(prev.id) ||
        gap >= 0.85 ||
        startGap >= 2.2 ||
        (bucket.length >= 4 && gap >= 0.5) ||
        (bucket.length >= 6 && CLAUSE_END_RE.test(prev.text)) ||
        bucket.length >= 9;

      if (shouldBreakBefore) {
        flush();
      }
    }

    bucket.push(w);

    if (SENTENCE_END_RE.test(w.text) && bucket.length >= 2) {
      flush();
    }
  }
  flush();

  return { words: flat, lines };
}

export function formatClock(sec: number): string {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(s / 60);
  const rem = Math.floor(s % 60);
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

export function formatLrcTime(sec: number): string {
  const totalCs = Math.round(Math.max(0, Number.isFinite(sec) ? sec : 0) * 100);
  const mins = Math.floor(totalCs / 6000);
  const secs = Math.floor((totalCs % 6000) / 100);
  const cs = totalCs % 100;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

function formatSrtTime(sec: number): string {
  const totalMs = Math.round(
    Math.max(0, Number.isFinite(sec) ? sec : 0) * 1000,
  );
  const hours = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

function joinLineWords(words: TimedWord[]): string {
  return words
    .map((w, idx) => (idx > 0 && !w.join ? " " : "") + w.text)
    .join("");
}

export function exportLrc(
  lines: LyricLine[],
  options: { enhanced?: boolean; title?: string; offsetSec?: number } = {},
): string {
  const offset = options.offsetSec ?? 0;
  const out: string[] = [];
  if (options.title) {
    out.push(`[ti:${options.title}]`);
  }
  out.push("[by:TinyASR + web-audio-separation]");
  out.push("");

  for (const line of lines) {
    const lineStart = Math.max(0, line.start + offset);
    if (options.enhanced) {
      const chunks = line.words
        .map((w, idx) => {
          const wt = Math.max(0, w.start + offset);
          const sep = idx > 0 && !w.join ? " " : "";
          return `${sep}<${formatLrcTime(wt)}>${w.text}`;
        })
        .join("");
      out.push(`[${formatLrcTime(lineStart)}]${chunks}`);
    } else {
      out.push(`[${formatLrcTime(lineStart)}]${joinLineWords(line.words)}`);
    }
  }

  return out.join("\n") + "\n";
}

export function exportSrt(lines: LyricLine[], offsetSec = 0): string {
  return (
    lines
      .map((line, i) => {
        const start = Math.max(0, line.start + offsetSec);
        const end = Math.max(start + 0.2, line.end + offsetSec);
        return `${i + 1}\n${formatSrtTime(start)} --> ${formatSrtTime(end)}\n${joinLineWords(line.words)}`;
      })
      .join("\n\n") + "\n"
  );
}
