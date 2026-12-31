import type { LyricLine, TimedWord } from "./types";

export interface AlignmentResult {
  words: TimedWord[];
  lines: LyricLine[];
  matchedWords: number;
  totalWords: number;
  matchRate: number;
}

interface ParsedUserWord {
  text: string;
  lineIndex: number;
  key: string;
  weight: number;
  join?: boolean;
}

const CYR_TO_PHON: Record<string, string> = {
  а: "a",
  б: "b",
  в: "v",
  г: "g",
  д: "d",
  е: "e",
  ё: "e",
  ж: "zh",
  з: "z",
  и: "i",
  й: "i",
  к: "k",
  л: "l",
  м: "m",
  н: "n",
  о: "o",
  п: "p",
  р: "r",
  с: "s",
  т: "t",
  у: "u",
  ф: "f",
  х: "h",
  ц: "ts",
  ч: "ch",
  ш: "sh",
  щ: "sh",
  ъ: "",
  ы: "i",
  ь: "",
  э: "e",
  ю: "yu",
  я: "ya",
  і: "i",
  ї: "i",
  є: "e",
  ґ: "g",
};

/**
 * Produces a script-agnostic phonetic skeleton so Cyrillic transcriptions of
 * English terms ("тайне аср" vs "TinyASR", "веб" vs "web") and minor vocal
 * pronunciation shifts align reliably.
 */
export function phoneticKey(raw: string): string {
  const cleaned = raw
    .toLowerCase()
    .replace(/ё/g, "е")
    .replace(/[^\p{L}\p{N}]+/gu, "");

  if (!cleaned) return "";

  let s = "";
  for (const ch of cleaned) {
    s += CYR_TO_PHON[ch] ?? ch;
  }

  s = s
    .replace(/ph/g, "f")
    .replace(/tion/g, "shn")
    .replace(/sion/g, "zhn")
    .replace(/ck/g, "k")
    .replace(/qu/g, "kv")
    .replace(/w/g, "v")
    .replace(/y/g, "i")
    .replace(/x/g, "ks")
    .replace(/c(?=[ei])/g, "s")
    .replace(/c/g, "k")
    .replace(/j/g, "zh")
    .replace(/q/g, "k")
    .replace(/(.)\1+/g, "$1");

  return s;
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : ins < sub ? ins : sub;
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function relaxPhoneticKey(x: string): string {
  return x
    .replace(/[oa]/g, "a")
    .replace(/[ei]/g, "i")
    .replace(/[dt]/g, "t")
    .replace(/[bp]/g, "p")
    .replace(/[gk]/g, "k")
    .replace(/[zs]/g, "s")
    .replace(/[vf]/g, "f");
}

function keySimilarity(ka: string, kb: string): number {
  if (!ka || !kb) return 0;
  if (ka === kb) return 1;
  const maxLen = Math.max(ka.length, kb.length);
  const d1 = levenshtein(ka, kb);
  const s1 = 1 - d1 / maxLen;

  const ra = relaxPhoneticKey(ka);
  const rb = relaxPhoneticKey(kb);
  const s2 =
    ra === rb ? 0.94 : 1 - levenshtein(ra, rb) / Math.max(ra.length, rb.length);

  return Math.max(s1, s2 * 0.96);
}

const SECTION_HEADER_RE = /^\s*[[(][^\]()]{1,40}[\])]\s*$/;
const LRC_TAG_RE =
  /\[(?:\d{1,2}:\d{2}(?:[.:]\d{1,3})?|[a-z]{2}:[^\]]*)\]|<\d{1,2}:\d{2}(?:[.:]\d{1,3})?>/gi;
const BRACKET_META_RE = /\[[^\]]*\]/g;
const PAREN_RE = /\(([^)]*)\)/g;

/**
 * Strips LRC timestamps, bracketed stage/section directions (`[...]`), and
 * short inline background ad-libs in parentheses (`<= 2` words and `<= 16` chars,
 * e.g. `(Е)`, `(Пау)`, `(Uh-huh)`), while preserving longer sung parentheticals.
 */
export function cleanLyricsLine(rawLine: string): string {
  const noTags = rawLine.replace(LRC_TAG_RE, " ").trim();
  if (!noTags || SECTION_HEADER_RE.test(noTags)) return "";
  return noTags
    .replace(BRACKET_META_RE, " ")
    .replace(PAREN_RE, (full, inner: string) => {
      const trimmed = inner.trim();
      const words = trimmed.split(/\s+/).filter(Boolean);
      return trimmed.length <= 16 && words.length <= 2 ? " " : full;
    })
    .replace(/\s+([,.;:!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function parseUserLyrics(rawText: string): ParsedUserWord[] {
  const rawLines = rawText.replace(/\r\n?/g, "\n").split("\n");
  const words: ParsedUserWord[] = [];
  let lineIndex = 0;

  for (const rawLine of rawLines) {
    const stripped = cleanLyricsLine(rawLine);
    if (!stripped) continue;

    const tokens = stripped.split(/\s+/).filter(Boolean);
    let addedInLine = false;

    for (const tok of tokens) {
      const slugParts = tok.split("-");
      const shouldSplitSlug =
        slugParts.length >= 3 &&
        slugParts.every((p) => p.replace(/[^\p{L}\p{N}]/gu, "").length >= 2);
      const pieces = shouldSplitSlug
        ? slugParts.map((p, i) => (i < slugParts.length - 1 ? `${p}-` : p))
        : [tok];

      for (let pi = 0; pi < pieces.length; pi++) {
        const piece = pieces[pi];
        const key = phoneticKey(piece);
        if (!key && !/[\p{L}\p{N}]/u.test(piece)) {
          if (
            addedInLine &&
            words.length > 0 &&
            words[words.length - 1].lineIndex === lineIndex
          ) {
            words[words.length - 1].text += ` ${piece}`;
          }
          continue;
        }
        words.push({
          text: piece,
          lineIndex,
          key,
          weight: Math.max(1, key.length || piece.length),
          join: pi > 0,
        });
        addedInLine = true;
      }
    }

    if (addedInLine) {
      lineIndex++;
    }
  }

  return words;
}

/**
 * Finds the first clear vocal energy onset inside [startSec, endSec] on a 16 kHz
 * isolated vocal waveform. Used to accurately place standalone vocalizations or
 * lines (e.g. "ААААХ") that TinyASR skipped.
 */
function findVocalOnset(
  pcm16k: Float32Array,
  startSec: number,
  endSec: number,
): number | null {
  const sr = 16000;
  const hop = 320; // 20 ms
  const s0 = Math.max(0, Math.floor((startSec + 0.08) * sr));
  const s1 = Math.min(pcm16k.length, Math.floor((endSec - 0.06) * sr));
  const nf = Math.floor((s1 - s0) / hop);
  if (nf < 4) return null;

  const rms = new Float32Array(nf);
  let maxRms = 0;
  for (let f = 0; f < nf; f++) {
    let sum = 0;
    const base = s0 + f * hop;
    for (let i = 0; i < hop; i++) {
      const v = pcm16k[base + i];
      sum += v * v;
    }
    const r = Math.sqrt(sum / hop);
    rms[f] = r;
    if (r > maxRms) maxRms = r;
  }
  if (maxRms < 0.015) return null;

  const sorted = [...rms].toSorted((a, b) => a - b);
  const floor = sorted[Math.floor(nf * 0.25)];
  const thr = Math.max(floor * 2.4, maxRms * 0.25, 0.015);

  // Require at least 2 consecutive frames above threshold to ignore clicks
  for (let f = 0; f < nf - 1; f++) {
    if (rms[f] >= thr && rms[f + 1] >= thr) {
      return (s0 + f * hop) / sr;
    }
  }
  return null;
}

function estimateWordSec(w: ParsedUserWord): number {
  return Math.max(0.16, Math.min(0.42, 0.1 + w.weight * 0.045));
}

function fillRunSpan(
  userWords: ParsedUserWord[],
  lo: number,
  hi: number,
  spanStart: number,
  spanEnd: number,
  starts: Float64Array,
  ends: Float64Array,
) {
  if (lo >= hi) return;
  const safeEnd = Math.max(spanStart + 0.04 * (hi - lo), spanEnd);
  let weightSum = 0;
  for (let k = lo; k < hi; k++) weightSum += userWords[k].weight;
  let cur = spanStart;
  for (let k = lo; k < hi; k++) {
    const dur = (userWords[k].weight / weightSum) * (safeEnd - spanStart);
    starts[k] = cur;
    ends[k] = cur + dur;
    cur += dur;
  }
}

function alignmentMatchScore(sim: number, ukLen: number): number {
  // 1-letter words ("в", "и", "я") can collide randomly across lines; temper their bonus
  const scale = ukLen <= 1 ? 1.25 : 2.2;
  return sim >= 0.42 ? sim * scale - 0.15 : sim * 1.1 - 0.75;
}

/**
 * Aligns user-provided reference lyrics to TinyASR's recognized timed words.
 * Supports 1:1, 1:2, and 2:1 moves, short-word outlier pruning, line-affinity
 * interpolation, and vocal-energy onset snapping for standalone unmatched lines.
 */
export function alignLyricsToAsr(
  rawUserText: string,
  asrWords: TimedWord[],
  trackDurationSec = 0,
  vocalPcm16k?: Float32Array,
): AlignmentResult {
  const userWords = parseUserLyrics(rawUserText);
  const M = userWords.length;
  const N = asrWords.length;

  if (M === 0) {
    return {
      words: [],
      lines: [],
      matchedWords: 0,
      totalWords: 0,
      matchRate: 0,
    };
  }

  if (N === 0) {
    const dur = trackDurationSec > 0 ? trackDurationSec : M * 0.5;
    const totalW = userWords.reduce((s, w) => s + w.weight, 0);
    let cursor = 0;
    const timed: TimedWord[] = userWords.map((uw, idx) => {
      const span = (uw.weight / totalW) * dur;
      const start = cursor;
      const end = cursor + span;
      cursor = end;
      return {
        id: idx,
        text: uw.text,
        start,
        end,
        ...(uw.join ? { join: true } : {}),
      };
    });
    return {
      words: timed,
      lines: groupByUserLine(timed, userWords),
      matchedWords: 0,
      totalWords: M,
      matchRate: 0,
    };
  }

  const asrKeys = asrWords.map((w) => phoneticKey(w.text));

  const stride = N + 1;
  const dp = new Float32Array((M + 1) * stride);
  const op = new Uint8Array((M + 1) * stride);

  const GAP_USER = -0.32;
  const GAP_ASR = -0.22;

  for (let i = 1; i <= M; i++) {
    dp[i * stride] = i * GAP_USER;
    op[i * stride] = 2;
  }
  for (let j = 1; j <= N; j++) {
    dp[j] = j * GAP_ASR;
    op[j] = 3;
  }

  const matchScore = alignmentMatchScore;

  for (let i = 1; i <= M; i++) {
    const uk = userWords[i - 1].key;
    const row = i * stride;
    const prevRow = (i - 1) * stride;

    for (let j = 1; j <= N; j++) {
      const ak = asrKeys[j - 1];

      const sim11 = keySimilarity(uk, ak);
      let best = dp[prevRow + j - 1] + matchScore(sim11, uk.length);
      let bestOp = 1;

      const skipU = dp[prevRow + j] + GAP_USER;
      if (skipU > best) {
        best = skipU;
        bestOp = 2;
      }

      const skipA = dp[row + j - 1] + GAP_ASR;
      if (skipA > best) {
        best = skipA;
        bestOp = 3;
      }

      if (j >= 2) {
        const mergedAsr = asrKeys[j - 2] + ak;
        const sim12 = keySimilarity(uk, mergedAsr);
        if (sim12 >= 0.55) {
          const cand = dp[prevRow + j - 2] + sim12 * 2.45 - 0.2;
          if (cand > best) {
            best = cand;
            bestOp = 4;
          }
        }
      }

      if (i >= 2) {
        const mergedUser = userWords[i - 2].key + uk;
        const sim21 = keySimilarity(mergedUser, ak);
        if (sim21 >= 0.55) {
          const cand = dp[(i - 2) * stride + j - 1] + sim21 * 2.45 - 0.2;
          if (cand > best) {
            best = cand;
            bestOp = 5;
          }
        }
      }

      dp[row + j] = best;
      op[row + j] = bestOp;
    }
  }

  interface Anchor {
    start: number;
    end: number;
    asrStartIdx: number;
    asrEndIdx: number;
    sim: number;
  }

  const assigned: (Anchor | null)[] = Array.from({ length: M }, () => null);
  let i = M;
  let j = N;

  while (i > 0 || j > 0) {
    const code = op[i * stride + j];
    if (code === 1 && i > 0 && j > 0) {
      const sim = keySimilarity(userWords[i - 1].key, asrKeys[j - 1]);
      if (sim >= 0.38) {
        assigned[i - 1] = {
          start: asrWords[j - 1].start,
          end: asrWords[j - 1].end,
          asrStartIdx: j - 1,
          asrEndIdx: j - 1,
          sim,
        };
      }
      i--;
      j--;
    } else if (code === 4 && i > 0 && j >= 2) {
      const sim = keySimilarity(
        userWords[i - 1].key,
        asrKeys[j - 2] + asrKeys[j - 1],
      );
      assigned[i - 1] = {
        start: asrWords[j - 2].start,
        end: asrWords[j - 1].end,
        asrStartIdx: j - 2,
        asrEndIdx: j - 1,
        sim,
      };
      i--;
      j -= 2;
    } else if (code === 5 && i >= 2 && j > 0) {
      const sim = keySimilarity(
        userWords[i - 2].key + userWords[i - 1].key,
        asrKeys[j - 1],
      );
      const aw = asrWords[j - 1];
      const w1 = userWords[i - 2].weight;
      const w2 = userWords[i - 1].weight;
      const splitT = aw.start + (aw.end - aw.start) * (w1 / (w1 + w2));
      assigned[i - 2] = {
        start: aw.start,
        end: splitT,
        asrStartIdx: j - 1,
        asrEndIdx: j - 1,
        sim,
      };
      assigned[i - 1] = {
        start: splitT,
        end: aw.end,
        asrStartIdx: j - 1,
        asrEndIdx: j - 1,
        sim,
      };
      i -= 2;
      j--;
    } else if (code === 2 && i > 0) {
      i--;
    } else if (j > 0) {
      j--;
    } else {
      i--;
    }
  }

  // Prune spurious cross-line outlier anchors on short function words (<= 2 chars)
  // that pull the start of a line far backwards into the previous line's timestamp.
  for (let k = 0; k < M; k++) {
    const a = assigned[k];
    if (!a || userWords[k].key.length > 2) continue;
    const myLine = userWords[k].lineIndex;
    const isLineHead = k === 0 || userWords[k - 1].lineIndex !== myLine;
    if (!isLineHead) continue;
    // Find next anchored word on the same line
    let nextOnLine = -1;
    for (let q = k + 1; q < M && userWords[q].lineIndex === myLine; q++) {
      if (assigned[q]) {
        nextOnLine = q;
        break;
      }
    }
    if (nextOnLine !== -1) {
      const wordsBetween = nextOnLine - k;
      const maxReasonableGap = 0.6 + wordsBetween * 0.45;
      if (assigned[nextOnLine]!.start - a.start > maxReasonableGap) {
        assigned[k] = null;
      }
    }
  }

  let matchedWords = 0;
  for (const a of assigned) {
    if (a) matchedWords++;
  }

  const starts = new Float64Array(M);
  const ends = new Float64Array(M);
  for (let k = 0; k < M; k++) {
    if (assigned[k]) {
      starts[k] = assigned[k]!.start;
      ends[k] = assigned[k]!.end;
    }
  }

  const maxTrackEnd = Math.max(trackDurationSec, asrWords[N - 1].end + 0.5);

  let idx = 0;
  while (idx < M) {
    if (assigned[idx]) {
      idx++;
      continue;
    }
    const runStart = idx;
    while (idx < M && !assigned[idx]) idx++;
    const runEnd = idx;
    const count = runEnd - runStart;

    const leftAnchor = runStart > 0 ? assigned[runStart - 1] : null;
    const rightAnchor = runEnd < M ? assigned[runEnd] : null;
    const leftLine = runStart > 0 ? userWords[runStart - 1].lineIndex : -1;
    const rightLine = runEnd < M ? userWords[runEnd].lineIndex : -1;

    const asrLo = leftAnchor ? leftAnchor.asrEndIdx + 1 : 0;
    const asrHi = rightAnchor ? rightAnchor.asrStartIdx - 1 : N - 1;
    const hasInterveningAsr = asrLo <= asrHi && asrLo < N && asrHi >= 0;

    if (
      leftAnchor &&
      rightAnchor &&
      !hasInterveningAsr &&
      leftLine !== rightLine
    ) {
      // Split unmatched run by line affinity so head words of a new line stay
      // right-aligned with their own line rather than sticking to the previous line's end.
      let tailEnd = runStart;
      while (tailEnd < runEnd && userWords[tailEnd].lineIndex === leftLine)
        tailEnd++;

      let headStart = runEnd;
      while (
        headStart > tailEnd &&
        userWords[headStart - 1].lineIndex === rightLine
      )
        headStart--;

      let availStart = leftAnchor.end;
      let availEnd = rightAnchor.start;

      if (tailEnd > runStart) {
        let tailEst = 0;
        for (let k = runStart; k < tailEnd; k++)
          tailEst += estimateWordSec(userWords[k]);
        const span = Math.min(
          tailEst,
          Math.max(0.05, (availEnd - availStart) * 0.45),
        );
        fillRunSpan(
          userWords,
          runStart,
          tailEnd,
          availStart,
          availStart + span,
          starts,
          ends,
        );
        availStart += span;
      }

      if (headStart < runEnd) {
        let headEst = 0;
        for (let k = headStart; k < runEnd; k++)
          headEst += estimateWordSec(userWords[k]);
        const span = Math.min(headEst, Math.max(0.05, availEnd - availStart));
        fillRunSpan(
          userWords,
          headStart,
          runEnd,
          availEnd - span,
          availEnd,
          starts,
          ends,
        );
        availEnd -= span;
      }

      if (headStart > tailEnd) {
        // Standalone unmatched line(s) between two anchored lines (e.g. "ААААХ")
        let midEst = 0;
        for (let k = tailEnd; k < headStart; k++)
          midEst += estimateWordSec(userWords[k]);
        const gap = Math.max(0.05, availEnd - availStart);
        const dur = Math.min(gap, Math.max(midEst, 0.35));
        const onset = vocalPcm16k
          ? findVocalOnset(vocalPcm16k, availStart, availEnd)
          : null;
        let midStart: number;
        if (onset !== null) {
          midStart = Math.min(onset, Math.max(availStart, availEnd - dur));
        } else {
          midStart = availStart + Math.max(0, (gap - dur) * 0.5);
        }
        fillRunSpan(
          userWords,
          tailEnd,
          headStart,
          midStart,
          Math.min(availEnd, midStart + dur),
          starts,
          ends,
        );
      }
      continue;
    }

    let spanStart: number;
    let spanEnd: number;

    if (hasInterveningAsr) {
      spanStart = asrWords[asrLo].start;
      spanEnd = asrWords[asrHi].end;
      // If intervening ASR ended well before the rightAnchor on the same line as head words,
      // extend right edge gracefully towards rightAnchor.start when tight
      if (
        rightAnchor &&
        userWords[runEnd - 1].lineIndex === rightLine &&
        rightAnchor.start - spanEnd < 0.8
      ) {
        spanEnd = Math.max(spanEnd, rightAnchor.start);
      }
    } else if (leftAnchor && rightAnchor) {
      const gap = Math.max(0.05 * count, rightAnchor.start - leftAnchor.end);
      const naturalDur = Math.min(gap, count * 0.5);
      spanStart = leftAnchor.end;
      spanEnd = Math.min(rightAnchor.start, spanStart + naturalDur);
    } else if (rightAnchor) {
      let est = 0;
      for (let k = runStart; k < runEnd; k++)
        est += estimateWordSec(userWords[k]);
      est = Math.min(rightAnchor.start, est);
      spanStart = Math.max(0, rightAnchor.start - est);
      spanEnd = rightAnchor.start;
    } else if (leftAnchor) {
      let est = 0;
      for (let k = runStart; k < runEnd; k++)
        est += estimateWordSec(userWords[k]);
      spanStart = leftAnchor.end;
      spanEnd = Math.min(
        maxTrackEnd,
        leftAnchor.end + Math.max(0.1 * count, est),
      );
    } else {
      spanStart = asrWords[0].start;
      spanEnd = asrWords[N - 1].end;
    }

    fillRunSpan(userWords, runStart, runEnd, spanStart, spanEnd, starts, ends);
  }

  // Enforce strict monotonicity & clean word durations
  const timedWords: TimedWord[] = [];
  for (let k = 0; k < M; k++) {
    let s = Math.max(0, starts[k]);
    let e = Math.max(s + 0.04, ends[k]);
    if (k > 0 && s < timedWords[k - 1].start) {
      s = timedWords[k - 1].end;
      e = Math.max(s + 0.04, e);
    }
    if (k + 1 < M && e > starts[k + 1] && starts[k + 1] > s) {
      e = starts[k + 1];
    }
    timedWords.push({
      id: k,
      text: userWords[k].text,
      start: s,
      end: e,
      ...(userWords[k].join ? { join: true } : {}),
    });
  }

  return {
    words: timedWords,
    lines: groupByUserLine(timedWords, userWords),
    matchedWords,
    totalWords: M,
    matchRate: M > 0 ? matchedWords / M : 0,
  };
}

function groupByUserLine(
  timedWords: TimedWord[],
  parsed: ParsedUserWord[],
): LyricLine[] {
  const byLine = new Map<number, TimedWord[]>();
  for (let i = 0; i < timedWords.length; i++) {
    const li = parsed[i].lineIndex;
    let arr = byLine.get(li);
    if (!arr) {
      arr = [];
      byLine.set(li, arr);
    }
    arr.push(timedWords[i]);
  }

  const lines: LyricLine[] = [];
  for (const words of byLine.values()) {
    if (!words.length) continue;
    lines.push({
      id: lines.length,
      start: words[0].start,
      end: words[words.length - 1].end,
      words,
    });
  }
  return lines;
}
