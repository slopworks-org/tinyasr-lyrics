import { alignLyricsToAsr, type AlignmentResult } from "./align";
import { extractAudioMetadata } from "./audio-meta";
import {
  formatLinesCount,
  formatMatchSummary,
  formatMb,
  formatOffset,
  formatSec,
  formatWordsCount,
  getLocale,
  setLocale,
  t,
  type Locale,
  type MessageKey,
} from "./i18n";
import { autoLookupLrclib, searchLrclib, type LrclibCandidate } from "./lrclib";
import {
  buildLyricLines,
  exportLrc,
  exportSrt,
  formatClock,
  formatLrcTime,
} from "./lyrics";
import { TrackPlayer } from "./mixer";
import {
  DEFAULT_SEPARATION_MODEL,
  displayLangName,
  getLanguageChoices,
} from "./models-meta";
import type { AsrResult, LyricLine, SeparationResult } from "./types";

let sepModulePromise: Promise<typeof import("./separator")> | null = null;
const loadSeparatorModule = () => (sepModulePromise ??= import("./separator"));

let asrModulePromise: Promise<typeof import("./tinyasr")> | null = null;
const loadTinyAsrModule = () => (asrModulePromise ??= import("./tinyasr"));

const $ = <T extends HTMLElement>(id: string) =>
  document.getElementById(id) as T;

const PLAY_ICON_SVG =
  '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M4.25 3.1a.6.6 0 0 1 .9-.52l8.1 4.9a.6.6 0 0 1 0 1.04l-8.1 4.9a.6.6 0 0 1-.9-.52V3.1z" fill="currentColor" /></svg>';
const PAUSE_ICON_SVG =
  '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><rect x="3.5" y="2.75" width="3" height="10.5" rx="0.8" fill="currentColor" /><rect x="9.5" y="2.75" width="3" height="10.5" rx="0.8" fill="currentColor" /></svg>';

// Compensates TinyASR's ~60-90 ms causal emission latency so the word cursor lands on the vocal onset
const VISUAL_LEAD_SEC = 0.06;

const localeSwitch = $<HTMLDivElement>("locale-switch");
const localePills = Array.from(
  localeSwitch.querySelectorAll<HTMLButtonElement>("[data-locale]"),
);
const dropzone = $<HTMLLabelElement>("dropzone");
const audioInput = $<HTMLInputElement>("audio-input");
const fileTitle = $<HTMLElement>("file-title");
const fileMeta = $<HTMLElement>("file-meta");
const fileAction = $<HTMLSpanElement>("file-action");
const asrLangSelect = $<HTMLSelectElement>("asr-lang");
const runBtn = $<HTMLButtonElement>("run-btn");
const rerunAsrBtn = $<HTMLButtonElement>("rerun-asr-btn");
const lyricsDisclosure = $<HTMLDetailsElement>("lyrics-disclosure");
const customLyricsStatus = $<HTMLSpanElement>("custom-lyrics-status");
const lrclibQueryInput = $<HTMLInputElement>("lrclib-query");
const lrclibSearchBtn = $<HTMLButtonElement>("lrclib-search-btn");
const lrclibResultsEl = $<HTMLDivElement>("lrclib-results");
const customLyricsInput = $<HTMLTextAreaElement>("custom-lyrics");
const lyricsFileInput = $<HTMLInputElement>("lyrics-file-input");
const applyLyricsBtn = $<HTMLButtonElement>("apply-lyrics-btn");
const clearLyricsBtn = $<HTMLButtonElement>("clear-lyrics-btn");
const sourceSwitch = $<HTMLDivElement>("source-switch");
const sourcePills = Array.from(
  sourceSwitch.querySelectorAll<HTMLButtonElement>("[data-source]"),
);
const alignedSourcePill =
  sourcePills.find((p) => p.dataset.source === "aligned") ?? null;

const progressCard = $<HTMLElement>("progress-card");
const stageSep = $<HTMLDivElement>("stage-sep");
const stageAsr = $<HTMLDivElement>("stage-asr");
const sepMetric = $<HTMLSpanElement>("sep-metric");
const asrMetric = $<HTMLSpanElement>("asr-metric");
const sepBar = $<HTMLDivElement>("sep-bar");
const asrBar = $<HTMLDivElement>("asr-bar");
const sepMsg = $<HTMLDivElement>("sep-msg");
const asrMsg = $<HTMLDivElement>("asr-msg");
const errorBanner = $<HTMLDivElement>("error-banner");

const workspace = $<HTMLElement>("workspace");
const playBtn = $<HTMLButtonElement>("play-btn");
const playerTitle = $<HTMLSpanElement>("player-title");
const clockEl = $<HTMLSpanElement>("clock");
const seekBar = $<HTMLInputElement>("seek-bar");
const offsetSlider = $<HTMLInputElement>("offset-slider");
const offsetVal = $<HTMLElement>("offset-val");

const dlLrc = $<HTMLButtonElement>("dl-lrc");
const dlElrc = $<HTMLButtonElement>("dl-elrc");
const dlSrt = $<HTMLButtonElement>("dl-srt");
const copyLrc = $<HTMLButtonElement>("copy-lrc");

const lyricsSub = $<HTMLSpanElement>("lyrics-sub");
const lyricsStage = $<HTMLDivElement>("lyrics-stage");
const autoscrollCheck = $<HTMLInputElement>("autoscroll");

const player = new TrackPlayer();

interface WordEntry {
  el: HTMLSpanElement;
  lineIdx: number;
  wordInLineIdx: number;
  start: number;
  end: number;
}

let selectedFile: File | null = null;
let selectedFileDurationSec: number | null = null;
let lastSep: SeparationResult | null = null;
let lastAsr: AsrResult | null = null;
let lastAligned: AlignmentResult | null = null;
let lyricsSource: "aligned" | "asr" = "asr";
let lyricsOrigin: "empty" | "lrclib" | "user" = "empty";
let lrclibCandidates: LrclibCandidate[] = [];
let selectedLrclibId: number | null = null;
let lrclibState: "idle" | "searching" | "found" | "not_found" | "instrumental" =
  "idle";
let lrclibAbort: AbortController | null = null;
let lrclibLookupGen = 0;
let pendingLrclibPromise: Promise<void> | null = null;
let currentLines: LyricLine[] = [];
let cachedLineEls: HTMLDivElement[] = [];
let cachedTsEls: HTMLButtonElement[] = [];
let cachedWordsByLine: WordEntry[][] = [];
let cachedFlatWords: WordEntry[] = [];
let timingOffsetSec = 0;
let isBusy = false;
let isSeeking = false;
let rafId: number | null = null;
let isLrclibManualSearching = false;
let lrclibEmptyMessageKey: MessageKey | null = null;
let lastActiveLineIdx = -1;
let lastActiveWordGlobalIdx = -1;
let lastClockSec = -1;
let lastSeekVal = -1;

function setPlayButtonState(playing: boolean) {
  playBtn.innerHTML = playing ? PAUSE_ICON_SVG : PLAY_ICON_SVG;
  playBtn.setAttribute("aria-label", t(playing ? "pauseAria" : "playAria"));
}

function populateLanguageSelect() {
  const prev = asrLangSelect.value || "auto";
  asrLangSelect.innerHTML = "";
  for (const lang of getLanguageChoices()) {
    const opt = document.createElement("option");
    opt.value = lang.value;
    opt.textContent = lang.label;
    asrLangSelect.appendChild(opt);
  }
  asrLangSelect.value = prev;
}

function updateSelectedFileDisplay() {
  if (!selectedFile) {
    fileTitle.textContent = t("dropzoneTitle");
    fileMeta.textContent = "MP3, WAV, M4A, OGG, FLAC";
    fileAction.textContent = t("dropzoneChoose");
    return;
  }
  fileTitle.textContent = selectedFile.name;
  fileMeta.textContent = selectedFileDurationSec
    ? `${formatClock(selectedFileDurationSec)}, ${formatMb(selectedFile.size / 1e6)}`
    : formatMb(selectedFile.size / 1e6);
  fileAction.textContent = t("dropzoneReplace");
}

function applyLocale() {
  const locale = getLocale();
  document.documentElement.lang = locale;

  localePills.forEach((pill) => {
    pill.classList.toggle("active", pill.dataset.locale === locale);
  });

  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n as MessageKey | undefined;
    if (key) el.textContent = t(key);
  });
  document
    .querySelectorAll<HTMLInputElement | HTMLTextAreaElement>(
      "[data-i18n-placeholder]",
    )
    .forEach((el) => {
      const key = el.dataset.i18nPlaceholder as MessageKey | undefined;
      if (key) el.placeholder = t(key);
    });
  document
    .querySelectorAll<HTMLElement>("[data-i18n-aria-label]")
    .forEach((el) => {
      const key = el.dataset.i18nAriaLabel as MessageKey | undefined;
      if (key) el.setAttribute("aria-label", t(key));
    });

  populateLanguageSelect();
  updateSelectedFileDisplay();
  setPlayButtonState(player.isPlaying);
  offsetVal.textContent = formatOffset(timingOffsetSec);
  lrclibSearchBtn.textContent = t(
    isLrclibManualSearching ? "lrclibSearchingBtn" : "lrclibSearchBtn",
  );
  updateCustomLyricsButtons();
  if (lrclibCandidates.length > 0 || lrclibEmptyMessageKey) {
    renderLrclibResults(lrclibEmptyMessageKey ?? undefined);
  }

  if (lastSep && !isBusy) {
    sepMetric.textContent = formatSec(lastSep.elapsedSec);
    sepMsg.textContent = t(
      lastSep.backend === "webgpu" ? "sepDoneWebgpu" : "sepDoneBandpass",
    );
  } else if (!isBusy) {
    sepMetric.textContent = t("stageWaiting");
  }

  if (lastAsr && !isBusy) {
    asrMetric.textContent = formatSec(lastAsr.elapsedSec);
    asrMsg.textContent = `${formatWordsCount(lastAsr.words.length)}, ${displayLangName(lastAsr.detectedLang)}`;
    showActiveLyricsView();
  } else if (!isBusy) {
    asrMetric.textContent = t("stageWaiting");
  }
}

localePills.forEach((pill) => {
  pill.addEventListener("click", () => {
    const next = pill.dataset.locale === "ru" ? "ru" : ("en" as Locale);
    if (next === getLocale()) return;
    setLocale(next);
    applyLocale();
  });
});

applyLocale();

// File selection & drag-n-drop
function pickFile(file: File) {
  selectedFile = file;
  selectedFileDurationSec = null;
  dropzone.classList.add("has-file");
  updateSelectedFileDisplay();
  runBtn.disabled = isBusy;
  void loadSeparatorModule().then((m) =>
    m.prefetchSeparationModel(DEFAULT_SEPARATION_MODEL),
  );
  void startAutoLrclibLookup(file);
}

audioInput.addEventListener("change", () => {
  const f = audioInput.files?.[0];
  if (f) pickFile(f);
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("drag");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  const f = e.dataTransfer?.files?.[0];
  if (f) pickFile(f);
});

function setBusy(busy: boolean) {
  isBusy = busy;
  runBtn.disabled = busy || !selectedFile;
  rerunAsrBtn.disabled = busy || !lastSep;
  asrLangSelect.disabled = busy;
}

function showError(msg: string | null) {
  if (!msg) {
    errorBanner.hidden = true;
    errorBanner.textContent = "";
  } else {
    errorBanner.hidden = false;
    errorBanner.textContent = msg;
  }
}

function setExportEnabled(enabled: boolean) {
  dlLrc.disabled = !enabled;
  dlElrc.disabled = !enabled;
  dlSrt.disabled = !enabled;
  copyLrc.disabled = !enabled;
}

function baseFileName(name: string): string {
  return name.replace(/\.[^.]+$/, "") || "track";
}

function downloadText(
  content: string,
  filename: string,
  mime = "text/plain;charset=utf-8",
) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Render lyric lines and cache all DOM references; each word runs strictly until the next word's start
function renderLyrics(
  lines: LyricLine[],
  streaming = false,
  emptyKey?: MessageKey,
) {
  currentLines = lines;
  cachedLineEls = [];
  cachedTsEls = [];
  cachedWordsByLine = [];
  cachedFlatWords = [];
  lastActiveLineIdx = -1;
  lastActiveWordGlobalIdx = -1;

  if (!lines.length) {
    const key = emptyKey ?? (streaming ? "lyricsStreaming" : "lyricsNotFound");
    lyricsStage.innerHTML = `<div class="lyrics-empty">${t(key)}</div>`;
    return;
  }

  const frag = document.createDocumentFragment();
  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const line = lines[lineIdx];
    const row = document.createElement("div");
    row.className = "lyric-line";
    row.dataset.lineId = String(line.id);

    const ts = document.createElement("button");
    ts.type = "button";
    ts.className = "line-ts";
    ts.textContent = formatLrcTime(Math.max(0, line.start + timingOffsetSec));
    ts.title = t("jumpToLineTitle");
    ts.addEventListener("click", () => {
      void seekAndPlay(Math.max(0, line.start + timingOffsetSec));
    });

    const wordsWrap = document.createElement("div");
    wordsWrap.className = "line-words";
    const lineWords: WordEntry[] = [];

    for (let idx = 0; idx < line.words.length; idx++) {
      const w = line.words[idx];
      if (idx > 0 && !w.join) {
        wordsWrap.appendChild(document.createTextNode(" "));
      }
      const span = document.createElement("span");
      span.className = "word";
      span.textContent = w.text;
      span.title = formatLrcTime(Math.max(0, w.start + timingOffsetSec));
      span.addEventListener("click", () => {
        void seekAndPlay(Math.max(0, w.start + timingOffsetSec));
      });
      wordsWrap.appendChild(span);

      const entry: WordEntry = {
        el: span,
        lineIdx,
        wordInLineIdx: idx,
        start: w.start,
        end: w.start + 1.5,
      };
      lineWords.push(entry);
      cachedFlatWords.push(entry);
    }

    row.append(ts, wordsWrap);
    frag.appendChild(row);
    cachedLineEls.push(row);
    cachedTsEls.push(ts);
    cachedWordsByLine.push(lineWords);
  }

  // End of each word = start of the next word (ignore TinyASR's noisy token end times).
  // Only drop highlight during long instrumental breaks (> 3.5 s between lines).
  const trackEnd = player.duration > 0 ? player.duration : Infinity;
  for (let i = 0; i < cachedFlatWords.length; i++) {
    const cur = cachedFlatWords[i];
    const next = cachedFlatWords[i + 1];
    if (next) {
      if (next.lineIdx === cur.lineIdx) {
        cur.end = Math.max(cur.start, next.start);
      } else {
        const gap = next.start - cur.start;
        cur.end = gap > 3.5 ? cur.start + 2.5 : Math.max(cur.start, next.start);
      }
    } else {
      cur.end = Math.min(trackEnd, cur.start + 2.5);
    }
  }

  lyricsStage.innerHTML = "";
  lyricsStage.appendChild(frag);
  syncLyricsHighlight(player.currentTime, true);
}

function updateLineTimestampsText() {
  for (let i = 0; i < cachedTsEls.length; i++) {
    const line = currentLines[i];
    if (line) {
      cachedTsEls[i].textContent = formatLrcTime(
        Math.max(0, line.start + timingOffsetSec),
      );
    }
  }
}

function syncLyricsHighlight(rawPlaybackSec: number, force = false) {
  if (!cachedFlatWords.length) return;
  const timeSec = rawPlaybackSec - timingOffsetSec + VISUAL_LEAD_SEC;

  // Find the latest word whose start <= timeSec; it stays highlighted strictly until next word's start
  let activeWordGlobalIdx = -1;
  let activeLineIdx = -1;
  let lastStartedLineIdx = -1;

  for (let i = cachedFlatWords.length - 1; i >= 0; i--) {
    const w = cachedFlatWords[i];
    if (timeSec >= w.start) {
      lastStartedLineIdx = w.lineIdx;
      if (timeSec < w.end) {
        activeWordGlobalIdx = i;
        activeLineIdx = w.lineIdx;
      }
      break;
    }
  }

  const lineChanged = force || activeLineIdx !== lastActiveLineIdx;
  const wordChanged =
    lineChanged || activeWordGlobalIdx !== lastActiveWordGlobalIdx;
  if (!wordChanged) return;

  if (lineChanged) {
    for (let i = 0; i < cachedLineEls.length; i++) {
      const el = cachedLineEls[i];
      const isActive = i === activeLineIdx;
      const isPast =
        activeLineIdx !== -1 ? i < activeLineIdx : i <= lastStartedLineIdx;
      el.classList.toggle("active", isActive);
      el.classList.toggle("past", isPast);

      if (!isActive) {
        const lineWords = cachedWordsByLine[i];
        for (let j = 0; j < lineWords.length; j++) {
          lineWords[j].el.classList.remove("now", "sung");
        }
      }
    }

    if (activeLineIdx !== -1 && activeLineIdx !== lastActiveLineIdx) {
      if (autoscrollCheck.checked && player.isPlaying) {
        cachedLineEls[activeLineIdx]?.scrollIntoView({
          behavior: "smooth",
          block: "center",
        });
      }
    }
    lastActiveLineIdx = activeLineIdx;
  }

  if (activeLineIdx !== -1 && activeWordGlobalIdx !== -1) {
    const activeEntry = cachedFlatWords[activeWordGlobalIdx];
    const lineWords = cachedWordsByLine[activeLineIdx];
    for (let j = 0; j < lineWords.length; j++) {
      const isNow = j === activeEntry.wordInLineIdx;
      const isSung = j < activeEntry.wordInLineIdx;
      lineWords[j].el.classList.toggle("now", isNow);
      lineWords[j].el.classList.toggle("sung", isSung);
    }
  }

  lastActiveWordGlobalIdx = activeWordGlobalIdx;
}

function updateClockAndSeek(cur: number, dur: number) {
  const secInt = Math.floor(cur);
  if (secInt !== lastClockSec) {
    lastClockSec = secInt;
    clockEl.textContent = `${formatClock(cur)} / ${formatClock(dur)}`;
  }
  if (!isSeeking && dur > 0) {
    const val = Math.round((cur / dur) * 1000);
    if (val !== lastSeekVal) {
      lastSeekVal = val;
      seekBar.value = String(val);
    }
  }
}

function updatePlaybackLoop() {
  const cur = player.currentTime;
  const dur = player.duration;
  updateClockAndSeek(cur, dur);
  syncLyricsHighlight(cur);
  if (player.isPlaying) {
    rafId = requestAnimationFrame(updatePlaybackLoop);
  } else {
    rafId = null;
  }
}

function startRaf() {
  if (rafId === null) {
    rafId = requestAnimationFrame(updatePlaybackLoop);
  }
}

async function seekAndPlay(sec: number) {
  lastClockSec = -1;
  lastSeekVal = -1;
  updateClockAndSeek(sec, player.duration);
  syncLyricsHighlight(sec, true);
  await player.play(sec);
  setPlayButtonState(true);
  startRaf();
}

player.onEnded = () => {
  setPlayButtonState(false);
  lastClockSec = -1;
  lastSeekVal = -1;
  updatePlaybackLoop();
};

playBtn.addEventListener("click", async () => {
  if (player.isPlaying) {
    player.pause();
    setPlayButtonState(false);
  } else {
    await player.play();
    setPlayButtonState(true);
    startRaf();
  }
});

window.addEventListener("keydown", (e) => {
  if (
    e.code === "Space" &&
    !workspace.hidden &&
    document.activeElement?.tagName !== "SELECT" &&
    document.activeElement?.tagName !== "INPUT" &&
    document.activeElement?.tagName !== "TEXTAREA" &&
    document.activeElement?.tagName !== "BUTTON" &&
    document.activeElement?.tagName !== "SUMMARY"
  ) {
    e.preventDefault();
    playBtn.click();
  }
});

seekBar.addEventListener("input", () => {
  isSeeking = true;
  const sec = (Number(seekBar.value) / 1000) * player.duration;
  lastClockSec = -1;
  clockEl.textContent = `${formatClock(sec)} / ${formatClock(player.duration)}`;
  syncLyricsHighlight(sec, true);
});

seekBar.addEventListener("change", () => {
  isSeeking = false;
  const sec = (Number(seekBar.value) / 1000) * player.duration;
  player.seek(sec);
  lastClockSec = -1;
  lastSeekVal = -1;
  syncLyricsHighlight(sec, true);
  if (player.isPlaying) startRaf();
});

offsetSlider.addEventListener("input", () => {
  timingOffsetSec = Number(offsetSlider.value) / 100;
  offsetVal.textContent = formatOffset(timingOffsetSec);
  updateLineTimestampsText();
  syncLyricsHighlight(player.currentTime, true);
});

// Exports
dlLrc.addEventListener("click", () => {
  if (!lastSep || !currentLines.length) return;
  const title = baseFileName(lastSep.fileName);
  downloadText(
    exportLrc(currentLines, {
      enhanced: false,
      title,
      offsetSec: timingOffsetSec,
    }),
    `${title}.lrc`,
  );
});

dlElrc.addEventListener("click", () => {
  if (!lastSep || !currentLines.length) return;
  const title = baseFileName(lastSep.fileName);
  downloadText(
    exportLrc(currentLines, {
      enhanced: true,
      title,
      offsetSec: timingOffsetSec,
    }),
    `${title}-words.lrc`,
  );
});

dlSrt.addEventListener("click", () => {
  if (!lastSep || !currentLines.length) return;
  const title = baseFileName(lastSep.fileName);
  downloadText(exportSrt(currentLines, timingOffsetSec), `${title}.srt`);
});

copyLrc.addEventListener("click", async () => {
  if (!lastSep || !currentLines.length) return;
  const text = exportLrc(currentLines, {
    enhanced: false,
    title: baseFileName(lastSep.fileName),
    offsetSec: timingOffsetSec,
  });
  await navigator.clipboard.writeText(text);
  copyLrc.textContent = t("copiedLrc");
  setTimeout(() => {
    copyLrc.textContent = t("copyLrc");
  }, 1500);
});

function renderLrclibResults(emptyKey?: MessageKey) {
  lrclibEmptyMessageKey = lrclibCandidates.length ? null : (emptyKey ?? null);
  if (!lrclibCandidates.length) {
    if (emptyKey) {
      lrclibResultsEl.innerHTML = `<div class="lrclib-empty">${t(emptyKey)}</div>`;
      lrclibResultsEl.hidden = false;
    } else {
      lrclibResultsEl.innerHTML = "";
      lrclibResultsEl.hidden = true;
    }
    return;
  }

  const frag = document.createDocumentFragment();
  const top = lrclibCandidates.slice(0, 6);
  for (const cand of top) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "lrclib-item";
    if (cand.id === selectedLrclibId) btn.classList.add("selected");

    const main = document.createElement("span");
    main.className = "lrclib-item-main";
    const titleSpan = document.createElement("span");
    titleSpan.textContent = cand.trackName || t("untitledTrack");
    main.appendChild(titleSpan);
    if (cand.artistName) {
      const artistSpan = document.createElement("span");
      artistSpan.className = "lrclib-item-artist";
      artistSpan.textContent = ` — ${cand.artistName}`;
      main.appendChild(artistSpan);
    }

    const dur = document.createElement("span");
    dur.className = "lrclib-item-dur";
    dur.textContent = cand.duration > 0 ? formatClock(cand.duration) : "";

    btn.append(main, dur);
    btn.addEventListener("click", () => {
      selectLrclibCandidate(cand);
    });
    frag.appendChild(btn);
  }

  lrclibResultsEl.innerHTML = "";
  lrclibResultsEl.appendChild(frag);
  lrclibResultsEl.hidden = false;
}

function selectLrclibCandidate(cand: LrclibCandidate) {
  selectedLrclibId = cand.id;
  lyricsOrigin = "lrclib";
  lrclibState = "found";
  customLyricsInput.value = cand.plainText;
  updateCustomLyricsButtons();
  renderLrclibResults();
  if (lastAsr) applyCustomLyricsAlignment();
}

async function startAutoLrclibLookup(file: File) {
  lrclibAbort?.abort();
  const ac = new AbortController();
  lrclibAbort = ac;
  const gen = ++lrclibLookupGen;

  // Clear previously auto-fetched lyrics from another song so they never leak into a new track
  if (lyricsOrigin === "lrclib") {
    customLyricsInput.value = "";
    lyricsOrigin = "empty";
  }
  selectedLrclibId = null;
  lrclibCandidates = [];
  renderLrclibResults();

  const preserveUserText =
    lyricsOrigin === "user" && customLyricsInput.value.trim().length > 0;
  if (!preserveUserText) {
    lrclibState = "searching";
    updateCustomLyricsButtons();
  }

  const task = (async () => {
    try {
      const meta = await extractAudioMetadata(file);
      if (gen !== lrclibLookupGen || ac.signal.aborted) return;

      selectedFileDurationSec = meta.durationSec;
      updateSelectedFileDisplay();
      if (meta.query) {
        lrclibQueryInput.value = meta.query;
      }

      if (preserveUserText) {
        return;
      }

      const res = await autoLookupLrclib(meta, ac.signal);
      if (gen !== lrclibLookupGen || ac.signal.aborted) return;
      // User may have started typing while the request was in flight
      if (lyricsOrigin === "user" && customLyricsInput.value.trim().length > 0)
        return;

      lrclibCandidates = res.candidates;
      if (res.best) {
        selectedLrclibId = res.best.id;
        lyricsOrigin = "lrclib";
        lrclibState = "found";
        customLyricsInput.value = res.best.plainText;
        updateCustomLyricsButtons();
        renderLrclibResults();
      } else if (res.instrumentalOnly) {
        lrclibState = "instrumental";
        updateCustomLyricsButtons();
        renderLrclibResults();
      } else {
        lrclibState = "not_found";
        updateCustomLyricsButtons();
        renderLrclibResults();
      }
    } catch (err) {
      if ((err as Error)?.name === "AbortError") return;
      if (gen !== lrclibLookupGen) return;
      // Offline or transient network error: stay silent and let local ASR work normally
      lrclibState = "idle";
      updateCustomLyricsButtons();
    } finally {
      if (gen === lrclibLookupGen) {
        pendingLrclibPromise = null;
      }
    }
  })();

  pendingLrclibPromise = task;
  await task;
}

async function runManualLrclibSearch() {
  const query = lrclibQueryInput.value.trim();
  if (!query) return;

  lrclibAbort?.abort();
  const ac = new AbortController();
  lrclibAbort = ac;
  const gen = ++lrclibLookupGen;

  isLrclibManualSearching = true;
  lrclibSearchBtn.disabled = true;
  lrclibSearchBtn.textContent = t("lrclibSearchingBtn");
  lrclibCandidates = [];
  renderLrclibResults("lrclibSearching");

  try {
    const candidates = await searchLrclib(
      query,
      selectedFileDurationSec,
      ac.signal,
    );
    if (gen !== lrclibLookupGen || ac.signal.aborted) return;

    lrclibCandidates = candidates;
    if (candidates.length === 0) {
      renderLrclibResults("lrclibEmpty");
    } else {
      renderLrclibResults();
    }
  } catch (err) {
    if ((err as Error)?.name === "AbortError") return;
    if (gen !== lrclibLookupGen) return;
    renderLrclibResults("lrclibError");
  } finally {
    if (gen === lrclibLookupGen) {
      isLrclibManualSearching = false;
      lrclibSearchBtn.disabled = false;
      lrclibSearchBtn.textContent = t("lrclibSearchBtn");
    }
  }
}

function updateCustomLyricsButtons() {
  const nonEmptyLines = customLyricsInput.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  const hasText = nonEmptyLines.length > 0;
  clearLyricsBtn.hidden = !hasText;
  applyLyricsBtn.hidden = !(hasText && lastAsr);

  customLyricsStatus.classList.toggle(
    "found",
    hasText && lyricsOrigin === "lrclib",
  );
  if (hasText) {
    const linesLabel = formatLinesCount(nonEmptyLines.length);
    customLyricsStatus.textContent =
      lyricsOrigin === "lrclib" ? `${linesLabel} (LRCLIB)` : linesLabel;
  } else if (lrclibState === "searching") {
    customLyricsStatus.textContent = t("lrclibSearching");
  } else if (lrclibState === "instrumental") {
    customLyricsStatus.textContent = t("lrclibInstrumental");
  } else if (lrclibState === "not_found") {
    customLyricsStatus.textContent = t("lrclibNotFound");
  } else {
    customLyricsStatus.textContent = "";
  }
}

function showActiveLyricsView() {
  if (!lastAsr) return;
  const useAligned =
    lyricsSource === "aligned" && lastAligned && lastAligned.lines.length > 0;

  sourceSwitch.hidden = !(lastAligned && lastAligned.lines.length > 0);
  if (alignedSourcePill) {
    alignedSourcePill.textContent = t(
      lyricsOrigin === "lrclib" ? "sourceLrclib" : "sourceMyLyrics",
    );
  }
  sourcePills.forEach((p) => {
    p.classList.toggle(
      "active",
      p.dataset.source === (useAligned ? "aligned" : "asr"),
    );
  });

  if (useAligned && lastAligned) {
    const pct = Math.round(lastAligned.matchRate * 100);
    const n = lastAligned.lines.length;
    lyricsSub.textContent = formatMatchSummary(n, pct);
    renderLyrics(lastAligned.lines, false);
    setExportEnabled(n > 0);
  } else {
    const n = lastAsr.lines.length;
    lyricsSub.textContent = `${formatLinesCount(n)}, ${displayLangName(lastAsr.detectedLang)}`;
    renderLyrics(lastAsr.lines, false);
    setExportEnabled(n > 0);
  }
}

function applyCustomLyricsAlignment() {
  if (!lastAsr || !lastSep) return;
  const text = customLyricsInput.value.trim();
  if (!text) {
    lastAligned = null;
    lyricsSource = "asr";
    showActiveLyricsView();
    return;
  }
  lastAligned =
    lastAsr.preAligned && lastAsr.preAligned.sourceText === text
      ? lastAsr.preAligned.result
      : alignLyricsToAsr(
          text,
          lastAsr.words,
          lastSep.durationSec,
          lastAsr.vocalPcm16k,
        );
  lyricsSource = lastAligned.lines.length > 0 ? "aligned" : "asr";
  showActiveLyricsView();
}

customLyricsInput.addEventListener("input", () => {
  lyricsOrigin = customLyricsInput.value.trim().length > 0 ? "user" : "empty";
  selectedLrclibId = null;
  if (lrclibCandidates.length > 0) renderLrclibResults();
  updateCustomLyricsButtons();
});

lrclibSearchBtn.addEventListener("click", () => {
  void runManualLrclibSearch();
});

lrclibQueryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    void runManualLrclibSearch();
  }
});

lyricsFileInput.addEventListener("change", async () => {
  const f = lyricsFileInput.files?.[0];
  if (!f) return;
  customLyricsInput.value = await f.text();
  lyricsFileInput.value = "";
  lyricsOrigin = "user";
  selectedLrclibId = null;
  lyricsDisclosure.open = true;
  if (lrclibCandidates.length > 0) renderLrclibResults();
  updateCustomLyricsButtons();
  if (lastAsr) applyCustomLyricsAlignment();
});

applyLyricsBtn.addEventListener("click", () => {
  applyCustomLyricsAlignment();
});

clearLyricsBtn.addEventListener("click", () => {
  customLyricsInput.value = "";
  lyricsOrigin = "empty";
  selectedLrclibId = null;
  lrclibState = "idle";
  if (lrclibCandidates.length > 0) renderLrclibResults();
  updateCustomLyricsButtons();
  if (lastAsr) {
    lastAligned = null;
    lyricsSource = "asr";
    showActiveLyricsView();
  }
});

sourcePills.forEach((pill) => {
  pill.addEventListener("click", () => {
    lyricsSource = pill.dataset.source === "aligned" ? "aligned" : "asr";
    showActiveLyricsView();
  });
});

// Stage 2: TinyASR on extracted vocal track
async function runAsrOnly(sep: SeparationResult) {
  const hasKnownLyrics = customLyricsInput.value.trim().length > 0;
  stageAsr.classList.remove("done");
  stageAsr.classList.add("active");
  asrBar.style.width = "5%";
  asrMetric.textContent = t("stageStarting");
  asrMsg.textContent = t("asrPreparing");
  setExportEnabled(false);
  sourceSwitch.hidden = true;
  lyricsSub.textContent = "";
  renderLyrics([], true, hasKnownLyrics ? "lyricsAligning" : "lyricsStreaming");

  const { tinyAsrEngine } = await loadTinyAsrModule();
  const input = sep.vocalsPcm
    ? { pcm: sep.vocalsPcm, sampleRate: sep.vocalsSampleRate || 44100 }
    : { file: sep.originalFile };

  const asr = await tinyAsrEngine.transcribeVocals(input, asrLangSelect.value, {
    customLyrics: customLyricsInput.value,
    bandPassOnly: sep.backend === "bandpass",
    onProgress: (phase, frac, message) => {
      let overall = 0;
      if (phase === "boot") overall = frac * 0.15;
      else if (phase === "lid") overall = 0.15 + frac * 0.1;
      else if (phase === "model") overall = 0.25 + frac * 0.25;
      else overall = 0.5 + frac * 0.5;
      asrBar.style.width = `${Math.round(overall * 100)}%`;
      asrMsg.textContent = message;
      asrMetric.textContent = `${Math.round(overall * 100)}%`;
    },
    // Only stream raw recognized words when no reference lyrics were provided
    ...(!hasKnownLyrics
      ? {
          onPartialWords: (rawWords) => {
            const { lines } = buildLyricLines(rawWords, sep.durationSec);
            renderLyrics(lines, true);
          },
        }
      : {}),
  });

  lastAsr = asr;
  stageAsr.classList.remove("active");
  stageAsr.classList.add("done");
  asrBar.style.width = "100%";
  asrMetric.textContent = formatSec(asr.elapsedSec);

  updateCustomLyricsButtons();
  if (customLyricsInput.value.trim().length > 0) {
    applyCustomLyricsAlignment();
  } else {
    lastAligned = null;
    lyricsSource = "asr";
    showActiveLyricsView();
  }

  const displayWordCount =
    lastAligned && lastAligned.words.length > 0
      ? lastAligned.words.length
      : asr.words.length;
  const backendSuffix = asr.backend === "webgpu" ? " (WebGPU)" : "";
  asrMsg.textContent = `${formatWordsCount(displayWordCount)}, ${displayLangName(asr.detectedLang)}${backendSuffix}`;
}

// Full 2-stage pipeline: extract vocals in memory for ASR, play user's original file
async function runPipeline() {
  if (!selectedFile) return;
  showError(null);
  setBusy(true);
  progressCard.hidden = false;
  stageSep.classList.remove("done");
  stageSep.classList.add("active");
  stageAsr.classList.remove("active", "done");
  sepBar.style.width = "4%";
  asrBar.style.width = "0%";
  sepMetric.textContent = "0%";
  asrMetric.textContent = t("stageWaiting");
  sepMsg.textContent = t("sepPreparingAudio");
  asrMsg.textContent = "";

  player.stop();
  setPlayButtonState(false);

  try {
    // Load the original audio into the player immediately so user can play it right away
    const loadPlayerPromise = player.loadFile(selectedFile);

    const { separateAudioFile, SeparationStage } = await loadSeparatorModule();
    const sep = await separateAudioFile(
      selectedFile,
      DEFAULT_SEPARATION_MODEL,
      ({ stage, fraction, message }) => {
        let overall = 0;
        if (stage === SeparationStage.LoadingModel) overall = fraction * 0.25;
        else if (stage === SeparationStage.Demixing)
          overall = 0.25 + fraction * 0.65;
        else overall = 0.9 + fraction * 0.1;
        sepBar.style.width = `${Math.round(overall * 100)}%`;
        sepMetric.textContent = `${Math.round(overall * 100)}%`;
        sepMsg.textContent = message;
      },
    );

    await loadPlayerPromise;

    lastSep = sep;
    stageSep.classList.remove("active");
    stageSep.classList.add("done");
    sepBar.style.width = "100%";
    sepMetric.textContent = formatSec(sep.elapsedSec);
    sepMsg.textContent = t(
      sep.backend === "webgpu" ? "sepDoneWebgpu" : "sepDoneBandpass",
    );

    playerTitle.textContent = sep.fileName;
    lastClockSec = -1;
    lastSeekVal = -1;
    updateClockAndSeek(0, player.duration);
    workspace.hidden = false;
    rerunAsrBtn.hidden = false;

    // If LRCLIB auto-lookup is still finishing, wait up to 2.5 s so Stage 2 uses the found lyrics
    if (pendingLrclibPromise) {
      await Promise.race([
        pendingLrclibPromise,
        new Promise<void>((r) => setTimeout(r, 2500)),
      ]);
    }

    await runAsrOnly(sep);
  } catch (err) {
    console.error(err);
    stageSep.classList.remove("active");
    stageAsr.classList.remove("active");
    showError(err instanceof Error ? err.message : String(err));
  } finally {
    setBusy(false);
  }
}

runBtn.addEventListener("click", () => {
  void runPipeline();
});

rerunAsrBtn.addEventListener("click", async () => {
  if (!lastSep || isBusy) return;
  showError(null);
  setBusy(true);
  try {
    await runAsrOnly(lastSep);
  } catch (err) {
    console.error(err);
    stageAsr.classList.remove("active");
    showError(err instanceof Error ? err.message : String(err));
  } finally {
    setBusy(false);
  }
});
