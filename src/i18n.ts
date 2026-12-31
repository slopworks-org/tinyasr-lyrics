export type Locale = "en" | "ru";

const STORAGE_KEY = "tinyasr-locale";

const EN = {
  // Static UI
  localeSwitchAria: "Interface language",
  dropzoneTitle: "Drop or choose an audio file",
  dropzoneChoose: "Choose",
  dropzoneReplace: "Replace",
  vocalLangLabel: "Vocal language",
  lyricsSectionTitle: "Lyrics",
  lrclibQueryAria: "LRCLIB search",
  lrclibPlaceholder: "Artist - Track",
  lrclibSearchBtn: "Search",
  lrclibSearchingBtn: "Searching…",
  customLyricsLabel: "Lyrics to align",
  loadLyricsFile: "Load .txt / .lrc",
  applyLyricsBtn: "Align to timings",
  clearLyricsBtn: "Clear",
  customLyricsPlaceholder: "Paste lyrics",
  runBtn: "Generate timings",
  rerunAsrBtn: "Re-run recognition",
  stageSepName: "Vocal separation",
  stageAsrName: "Speech recognition & timings",
  stageWaiting: "Waiting",
  stageStarting: "Starting…",
  playAria: "Play",
  pauseAria: "Pause",
  seekAria: "Playback position",
  exportLabel: "Export",
  exportLrcLines: "LRC lines",
  exportLrcWords: "LRC per word",
  exportSrt: "SRT",
  copyLrc: "Copy LRC",
  copiedLrc: "Copied",
  offsetLabel: "Offset",
  lyricsHeading: "Lyrics",
  sourceSwitchAria: "Lyrics source",
  sourceMyLyrics: "My lyrics",
  sourceLrclib: "LRCLIB",
  sourceAsr: "TinyASR",
  autoscrollLabel: "Auto-scroll",
  lyricsEmptyInitial: "Lyrics will appear after recognition.",

  // Dynamic messages
  lyricsStreaming: "Recognizing vocals…",
  lyricsAligning: "Aligning lyrics…",
  lyricsNotFound: "No words detected. Try choosing the language manually.",
  jumpToLineTitle: "Jump to line",
  untitledTrack: "Untitled",
  lrclibSearching: "Searching LRCLIB…",
  lrclibEmpty: "No results in LRCLIB",
  lrclibError: "Could not reach LRCLIB",
  lrclibInstrumental: "Instrumental (LRCLIB)",
  lrclibNotFound: "Not found in LRCLIB",
  sepPreparingAudio: "Preparing audio…",
  sepDoneWebgpu: "Ready (WebGPU)",
  sepDoneBandpass: "Band-Pass (no WebGPU)",
  sepBandpassFallback: "WebGPU unavailable, using band-pass filter",
  sepWorkerError: "Web Worker error during vocal separation",
  sepPreparingGraph: "Preparing WebGPU…",
  sepModelReady: "Model ready (WebGPU)",
  asrPreparing: "Preparing TinyASR…",
  asrPreparingWebgpu: "Preparing TinyASR (WebGPU)…",
  asrLoadingWasm: "Loading TinyASR WASM…",
  asrUnpackingModel: "Unpacking TinyASR model…",
  asrPreparingAudio: "Preparing audio (16 kHz)…",
  asrLoadFailed: "Failed to load TinyASR model",
  asrStartFailed: "Failed to start TinyASR",
  langAuto: "Auto (from lyrics / English)",
  langEn: "English",
  langRu: "Russian",
  langUk: "Ukrainian",
} as const;

export type MessageKey = keyof typeof EN;

const RU: Record<MessageKey, string> = {
  localeSwitchAria: "Язык интерфейса",
  dropzoneTitle: "Выберите или перетащите аудиофайл",
  dropzoneChoose: "Выбрать",
  dropzoneReplace: "Заменить",
  vocalLangLabel: "Язык вокала",
  lyricsSectionTitle: "Текст песни",
  lrclibQueryAria: "Поиск в LRCLIB",
  lrclibPlaceholder: "Артист - Название",
  lrclibSearchBtn: "Найти",
  lrclibSearchingBtn: "Поиск…",
  customLyricsLabel: "Текст для привязки",
  loadLyricsFile: "Загрузить .txt / .lrc",
  applyLyricsBtn: "Привязать к таймингам",
  clearLyricsBtn: "Очистить",
  customLyricsPlaceholder: "Вставьте текст",
  runBtn: "Получить тайминги",
  rerunAsrBtn: "Перераспознать текст",
  stageSepName: "Выделение голоса",
  stageAsrName: "Распознавание и тайминги",
  stageWaiting: "Ожидание",
  stageStarting: "Запуск…",
  playAria: "Воспроизвести",
  pauseAria: "Пауза",
  seekAria: "Позиция воспроизведения",
  exportLabel: "Экспорт",
  exportLrcLines: "LRC строки",
  exportLrcWords: "LRC по словам",
  exportSrt: "SRT",
  copyLrc: "Копировать LRC",
  copiedLrc: "Скопировано",
  offsetLabel: "Сдвиг",
  lyricsHeading: "Текст",
  sourceSwitchAria: "Источник текста",
  sourceMyLyrics: "Мой текст",
  sourceLrclib: "LRCLIB",
  sourceAsr: "TinyASR",
  autoscrollLabel: "Автопрокрутка",
  lyricsEmptyInitial: "Текст появится после распознавания.",

  lyricsStreaming: "Распознаём вокал…",
  lyricsAligning: "Синхронизируем текст…",
  lyricsNotFound: "Слова не найдены. Попробуйте выбрать язык вручную.",
  jumpToLineTitle: "Перейти к строке",
  untitledTrack: "Без названия",
  lrclibSearching: "Поиск в LRCLIB…",
  lrclibEmpty: "В LRCLIB ничего не найдено",
  lrclibError: "Не удалось подключиться к LRCLIB",
  lrclibInstrumental: "Инструментал (LRCLIB)",
  lrclibNotFound: "Не найден в LRCLIB",
  sepPreparingAudio: "Подготовка аудио…",
  sepDoneWebgpu: "Готово (WebGPU)",
  sepDoneBandpass: "Band-Pass (без WebGPU)",
  sepBandpassFallback: "WebGPU недоступен, используется фильтр Band-Pass",
  sepWorkerError: "Ошибка Web Worker при разделении вокала",
  sepPreparingGraph: "Подготовка WebGPU…",
  sepModelReady: "Модель готова (WebGPU)",
  asrPreparing: "Подготовка TinyASR…",
  asrPreparingWebgpu: "Подготовка TinyASR (WebGPU)…",
  asrLoadingWasm: "Загрузка TinyASR WASM…",
  asrUnpackingModel: "Распаковка модели TinyASR…",
  asrPreparingAudio: "Подготовка аудио (16 кГц)…",
  asrLoadFailed: "Не удалось загрузить модель TinyASR",
  asrStartFailed: "Не удалось запустить TinyASR",
  langAuto: "Авто (по тексту / Русский)",
  langEn: "English",
  langRu: "Русский",
  langUk: "Українська",
};

const MESSAGES: Record<Locale, Record<MessageKey, string>> = { en: EN, ru: RU };

let currentLocale: Locale = readInitialLocale();

function readInitialLocale(): Locale {
  try {
    if (typeof localStorage !== "undefined") {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "en" || saved === "ru") return saved;
    }
  } catch {
    // ignore storage restrictions
  }
  return "en";
}

export function getLocale(): Locale {
  return currentLocale;
}

export function setLocale(locale: Locale): void {
  currentLocale = locale;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORAGE_KEY, locale);
    }
  } catch {
    // ignore storage restrictions
  }
  if (typeof document !== "undefined") {
    document.documentElement.lang = locale;
  }
}

export function t(key: MessageKey, locale: Locale = currentLocale): string {
  return MESSAGES[locale][key];
}

function pluralRu(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

export function formatLinesCount(
  n: number,
  locale: Locale = currentLocale,
): string {
  if (locale === "ru") {
    return `${n} ${pluralRu(n, "строка", "строки", "строк")}`;
  }
  return `${n} ${n === 1 ? "line" : "lines"}`;
}

export function formatWordsCount(
  n: number,
  locale: Locale = currentLocale,
): string {
  if (locale === "ru") {
    return `${n} ${pluralRu(n, "слово", "слова", "слов")}`;
  }
  return `${n} ${n === 1 ? "word" : "words"}`;
}

export function formatMb(mb: number, locale: Locale = currentLocale): string {
  return locale === "ru" ? `${mb.toFixed(1)} МБ` : `${mb.toFixed(1)} MB`;
}

export function formatSec(sec: number, locale: Locale = currentLocale): string {
  return locale === "ru" ? `${sec.toFixed(1)}с` : `${sec.toFixed(1)}s`;
}

export function formatOffset(
  sec: number,
  locale: Locale = currentLocale,
): string {
  const sign = sec >= 0 ? "+" : "";
  const unit = locale === "ru" ? "с" : "s";
  return `${sign}${sec.toFixed(2)}${unit}`;
}

export function formatMatchSummary(
  lineCount: number,
  pct: number,
  locale: Locale = currentLocale,
): string {
  const lines = formatLinesCount(lineCount, locale);
  return locale === "ru"
    ? `${lines}, совпадение ${pct}%`
    : `${lines}, ${pct}% match`;
}

export function formatFetchError(
  url: string,
  status: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Не удалось загрузить ${url} (HTTP ${status})`
    : `Failed to fetch ${url} (HTTP ${status})`;
}

export function formatSepLoadingModel(
  sizeLabel: string,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Загрузка модели (${sizeLabel})…`
    : `Loading model (${sizeLabel})…`;
}

export function formatSepLoadingProgress(
  loadedMb: number,
  totalMb: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Загрузка модели: ${loadedMb.toFixed(1)} / ${totalMb.toFixed(1)} МБ`
    : `Loading model: ${loadedMb.toFixed(1)} / ${totalMb.toFixed(1)} MB`;
}

export function formatSepDemixing(
  pct: number,
  doneChunks: number,
  totalChunks: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Выделение вокала… ${pct}% (${doneChunks}/${totalChunks})`
    : `Extracting vocals… ${pct}% (${doneChunks}/${totalChunks})`;
}

export function formatAsrDownloading(
  loadedMb: number,
  totalMb: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Загрузка речевой модели: ${loadedMb.toFixed(1)} / ${totalMb.toFixed(1)} МБ`
    : `Loading speech model: ${loadedMb.toFixed(1)} / ${totalMb.toFixed(1)} MB`;
}

export function formatAsrPass1Start(
  langName: string,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Проход 1/2 (${langName}, контекст)…`
    : `Pass 1/2 (${langName}, context)…`;
}

export function formatAsrPass1Progress(
  pct: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Проход 1/2 (общий контекст)… ${pct}%`
    : `Pass 1/2 (global context)… ${pct}%`;
}

export function formatAsrPass2Progress(
  winIdx: number,
  totalWindows: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Проход 2/2 (уточнение по окнам ${winIdx}/${totalWindows})…`
    : `Pass 2/2 (refining windows ${winIdx}/${totalWindows})…`;
}

export function formatAsrStart(
  langName: string,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Распознавание (${langName})…`
    : `Recognizing (${langName})…`;
}

export function formatAsrProgress(
  pct: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Распознавание и тайминги… ${pct}%`
    : `Recognizing & timing… ${pct}%`;
}

export function formatAsrEncodingProgress(
  pct: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Анализ вокала (WebGPU)… ${pct}%`
    : `Encoding vocals (WebGPU)… ${pct}%`;
}

export function formatAsrAligningProgress(
  pct: number,
  locale: Locale = currentLocale,
): string {
  return locale === "ru"
    ? `Привязка текста (WebGPU)… ${pct}%`
    : `Aligning lyrics (WebGPU)… ${pct}%`;
}
