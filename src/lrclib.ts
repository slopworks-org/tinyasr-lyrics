import type { AudioTrackMeta } from "./audio-meta";

const LRCLIB_API = "https://lrclib.net/api";

export interface LrclibRecord {
  id: number;
  name?: string;
  trackName: string;
  artistName: string;
  albumName?: string;
  duration: number;
  instrumental: boolean;
  plainLyrics: string | null;
  syncedLyrics: string | null;
}

export interface LrclibCandidate {
  id: number;
  trackName: string;
  artistName: string;
  albumName: string;
  duration: number;
  instrumental: boolean;
  plainText: string;
  hasSynced: boolean;
  score: number;
}

export interface LrclibAutoResult {
  best: LrclibCandidate | null;
  candidates: LrclibCandidate[];
  queryUsed: string;
  instrumentalOnly: boolean;
}

const LRC_LINE_TAG_RE =
  /\[(?:\d{1,2}:\d{2}(?:[.:]\d{1,3})?|[a-z]{2}:[^\]]*)\]|<\d{1,2}:\d{2}(?:[.:]\d{1,3})?>/gi;

export function extractPlainLyrics(record: LrclibRecord): string {
  const plain = (record.plainLyrics || "").trim();
  if (plain) return plain;

  const synced = (record.syncedLyrics || "").trim();
  if (!synced) return "";

  return synced
    .split(/\r?\n/)
    .map((line) => line.replace(LRC_LINE_TAG_RE, "").trim())
    .filter(Boolean)
    .join("\n");
}

function tokenize(s: string): string[] {
  return s
    .toLowerCase()
    .replace(/ё/g, "е")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

function tokenOverlap(a: string, b: string): number {
  const ta = tokenize(a);
  const tb = tokenize(b);
  if (!ta.length || !tb.length) return 0;
  const setB = new Set(tb);
  let hits = 0;
  for (const w of ta) {
    if (setB.has(w)) hits++;
  }
  return (2 * hits) / (ta.length + tb.length);
}

function scoreCandidate(
  record: LrclibRecord,
  plainText: string,
  target: {
    artist?: string | undefined;
    title?: string | undefined;
    query?: string | undefined;
    durationSec?: number | null | undefined;
  },
): number {
  let score = 0;

  if (target.title) {
    score += tokenOverlap(target.title, record.trackName) * 45;
  }
  if (target.artist) {
    score += tokenOverlap(target.artist, record.artistName) * 35;
  }
  if (!target.title && !target.artist && target.query) {
    score +=
      tokenOverlap(target.query, `${record.artistName} ${record.trackName}`) *
      70;
  } else if (target.query) {
    // Also reward swapped "Title - Artist" filenames via combined overlap
    score = Math.max(
      score,
      tokenOverlap(target.query, `${record.artistName} ${record.trackName}`) *
        68,
    );
  }

  if (target.durationSec && target.durationSec > 0 && record.duration > 0) {
    const diff = Math.abs(record.duration - target.durationSec);
    if (diff <= 2.5) score += 35;
    else if (diff <= 6) score += 24;
    else if (diff <= 12) score += 10;
    else if (diff <= 25) score -= 12;
    else score -= 35;
  }

  // Prefer entries that have non-trivial lyrics and synced metadata
  const lineCount = plainText.split(/\r?\n/).filter((l) => l.trim()).length;
  if (lineCount >= 4) score += 6;
  if (record.plainLyrics) score += 3;
  if (record.syncedLyrics) score += 2;

  return score;
}

async function fetchJson<T>(
  url: string,
  signal?: AbortSignal,
): Promise<T | null> {
  const res = await fetch(url, signal ? { signal } : undefined);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`LRCLIB HTTP ${res.status}`);
  return (await res.json()) as T;
}

function normalizeRecords(
  records: LrclibRecord[],
  target: {
    artist?: string | undefined;
    title?: string | undefined;
    query?: string | undefined;
    durationSec?: number | null | undefined;
  },
): { candidates: LrclibCandidate[]; instrumentalOnly: boolean } {
  const seen = new Set<number>();
  const out: LrclibCandidate[] = [];
  let sawInstrumental = false;

  for (const r of records) {
    if (!r || typeof r.id !== "number" || seen.has(r.id)) continue;
    seen.add(r.id);
    if (r.instrumental) {
      sawInstrumental = true;
      continue;
    }
    const plainText = extractPlainLyrics(r);
    if (!plainText) continue;

    out.push({
      id: r.id,
      trackName: r.trackName || r.name || "",
      artistName: r.artistName || "",
      albumName: r.albumName || "",
      duration: Number(r.duration) || 0,
      instrumental: false,
      plainText,
      hasSynced: Boolean(r.syncedLyrics && r.syncedLyrics.trim()),
      score: scoreCandidate(r, plainText, target),
    });
  }

  out.sort((a, b) => b.score - a.score);
  return {
    candidates: out,
    instrumentalOnly: out.length === 0 && sawInstrumental,
  };
}

export async function searchLrclib(
  query: string,
  durationSec?: number | null,
  signal?: AbortSignal,
): Promise<LrclibCandidate[]> {
  const q = query.trim();
  if (!q) return [];
  const params = new URLSearchParams({ q });
  const raw = await fetchJson<LrclibRecord[]>(
    `${LRCLIB_API}/search?${params.toString()}`,
    signal,
  );
  if (!Array.isArray(raw)) return [];
  return normalizeRecords(raw, { query: q, durationSec }).candidates;
}

export async function autoLookupLrclib(
  meta: AudioTrackMeta,
  signal?: AbortSignal,
): Promise<LrclibAutoResult> {
  const queryUsed =
    meta.query || [meta.artist, meta.title].filter(Boolean).join(" ").trim();
  if (!queryUsed) {
    return {
      best: null,
      candidates: [],
      queryUsed: "",
      instrumentalOnly: false,
    };
  }

  const collected: LrclibRecord[] = [];

  // 1 & 2. Run exact /api/get and structured /api/search in parallel when artist + title exist
  if (meta.artist && meta.title) {
    const tasks: Promise<void>[] = [];

    if (meta.durationSec && meta.durationSec > 0) {
      const getParams = new URLSearchParams({
        artist_name: meta.artist,
        track_name: meta.title,
        duration: String(Math.round(meta.durationSec)),
      });
      if (meta.album) getParams.set("album_name", meta.album);
      tasks.push(
        fetchJson<LrclibRecord>(
          `${LRCLIB_API}/get?${getParams.toString()}`,
          signal,
        )
          .then((exact) => {
            if (exact) collected.push(exact);
          })
          .catch((err) => {
            if ((err as Error)?.name === "AbortError") throw err;
          }),
      );
    }

    const searchParams = new URLSearchParams({
      artist_name: meta.artist,
      track_name: meta.title,
    });
    tasks.push(
      fetchJson<LrclibRecord[]>(
        `${LRCLIB_API}/search?${searchParams.toString()}`,
        signal,
      )
        .then((rows) => {
          if (Array.isArray(rows)) collected.push(...rows);
        })
        .catch((err) => {
          if ((err as Error)?.name === "AbortError") throw err;
        }),
    );

    await Promise.all(tasks);
  }

  // 3. Free-text fallback (covers swapped "Title - Artist" filenames or missing artist tag)
  if (collected.length === 0) {
    const params = new URLSearchParams({ q: queryUsed });
    const rows = await fetchJson<LrclibRecord[]>(
      `${LRCLIB_API}/search?${params.toString()}`,
      signal,
    );
    if (Array.isArray(rows)) collected.push(...rows);
  }

  // 4. Title-only fallback when combined query returned nothing
  if (
    collected.length === 0 &&
    meta.title &&
    meta.title.toLowerCase() !== queryUsed.toLowerCase()
  ) {
    const params = new URLSearchParams({ q: meta.title });
    const rows = await fetchJson<LrclibRecord[]>(
      `${LRCLIB_API}/search?${params.toString()}`,
      signal,
    );
    if (Array.isArray(rows)) collected.push(...rows);
  }

  const { candidates, instrumentalOnly } = normalizeRecords(collected, {
    artist: meta.artist,
    title: meta.title,
    query: queryUsed,
    durationSec: meta.durationSec,
  });

  // Require confident match before auto-filling so voice memos / unrelated tracks stay blind
  let best: LrclibCandidate | null = null;
  if (candidates.length > 0) {
    const top = candidates[0];
    const durDiff =
      meta.durationSec && top.duration
        ? Math.abs(top.duration - meta.durationSec)
        : null;
    const durOk = durDiff === null || durDiff <= 15;
    // When artist is known, prevent auto-filling a different artist's song with the same title
    let artistOk = true;
    if (meta.artist) {
      const directArtist = tokenOverlap(meta.artist, top.artistName);
      const swappedArtist = tokenOverlap(meta.artist, top.trackName);
      artistOk = directArtist > 0 || swappedArtist > 0;
    }
    if (durOk && artistOk && top.score >= 45) {
      best = top;
    }
  }

  return { best, candidates, queryUsed, instrumentalOnly };
}
