export interface AudioTrackMeta {
  title: string;
  artist: string;
  album: string;
  durationSec: number | null;
  fromTags: boolean;
  query: string;
}

interface RawTags {
  title: string;
  artist: string;
  album: string;
}

function readSyncSafe32(view: DataView, offset: number): number {
  return (
    ((view.getUint8(offset) & 0x7f) << 21) |
    ((view.getUint8(offset + 1) & 0x7f) << 14) |
    ((view.getUint8(offset + 2) & 0x7f) << 7) |
    (view.getUint8(offset + 3) & 0x7f)
  );
}

function readAscii(bytes: Uint8Array, start: number, len: number): string {
  let out = "";
  const end = Math.min(bytes.length, start + len);
  for (let i = start; i < end; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function decodeId3Text(bytes: Uint8Array): string {
  if (!bytes.length) return "";
  const enc = bytes[0];
  let payload = bytes.subarray(1);
  if (!payload.length) return "";

  try {
    let raw = "";
    if (enc === 3) {
      while (payload.length > 0 && payload[payload.length - 1] === 0) {
        payload = payload.subarray(0, payload.length - 1);
      }
      raw = new TextDecoder("utf-8").decode(payload);
    } else if (enc === 1) {
      // UTF-16 with BOM: never strip single 0x00 bytes before decoding (high byte of ASCII in UTF-16LE!)
      let body = payload;
      let label: "utf-16le" | "utf-16be" = "utf-16le";
      if (payload.length >= 2 && payload[0] === 0xff && payload[1] === 0xfe) {
        body = payload.subarray(2);
        label = "utf-16le";
      } else if (
        payload.length >= 2 &&
        payload[0] === 0xfe &&
        payload[1] === 0xff
      ) {
        body = payload.subarray(2);
        label = "utf-16be";
      }
      if (body.length % 2 === 1) body = body.subarray(0, body.length - 1);
      raw = new TextDecoder(label).decode(body);
    } else if (enc === 2) {
      let body = payload;
      if (body.length % 2 === 1) body = body.subarray(0, body.length - 1);
      raw = new TextDecoder("utf-16be").decode(body);
    } else {
      while (payload.length > 0 && payload[payload.length - 1] === 0) {
        payload = payload.subarray(0, payload.length - 1);
      }
      // ISO-8859-1 (enc === 0); try UTF-8 first if valid multibyte, else latin1
      try {
        raw = new TextDecoder("utf-8", { fatal: true }).decode(payload);
      } catch {
        raw = new TextDecoder("iso-8859-1").decode(payload);
      }
    }
    return raw.replace(/\0+/g, " ").trim();
  } catch {
    return "";
  }
}

function isValidFrameId(id: string): boolean {
  if (id.length !== 4) return false;
  for (let i = 0; i < 4; i++) {
    const c = id.charCodeAt(i);
    if (!((c >= 65 && c <= 90) || (c >= 48 && c <= 57))) return false;
  }
  return true;
}

async function parseId3v2(
  file: File,
  headBytes: Uint8Array,
): Promise<RawTags | null> {
  if (headBytes.length < 10) return null;
  if (headBytes[0] !== 0x49 || headBytes[1] !== 0x44 || headBytes[2] !== 0x33)
    return null;

  const version = headBytes[3];
  const flags = headBytes[5];
  const view0 = new DataView(
    headBytes.buffer,
    headBytes.byteOffset,
    headBytes.byteLength,
  );
  const tagSize = readSyncSafe32(view0, 6);
  const totalBytes = Math.min(file.size, 10 + tagSize, 8 * 1024 * 1024);

  const buf =
    totalBytes <= headBytes.length
      ? headBytes.buffer.slice(
          headBytes.byteOffset,
          headBytes.byteOffset + totalBytes,
        )
      : await file.slice(0, totalBytes).arrayBuffer();
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);

  let pos = 10;
  // Skip extended header if present
  if ((flags & 0x40) !== 0 && pos + 4 <= bytes.length) {
    const extSize =
      version === 4 ? readSyncSafe32(view, pos) : view.getUint32(pos, false);
    pos += version === 4 ? extSize : extSize + 4;
  }

  const tags: RawTags = { title: "", artist: "", album: "" };
  const limit = Math.min(bytes.length, 10 + tagSize);

  if (version === 2) {
    while (pos + 6 <= limit) {
      const id = readAscii(bytes, pos, 3);
      if (id === "\0\0\0") break;
      const size =
        (bytes[pos + 3] << 16) | (bytes[pos + 4] << 8) | bytes[pos + 5];
      pos += 6;
      if (size <= 0 || pos + size > limit) break;
      if (id === "TT2" || id === "TP1" || id === "TAL") {
        const val = decodeId3Text(bytes.subarray(pos, pos + size));
        if (id === "TT2" && !tags.title) tags.title = val;
        if (id === "TP1" && !tags.artist) tags.artist = val;
        if (id === "TAL" && !tags.album) tags.album = val;
      }
      pos += size;
    }
    return tags.title || tags.artist ? tags : null;
  }

  while (pos + 10 <= limit) {
    const id = readAscii(bytes, pos, 4);
    if (!isValidFrameId(id)) break;

    let size =
      version === 4
        ? readSyncSafe32(view, pos + 4)
        : view.getUint32(pos + 4, false);
    // Fallback for v2.4 files written with non-syncsafe frame sizes
    if (version === 4 && size > 127) {
      const nextPos = pos + 10 + size;
      if (
        nextPos + 4 <= limit &&
        bytes[nextPos] !== 0 &&
        !isValidFrameId(readAscii(bytes, nextPos, 4))
      ) {
        const rawSize = view.getUint32(pos + 4, false);
        const altPos = pos + 10 + rawSize;
        if (
          altPos <= limit &&
          (altPos === limit ||
            bytes[altPos] === 0 ||
            isValidFrameId(readAscii(bytes, altPos, 4)))
        ) {
          size = rawSize;
        }
      }
    }

    pos += 10;
    if (size <= 0 || pos + size > limit) break;

    if (id === "TIT2" || id === "TPE1" || id === "TPE2" || id === "TALB") {
      const val = decodeId3Text(bytes.subarray(pos, pos + size));
      if (id === "TIT2" && !tags.title) tags.title = val;
      if (id === "TPE1" && !tags.artist) tags.artist = val;
      if (id === "TPE2" && !tags.artist) tags.artist = val;
      if (id === "TALB" && !tags.album) tags.album = val;
    }
    pos += size;
  }

  return tags.title || tags.artist ? tags : null;
}

async function parseId3v1(file: File): Promise<RawTags | null> {
  if (file.size < 128) return null;
  const bytes = new Uint8Array(
    await file.slice(file.size - 128, file.size).arrayBuffer(),
  );
  if (readAscii(bytes, 0, 3) !== "TAG") return null;

  const decodeField = (start: number, len: number): string => {
    let end = start + len;
    while (end > start && (bytes[end - 1] === 0 || bytes[end - 1] === 32))
      end--;
    const slice = bytes.subarray(start, end);
    if (!slice.length) return "";
    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(slice).trim();
    } catch {
      try {
        return new TextDecoder("windows-1251").decode(slice).trim();
      } catch {
        return new TextDecoder("iso-8859-1").decode(slice).trim();
      }
    }
  };

  const title = decodeField(3, 30);
  const artist = decodeField(33, 30);
  const album = decodeField(63, 30);
  return title || artist ? { title, artist, album } : null;
}

function parseVorbisCommentBlock(
  bytes: Uint8Array,
  start: number,
  end: number,
): RawTags | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = start;
  if (pos + 4 > end) return null;
  const vendorLen = view.getUint32(pos, true);
  pos += 4 + vendorLen;
  if (pos + 4 > end) return null;
  const count = view.getUint32(pos, true);
  pos += 4;

  const decoder = new TextDecoder("utf-8");
  const tags: RawTags = { title: "", artist: "", album: "" };

  for (let i = 0; i < count && pos + 4 <= end; i++) {
    const len = view.getUint32(pos, true);
    pos += 4;
    if (pos + len > end) break;
    const entry = decoder.decode(bytes.subarray(pos, pos + len));
    pos += len;
    const eq = entry.indexOf("=");
    if (eq === -1) continue;
    const key = entry.slice(0, eq).toUpperCase();
    const val = entry.slice(eq + 1).trim();
    if (!val) continue;
    if (key === "TITLE" && !tags.title) tags.title = val;
    else if (key === "ARTIST" && !tags.artist) tags.artist = val;
    else if (key === "ALBUMARTIST" && !tags.artist) tags.artist = val;
    else if (key === "ALBUM" && !tags.album) tags.album = val;
  }

  return tags.title || tags.artist ? tags : null;
}

async function parseFlac(
  file: File,
  headBytes: Uint8Array,
): Promise<RawTags | null> {
  if (headBytes.length < 8 || readAscii(headBytes, 0, 4) !== "fLaC")
    return null;

  let offset = 4;
  for (let guard = 0; guard < 64 && offset + 4 <= file.size; guard++) {
    const hdr = new Uint8Array(
      await file.slice(offset, offset + 4).arrayBuffer(),
    );
    const isLast = (hdr[0] & 0x80) !== 0;
    const blockType = hdr[0] & 0x7f;
    const blockLen = (hdr[1] << 16) | (hdr[2] << 8) | hdr[3];
    offset += 4;

    if (blockType === 4 && blockLen > 0 && blockLen < 2 * 1024 * 1024) {
      const body = new Uint8Array(
        await file.slice(offset, offset + blockLen).arrayBuffer(),
      );
      return parseVorbisCommentBlock(body, 0, body.length);
    }
    offset += blockLen;
    if (isLast) break;
  }
  return null;
}

async function parseOgg(
  file: File,
  headBytes: Uint8Array,
): Promise<RawTags | null> {
  if (headBytes.length < 16 || readAscii(headBytes, 0, 4) !== "OggS")
    return null;
  const bytes = new Uint8Array(
    await file.slice(0, Math.min(file.size, 65536)).arrayBuffer(),
  );

  // Look for "\x03vorbis" or "OpusTags"
  for (let i = 0; i < bytes.length - 8; i++) {
    if (
      bytes[i] === 0x03 &&
      bytes[i + 1] === 0x76 &&
      bytes[i + 2] === 0x6f &&
      bytes[i + 3] === 0x72 &&
      bytes[i + 4] === 0x62 &&
      bytes[i + 5] === 0x69 &&
      bytes[i + 6] === 0x73
    ) {
      return parseVorbisCommentBlock(bytes, i + 7, bytes.length);
    }
    if (
      bytes[i] === 0x4f &&
      bytes[i + 1] === 0x70 &&
      bytes[i + 2] === 0x75 &&
      bytes[i + 3] === 0x73 &&
      bytes[i + 4] === 0x54 &&
      bytes[i + 5] === 0x61 &&
      bytes[i + 6] === 0x67 &&
      bytes[i + 7] === 0x73
    ) {
      return parseVorbisCommentBlock(bytes, i + 8, bytes.length);
    }
  }
  return null;
}

function parseMp4Ilst(
  bytes: Uint8Array,
  start: number,
  end: number,
  tags: RawTags,
) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const decoder = new TextDecoder("utf-8");
  let pos = start;
  while (pos + 8 <= end) {
    const size = view.getUint32(pos, false);
    if (size < 8 || pos + size > end) break;
    const type = readAscii(bytes, pos + 4, 4);

    // Search for child "data" atom inside item box
    let sub = pos + 8;
    const itemEnd = pos + size;
    while (sub + 16 <= itemEnd) {
      const subSize = view.getUint32(sub, false);
      if (subSize < 16 || sub + subSize > itemEnd) break;
      if (readAscii(bytes, sub + 4, 4) === "data") {
        const val = decoder
          .decode(bytes.subarray(sub + 16, sub + subSize))
          .replace(/\0+/g, "")
          .trim();
        if (val) {
          if (type === "\xa9nam" && !tags.title) tags.title = val;
          else if (type === "\xa9ART" && !tags.artist) tags.artist = val;
          else if (type === "aART" && !tags.artist) tags.artist = val;
          else if (type === "\xa9alb" && !tags.album) tags.album = val;
        }
        break;
      }
      sub += subSize;
    }
    pos += size;
  }
}

function walkMp4Boxes(
  bytes: Uint8Array,
  start: number,
  end: number,
  tags: RawTags,
  depth = 0,
) {
  if (depth > 6) return;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = start;
  while (pos + 8 <= end) {
    const size = view.getUint32(pos, false);
    if (size < 8 || pos + size > end) break;
    const type = readAscii(bytes, pos + 4, 4);
    const boxEnd = pos + size;

    if (type === "ilst") {
      parseMp4Ilst(bytes, pos + 8, boxEnd, tags);
    } else if (type === "moov" || type === "udta") {
      walkMp4Boxes(bytes, pos + 8, boxEnd, tags, depth + 1);
    } else if (type === "meta") {
      // FullBox: 4-byte version/flags after 8-byte header
      walkMp4Boxes(bytes, pos + 12, boxEnd, tags, depth + 1);
    }
    pos = boxEnd;
  }
}

async function parseMp4(
  file: File,
  headBytes: Uint8Array,
): Promise<RawTags | null> {
  if (headBytes.length < 12 || readAscii(headBytes, 4, 4) !== "ftyp")
    return null;

  // Walk top-level atoms to locate moov (can be at start or end of file)
  let offset = 0;
  for (let guard = 0; guard < 64 && offset + 8 <= file.size; guard++) {
    const hdrBuf = await file.slice(offset, offset + 16).arrayBuffer();
    const hdrView = new DataView(hdrBuf);
    const hdrBytes = new Uint8Array(hdrBuf);
    let size = hdrView.getUint32(0, false);
    const type = readAscii(hdrBytes, 4, 4);
    if (size === 1 && hdrBuf.byteLength >= 16) {
      size = Number(hdrView.getBigUint64(8, false));
    } else if (size === 0) {
      size = file.size - offset;
    }
    if (size < 8) break;

    if (type === "moov" && size <= 8 * 1024 * 1024) {
      const moovBytes = new Uint8Array(
        await file.slice(offset, offset + size).arrayBuffer(),
      );
      const tags: RawTags = { title: "", artist: "", album: "" };
      walkMp4Boxes(moovBytes, 0, moovBytes.length, tags);
      return tags.title || tags.artist ? tags : null;
    }
    offset += size;
  }
  return null;
}

const NOISE_PARENS_RE =
  /\s*[[(](?:official\s*(?:music\s*)?(?:video|audio|lyric(?:s)?|visualizer)|lyric(?:s)?\s*video|audio|hq|hd|4k|320\s*kbps|explicit|clean|remaster(?:ed)?(?:\s*\d{4})?|prod\.?[^\])]*|feat\.?[^\])]*|ft\.?[^\])]*)[\])]\s*/gi;

const STEM_SUFFIX_RE =
  /\s*[-–—_]\s*(?:вокал|vocals?|минус|музыка|instrumental|acapella|акапелла)\s*$/i;

export function parseFileNameMeta(fileName: string): {
  artist: string;
  title: string;
  query: string;
} {
  let base = fileName.replace(/\.[^.]+$/, "").trim();
  // Replace underscores with spaces if filename uses underscore separators
  if (!base.includes(" ") && base.includes("_")) {
    base = base.replace(/_+/g, " ");
  }
  // Remove leading track numbers ("01. ", "01 - ", "1) ")
  base = base.replace(/^\d{1,3}\s*(?:[.)]|[-–—])\s+/, "");
  // Remove trailing stem labels like "- вокал", "- vocals"
  base = base.replace(STEM_SUFFIX_RE, "");
  // Strip common YouTube/rip tags in parentheses/brackets
  base = base.replace(NOISE_PARENS_RE, " ").replace(/\s+/g, " ").trim();

  const parts = base
    .split(/\s+[-–—]\s+/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length >= 2) {
    const artist = parts[0];
    const title = parts.slice(1).join(" - ").replace(STEM_SUFFIX_RE, "").trim();
    return { artist, title, query: `${artist} ${title}`.trim() };
  }
  return { artist: "", title: base, query: base };
}

function readAudioDuration(
  file: File,
  timeoutMs = 2500,
): Promise<number | null> {
  return new Promise((resolve) => {
    const audio = document.createElement("audio");
    const url = URL.createObjectURL(file);
    let settled = false;

    const finish = (dur: number | null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      audio.removeAttribute("src");
      audio.load();
      URL.revokeObjectURL(url);
      resolve(dur);
    };

    const timer = setTimeout(() => finish(null), timeoutMs);
    audio.preload = "metadata";
    audio.addEventListener(
      "loadedmetadata",
      () => {
        const d = audio.duration;
        finish(Number.isFinite(d) && d > 0 ? d : null);
      },
      { once: true },
    );
    audio.addEventListener("error", () => finish(null), { once: true });
    audio.src = url;
  });
}

export async function extractAudioMetadata(
  file: File,
): Promise<AudioTrackMeta> {
  const headPromise = file.slice(0, Math.min(file.size, 65536)).arrayBuffer();
  const durPromise = readAudioDuration(file);

  let tags: RawTags | null = null;
  try {
    const headBytes = new Uint8Array(await headPromise);
    tags =
      (await parseId3v2(file, headBytes)) ||
      (await parseMp4(file, headBytes)) ||
      (await parseFlac(file, headBytes)) ||
      (await parseOgg(file, headBytes)) ||
      (await parseId3v1(file));
  } catch {
    tags = null;
  }

  const durationSec = await durPromise;
  const fromName = parseFileNameMeta(file.name);

  const title = (tags?.title || fromName.title).trim();
  const artist = (tags?.artist || fromName.artist).trim();
  const album = (tags?.album || "").trim();
  const fromTags = Boolean(tags && (tags.title || tags.artist));
  const query =
    [artist, title].filter(Boolean).join(" ").trim() || fromName.query;

  return { title, artist, album, durationSec, fromTags, query };
}
