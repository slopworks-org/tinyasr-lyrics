/**
 * Reconstructs Astra's compact packed TinyASR TZF3 model in ~6 ms in the browser,
 * plus 0-byte script-based EN/RU/UK language detection from supplied lyrics.
 */

export function restoreTZF3(b: Uint8Array): Uint8Array {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const u = (i: number) => v.getUint32(i, true);
  const out = new Uint8Array(u(0));
  const half = new Uint16Array(out.buffer, 0, out.length >>> 1);
  const end = 16 + u(4);
  let h = end;
  let w = h + u(8);
  let s = w + u(12);
  let o = 0;

  for (let p = 16; p < end; p += 14) {
    const n = u(p);
    const k = u(p + 4);
    const z = u(p + 8);
    const m = v.getInt16(p + 12, true);
    out.set(b.subarray(h, h + n), o);
    o += n;
    h += n;
    out.set(b.subarray(w, w + k), o);
    o += k;
    w += k;
    if (m < 0) {
      out.set(b.subarray(s, s + 2 * z), o);
      s += 2 * z;
    } else {
      for (let j = o >>> 1, e = j + z; j < e; j++) {
        half[j] = m + (b[s++] << 6);
      }
    }
    o += 2 * z;
  }

  out.set(b.subarray(h, end + u(8)), o);
  if (s !== b.length || o + end + u(8) - h !== out.length) {
    throw new Error("Invalid packed TinyASR model");
  }
  return out;
}

export function pickLangFromLyrics(text: string): "ru" | "en" | "uk" | null {
  const count = (re: RegExp) => (text.match(re) || []).length;
  const latin = count(/[a-z]/gi);
  const cyr = count(/[а-яёіїєґ]/gi);
  if (latin + cyr < 10) return null;
  if (latin > cyr * 1.3) return "en";
  if (cyr > latin * 1.3) {
    const ua = count(/[іїєґ]/gi);
    const ru = count(/[ыэёъ]/gi);
    if (ua > ru) return "uk";
    if (ru > ua) return "ru";
  }
  return null;
}
