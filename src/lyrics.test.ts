import { describe, expect, test } from "bun:test";
import { alignLyricsToAsr, cleanLyricsLine, phoneticKey } from "./align";
import {
  buildLyricLines,
  exportLrc,
  exportSrt,
  formatClock,
  formatLrcTime,
} from "./lyrics";

describe("lyrics formatting and export", () => {
  test("formats timestamps and clocks", () => {
    expect(formatClock(85.6)).toBe("01:25");
    expect(formatLrcTime(4.39)).toBe("00:04.39");
  });

  test("builds lines and exports LRC and SRT", () => {
    const { lines } = buildLyricLines(
      [
        { text: "Hello", start: 1.0, end: 1.4 },
        { text: "world", start: 1.5, end: 1.9 },
        { text: "Again", start: 5.0, end: 5.4 },
      ],
      10,
    );
    expect(lines).toHaveLength(2);
    expect(exportLrc(lines, { title: "Demo" })).toContain(
      "[00:01.00]Hello world",
    );
    expect(exportLrc(lines, { enhanced: true })).toContain("<00:01.50>world");
    expect(exportSrt(lines)).toContain("00:00:01,000 -->");
  });
});

describe("lyrics alignment", () => {
  test("maps Cyrillic and Latin words to a shared phonetic key", () => {
    expect(phoneticKey("веб")).toBe(phoneticKey("web"));
  });

  test("aligns user lyrics to ASR words", () => {
    const res = alignLyricsToAsr(
      "Детка\nЯ хочу чтобы ты разделась",
      [
        { id: 0, text: "детка", start: 4.4, end: 4.8 },
        { id: 1, text: "я", start: 5.6, end: 5.8 },
        { id: 2, text: "хочу", start: 5.8, end: 6.1 },
        { id: 3, text: "чтобы", start: 6.1, end: 6.4 },
        { id: 4, text: "ты", start: 6.4, end: 6.6 },
        { id: 5, text: "разделась", start: 6.6, end: 7.2 },
      ],
      10,
    );
    expect(res.lines).toHaveLength(2);
    expect(res.matchRate).toBeGreaterThan(0.8);
    expect(res.lines[0]?.start).toBeCloseTo(4.4, 1);
  });

  test("strips bracket metadata and short ad-libs while preserving long sung parentheticals", () => {
    expect(cleanLyricsLine("[Припев]")).toBe("");
    expect(
      cleanLyricsLine("Ой, да в пизду (Е) — не пересобрать уже [x2]"),
    ).toBe("Ой, да в пизду — не пересобрать уже");
    expect(cleanLyricsLine("Похоронный марш (Пау), кроличья нора (Р-ра)")).toBe(
      "Похоронный марш, кроличья нора",
    );
    expect(
      cleanLyricsLine(
        "(And you know) you know I think about it now and then (uh-huh)",
      ),
    ).toBe("(And you know) you know I think about it now and then");
    expect(
      cleanLyricsLine(
        "Если IKEA уйдёт, то наш дом (Всем нашим, всем нашим, всем городам)",
      ),
    ).toBe(
      "Если IKEA уйдёт, то наш дом (Всем нашим, всем нашим, всем городам)",
    );
  });
});
