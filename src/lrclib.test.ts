import { describe, expect, test } from "bun:test";
import { extractPlainLyrics } from "./lrclib";

describe("extractPlainLyrics", () => {
  test("prefers plainLyrics when present", () => {
    const out = extractPlainLyrics({
      id: 1,
      trackName: "Song",
      artistName: "Artist",
      duration: 90,
      instrumental: false,
      plainLyrics: "Line one\nLine two\n",
      syncedLyrics: "[00:01.00] Line one\n[00:03.00] Line two",
    });
    expect(out).toBe("Line one\nLine two");
  });

  test("strips LRC timestamps when only syncedLyrics exists", () => {
    const out = extractPlainLyrics({
      id: 2,
      trackName: "Song",
      artistName: "Artist",
      duration: 90,
      instrumental: false,
      plainLyrics: null,
      syncedLyrics: "[00:04.39] First line\n[00:08.42] <00:08.42> Second line",
    });
    expect(out).toBe("First line\nSecond line");
  });
});
