import { describe, expect, test } from "bun:test";
import {
  formatLinesCount,
  formatMatchSummary,
  formatMb,
  formatOffset,
  formatWordsCount,
  getLocale,
  t,
} from "./i18n";

describe("i18n", () => {
  test("defaults to English locale", () => {
    expect(getLocale()).toBe("en");
    expect(t("runBtn")).toBe("Generate timings");
    expect(t("runBtn", "ru")).toBe("Получить тайминги");
  });

  test("formats English and Russian plurals and units", () => {
    expect(formatLinesCount(1, "en")).toBe("1 line");
    expect(formatLinesCount(39, "en")).toBe("39 lines");
    expect(formatLinesCount(1, "ru")).toBe("1 строка");
    expect(formatLinesCount(3, "ru")).toBe("3 строки");
    expect(formatLinesCount(39, "ru")).toBe("39 строк");

    expect(formatWordsCount(1, "en")).toBe("1 word");
    expect(formatWordsCount(203, "en")).toBe("203 words");
    expect(formatWordsCount(203, "ru")).toBe("203 слова");

    expect(formatMb(4.31, "en")).toBe("4.3 MB");
    expect(formatMb(4.31, "ru")).toBe("4.3 МБ");
    expect(formatOffset(0, "en")).toBe("+0.00s");
    expect(formatOffset(-0.15, "ru")).toBe("-0.15с");
    expect(formatMatchSummary(39, 95, "en")).toBe("39 lines, 95% match");
  });
});
