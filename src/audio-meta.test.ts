import { describe, expect, test } from "bun:test";
import { parseFileNameMeta } from "./audio-meta";

describe("parseFileNameMeta", () => {
  test("splits artist and title from standard filename", () => {
    expect(parseFileNameMeta("slavagm - Детка.mp3")).toEqual({
      artist: "slavagm",
      title: "Детка",
      query: "slavagm Детка",
    });
  });

  test("strips stem suffixes, track numbers, and video noise", () => {
    expect(parseFileNameMeta("01. slavagm - Детка - вокал.mp3")).toEqual({
      artist: "slavagm",
      title: "Детка",
      query: "slavagm Детка",
    });

    expect(
      parseFileNameMeta("Artist - Track Name (Official Video) [HQ].m4a"),
    ).toEqual({
      artist: "Artist",
      title: "Track Name",
      query: "Artist Track Name",
    });
  });

  test("replaces underscores when filename has no spaces", () => {
    expect(parseFileNameMeta("my_song_title.wav")).toEqual({
      artist: "",
      title: "my song title",
      query: "my song title",
    });
  });
});
