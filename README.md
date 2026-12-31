# TinyASR Lyrics

Client-side browser app for generating word-level lyric timestamps (`.lrc`, enhanced `.lrc`, `.srt`) from audio files. Everything runs locally in the browser (~25 MB total static assets, no backend):

- **Vocal separation:** quantized `UVR-MDX-NET-Voc_FT` (`4.3 MB`) running off-thread in a Web Worker via custom tiled WebGPU WGSL shaders, with an automatic Band-Pass fallback when WebGPU is unavailable.
- **Speech recognition & timing:** ultra-compressed multilingual TinyASR (`20.3 MB`, English / Russian / Ukrainian) running in single-threaded WASM SIMD with optional two-pass guided decoding when lyrics are provided.
- **Auto lyrics lookup:** reads embedded audio tags (ID3v2/v1, MP4/M4A, FLAC, OGG) or filename + duration and fetches plain lyrics from [LRCLIB](https://lrclib.net) directly from the browser, with manual search and fallback to fully offline mode.

Live site: **https://lyrics.slopworks.org/**

## Development

Requires [Bun](https://bun.sh) `>= 1.5.0`. Model and WASM binaries are stored in the [`models-v1`](https://github.com/slopworks-org/tinyasr-lyrics/releases/tag/models-v1) GitHub Release and downloaded automatically with SHA-256 verification on `bun run dev` (or explicitly via `bun run fetch:models`).

```bash
bun install
bun run dev
```

Run the full check gate (typecheck, lint, format check, unused code, tests) and production build:

```bash
bun run check
bun run fetch:models
bun run build -- --require-models
```

## License

`AGPL-3.0-or-later` — see [LICENSE](LICENSE).
