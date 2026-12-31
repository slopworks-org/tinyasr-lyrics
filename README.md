# TinyASR Lyrics

Browser LRC generator for line- and word-level lyrics sync: **[lyrics.slopworks.org](https://lyrics.slopworks.org/)**

Drop an audio file (MP3, M4A, FLAC, WAV, OGG) and get standard `.lrc`, word-timed enhanced `.lrc`, or `.srt` subtitles right on your device, with no backend and no audio uploads. It reads embedded tags or the filename and track length to look up plain lyrics on [LRCLIB](https://lrclib.net); you can also search LRCLIB, paste or load your own text, or transcribe straight from the vocals.

Everything runs client-side in Web Workers. Custom WebGPU WGSL shaders handle vocal separation with a quantized 4.3 MB `UVR-MDX-NET-Voc_FT` model (falling back to a band-pass filter without WebGPU), while TinyASR (20.3 MB) runs speech recognition in WebAssembly SIMD to timestamp every word in English, Russian, or Ukrainian. When lyrics are provided, a second pass aligns them directly to the vocals. Play the track back with a live word cursor, nudge the timing offset if needed, and export.

## Development

Needs [Bun](https://bun.sh) 1.5+. Model weights and WASM binaries (~26 MB) live in the [`models-v1`](https://github.com/slopworks-org/tinyasr-lyrics/releases/tag/models-v1) release rather than Git; `bun run dev` fetches and verifies them on first run.

```bash
bun install
bun run dev     # http://127.0.0.1:5173
bun run check   # typecheck, lint, format, knip, tests
```

## License

`AGPL-3.0-or-later` — see [LICENSE](LICENSE).
