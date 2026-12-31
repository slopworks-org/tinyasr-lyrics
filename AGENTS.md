# tinyasr-lyrics

Check command: `bun run check`.

## Invariants

- **100% client-side:** never bundle `onnxruntime-web` (aliased to `src/ort-shim.ts` in `scripts/build.ts`). Model and WASM binaries live in the `models-v1` GitHub Release (downloaded and SHA-256 verified by `bun run fetch:models`), never committed to Git.
- **Firefox WebGPU (`naga`) compatibility:** never pass `ptr<storage, ...>` as WGSL function parameters in `src/umdx-webgpu.ts`, and gate `shader-f16` strictly behind `adapter.features.has("shader-f16")`.
- **Base-URL-safe assets:** resolve all runtime asset URLs (`models/`, `tinyasr/`, `separator-worker.js`) via `resolveAssetUrl` (`document.baseURI`) so both `lyrics.slopworks.org` (`/`) and subpath deploys work.
- **No `SharedArrayBuffer` dependency:** keep ASR and separation single-threaded per worker so GitHub Pages works without custom `COOP`/`COEP` headers.

### Definition of done

- **English only** across code, comments, docs, commits, issues, and PRs (except localization).
- **Branching & PRs:** never commit to `main` or merge locally; branch off `origin/main` as `<type>/<short-task>` (`fix/`, `feat/`, `refactor/`, `chore/`), one cohesive change per PR, squash-merge on GitHub.
- **PR title & commits:** conventional commit with a required scope (enforced by `.github/workflows/pr-title.yml`; add new scopes there) and zero AI attribution in commits, PR title, or PR body.
- **Before opening:** `bun run check` green, then open the PR and report its URL.
