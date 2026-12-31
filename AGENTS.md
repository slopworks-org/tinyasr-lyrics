# tinyasr-lyrics

Check command: `bun run check`.

## Invariants

- **100% client-side:** never bundle `onnxruntime-web` (aliased to `src/ort-shim.ts` in `vite.config.ts`) and keep all model/WASM assets self-hosted under `public/`.
- **Firefox WebGPU (`naga`) compatibility:** never pass `ptr<storage, ...>` as WGSL function parameters in `src/umdx-webgpu.ts`, and gate `shader-f16` strictly behind `adapter.features.has("shader-f16")`.
- **Subpath-safe assets:** resolve all `public/` asset URLs via `import.meta.env.BASE_URL` so GitHub Pages subpath deploys (`/tinyasr-lyrics/`) and local dev (`/`) both work.
- **No `SharedArrayBuffer` dependency:** keep ASR and separation single-threaded per worker so GitHub Pages works without custom `COOP`/`COEP` headers.

### Definition of done

- **English only** across code, comments, docs, commits, issues, and PRs (except localization).
- **Branching & PRs:** never commit to `main` or merge locally; branch off `origin/main` as `<type>/<short-task>` (`fix/`, `feat/`, `refactor/`, `chore/`), one cohesive change per PR, squash-merge on GitHub.
- **PR title & commits:** conventional commit with a required scope (enforced by `.github/workflows/pr-title.yml`; add new scopes there) and zero AI attribution in commits, PR title, or PR body.
- **Before opening:** `bun run check` green, then open the PR and report its URL.
