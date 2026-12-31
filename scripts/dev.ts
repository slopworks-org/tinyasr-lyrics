import { watch } from "node:fs";
import path from "node:path";
import { buildApp } from "./build.ts";
import { ensureModels } from "./fetch-models.ts";

const rootDir = path.resolve(import.meta.dir, "..");
const distDir = path.join(rootDir, "dist");
const port = Number(process.env.PORT ?? 5173);

await ensureModels();
await buildApp({ minify: false });

let rebuildTimer: ReturnType<typeof setTimeout> | null = null;
const scheduleRebuild = () => {
  if (rebuildTimer) clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(async () => {
    const t0 = performance.now();
    try {
      await buildApp({ minify: false });
      console.log(`Rebuilt in ${(performance.now() - t0).toFixed(0)} ms`);
    } catch (err) {
      console.error(err);
    }
  }, 50);
};

watch(path.join(rootDir, "src"), { recursive: true }, scheduleRebuild);
watch(path.join(rootDir, "index.html"), scheduleRebuild);

const MIME_BY_EXT: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".gz": "application/gzip",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".txt": "text/plain; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
};

const server = Bun.serve({
  hostname: "127.0.0.1",
  port,
  async fetch(req) {
    const pathname = decodeURIComponent(new URL(req.url).pathname);
    const rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    const resolved = path.resolve(distDir, rel);
    if (!resolved.startsWith(distDir + path.sep) && resolved !== distDir) {
      return new Response("Forbidden", { status: 403 });
    }
    const file = Bun.file(resolved);
    if (!(await file.exists())) {
      return new Response("Not Found", { status: 404 });
    }
    const ext = path.extname(resolved).toLowerCase();
    const contentType = MIME_BY_EXT[ext] ?? file.type;
    return new Response(file, {
      headers: {
        "Content-Type": contentType,
        "Cache-Control": "no-store",
      },
    });
  },
});

console.log(`Dev server ready at ${server.url}`);
