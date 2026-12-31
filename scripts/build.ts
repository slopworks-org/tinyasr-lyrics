import { cp, rm } from "node:fs/promises";
import path from "node:path";
import type { BunPlugin } from "bun";
import { MODEL_ASSETS } from "./fetch-models.ts";

const rootDir = path.resolve(import.meta.dir, "..");
const ortShimPath = path.join(rootDir, "src/ort-shim.ts");

// Replace onnxruntime-web (~28 MB WASM) with a minimal shim: vocal separation
// runs on our standalone WebGPU WGSL runner instead.
const ortShimPlugin: BunPlugin = {
  name: "ort-shim",
  setup(build) {
    build.onResolve({ filter: /^onnxruntime-web$/ }, () => ({
      path: ortShimPath,
    }));
  },
};

export async function buildApp(options?: {
  minify?: boolean;
  requireModels?: boolean;
}): Promise<void> {
  const minify = options?.minify ?? true;
  const distDir = path.join(rootDir, "dist");

  if (options?.requireModels) {
    for (const asset of MODEL_ASSETS) {
      if (!(await Bun.file(path.join(rootDir, asset.dest)).exists())) {
        throw new Error(
          `Missing model asset ${asset.dest}. Run "bun run fetch:models" first.`,
        );
      }
    }
  }

  await rm(distDir, { recursive: true, force: true });

  const workerBuild = await Bun.build({
    entrypoints: [path.join(rootDir, "src/separator-worker.ts")],
    outdir: distDir,
    naming: "separator-worker-[hash].[ext]",
    target: "browser",
    format: "esm",
    minify,
    plugins: [ortShimPlugin],
  });
  if (!workerBuild.success || workerBuild.outputs.length === 0) {
    for (const log of workerBuild.logs) console.error(log);
    throw new Error("Separator worker build failed");
  }
  const workerFile = path.basename(workerBuild.outputs[0].path);

  const asrWorkerBuild = await Bun.build({
    entrypoints: [path.join(rootDir, "src/tinyasr-worker.ts")],
    outdir: distDir,
    naming: "tinyasr-worker-[hash].[ext]",
    target: "browser",
    format: "esm",
    minify,
    plugins: [ortShimPlugin],
  });
  if (!asrWorkerBuild.success || asrWorkerBuild.outputs.length === 0) {
    for (const log of asrWorkerBuild.logs) console.error(log);
    throw new Error("TinyASR worker build failed");
  }
  const asrWorkerFile = path.basename(asrWorkerBuild.outputs[0].path);

  const appBuild = await Bun.build({
    entrypoints: [path.join(rootDir, "index.html")],
    outdir: distDir,
    target: "browser",
    format: "esm",
    splitting: true,
    minify,
    define: {
      SEPARATOR_WORKER_FILE: JSON.stringify(workerFile),
      TINYASR_WORKER_FILE: JSON.stringify(asrWorkerFile),
    },
    plugins: [ortShimPlugin],
  });
  if (!appBuild.success) {
    for (const log of appBuild.logs) console.error(log);
    throw new Error("App bundle build failed");
  }

  await cp(path.join(rootDir, "public"), distDir, { recursive: true });

  if (import.meta.main) {
    for (const out of [
      ...appBuild.outputs,
      ...workerBuild.outputs,
      ...asrWorkerBuild.outputs,
    ]) {
      const rel = path.relative(rootDir, out.path);
      console.log(`${rel}  ${(out.size / 1024).toFixed(1)} kB`);
    }
  }
}

if (import.meta.main) {
  const requireModels = process.argv.includes("--require-models");
  await buildApp({ minify: true, requireModels });
}
