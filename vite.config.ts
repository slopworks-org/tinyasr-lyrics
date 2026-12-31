import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const rootDir = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  base: process.env.VITE_BASE ?? "./",
  resolve: {
    alias: {
      // Replace onnxruntime-web (~28 MB WASM) with a minimal shim: vocal
      // separation runs on our standalone WebGPU WGSL runner instead.
      "onnxruntime-web": path.resolve(rootDir, "src/ort-shim.ts"),
    },
  },
  server: {
    port: 5173,
  },
  preview: {
    port: 4173,
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "web-audio-separation"],
  },
});
