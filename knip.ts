import type { KnipConfig } from "knip";

const config: KnipConfig = {
  entry: [
    // Loaded via <script type="module"> in index.html, Web Worker URL, and Vite alias.
    "src/main.ts",
    "src/separator-worker.ts",
    "src/ort-shim.ts",
    "src/**/*.test.ts",
  ],
  project: ["src/**/*.ts"],
};

export default config;
