import type { KnipConfig } from "knip";

const config: KnipConfig = {
  entry: [
    // Loaded via <script type="module"> in index.html, standalone worker build, and Bun build alias.
    "src/main.ts",
    "src/separator-worker.ts",
    "src/tinyasr-worker.ts",
    "src/ort-shim.ts",
    "src/**/*.test.ts",
  ],
  project: ["src/**/*.ts", "scripts/**/*.ts"],
};

export default config;
