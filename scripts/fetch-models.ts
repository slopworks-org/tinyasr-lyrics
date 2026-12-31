import { mkdir, rename } from "node:fs/promises";
import path from "node:path";

const RELEASE_BASE =
  "https://github.com/slopworks-org/tinyasr-lyrics/releases/download/models-v1";

export interface ModelAsset {
  dest: string;
  file: string;
  sha256: string;
}

export const MODEL_ASSETS: ModelAsset[] = [
  {
    dest: "public/models/always_vad.onnx.gz",
    file: "always_vad.onnx.gz",
    sha256: "c0e9fefad7177e19b0d51513ded1b7cd0dc7f9f27517c7592e18a1465e135298",
  },
  {
    dest: "public/models/tinyasr_en_ru_uk.pack.gz",
    file: "tinyasr_en_ru_uk.pack.gz",
    sha256: "6f5b73543851ef6f4e6a44eb0f9f29c918aa5e19c2036e7f0d133ea9a058e5a5",
  },
  {
    dest: "public/models/mdx1_9703_u1.umdx.gz",
    file: "mdx1_9703_u1.umdx.gz",
    sha256: "f847edb44d51d5c44634bec0986d44d5ac75bcd04a160142e0425e388426cd35",
  },
  {
    dest: "public/tinyasr/tinyasr-relaxed.oz.wasm",
    file: "tinyasr-relaxed.oz.wasm",
    sha256: "5a93aeca17f7bdf74b8ef8ce7025370c449ed05e76a60bf9569e83093f4d0688",
  },
  {
    dest: "public/tinyasr/tinyasr.oz.wasm",
    file: "tinyasr.oz.wasm",
    sha256: "6a4543b71bf32aa227e11e394a013c7d1ea6ab7dac547d4106cb4f44bfb70dea",
  },
];

async function sha256File(filePath: string): Promise<string | null> {
  const f = Bun.file(filePath);
  if (!(await f.exists())) return null;
  const hasher = new Bun.CryptoHasher("sha256");
  hasher.update(await f.bytes());
  return hasher.digest("hex");
}

export async function ensureModels(): Promise<void> {
  for (const asset of MODEL_ASSETS) {
    const existing = await sha256File(asset.dest);
    if (existing === asset.sha256) continue;

    await mkdir(path.dirname(asset.dest), { recursive: true });
    const url = `${RELEASE_BASE}/${asset.file}`;
    console.log(`Downloading ${asset.file}…`);
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to download ${url} (HTTP ${res.status})`);
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    const hasher = new Bun.CryptoHasher("sha256");
    hasher.update(bytes);
    const got = hasher.digest("hex");
    if (got !== asset.sha256) {
      throw new Error(
        `SHA-256 mismatch for ${asset.file}: expected ${asset.sha256}, got ${got}`,
      );
    }
    const tmp = `${asset.dest}.tmp`;
    await Bun.write(tmp, bytes);
    await rename(tmp, asset.dest);
    console.log(
      `Verified ${asset.dest} (${(bytes.byteLength / 1e6).toFixed(2)} MB)`,
    );
  }
}

if (import.meta.main) {
  await ensureModels();
}
