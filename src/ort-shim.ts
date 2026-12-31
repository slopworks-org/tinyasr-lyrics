/**
 * Zero-byte shim replacing `onnxruntime-web` (28 MB WASM + 120 KB JS).
 * `web-audio-separation` only needs `Tensor` to wrap the STFT Float32Array
 * passed to our custom 5-shader WebGPU runner (`UmdxWebGpuRunner`).
 */
export class Tensor {
  readonly type: string;
  readonly data: Float32Array;
  readonly dims: readonly number[];
  constructor(type: string, data: Float32Array, dims: readonly number[]) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

export const env = {
  versions: { web: "0.0.0" },
  wasm: { wasmPaths: "", numThreads: 1 },
};

export const InferenceSession = {
  create: async () => {
    throw new Error(
      "ONNX Runtime removed — using native WebGPU UmdxWebGpuRunner",
    );
  },
};
