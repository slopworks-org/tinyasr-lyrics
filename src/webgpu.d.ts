// Minimal WebGPU ambient types so TypeScript compiles cleanly with zero extra devDeps
interface GPUBuffer {
  readonly size: number;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  mapAsync(mode: number): Promise<void>;
  destroy(): void;
}
type GPUBufferUsageFlags = number;
interface GPUShaderModule {}
interface GPUBindGroupLayout {}
interface GPUPipelineLayout {}
interface GPUComputePipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}
interface GPUBindGroup {}
interface GPUComputePassEncoder {
  setPipeline(pipeline: GPUComputePipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface GPUCommandBuffer {}
interface GPUCommandEncoder {
  beginComputePass(): GPUComputePassEncoder;
  copyBufferToBuffer(
    src: GPUBuffer,
    srcOffset: number,
    dst: GPUBuffer,
    dstOffset: number,
    size: number,
  ): void;
  finish(): GPUCommandBuffer;
}
interface GPUQueue {
  writeBuffer(
    buffer: GPUBuffer,
    bufferOffset: number,
    data: BufferSource,
    dataOffset?: number,
    size?: number,
  ): void;
  submit(commandBuffers: GPUCommandBuffer[]): void;
  onSubmittedWorkDone(): Promise<void>;
}
interface GPUDevice {
  readonly queue: GPUQueue;
  createBuffer(descriptor: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): GPUBuffer;
  createShaderModule(descriptor: { code: string }): GPUShaderModule;
  createBindGroupLayout(descriptor: {
    entries: {
      binding: number;
      visibility: number;
      buffer?: { type?: "uniform" | "storage" | "read-only-storage" };
    }[];
  }): GPUBindGroupLayout;
  createPipelineLayout(descriptor: {
    bindGroupLayouts: GPUBindGroupLayout[];
  }): GPUPipelineLayout;
  createComputePipeline(descriptor: {
    layout: "auto" | GPUPipelineLayout;
    compute: { module: GPUShaderModule; entryPoint: string };
  }): GPUComputePipeline;
  createComputePipelineAsync(descriptor: {
    layout: "auto" | GPUPipelineLayout;
    compute: { module: GPUShaderModule; entryPoint: string };
  }): Promise<GPUComputePipeline>;
  createBindGroup(descriptor: {
    layout: GPUBindGroupLayout;
    entries: { binding: number; resource: { buffer: GPUBuffer } }[];
  }): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
}
interface GPUAdapterInfo {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}
interface GPUAdapter {
  readonly features: { has(feature: string): boolean };
  readonly info?: GPUAdapterInfo;
  readonly limits: {
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
    maxComputeWorkgroupStorageSize: number;
    maxComputeInvocationsPerWorkgroup: number;
  };
  requestDevice(descriptor?: {
    requiredFeatures?: string[];
    requiredLimits?: Record<string, number>;
  }): Promise<GPUDevice>;
}
interface GPU {
  requestAdapter(options?: {
    powerPreference?: string;
  }): Promise<GPUAdapter | null>;
}
interface Navigator {
  readonly gpu: GPU;
}
declare const GPUBufferUsage: {
  readonly MAP_READ: number;
  readonly COPY_SRC: number;
  readonly COPY_DST: number;
  readonly UNIFORM: number;
  readonly STORAGE: number;
};
declare const GPUMapMode: {
  readonly READ: number;
};
declare const GPUShaderStage: {
  readonly COMPUTE: number;
};
declare const SEPARATOR_WORKER_FILE: string | undefined;
declare const TINYASR_WORKER_FILE: string | undefined;
