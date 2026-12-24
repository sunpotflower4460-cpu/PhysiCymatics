// load.ts — instantiate an embedded wasm kernel synchronously.
// Sizes above 4 KB may not be compiled synchronously on a browser main thread,
// so kernels are only ever used inside Workers (and in Node tests).
export type Kernel = Record<string, (...a: number[]) => number> & { memory: WebAssembly.Memory }

export function loadKernel(base64: string): Kernel {
  const bin = atob(base64)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports as unknown as Kernel
}
