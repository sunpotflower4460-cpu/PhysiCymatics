// mem.h — tiny freestanding support for the wasm kernels (bump allocator).
#pragma once
#include <wasm_simd128.h>
#define EXPORT __attribute__((visibility("default")))
#define ABS __builtin_fabs
#define SQRT __builtin_sqrt
extern unsigned char __heap_base;
static unsigned long heap;
static void mem_reset(void) { heap = ((unsigned long)&__heap_base + 15) & ~15ul; }
static void *alloc(unsigned long bytes) {
  unsigned long p = heap; heap = (heap + bytes + 15) & ~15ul;
  unsigned long have = __builtin_wasm_memory_size(0) * 65536ul;
  if (heap > have) {
    if (__builtin_wasm_memory_grow(0, (heap - have + 65535) / 65536) == (unsigned long)-1) __builtin_trap();
  }
  __builtin_memset((void *)p, 0, bytes);
  return (void *)p;
}
static double *dalloc(unsigned long n) { return (double *)alloc(n * 8); }
