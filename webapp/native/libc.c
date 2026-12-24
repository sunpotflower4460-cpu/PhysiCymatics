// PUT-IN / EMERGED / CLAIM-TIER / FLOORS: none (byte copies, no physics).
// libc.c — the two symbols clang may still emit in freestanding mode.
typedef unsigned long size_t;
__attribute__((no_builtin)) void *memset(void *d, int c, size_t n) { unsigned char *p = d; while (n--) *p++ = (unsigned char)c; return d; }
__attribute__((no_builtin)) void *memcpy(void *d, const void *s, size_t n) { unsigned char *p = d; const unsigned char *q = s; while (n--) *p++ = *q++; return d; }
