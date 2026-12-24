// dish.c — water in a round dish shaken by an arbitrary sound (wasm).
//
// PUT-IN     : the equations of reference/listen_dish.py: Craig-Sulem expansion
//              to third order in a vertical cylinder of finite depth, no flow
//              through wall and floor, water line pinned at the wall, static
//              meniscus. a(t) = vertical acceleration of the dish = the sound.
//              State = amplitudes of the dish's own free oscillations (the exact
//              linear solutions, built by src/listen/dish.ts); weak ambient
//              ripples are added by the host.
// EMERGED    : whether and where the surface moves, its frequency and shape.
//              No shape, wave number or f/2 is written anywhere.
// CLAIM-TIER : measured (within the model); judged by reference/listen_dish.py.
// FLOORS     : water line pinned at every amplitude; |slope| << 1 (the run stops
//              with a flag); linear stepping below LINSLOPE.
//
// A field is f(r,th) = sum over m >= 0 of Re-parts c_mi T_mi(r) e^{im th}, with
// orthonormal weights sum_i w_i = 1. Grids are stored [th][r].
#include "mem.h"

#ifdef DOUBLE
typedef double R;
#else
typedef float R;
#endif
typedef R V __attribute__((vector_size(16)));
#define VL ((int)(16 / sizeof(R)))
#define AT(p, o) (*(V *)((p) + (o)))
#define INL static inline __attribute__((always_inline))
INL V sp(R a) { V v; for (int i = 0; i < VL; i++) v[i] = a; return v; }
INL R hsum(V v) { R s = 0; for (int i = 0; i < VL; i++) s += v[i]; return s; }

typedef struct { R *r, *i; } C;
static int NR, NT, NM, NC, GRID;               // radii, angles, angular orders, modes
static int *OFF;                               // first mode of order m (NM + 1 entries)
static int *LO, VS;                            // order m vanishes (to rounding) inside radius LO[m]
// radial tables, one row of NR per mode: height, potential, vertical velocity, laplacian
enum { TH, THR, THT, TP, TPR, TPT, TW, TL, NTAB };
static R *TAB[NTAB], *W, *GMAX, *DR;           // DR: drive coupling per order, n x n blocks
static double *TIN, *DRV, *PRB, stat[8], DT, SR;
static R *twr, *twi, *FS, *HSM, *DHSM, *ACC;
static R *E[6];                                // propagators over dt/2 and dt
static C U, Q, k1u, k1q, k2u, k2q, k3u, k3q, au, aq, wu, wq, c1, c2, c3, c4, S1, S2;
static C G1, G2, G3, G4, G5, X1;               // grids of field pairs
static int prbi, prbn;
#define PRBN 4096
static double maxslope;

static C cx(int n) { C c; c.r = (R *)alloc(n*sizeof(R)); c.i = (R *)alloc(n*sizeof(R)); return c; }

EXPORT double *dish_init(int nr, int nt, int nm, int nc, int nn) { // nn = sum n_m^2
  mem_reset(); NR = nr; NT = nt; NM = nm; NC = nc; GRID = nr*nt;
  OFF = (int *)alloc((nm + 1)*sizeof(int)); LO = (int *)alloc((nm + 1)*sizeof(int));
  for (int j = 0; j < NTAB; j++) TAB[j] = (R *)alloc(nc*nr*sizeof(R));
  W = (R *)alloc(nr*sizeof(R)); HSM = (R *)alloc(nr*sizeof(R)); DHSM = (R *)alloc(nr*sizeof(R));
  int np = (nc + VL + 3) & ~3;
  GMAX = (R *)alloc(np*sizeof(R)); FS = (R *)alloc(np*sizeof(R)); DR = (R *)alloc((nn + 4)*sizeof(R));
  twr = (R *)alloc(nt*sizeof(R)); twi = (R *)alloc(nt*sizeof(R));
  for (int j = 0; j < 6; j++) E[j] = (R *)alloc(np*sizeof(R));
  C *s[] = {&U, &Q, &k1u, &k1q, &k2u, &k2q, &k3u, &k3q, &au, &aq, &wu, &wq, &c1, &c2, &c3, &c4};
  for (int j = 0; j < 16; j++) *s[j] = cx(np);
  S1 = cx(nr); S2 = cx(nr);
  C *g[] = {&G1, &G2, &G3, &G4, &G5, &X1};
  for (int j = 0; j < 6; j++) *g[j] = cx(GRID);
  // host tables as doubles: offsets, w, cos, sin, hs, dhs, gmax, fs, 6 propagators, drive, radial
  TIN = dalloc((nm + 1) + 3*nr + 2*nt + 8*nc + nn + NTAB*nc*nr);
  DRV = dalloc(4096); PRB = dalloc(PRBN); prbi = prbn = 0; stat[3] = 0;
  return TIN;
}
static const double *take(const double *p, R *to, int n) { for (int i = 0; i < n; i++) to[i] = (R)p[i]; return p + n; }
EXPORT void dish_tables(double dt, double s_over_rho, int nn) {
  DT = dt; SR = s_over_rho; const double *p = TIN;
  for (int m = 0; m <= NM; m++) OFF[m] = (int)*p++;
  p = take(p, W, NR); p = take(p, twr, NT); p = take(p, twi, NT); p = take(p, HSM, NR); p = take(p, DHSM, NR);
  p = take(p, GMAX, NC); p = take(p, FS, NC);
  for (int j = 0; j < 6; j++) p = take(p, E[j], NC);
  p = take(p, DR, nn);
  for (int j = 0; j < NTAB; j++) p = take(p, TAB[j], NC*NR);
  // J_m(kr) ~ r^m: near the centre high orders are below the last digit of every sum
  const double tiny = sizeof(R) == 4 ? 1e-9 : 1e-18;
  for (int m = 0; m < NM; m++) {
    int lo = NR;
    for (int j = 0; j < NTAB; j++) {
      const R *t = TAB[j] + OFF[m]*NR; const int n = OFF[m + 1] - OFF[m]; double mx = 0;
      for (int i = 0; i < n*NR; i++) if (ABS((double)t[i]) > mx) mx = ABS((double)t[i]);
      for (int i = 0; i < n; i++) for (int v = 0; v < lo; v++) if (ABS((double)t[i*NR + v]) > tiny*mx) lo = v;
    }
    LO[m] = lo/VL*VL;
  }
}
EXPORT double *dish_drive(void) { return DRV; }
EXPORT double *dish_probe(void) { return PRB; }
EXPORT int dish_probe_n(void) { return prbn; }
EXPORT void dish_probe_set(int i) { prbi = i; prbn = 0; }
EXPORT R *dish_ur(void) { return U.r; }
EXPORT R *dish_ui(void) { return U.i; }
EXPORT R *dish_qr(void) { return Q.r; }
EXPORT R *dish_qi(void) { return Q.i; }
EXPORT double *dish_stat(void) { return stat; }

// ---------------------------------------------------------------------------
// Fourier transform along the angle, one SIMD row of NR radii at a time
// (Stockham, radix 4/3/2; NT = 2^a 3^b). x is destroyed; result in the return.
INL void bf4(const R *xr, const R *xi, R *yr, R *yi, int s, int m, R sg) {
  const int d = s*m*NR; const V J = sp(sg);
  for (int p = 0; p < m; p++) {
    V a1 = sp(twr[p*s]), b1 = sp(sg*twi[p*s]), a2 = sp(twr[2*p*s % NT]), b2 = sp(sg*twi[2*p*s % NT]);
    V a3 = sp(twr[3*p*s % NT]), b3 = sp(sg*twi[3*p*s % NT]);
    const R *ur = xr + s*p*NR, *ui = xi + s*p*NR; R *vr = yr + 4*s*p*NR, *vi = yi + 4*s*p*NR; const int e = s*NR;
    for (int v = 0; v < e; v += VL) {
      V ar = AT(ur, v), ai = AT(ui, v), br = AT(ur, v + d), bi = AT(ui, v + d);
      V cr = AT(ur, v + 2*d), ci = AT(ui, v + 2*d), dr = AT(ur, v + 3*d), di = AT(ui, v + 3*d);
      V pr = ar + cr, pi = ai + ci, mr = ar - cr, mi = ai - ci, qr = br + dr, qi = bi + di, jr = J*(di - bi), ji = J*(br - dr);
      AT(vr, v) = pr + qr; AT(vi, v) = pi + qi;
      V xr1 = mr - jr, xi1 = mi - ji, xr2 = pr - qr, xi2 = pi - qi, xr3 = mr + jr, xi3 = mi + ji;
      AT(vr, v + e) = xr1*a1 - xi1*b1; AT(vi, v + e) = xr1*b1 + xi1*a1;
      AT(vr, v + 2*e) = xr2*a2 - xi2*b2; AT(vi, v + 2*e) = xr2*b2 + xi2*a2;
      AT(vr, v + 3*e) = xr3*a3 - xi3*b3; AT(vi, v + 3*e) = xr3*b3 + xi3*a3;
    }
  }
}
INL void bf3(const R *xr, const R *xi, R *yr, R *yi, int s, int m, R sg) {
  const int d = s*m*NR; const V h = sp((R)0.5), q = sp(sg*(R)0.86602540378443864676);
  for (int p = 0; p < m; p++) {
    V a1 = sp(twr[p*s]), b1 = sp(sg*twi[p*s]), a2 = sp(twr[2*p*s % NT]), b2 = sp(sg*twi[2*p*s % NT]);
    const R *ur = xr + s*p*NR, *ui = xi + s*p*NR; R *vr = yr + 3*s*p*NR, *vi = yi + 3*s*p*NR; const int e = s*NR;
    for (int v = 0; v < e; v += VL) {
      V ar = AT(ur, v), ai = AT(ui, v), br = AT(ur, v + d), bi = AT(ui, v + d), cr = AT(ur, v + 2*d), ci = AT(ui, v + 2*d);
      V tr = br + cr, ti = bi + ci, ur0 = ar - h*tr, ui0 = ai - h*ti, wr = q*(bi - ci), wi = -q*(br - cr);
      AT(vr, v) = ar + tr; AT(vi, v) = ai + ti;
      V r1 = ur0 + wr, i1 = ui0 + wi, r2 = ur0 - wr, i2 = ui0 - wi;
      AT(vr, v + e) = r1*a1 - i1*b1; AT(vi, v + e) = r1*b1 + i1*a1;
      AT(vr, v + 2*e) = r2*a2 - i2*b2; AT(vi, v + 2*e) = r2*b2 + i2*a2;
    }
  }
}
INL void bf2(const R *xr, const R *xi, R *yr, R *yi, int s, int m, R sg) {
  const int d = s*m*NR;
  for (int p = 0; p < m; p++) {
    V a1 = sp(twr[p*s]), b1 = sp(sg*twi[p*s]);
    const R *ur = xr + s*p*NR, *ui = xi + s*p*NR; R *vr = yr + 2*s*p*NR, *vi = yi + 2*s*p*NR; const int e = s*NR;
    for (int v = 0; v < e; v += VL) {
      V ar = AT(ur, v), ai = AT(ui, v), br = AT(ur, v + d), bi = AT(ui, v + d), r = ar - br, i = ai - bi;
      AT(vr, v) = ar + br; AT(vi, v) = ai + bi; AT(vr, v + e) = r*a1 - i*b1; AT(vi, v + e) = r*b1 + i*a1;
    }
  }
}
static C fft(C x, C y, R sg) {                  // sg = 1: e^{-i m th}, -1: e^{+i m th}
  int n = NT, s = 1;
  while (n > 1) {
    int f = n % 4 == 0 ? 4 : n % 3 == 0 ? 3 : 2; n /= f;
    if (f == 4) bf4(x.r, x.i, y.r, y.i, s, n, sg); else if (f == 3) bf3(x.r, x.i, y.r, y.i, s, n, sg); else bf2(x.r, x.i, y.r, y.i, s, n, sg);
    s *= f; C t = x; x = y; y = t;
  }
  return x;
}
// radial sum of order m: o += sum_i c_i T_i(r)
INL void rad(const R *restrict t, const R *restrict cr, const R *restrict ci, int n, R *restrict or, R *restrict oi) {
  for (int v = 0; v < NR; v++) or[v] = oi[v] = 0;
  int i = 0;
  for (; i + 3 < n; i += 4) {
    const R *a = t + i*NR, *b = a + NR, *c = b + NR, *d = c + NR;
    V p = sp(cr[i]), q = sp(cr[i + 1]), r = sp(cr[i + 2]), s = sp(cr[i + 3]), w = sp(ci[i]), x = sp(ci[i + 1]), y = sp(ci[i + 2]), z = sp(ci[i + 3]);
    for (int v = VS; v < NR; v += VL) {
      V e = AT(a, v), f = AT(b, v), g = AT(c, v), h = AT(d, v);
      AT(or, v) += (p*e + q*f) + (r*g + s*h); AT(oi, v) += (w*e + x*f) + (y*g + z*h);
    }
  }
  for (; i < n; i++) { const R *a = t + i*NR; V p = sp(cr[i]), q = sp(ci[i]); for (int v = VS; v < NR; v += VL) { AT(or, v) += p*AT(a, v); AT(oi, v) += q*AT(a, v); } }
}
// two real fields A + iB on the grid from their coefficients; rot = 1: multiply the
// second by i (its table holds m T/r, the angular derivative)
static C pair(int ta, C ca, int tb, C cb, int rot, C g, C x) {
  C s = x, o = g;
  for (int j = NM*NR; j < (NT - NM + 1)*NR; j++) s.r[j] = s.i[j] = 0;
  for (int m = 0; m < NM; m++) {
    int o0 = OFF[m], n = OFF[m + 1] - o0; VS = LO[m];
    rad(TAB[ta] + o0*NR, ca.r + o0, ca.i + o0, n, S1.r, S1.i);
    rad(TAB[tb] + o0*NR, cb.r + o0, cb.i + o0, n, S2.r, S2.i);
    R *pr = s.r + m*NR, *pi = s.i + m*NR, *nr = s.r + (NT - m)*NR, *ni = s.i + (NT - m)*NR;
    for (int v = 0; v < NR; v += VL) {
      V ar = AT(S1.r, v), ai = AT(S1.i, v), br = AT(S2.r, v), bi = AT(S2.i, v);
      if (rot) { V t = br; br = -bi; bi = t; }
      AT(pr, v) = ar - bi; AT(pi, v) = ai + br;    // A_m + i B_m
      if (m) { AT(nr, v) = ar + bi; AT(ni, v) = br - ai; }   // conj(A_m) + i conj(B_m)
    }
  }
  return fft(s, o, -1);
}
INL void dots(const R *restrict t, const R *restrict fr, const R *restrict fi, int n, R *restrict or, R *restrict oi, R sg) {
  int i = 0;
  for (; i + 2 < n; i += 3) {                   // three at a time: the sums do not wait for each other
    const R *a = t + i*NR, *b = a + NR, *c = b + NR; V p = sp(0), q = p, r = p, s = p, w = p, x = p;
    for (int v = VS; v < NR; v += VL) {
      V f = AT(fr, v), g = AT(fi, v), e = AT(a, v), h = AT(b, v), k = AT(c, v);
      p += e*f; q += e*g; r += h*f; s += h*g; w += k*f; x += k*g;
    }
    or[i] += sg*hsum(p); oi[i] += sg*hsum(q); or[i + 1] += sg*hsum(r); oi[i + 1] += sg*hsum(s); or[i + 2] += sg*hsum(w); oi[i + 2] += sg*hsum(x);
  }
  for (; i < n; i++) {
    const R *a = t + i*NR; V p = sp(0), q = sp(0);
    for (int v = VS; v < NR; v += VL) { V x = AT(a, v); p += x*AT(fr, v); q += x*AT(fi, v); }
    or[i] += sg*hsum(p); oi[i] += sg*hsum(q);
  }
}
// spectra of the packed pair g (destroyed): order m of A in S1, of B in S2, times w/NT
INL void halves(C z, int m) {
  const R *pr = z.r + m*NR, *pi = z.i + m*NR, *nr = z.r + ((NT - m) % NT)*NR, *ni = z.i + ((NT - m) % NT)*NR;
  const V hf = sp((R)0.5/NT);
  for (int v = 0; v < NR; v += VL) {
    V w = hf*AT(W, v), a = AT(pr, v), b = AT(pi, v), c = AT(nr, v), d = AT(ni, v);
    AT(S1.r, v) = w*(a + c); AT(S1.i, v) = w*(b - d); AT(S2.r, v) = w*(b + d); AT(S2.i, v) = w*(c - a);
  }
}
#define ORD for (int m = 0, o0 = 0, n; m < NM && (o0 = OFF[m], n = OFF[m + 1] - o0, VS = LO[m], 1); m++)
#define MOD _Pragma("clang loop vectorize(assume_safety)") for (int o = 0; o < NC; o++)
#define PTS _Pragma("clang loop vectorize(assume_safety)") for (int o = 0; o < GRID; o++)
static void clear(C c) { MOD c.r[o] = c.i[o] = 0; }

// nonlinear terms + drive: everything outside the exactly solved linear part
static void rhs(C u, C q, R a, C ou, C oq, int nonlinear) {
  clear(oq); clear(ou);
  if (!nonlinear) {
    const R *d = DR;
    ORD {
      for (int i = 0; i < n; i++, d += n) for (int j = 0; j < n; j++) { oq.r[o0 + i] -= a*d[j]*u.r[o0 + j]; oq.i[o0 + i] -= a*d[j]*u.i[o0 + j]; }
    }
    for (int i = 0; i < OFF[1]; i++) oq.r[i] -= a*FS[i];
    return;
  }
  C A = pair(TH, u, TW, q, 0, G1, X1), F1 = A.r == G1.r ? X1 : G1;   // h , W
  C w1 = F1;
  PTS { R h = A.r[o], w = A.i[o]; w1.r[o] = h*w; w1.i[o] = h*h*w; }
  // keep h, W: transform a copy (w1 is overwritten by fft scratch G5)
  C Z = fft(w1, G5, 1);
  clear(c1);
  ORD {
    halves(Z, m);
    dots(TAB[TW] + o0*NR, S1.r, S1.i, n, c1.r + o0, c1.i + o0, 1);
    dots(TAB[TL] + o0*NR, S2.r, S2.i, n, ou.r + o0, ou.i + o0, (R)0.5);
  }
  MOD { ou.r[o] -= c1.r[o]; ou.i[o] -= c1.i[o]; }
  C B1 = pair(TPR, q, TPT, q, 1, G2, w1);          // grad Phi
  C s1 = B1.r == G2.r ? w1 : G2;
  C B2 = pair(THR, u, THT, u, 1, G3, s1);          // grad h
  C s2 = B2.r == G3.r ? s1 : G3;
  C B3 = pair(TW, c1, TL, q, 0, G4, s2);           // D(hW) , lap Phi
  C s3 = B3.r == G4.r ? s2 : G4;
  R s = (R)(0.5*SR); R ms = 0;
  C P1 = s3, P2 = G5;
  for (int t = 0; t < NT; t++) {
    V vm = sp(0);
    for (int v = 0; v < NR; v += VL) {
      int o = t*NR + v;
      V h = AT(A.r, o), w = AT(A.i, o), px = AT(B1.r, o), py = AT(B1.i, o), hx = AT(B2.r, o), hy = AT(B2.i, o), dq = AT(B3.r, o), lp = AT(B3.i, o);
      V g2 = hx*hx + hy*hy;
      AT(P1.r, o) = h*px; AT(P1.i, o) = h*py;
      AT(P2.r, o) = h*dq + (R)0.5*h*h*lp;
      AT(P2.i, o) = (R)0.5*w*w - (R)0.5*(px*px + py*py) - w*(h*lp + dq) - a*h;
      AT(B2.r, o) = s*hx*g2; AT(B2.i, o) = s*hy*g2; AT(B3.r, o) = g2; vm += g2;
    }
    if (!(hsum(vm) < (R)1e30)) { maxslope = 1e30; return; }
    for (int v = 0; v < NR; v++) if (B3.r[t*NR + v] > ms) ms = B3.r[t*NR + v];
  }
  maxslope = SQRT((double)ms);
  C f1 = fft(P1, B3, 1);
  ORD {
    halves(f1, m);
    dots(TAB[TPR] + o0*NR, S1.r, S1.i, n, ou.r + o0, ou.i + o0, 1);
    dots(TAB[TPT] + o0*NR, S2.i, S2.r, n, ou.r + o0, c4.i + o0, 1);  // Re(-i S2) = S2.i
    dots(TAB[TPT] + o0*NR, S2.r, S2.r, n, ou.i + o0, c4.i + o0, -1);
  }
  C f2 = fft(P2, B3, 1);
  ORD {
    halves(f2, m);
    dots(TAB[TW] + o0*NR, S1.r, S1.i, n, ou.r + o0, ou.i + o0, 1);
    dots(TAB[TH] + o0*NR, S2.r, S2.i, n, oq.r + o0, oq.i + o0, 1);
  }
  C f3 = fft(B2, B3, 1);
  ORD {
    halves(f3, m);
    dots(TAB[THR] + o0*NR, S1.r, S1.i, n, oq.r + o0, oq.i + o0, 1);
    dots(TAB[THT] + o0*NR, S2.i, S2.r, n, oq.r + o0, c4.i + o0, 1);
    dots(TAB[THT] + o0*NR, S2.r, S2.r, n, oq.i + o0, c4.i + o0, -1);
  }
  for (int i = 0; i < OFF[1]; i++) { oq.r[i] -= a*FS[i]; oq.i[i] = ou.i[i] = 0; }
}
static void prop(int j, C u, C q, C ou, C oq) {
  const R *c = E[j], *s = E[j + 1], *t = E[j + 2];
  MOD {
    R ur = u.r[o], ui = u.i[o], qr = q.r[o], qi = q.i[o];
    ou.r[o] = c[o]*ur + s[o]*qr; ou.i[o] = c[o]*ui + s[o]*qi;
    oq.r[o] = c[o]*qr - t[o]*ur; oq.i[o] = c[o]*qi - t[o]*ui;
  }
}
static void axpy(C o_, C x, C y, R f) { MOD { o_.r[o] = x.r[o] + f*y.r[o]; o_.i[o] = x.i[o] + f*y.i[o]; } }
// Lawson RK4, as water_steps in water.c
EXPORT int dish_steps(const double *a, int steps, double linslope, double maxok) {
  R d = (R)DT; int nl = 0;
  for (int n = 0; n < steps; n++) {
    double sum = 0;
    for (int o = 0; o < NC; o++) sum += 2*(double)GMAX[o]*(ABS((double)U.r[o]) + ABS((double)U.i[o]));
    nl = !(sum <= linslope);
    R a0 = (R)a[2*n], a1 = (R)a[2*n + 1], a2 = (R)a[2*n + 2];
    rhs(U, Q, a0, k1u, k1q, nl);
    if (nl && !(maxslope < maxok)) { stat[3] = 1; return n; }
    axpy(au, U, k1u, (R)0.5*d); axpy(aq, Q, k1q, (R)0.5*d); prop(0, au, aq, c2, c3);
    rhs(c2, c3, a1, k2u, k2q, nl);
    prop(0, U, Q, wu, wq);
    axpy(au, wu, k2u, (R)0.5*d); axpy(aq, wq, k2q, (R)0.5*d);
    rhs(au, aq, a1, k3u, k3q, nl);
    axpy(au, wu, k3u, d); axpy(aq, wq, k3q, d); prop(0, au, aq, c2, c3);
    axpy(au, U, k1u, d/6); axpy(aq, Q, k1q, d/6); prop(3, au, aq, wu, wq);
    axpy(k2u, k2u, k3u, 1); axpy(k2q, k2q, k3q, 1); prop(0, k2u, k2q, au, aq);
    rhs(c2, c3, a2, k3u, k3q, nl);
    MOD { U.r[o] = wu.r[o] + d/3*au.r[o] + d/6*k3u.r[o]; U.i[o] = wu.i[o] + d/3*au.i[o] + d/6*k3u.i[o];
          Q.r[o] = wq.r[o] + d/3*aq.r[o] + d/6*k3q.r[o]; Q.i[o] = wq.i[o] + d/3*aq.i[o] + d/6*k3q.i[o]; }
    PRB[prbn++ % PRBN] = U.r[prbi];
  }
  stat[4] = nl;
  return steps;
}

// ---------------------------------------------------------------------------
// Reading the state only. height on the grid without the resting meniscus:
static R *hgrid;
EXPORT R *dish_height(void) {
  clear(c4);
  C A = pair(TH, U, TH, c4, 0, G1, X1); hgrid = A.r;
  double s = 0, m = 0;
  for (int t = 0; t < NT; t++) for (int v = 0; v < NR; v++) { double h = A.r[t*NR + v]; s += W[v]*h*h; if (ABS(h) > m) m = ABS(h); }
  stat[1] = SQRT(s/NT); stat[2] = m;
  return A.r;
}
// Light on the floor (PUT-IN and FLOORS: src/listen/caustics.ts). Rays start on a
// square grid of M2 x M2 points; where each lands is interpolated (4 x 4 points,
// third order) from the polar grid. Table per ray: x, y in cells, first radius,
// first angle, 4 radial + 4 angular weights.
static int NRAY, M; static R RC2; static R *RAYW, *RAYX; static int *RAYI; static double *RAYIN; static C PAD_;
EXPORT double *dish_rays(int n, int m) {
  NRAY = n; M = m; RAYIN = dalloc(12*n); RAYW = (R *)alloc(8*n*sizeof(R)); RAYX = (R *)alloc(2*n*sizeof(R)); RAYI = (int *)alloc(2*n*sizeof(int));
  ACC = (R *)alloc(m*m*sizeof(R)); PAD_ = cx((NT + 4)*(NR + 4)); return RAYIN;
}
EXPORT void dish_rays_set(double cells) {                      // cells = dish radius in floor cells
  RC2 = (R)(cells*cells);
  for (int j = 0; j < NRAY; j++) {
    const double *p = RAYIN + 12*j; RAYX[2*j] = (R)p[0]; RAYX[2*j + 1] = (R)p[1]; RAYI[2*j] = (int)p[2]; RAYI[2*j + 1] = (int)p[3];
    for (int i = 0; i < 8; i++) RAYW[8*j + i] = (R)p[4 + i];
  }
}
EXPORT R *dish_light(void) { return ACC; }
EXPORT void dish_dark(void) { for (int i = 0; i < M*M; i++) ACC[i] = 0; }
// depth < 0: rays go straight down (the flat-water reference)
EXPORT void dish_expose(double depth, double cells_per_m, double index) {
  const int w = NR + 4; R smax = 0;
  if (depth >= 0) {
    R *h = dish_height();
    C sc = h == G1.r ? X1 : G1;
    C B = pair(THR, U, THT, U, 1, G2, sc);
    const R ri = (R)(1/index), d = (R)depth, q = (R)cells_per_m;
    for (int t = 0; t < NT; t++) for (int v = 0; v < NR; v++) {
      int o = t*NR + v; R st = B.i[o], g2 = B.r[o]*B.r[o] + st*st, sr = B.r[o] + DHSM[v], e = twr[t], f = -twi[t];
      if (g2 > smax) smax = g2;                                          // the waves alone
      g2 = sr*sr + st*st;
      R m = 1/__builtin_sqrtf((float)(g2 + 1)), a = ri*m - __builtin_sqrtf((float)(1 - ri*ri*(1 - m*m)));
      R s = -a*m*(d + h[o] + HSM[v])/(ri - a*m)*q;
      int j = t*w + v + 2; PAD_.r[j] = s*(sr*e - st*f); PAD_.i[j] = s*(sr*f + st*e);
    }
    for (int t = 0; t < NT; t++) for (int i = 0; i < 2; i++) {        // through the centre
      int a = t*w + 1 - i, b = ((t + NT/2) % NT)*w + 2 + i; PAD_.r[a] = PAD_.r[b]; PAD_.i[a] = PAD_.i[b];
    }
    for (int j = 0; j < 4*w; j++) { PAD_.r[NT*w + j] = PAD_.r[j]; PAD_.i[NT*w + j] = PAD_.i[j]; }
    stat[0] = SQRT((double)smax);
  }
  for (int j = 0; j < NRAY; j++) {
    R u = RAYX[2*j], v = RAYX[2*j + 1];
    if (depth >= 0) {
      const R *c = RAYW + 8*j; int b = RAYI[2*j + 1]*w + RAYI[2*j]; R x = 0, y = 0;
      for (int t = 0; t < 4; t++, b += w) {
        const R *p = PAD_.r + b, *g = PAD_.i + b;
        x += c[4 + t]*(c[0]*p[0] + c[1]*p[1] + c[2]*p[2] + c[3]*p[3]); y += c[4 + t]*(c[0]*g[0] + c[1]*g[1] + c[2]*g[2] + c[3]*g[3]);
      }
      u += x; v += y;
    }
    R du = u - (R)0.5*(M - 1), dv = v - (R)0.5*(M - 1);
    if (!(du*du + dv*dv <= RC2)) continue;                             // hits the wall
    int a = (int)u, b = (int)v; R x = u - a, y = v - b; R *g = ACC + b*M + a;
    g[0] += (1 - x)*(1 - y); g[1] += x*(1 - y); g[M] += (1 - x)*y; g[M + 1] += x*y;
  }
}
