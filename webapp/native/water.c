// water.c — Zhang-Vinals water surface shaken by an arbitrary sound (wasm).
//
// PUT-IN     : the c005 equations (Zhang & Vinals JFM 336:301, quasi-potential,
//              weakly viscous, deep water) in SI units:
//                (dt - 2 nu lap) h   = D Phi + F(h,Phi)
//                (dt - 2 nu lap) Phi = -(g + a(t)) h + (sigma/rho) lap h + G(h,Phi)
//              a(t) = vertical acceleration of the dish = the sound itself.
//              Weak isotropic ambient ripples (equipartition spectrum, rms set
//              by the caller) stand in for the disturbances of a real dish.
// EMERGED    : whether the surface moves, at which wavelength and frequency,
//              and which pattern wins. No angle, wavelength or f/2 is written.
// CLAIM-TIER : measured (within the model); double-precision build checked
//              against reference/listen_water.py, which calls the c005 oracle.
// FLOORS     : periodic square window (no dish wall, no meniscus waves);
//              kh >> 1; |slope| << 1 (breaking / droplets are outside: the run
//              stops with an explicit flag); linear stepping is used while the
//              surface is flatter than LINSLOPE (quadratic terms < 0.1 %).
#include "mem.h"

#ifdef DOUBLE
typedef double R; typedef long long IR;
#else
typedef float R; typedef int IR;
#endif
typedef R V __attribute__((vector_size(16)));
typedef IR I __attribute__((vector_size(16)));
#define VL ((int)(16 / sizeof(R)))
static inline V sp(R a) { V v; for (int i = 0; i < VL; i++) v[i] = a; return v; }

#define PRBN 4096
static int N, NN;
typedef struct { R *r, *i; } C;
#define PAD 48                                  // keeps re and im off the same cache sets
static C T1, T2;                               // fft scratch
static R *twr, *twi;                           // twiddles exp(-2 pi i k/N)
static C H, P;                                 // spectra (index [ky][kx])
static R *KX, *KY, *KA, *K2, *DEAL;
static double DT, GRAV, SR, NU;
// propagators over dt/2 and dt: h' = e(c h + s1 p), p' = e(c p - s2 h)
static R *E1c, *E1s, *E1t, *E2c, *E2s, *E2t;
static double *OM;
static C k1h, k1p, k2h, k2p, k3h, k3p, k4h, k4p, ah, ap;
static C S1, S2, S3, S4, U1, U2, w1h, w1p;
static R *Ph, *ACC;                            // physical height, light on the floor
static double stat[8];                         // max|slope|, rms h, max|h|, flags
static double *INIT, *DRV, *PRB; static int prbi, prbn;

static C calloc2(void) { C c; c.r = (R *)alloc((2 * NN + PAD + 32) * sizeof(R)); c.i = c.r + NN + PAD; return c; }

EXPORT double *water_init(int n) {                // n = 32, 64 or 128
  mem_reset(); N = n; NN = n * n;
  T1 = calloc2(); T2 = calloc2(); H = calloc2(); P = calloc2();
  twr = (R *)alloc(N * sizeof(R)); twi = (R *)alloc(N * sizeof(R));
  R **t[] = {&KX, &KY, &KA, &K2, &DEAL, &E1c, &E1s, &E1t, &E2c, &E2s, &E2t, &Ph, &ACC};
  for (int i = 0; i < 13; i++) *t[i] = (R *)alloc(NN * sizeof(R));
  OM = dalloc(NN);
  C *c[] = {&k1h, &k1p, &k2h, &k2p, &k3h, &k3p, &k4h, &k4p, &ah, &ap, &S1, &S2, &S3, &S4, &U1, &U2, &w1h, &w1p};
  for (int i = 0; i < 18; i++) *c[i] = calloc2();
  INIT = dalloc(8 * NN + 2 * N);               // host fills tables as doubles
  DRV = dalloc(4096); PRB = dalloc(PRBN); prbi = prbn = 0; stat[3] = 0;
  return INIT;
}
EXPORT double *water_drive(void) { return DRV; }
// probe: height of one Fourier component after every step (measurement only)
EXPORT double *water_probe(void) { return PRB; }
EXPORT int water_probe_n(void) { return prbn; }
EXPORT void water_probe_set(int i) { prbi = i; prbn = 0; }
// host layout: cos, sin tables (N each) then kx, e1c,e1s,e1t,e2c,e2s,e2t (NN each)
EXPORT void water_tables(double dt, double g, double s_over_rho, double nu, double kmax) {
  DT = dt; GRAV = g; SR = s_over_rho; NU = nu;
  for (int i = 0; i < N; i++) { twr[i] = (R)INIT[i]; twi[i] = (R)INIT[N + i]; }
  const double *p = INIT + 2 * N;
  for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) {
    int o = a * N + b;
    double kx = p[b], ky = p[a], k2 = kx*kx + ky*ky, k = SQRT(k2);
    KX[o] = (R)kx; KY[o] = (R)ky; KA[o] = (R)k; K2[o] = (R)k2;
    DEAL[o] = (k <= kmax && k > 0) ? 1 : 0;
  }
  R *t[] = {E1c, E1s, E1t, E2c, E2s, E2t};
  for (int j = 0; j < 6; j++) for (int o = 0; o < NN; o++) t[j][o] = (R)p[(j + 1)*NN + o];
}
EXPORT R *water_hr(void) { return H.r; }
EXPORT R *water_hi(void) { return H.i; }
EXPORT R *water_pr(void) { return P.r; }
EXPORT R *water_pi(void) { return P.i; }
EXPORT R *water_surface(void) { return Ph; }
EXPORT double *water_stat(void) { return stat; }

// Stockham FFT along axis 0; every row is one SIMD-friendly vector. Real and
// imaginary parts sit a constant distance apart, so a pass needs only two moving
// pointers; the length L and the stride s are inlined constants.
#define INL static inline __attribute__((always_inline))
#define AT(p, o) (*(V *)((p) + (o)))
INL void pass4(const R *restrict x0, R *restrict y0, int L, int s, R sg) {
  const int im = L*L + PAD, m = L/(4*s), d = (L/4)*L, e = s*L;
  const V J = sp(sg);
  for (int p = 0; p < m; p++) {
    V w1r = sp(twr[p*s]), w1i = sp(sg*twi[p*s]);
    V w2r = sp(twr[2*p*s % L]), w2i = sp(sg*twi[2*p*s % L]);
    V w3r = sp(twr[3*p*s % L]), w3i = sp(sg*twi[3*p*s % L]);
    const R *x = x0 + s*p*L; R *y = y0 + 4*s*p*L;
    for (int v = 0; v < e; v += VL, x += VL, y += VL) {
      V ar = AT(x, 0), ai = AT(x, im), cr = AT(x, 2*d), ci = AT(x, 2*d + im);
      V apcr = ar + cr, apci = ai + ci, amcr = ar - cr, amci = ai - ci;
      V br = AT(x, d), bi = AT(x, d + im), dr = AT(x, 3*d), di = AT(x, 3*d + im);
      V bpdr = br + dr, bpdi = bi + di, jr = J*(di - bi), ji = J*(br - dr);
      AT(y, 0) = apcr + bpdr; AT(y, im) = apci + bpdi;
      V t1r = amcr - jr, t1i = amci - ji, t2r = apcr - bpdr, t2i = apci - bpdi, t3r = amcr + jr, t3i = amci + ji;
      if (p) {
        AT(y, e) = t1r*w1r - t1i*w1i; AT(y, e + im) = t1r*w1i + t1i*w1r;
        AT(y, 2*e) = t2r*w2r - t2i*w2i; AT(y, 2*e + im) = t2r*w2i + t2i*w2r;
        AT(y, 3*e) = t3r*w3r - t3i*w3i; AT(y, 3*e + im) = t3r*w3i + t3i*w3r;
      } else {
        AT(y, e) = t1r; AT(y, e + im) = t1i; AT(y, 2*e) = t2r; AT(y, 2*e + im) = t2i;
        AT(y, 3*e) = t3r; AT(y, 3*e + im) = t3i;
      }
    }
  }
}
// last pass for lengths that are twice a power of four (s = L/2: no twiddles)
INL void pass2(const R *restrict x, R *restrict y, int L) {
  const int im = L*L + PAD, d = (L/2)*L;
  for (int v = 0; v < d; v += VL, x += VL, y += VL) {
    V ar = AT(x, 0), ai = AT(x, im), br = AT(x, d), bi = AT(x, d + im);
    AT(y, 0) = ar + br; AT(y, im) = ai + bi; AT(y, d) = ar - br; AT(y, d + im) = ai - bi;
  }
}
// x -> y -> x ...; returns the buffer that holds the result
static C fft0(C x, C y, int inv) {
  R sg = inv ? -1 : 1;
  if (N == 64) {
    pass4(x.r, y.r, 64, 1, sg); pass4(y.r, x.r, 64, 4, sg); pass4(x.r, y.r, 64, 16, sg); return y;
  }
  if (N == 32) { pass4(x.r, y.r, 32, 1, sg); pass4(y.r, x.r, 32, 4, sg); pass2(x.r, y.r, 32); return y; }
  pass4(x.r, y.r, 128, 1, sg); pass4(y.r, x.r, 128, 4, sg); pass4(x.r, y.r, 128, 16, sg); pass2(y.r, x.r, 128);
  return x;
}
static void transpose(const R *restrict a, R *restrict b) {
#ifdef DOUBLE
  for (int i = 0; i < N; i += 2) for (int j = 0; j < N; j += 2) {
    V p = AT(a, i*N + j), q = AT(a, (i + 1)*N + j);
    AT(b, j*N + i) = __builtin_shufflevector(p, q, 0, 2); AT(b, (j + 1)*N + i) = __builtin_shufflevector(p, q, 1, 3);
  }
#else
  for (int i = 0; i < N; i += 4) for (int j = 0; j < N; j += 4) {
    const R *u = a + i*N + j; R *w = b + j*N + i;
    V p = AT(u, 0), q = AT(u, N), r = AT(u, 2*N), t = AT(u, 3*N);
    V l0 = __builtin_shufflevector(p, q, 0, 4, 1, 5), h0 = __builtin_shufflevector(p, q, 2, 6, 3, 7);
    V l1 = __builtin_shufflevector(r, t, 0, 4, 1, 5), h1 = __builtin_shufflevector(r, t, 2, 6, 3, 7);
    AT(w, 0) = __builtin_shufflevector(l0, l1, 0, 1, 4, 5); AT(w, N) = __builtin_shufflevector(l0, l1, 2, 3, 6, 7);
    AT(w, 2*N) = __builtin_shufflevector(h0, h1, 0, 1, 4, 5); AT(w, 3*N) = __builtin_shufflevector(h0, h1, 2, 3, 6, 7);
  }
#endif
}
// 2-D transform in place (uses T1, T2). Forward unscaled, inverse scaled 1/N^2.
// Maps are stored [x][y], spectra [ky][kx]: one transposition suffices.
static void fft2(C x, int inv) {
  C r = fft0(x, T1, inv);
  transpose(r.r, T2.r); transpose(r.i, T2.i);
  r = fft0(T2, T1, inv);
  const V sc = sp(inv ? (R)1 / NN : 1);
  for (int o = 0; o < NN; o += VL) { AT(x.r, o) = AT(r.r, o)*sc; AT(x.i, o) = AT(r.i, o)*sc; }
}
// Every array below is a separate allocation, so element-wise loops vectorize.
#define FOR _Pragma("clang loop vectorize(assume_safety)") for (int o = 0; o < NN; o++)
#define FORS for (int o = 0; o < NN; o++)
// spectra of the two real fields packed as a + i b
INL V rev(const R *p) {                         // {p[0], p[-1], ...}
  V v = AT(p, 1 - VL);
#ifdef DOUBLE
  return __builtin_shufflevector(v, v, 1, 0);
#else
  return __builtin_shufflevector(v, v, 3, 2, 1, 0);
#endif
}
static void split(C z, C a, C b) {
  const V hf = sp((R)0.5);
  for (int i = 0; i < N; i++) {
    int o = i*N, m = ((N - i) & (N - 1))*N;
    for (int j = 0; j < VL; j++) {                // first block: column 0 mirrors to itself
      int p = o + j, q = m + ((N - j) & (N - 1));
      R zr = z.r[p], zi = z.i[p], cr = z.r[q], ci = -z.i[q];
      a.r[p] = (R)0.5*(zr + cr); a.i[p] = (R)0.5*(zi + ci);
      b.r[p] = (R)0.5*(zi - ci); b.i[p] = (R)-0.5*(zr - cr);
    }
    for (int j = VL; j < N; j += VL) {
      V zr = AT(z.r, o + j), zi = AT(z.i, o + j), cr = rev(z.r + m + N - j), ci = -rev(z.i + m + N - j);
      AT(a.r, o + j) = hf*(zr + cr); AT(a.i, o + j) = hf*(zi + ci);
      AT(b.r, o + j) = hf*(zi - ci); AT(b.i, o + j) = hf*(cr - zr);
    }
  }
}
static double maxslope;

// nonlinear terms + drive: everything outside the exactly solved linear part
static void rhs(C h, C p, R a, C oh, C op, int nonlinear) {
  if (!nonlinear) { FOR { oh.r[o] = oh.i[o] = 0; op.r[o] = -a*h.r[o]*DEAL[o]; op.i[o] = -a*h.i[o]*DEAL[o]; } return; }
  // S1 = h + i DPhi ; S2 = Phi_x + i Phi_y ; S3 = h_x + i h_y
  FOR {
    S1.r[o] = h.r[o] - KA[o]*p.i[o]; S1.i[o] = h.i[o] + KA[o]*p.r[o];
    S2.r[o] = -KX[o]*p.i[o] - KY[o]*p.r[o]; S2.i[o] = KX[o]*p.r[o] - KY[o]*p.i[o];
    S3.r[o] = -KX[o]*h.i[o] - KY[o]*h.r[o]; S3.i[o] = KX[o]*h.r[o] - KY[o]*h.i[o];
  }
  fft2(S1, 1); fft2(S2, 1); fft2(S3, 1);
  C A = k4h, B = k4p;                          // scratch: q1 = h DPhi, h^2 DPhi
  FOR { R hh = S1.r[o], d = S1.i[o]; A.r[o] = hh*d; A.i[o] = hh*hh*d; }
  fft2(A, 0);
  split(A, U1, U2);
  // S4 = D q1 + i lap Phi
  FOR { S4.r[o] = KA[o]*U1.r[o] + K2[o]*p.i[o]; S4.i[o] = KA[o]*U1.i[o] - K2[o]*p.r[o]; }
  // Fh so far: -1/2 k^2 (h^2 DPhi)^ - k q1^
  FOR {
    oh.r[o] = (R)-0.5*K2[o]*U2.r[o] - KA[o]*U1.r[o];
    oh.i[o] = (R)-0.5*K2[o]*U2.i[o] - KA[o]*U1.i[o];
  }
  fft2(S4, 1);
  FOR {
    R hh = S1.r[o], d = S1.i[o], px = S2.r[o], py = S2.i[o], hx = S3.r[o], hy = S3.i[o];
    R dq = S4.r[o], lp = S4.i[o], g2 = hx*hx + hy*hy;
    A.r[o] = hh*px; A.i[o] = hh*py;
    B.r[o] = hh*dq + (R)0.5*hh*hh*lp;
    B.i[o] = (R)0.5*d*d - (R)0.5*(px*px + py*py) - d*(hh*lp + dq);
    S3.r[o] = hx*g2; S3.i[o] = hy*g2; Ph[o] = g2;
  }
  V vm = sp(0);                                 // NaN must survive the maximum
  for (int o = 0; o < NN; o += VL) { V g2 = *(V *)(Ph + o); vm = (V)(((g2 <= vm) & (I)vm) | (~(g2 <= vm) & (I)g2)); }
  R ms = 0; for (int i = 0; i < VL; i++) if (!(vm[i] <= ms)) ms = vm[i];
  maxslope = SQRT((double)ms);
  fft2(A, 0); fft2(B, 0); fft2(S3, 0);
  split(A, U1, U2);
  FOR {                                        // - div(h grad Phi)
    oh.r[o] += KX[o]*U1.i[o] + KY[o]*U2.i[o];
    oh.i[o] -= KX[o]*U1.r[o] + KY[o]*U2.r[o];
  }
  split(B, U1, U2);
  FOR { oh.r[o] += KA[o]*U1.r[o]; oh.i[o] += KA[o]*U1.i[o]; op.r[o] = U2.r[o]; op.i[o] = U2.i[o]; }
  split(S3, U1, U2);
  R s = (R)(0.5*SR);
  FOR {
    op.r[o] += s*(KX[o]*U1.i[o] + KY[o]*U2.i[o]) - a*h.r[o];
    op.i[o] -= s*(KX[o]*U1.r[o] + KY[o]*U2.r[o]) + a*h.i[o];
    R d = DEAL[o];
    oh.r[o] *= d; oh.i[o] *= d; op.r[o] *= d; op.i[o] *= d;
  }
}
static inline void prop(const R *c, const R *s, const R *t, C h, C p, C oh, C op) {
  FOR {
    R hr = h.r[o], hi = h.i[o], pr = p.r[o], pi = p.i[o];
    oh.r[o] = c[o]*hr + s[o]*pr; oh.i[o] = c[o]*hi + s[o]*pi;
    op.r[o] = c[o]*pr - t[o]*hr; op.i[o] = c[o]*pi - t[o]*hi;
  }
}
// Lawson (integrating-factor) RK4. a[0], a[1], a[2], ... = dish acceleration at
// t, t + dt/2, t + dt, ...; steps = number of dt steps.
EXPORT int water_steps(const double *a, int steps, double linslope, double maxok) {
  R d = (R)DT;
  int nl = 0;
  for (int n = 0; n < steps; n++) {
    // slope bound from the spectrum decides between linear and full stepping
    double sum = 0;
    FORS sum += (double)KA[o]*(ABS((double)H.r[o]) + ABS((double)H.i[o]));
    nl = sum/NN > linslope;
    R a0 = (R)a[2*n], a1 = (R)a[2*n + 1], a2 = (R)a[2*n + 2];
    rhs(H, P, a0, k1h, k1p, nl);
    if (nl && !(maxslope < maxok)) { stat[3] = 1; return n; }
    FOR { ah.r[o] = H.r[o] + (R)0.5*d*k1h.r[o]; ah.i[o] = H.i[o] + (R)0.5*d*k1h.i[o];
          ap.r[o] = P.r[o] + (R)0.5*d*k1p.r[o]; ap.i[o] = P.i[o] + (R)0.5*d*k1p.i[o]; }
    prop(E1c, E1s, E1t, ah, ap, ah, ap);
    rhs(ah, ap, a1, k2h, k2p, nl);
    prop(E1c, E1s, E1t, H, P, w1h, w1p);        // E(dt/2) u
    FOR { ah.r[o] = w1h.r[o] + (R)0.5*d*k2h.r[o]; ah.i[o] = w1h.i[o] + (R)0.5*d*k2h.i[o];
          ap.r[o] = w1p.r[o] + (R)0.5*d*k2p.r[o]; ap.i[o] = w1p.i[o] + (R)0.5*d*k2p.i[o]; }
    rhs(ah, ap, a1, k3h, k3p, nl);
    FOR { ah.r[o] = w1h.r[o] + d*k3h.r[o]; ah.i[o] = w1h.i[o] + d*k3h.i[o];
          ap.r[o] = w1p.r[o] + d*k3p.r[o]; ap.i[o] = w1p.i[o] + d*k3p.i[o]; }
    prop(E1c, E1s, E1t, ah, ap, ah, ap);
    // u + dt/6 k1 (full dt), 2 (k2 + k3) (half dt), k4 — k4h/k4p are scratch in rhs
    FOR { w1h.r[o] = H.r[o] + d/6*k1h.r[o]; w1h.i[o] = H.i[o] + d/6*k1h.i[o];
          w1p.r[o] = P.r[o] + d/6*k1p.r[o]; w1p.i[o] = P.i[o] + d/6*k1p.i[o];
          k2h.r[o] = d/3*(k2h.r[o] + k3h.r[o]); k2h.i[o] = d/3*(k2h.i[o] + k3h.i[o]);
          k2p.r[o] = d/3*(k2p.r[o] + k3p.r[o]); k2p.i[o] = d/3*(k2p.i[o] + k3p.i[o]); }
    prop(E2c, E2s, E2t, w1h, w1p, w1h, w1p);
    prop(E1c, E1s, E1t, k2h, k2p, k2h, k2p);
    rhs(ah, ap, a2, k3h, k3p, nl);
    FOR { H.r[o] = w1h.r[o] + k2h.r[o] + d/6*k3h.r[o]; H.i[o] = w1h.i[o] + k2h.i[o] + d/6*k3h.i[o];
          P.r[o] = w1p.r[o] + k2p.r[o] + d/6*k3p.r[o]; P.i[o] = w1p.i[o] + k2p.i[o] + d/6*k3p.i[o]; }
    PRB[prbn++ % PRBN] = H.r[prbi];
  }
  stat[4] = nl;
  return steps;
}
// height map + statistics (reads state only)
EXPORT R *water_render(void) {
  FOR { S1.r[o] = H.r[o]; S1.i[o] = H.i[o];
        S3.r[o] = -KX[o]*H.i[o] - KY[o]*H.r[o]; S3.i[o] = KX[o]*H.r[o] - KY[o]*H.i[o]; }
  fft2(S1, 1); fft2(S3, 1);
  // [x][y] -> rows = y, columns = x: the layout every picture uses
  transpose(S1.r, T1.r); transpose(S3.r, T2.r); transpose(S3.i, T2.i);
  FOR { S1.r[o] = T1.r[o]; S3.r[o] = T2.r[o]; S3.i[o] = T2.i[o]; }
  double s = 0, m = 0, g = 0;
  FORS { double v = S1.r[o]; Ph[o] = S1.r[o]; s += v*v; if (ABS(v) > m) m = ABS(v);
        double q = (double)S3.r[o]*S3.r[o] + (double)S3.i[o]*S3.i[o]; if (q > g) g = q; }
  stat[0] = SQRT(g); stat[1] = SQRT(s/NN); stat[2] = m;
  return Ph;
}
EXPORT R *water_slope_x(void) { return S3.r; }    // valid after water_render
EXPORT R *water_slope_y(void) { return S3.i; }

// ---------------------------------------------------------------------------
// Light on the dish floor (see src/listen/caustics.ts for PUT-IN and FLOORS):
// vertical rays, vector Snell refraction at the rendered surface, straight down
// to a flat floor at depth d. One exposure is added to ACC (row = y, column = x).
// Rays start on a grid twice as fine as the samples (offsets interpolated), or
// the comb of rays would show as stripes wherever the light spreads out.
EXPORT R *water_light(void) { return ACC; }
EXPORT R *water_offx(void) { return U1.r; }
EXPORT R *water_offy(void) { return U1.i; }
EXPORT void water_dark(void) { FOR ACC[o] = 0; }
static inline int ifloor(R x) { int i = (int)x; return i - (x < i); }
EXPORT void water_expose(double depth, double cells_per_m, double index) {
  const R ri = (R)(1/index), d = (R)depth, q = (R)cells_per_m;
  R *ox = U1.r, *oy = U1.i;                    // where each ray lands, in cells
  FOR {
    R sx = S3.r[o], sy = S3.i[o], m = 1/__builtin_sqrtf((float)(sx*sx + sy*sy + 1));
    R a = ri*m - __builtin_sqrtf((float)(1 - ri*ri*(1 - m*m)));
    R s = (d + Ph[o])/(ri - a*m);               // path length down to the floor
    ox[o] = -a*sx*m*s*q; oy[o] = -a*sy*m*s*q;
  }
  const int w = N - 1;
  for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) {
    int i00 = a*N + b, i01 = a*N + ((b + 1) & w), i10 = ((a + 1) & w)*N + b, i11 = ((a + 1) & w)*N + ((b + 1) & w);
    for (int r = 0; r < 2; r++) for (int p = 0; p < 2; p++) {
      int j01 = p ? i01 : i00, j10 = r ? i10 : i00, j11 = r ? (p ? i11 : i10) : j01;
      R u = b + (R)0.5*p + (R)0.25*(ox[i00] + ox[j01] + ox[j10] + ox[j11]);
      R v = a + (R)0.5*r + (R)0.25*(oy[i00] + oy[j01] + oy[j10] + oy[j11]);
      int fu = ifloor(u), fv = ifloor(v), u0 = fu & w, u1 = (fu + 1) & w, v0 = (fv & w)*N, v1 = ((fv + 1) & w)*N;
      R x = (u - fu)*(R)0.25, y = v - fv, x1 = (R)0.25 - x;
      ACC[v0 + u0] += x1*(1 - y); ACC[v0 + u1] += x*(1 - y); ACC[v1 + u0] += x1*y; ACC[v1 + u1] += x*y;
    }
  }
}
