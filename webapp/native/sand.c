// sand.c — grains on a plate shaken by an arbitrary sound (WebAssembly core).
//
// PUT-IN     : c002 mechanics only — gravity, exact parabolic flight, impact on
//              the moving tilted surface (normal restitution e, tangential
//              factor beta), seating when the rebound is unresolvably small,
//              detachment when the plate accelerates away faster than g.
//              The surface is the modal sum handed over by modalPlate.ts.
// EMERGED    : where grains end up; whether they move at all; edge losses.
//              Nothing in here knows a node, a pattern or a frequency.
// CLAIM-TIER : measured (within this model); grain paths are checked against
//              reference/listen_plate.py, statistics against the c002 oracle.
// FLOORS     : e / beta ASSUMED; point grains, no rolling, no air, no
//              grain-grain contact, no back-reaction on the plate. Contacts are
//              bracketed on the plate samples (24 kHz): a graze that starts and
//              ends between two samples is missed when shallower than
//              |w_tt| dt^2/8 (0.2 um at 1000 m/s^2). Mode shapes are linearized
//              within RECENTER of the last exact evaluation.
//
// Method: the plate trajectory is known for one whole block before any grain is
// moved, then each grain is marched through the block alone. The result does not
// depend on audio chunking or on how grains are split over workers.
#include "mem.h"

#define G 9.81
#define EVENT_CAP 64
#define V2 v128_t

static int ND, NM, NG, MMAX, K, N;
static double PA, DT, EREST, BETA, VSTICK, RECENTER, RCONTACT;
// tables
static double *TAB; static int *MM;
// block, sample-major, full DOF set
static double *Q, *QD, *QA;
// compact block over active DOFs
static double *cQ, *cQD, *cQA; static int *act; static int na;
static double *mq, *mv, *ma;
// grains
static double *X, *Y, *Z, *VX, *VY, *VZ, *CX, *CY, *PHI;
static unsigned char *ST;
static double *cov, *covA; static int covn, covk;   // second moments of q and qdd
static double cnt[4];           // bounces, detaches, cap hits, peak g bound
// per grain scratch (compact)
static double *P, *PX, *PY, *A, *B, *W, CM[32], SM[32];
static double Hloc, Vloc, Aloc, Sloc;

EXPORT void sand_init(int nd, int nm, int ng, int mmax, int k, int n, double a,
                      double dt, double e, double beta, double vstick,
                      double recenter, double rcontact) {
  mem_reset();
  ND = nd; NM = nm; NG = ng; MMAX = mmax; K = k; N = n; PA = a; DT = dt;
  EREST = e; BETA = beta; VSTICK = vstick; RECENTER = recenter; RCONTACT = rcontact;
  TAB = dalloc(nm * ng * 2); MM = (int *)alloc(nm * 4);
  int s = (k + 1) * nd;
  Q = dalloc(s); QD = dalloc(s); QA = dalloc(s);
  cQ = dalloc(s); cQD = dalloc(s); cQA = dalloc(s);
  act = (int *)alloc(nd * 4);
  mq = dalloc(nd); mv = dalloc(nd); ma = dalloc(nd);
  P = dalloc(nd); PX = dalloc(nd); PY = dalloc(nd); A = dalloc(nd); B = dalloc(nd);
  W = dalloc(3 * nd);
  X = dalloc(n); Y = dalloc(n); Z = dalloc(n); VX = dalloc(n); VY = dalloc(n); VZ = dalloc(n);
  CX = dalloc(n); CY = dalloc(n); PHI = dalloc(n * nd * 3);
  ST = (unsigned char *)alloc(n);
  cov = dalloc(nd * nd); covA = dalloc(nd * nd); covn = covk = 0;
  cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;
}
EXPORT double *sand_tab(void) { return TAB; }
EXPORT int *sand_mm(void) { return MM; }
EXPORT double *sand_q(void) { return Q; }
EXPORT double *sand_qd(void) { return QD; }
EXPORT double *sand_qa(void) { return QA; }
EXPORT double *sand_x(void) { return X; }
EXPORT double *sand_y(void) { return Y; }
EXPORT double *sand_z(void) { return Z; }
EXPORT double *sand_vx(void) { return VX; }
EXPORT double *sand_vy(void) { return VY; }
EXPORT double *sand_vz(void) { return VZ; }
EXPORT unsigned char *sand_state(void) { return ST; }
EXPORT double *sand_cov(void) { return cov; }
EXPORT double *sand_cov_a(void) { return covA; }
EXPORT double *sand_counters(void) { return cnt; }
EXPORT int sand_covn(void) { return covn; }
EXPORT void sand_cov_reset(void) { covn = 0; for (int i = 0; i < ND * ND; i++) cov[i] = covA[i] = 0; }

// Phi_j, dPhi_j/dx, dPhi_j/dy: cubic Hermite in r, exact angular factors; the
// gradient is the gradient of the interpolated value (one geometry).
static void phi_grad(double x, double y, double *o) {
  double r = SQRT(x * x + y * y); if (r < 1e-12) r = 1e-12;
  double c = x / r, s = y / r, rho = r / PA; if (rho > 1) rho = 1;
  double gx = rho * (NG - 1); int g = (int)gx; if (g > NG - 2) g = NG - 2;
  double u = gx - g, u2 = u * u, u3 = u2 * u;
  double h00 = 2*u3 - 3*u2 + 1, h10 = u3 - 2*u2 + u, h01 = 3*u2 - 2*u3, h11 = u3 - u2;
  double inv = (NG - 1) / PA;
  double d00 = (6*u2 - 6*u) * inv, d10 = (3*u2 - 4*u + 1) * inv, d11 = (3*u2 - 2*u) * inv;
  CM[0] = 1; SM[0] = 0;
  for (int m = 1; m <= MMAX; m++) { CM[m] = CM[m-1]*c - SM[m-1]*s; SM[m] = SM[m-1]*c + CM[m-1]*s; }
  double *ox = o + ND, *oy = o + 2 * ND;
  int j = 0;
  for (int i = 0; i < NM; i++) {
    const double *p = TAB + (i * NG + g) * 2;
    double R = h00*p[0] + h10*p[1] + h01*p[2] + h11*p[3];
    double Rr = d00*(p[0] - p[2]) + d10*p[1] + d11*p[3];
    int m = MM[i];
    if (m == 0) { o[j] = R; ox[j] = Rr * c; oy[j] = Rr * s; j++; }
    else {
      double Rt = m * R / r, cm = CM[m], sm = SM[m];
      o[j] = R*cm; ox[j] = Rr*cm*c + Rt*sm*s; oy[j] = Rr*cm*s - Rt*sm*c; j++;
      o[j] = R*sm; ox[j] = Rr*sm*c - Rt*cm*s; oy[j] = Rr*sm*s + Rt*cm*c; j++;
    }
  }
}
EXPORT double *sand_phi(double x, double y) { phi_grad(x, y, W); return W; }

static inline double dot(const double *a, const double *b) {
  V2 s = wasm_f64x2_const(0, 0);
  for (int j = 0; j < na; j += 2)
    s = wasm_f64x2_add(s, wasm_f64x2_mul(wasm_v128_load(a + j), wasm_v128_load(b + j)));
  return wasm_f64x2_extract_lane(s, 0) + wasm_f64x2_extract_lane(s, 1);
}
// a.q + t (b.q)
static inline double dot2(const double *q, const double *a, const double *b, double t) {
  V2 s = wasm_f64x2_const(0, 0), tt = wasm_f64x2_splat(t);
  for (int j = 0; j < na; j += 2)
    s = wasm_f64x2_add(s, wasm_f64x2_mul(wasm_v128_load(q + j),
          wasm_f64x2_add(wasm_v128_load(a + j), wasm_f64x2_mul(tt, wasm_v128_load(b + j)))));
  return wasm_f64x2_extract_lane(s, 0) + wasm_f64x2_extract_lane(s, 1);
}

// Copy the grain's cached shapes to the compact arrays and bound the plate
// height / speed / acceleration it can meet while within RECENTER.
static void gather(int i) {
  const double *p = PHI + i * ND * 3;
  double H = 0, V = 0, AA = 0, S = 0;
  for (int k = 0; k < na; k++) {
    int j = act[k];
    if (j < 0) { P[k] = PX[k] = PY[k] = 0; continue; }
    P[k] = p[j]; PX[k] = p[j + ND]; PY[k] = p[j + 2*ND];
    double w = ABS(p[j]) + 1.1 * RECENTER * (ABS(PX[k]) + ABS(PY[k]));
    S += (ABS(PX[k]) + ABS(PY[k])) * mq[j]; H += w * mq[j]; V += w * mv[j]; AA += w * ma[j];
  }
  Sloc = 1.2 * S; Hloc = H + 1e-9; Vloc = V; Aloc = AA;
}
static void recenter(int i, double x, double y) {
  phi_grad(x, y, PHI + i * ND * 3); CX[i] = x; CY[i] = y;
}
// flight coefficients: h(t) = A.q + t B.q for a grain at (x+vx t, y+vy t)
static void coef(int i, double x, double y, double vx, double vy) {
  double dx = x - CX[i], dy = y - CY[i];
  for (int k = 0; k < na; k++) { A[k] = P[k] + dx*PX[k] + dy*PY[k]; B[k] = vx*PX[k] + vy*PY[k]; }
}
static double hv, hd, hx, hy;
// height, vertical speed and slopes at (x,y) near the centre, at time k + u
static void herm(int i, int k, double u, double x, double y) {
  double u2 = u*u, u3 = u2*u;
  double a = 2*u3 - 3*u2 + 1, b = (u3 - 2*u2 + u)*DT, e = 3*u2 - 2*u3, f = (u3 - u2)*DT;
  double da = (6*u2 - 6*u)/DT, db = 3*u2 - 4*u + 1, df = 3*u2 - 2*u;
  const double *q0 = cQ + k*na, *q1 = q0 + na, *v0 = cQD + k*na, *v1 = v0 + na;
  double dx = x - CX[i], dy = y - CY[i], z = 0, v = 0, sx = 0, sy = 0;
  for (int j = 0; j < na; j++) {
    double q = a*q0[j] + b*v0[j] + e*q1[j] + f*v1[j];
    double w = P[j] + dx*PX[j] + dy*PY[j];
    z += q*w; sx += q*PX[j]; sy += q*PY[j];
    v += (da*(q0[j] - q1[j]) + db*v0[j] + df*v1[j]) * w;
  }
  hv = z; hd = v; hx = sx; hy = sy;
}

static void march(int i) {
  double tau = 0, x = X[i], y = Y[i], z = Z[i], vx = VX[i], vy = VY[i], vz = VZ[i];
  int sit = ST[i] == 1, events = 0, eventK = -1, fresh = 0;
  double ta = 0;                 // time origin of the flight coefficients
  gather(i);
  while (tau < K) {
    if (sit) {
      if (Aloc < G) break;
      int k = (int)tau; double td = -1;
      double a0 = dot(cQA + k*na, P) + G;
      if (tau > k) {
        double a1 = dot(cQA + (k+1)*na, P) + G, at = a0 + (a1 - a0)*(tau - k);
        if (at < 0) td = tau; else if (a1 < 0) td = k + a0/(a0 - a1);
        a0 = a1; k++;
      } else if (a0 < 0) td = tau;
      while (td < 0 && k < K) {
        double a1 = dot(cQA + (k+1)*na, P) + G;
        if (a1 < 0) { td = k + a0/(a0 - a1); break; }
        a0 = a1; k++;
      }
      if (td < 0) break;
      k = (int)td; if (k > K - 1) { break; }
      herm(i, k, td - k, x, y);
      z = hv; vz = hd; vx = vy = 0; sit = 0; cnt[1]++;
      // Finish the interval in free flight. The gap opens from zero with zero
      // relative speed, so closing again before the next sample = still seated.
      double t = (k + 1 - td)*DT, z1 = z + vz*t - 0.5*G*t*t, h1 = dot(cQ + (k+1)*na, P);
      tau = k + 1;
      if (z1 <= h1) { sit = 1; z = h1; vz = 0; continue; }
      z = z1; vz -= G*t; fresh = 0;
      continue;
    }
    int k0 = (int)tau;
    if (k0 == tau) {
      double T = (K - tau)*DT, zT = z + vz*T - 0.5*G*T*T;
      double dx = x + vx*T - CX[i], dy = y + vy*T - CY[i];
      double far2 = dx*dx + dy*dy; dx = x - CX[i]; dy = y - CY[i];
      double now2 = dx*dx + dy*dy, R2 = RECENTER*RECENTER;
      double lowest = z < zT ? z : zT;
      if (lowest > cnt[3] || (far2 < R2 && now2 < R2 && lowest > Hloc)) {
        // whole rest of the block is above anything the plate can reach
        x += vx*T; y += vy*T; z = zT; vz -= G*T; tau = K; break;
      }
      if (now2 > R2) { recenter(i, x, y); gather(i); fresh = 0; }
      if (!fresh) { coef(i, x, y, vx, vy); ta = tau; fresh = 1; }
      // conservative advancement: the gap closes no faster than the fastest
      // possible plate here plus the fastest possible fall
      double gap = z - dot2(cQ + k0*na, A, B, (tau - ta)*DT), fall = G*T - vz;
      double hs = SQRT(vx*vx + vy*vy);
      double close = Vloc + (fall > 0 ? fall : 0) + hs*Sloc;
      double mm = (gap - 1e-7)/(close*DT);
      double mr = (RECENTER*1.05 - SQRT(dx*dx + dy*dy))/(hs*DT + 1e-30);
      int m = mm > K ? K : (int)mm; if (mr < m) m = (int)mr;
      if (m > K - k0) m = K - k0;
      if (m > 1) {
        double t = m*DT;
        x += vx*t; y += vy*t; z += vz*t - 0.5*G*t*t; vz -= G*t; tau = k0 + m;
        if (x*x + y*y > PA*PA) { ST[i] = 2; return; }
        continue;
      }
    }
    if (!fresh) { coef(i, x, y, vx, vy); ta = tau; fresh = 1; }
    int k1 = k0 + 1;
    double s = (k1 - tau)*DT, x1 = x + vx*s, y1 = y + vy*s, z1 = z + vz*s - 0.5*G*s*s;
    double t1 = (k1 - ta)*DT, h1 = dot2(cQ + k1*na, A, B, t1);
    if (z1 >= h1) {
      x = x1; y = y1; z = z1; vz -= G*s; tau = k1;
      if (x*x + y*y > PA*PA) { ST[i] = 2; return; }
      continue;
    }
    // contact inside (tau, k1]: cubic Hermite of the height seen along the
    // grain's own path; root bracketed and bisected
    double t0 = (k0 - ta)*DT, h0 = dot2(cQ + k0*na, A, B, t0);
    double d0 = (dot2(cQD + k0*na, A, B, t0) + dot(cQ + k0*na, B))*DT;
    double d1 = (dot2(cQD + k1*na, A, B, t1) + dot(cQ + k1*na, B))*DT;
    double lo = tau - k0, hi = 1, u0 = lo;
    for (int it = 0; it < 48; it++) {
      double u = 0.5*(lo + hi), u2 = u*u, u3 = u2*u;
      double h = (2*u3 - 3*u2 + 1)*h0 + (u3 - 2*u2 + u)*d0 + (3*u2 - 2*u3)*h1 + (u3 - u2)*d1;
      double t = (u - u0)*DT;
      if (z + vz*t - 0.5*G*t*t < h) hi = u; else lo = u;
    }
    double t = (hi - u0)*DT;
    x += vx*t; y += vy*t; vz -= G*t; tau = k0 + hi;
    if (x*x + y*y > PA*PA) { ST[i] = 2; return; }
    double dx = x - CX[i], dy = y - CY[i];
    if (dx*dx + dy*dy > RCONTACT*RCONTACT) { recenter(i, x, y); gather(i); }
    herm(i, k0, hi, x, y);
    z = hv; fresh = 0;
    double inn = 1/SQRT(hx*hx + hy*hy + 1), nx = -hx*inn, ny = -hy*inn, nz = inn;
    double rz = vz - hd, vn = vx*nx + vy*ny + rz*nz;
    if (eventK != k0) { eventK = k0; events = 0; }
    events++;
    if (vn < 0) {
      double kk = (1 + EREST)*vn, ax = vx - kk*nx, ay = vy - kk*ny, az = rz - kk*nz;
      double vn2 = -EREST*vn;
      cnt[0]++;
      if (vn2 < VSTICK || events > EVENT_CAP) {
        if (vn2 >= VSTICK) cnt[2]++;
        sit = 1; vx = vy = vz = 0;
      } else {
        vx = vn2*nx + BETA*(ax - vn2*nx);
        vy = vn2*ny + BETA*(ay - vn2*ny);
        vz = vn2*nz + BETA*(az - vn2*nz) + hd;
      }
    } else if (events > EVENT_CAP) { cnt[2]++; sit = 1; vx = vy = vz = 0; }
  }
  if (sit) z = dot(cQ + K*na, P);
  ST[i] = sit ? 1 : 0;
  X[i] = x; Y[i] = y; Z[i] = z; VX[i] = vx; VY[i] = vy; VZ[i] = vz;
}

EXPORT void sand_place(void) { for (int i = 0; i < N; i++) recenter(i, X[i], Y[i]); }

// Run the block currently stored in Q/QD/QA (K+1 samples), then keep its last
// sample as the first of the next block.
EXPORT void sand_block(int collect) {
  double HB = 0, AB = 0;
  na = 0;
  for (int j = 0; j < ND; j++) {
    double a = 0, b = 0, c = 0;
    for (int k = 0; k <= K; k++) {
      double q = ABS(Q[k*ND + j]), v = ABS(QD[k*ND + j]), w = ABS(QA[k*ND + j]);
      if (q > a) a = q; if (v > b) b = v; if (w > c) c = w;
    }
    mq[j] = a; mv[j] = b; ma[j] = c; HB += a; AB += c;
    // A DOF that stays below 1e-12 m and 1e-5 m/s^2 for the whole block is left
    // out (all 56 together: < 0.06 nm, < 6e-5 g).
    if (a > 1e-12 || c > 1e-5) act[na++] = j;
  }
  if (na & 1) act[na++] = -1;
  for (int k = 0; k <= K; k++) for (int l = 0; l < na; l++) {
    int j = act[l];
    cQ[k*na + l] = j < 0 ? 0 : Q[k*ND + j];
    cQD[k*na + l] = j < 0 ? 0 : QD[k*ND + j];
    cQA[k*na + l] = j < 0 ? 0 : QA[k*ND + j];
  }
  cnt[3] = HB*1.001 + 1e-9;      // |Phi| <= 1: highest point anywhere
  AB *= 1.001;
  for (int i = 0; i < N; i++) {
    if (ST[i] == 2) continue;
    if (ST[i] == 1 && AB < G) continue;    // supported all through the block
    march(i);
  }
  if (collect) {
    // every third sample, starting one later each block: over three blocks every
    // sample is used once, so no tone can beat with the stride
    for (int k = covk; k < K; k += 3) {
      const double *q = cQ + k*na, *w = cQA + k*na;
      for (int a = 0; a < na; a++) {
        if (act[a] < 0) continue;
        double *c = cov + act[a]*ND, *d = covA + act[a]*ND;
        for (int b = 0; b <= a; b++) { c[act[b]] += q[a]*q[b]; d[act[b]] += w[a]*w[b]; }
      }
      covn++;
    }
    covk = (covk + 1) % 3;
  }
  for (int j = 0; j < ND; j++) {
    Q[j] = Q[K*ND + j]; QD[j] = QD[K*ND + j]; QA[j] = QA[K*ND + j];
  }
}
