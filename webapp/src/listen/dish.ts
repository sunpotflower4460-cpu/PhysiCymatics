// dish.ts — water in a round dish (host of native/dish.c).
//
// PUT-IN     : cylinder waves J_m(k r) with no flow through the wall; g, surface
//              tension; the water line pinned at the wall; the resting meniscus
//              (contact slope); decay rates of Stokes layers at wall, floor and
//              surface film. Same equations as reference/listen_dish.py.
// EMERGED    : the dish's own frequencies (judge: oracles/c008_dish, published
//              measurements) and everything the surface then does with a sound.
// CLAIM-TIER : measured (within the model).
// FLOORS     : line pinned at every amplitude; friction does not couple the
//              oscillations, no extra loss where water, wall and air meet; linear meniscus shape; |slope| << 1.
import { mulberry32 } from '../simulation/sand'
import { loadKernel, type Kernel } from '../native/load'
import { WASM_BASE64 } from '../native/dish.wasm'
import { N_WATER } from './caustics'
import { dominantHz, rippleK, WATER } from './water'

/** J_0..J_n at x (downward recurrence). */
export function besselJ(n: number, x: number): Float64Array {
  const o = new Float64Array(n + 1)
  if (x < 1e-12) { o[0] = 1; return o }
  let j = 2 * Math.ceil((Math.max(n, x) + 18 + 3 * Math.cbrt(Math.max(n, x)) * 2) / 2); let a = 0; let b = 1e-300; let s = 0
  for (; j > 0; j--) {
    const c = (2 * j / x) * b - a; a = b; b = c                  // b = J_{j-1}
    if (j - 1 <= n) o[j - 1] = b
    if (Math.abs(b) > 1e250) { a *= 1e-250; b *= 1e-250; s *= 1e-250; for (let i = j - 1; i <= n; i++) o[i] *= 1e-250 }
    if ((j - 1) % 2 === 0) s += j === 1 ? b : 2 * b
  }
  for (let i = 0; i <= n; i++) o[i] /= s
  return o
}
/** e^{-x} I_0..I_n at x. */
export function besselI(n: number, x: number): Float64Array {
  const o = new Float64Array(n + 1)
  if (x < 1e-12) { o[0] = 1; return o }
  let a = 0; let b = 1e-300; let s = 0
  for (let j = 2 * Math.ceil((n + 20 + 2 * Math.sqrt(40 * (n + x + 10))) / 2); j > 0; j--) {
    const c = (2 * j / x) * b + a; a = b; b = c
    if (j - 1 <= n) o[j - 1] = b
    if (b > 1e250) { a *= 1e-250; b *= 1e-250; s *= 1e-250; for (let i = j - 1; i <= n; i++) o[i] *= 1e-250 }
    s += j === 1 ? b : 2 * b
  }
  for (let i = 0; i <= n; i++) o[i] /= s
  return o
}
/** Eigenvalues (ascending) and vectors V[row*n+col] of a symmetric matrix (Jacobi). */
function eigh(A: Float64Array, n: number): { w: Float64Array; V: Float64Array } {
  const V = new Float64Array(n * n); for (let i = 0; i < n; i++) V[i * n + i] = 1
  for (let sweep = 0; sweep < 40; sweep++) {
    let off = 0; let di = 0
    for (let p = 0; p < n; p++) for (let q = 0; q < n; q++) if (p === q) di += A[p * n + p] ** 2; else off += A[p * n + q] ** 2
    if (off <= 1e-30 * di) break
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (A[p * n + q] === 0) continue
      const h = (A[q * n + q] - A[p * n + p]) / (2 * A[p * n + q])
      const t = (h >= 0 ? 1 : -1) / (Math.abs(h) + Math.sqrt(h * h + 1)); const c = 1 / Math.sqrt(t * t + 1); const s = t * c
      for (let i = 0; i < n; i++) { const x = A[i * n + p]; const y = A[i * n + q]; A[i * n + p] = c * x - s * y; A[i * n + q] = s * x + c * y }
      for (let i = 0; i < n; i++) { const x = A[p * n + i]; const y = A[q * n + i]; A[p * n + i] = c * x - s * y; A[q * n + i] = s * x + c * y }
      for (let i = 0; i < n; i++) { const x = V[i * n + p]; const y = V[i * n + q]; V[i * n + p] = c * x - s * y; V[i * n + q] = s * x + c * y }
    }
  }
  const o = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[a * n + a] - A[b * n + b])
  const W = new Float64Array(n * n)
  o.forEach((a, j) => { for (let i = 0; i < n; i++) W[i * n + j] = V[i * n + a] })
  return { w: Float64Array.from(o, (a) => A[a * n + a]), V: W }
}
/** Gauss-Legendre nodes and weights on (0,1), weights sum to 1. */
function gauss(n: number): { x: Float64Array; w: Float64Array } {
  const x = new Float64Array(n); const w = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    let z = Math.cos((Math.PI * (n - i - 0.25)) / (n + 0.5)); let d = 1
    for (let it = 0; it < 50; it++) {
      let p0 = 1; let p1 = z
      for (let k = 2; k <= n; k++) { const p = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p }
      d = (n * (z * p1 - p0)) / (z * z - 1); const s = p1 / d; z -= s
      if (Math.abs(s) < 1e-15) break
    }
    x[i] = (z + 1) / 2; w[i] = 1 / ((1 - z * z) * d * d)
  }
  return { x, w }
}

export interface DishOptions {
  /** radius and depth [m], highest resolved wavenumber [1/m], time step [s] */
  R: number; depth: number; kmax: number; dt: number; seed: number
  /** slope of the resting surface at the wall (cot of the contact angle) */
  slope?: number
  film?: boolean; ambient?: number
  /** false: water line slides freely (tests only) */
  pinned?: boolean
  nr?: number; nt?: number; wasm?: string; f64?: boolean; linSlope?: number; maxSlope?: number
}
interface Order { n: number; z: Float64Array; S: Float64Array; V: Float64Array; om: Float64Array; gam: Float64Array }
const NTAB = 8

/** Decay rate [1/s] of a cylinder wave of wavenumber k moving at om, from the
 *  surface and the floor (over the disc the waves are orthogonal: losses add). */
export function dishLoss(k: number, d: number, om: number, film: boolean): number {
  const nu = WATER.nu; const s = Math.sqrt((nu * om) / 2); const E = Math.exp(-2 * k * d); const sh = (1 - E * E) / 2
  return (film ? (k * s) / 2 / Math.tanh(k * d) + (nu * k * k) / 4 : 2 * nu * k * k) + (k * s * E) / sh
}
/** Stokes layer on the side wall, as wall_form of the reference: along the wall
 *  the waves are not orthogonal and, with a pinned edge, largely cancel. */
function wallForm(m: number, z: Float64Array, e: Float64Array, R: number, d: number): Float64Array {
  const n = z.length; const Q = new Float64Array(n * n)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const a = z[i] / R; const b = z[j] / R; const ta = Math.tanh(a * d); const tb = Math.tanh(b * d)
    const p = (ta + tb) / (a + b); const q = i === j ? d * (1 - ta * ta) : (ta - tb) / (a - b)
    Q[i * n + j] = (e[i] * e[j] * ((m / R) ** 2 * (p + q) + a * b * (p - q))) / 2 / R
  }
  return Q
}

export class DishSurface {
  readonly dt: number; readonly R: number; readonly nr: number; readonly nt: number; readonly nc: number
  readonly orders: Order[] = []
  /** first mode of each angular order */
  readonly off: number[] = [0]
  private readonly k: Kernel; private readonly f64: boolean
  private readonly linSlope: number; private readonly maxSlope: number
  private readonly om: Float64Array; private readonly gam: Float64Array
  /** share of <h^2> carried by |u|^2 of each mode */
  private readonly size: Float64Array
  private readonly mOf: Int32Array
  private readonly rng: () => number; private readonly ambient: number; private kick = 0
  private readonly nodes: Float64Array
  private done = 0
  broken = false
  get t(): number { return this.done * this.dt }

  constructor(o: DishOptions) {
    const { R, depth: d, kmax, dt } = o; this.R = R; this.dt = dt; this.f64 = o.f64 ?? false
    this.linSlope = o.linSlope ?? 1e-3; this.maxSlope = o.maxSlope ?? 1
    this.rng = mulberry32(o.seed)
    const kap = kmax * R; const s = WATER.sigma / WATER.rho; const kc2 = WATER.g / s; const kc = Math.sqrt(kc2); const pinned = o.pinned ?? true
    // ---- zeros of J_m' up to kap ----
    const top = Math.ceil(kap) + 1; const zeros: number[][] = Array.from({ length: top + 1 }, () => [])
    const dJ = (J: Float64Array, m: number) => (m ? (J[m - 1] - J[m + 1]) / 2 : -J[1])
    let prev = besselJ(top + 1, 0.05); const h = 0.2
    for (let x = 0.05 + h; x - h <= kap; x += h) {
      const J = besselJ(top + 1, x)
      for (let m = 0; m <= Math.min(top, x + 1); m++) {
        if (dJ(prev, m) * dJ(J, m) >= 0) continue
        let lo = x - h; let hi = x; const neg = dJ(prev, m) < 0
        for (let i = 0; i < 46; i++) { const c = (lo + hi) / 2; if (dJ(besselJ(m + 1, c), m) < 0 === neg) lo = c; else hi = c }
        if (lo <= kap) zeros[m].push((lo + hi) / 2)
      }
      prev = J
    }
    let nm = 0; while (nm <= top && zeros[nm].length) nm++
    for (let m = 0; m < nm; m++) this.off.push(this.off[m] + zeros[m].length)
    const nc = this.nc = this.off[nm]
    const nr = this.nr = o.nr ?? 4 * Math.ceil((0.72 * kap + 5) / 4)
    const nt = this.nt = o.nt ?? [48, 64, 72, 96, 128, 144, 192, 256, 288, 384, 512].find((n) => n >= 3 * nm)!
    const gl = gauss(nr); const r = this.nodes = gl.x.map((x) => R * Math.sqrt(x))
    const nn = zeros.slice(0, nm).reduce((a, z) => a + z.length ** 2, 0)
    const K = this.k = loadKernel(o.wasm ?? WASM_BASE64)
    const ptr = K.dish_init(nr, nt, nm, nc, nn)
    const at = nm + 1 + 3 * nr + 2 * nt + 8 * nc
    const T = new Float64Array(K.memory.buffer, ptr, at + nn + NTAB * nc * nr)
    let p = 0
    const put = (v: ArrayLike<number>) => { T.set(v, p); p += v.length }
    put(this.off); put(gl.w)
    put(Array.from({ length: nt }, (_, i) => Math.cos((2 * Math.PI * i) / nt))); put(Array.from({ length: nt }, (_, i) => -Math.sin((2 * Math.PI * i) / nt)))
    const pHs = p; p += 2 * nr; const pMax = p; const pFs = p + nc; const pE = p + 2 * nc
    this.om = new Float64Array(nc); this.gam = new Float64Array(nc); this.size = new Float64Array(nc); this.mOf = new Int32Array(nc)
    // ---- radial functions at every radius and at the wall ----
    const Ir = Array.from(r, (q) => besselI(nm + 1, kc * q).map((v) => v * Math.exp(kc * (q - R)))); const IR = besselI(nm + 1, kc * R)
    const dI = (I: Float64Array, m: number) => (kc / 2) * ((m ? I[m - 1] : I[1]) + I[m + 1])
    const hs = new Float64Array(nr); const dhs = new Float64Array(nr)
    for (let i = 0; i < nr; i++) { hs[i] = (o.slope ?? 0) * (Ir[i][0] / dI(IR, 0) - 2 / R / kc2); dhs[i] = (o.slope ?? 0) * (dI(Ir[i], 0) / dI(IR, 0)) }
    T.set(hs, pHs); T.set(dhs, pHs + nr)
    let pD = at
    for (let m = 0; m < nm; m++) {
      const z = Float64Array.from(zeros[m]); const n = z.length; const o0 = this.off[m]
      const F: Float64Array[] = []; const dF: Float64Array[] = []; const e = new Float64Array(n)
      z.forEach((zz, a) => {
        const kk = zz / R; const e0 = besselJ(m + 1, zz)[m]; const c = 1 / (Math.abs(e0) * Math.sqrt(1 - (m / zz) ** 2))
        const f = new Float64Array(nr); const g = new Float64Array(nr)
        for (let i = 0; i < nr; i++) { const J = besselJ(m + 1, kk * r[i]); f[i] = c * J[m]; g[i] = c * kk * dJ(J, m) }
        F.push(f); dF.push(g); e[a] = c * e0
      })
      // everything finer than kmax answers a sharp bend at the wall at once
      const q = z.map((zz, a) => ((2 / R) * e[a]) / (kc2 + (zz / R) ** 2)); const mean = m ? 0 : 2 / R / kc2
      let C = IR[m] / dI(IR, m) - mean; for (let a = 0; a < n; a++) C -= e[a] * q[a]
      const t = new Float64Array(nr); const dt_ = new Float64Array(nr)
      for (let i = 0; i < nr; i++) {
        t[i] = Ir[i][m] / dI(IR, m) - mean; dt_[i] = dI(Ir[i], m) / dI(IR, m)
        for (let a = 0; a < n; a++) { t[i] -= q[a] * F[a][i]; dt_[i] -= q[a] * dF[a][i] }
      }
      const D = z.map((zz) => (zz / R) * Math.tanh((zz * d) / R)); const S = D.map(Math.sqrt)
      const A = new Float64Array(n * n)
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) A[a * n + b] = S[a] * S[b] * ((a === b ? WATER.g + s * (z[a] / R) ** 2 : 0) + (pinned ? ((s * 2) / R / C) * e[a] * e[b] : 0))
      const { w, V } = eigh(A, n); const om = w.map(Math.sqrt); const gam = new Float64Array(n)
      const Q = wallForm(m, z, e, R, d)
      for (let j = 0; j < n; j++) for (let a = 0; a < n; a++) {
        gam[j] += V[a * n + j] ** 2 * dishLoss(z[a] / R, d, om[j], o.film ?? false)
        const pa = (V[a * n + j] / S[a]) * Math.sqrt((WATER.nu * om[j]) / 2)
        for (let b = 0; b < n; b++) gam[j] += (pa * Q[a * n + b] * V[b * n + j]) / S[b]
      }
      this.orders.push({ n, z, S, V, om, gam })
      const tab = (j: number, i: number) => at + nn + (j * nc + o0 + i) * nr
      for (let j = 0; j < n; j++) {
        this.om[o0 + j] = om[j]; this.gam[o0 + j] = gam[j]; this.mOf[o0 + j] = m
        for (let a = 0; a < n; a++) {
          const up = S[a] * V[a * n + j]; const dn = V[a * n + j] / S[a]; const x = pinned ? e[a] / C : 0; const k2 = (z[a] / R) ** 2
          for (let i = 0; i < nr; i++) {
            const f = F[a][i]; const g = dF[a][i]; const H = f - x * t[i]; const mr = m / r[i]
            T[tab(0, j) + i] += up * H; T[tab(1, j) + i] += up * (g - x * dt_[i]); T[tab(2, j) + i] += up * mr * H
            T[tab(3, j) + i] += dn * f; T[tab(4, j) + i] += dn * g; T[tab(5, j) + i] += dn * mr * f
            T[tab(6, j) + i] += up * f; T[tab(7, j) + i] -= dn * k2 * f
          }
        }
        let mx = 0
        for (let i = 0; i < nr; i++) { mx = Math.max(mx, Math.hypot(T[tab(1, j) + i], T[tab(2, j) + i])); if (!m) T[pFs + j] += gl.w[i] * hs[i] * T[tab(0, j) + i] }
        T[pMax + o0 + j] = mx
        const E = (tt: number) => Math.exp(-gam[j] * tt)
        ;[dt / 2, dt].forEach((tt, h2) => {
          T[pE + (3 * h2) * nc + o0 + j] = E(tt) * Math.cos(om[j] * tt)
          T[pE + (3 * h2 + 1) * nc + o0 + j] = (E(tt) * Math.sin(om[j] * tt)) / om[j]
          T[pE + (3 * h2 + 2) * nc + o0 + j] = E(tt) * Math.sin(om[j] * tt) * om[j]
        })
      }
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
        let v = 0; for (let i = 0; i < nr; i++) v += gl.w[i] * T[tab(0, a) + i] * T[tab(0, b) + i]
        T[pD + a * n + b] = v; if (a === b) this.size[o0 + a] = (m ? 2 : 1) * v
      }
      pD += n * n
    }
    K.dish_tables(dt, s, nn)
    this.ambient = o.ambient ?? 0
    let norm = 0; for (let i = 0; i < nc; i++) norm += this.size[i] / this.om[i] ** 2
    this.kick = this.ambient / Math.sqrt(norm); this.kickEvery = Math.max(1, Math.round(0.02 / dt))
    if (this.ambient > 0) this.addAmbient(0, true)
  }

  private arr(ptr: number, n = this.nc): Float32Array | Float64Array {
    return this.f64 ? new Float64Array(this.k.memory.buffer, ptr, n) : new Float32Array(this.k.memory.buffer, ptr, n)
  }
  /** amplitudes u [re, im] and rates v [re, im] of the free oscillations */
  get state() { const k = this.k; return { ur: this.arr(k.dish_ur()), ui: this.arr(k.dish_ui()), vr: this.arr(k.dish_qr()), vi: this.arr(k.dish_qi()) } }

  private spare = NaN
  private gauss(): number {
    if (!Number.isNaN(this.spare)) { const v = this.spare; this.spare = NaN; return v }
    const r = Math.sqrt(-2 * Math.log(1 - this.rng())); const th = 2 * Math.PI * this.rng()
    this.spare = r * Math.sin(th); return r * Math.cos(th)
  }
  /** Equal mean energy in every oscillation; friction's share is put back. */
  private addAmbient(tau: number, fresh = false): void {
    const { ur, ui, vr, vi } = this.state
    for (let i = 0; i < this.nc; i++) {
      const s = (this.kick / this.om[i]) * Math.sqrt(fresh ? 1 : 1 - Math.exp(-2 * this.gam[i] * tau)) * (this.mOf[i] ? Math.SQRT1_2 : 1)
      ur[i] += s * this.gauss(); vr[i] += s * this.om[i] * this.gauss()
      if (this.mOf[i]) { ui[i] += s * this.gauss(); vi[i] += s * this.om[i] * this.gauss() }
    }
  }
  private readonly kickEvery: number; private sinceKick = 0

  /** As WaterSurface.advance. */
  advance(a: ArrayLike<number>, steps: number, o = 0): void {
    while (steps > 0 && !this.broken) {
      const n = Math.min(steps, 1000, this.kickEvery - this.sinceKick, this.toLook)
      const d = new Float64Array(this.k.memory.buffer, this.k.dish_drive(), 2 * n + 1)
      for (let i = 0; i <= 2 * n; i++) d[i] = a[o + i]
      const done = this.k.dish_steps(this.k.dish_drive(), n, this.linSlope, this.maxSlope); this.done += done
      if (done < n || !Number.isFinite(this.state.ur[0])) { this.broken = true; return }
      o += 2 * n; steps -= n; this.sinceKick += n; this.toLook -= n
      if (!this.toLook) { this.look(); this.toLook = this.nextLook() }
      if (this.sinceKick === this.kickEvery) { if (this.ambient > 0) this.addAmbient(this.sinceKick * this.dt); this.sinceKick = 0 }
    }
  }

  /** Height above the resting surface on the polar grid [th][r], and statistics. */
  render(): { h: Float32Array | Float64Array; rms: number; max: number; nonlinear: boolean } {
    const h = this.arr(this.k.dish_height(), this.nr * this.nt).slice(); const s = new Float64Array(this.k.memory.buffer, this.k.dish_stat(), 8)
    return { h, rms: s[1], max: s[2], nonlinear: s[4] !== 0 }
  }
  get radii(): Float64Array { return this.nodes }
  copyFrom(s: DishSurface): void {
    const a = this.state; const b = s.state
    a.ur.set(b.ur); a.ui.set(b.ui); a.vr.set(b.vr); a.vi.set(b.vi)
  }

  // ----- light on the floor -----
  private flat: Float32Array | null = null; private M = 0
  /** Prepare M x M floor cells; the dish covers all but two cells at each edge. */
  setFloor(M: number): void {
    this.M = M; const { R, nr, nt } = this; const cell = (2 * R) / (M - 4); const c = (M - 1) / 2
    const x = [-this.nodes[1], -this.nodes[0], ...this.nodes]; const out: number[] = []
    for (let a = 0; a < 2 * M; a++) for (let b = 0; b < 2 * M; b++) {
      const u = (b - 0.5) / 2; const v = (a - 0.5) / 2; const X = (u - c) * cell; const Y = (v - c) * cell; const q = Math.hypot(X, Y)
      if (q >= R) continue
      let i = 2; while (i < nr && x[i + 1] < q) i++
      const i0 = Math.max(0, Math.min(nr - 2, i - 1)); const th = (((Math.atan2(Y, X) / (2 * Math.PI) + 1) % 1) * nt); const j = Math.floor(th); const f = th - j
      const w: number[] = []
      for (let e = 0; e < 4; e++) { let l = 1; for (let g = 0; g < 4; g++) if (g !== e) l *= (q - x[i0 + g]) / (x[i0 + e] - x[i0 + g]); w.push(l) }
      for (let e = 0; e < 4; e++) { let l = 1; for (let g = 0; g < 4; g++) if (g !== e) l *= (f + 1 - g) / (e - g); w.push(l) }
      out.push(u, v, i0, (j - 1 + nt) % nt, ...w)
    }
    const n = out.length / 12; const p = this.k.dish_rays(n, M)
    new Float64Array(this.k.memory.buffer, p, 12 * n).set(out); this.k.dish_rays_set(R / cell + 0.5)
    this.k.dish_expose(-1, 1 / cell, N_WATER); this.flat = Float32Array.from(this.arr(this.k.dish_light(), M * M)); this.k.dish_dark()
    this.cells = 1 / cell
  }
  private cells = 0
  expose(depth: number): void { this.k.dish_expose(depth, this.cells, N_WATER) }
  /** Light per floor cell / light there under flat water without a meniscus; -1 outside the dish. */
  takeLight(shots: number): Float32Array {
    const l = Float32Array.from(this.arr(this.k.dish_light(), this.M * this.M))
    for (let i = 0; i < l.length; i++) l[i] = this.flat![i] > 1 ? l[i] / shots / this.flat![i] : -1
    this.k.dish_dark(); return l
  }
  get slope(): number { return new Float64Array(this.k.memory.buffer, this.k.dish_stat(), 8)[0] }

  // ----- measurement (reads state only) -----
  get modes(): DishModes { return { om: [...this.om], gam: [...this.gam], mod: Array.from(this.size, (v, i) => v / (this.mOf[i] ? 2 : 1)) } }
  /** Which repeat count around the dish carries most of the motion, and its share. */
  around(): { m: number; share: number } {
    const by = new Map<number, number>()
    for (const p of this.peaks(this.nc)) by.set(p.m, (by.get(p.m) ?? 0) + p.share)
    const [m, share] = [...by].sort((a, b) => b[1] - a[1])[0]
    return { m, share }
  }
  /** Strongest free oscillations: order m around the dish, n-th along the radius. */
  peaks(top = 2): { i: number; m: number; n: number; hz: number; share: number }[] {
    const { ur, ui, vr, vi } = this.state; let sum = 0
    const a = Array.from({ length: this.nc }, (_, i) => {
      const e = this.size[i] * (ur[i] ** 2 + ui[i] ** 2 + (vr[i] ** 2 + vi[i] ** 2) / this.om[i] ** 2); sum += e
      return { i, m: this.mOf[i], n: i - this.off[this.mOf[i]] + 1, hz: this.om[i] / 2 / Math.PI, share: e }
    })
    return a.sort((x, y) => y.share - x.share).slice(0, top).map((q) => ({ ...q, share: sum > 0 ? q.share / sum : 0 }))
  }
  best: { t: number; rms: number; max: number; lambda_mm: number } | null = null
  get crest() { return { max: Math.max(this.now.max, this.before.max), rms: Math.max(this.now.rms, this.before.rms) } }
  private now = { t: 0, max: 0, rms: 0 }; private before = { t: 0, max: 0, rms: 0 }
  private toLook = 1
  private nextLook(): number { let n = 1; while (((this.done + n) * 0.6180339887498949) % 1 >= 1 / 7) n++; return n }
  private look(): void {
    this.k.dish_height(); const s = new Float64Array(this.k.memory.buffer, this.k.dish_stat(), 8); const rms = s[1]; const max = s[2]
    if (this.t - this.now.t >= 0.25) { this.before = this.now; this.now = { t: this.t, max: 0, rms: 0 } }
    this.now.max = Math.max(this.now.max, max); this.now.rms = Math.max(this.now.rms, rms)
    if (max > (this.best?.max ?? 0) * 1.002) this.best = { t: this.t, rms, max, lambda_mm: this.lambda(this.peaks(1)[0].hz) }
  }
  /** wavelength [mm] of an open-water wave of frequency hz */
  lambda(hz: number): number { return (2000 * Math.PI) / rippleK(2 * hz) }
  private probeI = -1
  /** Frequency at which the strongest oscillation actually moves. */
  responseHz(): number | null {
    const p = this.peaks(1)[0]
    if (p.i !== this.probeI) { this.probeI = p.i; this.k.dish_probe_set(p.i); return null }
    const cap = 4096; const seen = this.k.dish_probe_n(); const n = Math.min(1024, seen)
    if (n < 256) return null
    const buf = new Float64Array(this.k.memory.buffer, this.k.dish_probe(), cap)
    return dominantHz(Float64Array.from({ length: n }, (_, j) => buf[(seen - n + j) % cap]), 1 / this.dt)
  }

  /** Tests: amplitudes from / to the plain cylinder-wave coefficients of the reference. */
  setPlain(c: number[][][], p: number[][][]): void {
    const { ur, ui, vr, vi } = this.state
    this.orders.forEach(({ n, S, V }, m) => { for (let j = 0; j < n; j++) {
      const x = [0, 0, 0, 0]
      for (let a = 0; a < n; a++) for (let q = 0; q < 2; q++) { x[q] += V[a * n + j] * c[m][a][q] / S[a]; x[2 + q] += V[a * n + j] * p[m][a][q] * S[a] }
      const i = this.off[m] + j; ur[i] = x[0]; ui[i] = x[1]; vr[i] = x[2]; vi[i] = x[3]
    } })
  }
  plain(): number[][][] {
    const { ur, ui } = this.state
    return this.orders.map(({ n, S, V }, m) => Array.from({ length: n }, (_, a) => [ur, ui].map((u) => { let s = 0; for (let j = 0; j < n; j++) s += S[a] * V[a * n + j] * u[this.off[m] + j]; return s })))
  }
}

/** Largest kmax*R the app computes; sets the highest sound for each dish. */
export const DISH_KAP = 100
/** Highest wavenumber kept: the second harmonic of the f/2 ripple, and the wave
 *  that answers at f itself (sent out by the meniscus). */
export const dishKmax = (R: number, f: number): number => Math.max(2.1 * rippleK(f), 1.15 * rippleK(2 * f), 14 / R)
export const dishTop = (R: number): number => {
  let lo = 10; let hi = 3000
  for (let i = 0; i < 40; i++) { const f = (lo + hi) / 2; if (dishKmax(R, f) * R < DISH_KAP) lo = f; else hi = f }
  return Math.floor(lo)
}
/** Slope of the resting water at the wall: contact angle 62 deg, measured on a
 *  glass cylinder (Cocciaro et al. 1993, quoted in arXiv:2202.13842). */
export const WALL_SLOPE = 1 / Math.tan((62 * Math.PI) / 180)

/** What a tone needs to know of each free oscillation: frequency and friction
 *  [1/s] and how strongly shaking modulates its spring. */
export interface DishModes { om: number[]; gam: number[]; mod: number[] }
/** Shaking [m/s^2] at which the first oscillation starts to grow by itself under
 *  one steady tone (damped Mathieu equation, f/2 answer, one mode at a time). */
export function dishOnset(q: DishModes, f: number): number {
  const h = Math.PI * f; let best = Infinity
  for (let i = 0; i < q.om.length; i++) {
    best = Math.min(best, (2 / q.mod[i]) * Math.hypot(q.om[i] ** 2 + q.gam[i] ** 2 - h * h, 2 * q.gam[i] * h))
  }
  return best
}
