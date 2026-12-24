// water.ts — water surface shaken by an arbitrary sound (host of native/water.c;
// PUT-IN / EMERGED / FLOORS are stated there).
// CLAIM-TIER : measured (within the model). The ambient ripples (seeded, rms set
// by the caller) are an INPUT: they decide when waves become visible and take
// part in deciding which directions win.
import { mulberry32 } from '../simulation/sand'
import { loadKernel, type Kernel } from '../native/load'
import { N_WATER } from './caustics'
import { WASM_BASE64 } from '../native/water.wasm'

export const WATER = { g: 9.81, rho: 998.0, sigma: 0.0728, nu: 1.004e-6 }

/** Angular frequency of a free deep-water ripple with wavenumber k. */
export const omegaOf = (k: number) => Math.sqrt(WATER.g * k + (WATER.sigma / WATER.rho) * k ** 3)

/** Amplitude decay rate [1/s] from the Stokes layer on the floor of a dish of
 *  depth d (Case & Parkinson 1957 / Miles 1967, the c003 formula). */
export const bottomLoss = (k: number, d?: number) =>
  d && k > 0 ? (k * Math.sqrt(WATER.nu * omegaOf(k) / 2)) / Math.sinh(Math.min(700, 2 * k * d)) : 0

/** Amplitude decay rate [1/s] of a free ripple (weak viscosity).
 *  clean: 2 nu k^2, the surface slides freely.
 *  film : (k/2) sqrt(nu w/2) coth kd + nu k^2/4, the surface cannot stretch (the
 *  thin film of dirt ordinary water carries). The second term REPLACES 2 nu k^2:
 *  both follow from n^2 + w0^2 (1 - k/m) = 0, m^2 = k^2 + n/nu, solved exactly in
 *  oracles/c007_real_world, which also holds the published measurements. */
export const waveLoss = (k: number, d = Infinity, film = false) => (k > 0
  ? (film ? ((k / 2) * Math.sqrt((WATER.nu * omegaOf(k)) / 2)) / Math.tanh(k * d) + (WATER.nu * k * k) / 4 : 2 * WATER.nu * k * k)
    + (d < Infinity ? bottomLoss(k, d) : 0) : 0)

/** How much harder a dish must be shaken at f [Hz] when the film is there. */
export const filmFactor = (f: number, depth: number) => {
  const k = rippleK(f); return waveLoss(k, depth, true) / waveLoss(k, depth)
}

/** Angle between two wave directions, 0..90 deg. */
export const pairAngle = (a: number, b: number) => { const d = Math.abs(a - b); return Math.min(d, 180 - d) }

/** Below this rms height [m] the surface is called flat (the seeded ripples are 1e-7). */
export const FLAT_RMS = 2e-6

export interface WaterOptions {
  N: number; L: number; dt: number; seed: number
  /** rms height of the ambient ripples [m]; 0 switches them off */
  ambient?: number
  wasm?: string; f64?: boolean
  linSlope?: number; maxSlope?: number
  /** liquid depth [m]: adds the friction at the dish floor (c003). Default: none. */
  depth?: number
  /** add the friction of a surface film. Default: ideally clean water. */
  film?: boolean
}

export class WaterSurface {
  readonly N: number; readonly L: number; readonly dt: number
  readonly f64: boolean
  private done = 0
  get t(): number { return this.done * this.dt }
  broken = false
  readonly kmax: number
  private readonly depth?: number
  private readonly k: Kernel
  private readonly linSlope: number; private readonly maxSlope: number
  private readonly rng: () => number
  private readonly kick: Float64Array      // equilibrium rms of |h_k| (spectrum units)
  private readonly decay: Float64Array     // 2 nu k^2 + floor + film
  private readonly ambient: number
  private readonly kickEvery: number       // steps between ambient refreshes (~20 ms)
  private sinceKick = 0
  private spare = NaN

  constructor(o: WaterOptions) {
    const { N, L, dt } = o
    this.N = N; this.L = L; this.dt = dt
    this.f64 = o.f64 ?? false
    this.linSlope = o.linSlope ?? 1e-3; this.maxSlope = o.maxSlope ?? 1.0
    this.rng = mulberry32(o.seed)
    const k = this.k = loadKernel(o.wasm ?? WASM_BASE64)
    const p = k.water_init(N)
    const T = new Float64Array(k.memory.buffer, p, 7 * N * N + 2 * N)
    for (let i = 0; i < N; i++) { T[i] = Math.cos((2 * Math.PI * i) / N); T[N + i] = -Math.sin((2 * Math.PI * i) / N) }
    const kx = (j: number) => ((2 * Math.PI) / L) * (j < N / 2 ? j : j - N)
    this.kmax = ((2 * Math.PI) / L) * Math.floor(N / 2) * (2 / 3)
    this.kick = new Float64Array(N * N); this.decay = new Float64Array(N * N)
    const nn = N * N; const o0 = 2 * N
    let norm = 0
    for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
      const i = a * N + b
      const kv = Math.hypot(kx(a), kx(b)); const w = omegaOf(kv)
      const loss = waveLoss(kv, o.depth, o.film)
      T[o0 + i] = kx(b)
      for (const [j, h] of [[1, dt / 2], [4, dt]]) {
        const e = Math.exp(-loss * h)
        T[o0 + j * nn + i] = e * Math.cos(w * h)
        T[o0 + (j + 1) * nn + i] = kv ? e * (kv / w) * Math.sin(w * h) : 0
        T[o0 + (j + 2) * nn + i] = kv ? e * (w / kv) * Math.sin(w * h) : 0
      }
      this.decay[i] = loss
      if (kv > 0 && kv <= this.kmax * (1 + 1e-9)) {
        // equipartition: <|h_k|^2> ~ 1/(rho g + sigma k^2)
        this.kick[i] = 1 / Math.sqrt(WATER.rho * WATER.g + WATER.sigma * kv * kv)
        norm += this.kick[i] ** 2
      }
    }
    this.depth = o.depth
    const amb = this.ambient = o.ambient ?? 0
    this.kickEvery = Math.max(1, Math.round(0.02 / dt))
    for (let i = 0; i < nn; i++) this.kick[i] *= (amb * nn) / Math.sqrt(norm)
    k.water_tables(dt, WATER.g, WATER.sigma / WATER.rho, WATER.nu, this.kmax * (1 + 1e-9))
    if (amb > 0) this.addAmbient(1)
  }

  private arr(ptr: number, n = this.N * this.N): Float32Array | Float64Array {
    return this.f64 ? new Float64Array(this.k.memory.buffer, ptr, n) : new Float32Array(this.k.memory.buffer, ptr, n)
  }
  get hr() { return this.arr(this.k.water_hr()) }
  get hi() { return this.arr(this.k.water_hi()) }
  get pr() { return this.arr(this.k.water_pr()) }
  get pi() { return this.arr(this.k.water_pi()) }

  /** Set the real surface h[x][y] [m] (tests), Phi = 0. */
  setSurface(h: number[][]): void {
    const { N, hr, hi } = this
    for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
      let sr = 0; let si = 0
      const kx = a < N / 2 ? a : a - N; const ky = b < N / 2 ? b : b - N
      if ((kx || ky) && Math.hypot(kx, ky) * ((2 * Math.PI) / this.L) <= this.kmax * (1 + 1e-9)) {
        for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
          const th = (-2 * Math.PI * (a * i + b * j)) / N
          sr += h[i][j] * Math.cos(th); si += h[i][j] * Math.sin(th)
        }
      }
      hr[b * N + a] = sr; hi[b * N + a] = si   // spectra are stored [ky][kx]
    }
  }

  private gauss(): number {
    if (!Number.isNaN(this.spare)) { const v = this.spare; this.spare = NaN; return v }
    const r = Math.sqrt(-2 * Math.log(1 - this.rng())); const th = 2 * Math.PI * this.rng()
    this.spare = r * Math.sin(th)
    return r * Math.cos(th)
  }

  /** Fluctuation-dissipation: replace the ambient ripple energy that viscosity
   *  removed. frac(k) = 1 - exp(-2*decay*tau); frac = 1 draws a fresh state. */
  private addAmbient(tau: number, fresh = this.t === 0): void {
    const { N, hr, hi, pr, pi } = this
    const kx = (j: number) => ((2 * Math.PI) / this.L) * (j < N / 2 ? j : j - N)
    for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
      const m = ((N - a) % N) * N + ((N - b) % N); const i = a * N + b
      if (i > m || !this.kick[i]) continue
      const kv = Math.hypot(kx(a), kx(b))
      const s = this.kick[i] * Math.sqrt(fresh ? 1 : 1 - Math.exp(-2 * this.decay[i] * tau)) * Math.SQRT1_2
      const c = omegaOf(kv) / kv           // |Phi_k| = (w/k)|h_k| for a free ripple
      const v = [s * this.gauss(), s * this.gauss(), s * c * this.gauss(), s * c * this.gauss()]
      if (i === m) { v[1] = 0; v[3] = 0 }
      hr[i] += v[0]; hi[i] += v[1]; pr[i] += v[2]; pi[i] += v[3]
      if (i !== m) { hr[m] += v[0]; hi[m] -= v[1]; pr[m] += v[2]; pi[m] -= v[3] }
    }
  }

  /** Advance by steps*dt. a holds 2*steps+1 accelerations [m/s^2] on the dt/2
   *  grid, a[0] at the current time. */
  advance(a: ArrayLike<number>, steps: number, o = 0): void {
    const MAX = 1000
    while (steps > 0 && !this.broken) {
      const n = Math.min(steps, MAX, this.kickEvery - this.sinceKick, this.toLook)
      const d = new Float64Array(this.k.memory.buffer, this.k.water_drive(), 2 * n + 1)
      for (let i = 0; i <= 2 * n; i++) d[i] = a[o + i]
      const done = this.k.water_steps(this.k.water_drive(), n, this.linSlope, this.maxSlope)
      this.done += done
      if (done < n || !Number.isFinite(this.hr[1])) { this.broken = true; return }
      o += 2 * n; steps -= n; this.sinceKick += n; this.toLook -= n
      if (!this.toLook) { this.look(); this.toLook = this.nextLook() }
      if (this.sinceKick === this.kickEvery) { this.watch(); if (this.ambient > 0) this.addAmbient(this.sinceKick * this.dt, false); this.sinceKick = 0 }
    }
  }

  /** Surface height map [m] (copy, row = y, column = x) and its statistics. */
  render(): { h: Float32Array; maxSlope: number; rms: number; max: number; nonlinear: boolean } {
    const h = new Float32Array(this.arr(this.k.water_render()))
    const s = new Float64Array(this.k.memory.buffer, this.k.water_stat(), 8)
    return { h, maxSlope: s[0], rms: s[1], max: s[2], nonlinear: s[4] !== 0 }
  }
  get slopes() { return { x: this.arr(this.k.water_slope_x()), y: this.arr(this.k.water_slope_y()) } }

  /** Add one exposure of the floor light for the surface last rendered. */
  expose(depth: number): void { this.k.water_expose(depth, this.N / this.L, N_WATER) }
  /** Light collected since the last call, per exposure (1 = flat water). */
  takeLight(shots: number): Float32Array {
    const l = new Float32Array(this.arr(this.k.water_light()))
    for (let i = 0; i < l.length; i++) l[i] /= shots
    this.k.water_dark()
    return l
  }
  /** Landing offsets of the last exposure, in cells (tests). */
  get offsets() { return { x: this.arr(this.k.water_offx()), y: this.arr(this.k.water_offy()) } }

  /** Copy a smaller surface's spectrum in (zero padding = exact band-limited
   *  interpolation; used only to draw the surface on a finer grid). */
  copyFrom(s: WaterSurface): void {
    const M = this.N; const n = s.N; const f = (M / n) ** 2
    const sr = s.hr; const si = s.hi; const { hr, hi } = this
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
      const o = (a < n / 2 ? a : a + M - n) * M + (b < n / 2 ? b : b + M - n)
      hr[o] = sr[a * n + b] * f; hi[o] = si[a * n + b] * f
    }
  }

  // ----- measurement (reads state only) -----
  private get view() { return this.views ??= { r: this.hr, i: this.hi, pr: this.pr, pi: this.pi } }
  private views: { r: Float32Array | Float64Array; i: Float32Array | Float64Array; pr: Float32Array | Float64Array; pi: Float32Array | Float64Array } | null = null
  /** Squared amplitude of one component, |h|^2 + (k/w)^2 |Phi|^2: the same at every
   *  phase of a free wave, unlike |h|^2, which vanishes twice a period. */
  private amp2(i: number, k: number): number {
    if (!(k > 0)) return 0
    const { r, i: im, pr, pi } = this.view
    return r[i] ** 2 + im[i] ** 2 + (k * k / omegaOf(k) ** 2) * (pr[i] ** 2 + pi[i] ** 2)
  }
  /** Strongest Fourier components as {k [1/m], deg, share of amp2}. */
  peaks(top = 2): { i: number; k: number; deg: number; share: number }[] {
    const { N } = this; const u = (2 * Math.PI) / this.L
    const all: { i: number; k: number; deg: number; share: number }[] = []
    let sum = 0
    for (let a = 0; a <= N / 2; a++) for (let b = 0; b < N; b++) {
      if (a === 0 && (b === 0 || b > N / 2)) continue
      const i = a * N + b; const bx = b < N / 2 ? b : b - N; const k = u * Math.hypot(a, bx); const p = this.amp2(i, k)
      sum += p
      if (p > 0) {
        all.push({ i, k, deg: ((Math.atan2(a, bx) * 180) / Math.PI) % 180, share: p })
      }
    }
    all.sort((x, y) => y.share - x.share)
    return all.slice(0, top).map((q) => ({ ...q, share: q.share / sum }))
  }

  /** Readouts at the highest crest so far. Every look happens after a fixed
   *  number of steps (never by wall time), so repeating a run repeats them. */
  best: { t: number; rms: number; max: number; lambda_mm: number } | null = null
  /** Highest crest and rms height of the last 0.25-0.5 s: a standing wave passes
   *  through flat twice a period, so a single instant says little. */
  get crest() { return { max: Math.max(this.now.max, this.before.max), rms: Math.max(this.now.rms, this.before.rms) } }
  private now = { t: 0, max: 0, rms: 0 }
  private before = { t: 0, max: 0, rms: 0 }
  /** Steps to the next look. The looks sit at n with frac(n*golden) < 1/7: about
   *  one step in 7, and never locked to the phase of any wave. */
  private toLook = 1
  private nextLook(): number {
    let n = 1
    while (((this.done + n) * 0.6180339887498949) % 1 >= 1 / 7) n++
    return n
  }
  private look(): void {
    this.k.water_render()
    const s = new Float64Array(this.k.memory.buffer, this.k.water_stat(), 8); const rms = s[1]; const max = s[2]
    if (this.t - this.now.t >= 0.25) { this.before = this.now; this.now = { t: this.t, max: 0, rms: 0 } }
    this.now.max = Math.max(this.now.max, max); this.now.rms = Math.max(this.now.rms, rms)
    if (!(max > (this.best?.max ?? 0) * 1.002)) return
    const p = this.peaks(1)[0]
    if (p) this.best = { t: this.t, rms, max, lambda_mm: (2000 * Math.PI) / p.k }
  }

  /** Physics time since which the same two directions (within 3 deg) have carried
   *  more than 60 % of the surface; null while they do not. */
  steadyFrom: number | null = null
  private steadyDeg = 0
  /** Physics time at which long waves first held more than 20 % of a surface that
   *  is no longer flat; stays until the water is refilled. */
  longFrom: number | null = null
  private watch(): void {
    const [u, v] = this.peaks(2)
    const deg = u && v ? pairAngle(u.deg, v.deg) : 0
    if (!u || !v || u.share + v.share <= 0.6) this.steadyFrom = null
    else if (this.steadyFrom === null || Math.abs(deg - this.steadyDeg) > 3) { this.steadyFrom = this.t; this.steadyDeg = deg }
    if (this.longFrom === null && this.crest.rms > FLAT_RMS && this.longShare() > 0.2) this.longFrom = this.t
  }

  /** Share of waves too long to trust: outside the deep-water equations (kh < 3),
   *  or fewer than 3 across the window, where the window picks them. */
  longShare(): number {
    const { N } = this; const u = (2 * Math.PI) / this.L; let lo = 0; let all = 0
    for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
      const k = u * Math.hypot(a < N / 2 ? a : a - N, b < N / 2 ? b : b - N); const e = this.amp2(a * N + b, k)
      all += e; if (k * (this.depth ?? Infinity) < 3 || k < 3.001 * u) lo += e
    }
    return all > 0 ? lo / all : 0
  }

  private probeI = -1
  /** Frequency [Hz] at which the strongest component actually oscillates, from
   *  its recorded height (null until enough of it has been seen). */
  responseHz(): number | null {
    const p = this.peaks(1)[0]
    if (!p) return null
    if (p.i !== this.probeI) { this.probeI = p.i; this.k.water_probe_set(p.i); return null }
    const cap = 4096; const seen = this.k.water_probe_n(); const n = Math.min(1024, seen)
    if (n < 256) return null
    const buf = new Float64Array(this.k.memory.buffer, this.k.water_probe(), cap)
    const x = Float64Array.from({ length: n }, (_, j) => buf[(seen - n + j) % cap])
    return dominantHz(x, 1 / this.dt)
  }
}

/** Peak of the Hann-windowed spectrum, refined by golden-section search. */
export function dominantHz(x: ArrayLike<number>, fs: number): number | null {
  const n = x.length
  const w = Float64Array.from({ length: n }, (_, i) => x[i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / n)))
  const pow = (f: number) => {
    const c = 2 * Math.cos((2 * Math.PI * f) / fs)
    let a = 0; let b = 0
    for (let i = 0; i < n; i++) { const t = w[i] + c * a - b; b = a; a = t }
    return a * a + b * b - c * a * b
  }
  let best = 0; let fb = 0; const df = fs / n / 2
  for (let f = 2 * df; f < fs / 2; f += df) { const p = pow(f); if (p > best) { best = p; fb = f } }
  if (!(best > 0)) return null
  let lo = fb - df; let hi = fb + df
  for (let i = 0; i < 30; i++) {
    const a = lo + (hi - lo) * 0.381966; const b = lo + (hi - lo) * 0.618034
    if (pow(a) > pow(b)) hi = b; else lo = a
  }
  return (lo + hi) / 2
}

/** Window and time step for a drive band. The window is WINDOW_WAVES ripples
 *  wide at the top of the band, which leaves the second harmonic resolved. */
export const WATER_N = 64
export const WINDOW_WAVES = 10

/** Wavenumber of the ripple that answers a drive at f [Hz] (response f/2). */
export function rippleK(fDrive: number): number {
  const w = Math.PI * fDrive
  let lo = 1; let hi = 1e6
  for (let i = 0; i < 80; i++) { const m = Math.sqrt(lo * hi); if (omegaOf(m) < w) lo = m; else hi = m }
  return Math.sqrt(lo * hi)
}
export interface WaterWindow { L: number; fTop: number; stride: number }
export function windowFor(fTop: number, fs: number): WaterWindow {
  // dt = 2*stride/fs; at least 10 steps per drive period (time error < 5e-4 at
  // slope 0.3, tested)
  return { L: (WINDOW_WAVES * 2 * Math.PI) / rippleK(fTop), fTop, stride: Math.max(1, Math.floor(fs / (20 * fTop))) }
}

/** Streaming low-pass + decimation: hands the water the part of the sound its
 *  window can represent. Linear phase; the delay is constant. */
export class BandLimiter {
  private readonly tap: Float64Array
  private readonly buf: Float64Array
  private pos = 0
  private phase = 0
  readonly delay: number
  constructor(readonly fs: number, fPass: number, readonly stride: number) {
    const fStop = 1.5 * fPass
    const fc = (fPass + fStop) / 2 / fs
    const n = Math.ceil((5.5 * fs) / (fStop - fPass)) | 1
    this.tap = new Float64Array(n); this.buf = new Float64Array(n)
    let s = 0
    for (let i = 0; i < n; i++) {
      const x = i - (n - 1) / 2
      const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (n - 1))
      this.tap[i] = (x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x)) * w
      s += this.tap[i]
    }
    for (let i = 0; i < n; i++) this.tap[i] /= s
    this.delay = (n - 1) / 2 / fs
  }
  push(x: ArrayLike<number>, gain: number, out: number[]): void {
    const { tap, buf } = this; const n = tap.length
    for (let i = 0; i < x.length; i++) {
      buf[this.pos] = x[i] * gain; this.pos = (this.pos + 1) % n
      if (++this.phase < this.stride) continue
      this.phase = 0
      let s = 0
      for (let j = 0, p = this.pos; j < n; j++) { s += tap[j] * buf[p]; if (++p === n) p = 0 }
      out.push(s)
    }
  }
}
