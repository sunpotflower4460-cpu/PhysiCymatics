// listenSand.ts — grains on a plate that is shaken by an arbitrary sound.
// Host side of native/sand.c (see its header for PUT-IN / EMERGED / FLOORS):
// feeds audio through ModalPlate, stores the plate trajectory of each 10 ms
// block in wasm memory and lets the kernel march every grain through it.
// CLAIM-TIER : measured (within the model).
import { DOF_MODE, ModalPlate, NDOF, PLATE_A, PLATE_MODES, RADIAL } from './modalPlate'
import { mulberry32 } from '../simulation/sand'
import { loadKernel, type Kernel } from '../native/load'
import { WASM_BASE64 } from '../native/sand.wasm'

export const G = 9.81
export const E_REST = 0.75   // ASSUMED (c002)
export const BETA = 0.8      // ASSUMED (c002)
/** Rebounds slower than this cannot be told from contact (apex below 9 nm). */
export const V_STICK = Math.sqrt(2 * G * 9e-9)
const RECENTER = 2e-4        // m of travel before mode shapes are re-evaluated
const RCONTACT = 1e-5        // same, when the slope of an impact is needed

export interface ListenSandOptions {
  fs: number; count: number; seed: number
  /** This instance simulates grains [start, end) of the full ensemble. */
  start?: number; end?: number
  decim?: number
  block?: number
  initXY?: { x: ArrayLike<number>; y: ArrayLike<number> }
  z0?: number
  vStick?: number
  rContact?: number
}

export class ListenSand {
  readonly plate: ModalPlate
  readonly decim: number
  /** time between stored plate samples [s] */
  readonly dt: number
  readonly block: number
  readonly n: number
  readonly start: number
  blocks = 0
  collectCov = false
  private readonly k: Kernel
  private fill = 0
  private sub = 0
  private off = { q: 0, qd: 0, qa: 0 }

  constructor(o: ListenSandOptions) {
    this.plate = new ModalPlate(o.fs)
    this.decim = o.decim ?? Math.max(1, Math.round(o.fs / 24000))
    this.block = o.block ?? 240
    this.dt = this.decim / o.fs
    this.start = o.start ?? 0
    const end = o.end ?? (o.initXY ? o.initXY.x.length : o.count)
    const n = this.n = end - this.start
    const k = this.k = loadKernel(WASM_BASE64)
    k.sand_init(NDOF, PLATE_MODES.length, RADIAL.ngrid, RADIAL.mmax, this.block, n, PLATE_A, this.dt,
      E_REST, BETA, o.vStick ?? V_STICK, RECENTER, o.rContact ?? RCONTACT)
    this.f64(k.sand_tab(), RADIAL.table.length).set(RADIAL.table)
    new Int32Array(k.memory.buffer, k.sand_mm(), PLATE_MODES.length).set(PLATE_MODES.map((m) => m.m))
    this.off = { q: k.sand_q(), qd: k.sand_qd(), qa: k.sand_qa() }
    const x = this.x; const y = this.y
    if (o.initXY) {
      for (let i = 0; i < n; i++) { x[i] = o.initXY.x[i + this.start]; y[i] = o.initXY.y[i + this.start] }
    } else {
      // Uniform over the disk. Each grain owns two consecutive draws, so any
      // [start,end) split reproduces the same ensemble.
      const rng = mulberry32((o.seed + 2 * this.start * 0x6d2b79f5) >>> 0)
      for (let i = 0; i < n; i++) {
        const r = PLATE_A * Math.sqrt(rng()); const th = 2 * Math.PI * rng()
        x[i] = r * Math.cos(th); y[i] = r * Math.sin(th)
      }
    }
    this.z.fill(o.z0 ?? 5e-4)
    k.sand_place()
    this.storeSample(0)
  }

  private f64(ptr: number, len: number): Float64Array { return new Float64Array(this.k.memory.buffer, ptr, len) }
  get x(): Float64Array { return this.f64(this.k.sand_x(), this.n) }
  get y(): Float64Array { return this.f64(this.k.sand_y(), this.n) }
  get z(): Float64Array { return this.f64(this.k.sand_z(), this.n) }
  get vx(): Float64Array { return this.f64(this.k.sand_vx(), this.n) }
  get vy(): Float64Array { return this.f64(this.k.sand_vy(), this.n) }
  get vz(): Float64Array { return this.f64(this.k.sand_vz(), this.n) }
  /** 0 flying, 1 seated, 2 lost over the edge */
  get state(): Uint8Array { return new Uint8Array(this.k.memory.buffer, this.k.sand_state(), this.n) }
  private get counters(): Float64Array { return this.f64(this.k.sand_counters(), 4) }
  get bounces(): number { return this.counters[0] }
  get detaches(): number { return this.counters[1] }
  get capHits(): number { return this.counters[2] }
  get alive(): number { let s = 0; for (const v of this.state) if (v !== 2) s++; return s }
  /** Physical time the grains have lived through [s]. */
  get time(): number { return this.blocks * this.block * this.dt }

  setDrive(x: number, y: number): void { this.plate.setDrive(x, y) }

  /** Mode shapes (value, d/dx, d/dy blocks) at one point. */
  phi(x: number, y: number): Float64Array { return this.f64(this.k.sand_phi(x, y), 3 * NDOF) }

  /** Feed audio samples (full scale = 1) with a force scale [N]. Every complete
   *  block is simulated; a remainder waits for the next call. */
  feed(samples: ArrayLike<number>, forceN: number): void {
    const p = this.plate
    for (let i = 0; i < samples.length; i++) {
      p.step(samples[i] * forceN)
      if (++this.sub < this.decim) continue
      this.sub = 0
      this.storeSample(++this.fill)
      if (this.fill === this.block) {
        this.k.sand_block(this.collectCov ? 1 : 0)
        this.blocks++
        this.fill = 0
      }
    }
  }

  /** Force already present at t = 0 (tests only; live runs start from silence). */
  presetForce(F: number): void { this.plate.setForce(F); this.storeSample(0) }

  private storeSample(i: number): void {
    const o = i * NDOF * 8; const b = this.k.memory.buffer
    new Float64Array(b, this.off.q + o, NDOF).set(this.plate.q)
    new Float64Array(b, this.off.qd + o, NDOF).set(this.plate.qd)
    new Float64Array(b, this.off.qa + o, NDOF).set(this.plate.qdd)
  }

  /** Means of q_a q_b and qdd_a qdd_b since the last call (lower triangles). */
  takeCov(): { q: Float64Array; a: Float64Array } | null {
    const n = this.k.sand_covn()
    if (!n) return null
    const mean = (p: number) => Float64Array.from(this.f64(p, NDOF * NDOF), (v) => v / n)
    const c = { q: mean(this.k.sand_cov()), a: mean(this.k.sand_cov_a()) }
    this.k.sand_cov_reset()
    return c
  }
}

/** rms displacement (or acceleration) of the plate at one point from the second
 *  moments of the modal displacements (or accelerations). */
export function rmsAt(cov: Float64Array, phi: Float64Array): number {
  let s = 0
  for (let a = 0; a < NDOF; a++) {
    let r = 0.5 * cov[a * NDOF + a] * phi[a]
    for (let b = 0; b < a; b++) r += cov[a * NDOF + b] * phi[b]
    s += 2 * r * phi[a]
  }
  return Math.sqrt(Math.max(0, s))
}
export { DOF_MODE }
