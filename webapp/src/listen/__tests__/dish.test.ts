// The round dish against reference/listen_dish.py (which c008 judges).
import { describe, expect, it } from 'vitest'
import truth from '../../data/truth/listen_dish.json'
import { besselI, besselJ, dishKmax, dishOnset, DishSurface, WALL_SLOPE } from '../dish'
import { FLAT_RMS, windowFor } from '../water'
import { WASM_BASE64 as W64 } from '../../native/dish64.wasm'

const T = truth as unknown as { R: number; d: number; kapmax: number; slope: number; T: number; c0: number[][][]; p0: number[][][]; c: number[][][]; f_hz: number[][]; gam: number[][] }
const sound = (t: number) => 9 * Math.sin(2 * Math.PI * 61.7 * t) + 5 * Math.sin(2 * Math.PI * 143 * t + 1)
const drive = (w: DishSurface, n: number, a: (t: number) => number) =>
  w.advance(Float64Array.from({ length: 2 * n + 1 }, (_, i) => a(w.t + (i * w.dt) / 2)), n)
const make = (dt: number, f64: boolean, grid = {}) => new DishSurface({ R: T.R, depth: T.d, kmax: T.kapmax / T.R, dt, seed: 1, slope: T.slope, film: true, f64, wasm: f64 ? W64 : undefined, maxSlope: 9, ...grid })

describe('round dish', () => {
  it('special functions', () => {
    expect(besselJ(5, 3.7)[2]).toBeCloseTo(0.4283, 4)
    expect(besselJ(80, 60)[80]).toBeGreaterThan(0)
    expect(besselI(3, 2)[1] * Math.exp(2)).toBeCloseTo(1.59063685, 7)
  })
  it('own frequencies and friction equal the reference', () => {
    const w = make(1e-3, true)
    expect(w.orders.length).toBe(T.f_hz.length)
    w.orders.forEach((o, m) => o.om.forEach((v, j) => { expect(v / 2 / Math.PI / T.f_hz[m][j]).toBeCloseTo(1, 7); expect(o.gam[j] / T.gam[m][j]).toBeCloseTo(1, 7) }))
  })
  const error = (dt: number, f64: boolean, grid = {}) => {
    const w = make(dt, f64, grid); w.setPlain(T.c0, T.p0); drive(w, Math.round(T.T / dt), sound)
    let e = 0; let s = 0
    w.plain().forEach((o, m) => o.forEach((q, a) => q.forEach((v, i) => { e += (v - T.c[m][a][i]) ** 2; s += T.c[m][a][i] ** 2 })))
    return Math.sqrt(e / s)
  }
  it('nonlinear evolution under a loud two-tone sound equals the reference', () => {
    // slope up to 2.2 here, far beyond where the app stops
    const a = error(1 / 12000, true, { nr: 48, nt: 128 }); const c = error(1 / 1500, false)
    expect(a).toBeLessThan(1e-8); expect(c).toBeLessThan(3e-3)
  })
  it("the app's grid and time step resolve the app's own waves", () => {
    const s = tone(1.4, 8); const a = 1.4 * dishOnset(s.modes, 60)
    const run = (o: object, q: number) => {
      const w = new DishSurface({ R: 0.025, depth: 0.02, kmax: dishKmax(0.025, 60), dt: s.dt / q, seed: 1, film: true, f64: true, wasm: W64, ...o })
      w.copyFrom(s); drive(w, 60 * q, (t) => a * Math.sin(2 * Math.PI * 60 * t)); return w.state.ur
    }
    expect(s.crest.max).toBeGreaterThan(5e-4)
    const X = Array.from(run({ nr: 64, nt: 256 }, 4)); const n = (v: ArrayLike<number>) => Math.sqrt(X.reduce((e: number, x, i) => e + (v[i] - x) ** 2, 0) / X.reduce((e: number, x) => e + x * x, 0))
    expect(n(run({}, 4))).toBeLessThan(1e-4); expect(n(run({}, 1))).toBeLessThan(1e-3)
  }, 60000)

  // 60 Hz, 5 cm, no meniscus: only ambient ripples can grow
  const tone = (times: number, seconds: number, over = {}) => {
    const w = new DishSurface({ R: 0.025, depth: 0.02, kmax: dishKmax(0.025, 60), dt: (2 * windowFor(60, 48000).stride) / 48000, seed: 1, film: true, ambient: 1e-7, ...over })
    const a = times * dishOnset(w.modes, 60)
    drive(w, Math.round(seconds / w.dt), (t) => a * Math.sin(2 * Math.PI * 60 * t))
    return w
  }
  it('below the onset the surface stays flat; above it moves at half the sound', () => {
    expect(tone(0.9, 6).crest.rms).toBeLessThan(FLAT_RMS)
    const w = tone(1.3, 5); w.responseHz(); drive(w, Math.round(1 / w.dt), (t) => 1.3 * dishOnset(w.modes, 60) * Math.sin(2 * Math.PI * 60 * t))
    expect(w.crest.max).toBeGreaterThan(1e-4); expect(w.responseHz()!).toBeCloseTo(30, 0)
  }, 60000)
  it('the meniscus alone sends out weak waves at the frequency of the sound', () => {
    const w = tone(0.5, 1, { slope: WALL_SLOPE, ambient: 0 }); w.responseHz(); drive(w, Math.round(1 / w.dt), (t) => 2.4 * Math.sin(2 * Math.PI * 60 * t))
    expect(w.responseHz()!).toBeCloseTo(60, 0); expect(w.around().m).toBe(0); expect(w.around().share).toBeCloseTo(1, 6)
  }, 60000)
  it('same seed, same water; another seed, another', () => {
    const a = tone(1.2, 0.5); const b = tone(1.2, 0.5)
    expect(a.state.ur).toEqual(b.state.ur)
    expect(tone(1.2, 0.5, { seed: 2 }).state.ur).not.toEqual(a.state.ur)
  }, 60000)
  it('light: 1 under flat water, -1 outside the dish', () => {
    const f = new DishSurface({ R: 0.025, depth: 0.02, kmax: 1500, dt: 1e-3, seed: 1 }); f.setFloor(128); f.expose(0.02)
    const l = f.takeLight(1); const inside = l.filter((v) => v >= 0)
    inside.forEach((v) => expect(v).toBeCloseTo(1, 3)); expect(l[0]).toBe(-1)
    expect((inside.length * (2 * 0.025 / 124) ** 2) / (Math.PI * 0.025 ** 2)).toBeCloseTo(1, 1)
  })
})
