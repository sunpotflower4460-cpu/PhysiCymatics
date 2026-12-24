// The water core against the unmodified c005 oracle, c003 onsets and c006 optics.
import { describe, expect, it } from 'vitest'
import truth from '../../data/truth/listen_water.json'
import c003 from '../../data/truth/c003_threshold_h20_bulk.json'
import { BandLimiter, bottomLoss, dominantHz, omegaOf, rippleK, WATER, WaterSurface, windowFor } from '../water'
import { DEPTH, LEVEL0 } from '../defaults'
import { ToneSource } from '../sources'
import { landing, N_WATER } from '../caustics'
import { WASM_BASE64 as W64 } from '../../native/water64.wasm'

const T = truth as unknown as { N: number; L: number; T: number; h0: number[][]; h: number[][] }
const ON = (c003 as { points: { f_hz: number; a_c_ms2: number; lam_mm: number }[] }).points
const sound = (t: number) => 9 * Math.sin(2 * Math.PI * 61.7 * t) + 5 * Math.sin(2 * Math.PI * 143 * t + 1)

/** drive w with a(t) for n steps from its current time */
const drive = (w: WaterSurface, n: number, a: (t: number) => number) =>
  w.advance(Float64Array.from({ length: 2 * n + 1 }, (_, i) => a(w.t + (i * w.dt) / 2)), n)

const oracleError = (dt: number, f64: boolean) => {
  const w = new WaterSurface({ N: T.N, L: T.L, dt, seed: 1, ambient: 0, f64, wasm: f64 ? W64 : undefined })
  w.setSurface(T.h0)
  drive(w, Math.round(T.T / dt), sound)
  const h = w.render().h; const mx = Math.max(...T.h.flat().map(Math.abs)); let e = 0
  for (let a = 0; a < T.N; a++) for (let b = 0; b < T.N; b++) e = Math.max(e, Math.abs(h[b * T.N + a] - T.h[a][b]))
  return e / mx
}

describe('water equations', () => {
  it('nonlinear evolution under a two-tone sound equals the c005 oracle', () => {
    expect(oracleError(1 / 12000, true)).toBeLessThan(1e-7)   // display map is float32
    expect(oracleError(1 / 3000, false)).toBeLessThan(1e-5)
    expect(oracleError(1 / 1000, false)).toBeLessThan(5e-5)   // steps as coarse as the app's
  })
  it('the app\'s coarse time step reproduces a 5x finer one on steep waves', () => {
    const run = (per: number) => {
      const w = new WaterSurface({ N: 64, L: windowFor(60, 48000).L, dt: 1 / (60 * per), seed: 1, ambient: 0, f64: true, wasm: W64 })
      w.setSurface(Array.from({ length: 64 }, (_, i) => Array.from({ length: 64 }, (_, j) =>
        2e-4 * (Math.cos((2 * Math.PI * (8 * i + 6 * j)) / 64) + Math.cos((2 * Math.PI * (6 * i - 8 * j)) / 64)))))
      drive(w, 18 * per, (t) => 5 * Math.sin(2 * Math.PI * 60 * t))
      return w.render()
    }
    const a = run(10); const b = run(50)
    expect(b.maxSlope).toBeGreaterThan(0.25)
    let e = 0; let s = 0
    for (let i = 0; i < 4096; i++) { e += (a.h[i] - b.h[i]) ** 2; s += b.h[i] ** 2 }
    expect(Math.sqrt(e / s)).toBeLessThan(5e-4)
  })
  it('never stalls: every window advances by exactly the steps it was given', () => {
    // 2026-12: round(0.02/dt)*dt < 0.02 made advance() loop forever at 60 Hz.
    for (let f = 25; f <= 500; f += 19) {
      const win = windowFor(f, 48000); const dt = (2 * win.stride) / 48000
      const w = new WaterSurface({ N: 32, L: win.L, dt, seed: 1, ambient: 1e-7 })
      for (const n of [1, 7, 500]) drive(w, n, () => 0)
      expect(w.t / dt).toBeCloseTo(508, 3)
    }
  })
  it('starts to ripple exactly at the c003 onset (5 frequencies, nothing told)', () => {
    for (const f of [40, 80, 113, 160, 440]) {
      const p = ON.find((q) => Math.abs(q.f_hz - f) < 0.5)
      const ac = p?.a_c_ms2 ?? 32.8048; const lam = (p?.lam_mm ?? 2.127) * 1e-3
      const growth = (r: number) => {
        const w = new WaterSurface({ N: 32, L: 5 * lam, dt: 1 / (f * 16), seed: 3, ambient: 0, linSlope: 1e9 })
        w.setSurface(Array.from({ length: 32 }, (_, a) => new Array(32).fill(1e-9 * Math.cos((2 * Math.PI * 5 * a) / 32))))
        const go = (n: number) => { drive(w, 16 * n, (t) => r * ac * Math.cos(2 * Math.PI * f * t)); return w.render().rms }
        const a = go(300); return Math.log(go(200) / a) / (200 / f)
      }
      const lo = growth(0.9); const hi = growth(1.1)
      expect(lo).toBeLessThan(0); expect(hi).toBeGreaterThan(0)
      const zero = 0.9 + (0.2 * -lo) / (hi - lo)              // drive ratio of zero growth
      expect(Math.abs(zero - 1)).toBeLessThan(0.005)
    }
  })
  it('answers at half the drive frequency and with the matching wavelength', () => {
    const f = 113; const win = windowFor(f, 48000); const dt = (2 * win.stride) / 48000
    const w = new WaterSurface({ N: 64, L: win.L, dt, seed: 2, ambient: 1e-7 })
    const a = (t: number) => 3.5 * 3.3149 * Math.sin(2 * Math.PI * f * t)
    drive(w, Math.round(2.5 / dt), a)
    w.responseHz()
    drive(w, Math.round(0.6 / dt), a)
    const s = w.render()
    expect(w.broken).toBe(false)
    expect(s.max).toBeGreaterThan(2e-5)
    expect(w.responseHz()! / f).toBeCloseTo(0.5, 2)
    expect((2000 * Math.PI) / w.peaks(1)[0].k / 5.405).toBeCloseTo(1, 1)
  })
  it('below onset the ambient ripples stay ambient; the linear shortcut changes nothing visible', () => {
    const w = new WaterSurface({ N: 64, L: 0.05, dt: 1 / 2000, seed: 2, ambient: 1e-7 })
    drive(w, 6000, (t) => 0.5 * 3.3 * Math.sin(2 * Math.PI * 113 * t))
    expect(w.render().rms).toBeLessThan(3e-7)
    const end = (linSlope: number) => {
      const v = new WaterSurface({ N: 32, L: 0.03, dt: 1 / 2000, seed: 2, ambient: 1e-6, linSlope })
      drive(v, 1600, (t) => 20 * Math.sin(2 * Math.PI * 113 * t))
      return v.render()
    }
    const full = end(-1); const app = end(1e-3)
    expect(app.nonlinear).toBe(true)
    expect(Math.abs(app.rms / full.rms - 1)).toBeLessThan(0.02)
  })
  it('friction at the dish floor is the c003 formula and does not touch the ripples themselves', () => {
    const f = 60; const k = rippleK(f)
    expect(bottomLoss(k, DEPTH)).toBeLessThan(1e-9)
    const long = (2 * Math.PI) / 0.086                          // k sqrt(nu w/2)/sinh(2kh)
    expect(bottomLoss(long, DEPTH)).toBeCloseTo((long * Math.sqrt((WATER.nu * omegaOf(long)) / 2)) / Math.sinh(2 * long * DEPTH), 9)
    expect(bottomLoss(long, DEPTH)).toBeGreaterThan(2 * WATER.nu * long * long)
  })
  it('the first setting a user meets shows its ripples for 30 s before long waves take over', () => {
    const f = 60; const win = windowFor(f, 48000); const dt = (2 * win.stride) / 48000
    const w = new WaterSurface({ N: 64, L: win.L, dt, seed: 12345, ambient: 1e-7, depth: DEPTH, film: true })
    const b = new BandLimiter(48000, f, win.stride); let q = [0]; const src = new ToneSource(48000, f)
    let worst = 0
    for (let s = 0; s < 30 * 60; s++) {                          // fed exactly as the app feeds it
      b.push(src.pull(800), LEVEL0.water.tone, q); const n = (q.length - 1) >> 1
      w.advance(q, n); q = q.slice(2 * n)
      if (s > 600) worst = Math.max(worst, w.longShare())
    }
    expect(w.longFrom).toBeNull()
    expect(w.broken).toBe(false)
    expect(w.crest.rms).toBeGreaterThan(5e-5)
    expect(worst).toBeLessThan(0.05)
  }, 120000)
  it('measures the wave and not the instant: crest, share and pair hold at every phase', () => {
    for (const [f, a] of [[200, 13], [440, 40]]) {              // 200 Hz: response locked to a 20 ms clock
      const win = windowFor(f, 48000); const dt = (2 * win.stride) / 48000
      const w = new WaterSurface({ N: 64, L: win.L, dt, seed: 12345, ambient: 1e-7, depth: DEPTH })
      const sound = (t: number) => a * Math.sin(2 * Math.PI * f * t)
      let highest = 0
      drive(w, Math.round(4 / dt), sound)
      for (let i = 0; i < 400; i++) { drive(w, 1, sound); const s = w.peaks(2); highest = Math.max(highest, w.render().max); expect(s[0].share + s[1].share).toBeGreaterThan(0.5) }
      expect(w.crest.max / highest).toBeGreaterThan(0.93)
      expect(w.best!.max).toBeGreaterThan(0.93 * highest)
    }
  }, 120000)
  it('stops with a flag instead of drawing a breaking wave', () => {
    const w = new WaterSurface({ N: 32, L: 0.05, dt: 1 / 2000, seed: 2, ambient: 1e-5 })
    drive(w, 8000, (t) => 300 * Math.sin(2 * Math.PI * 60 * t))
    expect(w.broken).toBe(true)
  })
})

describe('sound for the water', () => {
  it('passes its band, removes what the window cannot represent', () => {
    const level = (f: number) => {
      const win = windowFor(140, 48000); const b = new BandLimiter(48000, 140, win.stride); const out: number[] = []
      b.push(Float32Array.from({ length: 96000 }, (_, i) => Math.sin((2 * Math.PI * f * i) / 48000)), 1, out)
      return Math.max(...out.slice(out.length >> 1).map(Math.abs))
    }
    for (const f of [20, 60, 140]) expect(level(f)).toBeCloseTo(1, 2)
    for (const f of [215, 1000, 2800, 9000]) expect(level(f)).toBeLessThan(1e-3)
  })
  it('window: ripple wavenumber obeys the dispersion relation of c003', () => {
    for (const p of ON) if (p.f_hz >= 28) expect((2000 * Math.PI) / rippleK(p.f_hz) / p.lam_mm).toBeCloseTo(1, 2)
    expect(dominantHz(Float64Array.from({ length: 2000 }, (_, i) => Math.sin(i * 0.3)), 1000)).toBeCloseTo((0.3 * 1000) / (2 * Math.PI), 1)
  })
})

describe('repeatability', () => {
  it('the same sound gives the same water bit for bit, however it is cut into chunks', () => {
    const win = windowFor(60, 48000); const dt = (2 * win.stride) / 48000
    const run = (sizes: number[]) => {
      const w = new WaterSurface({ N: 64, L: win.L, dt, seed: 12346, ambient: 1e-7 })
      const b = new BandLimiter(48000, 60, win.stride); let q = [0]; const src = new ToneSource(48000, 60)
      for (let left = 48000 * 3, i = 0; left > 0; i++) {
        const n = Math.min(left, sizes[i % sizes.length]); left -= n
        b.push(src.pull(n), 5, q); const steps = (q.length - 1) >> 1
        w.advance(q, steps); q = q.slice(2 * steps)
      }
      return w
    }
    const a = run([800]); const b = run([411, 32, 800, 77])
    expect(b.t).toBeCloseTo(a.t, 9)
    expect([...b.hr]).toEqual([...a.hr]); expect([...b.pi]).toEqual([...a.pi])
    expect(a.render().rms).toBeGreaterThan(1e-5)
    expect(b.best).toEqual(a.best)
    expect(a.best!.max * 1.002).toBeGreaterThanOrEqual(a.render().max)
  })
})

describe('light', () => {
  it('bends towards the crests whichever way the waves run', () => {
    // 2026-12: slopes were handed over transposed, so waves running along one
    // axis moved the light sideways along their crests and drew nothing.
    const M = 64; const L = 0.05; const k = (2 * Math.PI * 4) / L
    const A = N_WATER / ((N_WATER - 1) * 0.02 * k * k)        // crest focus on the floor
    for (const [i, j] of [[4, 0], [0, 4], [4, 4], [4, -4]]) {
      const w = new WaterSurface({ N: M, L, dt: 1e-3, seed: 1, ambient: 0 })
      const f = k / ((2 * Math.PI * Math.hypot(i, j)) / L)
      w.setSurface(Array.from({ length: M }, (_, x) => Array.from({ length: M }, (_, y) => A * f * f * Math.cos((2 * Math.PI * (i * x + j * y)) / M))))
      const r = w.render(); w.expose(0.02); const acc = w.takeLight(1)
      let crest = 0; let trough = 0; let n = 0; let m = 0
      const top = Math.max(...r.h)
      acc.forEach((v, q) => { if (r.h[q] > 0.99 * top) { crest += v; n++ } else if (r.h[q] < -0.99 * top) { trough += v; m++ } })
      expect(crest / n).toBeGreaterThan(3); expect(trough / m).toBeLessThan(0.7)
    }
  })
  it('focuses where c006 says: n R / (n - 1) below a crest', () => {
    const A = 2e-4; const k = (2 * Math.PI) / 9e-3; const f = N_WATER / ((N_WATER - 1) * A * k * k)
    const x = 1e-6; const o = new Float64Array(2)
    landing(A * Math.cos(k * x), -A * k * Math.sin(k * x), 0, f - A, o)
    expect(Math.abs((x + o[0]) / x)).toBeLessThan(1e-4)
  })
  it('every ray lands where plain vector refraction puts it; no light is lost', () => {
    const w = new WaterSurface({ N: 64, L: 0.05, dt: 1e-3, seed: 4, ambient: 0 })
    w.render(); w.expose(0.02)
    for (const v of w.takeLight(1)) expect(v).toBeCloseTo(1, 5)      // flat water: uniform
    w.setSurface(Array.from({ length: 64 }, (_, x) => Array.from({ length: 64 }, (_, y) =>
      6e-4 * Math.cos((2 * Math.PI * (3 * x + 5 * y)) / 64) + 4e-4 * Math.sin((2 * Math.PI * (6 * x - y)) / 64))))
    const r = w.render(); const { x: sx, y: sy } = w.slopes
    expect(r.maxSlope).toBeGreaterThan(0.4)
    w.expose(0.02)
    const o = new Float64Array(2); const { x, y } = w.offsets; let e = 0
    for (let i = 0; i < 4096; i++) {
      landing(r.h[i], sx[i], sy[i], 0.02, o)
      e = Math.max(e, Math.abs((x[i] * 0.05) / 64 - o[0]), Math.abs((y[i] * 0.05) / 64 - o[1]))
    }
    expect(e).toBeLessThan(1e-8)                                     // 10 nm
    expect(w.takeLight(1).reduce((a, b) => a + b, 0) / 4096).toBeCloseTo(1, 4)
  })
})
