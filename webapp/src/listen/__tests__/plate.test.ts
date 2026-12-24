// Port check of the "音で板と砂を動かす" core against reference/listen_plate.py
// (independent route: matrix exponential, Bessel functions, brentq).
import { describe, expect, it } from 'vitest'
import truth from '../../data/truth/listen_plate.json'
import c001 from '../../data/truth/c001_eigenfrequencies.json'
import { DOF_MODE, ModalPlate, NDOF, PLATE_A, PLATE_MODES, PLATE_ZETA, phiGrad } from '../modalPlate'
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync } from 'node:fs'
import { SOURCE_HASH as HS } from '../../native/sand.wasm'
import { SOURCE_HASH as HW } from '../../native/water.wasm'
import { SOURCE_HASH as HD } from '../../native/water64.wasm'
import { ListenSand, rmsAt } from '../listenSand'

const T = truth as unknown as {
  fs: number; force_n_per_fs: number; drive: [number, number]; v_stick: number; signal: number[]
  q_end: number[]; qd_end: number[]; points: [number, number][]; phi: number[][][]
  runs: { force: number; z0: number; grains: [number, number][]; final: { x: number; y: number; z: number; sit: boolean; bounces: number; detaches: number }[] }[]
}

describe('modal plate under arbitrary sound', () => {
  it('has the c001 eigenfrequencies', () => {
    const want = (c001 as unknown as { eigenfrequencies_hz: { f_hz: number }[] | number[] }).eigenfrequencies_hz
      .map((v) => (typeof v === 'number' ? v : v.f_hz)).filter((f) => f <= 4600)
    for (const f of want) {
      const best = Math.min(...PLATE_MODES.map((m) => Math.abs(m.f_hz - f) / f))
      expect(best).toBeLessThan(6e-4) // table is rounded to 0.1 Hz
    }
  })
  it('mode shapes and gradients match Bessel evaluation', () => {
    const p = new Float64Array(3 * NDOF)
    T.points.forEach((pt, i) => {
      phiGrad(pt[0], pt[1], p)
      for (let j = 0; j < NDOF; j++) {
        expect(Math.abs(p[j] - T.phi[i][0][j])).toBeLessThan(1e-6)
        for (const d of [1, 2]) expect(Math.abs(p[d * NDOF + j] - T.phi[i][d][j])).toBeLessThan(3e-3) // of up to ~400 1/m
      }
    })
  })
  it('modal state after 0.1 s of sound matches the matrix exponential', () => {
    const pl = new ModalPlate(T.fs)
    pl.setDrive(...T.drive)
    pl.F = T.signal[0] * T.force_n_per_fs
    for (let k = 1; k < T.signal.length; k++) pl.step(T.signal[k] * T.force_n_per_fs)
    const s = Math.max(...T.q_end.map(Math.abs)); const v = Math.max(...T.qd_end.map(Math.abs))
    for (let j = 0; j < NDOF; j++) {
      expect(Math.abs(pl.q[j] - T.q_end[j]) / s).toBeLessThan(1e-7)
      expect(Math.abs(pl.qd[j] - T.qd_end[j]) / v).toBeLessThan(1e-7)
    }
  })
})

describe('grains', () => {
  for (const [r, run] of T.runs.entries()) {
    it(`grain paths match the reference (run ${r}, ${run.force} N)`, () => {
      const go = (decim: number, rContact: number) => {
        const s = new ListenSand({
          fs: T.fs, count: 0, seed: 0, decim, rContact, z0: run.z0, vStick: T.v_stick,
          initXY: { x: run.grains.map((g) => g[0]), y: run.grains.map((g) => g[1]) },
        })
        s.setDrive(...T.drive)
        s.presetForce(T.signal[0] * run.force)
        s.feed(T.signal.slice(1), run.force)
        expect(s.time).toBeCloseTo(0.1, 9)
        return s
      }
      // exact slopes, every audio sample: same path as the reference
      const s = go(1, 0)
      const st = s.state
      run.final.forEach((f, i) => {
        // near 1 g a grain makes up to ~150 micro-bounces; differences grow with each
        const tol = r === 0 ? 1e-8 : 2e-5
        expect(Math.abs(s.x[i] - f.x)).toBeLessThan(r === 0 ? 1e-9 : 5e-7)
        expect(Math.abs(s.y[i] - f.y)).toBeLessThan(r === 0 ? 1e-9 : 5e-7)
        expect(Math.abs(s.z[i] - f.z)).toBeLessThan(tol)
        expect(st[i] === 1).toBe(f.sit)
      })
      const nb = run.final.reduce((q, f) => q + f.bounces, 0)
      expect(Math.abs(s.bounces - nb)).toBeLessThanOrEqual(r === 0 ? 0 : 0.1 * nb)
      expect(s.capHits).toBe(0)
      // app settings (24 kHz plate samples): same horizontal place within 0.1 mm
      const app = go(2, 1e-5)
      run.final.forEach((f, i) => expect(Math.hypot(app.x[i] - f.x, app.y[i] - f.y)).toBeLessThan(1e-4))
    })
  }

  const tone = (f: number, n: number, from = 0) => Float32Array.from({ length: n }, (_, i) => Math.sin((2 * Math.PI * f * (i + from)) / 48000))
  const all = (s: ListenSand) => [...s.x, ...s.y, ...s.z, ...s.state]

  it('chunking the sound and splitting the sand over workers change nothing (bitwise)', () => {
    const N = 60; const F = 3; const x = tone(210, 24000)
    const a = new ListenSand({ fs: 48000, count: N, seed: 4 }); a.setDrive(0.06, 0); a.feed(x, F)
    const b = new ListenSand({ fs: 48000, count: N, seed: 4 }); b.setDrive(0.06, 0)
    for (let i = 0; i < x.length; i += 777) b.feed(x.subarray(i, i + 777), F)
    expect(all(b)).toEqual(all(a))
    const c = [0, 25].map((s0, i) => new ListenSand({ fs: 48000, count: N, seed: 4, start: s0, end: [25, N][i] }))
    c.forEach((s) => { s.setDrive(0.06, 0); s.feed(x, F) })
    expect([...c[0].x, ...c[1].x]).toEqual([...a.x])
    expect([...c[0].state, ...c[1].state]).toEqual([...a.state])
    expect(a.bounces).toBeGreaterThan(0)
  })

  it('silence, and a plate slower than 1 g, leave the sand where it lies', () => {
    const s = new ListenSand({ fs: 48000, count: 200, seed: 4 })
    s.feed(new Float32Array(48000), 1)                   // sprinkled grains settle
    expect([...s.state].every((v) => v === 1)).toBe(true)
    const x0 = [...s.x]
    s.feed(tone(440, 48000), 0.02)
    expect([...s.x]).toEqual(x0)
    expect([...s.state].every((v) => v === 1)).toBe(true)
  })

  it('152 Hz builds the c002 ring at the c002 speed, although nothing here knows a ring', () => {
    // c002 (24 s, Gamma 80): median |W| 0.415 -> 0.144, ring enrichment 3.03, 24 % lost.
    // Same assumed seating rule as c002 (0.3 A w) for a like-for-like comparison.
    const j0 = Array.from({ length: NDOF }, (_, j) => j).find((j) => PLATE_MODES[DOF_MODE[j]].m === 0)!
    const run = (vStick: number | undefined) => {
      const pl = new ModalPlate(48000); const w = pl.omega[j0]; const f = w / (2 * Math.PI)
      const N = 1500
      const s = new ListenSand({ fs: 48000, count: N, seed: 1, vStick: vStick === undefined ? undefined : vStick * w })
      const F = (860.5e-6 * 2 * PLATE_ZETA * w * w) / Math.abs(pl.b[j0])
      for (let k = 0; k < 24 * 48000; k += 4800) s.feed(tone(f, 4800, k), F)
      const W: number[] = []; let ring = 0
      for (let i = 0; i < N; i++) {
        if (s.state[i] === 2) continue
        W.push(Math.abs(s.phi(s.x[i], s.y[i])[j0]))
        if (Math.abs(Math.hypot(s.x[i], s.y[i]) - 0.68 * PLATE_A) < 0.005) ring++
      }
      W.sort((a, b) => a - b)
      return { med: W[W.length >> 1], ring: ring / W.length / ((4 * 0.68 * 0.005) / PLATE_A), lost: 1 - W.length / N }
    }
    const c002 = run(0.3 * 860.5e-6)
    expect(c002.med).toBeGreaterThan(0.12); expect(c002.med).toBeLessThan(0.17)
    expect(c002.ring).toBeGreaterThan(2.5); expect(c002.ring).toBeLessThan(3.5)
    expect(c002.lost).toBeGreaterThan(0.18); expect(c002.lost).toBeLessThan(0.32)
    // The app does not use that assumed rule; the ring must not depend on it.
    const app = run(undefined)
    expect(app.med).toBeLessThan(0.1); expect(app.ring).toBeGreaterThan(3)
  }, 60000)
})

describe('kernels', () => {
  it('embedded wasm was built from the committed C sources', () => {
    const dir = new URL('../../../native/', import.meta.url)
    const names = readdirSync(dir)
    const h = createHash('sha256')
    for (const f of [...names.filter((n) => n.endsWith('.c')).sort(), ...names.filter((n) => n.endsWith('.h')).sort(), 'build.sh']) h.update(readFileSync(new URL(f, dir)))
    const want = h.digest('hex').slice(0, 16)
    for (const got of [HS, HW, HD]) expect(got).toBe(want)
  })
})

describe('plate readouts', () => {
  it('peak acceleration readout: right for a steady tone (4 kHz included) and while the old tone rings down', () => {
    const peak = (f1: number, f2: number, wait: number) => {
      const s = new ListenSand({ fs: 48000, count: 0, seed: 1 }); s.setDrive(0.05, 0.02); s.collectCov = true
      const run = (f: number, sec: number) => s.feed(Float32Array.from({ length: Math.round(sec * 480) * 100 }, (_, i) => Math.sin((2 * Math.PI * f * i) / 48000)), 0.12)
      run(f1, 3); run(f2, wait); s.takeCov(); run(f2, 0.24)
      const c = s.takeCov()!; const phi = s.phi(0.05, 0.02).slice(0, NDOF)
      return { shown: Math.SQRT2 * rmsAt(c.a, phi), old: Math.SQRT2 * rmsAt(c.q, phi) * (2 * Math.PI * f2) ** 2 }
    }
    const pl = new ModalPlate(48000); pl.setDrive(0.05, 0.02)
    const p = new Float64Array(3 * NDOF); phiGrad(0.05, 0.02, p)
    const exact = (f: number) => {                      // steady state, straight from the modal equation
      const w = 2 * Math.PI * f; let re = 0; let im = 0
      for (let j = 0; j < NDOF; j++) {
        const a = pl.omega[j] ** 2 - w * w; const b = 2 * PLATE_ZETA * pl.omega[j] * w; const n = a * a + b * b
        re += (p[j] * pl.b[j] * a) / n; im -= (p[j] * pl.b[j] * b) / n
      }
      return 0.12 * w * w * Math.hypot(re, im)
    }
    for (const f of [440, 1000, 4000]) expect(peak(f, f, 3).shown / exact(f)).toBeCloseTo(1, 1)
    const r = peak(151.99, 3000, 0.2)
    expect(r.old / r.shown).toBeGreaterThan(20)         // 2026-12: the old formula read thousands of g here
  })
})
