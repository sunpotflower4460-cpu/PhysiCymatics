// Ordinary (film-covered) water against the published measurements gathered in c007.
import { describe, expect, it } from 'vitest'
import c007 from '../../../../oracles/c007_real_world/c007_result.json'
import { onsetAt } from '../analysis'
import { DEPTH } from '../defaults'
import { pairAngle, rippleK, WATER, waveLoss, WaterSurface, windowFor } from '../water'

/** drive w with a(t) for n steps from its current time */
const drive = (w: WaterSurface, n: number, a: (t: number) => number) =>
  w.advance(Float64Array.from({ length: 2 * n + 1 }, (_, i) => a(w.t + (i * w.dt) / 2)), n)

describe('ordinary water', () => {
  it('with a film the ripples start where the app says, and the friction is c007\'s', () => {
    for (const f of [40, 60, 140]) {
      const k = rippleK(f); const ac = onsetAt(f, DEPTH, true)
      const growth = (r: number) => {
        const w = new WaterSurface({ N: 32, L: (2 * Math.PI * 5) / k, dt: 1 / (f * 16), seed: 3, ambient: 0, linSlope: 1e9, depth: DEPTH, film: true })
        w.setSurface(Array.from({ length: 32 }, (_, a) => new Array(32).fill(1e-9 * Math.cos((2 * Math.PI * 5 * a) / 32))))
        const go = (n: number) => { drive(w, 16 * n, (t) => r * ac * Math.cos(2 * Math.PI * f * t)); return w.render().rms }
        const a = go(60); return Math.log(go(60) / a) / (60 / f)
      }
      const lo = growth(0.9); const hi = growth(1.1)
      expect(Math.abs(0.9 + (0.2 * -lo) / (hi - lo) - 1)).toBeLessThan(0.02)
    }
    const row = c007.water.onset_ms2.find((r) => r.source === 'madrid' && r.drive_hz === 60)!   // same 2 cm dish
    expect(onsetAt(60, DEPTH, true) / row.film).toBeCloseTo(1, 1)
    const r = c007.water.damping_per_s.find((q) => q.wave_hz === 33)!                           // sigma 60 mN/m there
    const s0 = WATER.sigma; WATER.sigma = 0.06
    try { expect(waveLoss(rippleK(66), Infinity, true) / r.film).toBeCloseTo(1, 1); expect(waveLoss(rippleK(66)) / r.clean).toBeCloseTo(1, 1) } finally { WATER.sigma = s0 }
  })
  it('90 Hz ordinary water settles on two crossed waves at 90 deg, as photographed in arXiv:2605.18273', () => {
    const s0 = WATER.sigma; WATER.sigma = 0.028                 // surface tension fitted by that paper
    try {
      for (const [seed, size] of [[1, 1], [3, 0.93]]) {
        const f = 90; const win = windowFor(f, 48000); const dt = (2 * win.stride) / 48000
        const w = new WaterSurface({ N: 64, L: win.L * size, dt, seed, ambient: 1e-7, depth: 0.01, film: true })
        drive(w, Math.round(9 / dt), (t) => 9.4 * Math.sin(2 * Math.PI * f * t))
        const [p, q] = w.peaks(2)
        expect(w.broken).toBe(false)
        expect(pairAngle(p.deg, q.deg)).toBeGreaterThan(85); expect(p.share + q.share).toBeGreaterThan(0.9)
      }
    } finally { WATER.sigma = s0 }
  }, 120000)
})
