// Golden: water threshold interpolation must match the c003 oracle sweep <0.1%.
import { describe, it, expect } from 'vitest'
import { thresholdAt } from '../faraday'
import truth from '../../data/truth/c003_threshold_h20_bulk.json'

const pts = (truth as { points: { f_hz: number; a_c_ms2: number; lam_mm: number }[] }).points

describe('faraday threshold vs c003 oracle (h=20mm bulk)', () => {
  it('interpolated a_c matches the oracle at each curve node to < 0.1%', () => {
    for (const p of pts) {
      const th = thresholdAt(p.f_hz, 0.020)
      expect(Math.abs(th.a_c_ms2 - p.a_c_ms2) / p.a_c_ms2).toBeLessThan(1e-3)
      expect(Math.abs(th.lam_mm - p.lam_mm) / p.lam_mm).toBeLessThan(1e-3)
    }
  })

  it('leaving a node out, interpolation still finds it to < 2% (gap twice the real one)', () => {
    // independent check of the interpolation law between nodes
    const { log, exp } = Math
    for (let i = 1; i < pts.length - 1; i++) {
      const [p, q, r] = [pts[i - 1], pts[i], pts[i + 1]]
      if (p.f_hz < 25) continue // bottom friction bends the curve at low f
      const t = log(q.f_hz / p.f_hz) / log(r.f_hz / p.f_hz)
      const a = exp(log(p.a_c_ms2) + t * log(r.a_c_ms2 / p.a_c_ms2))
      expect(Math.abs(a / q.a_c_ms2 - 1)).toBeLessThan(0.02)
    }
  })
})
