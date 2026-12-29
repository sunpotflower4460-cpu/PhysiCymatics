// faraday.ts — TIER2: measured Faraday onset thresholds (c003).
//
// PUT-IN     : pack threshold curves (a_c_ms2, band, λ, subharmonic) per depth,
//              measured by the c003 oracle (two-route 0.0013%). Log-f interp.
// EMERGED    : nothing here — a reader of measured onset values. The surface
//              itself is computed by native/water.c.
// CLAIM-TIER : measured (c003).
// FLOORS     : interpolation between measured frequencies; clean 20 C water.
import { thresholdCurve, type ThresholdPoint } from './pack'

export interface Threshold {
  a_c_ms2: number
  band_ms2: [number, number]
  lam_mm: number
  subharmonic: boolean
}

/** Log-log interpolation of the measured threshold curve (onset follows a
 *  power law between nodes; interpolating the value itself reads 3-5 % high). */
export function thresholdAt(freqHz: number, depth_m: number): Threshold {
  const c = thresholdCurve(depth_m)
  const f = Math.max(c[0].f_hz, Math.min(c[c.length - 1].f_hz, freqHz))
  let lo: ThresholdPoint = c[0]
  let hi: ThresholdPoint = c[c.length - 1]
  for (let i = 0; i < c.length - 1; i++) {
    if (f >= c[i].f_hz && f <= c[i + 1].f_hz) { lo = c[i]; hi = c[i + 1]; break }
  }
  const t = lo.f_hz === hi.f_hz ? 0
    : (Math.log(f) - Math.log(lo.f_hz)) / (Math.log(hi.f_hz) - Math.log(lo.f_hz))
  const lerp = (a: number, b: number) => a * Math.pow(b / a, t)
  return {
    a_c_ms2: lerp(lo.a_c_ms2, hi.a_c_ms2),
    band_ms2: [lerp(lo.band_ms2[0], hi.band_ms2[0]), lerp(lo.band_ms2[1], hi.band_ms2[1])],
    lam_mm: lerp(lo.lam_mm, hi.lam_mm),
    subharmonic: lo.subharmonic && hi.subharmonic,
  }
}
