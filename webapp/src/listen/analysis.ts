// analysis.ts — measurement of the incoming sound (display only; nothing here
// feeds back into the physics).
// PUT-IN     : Hann-windowed FFT of the samples; c003 thresholds (interpolated).
// EMERGED    : nothing. CLAIM-TIER : measured.
// FLOORS     : single-tone thresholds; mixtures of tones can start earlier/later.
import { thresholdAt } from '../physics/faraday'
import { filmFactor } from './water'

/** In-place radix-2 FFT (power-of-two length). */
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1
    for (; j & b; b >>= 1) j ^= b
    j ^= b
    if (i < j) { const a = re[i]; re[i] = re[j]; re[j] = a; const c = im[i]; im[i] = im[j]; im[j] = c }
  }
  for (let s = 2; s <= n; s <<= 1) {
    const w = (-2 * Math.PI) / s
    for (let k = 0; k < s / 2; k++) {
      const c = Math.cos(w * k); const d = Math.sin(w * k)
      for (let i = k; i < n; i += s) {
        const j = i + s / 2
        const x = re[j] * c - im[j] * d; const y = re[j] * d + im[j] * c
        re[j] = re[i] - x; im[j] = im[i] - y; re[i] += x; im[i] += y
      }
    }
  }
}

/** Amplitude spectrum (full scale = 1 for a full-scale sine), Hann window. */
export function spectrum(x: Float32Array, fs: number): Float32Array {
  const n = x.length; const re = new Float64Array(n); const im = new Float64Array(n)
  for (let i = 0; i < n; i++) re[i] = x[i] * (1 - Math.cos((2 * Math.PI * i) / n))
  fft(re, im)
  const out = new Float32Array(n / 2)
  for (let i = 0; i < n / 2; i++) out[i] = (2 / n) * Math.hypot(re[i], im[i])
  void fs
  return out
}

/** Shaking [m/s^2] at which ripples start: c003 for clean water, raised by the
 *  film's extra friction when it is there (judge: oracles/c007_real_world). */
export const onsetAt = (f: number, depth: number, film: boolean) =>
  thresholdAt(f, depth).a_c_ms2 * (film ? filmFactor(f, depth) : 1)

/** The component of the sound that is furthest above (or closest to) the
 *  measured onset of ripples (c003), as amplitude / threshold. */
export function strongestForWater(spec: Float32Array, fs: number, scale: number, depth: number, film: boolean): { hz: number; ratio: number } | null {
  const n = spec.length * 2; let best = 0; let hz = 0
  for (let i = 2; i < spec.length; i++) {
    const f = (i * fs) / n
    if (f < 15 || f > 2000) continue
    if (spec[i] < spec[i - 1] || (i + 1 < spec.length && spec[i] < spec[i + 1])) continue
    const r = (spec[i] * scale) / onsetAt(f, depth, film)
    if (r > best) { best = r; hz = f }
  }
  return best > 0 ? { hz, ratio: best } : null
}
