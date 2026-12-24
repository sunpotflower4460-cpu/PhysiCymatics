// draw.ts — reads physics state and paints it. Never changes it, never eases it.
// PUT-IN     : colours, exposure (fixed) and scale. EMERGED : nothing.
// CLAIM-TIER : display of measured state.
// FLOORS     : a grain is never drawn smaller than one device pixel; light is
//              clipped at three times flat water; the light map is 128 x 128.
import { PLATE_A } from './modalPlate'
import { MAP, type PlateInfo } from './protocol'
import type { View } from './engine'

/** Displacement colour scale: fixed, logarithmic, 0.1 um .. 1 mm rms. */
const LO = 1e-7; const HI = 1e-3
const plate = [38, 46, 56]; const sandC = 'rgb(232,212,166)'

let mapCanvas: HTMLCanvasElement | null = null
export function plateMap(info: PlateInfo | null): HTMLCanvasElement | null {
  if (!info) return null
  mapCanvas ??= document.createElement('canvas')
  mapCanvas.width = mapCanvas.height = MAP
  const c = mapCanvas.getContext('2d')!; const im = c.createImageData(MAP, MAP)
  for (let a = 0; a < MAP; a++) for (let b = 0; b < MAP; b++) {
    const v = info.rms[(MAP - 1 - a) * MAP + b]; const o = (a * MAP + b) * 4
    if (v < 0) continue
    const u = Math.max(0, Math.min(1, Math.log(Math.max(v, 1e-12) / LO) / Math.log(HI / LO)))
    im.data[o] = 60 + 195 * u; im.data[o + 1] = 70 + 60 * u; im.data[o + 2] = 160 - 90 * u; im.data[o + 3] = 200 * u
  }
  c.putImageData(im, 0, 0)
  return mapCanvas
}

export function drawPlate(cv: HTMLCanvasElement, v: View | null, map: HTMLCanvasElement | null): void {
  const c = cv.getContext('2d')!; const S = cv.width; const R = S * 0.48; const m = S / 2
  c.clearRect(0, 0, S, S)
  c.beginPath(); c.arc(m, m, R, 0, 2 * Math.PI)
  c.fillStyle = `rgb(${plate.join(',')})`; c.fill()
  if (map) { c.save(); c.clip(); c.imageSmoothingEnabled = true; c.drawImage(map, m - R, m - R, 2 * R, 2 * R); c.restore() }
  c.lineWidth = S / 400; c.strokeStyle = 'rgba(255,255,255,0.25)'; c.stroke()
  if (!v?.xy || !v.state) return
  // Grains to scale (0.3 mm) but never below one device pixel.
  const g = Math.max(1, (3e-4 / PLATE_A) * R)
  c.fillStyle = sandC
  const { xy, state } = v
  for (let i = 0; i < state.length; i++) {
    if (state[i] === 2) continue
    c.fillRect(m + (xy[2 * i] / PLATE_A) * R - g / 2, m - (xy[2 * i + 1] / PLATE_A) * R - g / 2, g, g)
  }
}

let lightCanvas: HTMLCanvasElement | null = null
/** Light on the dish floor: 1 = flat water. Fixed exposure, clipped at 3x. */
export function drawWater(cv: HTMLCanvasElement, v: View | null): void {
  const c = cv.getContext('2d')!; const S = cv.width
  if (!v?.light) { c.fillStyle = 'rgb(48,86,98)'; c.fillRect(0, 0, S, S); return }
  const M = v.size
  lightCanvas ??= document.createElement('canvas')
  if (lightCanvas.width !== M) lightCanvas.width = lightCanvas.height = M
  const l = lightCanvas.getContext('2d')!; const im = l.createImageData(M, M)
  for (let i = 0; i < M * M; i++) {
    const e = Math.min(3, v.light[i])
    if (e < 0) { im.data[i * 4 + 3] = 0; continue }             // outside a round dish
    // linear light -> sRGB; three times the flat-water light is white
    const s = 255 * Math.pow(Math.min(1, e / 3), 1 / 2.2)
    im.data[i * 4] = s * 0.62; im.data[i * 4 + 1] = s * 0.93; im.data[i * 4 + 2] = s; im.data[i * 4 + 3] = 255
  }
  l.putImageData(im, 0, 0)
  c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high'
  c.clearRect(0, 0, S, S); c.drawImage(lightCanvas, 0, 0, S, S)
}

export function drawSpectrum(cv: HTMLCanvasElement, spec: Float32Array | null, fs: number, marks: number[]): void {
  const c = cv.getContext('2d')!; const W = cv.width; const H = cv.height
  c.clearRect(0, 0, W, H)
  const X = (f: number) => (Math.log(f / 20) / Math.log(5000 / 20)) * W
  c.fillStyle = 'rgba(148,163,184,0.35)'
  for (const f of marks) c.fillRect(X(f), 0, 1, H)
  if (!spec) return
  c.fillStyle = 'rgb(245,158,66)'
  const df = fs / (2 * spec.length)
  for (let px = 0; px < W; px += 2) {
    const f0 = 20 * Math.pow(250, px / W); const f1 = 20 * Math.pow(250, (px + 2) / W)
    let a = 0
    for (let i = Math.max(1, Math.round(f0 / df)); i <= Math.max(Math.round(f0 / df), Math.floor(f1 / df)); i++) a = Math.max(a, spec[i] ?? 0)
    const h = Math.max(0, 1 + (20 * Math.log10(a + 1e-9)) / 80) * H      // 80 dB range
    c.fillRect(px, H - h, 2, h)
  }
}
