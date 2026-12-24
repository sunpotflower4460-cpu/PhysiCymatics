// worker.ts — runs one physics instance (a shard of the sand, or the water).
// PUT-IN     : ambient ripples of 0.1 um rms on the water, shutter = one frame.
// EMERGED    : see native/sand.c, native/water.c. CLAIM-TIER : measured.
// FLOORS     : those of the kernels; statistics cover the last ~0.24 s.
import { DOF_MODE, NDOF, PLATE_A, PLATE_MODES } from './modalPlate'
import { G, ListenSand, rmsAt } from './listenSand'
import { BandLimiter, pairAngle, WATER_N, WaterSurface, windowFor } from './water'
import { dishKmax, DishSurface, WALL_SLOPE } from './dish'
import { MAP, type FromWorker, type PlateInfo, type ToWorker, type WaterInfo } from './protocol'

const post = (m: FromWorker, tr: Transferable[] = []) => (self as unknown as Worker).postMessage(m, tr)

let sand: ListenSand | null = null
let lead = false
let lastInfo = 0
let mapPhi: { i: number; p: Float64Array }[] | null = null

function plateInfo(s: ListenSand): PlateInfo | undefined {
  const cov = s.takeCov()
  if (!cov) return undefined
  if (!mapPhi) {
    mapPhi = []
    for (let a = 0; a < MAP; a++) for (let b = 0; b < MAP; b++) {
      const x = ((b + 0.5) / MAP * 2 - 1) * PLATE_A; const y = ((a + 0.5) / MAP * 2 - 1) * PLATE_A
      if (Math.hypot(x, y) <= PLATE_A) mapPhi.push({ i: a * MAP + b, p: s.phi(x, y).slice(0, NDOF) })
    }
  }
  const rms = new Float32Array(MAP * MAP).fill(-1)
  let acc = 0
  for (const c of mapPhi) { rms[c.i] = rmsAt(cov.q, c.p); acc = Math.max(acc, rmsAt(cov.a, c.p)) }
  const by = PLATE_MODES.map((m) => ({ ...m, rms_m: 0 }))
  for (let j = 0; j < NDOF; j++) by[DOF_MODE[j]].rms_m += cov.q[j * NDOF + j]
  for (const m of by) m.rms_m = Math.sqrt(m.rms_m)
  by.sort((a, b) => b.rms_m - a.rms_m)
  return { rms, g: (Math.SQRT2 * acc) / G, modes: by.slice(0, 3) }
}

let water: WaterSurface | null = null
let fine: WaterSurface | null = null
let dish: DishSurface | null = null
let dishFine: DishSurface | null = null
let told = false
let limiter: BandLimiter | null = null
let queue: number[] = []
let depth = 0.02

function waterInfo(w: WaterSurface): WaterInfo {
  const r = w.render(); const p = w.peaks(2)
  const visible = r.rms > 0
  const b = w.best; const c = w.crest
  return {
    rms: c.rms, max: c.max, slope: r.maxSlope, nonlinear: r.nonlinear,
    lambda_mm: visible && p[0] ? (2000 * Math.PI) / p[0].k : null, responseHz: w.responseHz(),
    best: b && { t: b.t, rms: b.rms, max: b.max, lambda_mm: b.lambda_mm },
    steadyS: w.steadyFrom === null ? 0 : w.t - w.steadyFrom, longShare: w.longShare(), longFrom: w.longFrom,
    pairDeg: p.length > 1 ? pairAngle(p[0].deg, p[1].deg) : null, pairShare: p.length > 1 ? p[0].share + p[1].share : null, around: null,
  }
}

function dishInfo(w: DishSurface): WaterInfo {
  const r = w.render(); const p = w.peaks(1)[0]; const c = w.crest; const b = w.best
  const modes = told ? undefined : w.modes; told = true
  return { rms: c.rms, max: c.max, slope: dishFine!.slope, nonlinear: r.nonlinear, lambda_mm: w.lambda(p.hz), responseHz: w.responseHz(),
    best: b && { ...b }, steadyS: 0, longShare: 0, longFrom: null, pairDeg: null, pairShare: null, around: w.around(), modes }
}

self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const m = ev.data
  try {
    if (m.type === 'plate') {
      water = null; dish = null
      sand = new ListenSand({ fs: m.fs, count: m.count, seed: m.seed, start: m.start, end: m.end })
      sand.setDrive(...m.drive); lead = m.lead; sand.collectCov = m.lead; lastInfo = 0; mapPhi = null
    } else if (m.type === 'water') {
      sand = null
      const win = windowFor(m.fTop, m.fs)
      const o = { L: win.L, dt: (2 * win.stride) / m.fs, seed: m.seed }
      if (m.dish > 0) {
        const c = { R: m.dish, depth: m.depth, kmax: dishKmax(m.dish, m.fTop), dt: o.dt, seed: m.seed, slope: WALL_SLOPE, film: m.film }
        water = null; dish = new DishSurface({ ...c, ambient: 1e-7 }); told = false
        dishFine = new DishSurface({ ...c, nr: 4 * Math.ceil(dish.nr * 0.4), nt: 2 * dish.nt }); dishFine.setFloor(2 * WATER_N)
      } else {
        dish = null
        water = new WaterSurface({ ...o, N: WATER_N, ambient: 1e-7, depth: m.depth, film: m.film })
        fine = new WaterSurface({ ...o, N: 2 * WATER_N })
      }
      limiter = new BandLimiter(m.fs, m.fTop, win.stride); queue = [0]; depth = m.depth; lastInfo = 0
    } else if (m.type === 'drive') {
      sand?.setDrive(...m.xy)
    } else if (m.type === 'mark') {
      if (water) water.best = null
      if (dish) dish.best = null
    } else if (m.type === 'feed') {
      const t0 = performance.now()
      if (sand) {
        sand.feed(m.samples, m.scale)
        const n = sand.n; const xy = new Float32Array(2 * n); const x = sand.x; const y = sand.y
        for (let i = 0; i < n; i++) { xy[2 * i] = x[i]; xy[2 * i + 1] = y[i] }
        const state = Uint8Array.from(sand.state)
        let info: PlateInfo | undefined
        if (lead && sand.time - lastInfo >= 0.239) { info = plateInfo(sand); lastInfo = sand.time }
        post({ type: 'frame', media: 'plate', id: m.id, start: sand.start, t: sand.time, xy, state,
          bounces: sand.bounces, busyMs: performance.now() - t0, info },
        [xy.buffer, state.buffer, ...(info ? [info.rms.buffer] : [])])
      } else if ((dish || (water && fine)) && limiter) {
        const w = (dish ?? water)!
        limiter.push(m.samples, m.scale, queue)
        let shots = 0
        const steps = (queue.length - 1) >> 1
        // Exposure: light is averaged over this frame like a camera shutter.
        const parts = Math.max(1, Math.min(4, Math.ceil(steps / 4)))
        let done = 0
        for (let p = 1; p <= parts && steps > 0; p++) {
          const to = Math.round((steps * p) / parts)
          w.advance(queue, to - done, 2 * done); done = to
          if (w.broken) break
          if (dish) { dishFine!.copyFrom(dish); dishFine!.expose(depth) } else { fine!.copyFrom(water!); fine!.render(); fine!.expose(depth) }
          shots++
        }
        queue = queue.slice(2 * steps)
        const light = shots ? (dish ? dishFine! : fine!).takeLight(shots) : null
        let info: WaterInfo | undefined
        if (t0 - lastInfo >= 200 || w.broken || (dish && !told)) { info = dish ? dishInfo(dish) : waterInfo(water!); lastInfo = t0 }
        post({ type: 'frame', media: 'water', id: m.id, t: w.t, light, size: 2 * WATER_N, L: dish ? (2 * dish.R * 2 * WATER_N) / (2 * WATER_N - 4) : water!.L,
          busyMs: performance.now() - t0, broken: w.broken, info }, light ? [light.buffer] : [])
      }
    }
  } catch (e) {
    post({ type: 'error', message: e instanceof Error ? e.message : String(e) })
  }
}
