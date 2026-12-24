// engine.ts — sound in, physics out. Owns the audio clock and the workers.
//
// One chunk of samples goes to the physics first; only when its result is back
// is the same chunk played. What is heard, what drives the plate or the water
// and what is drawn are therefore the same samples at the same moment. When the
// physics cannot keep up it is never sped up or skipped: the sound is muted and
// the picture runs at the speed of the calculation, which is displayed.
//
// PUT-IN     : the order "compute, then play". EMERGED : nothing.
// CLAIM-TIER : display/transport only; no physics here.
// FLOORS     : pictures follow the sound by the browser's reported output
//              latency; the microphone cannot wait, so lost sound is counted.
import { PLATE_A } from './modalPlate'
import type { FromWorker, Media, PlateInfo, ToWorker, WaterInfo } from './protocol'
import { MicSource, type SoundSource } from './sources'
import { spectrum } from './analysis'
import type { DishModes } from './dish'

export const FS = 48000
const BLOCK = 480                       // 10 ms: the sand's own block length

export interface Setup {
  media: Media; seed: number
  count: number; drive: [number, number]
  fTop: number; depth: number; film: boolean
  /** radius of a round dish [m]; 0 = open water without walls */
  dish: number
}
export interface View {
  id: number; t: number
  xy: Float32Array | null; state: Uint8Array | null
  light: Float32Array | null; size: number; L: number
}
export interface Status {
  playing: boolean; t: number
  /** physics time already computed; up to ~0.25 s ahead of what is shown (t) */
  computed: number
  /** seconds of physics per second of real time the device can deliver */
  capacity: number; muted: boolean
  alive: number; count: number; flying: number
  peak: number; droppedS: number
  plate: PlateInfo | null; water: WaterInfo | null; broken: boolean
  /** free oscillations of the round dish, once known */
  modes: DishModes | null
  spectrum: Float32Array | null
}

export class ListenEngine {
  ctx: AudioContext | null = null
  source: SoundSource | null = null
  setup: Setup
  /** N per full scale (plate) or m/s^2 per full scale (water) */
  scale = 1
  /** < 1: slow motion (muted); the physics is the same, only watched slower */
  slow = 1
  onView: (v: View) => void = () => {}
  onStatus: (s: Status) => void = () => {}
  /** Every measurement, also while the tab is hidden and nothing is drawn. */
  onInfo: (t: number, plate: PlateInfo | null, water: WaterInfo | null) => void = () => {}
  onError: (m: string) => void = () => {}
  onEnd: () => void = () => {}
  status: Status
  private out: GainNode | null = null
  private workers: Worker[] = []
  private gen = 0
  private nextId = 0
  private pending = new Map<number, { left: number; samples: Float32Array; view: View; busy: number; flying: number; alive: number }>()
  private ready: { at: number; view: View }[] = []
  private nextTime = 0
  private lastDrawn = 0
  private slowDebt = 0
  private paceAt = 0                    // ms: earliest time for the next muted chunk
  private raf = 0
  private timer = 0
  private ring = new Float32Array(8192)
  private lastPeakT = 0
  private nodes = new Set<AudioBufferSourceNode>()
  private droppedBefore = 0             // by microphones already released
  private muted = false

  constructor(setup: Setup) {
    this.setup = setup
    this.status = this.fresh()
    const tick = (now: number) => { this.draw(now); this.raf = requestAnimationFrame(tick) }
    this.raf = requestAnimationFrame(tick)
    // A timer keeps feeding while the tab's animation frames are throttled.
    this.timer = window.setInterval(() => this.pump(), 15)
    this.reset(setup)
  }

  private fresh(): Status {
    return { playing: false, t: 0, computed: 0, capacity: 0, muted: false, alive: this.setup.count, count: this.setup.count,
      flying: 0, peak: 0, droppedS: 0, plate: null, water: null, modes: null, broken: false, spectrum: null }
  }

  async audio(): Promise<AudioContext> {
    if (!this.ctx) {
      this.ctx = new AudioContext({ sampleRate: FS, latencyHint: 'interactive' })
      this.newOutput()
    }
    await this.ctx.resume()
    return this.ctx
  }
  private newOutput(): void {
    this.out = this.ctx!.createGain(); this.out.gain.value = 0.25
    this.out.connect(this.ctx!.destination)
  }
  /** Drop everything scheduled but not yet heard (15 ms fade, no click). */
  private hush(): void {
    if (!this.ctx || !this.nodes.size) return
    const t = this.ctx.currentTime
    this.out!.gain.setTargetAtTime(0, t, 0.004)
    this.nodes.forEach((n) => n.stop(t + 0.015)); this.nodes.clear()
    this.newOutput()
  }

  setSource(s: SoundSource | null): void {
    if (this.source && this.source !== s) {
      if (this.source instanceof MicSource) this.droppedBefore += this.source.droppedS
      this.source.dispose()
    }
    this.source = s
  }

  /** New sand / new water. Keeps the source. */
  reset(setup: Setup): void {
    this.setup = setup
    const gen = ++this.gen
    this.hush()
    this.workers.forEach((w) => w.terminate())
    this.pending.clear(); this.ready = []; this.nextTime = 0; this.muted = false; this.ring.fill(0)
    this.droppedBefore = this.source instanceof MicSource ? -this.source.droppedS : 0
    const playing = this.status.playing
    this.status = { ...this.fresh(), playing }
    const cores = navigator.hardwareConcurrency || 4
    const n = setup.media === 'water' ? 1 : Math.max(1, Math.min(6, cores - 1, Math.ceil(setup.count / 200)))
    this.workers = Array.from({ length: n }, () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }))
    this.workers.forEach((w, i) => {
      w.onmessage = (e: MessageEvent<FromWorker>) => { if (gen === this.gen) this.receive(e.data) }
      w.onerror = (e) => { e.preventDefault(); if (gen === this.gen) this.fail(e.message || '計算ワーカーが起動できませんでした') }
      const init: ToWorker = setup.media === 'plate'
        ? { type: 'plate', fs: FS, count: setup.count, seed: setup.seed, drive: setup.drive, lead: i === 0,
          start: Math.floor((setup.count * i) / n), end: Math.floor((setup.count * (i + 1)) / n) }
        : { type: 'water', fs: FS, fTop: setup.fTop, seed: setup.seed, depth: setup.depth, film: setup.film, dish: setup.dish }
      w.postMessage(init)
      // an empty feed returns the initial state so that it can be drawn
      w.postMessage({ type: 'feed', id: -1, samples: new Float32Array(0), scale: 0 } satisfies ToWorker)
    })
    this.pending.set(-1, this.slot(new Float32Array(0), -1))
    this.onStatus(this.status)
  }

  private slot(samples: Float32Array, id: number) {
    const c = this.setup.count; const plate = this.setup.media === 'plate'
    return { left: this.workers.length, samples, busy: 0, flying: 0, alive: 0,
      view: { id, t: 0, xy: plate ? new Float32Array(2 * c) : null, state: plate ? new Uint8Array(c) : null, light: null, size: 0, L: 0 } as View }
  }

  /** Start looking for the strongest moment afresh. */
  mark(): void { this.workers.forEach((w) => w.postMessage({ type: 'mark' } satisfies ToWorker)) }

  setDrive(xy: [number, number]): void {
    const r = Math.hypot(...xy); const k = r > PLATE_A ? PLATE_A / r : 1
    this.setup = { ...this.setup, drive: [xy[0] * k, xy[1] * k] }
    this.workers.forEach((w) => w.postMessage({ type: 'drive', xy: this.setup.drive } satisfies ToWorker))
  }

  async play(): Promise<void> {
    await this.audio()
    if (this.source instanceof MicSource) this.source.trim(0, false)
    this.slowDebt = 0
    this.status = { ...this.status, playing: true }
    this.onStatus(this.status)
    this.pump()
  }

  /** Freezes time: the audio clock stops, so sound already computed waits with
   *  its pictures and continues seamlessly after play(). */
  pause(): void {
    void this.ctx?.suspend()
    this.status = { ...this.status, playing: false }
    this.onStatus(this.status)
  }

  private fail(m: string): void {
    this.pause()
    if (this.source instanceof MicSource) this.setSource(null)
    this.onError(m)
  }

  private get chunk(): number {
    // Sand moves over many periods: 20 ms frames. Water needs a frame rate of
    // its own when it is watched slower than real time.
    if (this.setup.media === 'plate') return 2 * BLOCK
    if (this.slow < 1) return Math.max(16, Math.round(FS / 60 * this.slow))
    // Behind real time: about 60 pictures per second of watching, so that
    // drawing never eats the time the physics needs.
    return this.muted ? Math.max(32, Math.min(800, Math.round((FS / 60) * this.status.capacity))) : 800
  }

  private pump(): void {
    const s = this.source
    if (!this.status.playing || !s || !this.ctx) return
    if (this.status.broken) { if (this.drained) { this.prune(); this.pause() } return }
    const waiting = [...this.pending.keys()].filter((k) => k >= 0).length
    const lead = this.muted || this.slow < 1 || s.kind === 'mic' ? 0 : Math.max(0, this.nextTime - this.ctx.currentTime)
    let room = Math.max(0, 3 - waiting)
    if (lead > 0.2) room = 0
    while (room-- > 0) {
      if (this.slow < 1) {                       // paced by the display
        if (this.slowDebt < 1) return
        this.slowDebt = Math.min(3, this.slowDebt - 1)
      }
      const n = this.chunk
      if (this.muted && this.slow === 1 && s.kind !== 'mic') {   // never faster than real time
        const now = performance.now()
        if (now < this.paceAt - 20) return
        this.paceAt = Math.max(this.paceAt, now - 100) + (1000 * n) / FS
      }
      const x = s.pull(n)
      if (!x) {
        if (s.ended && !this.pending.size && this.drained) { this.prune(); this.pause(); this.onEnd() }
        return
      }
      const id = this.nextId++
      this.pending.set(id, this.slot(x, id))
      this.workers.forEach((w) => {
        const c = x.slice()
        w.postMessage({ type: 'feed', id, samples: c, scale: this.scale } satisfies ToWorker, [c.buffer])
      })
    }
  }

  private receive(m: FromWorker): void {
    if (m.type === 'error') { this.fail(m.message); return }
    const p = this.pending.get(m.id)
    if (!p) return
    p.busy = Math.max(p.busy, m.busyMs); p.view.t = m.t; this.status.computed = Math.max(this.status.computed, m.t)
    if (m.media === 'plate') {
      p.view.xy!.set(m.xy, 2 * m.start); p.view.state!.set(m.state, m.start)
      for (const v of m.state) { if (v !== 2) p.alive++; if (v === 0) p.flying++ }
      if (m.info) { this.status.plate = m.info; this.onInfo(m.t, m.info, null) }
    } else {
      p.view.light = m.light; p.view.size = m.size; p.view.L = m.L
      if (m.info) { this.status.water = m.info; if (m.info.modes) this.status.modes = m.info.modes; this.onInfo(m.t, null, m.info) }
      if (m.broken) this.status.broken = true
    }
    if (--p.left > 0) return
    this.pending.delete(m.id)
    this.finish(p.samples, p.view, p.busy, p.alive, p.flying)
    this.pump()
  }

  private finish(x: Float32Array, view: View, busy: number, alive: number, flying: number): void {
    const s = this.status
    if (x.length) {
      const sec = x.length / FS
      // capacity: average over about half a second of physics
      const cost = busy / 1000 / sec; const g = Math.min(1, sec / 0.4)
      const prev = s.capacity > 0 ? 1 / s.capacity : cost
      s.capacity = 1 / Math.max(1e-6, prev + (cost - prev) * g)
      this.ring.copyWithin(0, x.length); this.ring.set(x, this.ring.length - x.length)
      if (this.muted ? s.capacity > 1.25 : s.capacity < 1.05) this.muted = !this.muted
    }
    let at = 0
    const ctx = this.ctx
    if (x.length && ctx && this.source?.kind !== 'mic' && !this.muted && this.slow === 1) {
      const t0 = ctx.currentTime
      if (this.nextTime < t0 + 0.01) this.nextTime = t0 + 0.08
      const b = ctx.createBuffer(1, x.length, FS); b.copyToChannel(x as Float32Array<ArrayBuffer>, 0)
      const n = ctx.createBufferSource(); n.buffer = b; n.connect(this.out!); n.start(this.nextTime)
      this.nodes.add(n); n.onended = () => { this.nodes.delete(n); n.disconnect() }
      at = this.nextTime + (ctx.outputLatency || 0)
      this.nextTime += x.length / FS
    }
    this.ready.push({ at, view })
    this.prune()
    s.muted = this.muted || this.slow < 1
    if (view.xy) { s.alive = alive; s.flying = flying }
    if (this.source instanceof MicSource) s.droppedS = this.droppedBefore + this.source.droppedS
  }

  /** Everything computed so far has been heard / is due on screen. */
  private get drained(): boolean {
    const t = this.ctx?.currentTime ?? 0
    return this.ready.every((r) => r.at <= t)
  }
  /** Forget pictures overtaken by a newer due one. The display does it too, but
   *  its animation frames stop while the tab is in the background. */
  private prune(): void {
    const t = this.ctx?.currentTime ?? 0
    while (this.ready.length > 1 && this.ready[1].at <= t) this.ready.shift()
    if (this.ready[0]?.at <= t) this.status.t = this.ready[0].view.t
  }

  private draw(now: number): void {
    const dt = Math.min(0.1, (now - this.lastDrawn) / 1000)
    this.lastDrawn = now
    if (this.slow < 1 && this.status.playing) { this.slowDebt = Math.min(3, this.slowDebt + dt * 60); this.pump() }
    let v: View | null = null
    const t = this.ctx?.currentTime ?? 0
    while (this.ready.length && this.ready[0].at <= t) v = this.ready.shift()!.view
    if (v) {
      this.status.t = v.t
      if (v.xy || v.light) this.onView(v)
    }
    if (now - this.lastPeakT > 100) {
      this.lastPeakT = now
      let pk = 0
      for (let i = this.ring.length - 4800; i < this.ring.length; i++) pk = Math.max(pk, Math.abs(this.ring[i]))
      this.status.peak = pk
      this.status.spectrum = spectrum(this.ring, FS)
      this.status = { ...this.status }
      this.onStatus(this.status)
    }
  }

  dispose(): void {
    cancelAnimationFrame(this.raf); clearInterval(this.timer)
    this.gen++
    this.workers.forEach((w) => w.terminate())
    this.source?.dispose()
    void this.ctx?.close()
  }
}
