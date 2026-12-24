// sources.ts — where the sound comes from. Every source hands out plain samples
// (full scale = 1); the SAME samples are played and used as the drive.
// No source prefers, snaps to or boosts any frequency.
// PUT-IN     : the sound. EMERGED : nothing. CLAIM-TIER : observed (microphone,
//              file) / exact (tone).
// FLOORS     : microphones and browsers colour the sound; stereo becomes mono.

export interface SoundSource {
  readonly kind: 'tone' | 'file' | 'mic'
  /** Next n samples, or null when they are not available yet. */
  pull(n: number): Float32Array | null
  readonly ended: boolean
  dispose(): void
}

/** Sine with continuous phase; frequency and level glide over ~20 ms so that a
 *  slider does not produce clicks. Optional slow logarithmic sweep. */
export class ToneSource implements SoundSource {
  readonly kind = 'tone' as const
  readonly ended = false
  private theta = 0
  private f: number
  private a = 0
  level = 1
  target: number
  sweep: { to: number; octPerS: number } | null = null
  onSweepEnd: (() => void) | null = null
  constructor(private readonly fs: number, hz: number) { this.f = this.target = hz }
  /** Glide slowly upwards from the present pitch, or from `from` if given. */
  startSweep(to: number, octPerS: number, from?: number): void {
    if (from !== undefined) this.f = from
    this.target = this.f; this.sweep = { to, octPerS }
  }
  /** Stay at the pitch reached so far. */
  stopSweep(): void { this.target = this.hz; this.sweep = null }
  get hz(): number { return this.sweep ? this.f : this.target }
  pull(n: number): Float32Array {
    const out = new Float32Array(n); const g = 1 - Math.exp(-1 / (0.02 * this.fs))
    for (let i = 0; i < n; i++) {
      if (this.sweep) {
        this.f *= 2 ** (this.sweep.octPerS / this.fs)
        if (this.f >= this.sweep.to) { this.f = this.target = this.sweep.to; this.sweep = null; this.onSweepEnd?.() }
      } else this.f += (this.target - this.f) * g
      this.a += (this.level - this.a) * g
      this.theta += (2 * Math.PI * this.f) / this.fs
      if (this.theta > Math.PI) this.theta -= 2 * Math.PI
      out[i] = this.a * Math.sin(this.theta)
    }
    return out
  }
  dispose(): void { /* nothing to release */ }
}

/** Decoded recording, mixed down to mono. */
export class FileSource implements SoundSource {
  readonly kind = 'file' as const
  pos = 0
  constructor(readonly data: Float32Array, readonly name: string) {}
  get ended(): boolean { return this.pos >= this.data.length }
  pull(n: number): Float32Array | null {
    if (this.ended) return null
    const out = new Float32Array(n)
    out.set(this.data.subarray(this.pos, Math.min(this.pos + n, this.data.length)))
    this.pos += n
    return out
  }
  dispose(): void { /* nothing to release */ }
}

export async function decodeFile(file: File, fs: number): Promise<FileSource> {
  // An offline context fixes the sample rate, so a file gives the same samples
  // (and therefore the same physics) on every start.
  const ctx = new OfflineAudioContext(1, 1, fs)
  const buf = await ctx.decodeAudioData(await file.arrayBuffer())
  const out = new Float32Array(buf.length)
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const d = buf.getChannelData(c)
    for (let i = 0; i < d.length; i++) out[i] += d[i] / buf.numberOfChannels
  }
  return new FileSource(out, file.name)
}

const CAPTURE_JS = `registerProcessor('capture', class extends AudioWorkletProcessor {
  process(inputs) {
    const c = inputs[0]
    if (c && c.length) {
      const o = new Float32Array(c[0].length)
      for (const ch of c) for (let i = 0; i < o.length; i++) o[i] += ch[i] / c.length
      this.port.postMessage(o, [o.buffer])
    }
    return true
  }
})`

/** Live microphone. Samples that the physics cannot keep up with are dropped
 *  (never silently: droppedS), with a short fade so the cut itself does not hit
 *  the plate as an artificial click. */
export class MicSource implements SoundSource {
  readonly kind = 'mic' as const
  private parts: Float32Array[] = []
  private have = 0
  private fadeIn = 480
  droppedS = 0
  ended = false
  private constructor(
    private readonly fs: number, private readonly stream: MediaStream, private readonly nodes: AudioNode[],
    /** browser-side processing that could not be switched off */
    readonly processed: string[],
  ) {}

  static async open(ctx: AudioContext): Promise<MicSource> {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('このブラウザ／ページではマイクを使えません（httpsが必要です）')
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })
    try {
      const url = URL.createObjectURL(new Blob([CAPTURE_JS], { type: 'application/javascript' }))
      try { await ctx.audioWorklet.addModule(url) } finally { URL.revokeObjectURL(url) }
      const src = ctx.createMediaStreamSource(stream)
      const node = new AudioWorkletNode(ctx, 'capture', { numberOfInputs: 1, numberOfOutputs: 1 })
      const mute = ctx.createGain(); mute.gain.value = 0      // never played back
      src.connect(node).connect(mute).connect(ctx.destination)
      const st = stream.getAudioTracks()[0].getSettings() as Record<string, unknown>
      const processed = [['echoCancellation', 'エコー除去'], ['noiseSuppression', '雑音除去'], ['autoGainControl', '自動音量']]
        .filter(([k]) => st[k] === true).map(([, v]) => v)
      const mic = new MicSource(ctx.sampleRate, stream, [src, node, mute], processed)
      node.port.onmessage = (e: MessageEvent<Float32Array>) => mic.accept(e.data)
      stream.getAudioTracks()[0].onended = () => { mic.ended = true }
      return mic
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop())
      throw e
    }
  }

  accept(x: Float32Array): void {
    this.parts.push(x); this.have += x.length
    if (this.have > 0.5 * this.fs) this.trim(Math.round(0.1 * this.fs))
  }

  /** Keep only the newest `keep` samples (also used after a pause). */
  trim(keep: number, count = true): void {
    if (this.have <= keep) return
    const all = this.join(); const cut = all.length - keep
    // 5 ms fade-out of the old end, 10 ms fade-in of the new start
    const f = Math.min(240, cut)
    const head = all.slice(0, f)
    for (let i = 0; i < f; i++) head[i] *= 1 - (i + 1) / f
    this.parts = [head, all.slice(cut)]
    this.fadeIn = 480; this.fadeAt = f
    this.have = f + keep
    if (count) this.droppedS += (cut - f) / this.fs
  }
  private fadeAt = 0
  private join(): Float32Array {
    const a = new Float32Array(this.have); let o = 0
    for (const p of this.parts) { a.set(p, o); o += p.length }
    return a
  }
  pull(n: number): Float32Array | null {
    if (this.have < n) return null
    const all = this.join(); const out = all.slice(0, n)
    this.parts = [all.slice(n)]; this.have -= n
    for (let i = 0; i < n && this.fadeIn > 0; i++) {
      if (this.fadeAt > 0) { this.fadeAt--; continue }
      out[i] *= 1 - this.fadeIn-- / 480
    }
    return out
  }
  dispose(): void {
    this.stream.getTracks().forEach((t) => t.stop())
    this.nodes.forEach((n) => n.disconnect())
    this.ended = true
  }
}
