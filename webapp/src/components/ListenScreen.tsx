// ListenScreen.tsx — sound in, plate/water out: controls, picture and readouts.
// PUT-IN     : the user's settings. EMERGED : everything the readouts report.
// CLAIM-TIER : measured (within the models).
// FLOORS     : force and acceleration are knob values, not calibrations; wave
//              directions are only reported as settled where c005 settled them.
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { FileAudio, Mic, Pause, Play, RotateCcw, Waves, AudioLines } from 'lucide-react'
import { FS, ListenEngine, type Setup, type Status, type View } from '../listen/engine'
import { decodeFile, FileSource, MicSource, ToneSource } from '../listen/sources'
import { PLATE_A, PLATE_MODES } from '../listen/modalPlate'
import { drawPlate, drawSpectrum, drawWater, plateMap } from '../listen/draw'
import { DEPTH, DISH0, LEVEL0, type SourceKind } from '../listen/defaults'
import { FLAT_RMS, rippleK, WATER, windowFor } from '../listen/water'
import { onsetAt, strongestForWater } from '../listen/analysis'
import { dishOnset, dishTop, WALL_SLOPE } from '../listen/dish'
import type { Media, PlateInfo, WaterInfo } from '../listen/protocol'
import { addRecord, APP_VERSION, type RunRecord, type RunSettings } from '../records'

/** round dishes offered, diameter in cm */
const DISHES = [3, 4, 5, 8, 12]
const BANDS = [70, 140, 280, 560, 1100]
const COUNTS = [500, 2000, 5000, 10000]
const F_MIN = 20
const F_MAX: Record<Media, number> = { plate: 4600, water: 2000 }
const LEVEL_RANGE: Record<Media, [number, number]> = { plate: [0.01, 200], water: [0.1, 2000] }

const lerpLog = (v: number, [a, b]: [number, number]) => a * Math.pow(b / a, v / 1000)
const posLog = (x: number, [a, b]: [number, number]) => (Math.log(x / a) / Math.log(b / a)) * 1000
const sig = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x >= 1 ? x.toFixed(2) : x.toPrecision(2))
const len = (m: number) => (m >= 1e-3 ? `${(m * 1e3).toFixed(2)}mm` : m >= 1e-6 ? `${(m * 1e6).toFixed(m >= 1e-5 ? 0 : 1)}µm` : `${(m * 1e9).toFixed(0)}nm`)
const modeName = (m: { m: number; n: number }) =>
  [m.m ? `放射${m.m}本` : '', m.n ? `輪${m.n}本` : ''].filter(Boolean).join('＋')

/** Smallest band whose window still represents a drive at f. */
const autoTop = (f: number) => Math.max(F_MIN, Math.min(2000, f))

/** c005 settled the directions (square) only where surface tension carries the
 *  ripple (440 Hz: 98.5 %); elsewhere the answer depends on seed and window.
 *  A pair also has to have stayed the same for 3 s. */
const settled = (w: WaterInfo) => {
  if (!w.lambda_mm || w.steadyS < 3) return false
  const s = (WATER.sigma / WATER.rho) * ((2000 * Math.PI) / w.lambda_mm) ** 2
  return s / (WATER.g + s) >= 0.98
}

export interface Preset { settings: RunSettings; partial: boolean; nonce: number }

const Seg = ({ on, onClick, children, disabled }: { on: boolean; onClick: () => void; children: ReactNode; disabled?: boolean }) => (
  <button type="button" aria-pressed={on} disabled={disabled} onClick={onClick}
    className={`flex-1 min-h-[40px] px-2 rounded text-[13px] font-ui flex items-center justify-center gap-1.5 ${on ? 'bg-[var(--plate)] text-white' : 'text-[var(--text2)]'}`}>{children}</button>
)

export default function ListenScreen({ preset, active }: { preset: Preset | null; active: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const specCanvas = useRef<HTMLCanvasElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const engine = useRef<ListenEngine | null>(null)
  const view = useRef<View | null>(null)
  const map = useRef<{ info: PlateInfo | null; cv: HTMLCanvasElement | null }>({ info: null, cv: null })
  // `best` = readouts at the moment of strongest motion of the run
  const run = useRef<{ settings: RunSettings; changes: RunRecord['changes']; saved: boolean; droppedBefore: number; best: { t: number; plate: PlateInfo | null; water: WaterInfo['best'] } | null } | null>(null)
  const fileRef = useRef<FileSource | null>(null)
  const token = useRef(0)

  const [media, setMedia] = useState<Media>('plate')
  const [source, setSource] = useState<SourceKind>('tone')
  const [hz, setHz] = useState(152)
  const [hzText, setHzText] = useState('152.0')
  const [sweeping, setSweeping] = useState(false)
  const [levels, setLevels] = useState(LEVEL0)
  const [count, setCount] = useState(2000)
  const [seed, setSeed] = useState(12345)
  const [drive, setDrive] = useState<[number, number]>([0, 0])
  const [band, setBand] = useState(140)
  const [film, setFilm] = useState(true)              // false = ideally clean surface
  const [dishes, setDishes] = useState(DISH0)
  const dish = dishes[source]
  const [slow, setSlow] = useState(false)
  const [showMap, setShowMap] = useState(false)
  const [fileName, setFileName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [note, setNote] = useState('')
  const [st, setSt] = useState<Status | null>(null)
  const level = levels[media][source]
  const topFix = useRef<number | null>(null)          // tone window taken over from a record
  const live = useRef({ media, source, hz, level, seed, count, drive, band, film, dishes })
  live.current = { media, source, hz, level, seed, count, drive, band, film, dishes }
  const showMapRef = useRef(showMap); showMapRef.current = showMap

  const paint = useCallback(() => {
    const cv = canvas.current
    if (!cv) return
    if (live.current.media === 'plate') {
      const info = engine.current?.status.plate ?? null
      if (map.current.info !== info) map.current = { info, cv: plateMap(info) }
      drawPlate(cv, view.current, showMapRef.current ? map.current.cv : null)
    } else drawWater(cv, view.current)
  }, [])

  const setupOf = (o: Partial<typeof live.current> = {}): Setup => {
    const c = { ...live.current, ...o }
    const R = c.dishes[c.source] / 200; const fTop = c.source === 'tone' ? topFix.current ?? autoTop(c.hz) : c.band
    return { media: c.media, seed: c.seed, count: c.count, drive: c.drive, depth: DEPTH, film: c.film, dish: R,
      fTop: R ? Math.min(fTop, dishTop(R)) : fTop }
  }

  /** Write the finished run into the record room (once, if anything ran). */
  const finalize = useCallback(() => {
    const r = run.current; const e = engine.current
    if (!r || r.saved || !e) return
    const own = e.status.computed - (r.settings.continued_from_s ?? 0)       // this record's share of the clock
    if (own < 1) return
    r.saved = true
    const s = e.status; const best = r.best; const live2 = s.water
    // below these the live screen calls the plate / the water still
    const w = best?.water && best.water.rms > FLAT_RMS ? best.water : null
    const m = best?.plate && best.plate.modes[0].rms_m > 1e-8 ? best.plate.modes[0] : null; const at = w || m ? best!.t : null
    const moving = w && live2 && live2.rms > FLAT_RMS ? live2 : null; const dropped = s.droppedS - r.droppedBefore
    const pl = r.settings.media === 'plate'
    const name = r.settings.source === 'tone' ? `${r.settings.hz?.toFixed(1)}${r.changes.some((c) => c[1] === 'hz' || c[1].startsWith('sweep')) ? `→${live.current.hz.toFixed(1)}` : ''}Hz` : r.settings.source === 'mic' ? 'マイク' : `ファイル ${r.settings.source_name ?? ''}`
    const now = new Date()
    const ok = addRecord({
      schema: 'physicymatics.ledger.v0', run_id: `app-${now.getTime().toString(36)}`, ts: now.toISOString(), actor: 'human-app',
      tier: pl ? 'TIER1' : 'TIER2', claim_tier: 'measured', app_version: APP_VERSION,
      summary: `${pl ? '板と砂' : '水'}・${name}・${own.toFixed(1)}秒`, settings: r.settings, changes: r.changes,
      result: pl
        ? { physics_s: own, grains_left: s.alive, grains: s.count, peak_at_s: at, peak_mode_hz: m?.f_hz ?? null, peak_mode_rms_m: m?.rms_m ?? null, mic_dropped_s: dropped }
        : { physics_s: own, peak_at_s: at, peak_height_m: w?.max ?? null, wavelength_mm: w?.lambda_mm ?? null, response_hz: moving?.responseHz ?? null, end_angle_deg: moving?.pairDeg ?? null, end_angle_share: moving?.pairShare ?? null, around_count: moving?.around?.m ?? null, around_share: moving?.around?.share ?? null, end_angle_settled: moving && !moving.around && settled(moving) ? 1 : 0, long_waves_from_s: live2?.longFrom ?? null, broken: s.broken ? 1 : 0, mic_dropped_s: dropped },
    })
    if (!ok) setNote('記録を端末に保存できませんでした（保存領域がありません）')
  }, [])

  /** A record that is closed must not leave a sweep running into the next one. */
  const endSweep = useCallback(() => {
    const s = engine.current?.source
    if (s instanceof ToneSource && s.sweep) { s.stopSweep(); live.current.hz = s.hz; setHz(s.hz); setHzText(s.hz.toFixed(1)) }
    setSweeping(false)
  }, [])

  const change = (name: string, value: number | string) => {
    const e = engine.current
    if (run.current && e && !run.current.saved) {
      const c = run.current.changes; const last = c[c.length - 1]
      if (last && last[1] === name && e.status.t - last[0] < 0.3) last[2] = value
      else if (c.length === 500) c.push([e.status.t, 'later_changes_not_recorded', 1])
      else if (c.length < 500) c.push([Math.round(e.status.t * 1000) / 1000, name, value])
    }
  }

  const restart = useCallback((o: Partial<typeof live.current> = {}) => {
    const e = engine.current
    if (!e) return
    finalize(); run.current = null; view.current = null
    if (fileRef.current) fileRef.current.pos = 0      // a new run hears the file from its start
    live.current = { ...live.current, ...o }
    // A new run hears its tone from the start (phase 0), so it can be repeated.
    if (e.source instanceof ToneSource) { e.setSource(new ToneSource(FS, live.current.hz)); setSweeping(false) }
    e.reset(setupOf())
    paint()
  // setupOf only reads refs
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finalize, paint])

  useEffect(() => {
    const e = new ListenEngine(setupOf())
    engine.current = e
    e.onView = (v) => { view.current = v; paint() }
    e.onStatus = setSt
    e.onInfo = (t, plate, water) => {
      const r = run.current
      if (!r || r.saved) return
      const b = r.best
      if (plate && !((b?.plate?.modes[0].rms_m ?? -1) >= plate.modes[0].rms_m)) r.best = { t, plate, water: null }
      // a record that continues an older run only reports moments of its own
      if (water?.best && water.best.t >= (r.settings.continued_from_s ?? 0)) r.best = { t: water.best.t, plate: null, water: water.best }
    }
    e.onError = (m) => setError(m)
    e.onEnd = () => { finalize(); setNote('再生が終わりました') }
    const size = () => {
      const cv = canvas.current; const box = stage.current
      if (cv && box) {
        const d = Math.min(3, window.devicePixelRatio || 1); const w = Math.round(cv.clientWidth * d)
        if (w && cv.width !== w) { cv.width = cv.height = w }
        paint()
      }
    }
    const ro = new ResizeObserver(size); if (stage.current) ro.observe(stage.current)
    size()
    return () => { finalize(); ro.disconnect(); e.dispose(); engine.current = null }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => { if (engine.current) engine.current.scale = level }, [level])
  useEffect(() => { if (engine.current) engine.current.slow = slow && media === 'water' ? 1 / 20 : 1 }, [slow, media])
  useEffect(paint, [showMap, paint])
  useEffect(() => { const e = engine.current; if (st?.broken && e?.source instanceof MicSource) e.setSource(null) }, [st?.broken])
  // Leaving the screen stops the sound and closes the record.
  useEffect(() => { if (!active) { token.current++; const e = engine.current; e?.pause(); if (e?.source instanceof MicSource) e.setSource(null); endSweep(); finalize() } }, [active, finalize, endSweep])
  useEffect(() => {
    const leave = () => { token.current++; const e = engine.current; e?.pause(); if (e?.source instanceof MicSource) e.setSource(null); endSweep(); finalize() }
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [finalize, endSweep])
  useEffect(() => {
    const cv = specCanvas.current
    if (cv) drawSpectrum(cv, st?.spectrum ?? null, FS, media === 'plate' ? PLATE_MODES.map((m) => m.f_hz) : [])
  }, [st, media])

  const stopSource = () => { token.current++; engine.current?.pause(); engine.current?.setSource(null); setSweeping(false) }

  const pickMedia = (m: Media) => {
    if (m === media) return
    stopSource(); topFix.current = null; setMedia(m); setError(''); setNote('')
    let f = hz
    if (source === 'tone') { f = m === 'plate' ? 152 : 60; setHz(f); setHzText(f.toFixed(1)) }
    restart({ media: m, hz: f })
  }
  const pickSource = (s: SourceKind) => {
    if (s === source) return
    stopSource(); topFix.current = null; setSource(s); setError(''); setNote('')
    if (media === 'plate' && s !== 'tone' && drive[0] === 0 && drive[1] === 0) setNote('中央を押すと輪の模様しか出ません。押す点（橙）を動かすと、多くの音に反応します')
    restart({ source: s })
  }

  const begin = (fresh = false) => {
    const e = engine.current!; const c = live.current
    if (!run.current || run.current.saved) {
      e.mark()
      const s = c.source
      run.current = { saved: false, droppedBefore: e.status.droppedS, best: null, changes: [], settings: {
        media: c.media, source: s, seed: c.seed,
        // the state was carried over from an earlier run: not a fresh start
        ...(e.status.computed > 0 && !fresh ? { continued_from_s: e.status.computed } : {}),
        ...(s === 'tone' ? { hz: c.hz } : s === 'file' ? { source_name: fileRef.current?.name } : {}),
        ...(c.media === 'plate' ? { level_n: c.level, count: c.count, drive_m: c.drive } : { level_ms2: c.level, f_top_hz: e.setup.fTop, depth_m: DEPTH, film: c.film, ...(c.dishes[s] ? { dish_d_m: c.dishes[s] / 100, wall_slope: WALL_SLOPE } : {}) }),
      } }
    }
  }
  const toggle = async () => {
    const e = engine.current
    if (!e || busy) return
    setError(''); setNote('')
    if (st?.playing) {
      e.pause()
      if (e.source instanceof MicSource) e.setSource(null)     // stopped means the microphone is off
      return
    }
    const my = ++token.current
    setBusy(true)
    try {
      const ctx = await e.audio()
      if (my !== token.current) { e.pause(); return }
      if (e.status.broken) restart()
      if (source === 'tone') {
        if (!(e.source instanceof ToneSource)) e.setSource(new ToneSource(FS, live.current.hz))
      } else if (source === 'file') {
        const f = fileRef.current
        if (!f) { setError('先に音のファイルを選んでください'); return }
        if (f.ended) restart()
        e.setSource(f)
      } else if (!(e.source instanceof MicSource) || e.source.ended) {
        const mic = await MicSource.open(ctx)
        if (my !== token.current || engine.current !== e) { mic.dispose(); e.pause(); return }
        e.setSource(mic)
        if (mic.processed.length) setNote(`この端末はマイク音に自動処理（${mic.processed.join('・')}）をかけています。音の大きさは変えられている可能性があります`)
      }
      e.scale = live.current.level
      begin()
      await e.play()
    } catch (x) {
      const n = x instanceof DOMException ? x.name : ''
      setError(n === 'NotAllowedError' ? 'マイクの使用が許可されていません。ブラウザの設定で許可してください'
        : n === 'NotFoundError' ? 'マイクが見つかりません' : `開始できませんでした: ${x instanceof Error ? x.message : String(x)}`)
    } finally { setBusy(false) }
  }

  const openFile = async (f: File | undefined) => {
    if (!f) return
    stopSource(); setError(''); setNote(''); setBusy(true)
    const my = token.current
    try {
      const s = await decodeFile(f, FS)
      if (my !== token.current) return
      fileRef.current = s; setFileName(f.name); restart()
    } catch { setError('この音のファイルは読み込めませんでした（mp3 / m4a / wav などを選んでください）') } finally { setBusy(false) }
  }

  const waterTimer = useRef(0)
  useEffect(() => () => clearTimeout(waterTimer.current), [])
  const tune = (f: number, text = true) => {
    const v = Math.max(F_MIN, Math.min(F_MAX[media], f))
    setHz(v); if (text) setHzText(v.toFixed(1))
    live.current.hz = v
    const s = engine.current?.source
    if (s instanceof ToneSource) { s.sweep = null; s.target = v }
    setSweeping(false); change('hz', v)
    if (media === 'water') {
      // The window is fitted to the tone. Outside its band it must be refitted.
      clearTimeout(waterTimer.current)
      waterTimer.current = window.setTimeout(() => {
        const e = engine.current
        if (!e || live.current.media !== 'water') return
        const cap = e.setup.dish ? dishTop(e.setup.dish) : Infinity          // the dish cannot be refitted beyond
        if ((v > e.setup.fTop * 1.02 && e.setup.fTop < cap) || v < e.setup.fTop * 0.8) {
          const playing = e.status.playing
          topFix.current = null; restart(); if (playing) begin(true)
          setNote('音の高さに合わせて、見る範囲を変え、水を張り直しました')
        }
      }, 350)
    }
  }
  const sweep = async () => {
    if (sweeping) { tune(hz); return }
    if (!st?.playing) await toggle()
    const s = engine.current?.source
    if (!(s instanceof ToneSource)) return
    const from = s.hz > 3000 ? 60 : undefined
    if (from) change('hz', from)
    s.startSweep(4600, 1 / 20, from)
    s.onSweepEnd = () => { live.current.hz = s.hz; setHz(s.hz); setHzText(s.hz.toFixed(1)); setSweeping(false) }
    change('sweep_oct_per_s', 1 / 20)
    setSweeping(true)
  }
  useEffect(() => {
    if (!sweeping) return
    const id = setInterval(() => {
      const s = engine.current?.source
      if (s instanceof ToneSource) { setHz(s.hz); setHzText(s.hz.toFixed(1)); live.current.hz = s.hz }
    }, 100)
    return () => clearInterval(id)
  }, [sweeping])

  const putLevel = (v: number) => {
    setLevels((l) => ({ ...l, [media]: { ...l[media], [source]: v } }))
    if (engine.current) engine.current.scale = v
    change(media === 'plate' ? 'level_n' : 'level_ms2', v)
  }
  const putDrive = (x: number, y: number) => {
    const r = Math.hypot(x, y); const k = r > PLATE_A ? PLATE_A / r : 1
    const p: [number, number] = [x * k, y * k]
    setDrive(p); live.current.drive = p; engine.current?.setDrive(p); change('drive_m', p.map((v) => v.toFixed(4)).join(','))
  }
  const dragDrive = (e: React.PointerEvent) => {
    if (!(e.currentTarget as Element).hasPointerCapture(e.pointerId) || !canvas.current) return
    const b = canvas.current.getBoundingClientRect(); const R = b.width * 0.48
    putDrive(((e.clientX - b.left - b.width / 2) / R) * PLATE_A, (-(e.clientY - b.top - b.height / 2) / R) * PLATE_A)
  }
  /** After the water broke: the file or tone from its start at half the strength.
   *  The finished record is closed first, so it keeps the strength it had. */
  const weaker = () => { const v = level / 2; restart({ level: v }); putLevel(v) }
  const reseed = () => { const s = seed + 1; setSeed(s); const playing = st?.playing; restart({ seed: s }); if (playing) begin(true); setNote('') }

  // "この設定を再現" from the record room
  useEffect(() => {
    if (!preset || !engine.current) return
    const p = preset.settings
    stopSource(); setError('')
    setMedia(p.media); setSource(p.source); setSeed(p.seed)
    const lv = (p.media === 'plate' ? p.level_n : p.level_ms2) ?? LEVEL0[p.media][p.source]
    setLevels((l) => ({ ...l, [p.media]: { ...l[p.media], [p.source]: lv } }))
    topFix.current = p.source === 'tone' ? p.f_top_hz ?? null : null
    const o: Partial<typeof live.current> = { media: p.media, source: p.source, seed: p.seed, level: lv }
    if (p.hz) { setHz(p.hz); setHzText(p.hz.toFixed(1)); o.hz = p.hz }
    if (p.media === 'water') { o.film = p.film ?? false; setFilm(o.film); o.dishes = { ...live.current.dishes, [p.source]: Math.round((p.dish_d_m ?? 0) * 100) }; setDishes(o.dishes) }   // records before the film existed: clean
    if (p.count) { setCount(p.count); o.count = p.count }
    if (p.drive_m) { setDrive(p.drive_m); o.drive = p.drive_m }
    if (p.f_top_hz && p.source !== 'tone') { setBand(p.f_top_hz); o.band = p.f_top_hz }
    setNote(p.source === 'file' ? `記録の設定を読み込みました。同じファイル（${p.source_name ?? ''}）を選んで再生してください`
      : p.source === 'mic' ? '記録の設定を読み込みました。マイクの音そのものは保存していないため、同じ音は再現できません' : preset.partial ? '記録の最初の設定を読み込みました。途中でつまみを動かした記録や、続きから始めた記録なので、まったく同じにはなりません' : '記録の設定を読み込みました。再生すると同じ計算をやり直します')
    restart(o)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preset])

  // ---- readouts ----------------------------------------------------------
  const playing = !!st?.playing
  const fTop = source === 'tone' ? autoTop(hz) : band
  const win = windowFor(engine.current?.setup.media === 'water' ? engine.current.setup.fTop : fTop, FS)
  const strongest = media === 'water' && st?.spectrum && st.peak > 0 && playing
    ? strongestForWater(st.spectrum, FS, level, (f) => (dish && st.modes && f <= dishTop(dish / 200) ? dishOnset(st.modes, f) : onsetAt(f, DEPTH, film))) : null
  const inDish = media === 'water' && dish > 0
  const topHz = inDish ? Math.min(band, dishTop(dish / 200)) : band           // file and mic: highest sound computed
  const w = st?.water ?? null
  const top = st?.plate?.modes[0]
  const plateRms = st?.plate ? Math.max(...st.plate.rms) : 0
  const lines: string[] = []
  if (media === 'plate') {
    if (top && top.rms_m > 1e-8) lines.push(`いちばん揺れているモード: ${top.f_hz.toFixed(0)}Hz（${modeName(top)}） ${len(top.rms_m)}`)
    // Steady tone: peak acceleration of the liveliest spot, in units of gravity.
    if (source === 'tone' && playing && !sweeping && st?.plate && st.plate.g > 0) {
      lines.push(`いちばん揺れる場所の勢い: 重力の${sig(st.plate.g)}倍（1倍を超えた場所で砂が跳ねる）`)
    }
    if (st && st.t > 0) {
      lines.push(st.flying === 0
        ? (st.alive === 0 ? '砂がすべて縁から落ちました' : '砂は動いていません。押す力を強くするか、板の固有の高さ（細い線）に近い音にすると動きます')
        : `跳ねている砂 ${Math.round((100 * st.flying) / Math.max(1, st.alive))}%・縁から落ちた砂 ${st.count - st.alive}粒`)
    }
  } else if (w && st && st.t > 0) {
    if (w.rms > FLAT_RMS) {
      lines.push(`波の高さ ${len(w.max)}・間隔 ${w.lambda_mm?.toFixed(1) ?? '–'}mm${w.responseHz ? `・揺れ ${w.responseHz.toFixed(1)}Hz` : ''}`)
      if (w.around) {
        lines.push(`模様: 未確定（いまは${w.around.m ? `1周に${w.around.m}回くり返す形` : '同心円'}が揺れの${Math.round(w.around.share * 100)}%。皿の大きさや水の量が少し違うだけでも変わります）`)
      }
      if (w.pairDeg !== null && w.pairShare !== null) {
        lines.push(!settled(w) ? `波の向きの組み合わせ: 未確定（${w.pairShare > 0.6 ? `いまは${w.pairDeg.toFixed(0)}°の2方向が${Math.round(w.pairShare * 100)}%。` : 'まだばらばらです。'}時間・種・見る広さで変わります）`
          : `強い波が2方向（${w.pairDeg.toFixed(0)}°で交差・全体の${Math.round(w.pairShare * 100)}%・${w.steadyS.toFixed(0)}秒つづいている）`)
      }
    } else lines.push('水面はほぼ平ら（波が育つ強さに届いていないか、育つ途中）')
  }
  const warn: string[] = []
  if (st?.broken) warn.push('波の傾きが45°を超えました。波が砕ける域は計算の範囲外なので止めました。「半分の強さに」を押すか、強さを下げてからやり直してください')
  else if (w && media === 'water' && w.slope > 0.5) warn.push('波がかなり急です。弱い非線形を前提とする式の目安を外れています')
  if (w && media === 'water' && w.longFrom !== null) warn.push(`${w.longFrom.toFixed(0)}秒から長い波が育っています（いま全体の${Math.round(w.longShare * 100)}%）。見る範囲に数個しか入らない波で、どれが育つかは枠の大きさに左右されます。ここから先の形は信頼できません。水を張り直すと最初から見られます`)
  if (media === 'plate' && plateRms > 3.5e-4) warn.push('板のたわみが板厚の半分を超えています。小さなたわみを前提とする式の目安を外れています')
  if (st && st.peak >= 0.99 && source !== 'tone') warn.push('音が最大値に張り付いています（音割れ）')
  if (st && st.droppedS > 0) warn.push(`計算が追いつかず、マイク音を合計${st.droppedS.toFixed(1)}秒ぶん聞き逃しました。${media === 'plate' ? '砂の粒を減らす' : dish ? '小さい皿にする' : '「見る広さ」を広いほうにする'}と追いつきやすくなります`)
  if (st?.muted && !slow && media === 'plate' && playing && source !== 'mic' && st.capacity < 1) warn.push('砂の粒の数を減らすと、音が戻りやすくなります')
  const thr = media === 'water' && source === 'tone' ? (!dish ? onsetAt(hz, DEPTH, film) : st?.modes && hz <= dishTop(dish / 200) ? dishOnset(st.modes, hz) : 0) : 0
  if (inDish && (source === 'tone' ? hz : band) > dishTop(dish / 200)) warn.push(`直径${dish}cmの皿で計算できるのは${dishTop(dish / 200)}Hzまでです。それより高い音は弱められ、${Math.round(1.5 * dishTop(dish / 200))}Hzより上は水に届きません。${source === 'tone' ? 'いま見えている形は信頼できません。' : ''}小さい皿か「壁のない広い水面」を選んでください`)
  const speed = st && st.capacity > 0 && playing
    ? (slow && media === 'water' ? 'スロー ×1/20（消音）' : source === 'mic' ? (st.capacity < 1.05 ? `計算が追いついていません（速さ×${st.capacity.toFixed(2)}）` : '実時間') : st.muted ? (st.capacity < 1 ? `計算が追いつかないため消音・速さ×${st.capacity.toFixed(2)}` : '計算に余裕がないため消音・実時間') : '実時間') : ''

  return (
    <div className="flex flex-col h-full">
      <div ref={stage} className="relative shrink-0 mx-auto w-full max-w-[max(46vh,260px)] sm:max-w-[max(52vh,260px)] aspect-square">
        <canvas ref={canvas} width={360} height={360} role="img"
          aria-label={media === 'plate' ? '上から見た鋼の円板と砂' : '皿の底に映る水面の光'} className="w-full h-full block" />
        {media === 'plate' && (
          <button type="button" aria-label="板を押す点。ドラッグまたは矢印キーで動かす"
            onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={dragDrive}
            onKeyDown={(e) => {
              const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]
              if (d) { e.preventDefault(); putDrive(drive[0] + d[0] * 0.004, drive[1] + d[1] * 0.004) }
            }}
            className="absolute w-11 h-11 -ml-[22px] -mt-[22px] flex items-center justify-center touch-none cursor-move"
            style={{ left: `${50 + (drive[0] / PLATE_A) * 48}%`, top: `${50 - (drive[1] / PLATE_A) * 48}%` }}>
            <span className="w-4 h-4 rounded-full border-2 border-[var(--signal)]" />
          </button>
        )}
        <div className="absolute top-2 left-2 px-1.5 rounded bg-black/55 text-[11px] font-mono text-[var(--text)] pointer-events-none">
          {media === 'plate' ? '鋼の円板 直径24cm・厚さ1mm' : dish ? `丸い皿 直径${dish}cm・水深20mm` : `水面 ${(win.L * 1000).toFixed(0)}mm四方・水深20mm`}
        </div>
        <div className="absolute top-2 right-2 px-1.5 rounded bg-black/55 text-[11px] font-mono text-right pointer-events-none">
          {playing && source === 'mic' && <div className="text-[var(--ok)]">LIVE マイク</div>}
          <div className="text-[var(--text)]">{(st?.t ?? 0).toFixed(1)}秒</div>
        </div>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto scroll-hide bg-[var(--plate)] border-t border-[var(--hair)] px-4 pt-3 pb-6 flex flex-col gap-4 [&>*]:shrink-0">
        <div className="text-[12px] leading-relaxed font-ui min-h-[3.2em]" aria-live="off">
          {speed && <div className={speed !== '実時間' ? 'text-[var(--signal)]' : 'text-[var(--ok)]'}>{speed}</div>}
          {lines.map((l) => <div key={l}>{l}</div>)}
          {!playing && !lines.length && <div className="text-[var(--text2)]">{media === 'plate' ? '音で板を揺らし、砂がどこへ動くかを計算します' : '音で皿を上下に揺らし、水面がどう波立つかを計算します'}</div>}
          {warn.map((l) => <div key={l} className="text-[var(--signal)]">{l}</div>)}
          {error && <div role="alert" className="text-[#ff8a8d]">{error}</div>}
          {note && <div role="status" className="text-[var(--text2)]">{note}</div>}
        </div>

        <div className="flex gap-3">
          <button type="button" onClick={() => void toggle()} disabled={busy}
            className="flex-[2] min-h-[48px] rounded bg-[var(--signal)] text-[#1a1206] font-bold font-ui flex items-center justify-center gap-2 disabled:opacity-40">
            {playing ? <><Pause size={18} /> 止める</> : <>{source === 'mic' ? <Mic size={18} /> : <Play size={18} fill="currentColor" />} {busy ? '準備中…' : st?.broken ? '水を張り直して鳴らす' : source === 'file' && fileRef.current?.ended ? 'もう一度はじめから' : (st?.t ?? 0) > 0 ? '続ける' : source === 'mic' ? '聴かせる' : '音を鳴らす'}</>}
          </button>
          <button type="button" onClick={st?.broken ? weaker : reseed} className="flex-1 min-h-[48px] rounded border border-[var(--hair)] bg-[var(--void)] font-ui text-[13px] flex items-center justify-center gap-1.5">
            <RotateCcw size={15} /> {media === 'plate' ? '砂をまき直す' : st?.broken ? '半分の強さに' : '水を張り直す'}
          </button>
        </div>

        <div className="flex bg-[var(--hair)] rounded p-1" role="group" aria-label="揺らすもの">
          <Seg on={media === 'plate'} onClick={() => pickMedia('plate')}>板と砂</Seg>
          <Seg on={media === 'water'} onClick={() => pickMedia('water')}><Waves size={14} /> 水</Seg>
        </div>
        <div className="flex bg-[var(--hair)] rounded p-1" role="group" aria-label="音の入口">
          <Seg on={source === 'mic'} onClick={() => pickSource('mic')}><Mic size={14} /> マイク</Seg>
          <Seg on={source === 'file'} onClick={() => pickSource('file')}><FileAudio size={14} /> ファイル</Seg>
          <Seg on={source === 'tone'} onClick={() => pickSource('tone')}><AudioLines size={14} /> 単音</Seg>
        </div>

        {source === 'file' && (
          <label className="min-h-[44px] rounded border border-dashed border-[var(--text2)]/50 px-3 flex items-center gap-2 text-[13px] font-ui cursor-pointer focus-within:outline focus-within:outline-2 focus-within:outline-[var(--signal)]">
            <FileAudio size={16} className="shrink-0" /><span className="truncate">{fileName || '音のファイルを選ぶ'}</span>
            <input type="file" accept="audio/*,.mp3,.m4a,.wav,.ogg,.flac" className="sr-only" onChange={(e) => { void openFile(e.target.files?.[0]); e.target.value = '' }} />
          </label>
        )}

        {source === 'tone' && (
          <div className="flex flex-col gap-1">
            <div className="flex justify-between items-center text-[12px] text-[var(--text2)] font-ui">
              <label htmlFor="hz">音の高さ</label>
              <span className="flex items-center gap-2">
                <input id="hz" inputMode="decimal" value={hzText} onChange={(e) => setHzText(e.target.value)}
                  onBlur={() => { const v = parseFloat(hzText.normalize('NFKC')); if (Number.isFinite(v) && hzText !== hz.toFixed(1)) tune(v); else setHzText(hz.toFixed(1)) }}
                  onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
                  className="w-20 min-h-[36px] text-right bg-[var(--void)] border border-[var(--hair)] rounded px-2 text-[16px] font-mono text-[var(--signal)]" /> Hz
              </span>
            </div>
            <input type="range" min={0} max={1000} step={0.5} aria-label="音の高さ" aria-valuetext={`${hz.toFixed(1)}ヘルツ`}
              value={posLog(hz, [F_MIN, F_MAX[media]])} onChange={(e) => tune(lerpLog(+e.target.value, [F_MIN, F_MAX[media]]))} className="w-full h-8 accent-[var(--signal)]" />
            {media === 'plate' && (
              <button type="button" onClick={() => void sweep()} aria-pressed={sweeping}
                className="self-start min-h-[36px] rounded border border-[var(--hair)] px-3 text-[12px] font-ui">
                {sweeping ? 'この高さで止める' : 'ゆっくり高くしていく（20秒で1オクターブ）'}
              </button>
            )}
          </div>
        )}

        <div className="flex flex-col gap-1">
          <div className="flex justify-between text-[12px] text-[var(--text2)] font-ui">
            <label htmlFor="lv">{media === 'plate' ? '音が板を押す力' : '音が皿を揺らす強さ'}{source !== 'tone' && '（最大音量のとき）'}</label>
            <span className="font-mono text-[var(--text)]">{sig(level)} {media === 'plate' ? 'N' : 'm/s²'}</span>
          </div>
          <input id="lv" type="range" min={0} max={1000} value={posLog(level, LEVEL_RANGE[media])}
            onChange={(e) => putLevel(lerpLog(+e.target.value, LEVEL_RANGE[media]))} className="w-full h-8 accent-[var(--signal)]" />
          {thr > 0 && (
            <div className="text-[12px] text-[var(--text2)] font-ui">
              {hz.toFixed(0)}Hzで{inDish ? '、ふちの波とは別に水面全体が波立ち' : '波が立ち'}始める強さは {sig(thr)} m/s²。いまは{(level / thr).toFixed(1)}倍（皿の動き {len(level / (2 * Math.PI * hz) ** 2)}）
            </div>
          )}
          {strongest && source !== 'tone' && (
            <div className="text-[12px] text-[var(--text2)] font-ui">
              水を揺らす力がいちばん強い成分: {strongest.hz.toFixed(0)}Hz（波が立ち始める強さの{strongest.ratio.toFixed(2)}倍）
              {strongest.hz > topHz && '。いまの範囲では計算できない高さです'}
            </div>
          )}
        </div>

        <div className="flex flex-col gap-1">
          <div className="text-[12px] text-[var(--text2)] font-ui">いま届いている音（20Hz〜5kHz{media === 'plate' ? '・細い線は板の固有の高さ' : ''}）</div>
          <canvas ref={specCanvas} width={680} height={120} className="w-full h-[60px] bg-[var(--void)] rounded" role="img" aria-label="音の周波数スペクトル" />
        </div>

        {media === 'plate' ? (
          <div className="flex flex-col gap-3 text-[12px] font-ui text-[var(--text2)]">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="cnt">砂の粒の数</label>
              <select id="cnt" value={count} onChange={(e) => { const c = +e.target.value; setCount(c); restart({ count: c }); if (playing) begin(true) }}
                className="min-h-[40px] bg-[var(--void)] border border-[var(--hair)] rounded px-2 text-[var(--text)] text-[14px]">
                {[...new Set([...COUNTS, count])].sort((a, b) => a - b).map((c) => <option key={c} value={c}>{c.toLocaleString()}粒</option>)}
              </select>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span>押す点: 中心から {(Math.hypot(...drive) * 100).toFixed(1)}cm</span>
              <button type="button" onClick={() => putDrive(0, 0)} className="min-h-[36px] rounded border border-[var(--hair)] px-3 text-[var(--text)]">中央に戻す</button>
            </div>
            <label className="flex items-center gap-2 min-h-[36px] text-[var(--text)]">
              <input type="checkbox" checked={showMap} onChange={(e) => setShowMap(e.target.checked)} className="w-5 h-5 accent-[var(--signal)]" />
              板の揺れの大きさを色で重ねる（青0.1µm〜橙1mm）
            </label>
          </div>
        ) : (
          <div className="flex flex-col gap-3 text-[12px] font-ui text-[var(--text2)]">
            <label className="flex items-center gap-2 min-h-[36px] text-[var(--text)]">
              <input type="checkbox" checked={slow} onChange={(e) => setSlow(e.target.checked)} className="w-5 h-5 accent-[var(--signal)]" />
              スローモーションで見る（20分の1・消音）
            </label>
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="dish">入れ物</label>
              <select id="dish" value={dish} onChange={(e) => { const v = { ...dishes, [source]: +e.target.value }; setDishes(v); topFix.current = null; restart({ dishes: v }); if (playing) begin(true) }}
                className="min-h-[40px] bg-[var(--void)] border border-[var(--hair)] rounded px-2 text-[var(--text)] text-[14px]">
                {[...new Set([...DISHES, dish])].filter((d) => d > 0).sort((a, b) => a - b).map((d) => <option key={d} value={d}>丸い皿 直径{d}cm（{dishTop(d / 200)}Hzまで）</option>)}
                <option value={0}>壁のない広い水面</option>
              </select>
            </div>
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="film">水の表面</label>
              <select id="film" value={film ? 1 : 0} onChange={(e) => { const v = e.target.value === '1'; setFilm(v); restart({ film: v }); if (playing) begin(true) }}
                className="min-h-[40px] bg-[var(--void)] border border-[var(--hair)] rounded px-2 text-[var(--text)] text-[14px]">
                <option value={1}>ふつうの水（薄い膜あり）</option>
                <option value={0}>理想のきれいな水（膜なし）</option>
              </select>
            </div>
            <div className="leading-relaxed">
              空気にふれた水には、目に見えない汚れの薄い膜ができ、波を弱めます。膜なしでは、実物よりずっと弱い音で波立ちます。
            </div>
            {source !== 'tone' && (
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="bd">{dish ? '' : '見る広さと、'}計算する音の高さ</label>
                <select id="bd" value={band} onChange={(e) => { const b = +e.target.value; setBand(b); restart({ band: b }); if (playing) begin(true) }}
                  className="min-h-[40px] bg-[var(--void)] border border-[var(--hair)] rounded px-2 text-[var(--text)] text-[14px]">
                  {[...new Set([...BANDS, band])].sort((a, b) => a - b).map((b) => <option key={b} value={b}>{dish ? '' : `${(windowFor(b, FS).L * 1000).toFixed(0)}mm・`}{b}Hzまで</option>)}
                </select>
              </div>
            )}
            <div className="leading-relaxed">
              {source === 'tone' ? 'この高さの音で' : `計算する範囲のいちばん高い音（${topHz}Hz）で`}育つはずの波の間隔（理論）: {((2000 * Math.PI) / rippleK(source === 'tone' ? hz : topHz)).toFixed(1)}mm。
              画像は、真上からの光が水面で曲がって皿の底に作る明暗です。{dish ? '水のふちは壁に貼りついて動かないとして計算し、ふちの盛り上がりから出る波も入っています。大きい皿や高い音ほど、計算に時間がかかります。' : '壁のない水面なので、実物の皿で縁から出る弱い波は現れません。'}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
