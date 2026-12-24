// protocol.ts — messages between the listening engine and its physics workers.
// PUT-IN / EMERGED : nothing (data shapes). CLAIM-TIER : none. FLOORS : none.
import type { DishModes } from './dish'
export type Media = 'plate' | 'water'

export type ToWorker =
  | { type: 'plate'; fs: number; count: number; seed: number; start: number; end: number; drive: [number, number]; lead: boolean }
  | { type: 'water'; fs: number; fTop: number; seed: number; depth: number; film: boolean; dish: number }
  | { type: 'drive'; xy: [number, number] }
  /** a new record begins on the same water: look for its own strongest moment */
  | { type: 'mark' }
  | { type: 'feed'; id: number; samples: Float32Array; scale: number }

export interface PlateInfo {
  /** rms displacement map [m], MAP x MAP over the plate's bounding square */
  rms: Float32Array
  /** largest rms acceleration anywhere on the map, times sqrt(2), in g: the peak
   *  acceleration when the sound is one steady tone */
  g: number
  /** strongest plate modes of the last interval */
  modes: { m: number; n: number; f_hz: number; rms_m: number }[]
}
export interface PlateFrame {
  type: 'frame'; media: 'plate'; id: number; start: number
  t: number; xy: Float32Array; state: Uint8Array
  bounces: number; busyMs: number; info?: PlateInfo
}
export interface WaterInfo {
  rms: number; max: number; slope: number; nonlinear: boolean
  lambda_mm: number | null; responseHz: number | null
  /** two strongest directions and how much of the surface they carry */
  pairDeg: number | null; pairShare: number | null
  /** the moment of the highest crest since the record began */
  best: { t: number; rms: number; max: number; lambda_mm: number } | null
  /** how long the two strongest directions have stayed the same [s] */
  steadyS: number
  /** share of waves too long to trust (kh < 3, or < 3 across the window) */
  longShare: number
  /** when they first held over 20 %, since the water was filled [s] */
  longFrom: number | null
  /** round dish only: repeat count around the dish with the largest share */
  around: { m: number; share: number } | null
  /** round dish only, once: its free oscillations */
  modes?: DishModes
}
export interface WaterFrame {
  type: 'frame'; media: 'water'; id: number; t: number
  light: Float32Array | null; size: number; L: number
  busyMs: number; broken: boolean; info?: WaterInfo
}
export type FromWorker = PlateFrame | WaterFrame | { type: 'error'; message: string }
export const MAP = 72
