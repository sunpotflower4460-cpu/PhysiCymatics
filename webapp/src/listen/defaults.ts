// defaults.ts — where the knobs stand at first.
// PUT-IN : these numbers; settings, not calibrations. EMERGED : nothing.
// CLAIM-TIER : none. FLOORS : real loudspeakers were not measured.
import type { Media } from './protocol'

export type SourceKind = 'mic' | 'file' | 'tone'
/** liquid depth [m] */
export const DEPTH = 0.02
/** Starting strength per full-scale sound: N on the plate, m/s^2 on the dish.
 *  Water tone: 2.3 times the 60 Hz onset. At 5 m/s^2 the
 *  run leaves the equations' range (slope > 1) after ~25 s; at 2.5 it does not,
 *  but long waves take over after ~1 min there too (docs/working_ledger.md T15). */
export const LEVEL0: Record<Media, Record<SourceKind, number>> = {
  plate: { tone: 0.12, file: 3, mic: 20 },
  water: { tone: 2.5, file: 30, mic: 60 },
}
