// defaults.ts — where the knobs stand at first.
// PUT-IN : these numbers; settings, not calibrations. EMERGED : nothing.
// CLAIM-TIER : none. FLOORS : real loudspeakers were not measured.
import type { Media } from './protocol'

export type SourceKind = 'mic' | 'file' | 'tone'
/** liquid depth [m] */
export const DEPTH = 0.02
/** Starting strength per full-scale sound: N on the plate, m/s^2 on the dish.
 *  Water tone: 2.1 times the 60 Hz onset of ordinary (film-covered) water;
 *  on the ideally clean surface the same shaking is 7 times its onset and
 *  leaves the range of the equations. */
export const LEVEL0: Record<Media, Record<SourceKind, number>> = {
  plate: { tone: 0.12, file: 3, mic: 20 },
  water: { tone: 8, file: 100, mic: 200 },
}
