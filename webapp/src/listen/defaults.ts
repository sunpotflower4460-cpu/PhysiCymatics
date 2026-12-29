// defaults.ts — where the knobs stand at first.
// PUT-IN : these numbers; settings, not calibrations. EMERGED : nothing.
// CLAIM-TIER : none. FLOORS : real loudspeakers were not measured.
import type { Media } from './protocol'

export type SourceKind = 'mic' | 'file' | 'tone'
/** liquid depth [m] */
export const DEPTH = 0.02
/** Diameter [cm] of the round dish at first; 0 = open water without walls. A
 *  dish resolves its own wall and costs more: 4 cm is the largest offered that
 *  computed 60 Hz with enough time to spare to be heard on the test machine, and live sound starts on open water. */
export const DISH0: Record<SourceKind, number> = { tone: 4, file: 0, mic: 0 }
/** Starting strength per full-scale sound: N on the plate, m/s^2 on the dish.
 *  Water tone: 2.1 times the 60 Hz onset of ordinary (film-covered) open
 *  water (1.3 to 2.0 times in the dishes); on the ideally clean surface the
 *  same shaking is 7 times its onset and leaves the range of the equations. */
export const LEVEL0: Record<Media, Record<SourceKind, number>> = {
  plate: { tone: 0.12, file: 3, mic: 20 },
  water: { tone: 8, file: 100, mic: 200 },
}
