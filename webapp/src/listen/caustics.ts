// caustics.ts — what a light straight above the dish draws on its white floor.
//
// PUT-IN     : vertical parallel light, vector Snell refraction air -> water
//              (n = 1.333), straight rays down to a flat floor at depth d.
// EMERGED    : the bright lines. Nothing is sharpened, eased or normalized per
//              frame: brightness = light landing on a floor cell / light that
//              would land there under a flat surface.
//              The picture itself is made by water_expose() in native/water.c;
//              landing() is the same ray written out plainly, as its judge.
// CLAIM-TIER : measured (geometric optics); focal depth checked against c006.
// FLOORS     : no diffraction, absorption, colour or surface reflection.
export const N_WATER = 1.333

/** Where a vertical ray lands relative to its entry point [m], for a surface of
 *  height h and slope (sx, sy) over a floor at depth d. */
export function landing(h: number, sx: number, sy: number, d: number, out: Float64Array): void {
  // unit normal (-sx,-sy,1)/m ; incident (0,0,-1); r = 1/n
  const r = 1 / N_WATER
  const m = 1 / Math.sqrt(sx * sx + sy * sy + 1)
  const ci = m
  const a = r * ci - Math.sqrt(1 - r * r * (1 - ci * ci))
  const tz = -r + a * m
  const s = (d + h) / -tz
  out[0] = -a * sx * m * s; out[1] = -a * sy * m * s
}
