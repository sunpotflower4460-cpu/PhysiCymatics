// modalPlate.ts — circular steel plate driven by an arbitrary force record.
//
// PUT-IN     : c001 free-plate modes (30 radial modes, every m>0 mode as both
//              cos and sin DOF), qdd + 2 zeta w qd + w^2 q = Phi(drive) F(t)/M.
//              F(t) is piecewise linear between audio samples; under that single
//              assumption each DOF is advanced EXACTLY (closed-form recurrence),
//              so there is no time-integration error to tune.
// EMERGED    : which modes answer to a given sound, and how strongly.
// CLAIM-TIER : measured (within the linear plate model); checked against
//              reference/listen_plate.py (matrix exponential + Bessel).
// FLOORS     : zeta = 0.002 PLACEHOLDER (unmeasured); modes above 4.63 kHz and
//              rigid-body motion are not included; idealized point force.
import basisJson from '../data/listen_basis.json'

interface BasisMode { m: number; k: number; f_hz: number; M_kg: number; R: number[]; dR: number[] }
interface Basis { a_m: number; zeta: number; ngrid: number; modes: BasisMode[] }
const B = basisJson as unknown as Basis

export const PLATE_A = B.a_m
export const PLATE_ZETA = B.zeta
/** m = nodal diameters, n = nodal circles (c001 naming: the lowest m = 0 and
 *  m = 1 bending modes already have one circle). */
export const PLATE_MODES = B.modes.map((d) => ({ m: d.m, n: d.m < 2 ? d.k + 1 : d.k, f_hz: d.f_hz }))
const NM = B.modes.length
const NG = B.ngrid
const MMAX = Math.max(...B.modes.map((d) => d.m))

/** DOF table: mode index and orientation (0 = cos, 1 = sin). */
const dofMode: number[] = []
const dofSin: number[] = []
B.modes.forEach((d, i) => {
  dofMode.push(i); dofSin.push(0)
  if (d.m > 0) { dofMode.push(i); dofSin.push(1) }
})
export const NDOF = dofMode.length
const DM = Int32Array.from(dofMode)
const DS = Uint8Array.from(dofSin)
const MM = Int32Array.from(B.modes.map((d) => d.m))
// Interleaved radial table: [R, dR*dx] per node, for cubic Hermite.
const DX = 1 / (NG - 1)
const TAB = new Float64Array(NM * NG * 2)
B.modes.forEach((d, i) => {
  for (let g = 0; g < NG; g++) {
    TAB[(i * NG + g) * 2] = d.R[g]
    TAB[(i * NG + g) * 2 + 1] = d.dR[g] * DX
  }
})

/** Radial table handed to the wasm kernel (same data, same interpolation). */
export const RADIAL = { ngrid: NG, mmax: MMAX, table: TAB }

const CM = new Float64Array(MMAX + 1)
const SM = new Float64Array(MMAX + 1)

/** Phi_j, dPhi_j/dx, dPhi_j/dy at (x,y) into out[o .. o+3*NDOF): value block,
 *  x-gradient block, y-gradient block. The gradient is the exact gradient of
 *  the interpolated value (one consistent geometry). */
export function phiGrad(x: number, y: number, out: Float64Array, o = 0): void {
  const r = Math.max(Math.hypot(x, y), 1e-12)
  const c = x / r; const s = y / r
  const rho = Math.min(r / PLATE_A, 1)
  const g = Math.min((rho * (NG - 1)) | 0, NG - 2)
  const u = rho * (NG - 1) - g
  const u2 = u * u; const u3 = u2 * u
  const h00 = 2 * u3 - 3 * u2 + 1; const h10 = u3 - 2 * u2 + u
  const h01 = 3 * u2 - 2 * u3; const h11 = u3 - u2
  const inv = 1 / (DX * PLATE_A)
  const d00 = (6 * u2 - 6 * u) * inv; const d10 = (3 * u2 - 4 * u + 1) * inv
  const d11 = (3 * u2 - 2 * u) * inv
  CM[0] = 1; SM[0] = 0
  for (let m = 1; m <= MMAX; m++) {
    CM[m] = CM[m - 1] * c - SM[m - 1] * s
    SM[m] = SM[m - 1] * c + CM[m - 1] * s
  }
  let j = o
  for (let i = 0; i < NM; i++) {
    const p = (i * NG + g) * 2
    const a0 = TAB[p]; const b0 = TAB[p + 1]; const a1 = TAB[p + 2]; const b1 = TAB[p + 3]
    const R = h00 * a0 + h10 * b0 + h01 * a1 + h11 * b1
    const Rr = d00 * (a0 - a1) + d10 * b0 + d11 * b1
    const m = MM[i]
    if (m === 0) {
      out[j] = R; out[j + NDOF] = Rr * c; out[j + 2 * NDOF] = Rr * s
      j++
    } else {
      const Rt = (m * R) / r
      const cm = CM[m]; const sm = SM[m]
      out[j] = R * cm
      out[j + NDOF] = Rr * cm * c + Rt * sm * s
      out[j + 2 * NDOF] = Rr * cm * s - Rt * sm * c
      out[j + 1] = R * sm
      out[j + 1 + NDOF] = Rr * sm * c - Rt * cm * s
      out[j + 1 + 2 * NDOF] = Rr * sm * s + Rt * cm * c
      j += 2
    }
  }
}

export class ModalPlate {
  readonly omega = new Float64Array(NDOF)
  readonly mass = new Float64Array(NDOF)
  readonly q = new Float64Array(NDOF)
  readonly qd = new Float64Array(NDOF)
  readonly qdd = new Float64Array(NDOF)
  /** Phi_j(drive)/M_j */
  readonly b = new Float64Array(NDOF)
  drive: [number, number] = [0, 0]
  F = 0
  // exact FOH coefficients per DOF: s' = P s + g0 F0 + g1 (F1 - F0)
  private readonly p11 = new Float64Array(NDOF); private readonly p12 = new Float64Array(NDOF)
  private readonly p21 = new Float64Array(NDOF); private readonly p22 = new Float64Array(NDOF)
  private readonly g01 = new Float64Array(NDOF); private readonly g02 = new Float64Array(NDOF)
  private readonly g11 = new Float64Array(NDOF); private readonly g12 = new Float64Array(NDOF)
  private readonly damp = new Float64Array(NDOF)
  private readonly w2 = new Float64Array(NDOF)

  constructor(readonly fs: number, readonly zeta = PLATE_ZETA) {
    const h = 1 / fs
    for (let j = 0; j < NDOF; j++) {
      const w = 2 * Math.PI * B.modes[DM[j]].f_hz
      this.omega[j] = w; this.mass[j] = B.modes[DM[j]].M_kg
      const s = zeta * w; const wd = w * Math.sqrt(1 - zeta * zeta)
      const E = Math.exp(-s * h); const C = Math.cos(wd * h); const S = Math.sin(wd * h) / wd
      const p11 = E * (C + s * S); const p12 = E * S
      const p21 = -w * w * E * S; const p22 = E * (C - s * S)
      this.p11[j] = p11; this.p12[j] = p12; this.p21[j] = p21; this.p22[j] = p22
      // constant unit forcing from rest: q = (1 - p11)/w^2, qd = p12
      const w2 = w * w
      this.g01[j] = (1 - p11) / w2; this.g02[j] = p12
      // unit ramp u(t) = t/h from rest: particular (t/h - 2 zeta/(w h))/w^2
      const c0 = (2 * zeta) / (w * h)
      this.g11[j] = (1 - c0 + c0 * p11 - p12 / h) / w2
      this.g12[j] = (1 / h + c0 * p21 - p22 / h) / w2
      this.damp[j] = 2 * s; this.w2[j] = w2
    }
    this.setDrive(0, 0)
  }

  setDrive(x: number, y: number): void {
    const r = Math.hypot(x, y)
    if (r > PLATE_A) { x *= PLATE_A / r; y *= PLATE_A / r }
    this.drive = [x, y]
    const p = new Float64Array(3 * NDOF)
    phiGrad(x, y, p)
    for (let j = 0; j < NDOF; j++) this.b[j] = p[j] / this.mass[j]
    this.updateAccel()
  }

  setForce(F: number): void { this.F = F; this.updateAccel() }

  private updateAccel(): void {
    for (let j = 0; j < NDOF; j++) {
      this.qdd[j] = this.b[j] * this.F - this.damp[j] * this.qd[j] - this.w2[j] * this.q[j]
    }
  }

  /** Advance one audio sample; F1 is the force [N] at the new sample. */
  step(F1: number): void {
    const { q, qd, qdd, b, p11, p12, p21, p22, g01, g02, g11, g12, damp, w2 } = this
    const F0 = this.F; const dF = F1 - F0
    for (let j = 0; j < NDOF; j++) {
      const a = q[j]; const v = qd[j]; const bj = b[j]
      const q1 = p11[j] * a + p12[j] * v + bj * (g01[j] * F0 + g11[j] * dF)
      const v1 = p21[j] * a + p22[j] * v + bj * (g02[j] * F0 + g12[j] * dF)
      q[j] = q1; qd[j] = v1
      qdd[j] = bj * F1 - damp[j] * v1 - w2[j] * q1
    }
    this.F = F1
  }
}

export { DM as DOF_MODE, DS as DOF_SIN }
