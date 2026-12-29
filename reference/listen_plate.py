"""reference/listen_plate.py — plate + sand driven by an ARBITRARY audio signal.

This is the Python judge for webapp/src/listen/ (the "音を聴かせる" path).

PUT-IN     : c001 free circular steel plate (30 modes of the physics pack, every
             m>0 mode as BOTH cos and sin DOFs), Kirchhoff-Love modal equation
                 qdd + 2 zeta w qd + w^2 q = Phi(drive) F(t) / M
             F(t) = the audio samples times a force scale [N per full scale],
             piecewise linear between samples (that is the only assumption about
             the signal). Grains: c002 mechanics (gravity, exact parabola,
             impact on the moving tilted surface with e / beta, seat, detach
             when the plate accelerates away faster than g).
EMERGED    : where grains go, if they move at all. Never asserted here.
CLAIM-TIER : measured (within this numeric model).
FLOORS     : zeta = 0.002 is a PLACEHOLDER; modes stop at 4.63 kHz; rigid-body
             motion of the plate excluded; point force; force-per-volume scale is
             a user setting, not a calibration; no air, no grain-grain contact,
             no back-reaction of the sand; e / beta assumed.
Independence: the plate here is integrated with a dense matrix exponential of
the FOH-augmented system (scipy.linalg.expm), the mode shapes are evaluated
straight from Bessel functions, and contact times come from brentq. The TS port
uses closed-form recurrences, Hermite tables and its own bracketing.
"""
import json
import os

import numpy as np
from scipy import linalg, optimize, special

try:
    from reference import plate_modal as pm
except ImportError:                                    # run as a script
    import plate_modal as pm

G = 9.81
RHO, H_PLATE, A = pm.STEEL["rho"], pm.STEEL["h_m"], pm.STEEL["a_m"]
NU = pm.STEEL["nu"]
ZETA = 0.002                                            # pack PLACEHOLDER
E_REST, BETA = 0.75, 0.8                                # c002 assumed values
F_MAX = 5000.0


class Mode:
    """One radial mode, evaluated from Bessel functions (no table)."""

    def __init__(self, m, k, lam):
        self.m, self.k, self.lam = m, k, lam
        Am, s = pm._bc_matrix(lam, m, NU)
        r0 = Am[0] if np.hypot(*Am[0]) >= np.hypot(*Am[1]) else Am[1]
        self.ac, self.bc = r0[1], -r0[0] / s
        self.nrm = 1.0
        g = np.linspace(0, 1, 4097)
        self.nrm = np.max(np.abs(self.R(g)))
        D = pm.STEEL["E_pa"] * H_PLATE**3 / (12 * (1 - NU**2))
        self.f_hz = lam**2 / (2 * np.pi * A**2) * np.sqrt(D / (RHO * H_PLATE))
        x, w = np.polynomial.legendre.leggauss(200)
        x, w = 0.5 * (x + 1), 0.5 * w
        ang = 2 * np.pi if m == 0 else np.pi
        self.M_kg = RHO * H_PLATE * ang * A**2 * np.sum(w * x * self.R(x)**2)

    def R(self, rho):
        lr = self.lam * np.asarray(rho, float)
        return (self.ac * special.jv(self.m, lr)
                + self.bc * special.iv(self.m, lr)) / self.nrm

    def dR(self, rho):                                   # d/d(rho)
        lr = self.lam * np.asarray(rho, float)
        return self.lam * (self.ac * special.jvp(self.m, lr)
                           + self.bc * special.ivp(self.m, lr)) / self.nrm


def build_modes(f_max=F_MAX, m_max=7, k_max=4):
    out = []
    for m in range(m_max + 1):
        for k, lam in enumerate(pm.det_roots(m, NU)[:k_max]):
            md = Mode(m, k, lam)
            if md.f_hz <= f_max:
                out.append(md)
    out.sort(key=lambda d: d.f_hz)
    return out


def dofs(modes):
    out = []
    for i, md in enumerate(modes):
        out.append((i, 0))
        if md.m > 0:
            out.append((i, 1))
    return out


def phi(modes, dof, x, y):
    """Phi, dPhi/dx, dPhi/dy for every DOF at one point (exact Bessel)."""
    r = max(np.hypot(x, y), 1e-12)
    c, s = x / r, y / r
    th = np.arctan2(y, x)
    out = np.zeros((3, len(dof)))
    for j, (i, sin) in enumerate(dof):
        md = modes[i]
        R, dR = md.R(r / A), md.dR(r / A) / A
        cm, sm = np.cos(md.m * th), np.sin(md.m * th)
        t, dt = (sm, md.m * cm) if sin else (cm, -md.m * sm)
        wr, wt = dR * t, R * dt / r
        out[:, j] = R * t, wr * c - wt * s, wr * s + wt * c
    return out


def propagate(omega, zeta, b, F, h):
    """States (q, qd, qdd) at every sample for a piecewise-linear force F."""
    n = len(omega)
    q = np.zeros((len(F), n)); qd = np.zeros_like(q)
    for j in range(n):
        M = np.zeros((4, 4))
        M[0, 1] = 1
        M[1] = [-omega[j]**2, -2 * zeta * omega[j], b[j], 0]
        M[2, 3] = 1.0 / h
        P = linalg.expm(M * h)
        s = np.zeros(2)
        for k in range(len(F) - 1):
            s = P[:2, :2] @ s + P[:2, 2] * F[k] + P[:2, 3] * (F[k + 1] - F[k])
            q[k + 1, j], qd[k + 1, j] = s
    F = np.asarray(F)[:, None]
    qdd = b * F - 2 * zeta * omega * qd - omega**2 * q
    return q, qd, qdd


def grain_run(modes, F, h, drive_xy, xy0, z0, v_stick, zeta=ZETA):
    """March one grain through the whole force record. Returns final state and
    counters. Same event rules as c002; every surface value is an exact Bessel
    evaluation at the grain position."""
    dof = dofs(modes)
    om = np.array([2 * np.pi * modes[i].f_hz for i, _ in dof])
    ms = np.array([modes[i].M_kg for i, _ in dof])
    b = phi(modes, dof, *drive_xy)[0] / ms
    q, qd, qdd = propagate(om, zeta, b, F, h)

    def herm(k, u):
        a0, a1, d0, d1 = q[k], q[k + 1], qd[k] * h, qd[k + 1] * h
        u2, u3 = u * u, u**3
        val = (2*u3-3*u2+1)*a0 + (u3-2*u2+u)*d0 + (3*u2-2*u3)*a1 + (u3-u2)*d1
        der = ((6*u2-6*u)*(a0-a1) + (3*u2-4*u+1)*d0 + (3*u2-2*u)*d1) / h
        return val, der

    x, y = xy0
    z, vx, vy, vz = z0, 0.0, 0.0, 0.0
    sit, nb, nd = False, 0, 0
    for k in range(len(F) - 1):
        u = 0.0
        while u < 1.0:
            if sit:
                P0 = phi(modes, dof, x, y)[0]
                acc = lambda v: float(P0 @ (qdd[k] + v * (qdd[k+1] - qdd[k]))) + G
                if acc(u) < 0:
                    ud = u
                elif acc(1.0) < 0:
                    ud = optimize.brentq(acc, u, 1.0, xtol=1e-14)
                else:
                    break
                val, der = herm(k, ud)
                z, vx, vy, vz = float(P0 @ val), 0.0, 0.0, float(P0 @ der)
                sit = False; nd += 1; u = ud
                # free flight for the rest of this sample interval
                t = (1 - u) * h
                z += vz * t - 0.5 * G * t * t; vz -= G * t
                hh = float(P0 @ herm(k, 1.0)[0])
                if z < hh:
                    z = hh
                break

            def gap(v):
                t = (v - u) * h
                return (z + vz*t - 0.5*G*t*t
                        - float(phi(modes, dof, x+vx*t, y+vy*t)[0] @ herm(k, v)[0]))
            if gap(1.0) >= 0:
                t = (1 - u) * h
                x += vx*t; y += vy*t; z += vz*t - 0.5*G*t*t; vz -= G*t
                break
            uc = optimize.brentq(gap, u, 1.0, xtol=1e-14) if gap(u) > 0 else u
            t = (uc - u) * h
            x += vx*t; y += vy*t; vz -= G*t
            P3 = phi(modes, dof, x, y)
            val, der = herm(k, uc)
            hc, hx, hy = P3 @ val
            uz = float(P3[0] @ der)
            z = float(hc)
            nn = np.sqrt(hx*hx + hy*hy + 1)
            n = np.array([-hx, -hy, 1.0]) / nn
            v = np.array([vx, vy, vz - uz])
            vn = float(v @ n)
            if vn < 0:
                v = v - (1 + E_REST) * vn * n
                vn2 = float(v @ n)
                v = vn2 * n + BETA * (v - vn2 * n)
                nb += 1
                if abs(vn2) < v_stick:
                    sit = True
                    vx = vy = vz = 0.0
                    u = uc
                    continue
                vx, vy, vz = float(v[0]), float(v[1]), float(v[2]) + uz
            u = uc if uc > u else min(1.0, u + 1e-9)
    if sit:
        z = float(phi(modes, dof, x, y)[0] @ q[-1])
    return dict(x=x, y=y, z=z, sit=sit, bounces=nb, detaches=nd)


# ---------------------------------------------------------------- generators
def gen_basis(path, ngrid=257):
    modes = build_modes()
    g = np.linspace(0, 1, ngrid)
    rows = [dict(m=d.m, k=d.k, f_hz=d.f_hz, M_kg=float(d.M_kg),
                 R=[float(f"{v:.13g}") for v in d.R(g)],
                 dR=[float(f"{v:.13g}") for v in d.dR(g)]) for d in modes]
    json.dump(dict(schema="physicymatics.listen_basis.v1",
                   _provenance="GENERATED by reference/listen_plate.py — do not hand-edit",
                   a_m=A, rho_kgm3=RHO, h_m=H_PLATE, zeta=ZETA, ngrid=ngrid, modes=rows),
              open(path, "w"), separators=(",", ":"))


def test_signal(fs, n):
    """Deterministic non-tonal test 'sound': three partials with a moving
    envelope plus seeded noise. Contains no plate eigenfrequency on purpose."""
    t = np.arange(n) / fs
    rng = np.random.default_rng(3)
    s = (0.5*np.sin(2*np.pi*151*t) + 0.3*np.sin(2*np.pi*347*t + 1)
         + 0.2*np.sin(2*np.pi*1250*t + 2)) * (0.6 + 0.4*np.sin(2*np.pi*7*t))
    return s + 0.05*rng.standard_normal(n)


def gen_fixture(path):
    fs, dec, n = 48000, 2, 4801
    modes = build_modes()
    sig = np.round(test_signal(fs, n), 9)
    N_per_fs = 6.0
    drive = (0.05, 0.02)
    dof = dofs(modes)
    om = np.array([2*np.pi*modes[i].f_hz for i, _ in dof])
    ms = np.array([modes[i].M_kg for i, _ in dof])
    b = phi(modes, dof, *drive)[0]/ms
    q, qd, _ = propagate(om, ZETA, b, sig*N_per_fs, 1/fs)
    pts = [(0.0, 0.0), (0.031, -0.017), (-0.08, 0.06), (0.0, 0.1199)]
    grains = [(0.0123, 0.021), (-0.055, 0.04), (0.09, -0.03), (0.002, -0.081)]
    # grain integration uses the decimated trajectory's own step (plate states
    # themselves come from the full-rate signal), so judge with full rate force
    # but grains stepped on every sample: contact physics must not depend on it.
    runs = []
    for force, z0 in ((N_per_fs, 5e-4), (0.35, 2e-6)):     # strong / near 1 g
        fin = [grain_run(modes, sig*force, 1/fs, drive, g, z0, 4e-4) for g in grains]
        runs.append(dict(force=force, z0=z0, grains=grains, final=fin))
    json.dump(dict(_provenance="GENERATED by reference/listen_plate.py",
                   fs=fs, decim=dec, force_n_per_fs=N_per_fs, drive=drive, v_stick=4e-4,
                   signal=sig.tolist(), q_end=q[-1].tolist(), qd_end=qd[-1].tolist(),
                   points=pts, phi=[phi(modes, dof, *p).tolist() for p in pts],
                   runs=runs),
              open(path, "w"), separators=(",", ":"))
    return [f for r in runs for f in r['final']]


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(root, "webapp", "src", "data")
    gen_basis(os.path.join(d, "listen_basis.json"))
    for r in gen_fixture(os.path.join(d, "truth", "listen_plate.json")):
        print(r)
