"""c008 — water in a round dish: the model against published measurements and
against the full nonlinear problem.

PUT-IN     : reference/listen_dish.py (see there); dish sizes, liquids and measured
             values copied from the papers below. Nothing is fitted.
EMERGED    : natural frequencies with a pinned and with a freely sliding water
             line; which of the two real dishes follow; size of the errors made
             by stopping the expansion at third order.
CLAIM-TIER : measured (theirs) vs measured-within-model (ours).
FLOORS     : brimful laboratory cylinders, 28-45 mm radius, small waves; no
             published onset strength for a water dish was found in open papers.
Run: python oracles/c008_dish/c008.py  -> c008_result.json (~10 s)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from listen_dish import G, Dish, exact_rates  # noqa: E402

SRC = {
    "HM94": "Henderson & Miles 1994, free oscillation, as tabulated in arXiv:2202.13842 Table 2 "
            "(R 27.66 mm, depth 38 mm, brimful water; damping Delta = 2 sigma sqrt(4 Re/(2 omega)) reproduces its own columns)",
    "HM_drive": "Henderson & Miles, drive frequency at onset, as tabulated in arXiv:2607.28932 Table 3",
    "Shao21": "Shao et al. JFM 915 A19 (2021), R 35 mm, depth 22 mm, same table",
    "Zhang": "Zhang et al., R 45 mm, depth 5.6 mm, same table (liquid more viscous than water there)",
}
FREE = [(1, 1, 4.65, 1.4), (2, 1, 6.32, 1.8), (0, 1, 6.84, 1.2), (3, 1, 7.80, 2.2), (4, 1, 9.26, 2.4), (1, 2, 8.57, 1.5)]
DRIVE = [("HM_drive", .0277, .038, q) for q in ((0, 1, 13.52), (1, 1, 9.30), (1, 2, 17.20), (2, 1, 12.71), (3, 1, 15.68), (4, 1, 18.58))]
DRIVE += [("Shao21", .035, .022, q) for q in ((0, 5, 37.9), (1, 6, 42.0), (5, 1, 18.1), (5, 2, 25.1), (6, 1, 19.9), (6, 2, 27.6))]
DRIVE += [("Zhang", .045, .0056, q) for q in ((2, 3, 15.5), (3, 3, 18.5), (4, 2, 15.2))]


def modes(R, d, sigma, pinned, nu=1e-6):
    D = Dish(R, d, 30, sigma=sigma, rho=1000.0, nu=nu, pinned=pinned)
    return lambda m, n: (D.M[m]["om"][n - 1]/2/np.pi, D.M[m]["gam"][n - 1])


def experiments():
    out = []
    pin, slide = (modes(.02766, .038, .0724, x) for x in (True, False))
    for m, n, f, delta in FREE:
        (a, ga), (b, _) = pin(m, n), slide(m, n)
        T = np.sqrt(.02766/G)
        gm = delta/np.sqrt(4*14401/(2*2*np.pi*f*T))/2/T      # the paper's own numbers fix the 2 (damping_check)
        out.append(dict(source="HM94", m=m, n=n, measured_hz=f, pinned_hz=round(a, 3), sliding_hz=round(b, 3),
                        pinned_over_measured=round(a/f, 4), sliding_over_measured=round(b/f, 4),
                        damping_measured=round(gm, 3), damping_model=round(ga, 3),
                        damping_measured_over_model=round(gm/ga, 2)))
    for src, R, d, (m, n, f) in DRIVE:
        a, b = 2*modes(R, d, .0722, True)(m, n)[0], 2*modes(R, d, .0722, False)(m, n)[0]
        out.append(dict(source=src, m=m, n=n, measured_drive_hz=f, pinned_hz=round(a, 2), sliding_hz=round(b, 2),
                        pinned_over_measured=round(a/f, 4), sliding_over_measured=round(b/f, 4)))
    return out


def damping_check():
    """Mode damping against the viscous eigenvalue solver of arXiv:2202.13842 and
    the measurements it lists: Table 2 (Delta) and Table 3 (Howell 2000, (0,1))."""
    solver = {(1, 1): 1.36, (2, 1): 1.74, (0, 1): .93, (3, 1): 2.08, (4, 1): 2.42, (1, 2): 1.43}
    D, T = Dish(.02766, .038, 30, sigma=.0724, rho=1000., nu=1e-6), np.sqrt(.02766/G)
    out = []
    for m, n, f, meas in FREE:
        g = 2*D.M[m]["gam"][n - 1]*T*np.sqrt(4*14401/(2*D.M[m]["om"][n - 1]*T))
        out.append(dict(source="Table 2", m=m, n=n, model=g, solver=solver[m, n], measured=meas))
    for Re, meas, q in ((13077.02, .0052, .911), (6422.61, .0088, .947), (2620.55, .0181, .967)):
        R = .03
        D = Dish(R, 1.379*R, 30, sigma=1000*G*R*R/365, rho=1000., nu=R*np.sqrt(G*R)/Re)
        out.append(dict(source="Table 3", Re=Re, m=0, n=1, model=D.M[0]["gam"][0]*np.sqrt(R/G), solver=q*meas, measured=meas))
    for r in out:
        r["model_over_solver"] = round(r["model"]/r["solver"], 3)
        r["measured_over_model"] = round(r["measured"]/r["model"], 3)
        r["model"], r["solver"] = float("%.4g" % r["model"]), float("%.4g" % r["solver"])
    return out


def state(D, amp, kap, seed=1):
    g = np.random.default_rng(seed)
    c, p = [], []
    for m, M in enumerate(D.M):
        n = len(M["z"])
        q = [(g.normal(size=n) + 1j*g.normal(size=n)*(m > 0))*(M["z"] < kap)*amp for _ in range(2)]
        c.append(q[0]); p.append(q[1]*np.sqrt(G/M["k"]))
    return c, p


def norm(x):
    return np.sqrt(sum(np.sum(abs(q)**2) for q in x))


def against_exact():
    out = []
    for pinned in (False, True):
        D = Dish(.02, .01, 20, pinned=pinned, nu=0, nt=64)
        for amp in (1e-4, 5e-5, 2.5e-5):
            c, p = state(D, amp, 7)
            dc, _ = D.forces(c, p, 0.)
            lin = [M["D"]*q for M, q in zip(D.M, p)]
            ex = D.ana(exact_rates(D, c, p), "F")
            out.append(dict(pinned=pinned, amp_m=amp,
                            error_third_order=float("%.3g" % (norm([a + b - e for a, b, e in zip(dc, lin, ex)])/norm(ex))),
                            error_linear=float("%.3g" % (norm([b - e for b, e in zip(lin, ex)])/norm(ex)))))
    return out


def energy_drift():
    D = Dish(.02, .01, 20, nu=0, nt=64)
    c, p = state(D, 6e-5, 8)
    E0 = D.energy(c, p)
    a, b = D.run(c, p, lambda t: 0.0, .05, 1/4000)
    return float("%.2g" % abs(D.energy(a, b)/E0 - 1))


def fixture():
    """A loud two-tone sound on a small dish with a meniscus: truth for dish.c."""
    D = Dish(.02, .01, 24, slope=.5, film=True, nr=48, nt=128)
    c, p = state(D, 3e-5, 10, seed=3)
    f = lambda t: 9*np.sin(2*np.pi*61.7*t) + 5*np.sin(2*np.pi*143*t + 1)
    a, b = D.run(c, p, f, .05, 1/12000)
    pk = lambda q: [[[float("%.12g" % v.real), float("%.12g" % v.imag)] for v in x] for x in q]
    h = D.syn(a, "H")
    return dict(R=.02, d=.01, kapmax=24, slope=.5, film=True, T=.05, c0=pk(c), p0=pk(p), c=pk(a), p=pk(b),
                max_h=float(abs(h).max()), max_dh=float(abs(D.syn(a, "dH")).max()),
                f_hz=[[float(v/2/np.pi) for v in M["om"]] for M in D.M], gam=[[float(v) for v in M["gam"]] for M in D.M])


if __name__ == "__main__":
    ex = experiments()
    w = [r for r in ex if r["source"] != "Zhang"]
    R = dict(schema="physicymatics.c008.v0", sources=SRC, experiments=ex, damping=damping_check(), against_exact=against_exact(),
             energy_drift_0p05s=energy_drift(),
             summary=dict(pinned=[min(r["pinned_over_measured"] for r in w), max(r["pinned_over_measured"] for r in w)],
                          sliding=[min(r["sliding_over_measured"] for r in w), max(r["sliding_over_measured"] for r in w)],
                          note="water, 18 frequencies from two laboratories (6 free, 12 driven); Zhang listed separately"))
    json.dump(R, open(os.path.join(HERE, "c008_result.json"), "w"), indent=1)
    fx = fixture()
    json.dump(fx, open(os.path.join(HERE, "..", "..", "webapp", "src", "data", "truth", "listen_dish.json"), "w"))
    for r in ex + R["against_exact"]:
        print(r)
    print(R["energy_drift_0p05s"], R["summary"], fx["max_h"], fx["max_dh"])
