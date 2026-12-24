"""c007 — the models against PUBLISHED MEASUREMENTS on real discs and real water.

PUT-IN     : measured values copied from the papers named in each entry (tables
             or text; "figure" = read from the vector coordinates of a plot),
             the paper's own geometry and liquid; c001 free-edge disc equation;
             c003 water onset 4 g w0/(k tanh kh); damping of
               clean : 2 nu k^2 (+ c003 floor friction)
               film  : (k/2) sqrt(nu w/2) coth kh + nu k^2/4 (+ floor), a surface
                       that cannot stretch (dirt/surfactant film). nu k^2/4
                       replaces 2 nu k^2; both are expansions of the exact
                       root checked by rigid_root().
             NOTHING is fitted here. Al modulus 69 GPa is a handbook value.
EMERGED    : how far prediction and measurement are apart.
CLAIM-TIER : measured (theirs) vs measured-within-model (ours).
FLOORS     : other people's dishes, not ours; surface tension of dirty water
             differs from lab to lab (28-73 mN/m) and moves the wavelength; onset
             found by raising the drive reads high (waiting time); the film
             formula is the limit of a completely rigid film; 7 of the 12 bare-water
             onsets come from one paper whose authors had already found that this
             kind of friction fits their data.
Run: python oracles/c007_real_world/c007.py   -> c007_result.json
"""
import json
import os
import sys

import numpy as np
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
import plate_modal as pm  # noqa: E402

G = 9.81
SRC = {
    "coins": "arXiv:2610.29194, Table VI + Sec. on the sterling disc (machined, centre-held, struck)",
    "sheet": "arXiv:2605.18273, Fig. 8 white circles (uncovered water, 150 mm dish, 10 mm deep, sigma 28 mN/m fitted there)",
    "waves": "arXiv:1603.02654, Table III (attenuation of travelling ripples, sigma 60 mN/m)",
    "anu": "arXiv:1403.7880 (water + 2-10 % milk + surfactant, 178 mm dish, 30 mm deep)",
    "mit": "arXiv:2205.01627, Methods (deionised water 1 cSt, 1.7 mm deep, 158 mm bath)",
    "madrid": "arXiv:2007.11914, Suppl. Tables T1, T2 (ultrapure water, with and without surfactant, 200 mm dish, 20 mm deep)",
    "chladni": "Entropy 26(3):264, PMC10969725",
}


# ---------------------------------------------------------------- water
def k_of(f_wave, h, sigma, rho=998.0):
    w = 2 * np.pi * f_wave
    return optimize.brentq(
        lambda k: (G * k + sigma * k**3 / rho) * np.tanh(min(k * h, 50)) - w * w, 1.0, 1e5)


def damping(k, w, h, nu, film):
    s = np.sqrt(nu * w / 2)
    floor = k * s / np.sinh(min(2 * k * h, 300))
    if film:
        return 0.5 * k * s / np.tanh(min(k * h, 50)) + 0.25 * nu * k * k + floor
    return 2 * nu * k * k + floor


def rigid_root(k, w0, nu):
    """Exact decaying root of linear Navier-Stokes under an inextensible deep
    surface: n^2 + w0^2 (1 - k/m) = 0, m^2 = k^2 + n/nu. Returns the decay rate."""
    n = 1j * w0
    for _ in range(200):
        n = 1j * w0 * np.sqrt(1 - k / np.sqrt(k * k + n / nu))
    return float(-n.real)


def onset(f, h, sigma, nu, film):
    k = k_of(f / 2, h, sigma)
    w = np.pi * f
    return 4 * w * damping(k, w, h, nu, film) / (k * np.tanh(min(k * h, 50)))


def water():
    out = {"onset_ms2": [], "onset_soap_ms2": [], "onset_excluded_ms2": [], "damping_per_s": [], "wavelength_mm": []}
    rows = [("sheet", f, a * G, .010, .028, 1.0e-6) for f, a in
            ((30, .210), (40, .330), (50, .497), (60, .544), (70, .690), (80, .812), (90, .832))]
    rows += [("anu", 60, .6 * G, .030, .0728, 1.0e-6), ("mit", 140, 1.830 * G, .0017, .0728, 1.0e-6)]
    rows += [("madrid", f, a, .020, .072, 1.0e-6) for f, a in ((47, 2.0), (60, 2.3), (73, 3.0))]
    soap = [("aescin", f, a, .040) for f, a in ((35, .5), (47, 1.6), (60, 3.0), (73, 5.0))]
    soap += [("CTAB 0.1 mM", 47, 4.1, .062), ("CTAB 1 mM", 47, 6.7, .055)]
    low = [("bare", f, a, .072) for f, a in ((10, .001), (15, .002), (25, .006), (35, .01))]
    low += [("aescin", f, a, .040) for f, a in ((10, .001), (15, .02), (25, .04))]
    for key, group in (("onset_soap_ms2", soap), ("onset_excluded_ms2", low)):
        for liquid, f, a, sig in group:
            c, m = onset(f, .020, sig, 1.0e-6, False), onset(f, .020, sig, 1.0e-6, True)
            out[key].append(dict(source="madrid", liquid=liquid, drive_hz=f, measured=a, clean=round(c, 3),
                                 film=round(m, 3), measured_over_clean=round(a / c, 4),
                                 measured_over_film=round(a / m, 4)))
    for src, f, a, h, sig, nu in rows:
        c, m = onset(f, h, sig, nu, False), onset(f, h, sig, nu, True)
        out["onset_ms2"].append(dict(source=src, drive_hz=f, measured=round(a, 3), clean=round(c, 3),
                                     film=round(m, 3), measured_over_clean=round(a / c, 2),
                                     measured_over_film=round(a / m, 2)))
    for f, g in ((15, 1.40), (16, 1.92), (18, 1.94), (23, 2.70), (33, 4.07), (39, 5.71)):
        k = k_of(f, 1.0, .060, 1000.0)
        c, m = (damping(k, 2 * np.pi * f, 1.0, 1.0e-6, x) for x in (False, True))
        out["damping_per_s"].append(dict(source="waves", wave_hz=f, measured=g, clean=round(c, 3),
                                         film=round(m, 3), measured_over_clean=round(g / c, 2),
                                         measured_over_film=round(g / m, 2)))
    for f, lam in ((30, 13.70), (40, 9.40), (50, 7.73), (60, 6.54), (70, 5.76), (80, 5.11), (90, 4.71)):
        p = 2000 * np.pi / k_of(f / 2, .010, .028)
        out["wavelength_mm"].append(dict(source="sheet", drive_hz=f, measured=lam, model=round(p, 2),
                                         note="sigma was fitted by the authors to these points"))
    for f, lam in ((30, 14.0), (60, 8.0)):
        p = 2000 * np.pi / k_of(f / 2, .030, .0728)
        out["wavelength_mm"].append(dict(source="anu", drive_hz=f, measured=lam, model=round(p, 2),
                                         note="clean-water sigma; theirs had surfactant (not stated)"))
    return out


# ---------------------------------------------------------------- plate
def lam2(m, nu, lo, hi):
    x = np.linspace(lo, hi, 800)
    d = pm._det_free_vec(x, m, nu)
    i = int(np.nonzero(d[:-1] * d[1:] < 0)[0][0])
    return optimize.brentq(pm._det_free, x[i], x[i + 1], args=(m, nu)) ** 2


def plate():
    nu, E, L = .35, 69e9, lam2(2, .35, 1.5, 3.0)
    discs = []
    for n, d, t, rho, f, q in (("Al1", 25.05, 3.181, 2679, 24821.2, 1348), ("Al2", 34.0, 6.581, 2709, 25953.9, 4074),
                               ("Al3", 48.0, 6.581, 2725, 13728.9, 1912), ("Al4", 68.0, 3.163, 2712, 3525.1, 9909),
                               ("Al5", 68.0, 6.579, 2709, 7111.3, 872)):
        a, t = d / 2e3, t / 1e3
        p = L / (2 * np.pi * a * a) * np.sqrt(E * t * t / (12 * rho * (1 - nu * nu)))
        discs.append(dict(disc=n, radius_over_thickness=round(a / t, 2), measured_hz=f, thin_plate_hz=round(p, 1),
                          measured_over_model=round(f / p, 4), Q=q, zeta=round(1 / (2 * q), 6)))
    r = lam2(3, .37, 2.5, 4.2) / lam2(2, .37, 1.5, 3.0)
    return {"source": "coins", "fundamental": discs,
            "mode_ratio_30_20": dict(specimen="machined sterling disc, radius/thickness 31", measured=2.353,
                                     model=round(r, 3), note="needs no modulus, density or size")}


NOT_USED = [
    dict(source="chladni", why="24 cm and 18 cm acrylic discs peak at nearly the same 158/160 Hz; a free disc "
         "scales as 1/a^2 (x1.78): the peaks are not those of the plate alone"),
    dict(source="madrid", why="its 10-35 Hz bare-water and 10-25 Hz aescin onsets lie far BELOW even the clean-surface "
         "minimum; not explained; listed under onset_excluded_ms2 and left out of the summary"),
    dict(source="mit", why="its wavelength 4.60 mm is given next to the dispersion relation and may be computed, "
         "so only the onset is used"),
]


def summary(w, p):
    o = [r["measured_over_film"] for r in w["onset_ms2"]]
    c = [r["measured_over_clean"] for r in w["onset_ms2"]]
    s = [r["measured_over_film"] for r in w["onset_soap_ms2"]]
    x = [r["measured_over_clean"] for r in w["onset_excluded_ms2"]]
    g = [r["measured_over_film"] for r in w["damping_per_s"]]
    thin = [r for r in p["fundamental"] if r["radius_over_thickness"] > 10][0]
    return dict(soap_measured_over_film=[min(s), max(s)], excluded_measured_over_clean=[min(x), max(x)],
                onset_measured_over_clean=[min(c), max(c)], onset_measured_over_film=[min(o), max(o)],
                onset_film_median=round(float(np.median(o)), 2), onset_clean_median=round(float(np.median(c)), 2),
                damping_measured_over_film=[min(g), max(g)],
                thinnest_disc_measured_over_model=thin["measured_over_model"])


if __name__ == "__main__":
    w, p = water(), plate()
    R = dict(schema="physicymatics.c007.v0", sources=SRC, water=w, plate=p, not_used=NOT_USED, summary=summary(w, p))
    json.dump(R, open(os.path.join(HERE, "c007_result.json"), "w"), indent=1)
    for key in w:
        print(key)
        for r in w[key]:
            print("  ", {k: v for k, v in r.items() if k != "note"})
    for r in p["fundamental"]:
        print(r)
    print(p["mode_ratio_30_20"])
    print(R["summary"])
