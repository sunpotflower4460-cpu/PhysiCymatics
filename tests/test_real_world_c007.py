"""c007: published measurements vs the models. Recomputes the committed result
and freezes what it shows, including where the clean-water model is WRONG."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "oracles", "c007_real_world")
sys.path.insert(0, D)
import c007  # noqa: E402

R = json.load(open(os.path.join(D, "c007_result.json")))


def test_committed_result_is_what_the_code_gives():
    w, p = c007.water(), c007.plate()
    assert json.loads(json.dumps(w)) == R["water"]
    assert json.loads(json.dumps(p)) == R["plate"]


def test_thin_disc_frequency_and_mode_ratio():
    d = {r["disc"]: r for r in R["plate"]["fundamental"]}
    assert abs(d["Al4"]["measured_over_model"] - 1) < 0.01      # radius/thickness 10.8
    q = R["plate"]["mode_ratio_30_20"]
    assert abs(q["measured"] / q["model"] - 1) < 0.01           # radius/thickness 31


def test_thick_discs_fall_below_thin_plate_theory():
    """A floor, not a success: the deviation grows with thickness/radius."""
    rows = sorted(R["plate"]["fundamental"], key=lambda r: r["radius_over_thickness"])
    x = [r["measured_over_model"] for r in rows]
    assert x == sorted(x) and x[0] < 0.9


def test_real_water_is_not_clean_water():
    s = R["summary"]
    assert s["onset_measured_over_clean"][0] > 1.9              # clean model always starts too early
    assert 0.55 < s["onset_measured_over_film"][0] and s["onset_measured_over_film"][1] < 1.7
    assert 0.9 < s["damping_measured_over_film"][0] and s["damping_measured_over_film"][1] < 1.2


def test_film_friction_is_the_exact_root():
    import numpy as np
    for f in (20, 30, 70, 220):
        k = c007.k_of(f, 1.0, .0728)
        w = 2*np.pi*f
        w0 = np.sqrt(c007.G*k + .0728/998.0*k**3)
        r = c007.rigid_root(k, w0, 1e-6)
        assert abs(c007.damping(k, w, 1.0, 1e-6, True)/r - 1) < 0.001


def test_what_the_film_does_not_explain_stays_on_record():
    s = R["summary"]
    assert s["soap_measured_over_film"][0] < 0.5 and s["soap_measured_over_film"][1] > 2
    assert len(R["water"]["onset_excluded_ms2"]) == 7
    assert s["excluded_measured_over_clean"][1] < 0.3
