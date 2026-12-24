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
    assert 0.4 < s["onset_measured_over_film"][0] and s["onset_measured_over_film"][1] < 1.3
    assert 0.7 < s["damping_measured_over_film"][0] and s["damping_measured_over_film"][1] < 1.0
