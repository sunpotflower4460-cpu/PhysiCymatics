"""c008: water in a round dish. Recomputes the comparison with published
frequencies and freezes what it shows, including where the model is WRONG."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "oracles", "c008_dish")
sys.path[:0] = [D, os.path.join(ROOT, "reference")]
import c008  # noqa: E402

R = json.load(open(os.path.join(D, "c008_result.json")))
WATER = [e for e in R["experiments"] if e["source"] != "Zhang"]


def test_committed_result_is_what_the_code_gives():
    assert json.loads(json.dumps(c008.experiments())) == R["experiments"]


def test_pinned_water_line_matches_and_sliding_one_does_not():
    assert len(WATER) == 18
    assert all(0.96 < e["pinned_over_measured"] < 1.02 for e in WATER)
    assert all(e["sliding_over_measured"] < 0.93 for e in WATER)


def test_known_misfit_is_kept_on_record():
    z = [e for e in R["experiments"] if e["source"] == "Zhang"]
    assert z and all(e["pinned_over_measured"] > 1.03 for e in z)


def test_measured_damping_is_stronger_than_the_model():
    q = [v for e in R["experiments"] for k, v in e.items() if "damping" in k and "over" in k]
    assert q and min(q) >= 1.05 and max(q) < 1.6


def test_third_order_closes_on_the_exact_problem():
    for pinned in (False, True):
        r = sorted((e for e in R["against_exact"] if e["pinned"] == pinned), key=lambda e: -e["amp_m"])
        e = [x["error_third_order"] for x in r]
        assert all(b < a / 3 for a, b in zip(e, e[1:]))
        assert all(x["error_third_order"] < x["error_linear"] for x in r)
    assert R["energy_drift_0p05s"] < 1e-7
