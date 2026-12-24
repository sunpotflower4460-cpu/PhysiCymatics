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
    assert all(abs(e["sliding_over_measured"] - 1) < 0.03 for e in z)


def test_damping_matches_the_published_viscous_solver():
    d = c008.damping_check()
    assert json.loads(json.dumps(d)) == R["damping"] and len(d) == 9
    assert all(abs(e["model_over_solver"] - 1) < 0.02 for e in d)
    assert all(0.98 < e["measured_over_model"] < 1.30 for e in d)


def test_error_against_the_exact_problem_vanishes_with_the_wave():
    # sliding edge: third order (8 per halving). Pinned: only 4-5, a floor.
    for pinned, factor in ((False, 7.5), (True, 4)):
        r = sorted((e for e in R["against_exact"] if e["pinned"] == pinned), key=lambda e: -e["amp_m"])
        e = [x["error_third_order"] for x in r]
        assert all(b < a / factor for a, b in zip(e, e[1:]))
        assert all(x["error_third_order"] < x["error_linear"] for x in r)
    assert R["energy_drift_0p05s"] < 1e-7
