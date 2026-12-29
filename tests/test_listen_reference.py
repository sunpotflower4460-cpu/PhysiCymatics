"""Guards the judges of the web app's "音を聴かせる" path: the committed JSON the
TypeScript/wasm tests compare against must be what the Python references produce,
and the water judge must reproduce the c003 onset by itself."""
import json
import os

import numpy as np
import pytest

from reference import listen_plate as lp
from reference import listen_water as lw

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "webapp", "src", "data")


def _load(*p):
    with open(os.path.join(DATA, *p)) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def modes():
    return lp.build_modes()


def test_basis_file_is_the_reference(modes, tmp_path):
    lp.gen_basis(tmp_path / "b.json")
    new, old = json.load(open(tmp_path / "b.json")), _load("listen_basis.json")
    assert len(new["modes"]) == len(old["modes"]) == 30
    for a, b in zip(new["modes"], old["modes"]):
        assert (a["m"], a["k"]) == (b["m"], b["k"])
        assert a["f_hz"] == pytest.approx(b["f_hz"], rel=1e-9)
        assert a["M_kg"] == pytest.approx(b["M_kg"], rel=1e-9)
        assert np.allclose(a["R"], b["R"], atol=1e-9)


def test_basis_has_the_oracle_eigenvalues(modes):
    lam = np.array([m.lam for m in modes])
    hit = 0
    for row in lp.pm.mode_table(nu=lp.NU):               # two-route checked (c001)
        if row["lam_ritz"] < np.max(lam):
            assert np.min(np.abs(lam/row["lam_ritz"] - 1)) < 1e-6
            hit += 1
    assert hit >= 20


def test_plate_fixture_is_the_reference(modes):
    T = _load("truth", "listen_plate.json")
    sig = np.array(T["signal"])
    assert np.allclose(np.round(lp.test_signal(T["fs"], len(sig)), 9), sig, atol=2e-9)
    dof = lp.dofs(modes)
    om = np.array([2*np.pi*modes[i].f_hz for i, _ in dof])
    ms = np.array([modes[i].M_kg for i, _ in dof])
    b = lp.phi(modes, dof, *T["drive"])[0]/ms
    q, qd, _ = lp.propagate(om, lp.ZETA, b, sig*T["force_n_per_fs"], 1/T["fs"])
    assert np.allclose(q[-1], T["q_end"], rtol=0, atol=1e-9*np.max(np.abs(q[-1])))
    assert np.allclose(qd[-1], T["qd_end"], rtol=0, atol=1e-9*np.max(np.abs(qd[-1])))


def test_water_fixture_is_the_oracle_equations():
    T = _load("truth", "listen_water.json")
    h, _ = lw.run(np.array(T["h0"]), T["L"], lw.sound, T["T"], 1/6000)
    want = np.array(T["h"])
    assert np.max(np.abs(h - want))/np.max(np.abs(want)) < 2e-6


@pytest.mark.slow
def test_grain_fixture_is_the_reference(modes):
    T = _load("truth", "listen_plate.json")
    r = T["runs"][0]
    sig = np.array(T["signal"])
    for g, want in zip(r["grains"][:2], r["final"]):
        got = lp.grain_run(modes, sig*r["force"], 1/T["fs"], T["drive"], g, r["z0"], T["v_stick"])
        assert got["bounces"] == want["bounces"]
        assert got["x"] == pytest.approx(want["x"], abs=1e-9)
        assert got["z"] == pytest.approx(want["z"], abs=1e-8)
