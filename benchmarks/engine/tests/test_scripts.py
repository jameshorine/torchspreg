"""``scaling.py`` and ``raster_scale.py`` as one design file (#273): n <= 10^4."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from .. import data
from ..design import load_design
from ..fit import timed_fit
from .test_run import SAME

BENCHMARKS = Path(data.__file__).resolve().parents[1]
DESIGNS = BENCHMARKS / "engine" / "designs"
SCRIPT_SEEDS = {"logdet": 0, "trace": 1}  # the package's defaults


@pytest.fixture
def script(monkeypatch):
    """Imports a benchmark script, which finds its helpers in its own folder."""
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    return importlib.import_module


def test_scaling_design_has_the_points_of_the_script(script):
    """The script's default sweeps and limits, and n = 10^8."""
    sweep = script("scaling").points([32, 100, 316, 1000, 3162], [2, 8, 32, 128], 316)
    cells = {(p["n"], p["k"]) for p in sweep} | {(10**8, 2)}
    ran = {}
    for p in load_design(DESIGNS / "scaling.toml").runnable:
        if p.role == "reference":  # untimed
            continue
        s, c = p.scenario, p.config
        assert (s.rho, s.w, s.mask, s.x) == (0.7, "rook", "full", "iid")
        n = data.raster_side(s.n, s.mask) ** 2
        ran.setdefault((s.model, c.library, c.method, c.device), set()).add((n, s.k))
    expected = {}
    for model in ("lag", "error"):
        for device in ("cpu", "cuda", "mps"):
            expected[model, "torchspreg", "cheb", device] = cells
        lu = {(n, k) for n, k in cells if n <= 100_000}
        expected[model, "torchspreg", "lu", "cpu"] = lu
        spreg = {(n, k) for n, k in cells if n <= 20_000}
        expected[model, "spreg", "lu", "cpu"] = spreg
    assert ran == expected


@pytest.mark.parametrize("n", [1000, 10_000])  # dense and stochastic traces
@pytest.mark.parametrize("method", ["cheb", "lu"])
@pytest.mark.parametrize("model", ["lag", "error"])
def test_scaling_fits_are_reproduced(monkeypatch, script, model, method, n):
    """The script's data and probe seeds give the script's estimates (k = 2)."""
    raster_scale = script("raster_scale")
    monkeypatch.setattr(raster_scale, "set_torch_threads", dict)  # leave them alone
    (point,) = (
        p
        for p in load_design(DESIGNS / "scaling.toml", n=n).runnable
        if (p.scenario.model, p.config.method) == (model, method)
        and (p.config.library, p.config.device) == ("torchspreg", "cpu")
        and p.role != "reference"
    )
    s = point.scenario
    side = data.raster_side(n, s.mask)
    X, y, _ = raster_scale.simulate(side, s.rho, model)
    kw = {"order": 120, "probes": 32}
    theirs = raster_scale.fit_torchspreg(model, method, "cpu", side, y, X, kw, 0, 0)
    geometry = data.build_geometry(n, s.w, s.mask, 0)
    same = data.simulate(s, geometry, np.random.default_rng(0))
    ours = timed_fit(point.config, same, SCRIPT_SEEDS, warmup=0, fits=0)
    for a, b in (
        ("beta", "betas"),
        ("spatial", "spatial"),
        ("se_beta", "std_err"),
        ("se_spatial", "se_spatial"),
        ("logll", "logll"),
    ):
        np.testing.assert_allclose(ours[a], theirs[b], rtol=SAME, err_msg=a)


def test_scaling_design_has_the_points_of_raster_scale():
    """--n 10000 1000000 keeps the script's two sizes, all at k = 2."""
    points = load_design(DESIGNS / "scaling.toml", n=[10_000, 1_000_000]).points
    assert {(p.scenario.n, p.scenario.k) for p in points} == {(10**4, 2), (10**6, 2)}
