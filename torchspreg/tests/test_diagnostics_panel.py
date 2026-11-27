"""Pooled-panel LM tests (issue #21) against spreg.diagnostics_panel."""

import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph
from packaging.version import Version

import torchspreg
import torchspreg.diagnostics_panel as TD  # noqa: N812
from torchspreg import PanelOperator, RasterWeights, SparseWeights

FUNCS = {
    "panel_LMlag": "lml",
    "panel_LMerror": "lme",
    "panel_rLMlag": "rlml",
    "panel_rLMerror": "rlme",
}
#: spreg main, spreg/tests/test_diagnostics_panel.py (after PR 212)
SPREG_MAIN = {
    "panel_LMlag": (52.06732964449592, 5.36298288480122e-13),
    "panel_LMerror": (81.69630396101608, 1.5868998506678388e-19),
    "panel_rLMlag": (2.5125780962741793, 0.11294102977710921),
    "panel_rLMerror": (32.14155241279442, 1.4333858484607395e-08),
}
RTOL = 1e-8
STATES = ["Kansas", "Missouri", "Oklahoma", "Arkansas"]


def _quiet(build):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


@pytest.fixture(scope="module")
def ncovr():
    """spreg's test data: NCOVR counties of four states, HR ~ RD + PS, queen."""
    try:
        path = libpysal.examples.get_path("NAT.shp")
    except Exception:
        path = None
    if path is None:
        try:
            libpysal.examples.load_example("NCOVR")
            path = libpysal.examples.get_path("NAT.shp")
        except Exception:
            pytest.skip("NCOVR example not available")
    db = gpd.read_file(path)
    db = db[db["STATE_NAME"].isin(STATES)].copy()
    return {
        "db": db,
        "y": db[["HR70", "HR80", "HR90"]],
        "x": db[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]],
        "graph": _quiet(lambda: Graph.build_contiguity(db, rook=False).transform("r")),
    }


@pytest.fixture
def SD():  # noqa: N802
    """spreg.diagnostics_panel with the T tr information term (spreg >= 1.9.2)."""
    import spreg

    if Version(spreg.__version__) < Version("1.9.2"):
        pytest.skip("spreg < 1.9.2 squares the trace in the information term")
    return pytest.importorskip("spreg.diagnostics_panel")


def _dense_reference(y, X, W, T):
    """spreg's formulas with the dense annihilator, for small panels."""
    n, k = X.shape
    Wnt = np.kron(np.eye(T), W)
    xtxi = np.linalg.inv(X.T @ X)
    b = xtxi @ X.T @ y
    u = y - X @ b
    sig2 = (u.T @ u).item() / (n - k)
    tr = T * (np.trace(W @ W) + np.trace(W.T @ W))
    wxb = Wnt @ (X @ b)
    M = np.eye(n) - X @ xtxi @ X.T
    J = (wxb.T @ M @ wxb).item() / sig2 + tr
    uwy, uwu = (u.T @ Wnt @ y).item() / sig2, (u.T @ Wnt @ u).item() / sig2
    return {
        "lml": uwy**2 / J,
        "lme": uwu**2 / tr,
        "rlml": (uwy - uwu) ** 2 / (J - tr),
        "rlme": (uwu - tr / J * uwy) ** 2 / (tr * (1 - tr / J)),
    }


# ---------------------------------------------------------------------------
# parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fn", sorted(FUNCS))
def test_ncovr_spreg_main_values(ncovr, fn):
    """The reference values of spreg main's own test, at rtol 1e-8."""
    res = getattr(torchspreg, fn)(ncovr["y"], ncovr["x"], ncovr["graph"])
    np.testing.assert_allclose(res, SPREG_MAIN[fn], rtol=RTOL)


@pytest.mark.parametrize("fn", sorted(FUNCS))
def test_ncovr_parity(SD, ncovr, fn):
    """Live parity with the installed spreg (queen W built as spreg's test)."""
    db = ncovr["db"]
    w = _quiet(lambda: libpysal.weights.Queen.from_dataframe(db, use_index=True))
    w.transform = "r"
    ref = getattr(SD, fn)(ncovr["y"], ncovr["x"], w)
    ours = getattr(TD, fn)(ncovr["y"], ncovr["x"], ncovr["graph"])
    assert isinstance(ours[0], float) and isinstance(ours[1], float)
    np.testing.assert_allclose(ours, ref, rtol=RTOL)


def test_lm_tests_dict(ncovr):
    res = TD.panel_lm_tests(ncovr["y"], ncovr["x"], ncovr["graph"])
    assert list(res) == ["lme", "lml", "rlme", "rlml"]
    for fn, key in FUNCS.items():
        one = getattr(TD, fn)(ncovr["y"], ncovr["x"], ncovr["graph"])
        np.testing.assert_allclose(one, res[key], rtol=1e-12)


def test_input_forms(ncovr):
    """Long input and every weights form give the wide-input result."""
    y, x, g = ncovr["y"], ncovr["x"], ncovr["graph"]
    ref = TD.panel_lm_tests(y, x, g)
    N, T = y.shape
    y_long = y.to_numpy().reshape(-1, 1, order="F")
    x_long = np.column_stack(
        [x.to_numpy()[:, j * T : (j + 1) * T].reshape(-1, order="F") for j in range(2)]
    )
    W = sp.csr_array(g.sparse)
    for args in [
        (y_long, x_long, g),
        (y, x, W),
        (y, x, g.to_W()),  # spreg's libpysal W
        (y, x, SparseWeights(W)),
        (y, x, PanelOperator(W, T)),
        (y, np.column_stack([np.ones(N), x.to_numpy()]), g),  # constant dropped
    ]:
        res = TD.panel_lm_tests(*args)
        for key in ref:
            np.testing.assert_allclose(res[key], ref[key], rtol=1e-12)


def test_binary_raster_dense_reference():
    """Non-row-standardized raster weights against the dense formulas."""
    side, T = 9, 4
    w = RasterWeights(np.ones((side, side), bool), "rook")
    W = sp.csr_array(w.to_scipy())
    W.data[:] = 1.0  # binary
    rng = np.random.default_rng(3)
    x = rng.standard_normal((side * side * T, 2))
    e = rng.standard_normal((side * side * T, 1))
    y = 1.0 + x @ [[1.0], [-0.5]] + e + 0.3 * np.kron(np.eye(T), W.toarray()) @ e
    X = np.column_stack([np.ones(len(y)), x])
    ref = _dense_reference(y, X, W.toarray(), T)
    res = TD.panel_lm_tests(y, x, W)
    for key in ref:
        np.testing.assert_allclose(res[key][0], ref[key], rtol=1e-10)


def test_never_densifies(monkeypatch):
    """No to_scipy, no N x N or NT x NT object on the raster path."""

    def boom(*a, **k):
        raise AssertionError("densified")

    monkeypatch.setattr(RasterWeights, "to_scipy", boom)
    monkeypatch.setattr(PanelOperator, "to_scipy", boom)
    w = RasterWeights(np.ones((20, 20), bool), "queen")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((w.n * 3, 2))
    y = x.sum(1, keepdims=True) + rng.standard_normal((w.n * 3, 1))
    res = TD.panel_lm_tests(y, x, w)
    assert all(np.isfinite(v[0]) and 0 <= v[1] <= 1 for v in res.values())


def test_errors(ncovr):
    g = ncovr["graph"]
    with pytest.raises(ValueError, match="ntx1 or nxt"):
        TD.panel_LMlag(np.ones((7, 1)), np.ones((7, 1)), g)
    with pytest.raises(ValueError, match="weights matrix"):
        TD.panel_LMerror(ncovr["y"], ncovr["x"], None)


@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_float32_devices(ncovr, device):
    ref = TD.panel_lm_tests(ncovr["y"], ncovr["x"], ncovr["graph"])
    res = TD.panel_lm_tests(
        ncovr["y"], ncovr["x"], ncovr["graph"], device=device, dtype=torch.float32
    )
    for key in ref:
        np.testing.assert_allclose(res[key], ref[key], rtol=1e-3)


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_panel_lm(device):
    """N = 10^6 raster, T = 10 (10^7 rows): size under H0, power under SMA errors."""
    side, T = 1000, 10
    N = side * side
    dtype = device_dtype(device)
    op = RasterWeights(np.ones((side, side), bool), "queen", device, dtype)
    P = PanelOperator(op.to("cpu", torch.float64), T)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N * T, 2, generator=g, dtype=torch.float64)
    e = torch.randn(N * T, 1, generator=g, dtype=torch.float64)
    xb = 1.0 + x @ torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    null = TD.panel_lm_tests((xb + e).numpy(), x.numpy(), op)
    # chi2(1) under H0: P(stat > 30) < 5e-8
    assert all(stat < 30 for stat, _ in null.values())
    sma = TD.panel_lm_tests((xb + e + 0.2 * P.matmat(e)).numpy(), x.numpy(), op)
    assert sma["lme"][0] > 1e3 and sma["lme"][1] < 1e-12
