"""Baltagi-Song-Koh panel LM tests (issue #34) against spreg's BSK_tests."""

import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from _parity import assert_spreg_parity
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph
from scipy import stats

import torchspreg
import torchspreg.diagnostics_panel as TD  # noqa: N812
from torchspreg import (
    BSK_tests,
    ML_ErrorPooled,
    PanelOperator,
    PanelRE,
    PooledOLS,
    RasterWeights,
    SparseWeights,
    as_operator,
)
from torchspreg.solve import resolvent

EAST = [9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42, 44, 45, 50, 51, 54]
TESTS = list(TD.BSK_TESTS)
#: issue #34: closed-form statistics at rtol 1e-8
RTOL = 1e-8
#: LMC_RE after two ML refits of lambda (ours and spreg's). Both stop bounded
#: Brent at xatol = 1e-7 (spreg's epsilon), leaving lambda within ~8e-8 of the
#: optimum, so the two can differ by ~1.6e-7; on NCOVR east the statistic moves
#: 1.35x relative per unit lambda: <= 2.2e-7. Rounding alone changes Brent's
#: path (5.4e-8 in CI's minimal environment); 1e-6 still fails #121's 2.3e-5.
ITER_RTOL = 1e-6
#: spreg's 1 - cdf rounds to 1 ulp of 1 (1.1e-16)
P_ATOL = 1e-15


def _quiet(build):
    with warnings.catch_warnings():  # islands, disconnected components
        warnings.simplefilter("ignore")
        return build()


@pytest.fixture
def SB():  # noqa: N802
    """spreg.diagnostics_panel with BSK_tests (spreg >= 1.9.2); else skip."""
    mod = pytest.importorskip("spreg.diagnostics_panel")
    if not hasattr(mod, "BSK_tests"):
        pytest.skip("this spreg has no BSK_tests")
    return mod


@pytest.fixture
def P(SB):
    return pytest.importorskip("spreg.panel")


@pytest.fixture(scope="module")
def ncovr():
    """spreg's panel test data: NCOVR eastern states, HR70/80/90 ~ RD + PS."""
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
    db = db[db["STFIPS"].isin(EAST)]
    g = _quiet(lambda: Graph.build_contiguity(db, rook=False).transform("r"))
    y = db[["HR70", "HR80", "HR90"]]
    x = db[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]]
    return {"y": y, "x": x, "graph": g, "w": _quiet(g.to_W)}


@pytest.fixture(scope="module")
def ours(ncovr):
    """torchspreg's three models on NCOVR east (diagnostics off)."""
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    return {
        "PooledOLS": PooledOLS(*args, spat_diag=False),
        "PanelRE": PanelRE(*args, spat_diag=False),
        "ML_ErrorPooled": ML_ErrorPooled(*args, nonspat_diag=False),
    }


def _spreg_model(P, ncovr, name):
    args = (ncovr["y"], ncovr["x"], ncovr["w"])
    off = {"ML_ErrorPooled": "nonspat_diag"}.get(name, "spat_diag")
    return getattr(P, name)(*args, **{off: False})


def _assert_table(res, ref, rtol=RTOL, stat_rtol=None):
    assert list(res.columns) == ["Test", "Statistic", "df", "p-value"]
    assert list(res["Test"]) == list(ref["Test"])
    assert list(res["df"]) == list(ref["df"]) and res["df"].dtype == np.int64
    stat_rtol = np.broadcast_to(stat_rtol or rtol, len(ref))
    for i in range(len(ref)):
        np.testing.assert_allclose(
            res["Statistic"][i], ref["Statistic"][i], rtol=stat_rtol[i]
        )
    np.testing.assert_allclose(res["p-value"], ref["p-value"], rtol=rtol, atol=P_ATOL)


# ---------------------------------------------------------------------------
# parity with spreg main
# ---------------------------------------------------------------------------
def test_ncovr_parity_all(SB, P, ncovr, ours):
    """which='all' from pooled OLS: spreg refits RE and the ML pooled SEM."""
    ref = SB.BSK_tests(_spreg_model(P, ncovr, "PooledOLS"), ncovr["w"], "all")
    res = BSK_tests(ours["PooledOLS"], ncovr["graph"], "all", spreg_compat=True)
    # LMC_RE follows two ML fits; the rest is closed form
    _assert_table(res, ref, stat_rtol=[RTOL] * 4 + [ITER_RTOL])
    assert (res["Statistic"] > 0).all()  # LMJ: no PR 220 sign case here
    # the same tests on spreg's fitted models are closed form throughout
    spreg_sem = _spreg_model(P, ncovr, "ML_ErrorPooled")
    ref = SB.BSK_tests(spreg_sem, ncovr["w"], "LMC_RE")
    res = BSK_tests(spreg_sem, ncovr["graph"], "LMC_RE", spreg_compat=True)
    _assert_table(res, ref)


@pytest.mark.parametrize("test", TESTS)
@pytest.mark.parametrize("model", ["PooledOLS", "PanelRE", "ML_ErrorPooled"])
def test_ncovr_parity_single(SB, P, ncovr, ours, model, test):
    """Each test alone on each model, outside the PR 220 cases."""
    marginal = test in ("LM1", "LM2", "LMJ")
    if (marginal and model != "PooledOLS") or test == "LM2":
        pytest.skip("spreg PR 220 case (see test_pr220_*)")
    spreg_reg = _spreg_model(P, ncovr, model)
    ref = SB.BSK_tests(spreg_reg, ncovr["w"], test)
    # closed form on spreg's own fit, except LMC_RE from pooled OLS or RE:
    # both sides refit the pooled SEM by ML
    res = BSK_tests(spreg_reg, ncovr["graph"], test, spreg_compat=True)
    refit = test == "LMC_RE" and model != "ML_ErrorPooled"
    _assert_table(res, ref, stat_rtol=ITER_RTOL if refit else RTOL)
    # and on ours: LMC_RE goes through our ML fit
    res = BSK_tests(ours[model], ncovr["graph"], [test], spreg_compat=True)
    _assert_table(res, ref, stat_rtol=ITER_RTOL if test == "LMC_RE" else RTOL)


def test_lmc_re_refit_exact_above_3000():
    """#121: the LMC_RE refit uses LU up to N = 5000, as ML_ErrorPooled.

    All 3,085 NCOVR counties; it used the Chebyshev log-det above N = 3000
    (relative difference 1.1e-4).
    """
    try:
        path = libpysal.examples.get_path("NAT.shp")
    except Exception:
        pytest.skip("NCOVR example not available")
    db = gpd.read_file(path)
    g = _quiet(lambda: Graph.build_contiguity(db, rook=False).transform("r"))
    y, x = db[["HR80", "HR90"]], db[["RD80", "RD90", "PS80", "PS90"]]
    res = BSK_tests(PooledOLS(y, x, g, spat_diag=False), g, "LMC_RE")
    ref = ML_ErrorPooled(y, x, g).bsk
    np.testing.assert_allclose(res["Statistic"], ref["Statistic"], rtol=1e-8)


def test_ncovr_spreg_values(ncovr, ours):
    """spreg main's values on NCOVR east (spreg 1.9.2), without spreg."""
    res = BSK_tests(ours["PooledOLS"], ncovr["graph"])
    ref = [
        13.526806752830034,
        19.99088999173097,
        582.6101835898976,
        11.835536242694499,
        7.778590354884075,
    ]
    np.testing.assert_allclose(res["Statistic"][:4], ref[:4], rtol=RTOL)
    np.testing.assert_allclose(res["Statistic"][4], ref[4], rtol=ITER_RTOL)


def test_default_pvalues(ncovr, ours):
    """Default p-values are survival functions (spreg's 1 - cdf underflows)."""
    res = BSK_tests(ours["PooledOLS"], ncovr["graph"])
    z = res["Statistic"].to_numpy()
    expect = stats.norm.sf(z)
    expect[2] = 0.5 * stats.chi2.sf(z[2], 1) + 0.25 * stats.chi2.sf(z[2], 2)
    np.testing.assert_allclose(res["p-value"], expect, rtol=1e-12)
    assert (res["p-value"] > 0).all()


# ---------------------------------------------------------------------------
# spreg PR 220 cases
# ---------------------------------------------------------------------------
def test_pr220_marginal_from_other_models(ncovr, ours):
    """LM1, LM2, LMJ refit pooled OLS for any model (spreg: TypeError)."""
    which = ["LM1", "LM2", "LMJ"]
    ref = BSK_tests(ours["PooledOLS"], ncovr["graph"], which)
    for name in ("PanelRE", "ML_ErrorPooled"):
        res = BSK_tests(ours[name], ncovr["graph"], which)
        _assert_table(res, ref, rtol=1e-12)


def test_pr220_lm2_alone(ncovr, ours):
    """which='LM2' alone (spreg: UnboundLocalError)."""
    full = BSK_tests(ours["PooledOLS"], ncovr["graph"])
    res = BSK_tests(ours["PooledOLS"], ncovr["graph"], "LM2")
    _assert_table(res, full.iloc[[1]].reset_index(drop=True), rtol=1e-14)


def _null_panels(w, seeds=range(8), T=4):
    """Pooled panels without effects: LM1 and LM2 take both signs."""
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(w.n * T, 2))
        y = x @ [[1.0], [-1.0]] + rng.normal(size=(w.n * T, 1))
        yield seed, y, x


def test_pr220_joint_pvalue(SB, P):
    """LMJ p-value: the eq. 2.20 mixture for every sign case; spreg_compat
    reproduces spreg main (spreg PR 220's test data)."""
    w = libpysal.weights.lat2W(5, 5)
    w.transform = "r"
    signs = set()
    for _, y, x in _null_panels(w):
        ref_reg = P.PooledOLS(y, x, w, spat_diag=False)
        reg = PooledOLS(y, x, w, spat_diag=False)
        res = BSK_tests(reg, w, ["LM1", "LM2", "LMJ"])
        lm1, lm2, lmj = res["Statistic"]
        signs.add((lm1 > 0, lm2 > 0))
        expect = 1.0
        if lmj > 0:
            expect = 0.5 * stats.chi2.sf(lmj, 1) + 0.25 * stats.chi2.sf(lmj, 2)
        np.testing.assert_allclose(res["p-value"][2], expect, rtol=1e-12)
        ref = SB.BSK_tests(ref_reg, w, ["LM1", "LM2", "LMJ"])
        np.testing.assert_allclose(res["Statistic"], ref["Statistic"], rtol=RTOL)
        compat = BSK_tests(reg, w, ["LM1", "LM2", "LMJ"], spreg_compat=True)
        if (lm1 > 0) != (lm2 > 0) and ref["p-value"][2] == pytest.approx(expect):
            pytest.skip("spreg includes PR 220: re-baseline spreg_compat (LMJ)")
        np.testing.assert_allclose(
            compat["p-value"], ref["p-value"], rtol=RTOL, atol=P_ATOL
        )
    assert {(True, False), (False, True)} & signs


def test_joint_both_negative():
    assert TD._bsk_joint(-1.0, -2.0, False) == (0.0, 1.0)
    assert TD._bsk_joint(-1.0, -2.0, True) == (0.0, 1.0)
    lmj, p = TD._bsk_joint(2.0, -0.5, False)
    assert lmj == 4.0 and p == pytest.approx(0.057, abs=5e-4)  # PR 220 example
    assert TD._bsk_joint(2.0, -0.5, True)[1] == pytest.approx(0.023, abs=5e-4)


# ---------------------------------------------------------------------------
# LMC_RE without the dense inverse
# ---------------------------------------------------------------------------
def _dense_terms(W, lam):
    """spreg's h, d, e, g, c with dense W and inv(B'B)."""
    B = np.eye(W.shape[0]) - lam * W
    BB = B.T @ B
    WB = W.T @ B + B.T @ W
    C = WB @ np.linalg.inv(BB)
    return {
        "h": np.trace(BB),
        "d": np.trace(WB),
        "e": np.trace(BB @ BB),
        "g": np.trace(C),
        "c": np.trace(C @ C),
    }


def test_lmc_re_identities_ncovr(ncovr, ours):
    """Trace identities against the dense formulas on NCOVR, rtol 1e-10."""
    lam = ours["ML_ErrorPooled"].lam
    op = as_operator(ncovr["graph"])
    ref = _dense_terms(op.to_scipy().toarray(), lam)
    res = TD.lmc_re_terms(op, lam)
    for key, val in ref.items():
        np.testing.assert_allclose(res[key], val, rtol=1e-10, err_msg=key)


@pytest.mark.parametrize("lam", [-0.6, 0.3, 0.9])
def test_lmc_re_identities_binary(lam):
    """Non-symmetric, non-row-standardized weights (W'W != WW')."""
    rng = np.random.default_rng(1)
    W = sp.random_array((60, 60), density=0.08, random_state=rng, format="csr")
    W.setdiag(0)
    W.eliminate_zeros()
    W = sp.csr_array(W / 3.0)  # spectral radius < 1/|lam|
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The weights are not row-standardized")
        op = as_operator(W)
    ref = _dense_terms(W.toarray(), lam)
    res = TD.lmc_re_terms(op, lam)
    for key, val in ref.items():
        np.testing.assert_allclose(res[key], val, rtol=1e-10, err_msg=key)


def _dense_lmc_re(u, lam, W, T):
    """spreg's LMC_RE (its vector approach) with dense matrices."""
    N = W.shape[0]
    t = _dense_terms(W, lam)
    h, d, e, g, c = (t[k] for k in "hdegc")
    B = np.eye(N) - lam * W
    BB = B.T @ B
    umat = u.reshape(T, N)
    v = umat @ B.T
    sig2 = (v * v).sum() / (N * T)
    ubar = umat.mean(0)
    dmu = -(T / (2 * sig2)) * h + T**2 * ubar @ BB @ BB @ ubar / (2 * sig2**2)
    num = dmu * sig2**2 * np.sqrt((2 / T) * (N * c - g**2))
    den = T * N * e * c - N * d**2 - T * g**2 * e + 2 * g * h * d - h**2 * c
    return num / (sig2 * np.sqrt(den))


def test_lmc_re_dense_reference():
    """Row-standardized raster (non-symmetric W) against the dense formula."""
    side, T = 8, 4
    w = RasterWeights(np.ones((side, side), bool), "queen")
    rng = np.random.default_rng(5)
    x = rng.normal(size=(w.n * T, 2))
    mu = np.tile(rng.normal(size=(w.n, 1)), (T, 1))
    y = 1 + x @ [[1.0], [-1.0]] + 0.5 * mu + rng.normal(size=(w.n * T, 1))
    m = ML_ErrorPooled(y, x, w)
    W = w.to_scipy().toarray()
    expect = _dense_lmc_re(m.u.ravel(), m.lam, W, T)
    np.testing.assert_allclose(m.bsk["Statistic"][0], expect, rtol=1e-10)


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
def _exact_solve(solve):
    """``np.linalg.solve`` raising on a rank-deficient matrix, as exact
    arithmetic would."""

    def exact(a, b):
        if np.linalg.matrix_rank(a) < np.shape(a)[-1]:
            raise np.linalg.LinAlgError("Singular matrix")
        return solve(a, b)

    return exact


@pytest.mark.parametrize(
    ("model", "kw", "skip"),
    [
        ("PooledOLS", {}, ()),
        ("PooledOLS", dict(BSK_list=TESTS, time_effects=True), ()),
        ("PanelRE", {}, ()),
        ("PanelRE", dict(slx_lags=1), ()),
        ("ML_ErrorPooled", {}, ("w",)),
    ],
)
def test_facade_parity(monkeypatch, P, ncovr, model, kw, skip):
    """spreg's defaults run the tests; same summary and bsk table."""
    tol = {"x": (1e-12, 1e-14)} if kw.get("slx_lags") else {}
    if kw.get("time_effects"):
        # spreg's LMC_spatial refit drops time_effects but keeps the dummies:
        # its between X'X is singular (cond 1.9e17) and np.linalg.solve returns
        # a rounding-dependent answer (6.6e-7 off in CI's minimal environment).
        # Compare with spreg in exact arithmetic: solve raises, pinv fallback.
        monkeypatch.setattr(np.linalg, "solve", _exact_solve(np.linalg.solve))
    ref, res = assert_spreg_parity(
        getattr(P, model),
        getattr(torchspreg, model),
        (ncovr["y"], ncovr["x"], ncovr["w"]),
        kw,
        our_args=(ncovr["y"], ncovr["x"], ncovr["graph"]),
        our_kwargs={"spreg_compat": True} if model == "PooledOLS" else None,
        tol=tol,
        skip=("bsk", *skip),
    )
    rtols = [ITER_RTOL if t == "LM Conditional RE" else RTOL for t in ref.bsk["Test"]]
    _assert_table(res.bsk, ref.bsk, stat_rtol=rtols)


def test_two_way_lmc_spatial_stable(monkeypatch, ncovr):
    """The singular between regression of the two-way RE refit takes the
    pseudo-inverse: 1-ulp noise in X'X moved LMC_spatial up to 4e-3 with solve.
    """
    import torchspreg.diagnostics as D  # noqa: N812

    reg = PooledOLS(ncovr["y"], ncovr["x"], ncovr["graph"], time_effects=True)
    ref = BSK_tests(reg, ncovr["graph"], "LMC_spatial")["Statistic"][0]
    gram, rng = D.gram, np.random.default_rng(1)

    def noisy(*a, **k):
        g = np.asarray(gram(*a, **k))
        e = np.finfo(float).eps * rng.standard_normal(g.shape)
        return g * (1 + (e + e.T) / 2)

    monkeypatch.setattr(D, "gram", noisy)
    for _ in range(20):
        res = BSK_tests(reg, ncovr["graph"], "LMC_spatial")["Statistic"][0]
        np.testing.assert_allclose(res, ref, rtol=1e-12)


def test_facade_off_and_compat(ncovr, ours):
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    for m in ours.values():
        assert not hasattr(m, "bsk") and "LM Co" not in m.summary
    m = ML_ErrorPooled(*args)
    assert "DIAGNOSTIC TESTS" in m.summary and "LM Conditional RE" in m.summary
    np.testing.assert_allclose(
        m.bsk["Statistic"],
        BSK_tests(ours["ML_ErrorPooled"], ncovr["graph"], "LMC_RE")["Statistic"],
        rtol=1e-12,
    )
    re = PanelRE(*args)
    assert re.summary.count("DIAGNOSTIC TESTS") == 1
    assert "Hausman" in re.summary and "LM Conditional Spatial" in re.summary
    po = PooledOLS(*args)
    assert "SPATIAL DIAGNOSTIC TESTS" in po.summary
    assert list(po.bsk["Test"]) == [TD.BSK_TESTS[t][0] for t in ("LM1", "LM2", "LMJ")]
    # a string BSK_list, as spreg's which: "all" or one test
    assert len(PooledOLS(*args, BSK_list="all").bsk) == 5
    assert list(PooledOLS(*args, BSK_list="LM1").bsk["Test"]) == [
        TD.BSK_TESTS["LM1"][0]
    ]


def test_summary_rows(ncovr, ours):
    """spreg's row format for the summary."""
    bsk = BSK_tests(ours["PooledOLS"], ncovr["graph"], ["LM1", "LMJ"])
    s, p = bsk["Statistic"], bsk["p-value"]
    assert TD._bsk_text(bsk) == (
        f"{'LM Marginal RE (LM1)':30s}   1   {s[0]:12.4f}       {p[0]:8.5f}\n"
        f"{'LM Joint (LMJ)':30s}   2   {s[1]:12.4f}       {p[1]:8.5f}\n"
    )


# ---------------------------------------------------------------------------
# inputs, devices, errors
# ---------------------------------------------------------------------------
def test_input_forms(ncovr, ours):
    """Every weights form and long input give the same table."""
    g, reg = ncovr["graph"], ours["PooledOLS"]
    ref = BSK_tests(reg, g)
    W = sp.csr_array(g.sparse)
    for w in (ncovr["w"], W, SparseWeights(W), PanelOperator(W, 3)):
        _assert_table(BSK_tests(reg, w), ref, rtol=1e-10)
    long = PooledOLS(reg.y, reg.x[:, 1:], g, spat_diag=False)
    _assert_table(BSK_tests(long, g), ref, rtol=1e-10)


def test_never_densifies(monkeypatch, quiet_precision):
    """No to_scipy, no N x N object above the dense-trace size (N > 5000)."""

    def boom(*a, **k):
        raise AssertionError("densified")

    monkeypatch.setattr(RasterWeights, "to_scipy", boom)
    monkeypatch.setattr(PanelOperator, "to_scipy", boom)
    side, T = 75, 3
    w = RasterWeights(np.ones((side, side), bool), "queen")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(w.n * T, 2))
    mu = np.tile(rng.normal(size=(w.n, 1)), (T, 1))
    y = x.sum(1, keepdims=True) + mu + rng.normal(size=(w.n * T, 1))
    reg = PooledOLS(y, x, w)
    res = BSK_tests(reg, w, "all")
    assert np.isfinite(res["Statistic"]).all()
    assert res["Statistic"][0] > 10 and res["Statistic"][4] > 10  # unit effects
    assert ML_ErrorPooled(y, x, w, method="cheb").bsk["Statistic"][0] > 10


@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_float32_devices(ncovr, ours, device, quiet_precision):
    """float32 on each device; closed-form tests within 1e-3 of float64."""
    ref = BSK_tests(ours["PooledOLS"], ncovr["graph"], TESTS[:4])
    res = BSK_tests(
        ours["PooledOLS"],
        ncovr["graph"],
        TESTS[:4],
        device=device,
        dtype=torch.float32,
    )
    np.testing.assert_allclose(res["Statistic"], ref["Statistic"], rtol=1e-3)
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    m = ML_ErrorPooled(*args, device=device, dtype=torch.float32)
    sem = BSK_tests(ours["ML_ErrorPooled"], ncovr["graph"], "LMC_RE")
    np.testing.assert_allclose(m.bsk["Statistic"], sem["Statistic"], rtol=1e-3)


def test_errors(ncovr, ours):
    g, reg = ncovr["graph"], ours["PooledOLS"]
    with pytest.raises(ValueError, match="unknown BSK tests"):
        BSK_tests(reg, g, ["LM1", "LMH"])
    ones = np.ones(g.n)
    path = sp.diags_array([ones, ones], offsets=[-1, 1], format="csr")
    with pytest.raises(ValueError, match="not a multiple"):
        BSK_tests(reg, path, "LM1")  # N + 1 units
    # GM_BSK is ignored when the model is already the spatial error model
    BSK_tests(ours["ML_ErrorPooled"], g, "LMC_RE", GM_BSK=True)
    one = PooledOLS(reg.y[: g.n], reg.x[: g.n, 1:], g, spat_diag=False)
    with pytest.raises(ValueError, match="two periods"):
        BSK_tests(one, g, "LM1")
    with pytest.raises(ValueError, match="weights matrix"):
        BSK_tests(reg, None)


def test_result_frame(ncovr, ours):
    res = BSK_tests(ours["PooledOLS"], ncovr["graph"], "LMC_spatial")
    assert isinstance(res, pd.DataFrame) and len(res) == 1
    assert isinstance(res["Statistic"][0], float)


# ---------------------------------------------------------------------------
# scale
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_bsk(device, quiet_precision):
    """N = 10^6 raster cells, T = 10 (10^7 rows): size under the null, power
    with unit effects and SAR errors (lambda = 0.3)."""
    side, T = 1000, 10
    N = side * side
    dtype = device_dtype(device)
    w = RasterWeights(np.ones((side, side), bool), "queen", device, dtype)
    P = PanelOperator(RasterWeights(np.ones((side, side), bool), "queen"), T)
    g = torch.Generator().manual_seed(0)
    f64 = dict(generator=g, dtype=torch.float64)
    x = torch.randn(N * T, 2, **f64)
    xb = 1.0 + x @ torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    e = torch.randn(N * T, 1, **f64)
    null = PooledOLS((xb + e).numpy(), x.numpy(), w)  # LM1, LM2, LMJ
    assert null.n == 10**7
    # N(0, 1) under H0: |z| < 5.5 with probability 1 - 4e-8
    assert np.all(np.abs(null.bsk["Statistic"][:2]) < 5.5)
    mu = torch.randn(1, N, 1, **f64).expand(T, N, 1).reshape(N * T, 1)
    y = (xb + 0.5 * mu + resolvent(P, 0.3, e)).numpy()
    res = BSK_tests(PooledOLS(y, x.numpy(), w, spat_diag=False), w, TESTS[:4])
    assert (res["Statistic"] > 20).all() and (res["p-value"] < 1e-12).all()
    sem = ML_ErrorPooled(y, x.numpy(), w, method="cheb")
    assert sem.device.type == device
    # the unit effects bias lambda down (0.25 seen); LMC_RE detects them
    assert 0.2 < sem.lam < 0.3 and sem.bsk["Statistic"][0] > 20
