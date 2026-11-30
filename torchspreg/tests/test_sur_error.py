"""Spatial error SUR by GM and ML (issue #40): parity with spreg.sur_error."""

import copy
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import spreg.sur_error as ref_se
import torch
from _parity import (
    CLOSED_RTOL,
    ITER,
    ITER_PARAM,
    ITER_RTOL,
    ITER_VEC,
    assert_p_close,
    assert_summary_close,
)
from _parity import assert_close as _assert_close
from _utils import ACCEL, device_dtype, ncovr_path
from libpysal.graph import Graph

import torchspreg
from torchspreg import RasterWeights, SparseWeights, resolvent
from torchspreg.logdet import make_logdet
from torchspreg.sur_error import (
    BaseSURerrorGM,
    BaseSURerrorML,
    SURerrorGM,
    SURerrorML,
    _ml_traces,
    _moments_gm,
    surerrvm,
)

Y2 = ["HR80", "HR90"]
X2 = [["PS80", "UE80"], ["PS90", "UE90"]]
Y3 = ["HR60", "HR70", "HR80"]
X3 = [["PS60", "UE60"], ["PS70", "UE70"], ["PS80", "UE80"]]

#: GM (moment solver) and ML (L-BFGS-B) fits are iterative: _parity.ITER for
#: every attribute (assert_parity's default), lambdas absolute, residuals
#: per observation (bigE: 3.3e-6 absolute on 18 of 6170 entries, max 70, in
#: CI: atol 1e-7 x max)
GM_TOL = {"lamsur": ITER_PARAM, "bigE": (ITER_RTOL, 1e-7)}
#: lamtest = (lambda_1 - lambda_2)^2 / v amplifies the lambdas' stopping
#: noise: spreg against itself on randomly reordered NCOVR rows moves lambda
#: by up to 1.2e-7 and lamtest by up to 4.9e-6 relative (7 orders);
#: torchspreg is 7.6e-8 and 3.7e-6 from spreg. Covariances: an entry near 0
#: carries the matrix's error (varb[4, 5] = 1.3e-4 of a 0.16 matrix: 1.2e-5
#: relative in CI), so atol is relative to max |entry| (ITER_VEC).
ML_TOL = {
    **GM_TOL,
    "lamols": ITER_PARAM,
    "lamtest": (5 * ITER_RTOL, 1e-10),
    "varb": ITER_VEC,
    "vm": ITER_VEC,
}


def _quiet(f):
    with warnings.catch_warnings():  # islands, disconnected components
        warnings.simplefilter("ignore")
        return f()


@cache
def _ncovr():
    path = ncovr_path()
    df = gpd.read_file(path)
    g = _quiet(lambda: Graph.build_contiguity(df, rook=False).transform("r"))
    return df, g, _quiet(g.to_W)


def _dense(a):
    if isinstance(a, dict):
        return {k: _dense(v) for k, v in a.items()}
    return a.toarray() if sp.issparse(a) else a


def assert_parity(ref, ours, tol=None, skip=(), default=ITER):
    """Every public attribute of the spreg result (and only device, dtype more)."""
    tol = tol or {}
    names = {k for k in vars(ref) if not k.startswith("_")}
    mine = {k for k in vars(ours) if not k.startswith("_")}
    assert names <= mine, names - mine
    assert mine - names == {"device", "dtype"}
    for attr in sorted(names - set(skip) - {"summary"}):
        a, b = getattr(ref, attr), getattr(ours, attr)
        if isinstance(a, dict) or sp.issparse(a):
            assert type(a) is type(b) or sp.issparse(a), attr
            a, b = _dense(a), _dense(b)
        rtol, atol = tol.get(attr, default)
        if attr == "sur_inf":  # per equation: se, z, p (p as |z|)
            for r in a:
                _assert_close(a[r][:, :2], b[r][:, :2], rtol, atol, f"{attr}[{r}]")
                assert_p_close(b[r][:, 2], a[r][:, 2], rtol, where=f"{attr}[{r}]")
        else:
            _assert_tests_close(a, b, rtol, atol, attr)
    if "summary" not in skip:
        assert_summary_close(ref.summary, ours.summary)


def _assert_tests_close(a, b, rtol, atol, where):
    """As _parity.assert_close, with (statistic, df, p) tests' p as chi2(df)."""
    if isinstance(a, dict):  # e.g. chow_regimes: equation -> tests
        assert isinstance(b, dict) and a.keys() == b.keys(), (where, b)
        for key in a:
            _assert_tests_close(a[key], b[key], rtol, atol, f"{where}[{key!r}]")
    elif isinstance(a, tuple | list) and isinstance(b, tuple | list):
        assert type(a) is type(b) and len(a) == len(b), (where, b)
        numeric = all(isinstance(v, int | float | np.number) for v in (*a, *b))
        if len(a) == 3 and numeric:
            _assert_close(a[0], b[0], rtol, atol, f"{where}[0]")
            assert a[1] == b[1] and type(a[2]) is type(b[2]), (where, a, b)
            assert_p_close(b[2], a[2], rtol, df=a[1], where=f"{where}[2]")
            return
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            _assert_tests_close(u, v, rtol, atol, f"{where}[{i}]")
    else:
        _assert_close(a, b, rtol, atol, where)


def _pair(ref_cls, our_cls, args, our_kw=None, **kw):
    """Fit both; spreg mutates the equation lists and dictionaries."""
    ref = _quiet(lambda: ref_cls(*copy.deepcopy(args), **kw))
    ours = our_cls(*copy.deepcopy(args), **kw, **(our_kw or {}))
    return ref, ours


# ---------------------------------------------------------------------------
# NCOVR: the issue's acceptance cases


@pytest.mark.parametrize("spec", ["2eq", "3eq"])
def test_gm_ncovr(spec):
    df, g, w = _ncovr()
    ys, xs = (Y2, X2) if spec == "2eq" else (Y3, X3)
    ref, ours = _pair(
        spreg.SURerrorGM,
        SURerrorGM,
        (ys, xs, w),
        df=df,
        spat_diag=True,
        vm=True,
        name_ds="NAT",
        name_w="queen",
    )
    assert_parity(ref, ours, GM_TOL)
    # the weights as a Graph give the same fit
    again = SURerrorGM(ys, xs, g, df=df, name_ds="NAT", name_w="queen")
    np.testing.assert_allclose(again.lamsur, ours.lamsur, rtol=0, atol=1e-12)


def test_ml_ncovr():
    df, g, w = _ncovr()
    ref, ours = _pair(
        spreg.SURerrorML,
        SURerrorML,
        (Y2, X2, w),
        df=df,
        spat_diag=True,
        vm=True,
        name_ds="NAT",
        name_w="queen",
    )
    assert_parity(ref, ours, ML_TOL)
    np.testing.assert_allclose(
        ours.lamsur.ravel(), [0.5436198, 0.5044546], rtol=0, atol=ITER_PARAM[1]
    )
    assert ours.lamtest[0] == pytest.approx(1.869, abs=1e-3)
    assert ours.likrlambda[0] == pytest.approx(1014.032, abs=1e-3)


def test_ml_ncovr_3eq():
    """Three equations without vm (spreg's surerrvm would need 6 dense
    inverses); the 3-equation covariance is checked in test_surerrvm_3eq."""
    df, g, w = _ncovr()
    ref, ours = _pair(spreg.SURerrorML, SURerrorML, (Y3, X3, w), df=df, spat_diag=True)
    assert_parity(ref, ours, ML_TOL)


@pytest.mark.parametrize(
    "nonspat_diag,spat_diag,vm",
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_ml_ncovr_options(nonspat_diag, spat_diag, vm):
    """spreg's attributes and report for each combination of the switches."""
    df, g, w = _ncovr()
    ref, ours = _pair(
        spreg.SURerrorML,
        SURerrorML,
        (Y2, X2, w),
        df=df,
        nonspat_diag=nonspat_diag,
        spat_diag=spat_diag,
        vm=vm,
    )
    assert_parity(ref, ours, ML_TOL)


def test_gm_regimes_ncovr():
    df, g, w = _ncovr()
    ref, ours = _pair(
        spreg.SURerrorGM,
        SURerrorGM,
        (Y2, X2, w),
        {"spreg_compat": True},
        df=df,
        regimes=df["SOUTH"].tolist(),
        name_regimes="SOUTH",
    )
    assert isinstance(ours.bigX[0], sp.csr_array)
    assert_parity(ref, ours, GM_TOL)


def test_ml_regimes_ncovr():
    """spreg's start values with regimes are 0.99999995 (its per-equation
    search returns inf); spreg_compat=True follows them, the default fits each
    equation and reaches the same estimates.

    Over the 20 s budget (35 s on CI, #144): spreg's SURerrorML is the
    reference and has no cheaper log-determinant; the quirk needs NCOVR.
    """
    df, g, w = _ncovr()
    kw = dict(df=df, regimes=df["SOUTH"].tolist(), spat_diag=True)
    ref, ours = _pair(
        spreg.SURerrorML, SURerrorML, (Y2, X2, w), {"spreg_compat": True}, **kw
    )
    assert ref.errllik == -np.inf and ours.errllik == -np.inf
    assert_parity(ref, ours, ML_TOL, skip=("errllik", "lrtest", "clikerr"))
    assert ours.lrtest[0] == np.inf
    fixed = SURerrorML(copy.deepcopy(Y2), copy.deepcopy(X2), g, **kw)
    assert np.isfinite(fixed.errllik) and np.isfinite(fixed.lrtest[0])
    assert np.all(np.abs(fixed.lamols) < 0.9)
    np.testing.assert_allclose(fixed.lamsur, ref.lamsur, rtol=0, atol=ITER_PARAM[1])


# ---------------------------------------------------------------------------
# log-determinant methods, traces, covariance


def test_ml_methods_ncovr():
    """``ord`` (exact gradient) meets the joint optimum; ``cheb`` is close."""
    df, g, w = _ncovr()
    ref = _quiet(lambda: spreg.SURerrorML(list(Y2), copy.deepcopy(X2), w, df=df))
    ords = SURerrorML(Y2, X2, g, df=df, method="ord")
    # spreg stops ~2e-7 short of the joint optimum
    np.testing.assert_allclose(ords.lamsur, ref.lamsur, rtol=0, atol=ITER_PARAM[1])
    for r in range(2):
        np.testing.assert_allclose(ords.bSUR[r], ref.bSUR[r], rtol=ITER_RTOL)
    cheb = SURerrorML(Y2, X2, g, df=df, method="cheb")
    np.testing.assert_allclose(cheb.lamsur, ref.lamsur, rtol=0, atol=2e-3)


def test_surerrvm_matches_spreg():
    df, _, w = _ncovr()
    lam = np.array([[0.54], [0.5]])
    sig = np.array([[30.0, 9.0], [9.0, 28.0]])
    ref = ref_se.surerrvm(w.n, 2, w, lam, sig)
    np.testing.assert_allclose(surerrvm(w.n, 2, w, lam, sig), ref, rtol=CLOSED_RTOL)


def test_surerrvm_3eq():
    """vech(Sigma) blocks with three equations, on a small lattice."""
    w = libpysal.weights.lat2W(12, 12)
    w.transform = "r"
    lam = np.array([[0.5], [0.2], [-0.3]])
    sig = np.array([[2.0, 0.6, 0.3], [0.6, 1.5, 0.4], [0.3, 0.4, 1.0]])
    ref = ref_se.surerrvm(w.n, 3, w, lam, sig)
    np.testing.assert_allclose(surerrvm(w.n, 3, w, lam, sig), ref, rtol=CLOSED_RTOL)


def test_traces_stochastic():
    """Shared-probe traces: exact with identity probes, close with Rademacher."""
    df, g, w = _ncovr()
    op = SparseWeights(w.sparse)
    lam = [0.54, 0.3, -0.2]
    dense = _ml_traces(op, lam, how="dense")
    exact = _ml_traces(op, lam, how="stochastic", probes="exact", probe_batch=512)
    for d, e in zip(dense[:3], exact[:3], strict=True):
        np.testing.assert_allclose(e, d, rtol=CLOSED_RTOL)
    approx = _ml_traces(op, lam, how="stochastic", probes=64)
    np.testing.assert_allclose(approx[0], dense[0], rtol=0.1)
    np.testing.assert_allclose(approx[2], dense[2], rtol=0.05)
    cheb = make_logdet(op, "cheb")
    est = _ml_traces(op, lam, logdet=cheb, how="stochastic", probes=64)
    np.testing.assert_allclose(est[0], dense[0], rtol=0.02)
    np.testing.assert_allclose(est[1], dense[1], rtol=0.05)
    assert exact[3] == "stochastic" and dense[3] == "dense"
    with pytest.raises(ValueError, match="how must be"):
        _ml_traces(op, lam, how="nope")


def test_moments_match_spreg():
    df, g, w = _ncovr()
    rng = np.random.default_rng(1)
    u = rng.normal(size=(w.n, 3))
    ref = ref_se._momentsGM_sur_Error(w.sparse, u)
    ours = _moments_gm(SparseWeights(w.sparse), torch.from_numpy(u))
    for r in range(3):
        np.testing.assert_allclose(ours[r][0], ref[r][0], rtol=1e-12)
        np.testing.assert_allclose(ours[r][1], ref[r][1], rtol=1e-12)


# ---------------------------------------------------------------------------
# simulated systems, devices


def _simulate(op, n_eq, lam, seed=0, k=2):
    """Spatial error SUR data: correlated errors filtered by (I - lam_r W)^-1."""
    n = op.n
    rng = np.random.default_rng(seed)
    cov = 0.5 * np.ones((n_eq, n_eq)) + 0.5 * np.eye(n_eq)
    eps = rng.normal(size=(n, n_eq)) @ np.linalg.cholesky(cov).T
    bigX, bigy = {}, {}
    beta = np.arange(1, k + 2, dtype=float).reshape(-1, 1)
    for r in range(n_eq):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, k))])
        e = torch.from_numpy(np.ascontiguousarray(eps[:, [r]]))
        u = resolvent(op, lam[r], e.to(op.device, op.dtype)).cpu().double().numpy()
        bigX[r], bigy[r] = X, X @ beta + u
    return bigy, bigX, beta


def test_base_classes_and_dict_input():
    op = RasterWeights(np.ones((25, 25), bool))
    bigy, bigX, beta = _simulate(op, 2, [0.5, 0.2])
    gm = BaseSURerrorGM(bigy, bigX, op)
    ml = BaseSURerrorML(bigy, bigX, op)
    for reg in (gm, ml):
        assert reg.lamsur.shape == (2, 1) and reg.bigE.shape == (625, 2)
        np.testing.assert_allclose(reg.lamsur.ravel(), [0.5, 0.2], atol=0.12)
        np.testing.assert_allclose(reg.bSUR[0], beta, atol=0.2)
    assert ml.cliksurerr >= ml.clikerr
    names = SURerrorGM(bigy, bigX, op)
    assert names.name_bigy == {0: "dep_var_0", 1: "dep_var_1"}
    assert names.name_bigX[1] == ["Constant_2", "var_1_2", "var_2_2"]
    assert names.name_w == "unknown" and "lambda_2" in names.summary


@pytest.mark.parametrize("device", ACCEL)
def test_device_matches_cpu(device, quiet_precision):
    df, g, _ = _ncovr()
    dtype = device_dtype(device)
    cpu = SURerrorML(Y2, X2, g, df=df, vm=True, spat_diag=True)
    acc = SURerrorML(
        Y2, X2, g, df=df, vm=True, spat_diag=True, device=device, dtype=dtype
    )
    assert acc.device.type == device
    # float32 lags and residuals: lambda within 1e-4, a fraction of its s.e.
    np.testing.assert_allclose(acc.lamsur, cpu.lamsur, rtol=0, atol=1e-4)
    for r in range(2):
        np.testing.assert_allclose(acc.bSUR[r], cpu.bSUR[r], rtol=1e-3)
    gm_cpu = SURerrorGM(Y2, X2, g, df=df)
    gm_acc = SURerrorGM(Y2, X2, g, df=df, device=device, dtype=dtype)
    np.testing.assert_allclose(gm_acc.lamsur, gm_cpu.lamsur, rtol=0, atol=1e-4)


# ---------------------------------------------------------------------------
# input handling


def test_input_errors():
    df, g, _ = _ncovr()
    with pytest.raises(ValueError, match="df argument is required"):
        SURerrorGM(Y2, X2, g)
    with pytest.raises(ValueError, match="same number of elements"):
        SURerrorML(Y2, X2[:1], g, df=df)
    with pytest.raises(ValueError, match="all lists or all dictionaries"):
        SURerrorGM(Y2, {0: None}, g, df=df)
    with pytest.raises(ValueError, match="observations but the data have"):
        SURerrorGM(Y2, X2, RasterWeights(np.ones((3, 3), bool)), df=df)
    assert torchspreg.SURerrorML is SURerrorML
