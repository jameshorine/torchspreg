"""Spatial lag SUR by IV (issue #43): parity with spreg.SURlagIV and sur_joinrho."""

import copy
import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import spreg
import spreg.summary_output
import torch
from _parity import assert_close as _assert_close
from _parity import assert_summary_close
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph
from scipy import stats

from torchspreg import RasterWeights, SparseWeights, SURlagIV
from torchspreg.diagnostics_sur import sur_joinrho

#: 3SLS is closed form: every attribute agrees with spreg to rounding
RTOL = 1e-8

Y2 = ["HR80", "HR90"]
X2 = [["PS80", "UE80"], ["PS90", "UE90"]]
Y3 = ["HR60", "HR70", "HR80"]
X3 = [["PS60", "UE60"], ["PS70", "UE70"], ["PS80", "UE80"]]
YEND2 = [["RD80"], ["RD90"]]
Q2 = [["FP79"], ["FP89"]]


def _quiet(f):
    with warnings.catch_warnings():  # islands, disconnected components
        warnings.simplefilter("ignore")
        return f()


@cache
def _ncovr():
    try:
        path = libpysal.examples.get_path("NAT.shp")
    except Exception:  # pragma: no cover - downloaded on demand by libpysal
        path = None
    if path is None:
        pytest.skip("NCOVR example not installed")
    df = gpd.read_file(path)
    g = _quiet(lambda: Graph.build_contiguity(df, rook=False).transform("r"))
    return df, g, _quiet(g.to_W)


@cache
def _columbus():
    df = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    g = Graph.build_contiguity(df, rook=False).transform("r")
    return df, g, g.to_W()


def assert_close(a, b, where="", rtol=RTOL):
    """:func:`_parity.assert_close` that also compares sparse matrices and text."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            assert_close(a[k], b[k], f"{where}[{k!r}]", rtol)
    elif isinstance(a, list | tuple):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            assert_close(u, v, f"{where}[{i}]", rtol)
    elif sp.issparse(a):
        assert sp.issparse(b), where
        assert_close(a.toarray(), b.toarray(), where, rtol)
    elif isinstance(a, str) and "\n" in a:
        assert_summary_close(a, b)
    else:
        _assert_close(a, b, rtol, 1e-10, where)


def assert_parity(ref, ours, rtol=RTOL, skip=(), extra=()):
    """Every public attribute of the spreg result, and nothing else but device."""
    names = {k for k in vars(ref) if not k.startswith("_")}
    mine = {k for k in vars(ours) if not k.startswith("_")}
    assert names <= mine, names - mine
    assert mine - names == {"device", "dtype", *extra}
    for attr in sorted(names - {"w", *skip}):
        assert_close(getattr(ref, attr), getattr(ours, attr), attr, rtol)


def _pair(args, *, compat=True, **kw):
    """Fit both (spreg mutates its inputs: each gets a copy); spreg on the W,
    torchspreg on the Graph."""
    df, g, w = _ncovr()
    ref = spreg.SURlagIV(*copy.deepcopy(args), w=w, df=df, **kw)
    ours = SURlagIV(*copy.deepcopy(args), w=g, df=df, spreg_compat=compat, **kw)
    return ref, ours


def _diff(a: str, b: str) -> list:
    return [v for u, v in zip(a.splitlines(), b.splitlines(), strict=True) if u != v]


def _no_instruments(text: str) -> list:
    """The report's words without its (wrapped) lists of instruments."""
    out, inside = [], False
    for ln in text.splitlines():
        inside = ln.startswith("Instrument") or (inside and ln.startswith(" " * 13))
        if not inside:
            out.append(ln.split())
    return out


# ---------------------------------------------------------------------------
# NCOVR: the issue's acceptance cases


@pytest.mark.parametrize("w_lags", [1, 2])
@pytest.mark.parametrize("spec", ["2eq", "3eq"])
def test_ncovr(spec, w_lags):
    ys, xs = (Y2, X2) if spec == "2eq" else (Y3, X3)
    kw = dict(w_lags=w_lags, spat_diag=True, name_ds="NAT", name_w="queen")
    ref, ours = _pair((ys, xs), **kw)
    assert_parity(ref, ours)
    assert ref.summary == ours.summary
    assert ours.joinrho[1] == len(ys)
    # nothing to correct without other endogenous variables or regimes
    fixed = _pair((ys, xs), compat=False, **kw)[1]
    assert_parity(ref, fixed)


def test_ncovr_values():
    """spreg's documented example."""
    df, g, _ = _ncovr()
    reg = SURlagIV(Y2, X2, YEND2, Q2, w=g, df=df, spat_diag=True)
    np.testing.assert_allclose(
        reg.b3SLS[0].ravel(),
        [6.95472387, 1.44044301, -0.00771893, 3.65051153, 0.00362663],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        reg.tsls_inf[1][:, 0],
        [0.44969956, 0.10440241, 0.04150243, 0.19133145, 0.04394024],
        atol=1e-8,
    )
    assert reg.joinrho[0] == pytest.approx(35.7017949568677, rel=1e-8)


@pytest.mark.parametrize(
    "w_lags,lag_q", [(1, True), (2, True), (2, False)], ids=["w1", "w2", "w2-noqlag"]
)
def test_ncovr_endogenous(w_lags, lag_q):
    args = (Y2, X2, YEND2, Q2)
    kw = dict(w_lags=w_lags, lag_q=lag_q, spat_diag=True, name_ds="NAT")
    ref, ours = _pair(args, **kw)
    assert_parity(ref, ours)
    assert ref.summary == ours.summary
    assert ours.bigq[0].shape[1] == 1 + 2 * w_lags + lag_q * w_lags
    # default: the variable names are kept (spreg: end_1_1, inst_1_1)
    fixed = _pair(args, compat=False, **kw)[1]
    assert_parity(ref, fixed, skip=("name_bigq", "name_bigyend", "summary"))
    assert fixed.name_bigyend[0] == ["RD80", "W_HR80"]
    assert fixed.name_bigq[1][0] == "FP89"
    assert fixed.name_bigq[1][-1] == "W" * w_lags + ("_FP89" if lag_q else "_UE90")
    renamed = ref.summary.replace("end_1_1", "RD80").replace("end_1_2", "RD90")
    assert _no_instruments(fixed.summary) == _no_instruments(renamed)
    assert "Instrumented: RD80, W_HR80\nInstruments: FP79, " in fixed.summary


def test_ncovr_regimes_separate():
    """regime_lag_sep: spreg's only working regimes case."""
    df, _, _ = _ncovr()
    regimes = df["SOUTH"].tolist()
    kw = dict(regimes=regimes, regime_lag_sep=True, spat_diag=True)
    kw |= dict(name_regimes="SOUTH")
    ref, compat = _pair((Y2, X2), **kw)
    assert_parity(ref, compat)
    assert ref.summary == compat.summary
    assert isinstance(compat.bigZ[0], sp.csr_array)
    ours = _pair((Y2, X2), compat=False, **kw)[1]
    assert_parity(ref, ours, skip=("chow_regimes", "joinrho", "summary"))
    # joinrho: every regime's rho (spreg: the last regime's only)
    b = np.vstack([ours.b3SLS[0], ours.b3SLS[1]])
    names = ours.name_bigX[0] + ours.name_bigyend[0]
    pos = [names.index(f"{j}_W_HR80") for j in (0, 1)]
    pos += [8 + i for i in pos]
    R = np.eye(16)[pos]
    stat = (b.T @ R.T @ np.linalg.solve(R @ ours.varb @ R.T, R @ b)).item()
    assert ours.joinrho == pytest.approx((stat, 4, stats.chi2.sf(stat, 4)), rel=1e-10)
    assert ref.joinrho == pytest.approx(
        sur_joinrho(2, ours.bigK, ours.b3SLS, ours.varb), rel=1e-10
    )
    # Chow within equation: each variable against its own copy
    joint, regi = ours.chow_regimes[0]
    V = ours.varb[:8, :8]
    rows = []
    for i, var in enumerate(ours.name_x_r[0]):
        r = np.zeros((1, 8))
        r[0, names.index(f"0_{var}")], r[0, names.index(f"1_{var}")] = 1.0, -1.0
        rows.append(r)
        stat = (r @ b[:8]).item() ** 2 / (r @ V @ r.T).item()
        assert regi[i, 0] == pytest.approx(stat, rel=1e-10)
    rr = np.vstack(rows)
    stat = (b[:8].T @ rr.T @ np.linalg.solve(rr @ V @ rr.T, rr @ b[:8])).item()
    assert joint[0] == pytest.approx(stat, rel=1e-10)
    changed = {v.split()[0] for v in _diff(ref.summary, ours.summary)}
    assert changed <= {"CONSTANT", "PS80", "UE80", "W_HR80", "PS90", "UE90"} | {
        "W_HR90",
        "Global",
        "Joint",
    }


def test_ncovr_regimes_common_rho(monkeypatch):
    """A common rho: spreg estimates it but fails in its report."""
    df, _, _ = _ncovr()
    regimes = df["SOUTH"].tolist()
    kw = dict(regimes=regimes, spat_diag=True, name_regimes="SOUTH")
    with pytest.raises(IndexError):
        _pair((Y2, X2), **kw)
    monkeypatch.setattr(spreg.summary_output, "SUR", lambda **_: None)
    ref, ours = _pair((Y2, X2), **kw)
    assert_parity(ref, ours, extra=("summary",))
    assert ours.name_bigyend[0] == ["W_HR80"] and ours.bigK[0, 0] == 7
    assert "Joint significance (rho)         2" in ours.summary
    assert "               W_HR80, W_HR90         1" in ours.summary
    # the regime constants and slopes are tested; rho is common
    assert ours.chow_regimes[0][1].shape == (3, 2)


def _regime_design(a, reg):
    """spreg's regime design, columns ``[a r_0, a r_1, ...]`` (dense)."""
    return np.hstack([a * (reg == j)[:, None] for j in np.unique(reg)])


@pytest.mark.parametrize("sep", [False, True], ids=["common", "separate"])
def test_ncovr_regimes_endogenous(sep):
    """Regimes with other endogenous variables (spreg fails): against spreg's
    ``BaseThreeSLS`` on the design and instruments built here."""
    df, g, w = _ncovr()
    reg = df["SOUTH"].to_numpy()
    ours = SURlagIV(
        Y2,
        X2,
        YEND2,
        Q2,
        w=g,
        df=df,
        regimes=reg,
        regime_lag_sep=sep,
        w_lags=2,
        spat_diag=True,
    )
    W = w.sparse
    bigy, bigX, bigyend, bigq = {}, {}, {}, {}
    for r in range(2):
        y = df[[Y2[r]]].to_numpy(float)
        x = np.hstack([np.ones((len(df), 1)), df[X2[r]].to_numpy(float)])
        e, q = df[YEND2[r]].to_numpy(float), df[Q2[r]].to_numpy(float)
        bigy[r], bigX[r] = y, _regime_design(x, reg)
        bigyend[r] = (
            _regime_design(np.hstack([e, W @ y]), reg)
            if sep
            else np.hstack([_regime_design(e, reg), W @ y])
        )
        xl, ql = bigX[r][:, 1:], _regime_design(q, reg)
        bigq[r] = np.hstack([ql, W @ xl, W @ (W @ xl), W @ ql, W @ (W @ ql)])
    ref = spreg.sur.BaseThreeSLS(bigy, bigX, bigyend, bigq)
    for attr in ("b2SLS", "b3SLS", "varb", "sig", "bigE", "tslsE", "bigZHZH"):
        assert_close(getattr(ref, attr), getattr(ours, attr), attr)
    dense = lambda d: {r: v.toarray() for r, v in d.items()}  # noqa: E731
    assert_close(ref.bigZ, dense(ours.bigZ), "bigZ")
    assert_close(bigq, dense(ours.bigq), "bigq")
    assert ours.joinrho[1] == (4 if sep else 2)
    assert len(ours.name_bigq[0]) == bigq[0].shape[1]
    assert "Instrumented: 0_RD80" in ours.summary


# ---------------------------------------------------------------------------
# Columbus (always installed): dictionary and tensor input, weights types


def _columbus_dicts():
    df, _, _ = _columbus()
    n = len(df)
    col = lambda *v: df[list(v)].to_numpy(float)  # noqa: E731
    c = np.ones((n, 1))
    bigy = {0: col("CRIME"), 1: col("HOVAL")}
    bigX = {0: np.hstack([c, col("INC")]), 1: np.hstack([c, col("INC", "DISCBD")])}
    return bigy, bigX


def test_dicts_default_names_columbus():
    df, g, w = _columbus()
    bigy, bigX = _columbus_dicts()
    ref = spreg.SURlagIV(copy.deepcopy(bigy), copy.deepcopy(bigX), w=w)
    ours = SURlagIV(copy.deepcopy(bigy), copy.deepcopy(bigX), w=g)
    assert_parity(ref, ours)
    assert ref.summary == ours.summary
    assert ours.surchow is None and ours.joinrho is None
    assert ours.name_bigq[1] == ["W_var_1_2", "W_var_2_2"]


@pytest.mark.parametrize("kind", ["W", "csr", "operator", "tensor"])
def test_inputs_columbus(kind):
    df, g, w = _columbus()
    bigy, bigX = _columbus_dicts()
    ref = SURlagIV(bigy, bigX, w=g, spat_diag=True)
    if kind == "tensor":
        t = lambda d: {r: torch.tensor(v) for r, v in d.items()}  # noqa: E731
        ours = SURlagIV(t(bigy), t(bigX), w=g, spat_diag=True)
    else:
        wk = {"W": w, "csr": g.sparse, "operator": SparseWeights(g.sparse)}[kind]
        ours = SURlagIV(bigy, bigX, w=wk, spat_diag=True)
    for attr in ("b3SLS", "varb", "joinrho", "bigE", "bigZ"):
        assert_close(getattr(ref, attr), getattr(ours, attr), attr)
    assert ours.summary == ref.summary


def test_input_errors():
    df, g, _ = _columbus()
    bigy, bigX = _columbus_dicts()
    with pytest.raises(ValueError, match="Spatial weights required"):
        SURlagIV(bigy, bigX)
    with pytest.raises(ValueError, match="Instruments needed"):
        SURlagIV(bigy, bigX, bigyend=bigX, w=g)
    with pytest.raises(ValueError, match="Lag order"):
        SURlagIV(bigy, bigX, w=g, w_lags=0)
    with pytest.raises(ValueError, match="df argument is required"):
        SURlagIV(["CRIME"], [["INC"]], w=g)
    with pytest.raises(ValueError, match="all lists or all dictionaries"):
        SURlagIV(["CRIME"], bigX, w=g, df=df)
    with pytest.raises(ValueError, match="same number of elements"):
        SURlagIV(["CRIME", "HOVAL"], [["INC"]], w=g, df=df)
    with pytest.raises(ValueError, match="observations"):
        SURlagIV(bigy, bigX, w=sp.eye(10, format="csr"))
    q = {r: v[:, 1:] for r, v in bigX.items()}
    with pytest.raises(ValueError, match="name_bigq must name every column"):
        SURlagIV(bigy, bigX, q, q, w=g, name_bigq={0: ["a"], 1: ["b"]})
    # names given without the variables are ignored, as spreg
    reg = SURlagIV(bigy, bigX, w=g, name_bigyend={0: ["a"], 1: ["b"]})
    assert reg.name_bigyend == {0: ["W_dep_var_1"], 1: ["W_dep_var_2"]}


# ---------------------------------------------------------------------------
# devices and scale


@pytest.mark.parametrize("device", ACCEL)
def test_accelerator_matches_cpu(device):
    df, g, _ = _columbus()
    dtype = device_dtype(device)
    args = (["CRIME", "HOVAL"], [["INC", "X"], ["DISCBD", "Y"]])
    kw = dict(df=df, w=g, spat_diag=True, w_lags=2)
    cpu = SURlagIV(*args, **kw)
    acc = SURlagIV(*args, device=device, dtype=dtype, **kw)
    assert acc.device.type == device and acc.dtype == dtype
    for attr in ("varb", "sig", "bigE", "corr"):
        np.testing.assert_allclose(
            getattr(acc, attr), getattr(cpu, attr), rtol=1e-3, atol=1e-3, err_msg=attr
        )
    assert_close(cpu.b3SLS, acc.b3SLS, rtol=1e-3)
    assert acc.joinrho[0] == pytest.approx(cpu.joinrho[0], rel=1e-3)


def _raster_lag_system(side, n_eq, rho, seed=3):
    """``y_r = (I - rho_r W)^-1 (X_r b + e_r)`` on a rook raster, errors
    correlated across equations (0.5); the inverse as a Neumann series."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    n = side * side
    gen = torch.Generator().manual_seed(seed)
    L = torch.linalg.cholesky(0.5 * torch.eye(n_eq, dtype=torch.float64) + 0.5)
    E = torch.randn(n, n_eq, generator=gen, dtype=torch.float64) @ L.T
    beta = torch.tensor([[1.0], [2.0], [-1.0]], dtype=torch.float64)
    bigX, bigy = {}, {}
    for r in range(n_eq):
        X = torch.randn(n, 3, generator=gen, dtype=torch.float64)
        X[:, 0] = 1.0
        bigX[r] = X
        u = X @ beta + E[:, r : r + 1]
        y, term = u.clone(), u
        for _ in range(60):
            term = rho[r] * op.matmat(term)
            y = y + term
        bigy[r] = y
    return op, bigy, bigX, beta.numpy().ravel()


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    """n = 10^6 rook raster, 3 equations: the lags are stencil products, the
    3SLS one streamed Gram."""
    rho = [0.5, 0.3, 0.0]
    op, bigy, bigX, beta = _raster_lag_system(1000, 3, rho)
    dtype = device_dtype(device)
    cast = lambda d: {r: v.to(dtype).to(device) for r, v in d.items()}  # noqa: E731
    t0 = time.perf_counter()
    reg = SURlagIV(
        cast(bigy),
        cast(bigX),
        w=op.to(device, dtype),
        w_lags=2,
        spat_diag=True,
        device=device,
        dtype=dtype,
    )
    assert time.perf_counter() - t0 < 120
    assert reg.device.type == device and reg.bigE.shape == (10**6, 3)
    truth = [np.r_[beta, rho[r]] for r in range(3)]
    se = [reg.tsls_inf[r][:, 0] for r in range(3)]
    for r in range(3):  # within 5 standard errors
        assert np.all(np.abs(reg.b3SLS[r].ravel() - truth[r]) < 5 * se[r])
    np.testing.assert_allclose(reg.corr[0, 1], 0.5, atol=5e-3)
    assert reg.joinrho[0] > 1000
    if device == "cpu":  # spreg's estimator on the same data
        W = libpysal.weights.lat2SW(1000, 1000, "rook", row_st=True).tocsr()
        y = {r: v.numpy() for r, v in bigy.items()}
        X = {r: v.numpy() for r, v in bigX.items()}
        Wy = {r: W @ y[r] for r in range(3)}
        q = {r: np.hstack([W @ X[r][:, 1:], W @ (W @ X[r][:, 1:])]) for r in range(3)}
        ref = spreg.sur.BaseThreeSLS(y, X, Wy, q)
        assert_close(ref.b3SLS, reg.b3SLS)
        assert_close(ref.varb, reg.varb)
    else:
        ref = SURlagIV(bigy, bigX, w=op, w_lags=2, spat_diag=True)
        assert_close(ref.b3SLS, reg.b3SLS, rtol=1e-3)
        np.testing.assert_allclose(reg.joinrho[0], ref.joinrho[0], rtol=1e-3)
