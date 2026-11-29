"""SUR and 3SLS (issue #37): parity with spreg.sur, sur_utils and diagnostics_sur."""

import copy
import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import spreg
import spreg.diagnostics_sur as ref_diag
import spreg.sur_utils as ref_utils
import torch
from _parity import assert_close as _assert_close
from _parity import assert_summary_close
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

from torchspreg import RasterWeights, SparseWeights
from torchspreg import diagnostics_sur as D  # noqa: N812
from torchspreg import sur_utils as U  # noqa: N812
from torchspreg.sur import SUR, BaseSUR, BaseThreeSLS, ThreeSLS

#: closed-form estimators: every attribute agrees with spreg to rounding. This
#: holds for iterated SUR too: with the same ``niter`` it is a fixed number of
#: closed-form steps, and in these cases the last change in log|Sigma| is at
#: least 6 times below ``epsilon`` (or the loop stops at ``maxiter``), far from
#: rounding, so ``niter`` does not depend on the BLAS build.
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


def assert_parity(ref, ours, rtol=RTOL, skip=()):
    """Every public attribute of the spreg result, and nothing else but device."""
    names = {k for k in vars(ref) if not k.startswith("_")}
    mine = {k for k in vars(ours) if not k.startswith("_")}
    assert names <= mine, names - mine
    assert mine - names == {"device", "dtype"}
    for attr in sorted(names - set(skip)):
        assert_close(getattr(ref, attr), getattr(ours, attr), attr, rtol)


def _pair(ref_cls, our_cls, args, ref_kw=None, our_kw=None, **kw):
    """Fit both; spreg mutates the equation dictionaries, so each gets a copy."""
    ref = ref_cls(*copy.deepcopy(args), **(ref_kw or {}), **kw)
    ours = our_cls(*copy.deepcopy(args), **(our_kw or {}), **kw)
    return ref, ours


# ---------------------------------------------------------------------------
# NCOVR: the issue's acceptance cases


@pytest.mark.parametrize("it", [False, True], ids=["two-step", "iterated"])
@pytest.mark.parametrize("spec", ["2eq", "3eq"])
def test_sur_ncovr(spec, it):
    df, g, w = _ncovr()
    ys, xs = (Y2, X2) if spec == "2eq" else (Y3, X3)
    ref, ours = _pair(
        spreg.SUR,
        SUR,
        (ys, xs),
        {"w": w},
        {"w": g, "spreg_compat": True},
        df=df,
        iter=it,
        spat_diag=True,
        name_ds="NAT",
        name_w="queen",
    )
    assert_parity(ref, ours)
    assert ours.niter == ref.niter and (ours.niter > 1) == it
    assert ref.summary == ours.summary
    # default: only spreg's LM lag score is corrected
    fixed = SUR(
        ys, xs, df=df, w=g, iter=it, spat_diag=True, name_ds="NAT", name_w="queen"
    )
    assert_parity(ref, fixed, skip=("lmlagtest", "summary"))
    assert not np.isclose(fixed.lmlagtest[0], ref.lmlagtest[0], rtol=1e-3)
    changed = _summary_diff(ref.summary, fixed.summary)
    assert [v.split("  ")[0] for _, v in changed] == ["Lagrange Multiplier (lag)"]


def test_sur_ncovr_values():
    """spreg's documented example; spreg >= 1.8.3 prints another LM lag value
    (see :func:`test_surlmlag_dense`)."""
    df, g, _ = _ncovr()
    reg = SUR(Y2, X2, df=df, w=g, spat_diag=True, name_ds="nat")
    np.testing.assert_allclose(
        reg.bSUR[0].ravel(), [5.1390718, 0.6776481, 0.2637240], atol=1e-7
    )
    np.testing.assert_allclose(
        reg.sur_inf[1][:, 0], [0.2534996, 0.1121662, 0.0341996], atol=1e-7
    )
    assert reg.lmtest[0] == pytest.approx(680.168, abs=1e-3)
    assert reg.lrtest[0] == pytest.approx(768.385, abs=1e-3)
    assert reg.lmEtest[0] == pytest.approx(1333.586, abs=1e-3)
    assert reg.lmlagtest[0] == pytest.approx(1275.821, abs=1e-3)
    assert [round(t[0], 3) for t in reg.surchow] == [26.729, 8.241, 9.384]
    assert reg.llik == pytest.approx(-19902.966, abs=1e-3)


def test_three_sls_ncovr():
    df, _, _ = _ncovr()
    ref, ours = _pair(
        spreg.ThreeSLS, ThreeSLS, (Y2, X2, YEND2, Q2), df=df, name_ds="NAT"
    )
    assert_parity(ref, ours)
    np.testing.assert_allclose(
        ours.b3SLS[0].ravel(),
        [6.92426353, 1.42921826, 0.00049435, 3.5829275],
        atol=1e-8,
    )
    assert ref.summary == ours.summary


def test_three_sls_ncovr_3eq():
    df, _, _ = _ncovr()
    yend = [["RD60"], ["RD70"], ["RD80"]]
    q = [["FP59", "MA60"], ["FP69", "MA70"], ["FP79", "MA80"]]
    ref, ours = _pair(spreg.ThreeSLS, ThreeSLS, (Y3, X3, yend, q), df=df)
    assert_parity(ref, ours)
    assert ref.summary == ours.summary


@pytest.mark.parametrize("it", [False, True], ids=["two-step", "iterated"])
def test_sur_regimes_ncovr(it):
    df, g, w = _ncovr()
    regimes = df["SOUTH"].tolist()
    ref, ours = _pair(
        spreg.SUR,
        SUR,
        (Y2, X2),
        {"w": w},
        {"w": g, "spreg_compat": True},
        df=df,
        regimes=regimes,
        iter=it,
        spat_diag=True,
        name_regimes="SOUTH",
    )
    assert_parity(ref, ours)
    assert isinstance(ours.bigX[0], sp.csr_array)
    assert ref.summary == ours.summary


def _summary_diff(a: str, b: str) -> list:
    return [
        (u, v) for u, v in zip(a.splitlines(), b.splitlines(), strict=True) if u != v
    ]


def test_three_sls_regimes_ncovr():
    df, _, _ = _ncovr()
    regimes = df["SOUTH"].tolist()
    args = (Y2, X2, YEND2, Q2)
    kw = dict(df=df, regimes=regimes, name_regimes="SOUTH")
    ref, compat = _pair(
        spreg.ThreeSLS, ThreeSLS, args, our_kw={"spreg_compat": True}, **kw
    )
    assert_parity(ref, compat)
    assert ref.summary == compat.summary
    # default: each variable against its own copy in the other regime
    ours = ThreeSLS(*copy.deepcopy(args), **kw)
    assert_parity(ref, ours, skip=("chow_regimes", "summary"))
    names = ours.name_bigX[0] + ours.name_bigyend[0]
    b, V = ours.b3SLS[0], ours.varb[:8, :8]
    joint, regi = ours.chow_regimes[0]
    rows = []
    for i, var in enumerate(ours.name_x_r[0]):
        r = np.zeros((1, 8))
        r[0, names.index(f"0_{var}")], r[0, names.index(f"1_{var}")] = 1.0, -1.0
        rows.append(r)
        stat = (r @ b).item() ** 2 / (r @ V @ r.T).item()
        assert regi[i, 0] == pytest.approx(stat, rel=1e-10)
    rr = np.vstack(rows)
    stat = (b.T @ rr.T @ np.linalg.solve(rr @ V @ rr.T, rr @ b)).item()
    assert joint[0] == pytest.approx(stat, rel=1e-10)
    np.testing.assert_allclose(
        regi[:, 0], [90.8673947, 28.41174304, 25.44499165, 4.55799264], rtol=1e-7
    )
    changed = _summary_diff(ref.summary, ours.summary)
    assert {v.split()[0] for _, v in changed} <= {
        "CONSTANT",
        "PS80",
        "UE80",
        "RD80",
        "PS90",
        "UE90",
        "RD90",
        "Global",
    }
    assert "Global test         4" in ours.summary


# ---------------------------------------------------------------------------
# Columbus (always installed): dictionary input, options and default names


def _columbus_dicts():
    df, _, _ = _columbus()
    n = len(df)
    c = np.ones((n, 1))
    col = lambda *v: df[list(v)].to_numpy(float)  # noqa: E731
    bigy = {0: col("CRIME"), 1: col("HOVAL"), 2: col("INC")}
    bigX = {
        0: np.hstack([c, col("INC", "DISCBD")]),
        1: np.hstack([c, col("DISCBD")]),
        2: np.hstack([c, col("PLUMB", "OPEN", "X")]),
    }
    return bigy, bigX


@pytest.mark.parametrize("it", [False, True], ids=["two-step", "iterated"])
@pytest.mark.parametrize("nonspat_diag", [True, False])
def test_sur_dicts_columbus(it, nonspat_diag):
    """Default names, unequal k (no Chow test), maxiter and epsilon."""
    _, g, w = _columbus()
    bigy, bigX = _columbus_dicts()
    ref, ours = _pair(
        spreg.SUR,
        SUR,
        (bigy, bigX),
        {"w": w},
        {"w": g, "spreg_compat": True},
        iter=it,
        maxiter=50,
        epsilon=1e-10,
        nonspat_diag=nonspat_diag,
        spat_diag=True,
    )
    assert_parity(ref, ours)
    assert ours.surchow is None and ours.name_bigy[0] == "dep_var_0"
    assert (ours.lrtest is None) is (not nonspat_diag)
    assert_summary_close(ref.summary, ours.summary)


def test_three_sls_dicts_columbus():
    df, _, _ = _columbus()
    n = len(df)
    col = lambda *v: df[list(v)].to_numpy(float)  # noqa: E731
    c = np.ones((n, 1))
    bigy = {0: col("CRIME"), 1: col("HOVAL")}
    bigX = {0: np.hstack([c, col("INC")]), 1: np.hstack([c, col("INC", "OPEN")])}
    bigyend = {0: col("HOVAL"), 1: col("CRIME")}
    bigq = {0: col("DISCBD", "X"), 1: col("DISCBD", "Y")}
    ref, ours = _pair(spreg.ThreeSLS, ThreeSLS, (bigy, bigX, bigyend, bigq))
    assert_parity(ref, ours)
    assert ours.name_bigyend[0] == ["end_1_1"] and ours.surchow is None
    assert_summary_close(ref.summary, ours.summary)


@pytest.mark.parametrize("compat", [True, False])
def test_sur_regimes_columbus(compat):
    """Three regimes, a string regimes variable and unequal k."""
    df, g, w = _columbus()
    regimes = np.where(
        df["X"] < 35, "west", np.where(df["Y"] < 35, "se", "ne")
    ).tolist()
    ref, ours = _pair(
        spreg.SUR,
        SUR,
        (["CRIME", "HOVAL"], [["INC", "OPEN"], ["DISCBD"]]),
        {"w": w},
        {"w": g, "spreg_compat": compat},
        df=df,
        regimes=regimes,
        spat_diag=True,
    )
    assert ours.nr == 3 and ours.regimes_set == ["ne", "se", "west"]
    assert_parity(ref, ours, skip=() if compat else ("summary", "lmlagtest"))
    if compat:
        assert_summary_close(ref.summary, ours.summary)
    else:  # spreg prints the first global test with k of the last equation
        glob, lag = [v for _, v in _summary_diff(ref.summary, ours.summary)]
        assert glob.split()[:3] == ["Global", "test", "6"]
        assert lag.startswith("Lagrange Multiplier (lag)")


def test_base_classes_columbus():
    bigy, bigX = _columbus_dicts()
    ref = spreg.sur.BaseSUR(bigy, bigX, iter=True)
    ours = BaseSUR(bigy, bigX, iter=True)
    assert_parity(ref, ours)
    q = {r: bigX[r][:, 1:] ** 2 for r in range(3)}
    yend = {r: bigy[(r + 1) % 3] for r in range(3)}
    ref = spreg.sur.BaseThreeSLS(bigy, bigX, yend, q)
    ours = BaseThreeSLS(bigy, bigX, yend, q)
    assert_parity(ref, ours)


def test_tensor_input_and_verbose(capsys):
    bigy, bigX = _columbus_dicts()
    ref = BaseSUR(bigy, bigX, iter=True, verbose=True)
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == ref.niter and printed[0].startswith("1 ")
    t = {r: torch.tensor(v) for r, v in bigy.items()}
    tX = {r: torch.tensor(v) for r, v in bigX.items()}
    ours = BaseSUR(t, tX, iter=True)
    assert ours.dtype == torch.float64 and ours.device.type == "cpu"
    assert_close(ref.bSUR, ours.bSUR)
    assert_close(ref.varb, ours.varb)


# ---------------------------------------------------------------------------
# sur_utils and diagnostics_sur against spreg


def test_sur_utils_parity():
    df, _, _ = _columbus()
    ref = ref_utils.sur_dictxy(df, ["CRIME", "HOVAL"], [["INC"], ["DISCBD", "X"]])
    ours = U.sur_dictxy(df, ["CRIME", "HOVAL"], [["INC"], ["DISCBD", "X"]])
    assert_close(ref, ours)
    for const in (False, True):
        z = [["DISCBD"], ["X", "Y"]]
        assert_close(
            ref_utils.sur_dictZ(df, z, const=const), U.sur_dictZ(df, z, const=const)
        )
    with pytest.raises(KeyError):
        U.sur_dictZ(df, [["X"]], form="bad")
    with pytest.raises(ValueError, match="mismatch"):
        U.sur_dictxy(df, ["CRIME", "HOVAL"], [["INC"]])
    bigy, bigX = _columbus_dicts()
    assert_close(ref_utils.sur_crossprod(bigX, bigy), U.sur_crossprod(bigX, bigy))
    b = {r: np.linalg.lstsq(bigX[r], bigy[r], rcond=None)[0] for r in range(3)}
    E = ref_utils.sur_resids(bigy, bigX, b)
    assert_close(E, U.sur_resids(bigy, bigX, b))
    assert_close(ref_utils.sur_predict(bigy, bigX, b), U.sur_predict(bigy, bigX, b))
    XX, Xy = ref_utils.sur_crossprod(bigX, bigy)
    bigK = np.array([[bigX[r].shape[1]] for r in range(3)])
    assert_close(ref_utils.sur_est(XX, Xy, E, bigK), U.sur_est(XX, Xy, E, bigK))
    mat = np.arange(12.0).reshape(6, 2)
    split = U.sur_mat2dict(mat, bigK)
    assert_close(ref_utils.sur_mat2dict(mat, bigK), split)
    assert_close(ref_utils.sur_dict2mat(split), U.sur_dict2mat(split))
    sig = E.T @ E / E.shape[0]
    assert_close(ref_utils.sur_corr(sig), U.sur_corr(sig))
    assert U.check_k(np.array([[3], [3]])) and not U.check_k(bigK)
    lam = np.array([[0.3], [0.5], [0.1]])
    lag = {r: 0.5 * bigX[r] for r in range(3)}
    assert_close(ref_utils.filter_dict(lam, bigX, lag), U.filter_dict(lam, bigX, lag))


def test_diagnostics_sur_parity():
    _, g, w = _columbus()
    bigy, bigX = _columbus_dicts()
    reg = spreg.sur.BaseSUR(bigy, bigX)
    n, m = reg.n, reg.n_eq
    assert_close(ref_diag.sur_setp(reg.bSUR, reg.varb), D.sur_setp(reg.bSUR, reg.varb))
    assert_close(
        ref_diag.sur_lrtest(n, m, reg.ldetS0, reg.ldetS1),
        D.sur_lrtest(n, m, reg.ldetS0, reg.ldetS1),
    )
    assert_close(
        ref_diag.sur_lmtest(n, m, reg.sig_ols), D.sur_lmtest(n, m, reg.sig_ols)
    )
    lam = np.array([[0.3], [0.5], [0.1]])
    assert_close(
        ref_diag.lam_setp(lam, reg.varb[:3, :3]), D.lam_setp(lam, reg.varb[:3, :3])
    )
    assert_close(
        ref_diag.sur_joinrho(m, reg.bigK, reg.bSUR, reg.varb),
        D.sur_joinrho(m, reg.bigK, reg.bSUR, reg.varb),
    )
    ref = ref_diag.surLMe(m, w.sparse, reg.bigE, reg.sig)
    for weights in (w.sparse, g, SparseWeights(w.sparse)):
        assert_close(ref, D.surLMe(m, weights, reg.bigE, reg.sig))
    args = (bigy, bigX, reg.bigE, reg.bigYP, reg.sig, reg.varb)
    assert_close(
        ref_diag.surLMlag(m, w.sparse, *args),
        D.surLMlag(m, g, *args, spreg_compat=True),
    )
    # Chow test across equations: equal k
    bX = {r: bigX[r][:, :2] for r in range(3)}
    reg = spreg.sur.BaseSUR(bigy, bX)
    assert_close(
        ref_diag.sur_chow(m, reg.bigK, reg.bSUR, reg.varb),
        D.sur_chow(m, reg.bigK, reg.bSUR, reg.varb),
    )


def _long_panel(df, rng):
    """Columbus stacked as a two-period panel in shuffled row order."""
    a = pd.DataFrame(
        {
            "ID": df["POLYID"],
            "T": 1990,
            "Y": df["CRIME"],
            "X1": df["INC"],
            "Z": df["X"],
            "Q": df["OPEN"],
        }
    )
    b = pd.DataFrame(
        {
            "ID": df["POLYID"],
            "T": 2000,
            "Y": df["HOVAL"],
            "X1": df["DISCBD"],
            "Z": df["Y"],
            "Q": df["PLUMB"],
        }
    )
    return pd.concat([a, b]).iloc[rng.permutation(2 * len(df))].reset_index(drop=True)


def test_splm_format():
    """The long panel (splm) format gives the cross-sectional (spreg) results."""
    df, _, _ = _columbus()
    long = _long_panel(df, np.random.default_rng(0))
    order = pd.unique(long["ID"])
    wide = df.set_index("POLYID").loc[order].reset_index()
    bigy, bigX, ny, nx = U.sur_dictxy(long, ["Y"], [["X1"]], space_id="ID", time_id="T")
    assert ny == {0: "Y_1990", 1: "Y_2000"}
    assert nx[1] == ["Constant_2000", "X1_2000"]
    np.testing.assert_array_equal(bigy[1][:, 0], wide["HOVAL"])
    np.testing.assert_array_equal(bigX[0][:, 1], wide["INC"])
    bigZ, nz = U.sur_dictZ(
        long, [["Z"]], form="plm", const=True, space_id=["ID"], time_id=["T"]
    )
    assert nz[0] == ["Constant_1990", "Z_1990"]
    np.testing.assert_array_equal(bigZ[1][:, 1], wide["Y"])
    # SUR on the panel equals SUR on the wide data
    panel = SUR(["Y"], [["X1"]], df=long, space_id="ID", time_id="T", iter=True)
    cross = SUR(["CRIME", "HOVAL"], [["INC"], ["DISCBD"]], df=wide, iter=True)
    assert_close(cross.bSUR, panel.bSUR)
    assert panel.name_bigy == {0: "Y_1990", 1: "Y_2000"}
    three = ThreeSLS(
        ["Y"], [["X1"]], [["Z"]], [["Q"]], df=long, space_id="ID", time_id="T"
    )
    assert three.name_bigq[0] == ["Q_1990"]
    wide3 = ThreeSLS(
        ["CRIME", "HOVAL"],
        [["INC"], ["DISCBD"]],
        [["X"], ["Y"]],
        [["OPEN"], ["PLUMB"]],
        df=wide,
    )
    assert_close(wide3.b3SLS, three.b3SLS)
    with pytest.raises(ValueError, match="time id"):
        U.sur_dictxy(long, ["Y"], [["X1"]], space_id="ID")
    with pytest.raises(ValueError, match="balanced"):
        U.sur_dictxy(long.iloc[1:], ["Y"], [["X1"]], space_id="ID", time_id="T")


def test_input_errors():
    df, g, _ = _columbus()
    bigy, bigX = _columbus_dicts()
    with pytest.raises(ValueError, match="df argument"):
        SUR(["CRIME", "HOVAL"], [["INC"], ["X"]])
    with pytest.raises(ValueError, match="all lists"):
        SUR(["CRIME", "HOVAL"], bigX, df=df)
    with pytest.raises(ValueError, match="same number"):
        SUR(["CRIME", "HOVAL"], [["INC"]], df=df)
    with pytest.raises(ValueError, match="weights needed"):
        SUR(bigy, bigX, spat_diag=True)
    with pytest.raises(ValueError, match="rows"):
        BaseSUR(bigy, {**bigX, 1: bigX[1][:-1]})
    with pytest.raises(ValueError, match="keys"):
        BaseSUR({0: bigy[0], 2: bigy[1]}, {0: bigX[0], 2: bigX[1]})
    with pytest.raises(np.linalg.LinAlgError, match="instruments"):
        BaseThreeSLS(bigy, bigX, bigy, {r: np.zeros((49, 1)) for r in range(3)})
    with pytest.raises(Exception, match="2 regimes"):
        SUR(bigy, bigX, regimes=[1] * 49)


# ---------------------------------------------------------------------------
# devices and scale


@pytest.mark.parametrize("device", ACCEL)
def test_accelerator_matches_cpu(device):
    df, g, _ = _columbus()
    dtype = device_dtype(device)
    kw = dict(df=df, w=g, spat_diag=True, iter=True)
    cpu = SUR(["CRIME", "HOVAL"], [["INC", "X"], ["DISCBD", "Y"]], **kw)
    acc = SUR(
        ["CRIME", "HOVAL"],
        [["INC", "X"], ["DISCBD", "Y"]],
        device=device,
        dtype=dtype,
        **kw,
    )
    assert acc.device.type == device and acc.dtype == dtype
    for attr in ("varb", "sig", "bigE", "corr"):
        np.testing.assert_allclose(
            getattr(acc, attr), getattr(cpu, attr), rtol=1e-4, atol=1e-4, err_msg=attr
        )
    assert_close(cpu.bSUR, acc.bSUR, rtol=1e-4)
    for attr in ("lmtest", "lrtest", "lmEtest", "lmlagtest"):
        assert getattr(acc, attr)[0] == pytest.approx(getattr(cpu, attr)[0], rel=1e-3)


def _system(n, n_eq, k, seed=0, dtype=torch.float32):
    """``n_eq`` equations with correlated errors; true coefficients alternate."""
    g = torch.Generator().manual_seed(seed)
    L = torch.linalg.cholesky(0.5 * torch.eye(n_eq, dtype=torch.float64) + 0.5)
    E = (torch.randn(n, n_eq, generator=g, dtype=torch.float64) @ L.T).to(dtype)
    beta = torch.linspace(1.0, -1.0, k, dtype=dtype)[:, None]
    bigX, bigy = {}, {}
    for r in range(n_eq):
        X = torch.randn(n, k, generator=g, dtype=torch.float64).to(dtype)
        X[:, 0] = 1.0
        X[:, 1] += 50.0  # a large mean: the Gram is centred before its products
        bigX[r], bigy[r] = X, X @ beta + E[:, r : r + 1]
    return bigy, bigX, beta.double().numpy().ravel()


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    """n = 10^6, 5 equations: one streamed Gram; iterations cost no passes."""
    dtype = device_dtype(device)
    bigy, bigX, beta = _system(10**6, 5, 6)
    t0 = time.perf_counter()
    reg = BaseSUR(
        {r: v.to(dtype).to(device) for r, v in bigy.items()},
        {r: v.to(dtype).to(device) for r, v in bigX.items()},
        iter=True,
    )
    assert time.perf_counter() - t0 < 120
    assert reg.device.type == device and reg.bigE.shape == (10**6, 5)
    se = np.sqrt(np.diag(reg.varb)).reshape(5, -1)
    for r in range(5):  # within 5 standard errors (the intercept's is ~0.05)
        assert np.all(np.abs(reg.bSUR[r].ravel() - beta) < 5 * se[r])
    np.testing.assert_allclose(reg.corr[0, 1], 0.5, atol=5e-3)
    if device != "cpu":
        ref = BaseSUR(
            {r: v.double() for r, v in bigy.items()},
            {r: v.double() for r, v in bigX.items()},
            iter=True,
        )
        assert_close(ref.bSUR, reg.bSUR, rtol=1e-4)
        np.testing.assert_allclose(reg.varb, ref.varb, rtol=1e-4, atol=1e-12)
        np.testing.assert_allclose(reg.ldetS1, ref.ldetS1, rtol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_three_sls(device):
    """3SLS at n = 10^6 with 5 equations."""
    dtype = device_dtype(device)
    bigy, bigX, _ = _system(10**6, 5, 4, seed=1)
    bigq = {r: bigX[r][:, 2:] ** 2 for r in range(5)}
    yend = {r: bigX[r][:, 2:3] ** 2 + bigy[(r + 1) % 5] * 0.0 for r in range(5)}
    cast = lambda d: {r: v.to(dtype).to(device) for r, v in d.items()}  # noqa: E731
    reg = BaseThreeSLS(cast(bigy), cast(bigX), cast(yend), cast(bigq))
    assert reg.device.type == device and reg.varb.shape == (25, 25)
    if device != "cpu":
        ref = BaseThreeSLS(
            *[{r: v.double() for r, v in d.items()} for d in (bigy, bigX, yend, bigq)]
        )
        assert_close(ref.b3SLS, reg.b3SLS, rtol=1e-3)


# ---------------------------------------------------------------------------
# spatial LM tests (issue #35)


def _dense_lm(bigy, bigX, bSUR, sig, W):  # noqa: N803
    """LM error and lag statistics re-derived densely from the likelihood.

    ``y ~ N(mu, Omega)`` with ``mu = A^{-1} X b`` (lag) or ``X b`` (error) and
    ``Omega = A^{-1} (Sigma kron I) A^{-T}``, ``A = I - diag(rho) kron W``.
    The score is autograd of the log-likelihood at ``rho = 0``; the
    information is the Gaussian one, ``J_mu' Omega^{-1} J_mu + tr(Omega^{-1}
    dOmega_i Omega^{-1} dOmega_j) / 2``; LM is ``s' [I^{-1}]_{rho rho} s``.
    """
    m, n = len(bigy), W.shape[0]
    Wd, eye = torch.tensor(W.toarray()), torch.eye(n, dtype=torch.float64)
    Xb = torch.block_diag(*[torch.tensor(bigX[r]) for r in range(m)])
    y = torch.cat([torch.tensor(bigy[r]) for r in range(m)]).ravel()
    K = Xb.shape[1]
    iu = tuple(torch.triu_indices(m, m))

    def unpack(theta):
        S = torch.zeros(m, m, dtype=theta.dtype).index_put(iu, theta[K + m :])
        rho = torch.diag(theta[K : K + m])
        A = torch.eye(n * m, dtype=theta.dtype) - torch.kron(rho, Wd)
        return S + S.T - torch.diag(S.diagonal()), A

    def omega(theta):
        S, A = unpack(theta)
        Ai = torch.linalg.inv(A)
        return Ai @ torch.kron(S, eye) @ Ai.T

    means = {
        "error": lambda t: Xb @ t[:K],
        "lag": lambda t: torch.linalg.solve(unpack(t)[1], Xb @ t[:K]),
    }
    b = torch.tensor(np.vstack([bSUR[r] for r in range(m)])).ravel()
    theta = torch.cat([b, torch.zeros(m), torch.tensor(sig)[iu]])
    rho = slice(K, K + m)
    out = []
    for mu in means.values():
        t = theta.clone().requires_grad_(True)
        om, r = omega(t), y - mu(t)
        loglik = -0.5 * torch.logdet(om) - 0.5 * r @ torch.linalg.solve(om, r)
        s = torch.autograd.grad(loglik, t)[0][rho]
        Jm = torch.autograd.functional.jacobian(mu, theta)
        Jo = torch.autograd.functional.jacobian(omega, theta)
        Oi = torch.linalg.inv(omega(theta))
        M = torch.einsum("ij,jkp->ikp", Oi, Jo)
        info = Jm.T @ Oi @ Jm + 0.5 * torch.einsum("ijp,jiq->pq", M, M)
        out.append((s @ torch.linalg.inv(info)[rho, rho] @ s).item())
    return tuple(out)


@pytest.mark.parametrize("it", [False, True], ids=["two-step", "iterated"])
def test_surlmlag_dense(it):
    """Both tests equal the dense re-derivation; spreg's LM lag does not.

    spreg >= 1.8.3 sums the columns of ``Sigma^{-1} E'WY`` (a matrix product
    since its sparse-array migration); the score of ``rho_r`` is
    ``sum_t sigma^{tr} e_t'W y_r``, from the elementwise product.
    """
    _, g, w = _columbus()
    bigy, bigX = _columbus_dicts()
    reg = SUR(bigy, bigX, w=g, spat_diag=True, iter=it, maxiter=50, epsilon=1e-10)
    lme, lmlag = _dense_lm(bigy, bigX, reg.bSUR, reg.sig, w.sparse)
    assert reg.lmEtest[0] == pytest.approx(lme, rel=1e-8)
    assert reg.lmlagtest[0] == pytest.approx(lmlag, rel=1e-8)
    args = (bigy, bigX, reg.bigE, reg.bigYP, reg.sig, reg.varb)
    assert_close(D.surLMlag(3, w.sparse, *args), reg.lmlagtest)
    spreg_lag = ref_diag.surLMlag(3, w.sparse, *args)[0]
    assert spreg_lag > 5 * lmlag  # 117.4 against 11.9 (two-step)


@pytest.mark.parametrize("spec", ["2eq", "3eq"])
def test_surlm_functions_ncovr(spec):
    """The functions on NCOVR (queen) against spreg's, from spreg's fit."""
    df, g, w = _ncovr()
    ys, xs = (Y2, X2) if spec == "2eq" else (Y3, X3)
    bigy, bigX, _, _ = U.sur_dictxy(df, ys, xs)
    reg = spreg.sur.BaseSUR(copy.deepcopy(bigy), copy.deepcopy(bigX))
    m = reg.n_eq
    assert_close(
        ref_diag.surLMe(m, w.sparse, reg.bigE, reg.sig),
        D.surLMe(m, g, reg.bigE, reg.sig),
    )
    args = (bigy, bigX, reg.bigE, reg.bigYP, reg.sig, reg.varb)
    assert_close(
        ref_diag.surLMlag(m, w.sparse, *args),
        D.surLMlag(m, g, *args, spreg_compat=True),
    )


def _raster_system(side, n_eq, seed=2):
    """``n_eq`` equations on a ``side x side`` rook raster; the first two have
    spatial dependence (``y + 0.05 W y``; errors ``e + 0.3 W e``)."""
    op = RasterWeights(np.ones((side, side), bool), "rook")
    bigy, bigX, beta = _system(side * side, n_eq, 4, seed=seed, dtype=torch.float64)
    bigy[0] = bigy[0] + 0.05 * op.matmat(bigy[0])
    e = bigy[1] - bigX[1] @ torch.as_tensor(beta)[:, None]
    bigy[1] = bigy[1] + 0.3 * op.matmat(e)
    return op, bigy, bigX


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_spatial_lm(device):
    """n = 10^6 rook raster, 5 equations: both LM tests from the stencil
    operator and its exact traces, against spreg's sparse ``W W`` and ``W'W``."""
    op, bigy, bigX = _raster_system(1000, 5)
    dtype = device_dtype(device)
    cast = lambda d: {r: v.to(dtype).to(device) for r, v in d.items()}  # noqa: E731
    t0 = time.perf_counter()
    reg = SUR(
        cast(bigy),
        cast(bigX),
        w=op.to(device, dtype),
        spat_diag=True,
        nonspat_diag=False,
        device=device,
        dtype=dtype,
    )
    assert time.perf_counter() - t0 < 120
    assert reg.device.type == device and reg.bigE.shape == (10**6, 5)
    if device == "cpu":
        W = libpysal.weights.lat2SW(1000, 1000, "rook", row_st=True).tocsr()
        y = {r: v.numpy() for r, v in bigy.items()}
        X = {r: v.numpy() for r, v in bigX.items()}
        args = (y, X, reg.bigE, reg.bigYP, reg.sig, reg.varb)
        assert_close(ref_diag.surLMe(5, W, reg.bigE, reg.sig), reg.lmEtest)
        assert_close(
            ref_diag.surLMlag(5, W, *args), D.surLMlag(5, W, *args, spreg_compat=True)
        )
        assert_close(D.surLMlag(5, W, *args), reg.lmlagtest)
        assert reg.lmEtest[0] > 1000 and reg.lmlagtest[0] > 1000
    else:
        ref = SUR(bigy, bigX, w=op, spat_diag=True, nonspat_diag=False)
        for attr in ("lmEtest", "lmlagtest"):
            np.testing.assert_allclose(
                getattr(reg, attr)[0], getattr(ref, attr)[0], rtol=1e-3, err_msg=attr
            )
