"""TSLS with regimes and optimal GMM (#29)."""

import time
import warnings
from functools import cache

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
import spreg
import torch
from _parity import assert_attribute_parity, assert_close, assert_summary_close
from _utils import ACCEL, device_dtype
from libpysal.graph import Graph

from torchspreg import TSLS, KernelWeights, TSLS_Regimes, twosls_regimes
from torchspreg import regimes as R  # noqa: N812
from torchspreg.twosls_regimes import RegimeTSLSFit, regime_tsls

#: the issue's tolerance: betas, vm, chow, ak_test
TIGHT = (1e-8, 1e-10)
TOL = dict.fromkeys(
    ("betas", "vm", "u", "predy", "varb", "ak_test", "std_err", "sig2", "z_stat"),
    TIGHT,
)
#: compared separately: Chow objects, per-regime fits, sparse designs
SKIP = {"chow", "multi", "x", "z", "h", "q", "yend"}
INSTS = {"discbd": ["DISCBD"], "discbd_plumb": ["DISCBD", "PLUMB"]}
ROBUST = [None, "white", "hac", "ogmm"]


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():  # spreg / libpysal / pandas deprecations
        warnings.simplefilter("ignore")
        return f(*args, **kw)


@cache
def _columbus():
    gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    g = Graph.build_contiguity(gdf, rook=False).transform("r")
    gwk = _quiet(
        libpysal.weights.Kernel.from_dataframe,
        gdf,
        k=5,
        function="triangular",
        fixed=False,
        diagonal=True,
    )
    return gdf, g, _quiet(g.to_W), gwk


def _data(insts="discbd"):
    gdf, g, w, gwk = _columbus()
    cols = lambda names: gdf[list(names)].to_numpy(float)  # noqa: E731
    return dict(
        args=(cols(["CRIME"]), cols(["INC"]), cols(["HOVAL"]), cols(INSTS[insts])),
        regimes=gdf["NSA"].tolist(),
        graph=g,
        w=w,
        gwk=gwk,
        gdf=gdf,
    )


def _fit(d, **kw):
    """spreg's and our TSLS_Regimes on the same data (spreg gets the libpysal W)."""
    if kw.get("robust") == "hac":
        kw.setdefault("gwk", d["gwk"])
    ours = TSLS_Regimes(*d["args"], d["regimes"], w=d["graph"], **kw)
    kw.pop("spreg_compat", None)
    ref = _quiet(spreg.TSLS_Regimes, *d["args"], d["regimes"], w=d["w"], **kw)
    return ref, ours


def _check(ref, ours, tol=None, skip=()):
    """Attributes, Chow, the expanded design, summary, output and per-regime fits."""
    multi = hasattr(ref, "multi")
    # spreg's separate fits drop vm with spat_diag and have no k (sig2n_k raises)
    skip = set(skip)
    top = SKIP | skip | ({"vm", "sig2n_k"} if multi else set())
    tol = TOL | (tol or {})
    assert_attribute_parity(ref, ours, tol, top)
    assert_close(ref.chow.joint, ours.chow.joint, *TIGHT, "chow.joint")
    assert_close(ref.chow.regi, ours.chow.regi, *TIGHT, "chow.regi")
    for a in ("x", "z", "h", "q", "yend"):
        if a in vars(ref):
            np.testing.assert_allclose(
                getattr(ours, a).toarray(), vars(ref)[a].toarray(), rtol=0, atol=1e-12
            )
    assert_summary_close(ref.summary, ours.summary)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=1e-4)
    if multi:
        assert list(ours.multi) == list(ref.multi)
        for r in ref.multi:
            assert_attribute_parity(ref.multi[r], ours.multi[r], tol, {"w", *skip})
            if "w" in vars(ref.multi[r]):
                assert ours.multi[r].w.n == ref.multi[r].w.n


# ---------------------------------------------------------------------------
# the issue's parity grid: columbus, CRIME ~ INC + HOVAL (DISCBD), regimes NSA
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("robust", ROBUST)
@pytest.mark.parametrize("sep", [False, True])
def test_parity(sep, robust):
    d = _data()
    ref, ours = _fit(d, robust=robust, regime_err_sep=sep, spat_diag=True)
    # after OGMM spreg sets sig2 to False; ours is u'u / (n - k) (module notes)
    _check(ref, ours, skip={"sig2"} if robust == "ogmm" else ())
    assert type(ours).__name__ == "TSLS_Regimes"
    assert isinstance(ours.torch_fit, RegimeTSLSFit)
    if robust == "hac":
        assert not hasattr(ours, "ak_test") and "not available for HAC" in ours.warning
    else:
        assert "Anselin-Kelejian Test" in ours.summary
    separate = sep and robust != "hac"
    assert ours.torch_fit.method == ("separate" if separate else "pooled")
    if hasattr(ref, "multi"):  # spreg loses vm with spat_diag; compare without
        ref2 = _quiet(
            spreg.TSLS_Regimes, *d["args"], d["regimes"], regime_err_sep=True,
            robust=robust,
        )  # fmt: skip
        assert_close(ref2.vm, ours.vm, *TIGHT, "vm")


@pytest.mark.parametrize("robust", ROBUST)
@pytest.mark.parametrize("sep", [False, True])
def test_parity_overidentified_compat(sep, robust):
    """Two instruments (OGMM differs from 2SLS); spreg's stale utu reproduced."""
    d = _data("discbd_plumb")
    ref, ours = _fit(
        d, robust=robust, regime_err_sep=sep, spat_diag=True, spreg_compat=True
    )
    _check(ref, ours)


@pytest.mark.parametrize(
    "kw",
    [
        dict(constant_regi="one"),
        dict(cols2regi=[False, True]),
        dict(slx_lags=1),
        dict(slx_lags=1, regime_err_sep=True, robust="white"),
        dict(sig2n_k=False, robust="ogmm"),
        dict(sig2n_k=False, regime_err_sep=True, robust="ogmm"),
        dict(vm=True, name_regimes="NSA", name_ds="columbus", name_w="queen"),
    ],
    ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)
def test_options_parity(kw):
    d = _data("discbd_plumb")
    ref, ours = _fit(d, spat_diag=True, spreg_compat=True, **kw)
    _check(ref, ours)


@pytest.mark.parametrize("robust", [None, "white", "ogmm"])
def test_separate_drops_constant_in_regime(robust):
    """A column constant within one regime is removed (spreg's check_const_regi)."""
    d = _data("discbd_plumb")
    nsa = np.asarray(d["regimes"])
    dummy = np.where(nsa == 0, 1.0, np.arange(49.0) % 3)[:, None]
    y, x, yend, q = d["args"]
    d["args"] = (y, np.hstack([x, dummy]), yend, q)
    kw = dict(robust=robust, regime_err_sep=True, spat_diag=True, spreg_compat=True)
    ref, ours = _fit(d, **kw)
    assert ours.name_x_r == ref.name_x_r and len(ours.name_x) == 4
    assert "removed" in ours.warning
    _check(ref, ours)


def test_inputs_pandas_and_operator():
    d = _data()
    gdf = d["gdf"]
    args = (gdf[["CRIME"]], gdf[["INC"]], gdf[["HOVAL"]], gdf[["DISCBD"]])
    ref = _quiet(spreg.TSLS_Regimes, *args, gdf["NSA"], w=d["w"], spat_diag=True)
    ours = TSLS_Regimes(*args, gdf["NSA"], w=d["graph"], spat_diag=True)
    assert ours.name_regimes == ref.name_regimes == "NSA"
    assert ours.name_x == ref.name_x and ours.name_q == ref.name_q
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-10)
    assert_close(ref.ak_test, ours.ak_test, *TIGHT, "ak_test")


# ---------------------------------------------------------------------------
# deliberate differences from spreg (spreg_compat=False)
# ---------------------------------------------------------------------------
def _chow_by_names(reg):
    """Chow test from restrictions located by coefficient names."""
    names = reg.name_z
    regi = [nm for nm in names if not nm.startswith("_Global_")]
    tags = [str(t) for t in reg.regimes_set]
    base = list(dict.fromkeys(nm.split("_", 1)[1] for nm in regi))
    rows = []
    for v in base:
        pos = [names.index(f"{t}_{v}") for t in tags]
        m = np.zeros((len(tags) - 1, len(names)))
        m[:, pos[0]] = 1
        m[np.arange(len(tags) - 1), pos[1:]] = -1
        rows.append(m)
    stats = [R.wald_test(reg.betas, m, np.zeros((len(m), 1)), reg.vm) for m in rows]
    rall = np.vstack(rows)
    return R.wald_test(reg.betas, rall, np.zeros((len(rall), 1)), reg.vm), stats


def test_chow_with_global_exogenous():
    """kryd > 0 and a global constant: spreg compares the wrong coefficients."""
    d = _data("discbd_plumb")
    ref, ours = _fit(d, constant_regi="one")
    assert ours.kryd == 1 and ours.kf == 1
    joint, regi = _chow_by_names(ours)
    assert_close(joint, ours.chow.joint, *TIGHT, "joint")
    np.testing.assert_allclose(ours.chow.regi, np.array(regi), rtol=1e-10)
    assert abs(ours.chow.regi[1, 0] - ref.chow.regi[1, 0]) > 1.0  # spreg's is wrong
    np.testing.assert_allclose(ours.chow.regi[0], ref.chow.regi[0], rtol=1e-10)
    compat = TSLS_Regimes(
        *d["args"], d["regimes"], constant_regi="one", spreg_compat=True
    )
    np.testing.assert_allclose(compat.chow.regi, ref.chow.regi, rtol=1e-10)
    # every regime: both agree (kf = 0)
    _, all_regi = _fit(d)
    joint, _ = _chow_by_names(all_regi)
    assert_close(joint, all_regi.chow.joint, *TIGHT, "joint")


def test_ogmm_uses_its_residuals():
    """Pooled OGMM: utu and the AK test from the OGMM residuals (spreg: 2SLS utu)."""
    d = _data("discbd_plumb")
    ref, ours = _fit(d, robust="ogmm", spat_diag=True)
    assert ours.utu == pytest.approx(float(np.sum(ours.u**2)), rel=1e-12)
    assert ref.utu != pytest.approx(float(np.sum(ref.u**2)), rel=1e-6)  # stale
    assert ours.sig2 == pytest.approx(ours.utu / (ours.n - ours.k), rel=1e-12)
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=1e-8)
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=1e-8)
    # pooled and separate fits coincide when everything varies by regime
    _, sep = _fit(d, robust="ogmm", spat_diag=True, regime_err_sep=True)
    assert_close(sep.ak_test, ours.ak_test, *TIGHT, "ak_test")
    order = [ours.name_z.index(nm) for nm in sep.name_z]
    np.testing.assert_allclose(sep.betas, ours.betas[order], rtol=1e-10)


def test_separate_keeps_vm_with_spat_diag():
    """spreg raises here: its spatial diagnostics clear the cached vm."""
    d = _data()
    kw = dict(regime_err_sep=True, spat_diag=True, vm=True)
    with pytest.raises(AttributeError):
        _quiet(spreg.TSLS_Regimes, *d["args"], d["regimes"], w=d["w"], **kw)
    ours = TSLS_Regimes(*d["args"], d["regimes"], w=d["graph"], **kw)
    assert ours.vm.shape == (6, 6) and "COEFFICIENTS VARIANCE MATRIX" in ours.summary


def test_tsls_dispatch():
    d = _data()
    kw = dict(regimes=d["regimes"], spat_diag=True, regime_err_sep=True)
    ref = _quiet(spreg.TSLS, *d["args"], w=d["w"], **kw)
    ours = TSLS(*d["args"], w=d["graph"], **kw)
    assert type(ours) is TSLS_Regimes and type(ref).__name__ == "TSLS_Regimes"
    _check(ref, ours)  # TSLS's sig2n_k=False is passed on, as in spreg
    ours2 = TSLS(*d["args"], regimes=d["regimes"], slx_lags=1, w=d["graph"],
                 slx_vars=[True])  # fmt: skip
    assert ours2.name_x_r == ["CONSTANT", "var_1", "W_var_1", "endogenous_1"]


def test_errors():
    d = _data()
    with pytest.raises(ValueError, match="robust"):
        TSLS_Regimes(*d["args"], d["regimes"], robust="bad")
    with pytest.raises(ValueError, match="regimes must have the same"):
        TSLS_Regimes(*d["args"], d["regimes"][:10])
    with pytest.raises(ValueError, match="At least 2 regimes"):
        TSLS_Regimes(*d["args"], [1] * 49)
    with pytest.raises(ValueError, match="k_yend"):
        regime_tsls(*d["args"], R.RegimeDesign(d["regimes"], k=1))


# ---------------------------------------------------------------------------
# implicit design
# ---------------------------------------------------------------------------
def _toy(n=300, nr=4, seed=0):
    rng = np.random.default_rng(seed)
    reg = rng.integers(0, nr, n)
    q = rng.normal(size=(n, 2))
    v = rng.normal(size=(n, 1))
    yend = q @ [[1.0], [0.5]] + v
    x = rng.normal(size=(n, 2))
    y = 1.0 + x @ [[1.0], [-1.0]] - (1.0 + 0.2 * reg[:, None]) * yend + v
    return y + rng.normal(size=(n, 1)), x, yend, q, reg


@pytest.mark.parametrize("cols2regi", ["all", [True, False, True]])
@pytest.mark.parametrize("constant_regi", ["many", "one"])
def test_assembly_matches_explicit_design(constant_regi, cols2regi):
    y, x, yend, q, reg = _toy()
    design = R.RegimeDesign(reg, 2, constant_regi, cols2regi, k_yend=1)
    fit = regime_tsls(y, x, yend, q, design)
    Zb = design.columns(x, yend)
    Z = design.expand(Zb).toarray()
    A = fit.columns.numpy()
    H = twosls_regimes._expand_csr(A, design.index, fit.hcols, design.nr).toarray()
    hth, zth = H.T @ H, Z.T @ H
    np.testing.assert_allclose(fit.hth, hth, rtol=1e-12)
    np.testing.assert_allclose(fit.htz, zth.T, rtol=1e-12)
    P = zth @ np.linalg.solve(hth, H.T)
    b = np.linalg.solve(P @ Z, P @ y)
    np.testing.assert_allclose(fit.betas, b, rtol=1e-10)
    np.testing.assert_allclose(fit.u, y - Z @ b, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(design.expand(Zb).toarray(), Z)


def test_hac_pair_gram_matches_dense():
    y, x, yend, q, reg = _toy(n=120)
    rng = np.random.default_rng(1)
    pts = rng.uniform(size=(120, 2))
    K = KernelWeights.from_coordinates(pts, k=6, fixed=False, diagonal=True)
    design = R.RegimeDesign(reg, 2, "one", k_yend=1)
    fit = regime_tsls(y, x, yend, q, design, robust="hac", gwk=K)
    A = fit.columns.numpy()
    H = twosls_regimes._expand_csr(A, design.index, fit.hcols, design.nr).toarray()
    Hu = H * fit.u
    psi = Hu.T @ (K.sparse.toarray() @ Hu)
    P = fit.varb @ fit.zthhthi
    np.testing.assert_allclose(fit.vm, P @ psi @ P.T, rtol=1e-10)


@pytest.mark.parametrize("device", ACCEL)
@pytest.mark.parametrize("robust", [None, "white", "ogmm"])
@pytest.mark.parametrize("sep", [False, True])
def test_device_matches_cpu(device, robust, sep):
    d = _data("discbd_plumb")
    kw = dict(robust=robust, regime_err_sep=sep, spat_diag=True)
    cpu = TSLS_Regimes(*d["args"], d["regimes"], w=d["graph"], **kw)
    dev = TSLS_Regimes(
        *d["args"], d["regimes"], w=d["graph"], device=device,
        dtype=device_dtype(device), **kw,
    )  # fmt: skip
    assert dev.device.type == device
    np.testing.assert_allclose(dev.betas, cpu.betas, rtol=1e-3)
    np.testing.assert_allclose(dev.ak_test[0], cpu.ak_test[0], rtol=1e-3)
    assert dev.chow.joint[0] == pytest.approx(cpu.chow.joint[0], rel=1e-3)


# ---------------------------------------------------------------------------
# scale: n = 10^6, R = 100
# ---------------------------------------------------------------------------
def _scale_data(n, nr, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    reg = torch.randint(0, nr, (n,), generator=g)
    x, q, v = r(n, 2), r(n, 2), r(n, 1)
    yend = q[:, :1] + 0.5 * q[:, 1:] + v
    slope = -1.0 + reg[:, None].double() / nr
    y = 1.0 + x @ torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    y = y + slope * yend + v + r(n, 1)
    return y.numpy(), x.numpy(), yend.numpy(), q.numpy(), reg.numpy(), slope


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale(device):
    """n = 10^6, R = 100 (K = 400 coefficients); no n x n or n x K dense array."""
    n, nr = 10**6, 100
    y, x, yend, q, reg, slope = _scale_data(n, nr)
    dtype = device_dtype(device)
    side = 1000
    from torchspreg import RasterWeights

    op = RasterWeights(np.ones((side, side), bool), "rook").to(device, dtype)
    t0 = time.perf_counter()
    pooled = TSLS_Regimes(
        y, x, yend, q, reg, w=op, robust="ogmm", spat_diag=True, device=device,
        dtype=dtype,
    )  # fmt: skip
    sep = TSLS_Regimes(
        y, x, yend, q, reg, w=op, regime_err_sep=True, robust="white",
        spat_diag=True, device=device, dtype=dtype,
    )  # fmt: skip
    elapsed = time.perf_counter() - t0
    assert pooled.k == 4 * nr and pooled.z.shape == (n, 4 * nr)
    truth = slope.numpy()[np.unique(reg, return_index=True)[1], 0]
    yend_b = pooled.betas[3 * nr :, 0]
    np.testing.assert_allclose(yend_b, truth, atol=0.05)
    np.testing.assert_allclose(sep.betas[3::4, 0], truth, atol=0.05)
    assert 0 <= pooled.ak_test[1] <= 1 and pooled.chow.joint[1] < 1e-12
    if device != "cpu":
        ref = TSLS_Regimes(y, x, yend, q, reg, w=op.to("cpu", torch.float64),
                           robust="ogmm", spat_diag=True)  # fmt: skip
        np.testing.assert_allclose(pooled.betas, ref.betas, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(pooled.ak_test[0], ref.ak_test[0], rtol=1e-2)
    assert elapsed < 600
