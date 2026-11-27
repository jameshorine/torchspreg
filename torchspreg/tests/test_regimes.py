"""Regimes: restricted weights (#26), the implicit design and Chow/Wald tests (#27)."""

import warnings
from types import SimpleNamespace

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import spreg
import spreg.regimes as SR  # noqa: N812
import spreg.user_output as SU  # noqa: N812
import torch
from _utils import ACCEL, DEVICES, device_dtype
from libpysal.graph import Graph

from torchspreg import RasterWeights, SparseWeights
from torchspreg import regimes as R  # noqa: N812

RTOL = 1e-10  # issue #27: names, counts and Chow statistics
STRUCT = (
    "row_standardized",
    "symmetric_pattern",
    "symmetrizable",
    "n_unit",
    "n_negunit",
    "n_isolates",
)
TRACES = ("s0", "s1", "trace_w2", "trace_wtw", "trace_wtww", "frob_wtw")
FORMS = ("w*w", "w*wt", "wtw*w", "wtw*wtw")

DATA = {
    "columbus": ("HOVAL", ["INC", "CRIME"], "NSA", "contiguity"),
    "baltim": ("PRICE", ["NROOM", "AGE", "SQFT"], "CITCOU", "knn"),
}


def _load(name, transform="r"):
    yv, xv, rv, kind = DATA[name]
    gdf = gpd.read_file(libpysal.examples.get_path(f"{name}.shp"))
    if kind == "contiguity":
        g = Graph.build_contiguity(gdf, rook=False)
    else:
        g = Graph.build_knn(gdf, k=4)
    w = g.to_W()  # binary, transform "O"
    w.transform = transform  # a libpysal transform, as spreg's examples set it
    return SimpleNamespace(
        y=gdf[[yv]].to_numpy(float, copy=True),
        x=gdf[xv].to_numpy(float, copy=True),
        name_x=xv,
        regimes=gdf[rv].tolist(),
        w=w,
        gdf=gdf,
    )


def _dense(op):
    return op.to_scipy().toarray()


def _quiet(cls, *args, **kw):
    """A spreg fit without its (expected) warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(*args, **kw)


# ===========================================================================
# #26: regime-restricted weights
# ===========================================================================
@pytest.mark.parametrize("transform", ["r", "o", "b"])
@pytest.mark.parametrize("name", ["columbus", "baltim"])
def test_w_regimes_match_libpysal(name, transform):
    d = _load(name, transform)
    rs = SR._get_regimes_set(d.regimes)
    ref, ref_ids, ref_warn = _quiet(SR.w_regimes, d.w, d.regimes, rs, get_ids=True)
    ours, ids, warn = R.w_regimes(d.w, d.regimes, rs, get_ids=True)
    assert warn == ref_warn
    for r in rs:
        np.testing.assert_array_equal(ids[r], ref_ids[r])
        np.testing.assert_allclose(_dense(ours[r]), ref[r].sparse.toarray(), rtol=1e-12)
        one, one_warn = R.w_regime(d.w, ids[r], r)
        _, ref_one_warn = _quiet(SR.w_regime, d.w, ref_ids[r], r)
        np.testing.assert_allclose(_dense(one), _dense(ours[r]), rtol=1e-12)
        assert one_warn == ref_one_warn
    union = R.w_regimes_union(d.w, ours, rs)
    ref_union = _quiet(SR.w_regimes_union, d.w, ref, rs).sparse.toarray()
    np.testing.assert_allclose(_dense(union), ref_union, rtol=1e-12)
    if transform == "r":
        # row-constant weights: restrict renormalizes to the same matrix
        op = SparseWeights(d.w.sparse)
        restricted = _dense(op.restrict(d.regimes))
        np.testing.assert_allclose(restricted, ref_union, rtol=1e-12)
        # operator input reads the transform from row standardization
        ours_op, _, _ = R.w_regimes(op, d.regimes, rs)
        for r in rs:
            np.testing.assert_allclose(
                _dense(ours_op[r]), ref[r].sparse.toarray(), rtol=1e-12
            )


def test_w_regime_islands_and_min_n():
    d = _load("columbus")
    rs, index = R.regime_index(d.regimes)
    ids = np.flatnonzero(index == 1)
    sub, warn = R.w_regime(d.w, ids, rs[1])
    assert warn == "The regimes operation resulted in islands for regime 1."
    assert sub.n_isolates == int((np.diff(sub.to_scipy().indptr) == 0).sum()) > 0
    with pytest.raises(ValueError, match="less observations than variables"):
        R.w_regime(d.w, ids, rs[1], min_n=len(ids) + 1)
    with pytest.raises(ValueError, match="transform"):
        R.restrict(d.w, d.regimes, transform="v")


@pytest.mark.parametrize("device", DEVICES)
def test_restrict_sparse(device):
    d = _load("baltim")
    dtype = device_dtype(device)
    W = d.w.sparse.tocsr()
    lab = np.asarray(d.regimes)
    same = lab[:, None] == lab[None, :]
    kept = W.toarray() * same
    op = SparseWeights(W, device, dtype)
    for t, ref in (
        ("o", kept),
        ("b", (kept != 0).astype(float)),
        ("r", kept / np.maximum(kept.sum(1, keepdims=True), 1e-300)),
    ):
        r = op.restrict(lab, transform=t)
        assert r.device == op.device and r.dtype == dtype
        np.testing.assert_allclose(_dense(r), ref, rtol=1e-12, atol=0)
        X = torch.from_numpy(np.random.default_rng(0).normal(size=(op.n, 2)))
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        got = r.matmat(X.to(device, dtype)).cpu().double().numpy()
        np.testing.assert_allclose(got, ref @ X.numpy(), atol=tol)


def _check_raster(op, rng, tol=1e-12):
    """Every structure fact, trace, form and product equals the CSR equivalent."""
    sw = SparseWeights(op.to_scipy())
    for key in STRUCT:
        assert getattr(op, key) == getattr(sw, key), key
    for name in TRACES:
        assert getattr(op, name) == pytest.approx(getattr(sw, name), rel=tol), name
    np.testing.assert_allclose(np.asarray(op.diag_wtw), np.asarray(sw.diag_wtw))
    e = torch.from_numpy(rng.normal(size=op.n))
    for kind in FORMS:
        assert float(op.hadamard_form(e, kind)) == pytest.approx(
            float(sw.hadamard_form(e, kind)), rel=tol
        ), kind
    X = torch.from_numpy(rng.normal(size=(op.n, 3)))
    torch.testing.assert_close(op.matmat(X), sw.matmat(X), rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(op.rmatmat(X), sw.rmatmat(X), rtol=1e-13, atol=1e-13)
    return sw


@pytest.mark.parametrize("contiguity", ["queen", "rook"])
def test_raster_restrict_irregular(contiguity):
    rng = np.random.default_rng(1)
    mask = rng.random((23, 31)) > 0.15
    lab = rng.integers(0, 3, (23, 31))
    lab[:, :10] = 7
    full = RasterWeights(mask, contiguity)
    op = full.restrict(lab)  # a grid of labels
    assert isinstance(op, R.RegimeRasterWeights)
    assert op.n_isolates > 0 and op.n_unit > 0
    _check_raster(op, rng)
    # equal to the masked CSR of the unrestricted raster
    ref = R.restrict(SparseWeights(full.to_scipy()), lab[mask])
    np.testing.assert_allclose(_dense(op), _dense(ref), rtol=1e-15)
    # restricting again intersects the blocks
    lab2 = rng.integers(0, 2, mask.sum())
    twice = op.restrict(lab2)
    ref2 = R.restrict(ref, lab[mask] * 2 + lab2)
    np.testing.assert_allclose(_dense(twice), _dense(ref2), rtol=1e-15)
    with pytest.raises(ValueError, match="transform='r'"):
        full.restrict(lab, transform="b")


@pytest.mark.parametrize("contiguity", ["queen", "rook"])
def test_raster_w_regimes(contiguity):
    rng = np.random.default_rng(2)
    mask = rng.random((12, 15)) > 0.1
    full = RasterWeights(mask, contiguity)
    lab = rng.integers(0, 3, full.n)
    rs = [0, 1, 2]
    ours, _, warn = R.w_regimes(full, lab, rs)
    ref, _, ref_warn = R.w_regimes(SparseWeights(full.to_scipy()), lab, rs)
    assert warn == ref_warn
    for r in rs:
        assert isinstance(ours[r], RasterWeights)
        np.testing.assert_allclose(_dense(ours[r]), _dense(ref[r]), rtol=1e-15)
    union = R.w_regimes_union(full, ours, rs)
    np.testing.assert_allclose(_dense(union), _dense(full.restrict(lab)), rtol=1e-15)


@pytest.mark.parametrize("device", ACCEL)
def test_raster_restrict_device(device):
    rng = np.random.default_rng(3)
    mask = rng.random((20, 25)) > 0.1
    lab = rng.integers(0, 4, (20, 25))
    cpu = RasterWeights(mask, "queen").restrict(lab)
    dev = cpu.to(device, torch.float32)
    X = torch.from_numpy(rng.normal(size=(cpu.n, 2)))
    got = dev.matmat(X.to(device, torch.float32)).cpu().double()
    torch.testing.assert_close(got, cpu.matmat(X), rtol=1e-5, atol=1e-5)
    e = X[:, 0]
    assert float(dev.hadamard_form(e.to(device, torch.float32), "wtw*w")) == (
        pytest.approx(float(cpu.hadamard_form(e, "wtw*w")), rel=1e-4)
    )


@pytest.mark.slow
@pytest.mark.parametrize("contiguity", ["queen", "rook"])
def test_raster_restrict_1000(contiguity):
    lab = np.zeros((1000, 1000), dtype=int)
    lab[:500, 500:], lab[500:, :500], lab[500:, 500:] = 1, 2, 3
    op = RasterWeights(np.ones((1000, 1000), bool), contiguity).restrict(lab)
    sw = SparseWeights(op.to_scipy())
    for key in STRUCT:
        assert getattr(op, key) == getattr(sw, key), key
    assert op.n_unit == 4 and op.n_isolates == 0
    assert op.trace_w2 == pytest.approx(sw.trace_w2, rel=1e-12)


# ===========================================================================
# #27: the implicit regime design
# ===========================================================================
def _c2r(k):
    return ["all", [True, False] + [True] * (k - 2), [False] + [True] * (k - 1)]


def _assert_rel(a, b, rtol=RTOL):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol)


def _assert_vm(a, b):
    """Covariances: rtol, plus an atol for small off-diagonal entries."""
    b = np.asarray(b, float)
    atol = 1e-13 * np.abs(np.diag(b)).max()
    np.testing.assert_allclose(np.asarray(a, float), b, rtol=RTOL, atol=atol)


@pytest.mark.parametrize("regime_err_sep", [False, True])
@pytest.mark.parametrize("c2r_i", [0, 1, 2])
@pytest.mark.parametrize("constant_regi", ["one", "many"])
@pytest.mark.parametrize("name", ["columbus", "baltim"])
def test_ols_regimes_parity(name, constant_regi, c2r_i, regime_err_sep):
    d = _load(name)
    c2r = _c2r(len(d.name_x))[c2r_i]
    ref = _quiet(
        spreg.OLS_Regimes,
        d.y,
        d.x,
        d.regimes,
        constant_regi=constant_regi,
        cols2regi=c2r,
        regime_err_sep=regime_err_sep,
        name_x=d.name_x,
        nonspat_diag=False,
    )
    design = R.RegimeDesign(
        d.regimes, len(d.name_x), constant_regi, c2r, name_x=d.name_x
    )
    fit = R.regime_ols(d.y, d.x, design, regime_err_sep=regime_err_sep)
    assert design.name_x == ref.name_x
    assert (fit.kr, fit.kf, fit.kryd, fit.nr) == (ref.kr, ref.kf, ref.kryd, ref.nr)
    chow = R.Chow(fit)
    _assert_rel(chow.joint, ref.chow.joint)
    _assert_rel(chow.regi, ref.chow.regi)
    _assert_rel(fit.betas, ref.betas)
    _assert_vm(fit.vm, ref.vm)
    # residuals near zero: absolute tolerance on the scale of y
    np.testing.assert_allclose(fit.u, ref.u, rtol=0, atol=1e-10 * np.abs(d.y).max())
    if fit.method == "separate":
        for r in design.regimes_set:
            _assert_vm(fit.multi[r].vm, ref.multi[r].vm)
            assert fit.multi[r].name_x == ref.multi[r].name_x
        stacked = R.stack_multi(fit.multi, design.regimes_set, design.index)
        np.testing.assert_array_equal(stacked["betas"], fit.betas)
        np.testing.assert_array_equal(stacked["u"], fit.u)
    else:
        _assert_rel(fit.sig2, ref.sig2)
    if not regime_err_sep:
        assert fit.method == "pooled"
    elif constant_regi == "many" and c2r_i == 0:
        assert fit.method == "separate"
    else:
        assert fit.method == "groupwise"


@pytest.mark.parametrize("c2r", ["all", [True, False], [False, True]])
@pytest.mark.parametrize("constant_regi", ["one", "many"])
def test_design_with_yend(constant_regi, c2r):
    d = _load("columbus")
    gdf = d.gdf
    x, yend, q = (gdf[[c]].to_numpy(float) for c in ("INC", "CRIME", "DISCBD"))
    ref = _quiet(
        spreg.TSLS_Regimes,
        d.y,
        x,
        yend,
        q,
        d.regimes,
        constant_regi=constant_regi,
        cols2regi=c2r,
        regime_err_sep=False,
        name_x=["INC"],
        name_yend=["CRIME"],
        name_q=["DISCBD"],
    )
    des = R.RegimeDesign(
        d.regimes, 1, constant_regi, c2r, ["INC"], k_yend=1, name_yend=["CRIME"]
    )
    assert (des.name_x, des.name_yend) == (ref.name_x, ref.name_yend)
    assert (des.kr, des.kf, des.kryd, des.nr) == (ref.kr, ref.kf, ref.kryd, ref.nr)
    chow = R.Chow(ref)  # the per-variable restrictions of a kryd > 0 design
    _assert_rel(chow.joint, ref.chow.joint)
    _assert_rel(chow.regi, ref.chow.regi)
    # types and regime tags as spreg's Regimes_Frame
    frame = SimpleNamespace(regimes_set=des.regimes_set)
    flags = SR.check_cols2regi(constant_regi, c2r, x, yend=yend, add_cons=False)
    _, nx, tx, rx = SR.Regimes_Frame.__init__(
        frame, x, d.regimes, constant_regi, list(flags), ["INC"], rlist=True
    )
    _, ny, ty, ry = SR.Regimes_Frame.__init__(
        frame, yend, d.regimes, None, list(flags), ["CRIME"], yend=True, rlist=True
    )
    assert des.names == nx + ny and des.var_types == tx + ty and des.rlist == rx + ry
    # the implicit design is spreg's sparse one
    Z = des.columns(x, yend)
    xsp = SR.regimeX_setup(
        np.hstack([np.ones((des.n, 1)), x]),
        d.regimes,
        [constant_regi == "many", flags[0]],
        des.regimes_set,
    )
    ysp = SR.regimeX_setup(yend, d.regimes, flags[1:], des.regimes_set)
    full = np.hstack([xsp.toarray(), ysp.toarray()])
    np.testing.assert_array_equal(des.expand(Z).toarray(), full)
    seg = des.segment_gram(Z, d.y)
    np.testing.assert_allclose(des.gram(seg), full.T @ full, rtol=1e-13)
    np.testing.assert_allclose(des.cross(seg), full.T @ d.y[:, 0], rtol=1e-13)
    b = np.random.default_rng(0).normal(size=des.K)
    np.testing.assert_allclose(des.predict(Z, b).numpy(), full @ b, rtol=1e-13)


@pytest.mark.parametrize(
    ("cls", "kw"),
    [
        (spreg.GM_Error_Regimes, {"regime_err_sep": True}),  # lambda not in vm
        (spreg.GM_Error_Regimes, {"regime_err_sep": False}),  # global lambda
        (spreg.GM_Lag_Regimes, {"regime_lag_sep": True, "regime_err_sep": True}),
    ],
)
def test_chow_spatial_separate(cls, kw):
    d = _load("columbus")
    ref = _quiet(cls, d.y, d.x, d.regimes, w=d.w, **kw)
    chow = R.Chow(ref)
    _assert_rel(chow.joint, ref.chow.joint)
    _assert_rel(chow.regi, ref.chow.regi)
    joint, regi = R.chow_test(ref.kr, ref.kf, ref.kryd, ref.nr, ref.betas, ref.vm)
    ref_joint, ref_regi = SR._chow_run(
        ref.kr, ref.kf, ref.kryd, ref.nr, ref.betas, ref.vm
    )
    _assert_rel(joint, ref_joint)
    _assert_rel(regi, ref_regi)


def test_wald_nonzero_q():
    rng = np.random.default_rng(4)
    k = 5
    A = rng.normal(size=(k, k))
    vm = A @ A.T + k * np.eye(k)
    betas = rng.normal(size=(k, 1))
    r = rng.normal(size=(2, k))
    q = np.array([[0.3], [-1.2]])
    d = r @ betas - q
    w = (d.T @ np.linalg.inv(r @ vm @ r.T) @ d).item()
    reg = SimpleNamespace(betas=betas, vm=vm)
    out = R.Wald(reg, r, q)
    assert out.w == pytest.approx(w, rel=1e-12)
    assert out.pvalue == pytest.approx(float(np.exp(-w / 2)), rel=1e-10)  # chi2(2)
    assert R.wald_test(betas, r, q.ravel(), vm)[0] == pytest.approx(w, rel=1e-12)
    zero = R.Wald(reg, r)
    ref = SR.Wald(reg, r)  # spreg accepts q only when omitted
    assert zero.w == pytest.approx(ref.w, rel=1e-12)


@pytest.mark.parametrize(("kr", "kf", "kryd", "nr"), [(3, 0, 0, 2), (2, 2, 1, 4)])
def test_build_r(kr, kf, kryd, nr):
    np.testing.assert_array_equal(R.buildR(kr, kf, nr), SR.buildR(kr, kf, nr))
    for v in range(kr):
        np.testing.assert_array_equal(
            R.buildR1var(v, kr, kf, kryd, nr), SR.buildR1var(v, kr, kf, kryd, nr)
        )


def test_check_const_regi_and_separate_fit():
    d = _load("baltim")
    rs, index = R.regime_index(d.regimes)
    x = np.hstack([d.x, np.where(index == 0, 1.0, d.x[:, 0] + 1)[:, None]])
    names = [*d.name_x, "DUMMY"]
    stub = SimpleNamespace(regimes_set=rs)
    ids = {r: list(np.flatnonzero(index == k)) for k, r in enumerate(rs)}
    ref_x, ref_names = SR.check_const_regi(stub, x, names, ids)
    out, out_names, warn = R.check_const_regi(x, names, index, rs)
    np.testing.assert_array_equal(out, ref_x)
    assert out_names == ref_names and stub.warning == f"Warning: {warn}\n"
    out_t, _, _ = R.check_const_regi(torch.from_numpy(x), names, index, rs)
    np.testing.assert_array_equal(out_t.numpy(), ref_x)
    # the separate fit drops it, as spreg's OLS_Regimes
    ref = _quiet(spreg.OLS_Regimes, d.y, x, d.regimes, name_x=names)
    fit = R.regime_ols(
        d.y, x, R.RegimeDesign(d.regimes, 4, name_x=names), regime_err_sep=True
    )
    assert fit.method == "separate" and fit.warn == warn
    assert fit.design.name_x == ref.name_x
    _assert_rel(fit.betas, ref.betas)
    _assert_rel(R.Chow(fit).joint, ref.chow.joint)


def test_labels_and_checks():
    assert R.regime_index([2.0, 1.0, 2.0])[0] == SR._get_regimes_set([2.0, 1.0, 2.0])
    tags = ["b", "a", "c", "a"]
    rs, index = R.regime_index(tags)
    assert rs == SR._get_regimes_set(tags)
    assert [rs[i] for i in index] == tags
    rs2, index2 = R.regime_index(tags, ["c", "b", "a"])
    assert [rs2[i] for i in index2] == tags
    with pytest.raises(ValueError, match="not in regimes_set"):
        R.regime_index(tags, ["a", "b"])
    x, yend = np.ones((4, 2)), np.ones((4, 1))
    for cr in ("one", "many"):
        for c2r in ("all", [True, False, True]):
            assert R.check_cols2regi(cr, c2r, x, yend) == SR.check_cols2regi(
                cr, c2r, x, yend
            )
    with pytest.raises(ValueError, match="cols2regi"):
        R.check_cols2regi("one", [True], x)
    with pytest.raises(ValueError, match="At least 2 regimes"):
        R.check_regimes([1], 10, 2)
    with pytest.raises(ValueError, match="enough observations"):
        R.check_regimes([1, 2], 5, 2)
    for args in (("many", "all", True), ("one", "all", True), ("many", "all", False)):
        assert R.check_regi_args(*args) == SU.check_regi_args(*args)
    reg, name = R.check_reg_list(np.array(tags), None, 4)
    assert list(reg) == tags and name is None
    with pytest.raises(ValueError, match="same number"):
        R.check_reg_list(tags, None, 5)
    with pytest.raises(TypeError):
        R.check_reg_list("abcd", None, 4)


# ===========================================================================
# segment Grams on the device
# ===========================================================================
@pytest.mark.parametrize("device", DEVICES)
def test_segment_gram(device):
    rng = np.random.default_rng(5)
    n, p, nr = 5000, 4, 7
    X, y = rng.normal(size=(n, p)), rng.normal(size=n)
    idx = rng.integers(0, nr, n)
    dtype = device_dtype(device)
    seg = R.segment_gram(
        torch.from_numpy(X).to(device, dtype),
        torch.from_numpy(idx).to(device),
        nr,
        torch.from_numpy(y).to(device, dtype),
    )
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    for r in range(nr):
        s = idx == r
        np.testing.assert_allclose(seg.xtx[r], X[s].T @ X[s], rtol=tol, atol=tol * n)
        np.testing.assert_allclose(seg.xty[r], X[s].T @ y[s], rtol=tol, atol=tol * n)
        assert seg.yty[r] == pytest.approx(y[s] @ y[s], rel=tol)
        assert seg.counts[r] == s.sum()
    with pytest.raises(ValueError, match="index must lie"):
        R.segment_gram(X, idx, nr - 1)
    with pytest.raises(ValueError, match="index must lie"):
        R.segment_gram(X, np.where(idx == 0, -1, idx), nr)


@pytest.mark.parametrize("device", ACCEL)
def test_regime_ols_device(device):
    d = _load("baltim")
    design = R.RegimeDesign(d.regimes, 3, "many", [True, False, True], d.name_x)
    cpu = R.regime_ols(d.y, d.x, design)
    dev = R.regime_ols(
        torch.from_numpy(d.y).to(device, torch.float32),
        torch.from_numpy(d.x).to(device, torch.float32),
        design,
    )
    np.testing.assert_allclose(dev.betas, cpu.betas, rtol=1e-3)
    assert R.Chow(dev).joint[0] == pytest.approx(R.Chow(cpu).joint[0], rel=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_segment_gram_1e7(device):
    n, nr = 10**7, 1000
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, nr, (n,), generator=g)
    X = torch.randn(n, 3, generator=g, dtype=torch.float64)
    y = X.sum(1)
    dtype = device_dtype(device)
    seg = R.segment_gram(X.to(device, dtype), idx.to(device), nr, y.to(device, dtype))
    Xn, ix = X.numpy(), idx.numpy()
    ref = np.stack(
        [
            np.stack([np.bincount(ix, Xn[:, a] * Xn[:, b], nr) for b in range(3)], 1)
            for a in range(3)
        ],
        1,
    )
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert np.abs(seg.xtx - ref).max() <= tol * np.abs(ref).max()
    atol = 3 * tol * np.abs(ref).max()  # y = X.sum(1)
    np.testing.assert_allclose(seg.xty, ref.sum(2), rtol=0, atol=atol)
    np.testing.assert_array_equal(seg.counts, np.bincount(ix, minlength=nr))
