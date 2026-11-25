import math

import numpy as np
import pytest
import scipy.linalg
import spreg.dgp as sd
import torch
from _utils import ACCEL

from torchspreg import RasterWeights, SparseWeights, as_operator
from torchspreg import dgp as td

RTOL = 1e-8
# spreg's power expansion stops when the increment norm drops below 1e-10
ATOL = 1e-10


def _np(t):
    return t.detach().cpu().numpy()


@pytest.fixture
def data(columbus):
    rng = np.random.default_rng(7)
    n = columbus["w"].n
    x = rng.standard_normal((n, 2))
    u = rng.standard_normal((n, 1))
    xb = sd.make_xb(x, [1.0, 2.0, -1.0])
    wxg = sd.make_wxg(sd.make_wx(x, columbus["w"]), [0.5, -0.3])
    return {"w": columbus["w"], "x": x, "u": u, "xb": xb, "wxg": wxg}


# --- deterministic transforms equal spreg.dgp on columbus (queen) ------------


@pytest.mark.parametrize("o", [1, 3])
def test_make_wx(data, o):
    ref = sd.make_wx(data["x"], data["w"], o=o)
    np.testing.assert_allclose(_np(td.make_wx(data["x"], data["w"], o=o)), ref, RTOL)


def test_make_xb_wxg(data):
    x, wx = data["x"], sd.make_wx(data["x"], data["w"])
    np.testing.assert_allclose(_np(td.make_xb(x, [1, 2, -1])), data["xb"], RTOL)
    np.testing.assert_allclose(_np(td.make_wxg(wx, [0.5, -0.3])), data["wxg"], RTOL)
    wx1 = wx[:, :1]
    for gamma in (2.0, [2, 4]):  # one column: spreg broadcasts gamma
        ref = sd.make_wxg(wx1, gamma)
        np.testing.assert_allclose(_np(td.make_wxg(wx1, gamma)), ref, RTOL)


@pytest.mark.parametrize("lam", [-0.7, 0.6, 0.9])
@pytest.mark.parametrize("imethod", ["power_exp", "true_inv"])
@pytest.mark.parametrize("model", ["sar", "ma"])
def test_error_models(data, imethod, model, lam):
    u, xb, wxg, w = data["u"], data["xb"], data["wxg"], data["w"]
    kw = {"lam": lam, "model": model, "imethod": imethod}
    pairs = [
        (td.dgp_errproc(u, w, **kw), sd.dgp_errproc(u, w, **kw)),
        (td.dgp_sperror(u, xb, w, **kw), sd.dgp_sperror(u, xb, w, **kw)),
        (td.dgp_slxerror(u, xb, wxg, w, **kw), sd.dgp_slxerror(u, xb, wxg, w, **kw)),
        (
            td.dgp_lagerr(u, xb, w, rho=-0.4, **kw),
            sd.dgp_lagerr(u, xb, w, rho=-0.4, **kw),
        ),
        (
            td.dgp_gns(u, xb, wxg, w, rho=0.7, **kw),
            sd.dgp_gns(u, xb, wxg, w, rho=0.7, **kw),
        ),
    ]
    for out, ref in pairs:
        np.testing.assert_allclose(_np(out), ref, RTOL, ATOL)


@pytest.mark.parametrize("imethod", ["power_exp", "true_inv"])
@pytest.mark.parametrize("rho", [-0.7, 0.5, 0.9])
def test_lag_models(data, imethod, rho):
    u, xb, wxg, w = data["u"], data["xb"], data["wxg"], data["w"]
    kw = {"rho": rho, "imethod": imethod}
    out = td.dgp_lag(u, xb, w, **kw)
    np.testing.assert_allclose(_np(out), sd.dgp_lag(u, xb, w, **kw), RTOL, ATOL)
    out = td.dgp_spdurbin(u, xb, wxg, w, **kw)
    ref = sd.dgp_spdurbin(u, xb, wxg, w, **kw)
    np.testing.assert_allclose(_np(out), ref, RTOL, ATOL)


def test_nonspatial_and_binary(data):
    u, xb, wxg, w = data["u"], data["xb"], data["wxg"], data["w"]
    np.testing.assert_allclose(_np(td.dgp_ols(u, xb)), sd.dgp_ols(u, xb), RTOL)
    np.testing.assert_allclose(_np(td.dgp_slx(u, xb, wxg)), sd.dgp_slx(u, xb, wxg))
    for out, ref in [
        (td.dgp_probit(u, xb), sd.dgp_probit(u, xb)),
        (td.make_bin(xb), sd.make_bin(xb)),
        (td.dgp_slx(u, xb, wxg, ybin=True), sd.dgp_slx(u, xb, wxg, ybin=True)),
        (td.dgp_lag(u, xb, w, ybin=True), sd.dgp_lag(u, xb, w, ybin=True)),
        (td.dgp_gns(u, xb, wxg, w, ybin=True), sd.dgp_gns(u, xb, wxg, w, ybin=True)),
    ]:
        assert out.dtype == torch.int64
        np.testing.assert_array_equal(_np(out), ref)


def test_heteroskedastic(data):
    u, n = data["u"], data["u"].shape[0]
    v = td.make_vmult(n)
    np.testing.assert_allclose(_np(v), sd.make_vmult(n), RTOL)
    np.testing.assert_allclose(_np(td.make_heterror(u, v)), sd.make_heterror(u, _np(v)))
    groups = {"method": "group", "vlow": [20, 29], "vup": [1, 3]}
    np.testing.assert_array_equal(
        _np(td.make_vmult(n, **groups)), sd.make_vmult(n, **groups)
    )


# --- MESS --------------------------------------------------------------------


@pytest.mark.parametrize("rho", [-0.9, 0.3, 0.5, 0.95])
def test_mess_equals_expm(data, rho):
    u, xb, w = data["u"], data["xb"], data["w"]
    W = w.sparse.toarray()
    ref = scipy.linalg.expm(-math.log(1 - rho) * W) @ (xb + u)
    out = _np(td.dgp_mess(u, xb, w, rho=rho))
    np.testing.assert_allclose(out, ref, rtol=1e-10)
    np.testing.assert_allclose(out, sd.dgp_mess(u, xb, w, rho=rho), rtol=1e-10)


def test_mess_binary_weights(data):
    # not row-standardized: the infinity norm sets the number of scaling steps
    A = (data["w"].sparse > 0).astype(float)
    op = SparseWeights(A)
    ref = scipy.linalg.expm(-math.log(0.4) * A.toarray()) @ data["u"]
    with pytest.warns(UserWarning, match="row-standardized"):
        out = td.dgp_mess(data["u"], 0 * data["u"], op, rho=0.6)
    np.testing.assert_allclose(_np(out), ref, 1e-10)


# --- random draws --------------------------------------------------------------


@pytest.mark.parametrize("method", ["normal", "laplace", "cauchy", "lognormal"])
def test_make_error_numpy_stream(method):
    a = td.make_error(np.random.default_rng(3), 50, 0.5, 2.0, method)
    b = sd.make_error(np.random.default_rng(3), 50, 0.5, 2.0, method)
    np.testing.assert_array_equal(_np(a), b)


@pytest.mark.parametrize("method", ["uniform", "normal", "bivnormal"])
def test_make_x_numpy_stream(method):
    kw = {"mu": [1.0, -2.0], "varu": [2.0, 0.5], "cor": 0.4, "method": method}
    a = td.make_x(np.random.default_rng(3), 50, **kw)
    np.testing.assert_array_equal(_np(a), sd.make_x(np.random.default_rng(3), 50, **kw))
    a = td.make_vmult(50, "uniform", [1], [3], np.random.default_rng(3))
    b = sd.make_vmult(50, "uniform", [1], [3], np.random.default_rng(3))
    np.testing.assert_array_equal(_np(a), b)


N_MOM = 400_000


def _close(est, target, se):
    assert abs(est - target) < 5 * se, (est, target, se)


@pytest.mark.parametrize("method", ["normal", "laplace"])
def test_error_moments(method):
    u = _np(td.make_error(0, N_MOM, mu=1.5, varu=2.0, method=method)).ravel()
    _close(u.mean(), 1.5, math.sqrt(2.0 / N_MOM))
    kurt = 3.0 if method == "normal" else 6.0
    _close(u.var(), 2.0, 2.0 * math.sqrt((kurt - 1) / N_MOM))


def test_error_moments_cauchy_lognormal():
    c = _np(td.make_error(1, N_MOM, method="cauchy")).ravel()
    q = np.quantile(c, [0.25, 0.5, 0.75])
    np.testing.assert_allclose(q, [-1, 0, 1], atol=0.02)
    z = np.log(_np(td.make_error(2, N_MOM, mu=0.3, varu=0.5, method="lognormal")))
    _close(z.mean(), 0.3, math.sqrt(0.5 / N_MOM))
    _close(z.var(), 0.5, 0.5 * math.sqrt(2 / N_MOM))


def test_x_moments():
    x = _np(td.make_x(3, N_MOM, mu=[0, 0], varu=[1 / 12, 3.0]))
    _close(x[:, 0].mean(), 0.5, math.sqrt(1 / 12 / N_MOM))
    _close(x[:, 1].var(), 3.0, 3.0 * math.sqrt(0.8 / N_MOM))
    assert x.min() >= 0 and x[:, 0].max() < 1
    x = _np(td.make_x(4, N_MOM, mu=[1, -1], varu=[2.0, 0.5], method="normal"))
    _close(x[:, 0].mean(), 1, math.sqrt(2 / N_MOM))
    _close(x[:, 1].var(), 0.5, 0.5 * math.sqrt(2 / N_MOM))
    x = _np(
        td.make_x(5, N_MOM, mu=[1, 2], varu=[2.0, 0.5], cor=-0.6, method="bivnormal")
    )
    np.testing.assert_allclose(np.cov(x.T), [[2.0, -0.6], [-0.6, 0.5]], atol=0.02)
    np.testing.assert_allclose(x.mean(0), [1, 2], atol=0.01)
    v = _np(td.make_vmult(N_MOM, "uniform", [1], [4], rng=6))
    _close(v.mean(), 2.5, math.sqrt(0.75 / N_MOM))


def test_seeds_and_reps():
    a = td.make_error(11, 100, reps=4)
    assert a.shape == (100, 4)
    assert torch.equal(a, td.make_error(torch.Generator().manual_seed(11), 100, reps=4))
    assert not torch.equal(a, td.make_error(12, 100, reps=4))
    assert td.make_error(11, 100).shape == (100, 1)


def test_batches_are_replications(data):
    w, xb, wxg = data["w"], data["xb"], data["wxg"]
    U = td.make_error(0, w.n, reps=3)
    for f, args in [
        (td.dgp_lag, (xb, w)),
        (td.dgp_gns, (xb, wxg, w)),
        (td.dgp_mess, (xb, w)),
        (td.dgp_probit, (xb,)),
    ]:
        Y = f(U, *args)
        assert Y.shape == (w.n, 3)
        for r in range(3):
            torch.testing.assert_close(Y[:, r : r + 1], f(U[:, r], *args))


def test_operator_and_tensor_inputs(data):
    op = as_operator(data["w"])
    u, xb = torch.from_numpy(data["u"]), torch.from_numpy(data["xb"]).ravel()
    ref = sd.dgp_lag(data["u"], data["xb"], data["w"])
    np.testing.assert_allclose(_np(td.dgp_lag(u, xb, op)), ref, RTOL, ATOL)
    out = td.dgp_lag(u.float(), xb.float(), data["w"])
    assert out.dtype == torch.float32


def test_errors(data):
    u, xb, w = data["u"], data["xb"], data["w"]
    with pytest.raises(ValueError, match="dimension"):
        td.dgp_ols(u, xb[:-1])
    with pytest.raises(ValueError, match="weights"):
        td.dgp_lag(u[:-1], xb[:-1], w)
    with pytest.raises(ValueError, match="model"):
        td.dgp_sperror(u, xb, w, model="car")
    with pytest.raises(ValueError):
        td.make_error(0, 5, method="t")
    with pytest.raises(ValueError):
        td.make_x(0, 5, mu=[0, 1], varu=[1])
    with pytest.raises(ValueError):
        td.make_x(0, 5, mu=[0], varu=[1], method="bivnormal")
    with pytest.raises(ValueError):
        td.make_xb(data["x"], [1, 2])
    with pytest.raises(ValueError):
        td.make_vmult(5, "uniform")
    with pytest.raises(ValueError):
        td.make_vmult(5, "group", vlow=[2, 2], vup=[1, 2])
    with pytest.raises(ValueError):
        td.dgp_mess(u, xb, w, rho=1.0)
    with pytest.raises(TypeError):
        td.make_error("seed", 5)
    with pytest.raises(ValueError, match="model"):
        td.dgp_errproc(u, w, model="car")


@pytest.mark.parametrize("device", ACCEL)
def test_device_generator_rejected(device):
    with pytest.raises(ValueError, match="CPU"):
        td.make_error(torch.Generator(device=device), 5)


# --- devices and scale -----------------------------------------------------------


@pytest.mark.parametrize("device", ACCEL)
def test_same_data_on_every_device(data, device):
    a = td.make_error(9, 200, reps=2, device=device, dtype=torch.float32)
    assert a.device.type == device
    torch.testing.assert_close(a.cpu(), td.make_error(9, 200, reps=2).float())
    op = as_operator(data["w"], device=device, dtype=torch.float32)
    y = td.dgp_gns(data["u"], data["xb"], data["wxg"], op)
    assert y.device.type == device
    ref = sd.dgp_gns(data["u"], data["xb"], data["wxg"], data["w"])
    np.testing.assert_allclose(_np(y), ref, rtol=1e-4, atol=1e-4)
    y = td.dgp_mess(data["u"], data["xb"], op, rho=0.8)
    ref = sd.dgp_mess(data["u"], data["xb"], data["w"], rho=0.8)
    np.testing.assert_allclose(_np(y), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", *ACCEL])
def test_scale_raster(device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = 1e-9 if device == "cpu" else 1e-4
    op = RasterWeights(np.ones((1000, 1000), bool), "queen", device, dtype)
    x = td.make_x(
        0, op.n, mu=[0, 0], varu=[1, 1], method="normal", device=device, dtype=dtype
    )
    xb = td.make_xb(x, [1.0, 2.0, -1.0])
    u = td.make_error(1, op.n, reps=2, device=device, dtype=dtype)
    y = td.dgp_lag(u, xb, op, rho=0.7)
    assert y.shape == (op.n, 2) and y.device.type == device
    resid = y - 0.7 * op.matmat(y) - (xb + u)
    assert resid.abs().max().item() < tol * y.abs().max().item()
    alpha = math.log(1 - 0.7)
    y = td.dgp_mess(u, xb, op, rho=0.7)  # e^{-alpha W} v; undo with e^{alpha W}
    back = td._expm_action(op, alpha, y)
    assert (back - (xb + u)).abs().max().item() < tol * y.abs().max().item()
