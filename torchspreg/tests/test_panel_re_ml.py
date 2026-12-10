"""Random-effects spatial panel ML (issue #41): ML_LagRE, ML_ErrorRE, the
deprecated Panel_RE_Lag / Panel_RE_Error and panel_Hausman against spreg."""

import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
import scipy.sparse as sp
import test_panel_ml
import torch
from _nospreg import getsource
from _parity import (
    CLOSED_RTOL,
    ITER,
    ITER_PARAM,
    ITER_RTOL,
    ITER_VEC,
    LOGLL,
    assert_attribute_parity,
    assert_p_close,
    assert_spreg_parity,
)
from _utils import ACCEL, ncovr_path
from scipy.optimize import minimize

import torchspreg
import torchspreg.panel_re_ml as RE  # noqa: N812
from torchspreg import panel_Hausman

#: fixtures shared with the fixed-effects tests
ncovr, cpanel = test_panel_ml.ncovr, test_panel_ml.cpanel

#: iterative fits (_parity.DEFAULT_TOL) plus spreg's information matrices
TOL = {
    "varb": ITER,
    # ML_LagRE's y and x are quasi-demeaned with the iterated phi
    "y": ITER_VEC,
    "x": ITER_VEC,
}
#: compared separately: spreg's 'full' multipliers are np.float64, ours float
SKIP = ("sp_multipliers",)
#: spreg.panel_re calls scipy.sparse.kron on NumPy arrays (scipy >= 1.17)
KRON = pytest.mark.filterwarnings("ignore:`kron` is switching:DeprecationWarning")


def _quiet(build):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


@pytest.fixture
def P():
    """spreg.panel with the RE models (spreg >= 1.9.2); else skip."""
    utils = pytest.importorskip("spreg.panel_utils")
    mod = pytest.importorskip("spreg.panel")
    if not (hasattr(utils, "time_inv_check") and hasattr(mod, "ML_LagRE")):
        pytest.skip("this spreg's panel module predates ML_LagRE / time effects")
    return mod


@pytest.fixture
def P213(P):
    """spreg.panel with ML_ErrorRE as corrected by spreg PR 213."""
    if not hasattr(pytest.importorskip("spreg.panel_utils"), "_error_re_filter"):
        pytest.skip("this spreg's ML_ErrorRE predates spreg PR 213")
    return P


def _has_pr215(P) -> bool:
    """spreg PR 215 (ML_LagRE's phi information entries) is merged."""
    return "2 * N / self.phi" in getsource(P.BaseML_LagRE)


@pytest.fixture
def PRE(P):
    return pytest.importorskip("spreg.panel_re")


@pytest.fixture(scope="module")
def ksmo():
    """spreg's Panel_RE_Error test data: NCOVR in KS, MO, OK, AR (libpysal W)."""
    path = ncovr_path()
    db = gpd.read_file(path)
    w_full = _quiet(lambda: libpysal.weights.Queen.from_shapefile(path))
    y = db[["HR70", "HR80", "HR90"]].to_numpy(float)
    x = db[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]].to_numpy(float)
    states = db["STATE_NAME"].to_numpy()
    keep = np.flatnonzero(
        np.isin(states, ["Kansas", "Missouri", "Oklahoma", "Arkansas"])
    )
    w = _quiet(lambda: libpysal.weights.w_subset(w_full, keep))
    w.transform = "r"
    return {"y": y[keep], "x": x[keep], "w": w}


def _parity(ref_mod, model, data, kw=None, ours_kw=None, skip=(), tol=None):
    ref, ours = assert_spreg_parity(
        getattr(ref_mod, model),
        getattr(RE, model),
        (data["y"], data["x"], data["w"]),
        kw or {},
        our_args=(data["y"], data["x"], data["graph"]),
        our_kwargs=ours_kw,
        tol={**TOL, **(tol or {})},
        skip=(*SKIP, *skip),
    )
    if hasattr(ref, "sp_multipliers"):
        assert ours.sp_multipliers.keys() == ref.sp_multipliers.keys()
        for m, a in ref.sp_multipliers.items():
            np.testing.assert_allclose(ours.sp_multipliers[m], a, rtol=ITER_RTOL)
    return ref, ours


def _lag_kw(P) -> dict:
    """Reproduce spreg's ML_LagRE vm until spreg PR 215 merges, then the default."""
    return {} if _has_pr215(P) else {"spreg_compat": True}


# ---------------------------------------------------------------------------
# parity with spreg.panel (NCOVR east)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["lu", "ord"])
def test_ml_lag_re_parity(P, ncovr, method):
    _parity(P, "ML_LagRE", ncovr, {"vm": True}, {"method": method, **_lag_kw(P)})


@pytest.mark.parametrize("method", ["lu", "full"])
def test_ml_error_re_parity(P213, ncovr, method):
    _parity(P213, "ML_ErrorRE", ncovr, {"vm": True}, {"method": method})


@pytest.mark.parametrize(
    ("model", "kw"),
    [
        ("ML_LagRE", dict(time_effects=True)),
        ("ML_LagRE", dict(slx_lags=1, spat_impacts="all")),
        ("ML_LagRE", dict(spat_impacts=None, name_ds="NCOVR", name_w="queen")),
        ("ML_ErrorRE", dict(time_effects=True)),
        ("ML_ErrorRE", dict(slx_lags=1, name_ds="NCOVR", name_w="queen")),
    ],
)
def test_ncovr_parity_options(P213, ncovr, model, kw):
    _parity(P213, model, ncovr, kw, _lag_kw(P213) if model == "ML_LagRE" else None)


def test_pr215_phi_entries(P, ncovr):
    """The default uses spreg PR 215's phi entries: only phi's row and column
    of the information matrix change; PR 215 reports var(phi) 0.000523."""
    args = (ncovr["y"], ncovr["x"], ncovr["graph"])
    new = RE.ML_LagRE(*args, spat_impacts=None)
    old = RE.ML_LagRE(*args, spat_impacts=None, spreg_compat=True)
    np.testing.assert_array_equal(new.betas, old.betas)
    assert new.vm[-1, -1] == pytest.approx(0.00052336, rel=1e-3)
    assert old.vm[-1, -1] == pytest.approx(0.000455, rel=2e-3)
    np.testing.assert_allclose(new.varb, old.varb, rtol=1e-12)
    np.testing.assert_allclose(new.vm[:-1, :-1], old.vm[:-1, :-1], rtol=2e-3)
    info = np.linalg.inv(new.vm1)
    np.testing.assert_allclose(info, info.T, rtol=1e-8, atol=1e-8 * np.abs(info).max())
    if _has_pr215(P):  # re-baselined: spreg main equals the default
        ref = P.ML_LagRE(ncovr["y"], ncovr["x"], ncovr["w"])
        np.testing.assert_allclose(new.vm, ref.vm, rtol=ITER_RTOL)


# ---------------------------------------------------------------------------
# information matrices against the Gaussian Fisher information (dense, small)
# ---------------------------------------------------------------------------
def _lattice(n_side=(3, 4)):
    w = libpysal.weights.lat2W(*n_side)
    w.transform = "r"
    return w, w.full()[0]


def _fisher(theta, moments):
    """I_ij = mu_i' C^-1 mu_j + tr(C^-1 C_i C^-1 C_j) / 2 by central differences."""
    prec = np.linalg.inv(moments(theta)[1])
    deriv = []
    for i in range(theta.size):
        h = np.zeros(theta.size)
        h[i] = 1e-5 * max(1.0, abs(theta[i]))
        (mu_p, c_p), (mu_m, c_m) = moments(theta + h), moments(theta - h)
        deriv.append(((mu_p - mu_m) / (2 * h[i]), (c_p - c_m) / (2 * h[i])))
    return np.array(
        [
            [a @ prec @ b + np.trace(prec @ ca @ prec @ cb) / 2 for b, cb in deriv]
            for a, ca in deriv
        ]
    )


def test_lag_information_is_fisher():
    """spreg PR 215's test: the default information is the reduced form's
    Fisher information; spreg_compat=True differs in phi's entries."""
    rng = np.random.default_rng(11)
    w, W = _lattice()
    n, t = 12, 4
    x = rng.normal(size=(n * t, 2))
    errors = rng.normal(size=(t, n)) + rng.normal(scale=1.5, size=n)
    X = np.column_stack([np.ones(n * t), x])
    y = np.linalg.solve(
        np.kron(np.eye(t), np.eye(n) - 0.3 * W),
        X @ [1.0, 0.8, -0.4] + errors.reshape(-1),
    ).reshape(-1, 1)
    k = 3

    def moments(par):
        beta, (rho, phi, sig2) = par[:k], par[k:]
        ainv = np.linalg.inv(np.kron(np.eye(t), np.eye(n) - rho * W))
        between = np.kron(np.ones((t, t)) / t, np.eye(n))
        omega = sig2 * (np.eye(n * t) + (phi**-2 - 1) * between)
        return ainv @ X @ beta, ainv @ omega @ ainv.T

    for compat in (False, True):
        m = RE.ML_LagRE(y, x, w, spat_impacts=None, spreg_compat=compat)
        theta = np.r_[m.betas.ravel(), m.sig2.item()]
        fisher = _fisher(theta, moments)
        info = np.linalg.inv(m.vm1)
        if compat:
            assert not np.allclose(info, fisher, rtol=1e-3)
            np.testing.assert_allclose(
                info[: k + 1, : k + 1], fisher[: k + 1, : k + 1], rtol=1e-5
            )
        else:
            np.testing.assert_allclose(info, fisher, rtol=2e-6, atol=1e-6)


def test_error_information_is_fisher():
    """spreg PR 217's check of ML_ErrorRE's covariance, for the dense and the
    stochastic traces (identity probes: exact)."""
    rng = np.random.default_rng(722)
    w, W = _lattice((4, 4))
    n, t = 16, 4
    x = rng.normal(size=(n * t, 2))
    u = rng.normal(size=(t, n)) + rng.normal(scale=0.8, size=n)
    y = 1.0 + x @ [0.8, -0.4] + u.reshape(-1)
    X = np.column_stack([np.ones(n * t), x])
    k = 3

    def moments(par):
        beta, (lam, sig2_u, sig2) = par[:k], par[k:]
        B = np.eye(n) - lam * W
        C = np.linalg.inv(B.T @ B)
        omega = sig2 * np.kron(np.eye(t), C) + sig2_u * np.kron(
            np.ones((t, t)), np.eye(n)
        )
        return X @ beta, omega

    dense = RE.ML_ErrorRE(y, x, w)
    theta = np.r_[dense.betas.ravel(), dense.sig2.item()]
    fisher = _fisher(theta, moments)
    np.testing.assert_allclose(np.linalg.inv(dense.vm1), fisher, rtol=1e-5, atol=1e-6)
    stoch = RE.ML_ErrorRE(y, x, w, vm_traces="stochastic", trace_probes="exact")
    np.testing.assert_allclose(stoch.vm1, dense.vm1, rtol=1e-7)
    approx = RE.ML_ErrorRE(y, x, w, vm_traces="stochastic", trace_probes=512)
    np.testing.assert_allclose(approx.std_err, dense.std_err, rtol=0.1)


# ---------------------------------------------------------------------------
# deprecated spreg.panel_re classes
# ---------------------------------------------------------------------------
@KRON
def test_panel_re_lag(PRE, ncovr):
    ref, ours = assert_spreg_parity(
        PRE.Panel_RE_Lag,
        RE.Panel_RE_Lag,
        (ncovr["y"], ncovr["x"], ncovr["w"]),
        {"vm": True, "name_ds": "NCOVR"},
        our_args=(ncovr["y"], ncovr["x"], ncovr["graph"]),
        tol=TOL,
        skip=("output",),  # the deprecated classes have no output table
    )
    assert "deprecated" in ours.warning
    new = RE.ML_LagRE(ncovr["y"], ncovr["x"], ncovr["graph"], spat_impacts=None)
    np.testing.assert_allclose(ours.betas, new.betas, rtol=ITER_RTOL)
    n_units = ours.n // ours.t
    want = new.logll - n_units / 2 * np.log(new.phi**2)
    assert ours.logll == pytest.approx(want, rel=ITER_RTOL)
    assert ours.k == new.k - 1


#: spreg's Panel_RE_Error betas depend on the eigenvectors' signs (see
#: test_panel_re_error_basis); the likelihood and its maximizer agree.
LEGACY_SKIP = (
    "betas",
    "vm",
    "varb",
    "std_err",
    "z_stat",
    "sig2",
    "sig2_u",
    "u",
    "predy",
    "e_filtered",
    "pr2",
    "utu",
    "sig2n",
    "sig2n_k",
)


def _spreg_panel_re_error(PRE, monkeypatch, args):
    """spreg's Panel_RE_Error and its concentrated objective; the fit is None
    where spreg's search fails.

    spreg's L-BFGS-B (numerical gradient) can step to lambda = 1, where its
    objective divides by zero (eigenvalue 1 of W): Accelerate's rounding stays
    inside, MKL's does not. Platform dependent, so never asserted.
    """
    captured = {}
    minimize = PRE.minimize

    def spy(fun, x0, args=(), **kw):
        captured["f"] = lambda theta: float(fun(np.asarray(theta, float), *args))
        return minimize(fun, x0, args=args, **kw)

    monkeypatch.setattr(PRE, "minimize", spy)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            ref = PRE.Panel_RE_Error(*args)
        except np.linalg.LinAlgError:
            ref = None
    if ref is not None and not (abs(ref.lam) < 1 and np.isfinite(ref.logll)):
        ref = None
    return ref, captured["f"]


@KRON
def test_panel_re_error(PRE, ksmo, monkeypatch):
    """spreg's own data and concentrated likelihood: ours maximizes it."""
    args = (ksmo["y"], ksmo["x"], ksmo["w"])
    _, objective = _spreg_panel_re_error(PRE, monkeypatch, args)
    ours = RE.Panel_RE_Error(*args, spreg_compat=True)
    # our logL is spreg's objective at our (lambda, phi), a closed form ...
    nt = ours.n
    best = objective((ours.lam, ours.phi))
    const = nt / 2 * (np.log(2 * np.pi) + 1)
    assert ours.logll == pytest.approx(-best - const, rel=CLOSED_RTOL)
    # ... at its maximum: spreg's objective minimized tightly from our point
    # stays there (iterative: ITER_PARAM)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        opt = minimize(
            objective,
            (ours.lam, ours.phi),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
        )
    assert opt.success and opt.fun <= best
    np.testing.assert_allclose(opt.x, (ours.lam, ours.phi), rtol=0, atol=ITER_PARAM[1])
    assert "deprecated" in ours.warning and ours.name_x[-2:] == ["lambda", "sig2_u"]
    # torchspreg's betas solve its own filtered regression (dense check)
    np.testing.assert_allclose(
        ours.betas[:-2], _legacy_betas(ksmo, ours), rtol=CLOSED_RTOL
    )
    assert ours.sig2_u.item() == pytest.approx(ours.phi**2 * ours.sig2.item())
    # the default search (on phi^2) finds the same maximum
    new = RE.Panel_RE_Error(*args)
    assert new.logll == pytest.approx(ours.logll, rel=LOGLL[0])
    np.testing.assert_allclose(new.betas, ours.betas, rtol=1e-4)


@KRON
def test_panel_re_error_spreg_fit(PRE, ksmo, monkeypatch):
    """spreg's own fit, where its L-BFGS-B search succeeds."""
    args = (ksmo["y"], ksmo["x"], ksmo["w"])
    ref, _ = _spreg_panel_re_error(PRE, monkeypatch, args)
    if ref is None:
        pytest.skip("spreg's L-BFGS-B fails with this BLAS (_spreg_panel_re_error)")
    ours = RE.Panel_RE_Error(*args, spreg_compat=True)
    tol = {"lam": (ITER_RTOL, 0), "phi": (ITER_RTOL, 0), **TOL}
    assert_attribute_parity(ref, ours, tol, LEGACY_SKIP)
    # spreg's betas depend on its eigenvectors' signs (_basis below)
    np.testing.assert_allclose(ours.betas[:-2], ref.betas[:-2], rtol=1e-2)


def _legacy_betas(data, m):
    """GLS betas of spreg's deprecated likelihood, densely (eigh of D^1/2 W D^-1/2)."""
    W = data["w"].full()[0]
    d = (W != 0).sum(1)
    S = np.sqrt(d)[:, None] * W / np.sqrt(d)[None, :]
    n = W.shape[0]
    y = data["y"].reshape(-1, 1, order="F")
    x = np.column_stack(
        [np.ones(y.size), *(data["x"][:, j : j + 3].ravel("F") for j in (0, 3))]
    )
    t = y.size // n
    z = np.hstack([y, x]).reshape(t, n, -1)
    zbar = z.mean(0)
    ev, V = np.linalg.eigh(S)
    b = 1 - m.lam * ev
    f = V @ np.diag(b / np.sqrt(1 + t * m.phi**2 * b**2)) @ V.T
    within = (z - zbar) - m.lam * np.einsum("ij,tjk->tik", W, z - zbar)
    zs = np.concatenate([within.reshape(t * n, -1), np.sqrt(t) * (f @ zbar)])
    return np.linalg.lstsq(zs[:, 1:], zs[:, :1], rcond=None)[0]


@KRON
def test_panel_re_error_basis(ksmo, monkeypatch):
    """spreg's final Panel_RE_Error betas change with the eigenvector signs."""
    PR = pytest.importorskip("spreg.panel_re")
    w = ksmo["w"]
    ref, _ = _spreg_panel_re_error(PR, monkeypatch, (ksmo["y"], ksmo["x"], w))
    if ref is None:
        pytest.skip("spreg's search fails with this BLAS (_spreg_panel_re_error)")
    from spreg.w_utils import symmetrize

    S = np.asarray(_quiet(lambda: symmetrize(w)).todense())
    W = w.full()[0]
    n, t, lam, phi = w.n, 3, ref.lam, ref.phi
    y = ksmo["y"].reshape(-1, 1, order="F")
    x = np.column_stack(
        [np.ones(y.size), *(ksmo["x"][:, j : j + 3].ravel("F") for j in (0, 3))]
    )
    ev, V = np.linalg.eigh(S)

    def spreg_betas(V):
        P = np.diag((t * phi**2 + 1 / (1 - lam * ev) ** 2) ** -0.5) @ V.T
        pr = np.kron(np.eye(t), P - (np.eye(n) - lam * S))
        Q = np.kron(np.ones((t, t)) / t, np.eye(n))
        Wnt = np.kron(np.eye(t), W)
        ys = y + pr @ Q @ y - lam * Wnt @ y
        xs = x + pr @ Q @ x - lam * Wnt @ x
        return np.linalg.solve(xs.T @ xs, xs.T @ ys)

    np.testing.assert_allclose(spreg_betas(V), ref.betas[:3], rtol=1e-6)
    flipped = V * np.where(np.arange(n) % 2, 1.0, -1.0)
    assert not np.allclose(spreg_betas(flipped), ref.betas[:3], rtol=1e-3)


def test_panel_re_error_ncovr_east(ncovr):
    """On NCOVR east spreg's search stops at its start value and then fails
    or not by platform (a near-singular matrix); ours leaves the start."""
    m = RE.Panel_RE_Error(ncovr["y"], ncovr["x"], ncovr["graph"])
    assert 0.4 < m.lam < 0.5 and m.phi > 0.1 and np.all(np.isfinite(m.std_err))
    core = m.torch_fit
    start = core.exact_value(0.0, 0.01) + m.n / 2 * (np.log(2 * np.pi) + 1)
    assert -m.logll < start


# ---------------------------------------------------------------------------
# panel_Hausman
# ---------------------------------------------------------------------------
def _hausman_fixed() -> bool:
    diag = pytest.importorskip("spreg.diagnostics_panel")
    return "panel_fe.varb - panel_re.varb" in getsource(diag.panel_Hausman)


@KRON
@pytest.mark.parametrize("kind", ["lag", "error", "legacy"])
def test_panel_hausman(P213, PRE, ncovr, kind):
    if not _hausman_fixed():
        pytest.skip("spreg's panel_Hausman predates the sign/df fix (spreg PR 209)")
    from spreg.diagnostics_panel import panel_Hausman as ref_hausman

    PFE = pytest.importorskip("spreg.panel_fe")
    fe_name, re_name = {
        "lag": ("ML_LagFE", "ML_LagRE"),
        "error": ("ML_ErrorFE", "ML_ErrorRE"),
        "legacy": ("Panel_FE_Lag", "Panel_RE_Lag"),
    }[kind]
    ref_mods = (PFE, PRE) if kind == "legacy" else (P213, P213)
    w, g = ncovr["w"], ncovr["graph"]
    yx = (ncovr["y"], ncovr["x"])
    re_kw = {"spat_impacts": None} if kind == "lag" else {}
    ref_fe = _quiet(lambda: getattr(ref_mods[0], fe_name)(*yx, w))
    ref_re = _quiet(lambda: getattr(ref_mods[1], re_name)(*yx, w, **re_kw))
    ours_fe = getattr(torchspreg, fe_name)(*yx, g)
    ours_re = getattr(torchspreg, re_name)(*yx, g, **re_kw)
    want = ref_hausman(ref_fe, ref_re)
    got = panel_Hausman(ours_fe, ours_re)
    assert all(type(v) is np.float64 for v in got)
    assert got[0] == pytest.approx(want[0], rel=ITER_RTOL)
    # p ~ 1e-31: compared as the statistic (chi2 with len(d) df)
    df = ours_fe.betas.shape[0] - (kind == "error")
    assert_p_close(got[1], want[1], df=df)
    # spreg's fits through our function, too
    np.testing.assert_allclose(panel_Hausman(ref_fe, ref_re), want, rtol=1e-12)


def test_panel_hausman_mismatch(cpanel):
    y, x, g = cpanel["y"], cpanel["x"], cpanel["graph"]
    fe = torchspreg.ML_LagFE(y, x, g, spat_impacts=None)
    with pytest.raises(ValueError, match="same spatial interaction"):
        panel_Hausman(fe, RE.ML_ErrorRE(y, x, g))


# ---------------------------------------------------------------------------
# matrix-free paths, devices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model", ["ML_ErrorRE", "Panel_RE_Error"])
def test_matrix_free_error(cpanel, model, quiet_precision):
    """Lanczos quadrature with identity probes and exact moments equals the LU
    path (another optimizer: profile over phi, bounded search on lambda)."""
    args = (cpanel["y"], cpanel["x"], cpanel["graph"])
    cls = getattr(RE, model)
    ref = cls(*args)
    mf = cls(*args, method="cheb", order=200, probes="exact", slq_probes="exact")
    np.testing.assert_allclose(mf.betas, ref.betas, rtol=1e-5, atol=1e-7)
    assert mf.logll == pytest.approx(ref.logll, rel=LOGLL[0])
    np.testing.assert_allclose(mf.vm, ref.vm, rtol=1e-4, atol=1e-9)
    # e_filtered: Cholesky (spreg) or the symmetric root, the same sum of squares
    ee = [float(np.sum(m.e_filtered**2)) for m in (ref, mf)]
    assert ee[1] == pytest.approx(ee[0], rel=1e-5)
    approx = cls(*args, method="cheb", slq_probes=64)
    np.testing.assert_allclose(approx.betas, ref.betas, rtol=0.05, atol=0.05)


def test_matrix_free_lag(cpanel, quiet_precision):
    args = (cpanel["y"], cpanel["x"], cpanel["graph"])
    ref = RE.ML_LagRE(*args)
    for kw in (dict(method="cheb", order=200, probes="exact"), dict(method="ord")):
        m = RE.ML_LagRE(*args, **kw)
        np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-5)
        np.testing.assert_allclose(m.vm, ref.vm, rtol=1e-4, atol=1e-12)
    st = RE.ML_LagRE(*args, vm_traces="stochastic", trace_probes="exact")
    np.testing.assert_allclose(st.vm, ref.vm, rtol=1e-8, atol=1e-15)


def test_krylov_kernels():
    """CG, Lanczos quadrature and f(A) u against dense algebra."""
    rng = np.random.default_rng(0)
    n = 60
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    A = Q @ np.diag(np.linspace(1.0, 20.0, n)) @ Q.T
    At = torch.from_numpy(A)

    def apply(V):
        return At @ V

    B = torch.from_numpy(rng.normal(size=(n, 3)))
    want = np.linalg.solve(A, B.numpy())
    err = np.linalg.norm(RE._cg(apply, B).numpy() - want, axis=0)
    # CG stops at residual 1e-10: error <= cond(A) x 1e-10 = 2e-9 (in norm)
    assert np.all(err <= 2e-9 * np.linalg.norm(want, axis=0))
    assert torch.equal(
        RE._cg(apply, torch.zeros(n, 1, dtype=torch.float64)),
        torch.zeros(n, 1, dtype=torch.float64),
    )
    with pytest.warns(RuntimeWarning, match="did not reach"):
        RE._cg(apply, B, maxiter=2)
    u = B[:, :1]
    got = RE._matrix_function(apply, u, lambda t: 1 / np.sqrt(t), n)
    ev, V = np.linalg.eigh(A)
    want = V @ np.diag(ev**-0.5) @ V.T @ u.numpy()
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-8)
    alpha, beta, norms = RE._lanczos(apply, torch.eye(n, dtype=torch.float64), n)
    theta, Y = RE._gauss(alpha, beta)
    logdet = float((Y[:, 0, :] ** 2 * np.log(theta)).sum())
    assert logdet == pytest.approx(np.linalg.slogdet(A)[1], rel=1e-10)


def test_errors(cpanel):
    y, x, g = cpanel["y"], cpanel["x"], cpanel["graph"]
    with pytest.raises(ValueError, match="unsupported method"):
        RE.ML_ErrorRE(y, x, g, method="eig")
    with pytest.raises(ValueError, match="vm_traces"):
        RE.ML_ErrorRE(y, x, g, vm_traces="nope")
    # Panel_RE_Error needs the symmetric similar matrix of W
    A = sp.diags_array([np.ones(48), np.ones(46)], offsets=[1, -3], shape=(49, 49))
    A = sp.csr_array(A + sp.diags_array([np.ones(3)], offsets=[46], shape=(49, 49)))
    A = sp.csr_array(A / A.sum(1)[:, None])
    with pytest.raises(NotImplementedError, match="symmetric"):
        RE.Panel_RE_Error(y, x, A)


def test_long_format_and_names(cpanel):
    y, x, g = cpanel["y"], cpanel["x"], cpanel["graph"]
    wide = RE.ML_ErrorRE(y, x, g, name_y=cpanel["name_y"], name_x=cpanel["name_x"])
    assert wide.name_x == ["CONSTANT", "A", "B", "lambda", "sigma2_u"]
    bigy = y.reshape(-1, 1, order="F")
    bigx = np.column_stack([x[:, j * 4 : (j + 1) * 4].ravel("F") for j in (0, 1)])
    long = RE.ML_ErrorRE(bigy, bigx, g)
    np.testing.assert_allclose(long.betas, wide.betas, rtol=1e-10)
    lag = RE.ML_LagRE(y, x, g, name_y=cpanel["name_y"], name_x=cpanel["name_x"])
    assert lag.name_x[-2:] == ["W_Y", "phi"] and lag.k == 5
    assert "SPATIAL LAG MODEL IMPACTS" in lag.summary


@pytest.mark.parametrize("device", ["cpu", *ACCEL])
@pytest.mark.parametrize("model", ["ML_LagRE", "ML_ErrorRE"])
def test_float32_devices(cpanel, model, device, quiet_precision):
    args = (cpanel["y"], cpanel["x"], cpanel["graph"])
    cls = getattr(RE, model)
    ref = cls(*args)
    m = cls(*args, device=device, dtype=torch.float32)
    assert m.device.type == device and m.dtype == torch.float32
    assert m.u.dtype == np.float64 and m.betas.dtype == np.float64
    np.testing.assert_allclose(m.betas, ref.betas, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(m.std_err, ref.std_err, rtol=1e-2)
