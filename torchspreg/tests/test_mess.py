"""MESS by ML (#245). spreg has no MESS estimator, so the references are the
dense formulas (``scipy.linalg.expm``) and simulated data."""

import math

import numpy as np
import pytest
import scipy.linalg as sl
import scipy.sparse as sp
import torch
from _utils import DEVICES, device_dtype
from scipy.optimize import minimize_scalar

import torchspreg
from torchspreg import ML_MESS, RasterWeights, SpatialMESS, dgp, mess_impacts

BETA = np.array([1.0, 2.0, -1.0])


def random_w(n=60, seed=0, isolates=0, row_standardize=True):
    """Sparse asymmetric weights, the last ``isolates`` rows and columns empty."""
    rng = np.random.default_rng(seed)
    W = rng.random((n, n)) * (rng.random((n, n)) < 0.08)
    np.fill_diagonal(W, 0.0)
    m = n - isolates
    W[m:], W[:, m:] = 0.0, 0.0
    W[np.arange(m), (np.arange(m) + 1) % m] += 0.5  # no other isolates
    if row_standardize:
        W[:m] /= W[:m].sum(1, keepdims=True)
    return W


def simulate(W, alpha, seed=1, sd=1.0):
    n = W.shape[0]
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    y = sl.expm(-alpha * W) @ (X @ BETA + sd * rng.normal(size=n))
    return y, X


def raster(alpha, n_side=60, device="cpu", contiguity="queen", mask=None):
    mask = np.ones((n_side, n_side), bool) if mask is None else mask
    op = RasterWeights(mask, contiguity)
    x = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
    u = dgp.make_error(1, op.n)
    y = dgp.dgp_mess(u, dgp.make_xb(x, BETA), op, rho=1 - math.exp(alpha))
    if device != "cpu":
        op = op.to(device, device_dtype(device))
    return op, y.numpy(), x.numpy()


# -- estimates -------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [-3.5, -0.6, 0.0, 0.9])
@pytest.mark.parametrize("isolates", [0, 5])
def test_estimates_equal_the_dense_likelihood(alpha, isolates):
    W = random_w(isolates=isolates)
    n = W.shape[0]
    y, X = simulate(W, alpha)
    fit = SpatialMESS(sp.csr_array(W), epsilon=1e-10).fit(y, X)
    M = np.eye(n) - X @ np.linalg.pinv(X)

    def nll(a):
        e = M @ (sl.expm(a * W) @ y)
        return 0.5 * n * math.log(e @ e / n)

    # the global minimum, from a grid over a wide interval
    grid = np.linspace(-8, 4, 481)
    a0 = grid[np.argmin([nll(a) for a in grid])]
    ref = minimize_scalar(
        nll, bounds=(a0 - 0.05, a0 + 0.05), method="bounded", options={"xatol": 1e-10}
    )
    assert fit.spatial == pytest.approx(ref.x, abs=1e-6)
    S = sl.expm(fit.spatial * W)
    b = np.linalg.lstsq(X, S @ y, rcond=None)[0]
    np.testing.assert_allclose(fit.betas[:-1, 0], b, rtol=1e-9)
    e = S @ y - X @ b
    np.testing.assert_allclose(fit.u[:, 0], e, atol=1e-9)
    assert fit.sig2 == pytest.approx(e @ e / n, rel=1e-10)
    loglik = -0.5 * n * (math.log(2 * math.pi * e @ e / n) + 1)
    assert fit.logll == pytest.approx(loglik, rel=1e-10)
    np.testing.assert_allclose(fit.extra["predy_e"][:, 0], np.linalg.solve(S, X @ b))


def dense_profile(W, X, y, alphas):
    """Concentrated log-likelihood at each alpha, dense."""
    n, Q = len(y), np.linalg.qr(X)[0]
    out = []
    for a in alphas:
        e = sl.expm(a * W) @ y
        e = e - Q @ (Q.T @ e)
        out.append(-0.5 * n * (math.log(2 * math.pi * e @ e / n) + 1))
    return np.array(out)


@pytest.mark.parametrize("alpha", [-3.0, -1.6, -0.4, 0.6])
def test_finds_the_higher_of_two_maxima(alpha):
    """With W X in X, another (alpha, theta) can nearly match the model."""
    side = 12
    W = RasterWeights(np.ones((side, side), bool), "rook").to_scipy().toarray()
    rng = np.random.default_rng(1)
    x = rng.normal(size=side**2)
    X = np.column_stack([np.ones(side**2), x, W @ x])
    y = sl.expm(-alpha * W) @ (X @ [1.0, 20.0, -10.0] + rng.normal(size=side**2))
    grid = np.linspace(-6, 5, 221)
    ll = dense_profile(W, X, y, grid)
    peaks = np.flatnonzero((ll[1:-1] > ll[:-2]) & (ll[1:-1] > ll[2:])) + 1
    assert alpha > -1 or len(peaks) > 1  # the case this test is about
    fit = SpatialMESS(sp.csr_array(W)).fit(y, X)
    assert fit.logll >= ll.max()
    assert abs(fit.spatial - alpha) < 4 * fit.std_err[-1] < 0.4  # peaks are 0.9 apart


def hub_weights(kind, n=300):
    """A ring and one unit linked to every other: a few very large row sums."""
    W = np.zeros((n, n))
    i = np.arange(1, n)
    W[i, np.roll(i, 1)] = W[np.roll(i, 1), i] = 1.0
    W[0, 1:] = 1.0
    if kind != "one way":
        W[1:, 0] = 1.0
    return W / W.sum(0).clip(1.0) if kind == "column" else W


@pytest.mark.parametrize("kind", ["wheel", "one way", "column"])
def test_uneven_weights(kind):
    """Row sums far above the spectral radius: still the dense maximum."""
    W = hub_weights(kind)
    a = -2.0 / np.abs(np.linalg.eigvals(W)).max()
    y, X = simulate(W, a)
    fit = SpatialMESS(sp.csr_array(W), epsilon=1e-10).fit(y, X)
    near = fit.spatial * np.linspace(0.5, 1.5, 41)
    ll = dense_profile(W, X, y, near)
    assert int(np.argmax(ll)) == 20
    assert fit.logll == pytest.approx(ll[20], abs=1e-6)
    imp = mess_impacts(sp.csr_array(W), a, [1.0])
    direct, total = dense_impacts(W, a, np.ones(1), np.zeros((0, 1)))
    np.testing.assert_allclose([imp.direct, imp.total], [direct, total], rtol=1e-8)


def test_signed_weights_whose_rows_sum_to_one():
    n = 60
    W = 6.0 * np.roll(np.eye(n), 1, 1) - 5.0 * np.roll(np.eye(n), 2, 1)
    op = torchspreg.as_operator(sp.csr_array(W))
    assert op.row_standardized  # by its row sums, although ||W|| is 11
    B = np.random.default_rng(0).normal(size=(n, 2))
    got = dgp._expm_action(op, -0.7, torch.from_numpy(B)).numpy()
    np.testing.assert_allclose(got, sl.expm(-0.7 * W) @ B, rtol=1e-9)
    y, X = simulate(W, -0.3)
    fit = SpatialMESS(op).fit(y, X)
    assert fit.logll == pytest.approx(
        dense_profile(W, X, y, [fit.spatial])[0], rel=1e-9
    )


def test_a_likelihood_without_a_maximum():
    """A constant y off X: e^{alpha W} y = e^alpha y vanishes at -infinity."""
    n = 20
    W = sp.csr_array(np.roll(np.eye(n), 1, 1))
    with pytest.raises(ValueError, match="no maximum of the likelihood"):
        SpatialMESS(W).fit(np.ones(n), (-1.0) ** np.arange(n)[:, None])


def test_weights_without_a_cycle():
    """W^2 = 0, so e^{alpha W} = I + alpha W."""
    W = np.zeros((3, 3))
    W[0, 1] = 1.0
    # ||(1 + alpha, 1, 2) - X b||^2 with X = (0, 1, 0)' is (1 + alpha)^2 + 4
    fit = SpatialMESS(sp.csr_array(W)).fit([1.0, 1.0, 2.0], [[0.0], [1.0], [0.0]])
    assert fit.spatial == pytest.approx(-1.0, abs=1e-6)
    assert fit.sig2 == pytest.approx(4 / 3)
    imp = mess_impacts(sp.csr_array(W), 0.5, [1.0])
    assert (imp.direct[0], imp.total[0]) == pytest.approx((1.0, 1 - 0.5 / 3))


def test_float32_impacts_do_not_overflow():
    """W^p of a binary distance band leaves the range of float32."""
    xy = np.random.default_rng(0).uniform(size=(300, 2))
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    W = ((d < 0.4) & (d > 0)).astype(float)
    a = -1.5 / np.linalg.eigvalsh(W).max()
    direct, total = dense_impacts(W, a, np.ones(1), np.ones((1, 1)))
    op = torchspreg.SparseWeights(sp.csr_array(W), dtype=torch.float32)
    for kw in ({"how": "dense"}, {"how": "stochastic", "probes": "exact"}):
        imp = mess_impacts(op, a, [1.0], [[1.0]], **kw)
        np.testing.assert_allclose([imp.direct, imp.total], [direct, total], rtol=1e-4)


def test_weights_of_any_scale():
    """W and c W are one model: alpha scales by 1 / c, nothing else changes."""
    W = random_w(row_standardize=False)
    y, X = simulate(W, -0.4)
    a = SpatialMESS(sp.csr_array(W), epsilon=1e-10).fit(y, X)
    b = SpatialMESS(sp.csr_array(W / 7), epsilon=1e-10).fit(y, X)
    assert b.spatial == pytest.approx(7 * a.spatial, rel=1e-6)
    assert b.logll == pytest.approx(a.logll, rel=1e-10)
    np.testing.assert_allclose(b.betas[:-1], a.betas[:-1], rtol=1e-5)
    np.testing.assert_allclose(b.vm[:-1, :-1], a.vm[:-1, :-1], rtol=1e-5)


def test_facade_warns_once_about_the_scale(columbus):
    """rho = 1 - e^alpha needs row-standardized weights."""
    W = sp.csr_array(columbus["w"].sparse) * 2.0
    with pytest.warns(UserWarning, match="not row-standardized, so rho") as record:
        m = ML_MESS(columbus["y"], columbus["x"], W)
    assert sum("not row-standardized" in str(r.message) for r in record) == 1
    assert not any("search interval" in str(r.message) for r in record)
    assert m.alpha == pytest.approx(-0.2001 / 2, abs=1e-4)


def test_covariance_is_the_inverse_fisher_information():
    """Against the Gaussian information matrix of y ~ N(mu, Sigma), dense."""
    W = random_w(isolates=3)
    n = W.shape[0]
    y, X = simulate(W, -0.7)
    fit = SpatialMESS(sp.csr_array(W)).fit(y, X)
    b, a, s2 = fit.betas[:-1, 0], fit.spatial, fit.sig2
    Si = sl.expm(-a * W)
    mu, Sigma = Si @ X @ b, s2 * Si @ Si.T
    d_mu = [*(Si @ X).T, -W @ mu, np.zeros(n)]
    zero = np.zeros((n, n))
    d_sigma = [*[zero] * 3, -W @ Sigma - Sigma @ W.T, Sigma / s2]
    P = np.linalg.inv(Sigma)
    info = np.array(
        [
            [
                d_mu[i] @ P @ d_mu[j] + 0.5 * np.trace(P @ d_sigma[i] @ P @ d_sigma[j])
                for j in range(5)
            ]
            for i in range(5)
        ]
    )
    np.testing.assert_allclose(fit.vm1, np.linalg.inv(info), rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(fit.vm, fit.vm1[:-1, :-1])


@pytest.mark.parametrize("alpha", [math.log(0.05), -0.7, 0.5])
def test_recovers_simulated_values(alpha):
    op, y, x = raster(alpha, 100)
    fit = SpatialMESS(op).fit(y, np.column_stack([np.ones(op.n), x]))
    z = (fit.betas.ravel() - [*BETA, alpha]) / fit.std_err
    assert np.abs(z).max() < 3.5


def test_standard_errors_match_the_spread_of_the_estimates():
    op, _, x = raster(-0.7, 30)
    X = np.column_stack([np.ones(op.n), x])
    U = dgp.make_error(5, op.n, reps=200)
    Y = dgp.dgp_mess(U, dgp.make_xb(torch.from_numpy(x), BETA), op, rho=1 - 0.5)
    model = SpatialMESS(op)
    fits = [model.fit(Y[:, r], X) for r in range(200)]
    est = np.array([f.spatial for f in fits])
    se = np.mean([f.std_err[-1] for f in fits])
    # the SD of 200 normal draws is within 15% of the truth (3 SEs)
    assert est.std(ddof=1) == pytest.approx(se, rel=0.15)
    assert abs(est.mean() - math.log(0.5)) < 4 * se / math.sqrt(200)


@pytest.mark.parametrize("device", DEVICES)
def test_devices_agree(device):
    mask = np.random.default_rng(3).random((80, 80)) > 0.1
    op, y, x = raster(-2.5, device=device, mask=mask)
    y = y + 1000.0  # a large mean must not cost precision in float32
    X = np.column_stack([np.ones(op.n), x])
    fit = SpatialMESS(op).fit(y, X)
    ref = SpatialMESS(RasterWeights(mask)).fit(y, X)
    tol = 1e-6 if op.dtype == torch.float64 else 2e-2
    assert np.abs((fit.betas - ref.betas).ravel() / ref.std_err).max() < tol
    np.testing.assert_allclose(fit.std_err, ref.std_err, rtol=tol)


def test_float32_on_the_cpu():
    op, y, x = raster(-3.0, 100)
    X = np.column_stack([np.ones(op.n), x])
    ref = SpatialMESS(op).fit(y, X)
    fit = SpatialMESS(op, dtype=torch.float32).fit(y, X)
    assert np.abs((fit.betas - ref.betas).ravel() / ref.std_err).max() < 1e-2


def test_no_n_by_n_and_no_log_determinant(monkeypatch):
    """The fit uses products with W only."""
    op, y, x = raster(-1.0)

    def dense(*_, **__):
        raise AssertionError("W was turned into a matrix")

    monkeypatch.setattr(RasterWeights, "to_scipy", dense)
    fit = SpatialMESS(op).fit(y, np.column_stack([np.ones(op.n), x]))
    assert fit.logdet_error_bound == 0.0
    mess_impacts(op, fit.spatial, fit.betas[1:-1], how="stochastic", probes=4)


def test_errors():
    n = 20
    y, X = np.arange(n, dtype=float), np.ones((n, 1))
    empty = sp.csr_array((n, n))
    with pytest.raises(ValueError, match="no links"):
        SpatialMESS(empty).fit(y, X)
    op, _, _ = raster(-1.0, 5)
    with pytest.raises(ValueError, match="25 rows"):
        SpatialMESS(op).fit(y, X)
    with pytest.raises(ValueError, match="'full' or None"):
        ML_MESS(y[:, None], np.random.default_rng(0).normal(size=(n, 1)), empty,
                spat_impacts="simple")  # fmt: skip


# -- log-likelihood ----------------------------------------------------------------
def test_log_likelihood_is_maximal_and_has_the_right_curvature():
    op, y, x = raster(-0.7, 40)
    X = np.column_stack([np.ones(op.n), x])
    model = SpatialMESS(op, epsilon=1e-10)
    fit = model.fit(y, X)
    theta = torch.tensor([*fit.betas.ravel(), fit.sig2], dtype=torch.float64)

    def ll(t):
        return model.log_likelihood(y, X, t[:3], t[3], t[4])

    assert ll(theta).item() == pytest.approx(fit.logll, rel=1e-10)
    grad = torch.autograd.functional.jacobian(ll, theta).numpy()
    se = np.sqrt(np.diag(fit.vm1))
    assert np.abs(grad * se).max() < 1e-4
    hess = -torch.autograd.functional.hessian(ll, theta).numpy()
    # observed and expected information agree at n = 1,600
    np.testing.assert_allclose(np.sqrt(np.diag(np.linalg.inv(hess))), se, rtol=0.1)


@pytest.mark.parametrize("alpha", [0.0, -0.3, 2.4])
def test_log_likelihood_gradients(alpha):
    W = random_w(30)
    y, X = simulate(W, -0.5)
    model = SpatialMESS(sp.csr_array(W))
    t = [torch.tensor(v, dtype=torch.float64) for v in (BETA, alpha, 1.3)]
    for v in t:
        v.requires_grad_()
    assert torch.autograd.gradcheck(lambda *a: model.log_likelihood(y, X, *a), t)
    assert torch.autograd.gradgradcheck(lambda *a: model.log_likelihood(y, X, *a), t)


# -- impacts -----------------------------------------------------------------------
def dense_impacts(W, alpha, beta, theta):
    n, out = W.shape[0], []
    for r in range(beta.size):
        S = beta[r] * np.eye(n)
        for j in range(theta.shape[0]):
            S = S + theta[j, r] * np.linalg.matrix_power(W, j + 1)
        S = sl.expm(-alpha * W) @ S
        out.append((np.trace(S) / n, S.sum() / n))
    direct, total = np.array(out).T
    return direct, total


@pytest.mark.parametrize("alpha", [-4.0, -0.5, 0.0, 1.5])
@pytest.mark.parametrize("row_standardize", [True, False])
@pytest.mark.parametrize(
    "kw", [{"how": "dense"}, {"how": "stochastic", "probes": "exact"}]
)
def test_impacts_equal_the_dense_matrices(alpha, row_standardize, kw):
    W = random_w(isolates=4, row_standardize=row_standardize)
    beta, theta = np.array([2.0, -1.0]), np.array([[0.5, 0.0], [-0.3, 0.7]])
    imp = mess_impacts(sp.csr_array(W), alpha, beta, theta, **kw)
    direct, total = dense_impacts(W, alpha, beta, theta)
    np.testing.assert_allclose(imp.direct, direct, rtol=1e-9)
    np.testing.assert_allclose(imp.total, total, rtol=1e-9)
    np.testing.assert_allclose(imp.indirect, total - direct, rtol=1e-8)


def test_stochastic_impacts_within_their_standard_error():
    op, _, _ = raster(-1.0, 40)
    kw = {"beta": [1.0], "theta": [[1.0]]}
    ref = mess_impacts(op, -2.0, how="dense", **kw).multipliers
    est = mess_impacts(op, -2.0, how="stochastic", probes=64, **kw).multipliers
    assert est.how == "stochastic"
    assert 0 < est.adi_se < 0.01
    assert abs(est.adi - ref.adi) < 4 * est.adi_se
    assert abs(est.durbin[0] - ref.durbin[0]) < 4 * est.durbin_se[0]
    assert est.ati == pytest.approx(math.exp(2.0))


def test_stochastic_impacts_with_one_way_links():
    """On a one-way ring tr(W^2) = 0 but tr(W'W) = n."""
    W = np.roll(np.eye(200), 1, 1)
    est = mess_impacts(sp.csr_array(W), -2.0, [1.0], how="stochastic", probes=64)
    direct, _ = dense_impacts(W, -2.0, np.ones(1), np.zeros((0, 1)))
    assert abs(est.direct[0] - direct[0]) < 4 * est.multipliers.adi_se < 0.1


def test_standard_error_of_each_lag():
    """At alpha = 0 lag j needs tr(W^j) only: exact for j <= 2, probes for 3."""
    op, _, _ = raster(-1.0, 20)
    m = mess_impacts(op, 0.0, [1.0], np.ones((3, 1)), how="stochastic").multipliers
    assert m.adi_se == m.durbin_se[0] == m.durbin_se[1] == 0.0
    assert m.durbin_se[2] > 0


def test_simulated_standard_errors():
    """The total impact b e^-a against the delta method, small variances."""
    op, _, _ = raster(-1.0, 20)
    cov = np.diag([1e-4, 4e-4])
    imp = mess_impacts(op, -0.7, [2.0], cov=cov, draws=4000)
    se = math.exp(0.7) * math.sqrt(1e-4 + 4 * 4e-4)
    assert imp.se["total"][0] == pytest.approx(se, rel=0.05)
    assert imp.draws["direct"].shape == (4000, 1)
    for bad in ({}, {"cov": np.eye(3)}):
        with pytest.raises(ValueError, match="cov"):
            mess_impacts(op, -0.7, [2.0], draws=10, **bad)
    with pytest.raises(ValueError, match="how"):
        mess_impacts(op, -0.7, [2.0], how="exact")


# -- spreg-style interface -----------------------------------------------------------
def test_facade(columbus):
    y, x, w = (columbus[key] for key in ("y", "x", "w"))
    m = ML_MESS(y, x, w, name_y="HOVAL", name_x=["INC", "CRIME"], name_ds="columbus")
    fit = SpatialMESS(w).fit(y, np.column_stack([np.ones(len(y)), x]))
    np.testing.assert_array_equal(m.betas, fit.betas)
    assert m.alpha == m.betas[-1, 0]
    assert m.rho == pytest.approx(1 - math.exp(m.alpha))
    assert m.k == 4
    assert m.aic == pytest.approx(-2 * m.logll + 2 * 4)
    assert m.schwarz == pytest.approx(-2 * m.logll + 4 * math.log(49))
    assert m.pr2_e == pytest.approx(np.corrcoef(y[:, 0], m.predy_e[:, 0])[0, 1] ** 2)
    np.testing.assert_allclose(m.e_pred, y - m.predy_e)
    np.testing.assert_allclose(m.predy, y - m.u)
    assert m.pr2 == pytest.approx(np.corrcoef(y[:, 0], m.predy[:, 0])[0, 1] ** 2)
    S = sl.expm(-m.alpha * w.sparse.toarray())
    adi, ati = np.trace(S) / 49, S.sum() / 49
    assert m.sp_multipliers["full"] == pytest.approx((adi, ati - adi, ati))
    np.testing.assert_allclose(m.output["std_err"].astype(float), fit.std_err)
    assert m.name_x == ["CONSTANT", "INC", "CRIME", "alpha"]
    text = m.summary
    for part in (
        "MATRIX EXPONENTIAL SPATIAL SPECIFICATION",
        f"rho = 1 - exp(alpha):{m.rho:12.4f}",
        "z-Statistic",
        "MESS MODEL IMPACTS",
    ):
        assert part in text
    for name, b in zip(["INC", "CRIME"], m.betas[1:3, 0], strict=True):
        row = [name, *(f"{b * k:.4f}" for k in (adi, ati - adi, ati))]
        assert row in [line.split() for line in text.splitlines()]
    assert "MESS MODEL IMPACTS" not in ML_MESS(y, x, w, spat_impacts=None).summary


@pytest.mark.parametrize("slx_vars", ["All", [False, True]])
def test_facade_slx_and_impacts(columbus, slx_vars):
    y, x, w = (columbus[key] for key in ("y", "x", "w"))
    m = ML_MESS(y, x, w, slx_lags=2, slx_vars=slx_vars, name_x=["INC", "CRIME"],
                impacts_kw={"draws": 50})  # fmt: skip
    W = w.sparse.toarray()
    keep = [0, 1] if slx_vars == "All" else [1]
    X = np.column_stack([np.ones(49), x, W @ x[:, keep], W @ W @ x[:, keep]])
    np.testing.assert_allclose(m.betas, SpatialMESS(w).fit(y, X).betas, rtol=1e-5)
    theta = np.zeros((2, 2))
    theta[:, keep] = m.betas[3:-1, 0].reshape(2, -1)
    direct, total = dense_impacts(W, m.alpha, m.betas[1:3, 0], theta)
    imp = m.impacts["full"]
    np.testing.assert_allclose(imp.direct, direct, rtol=1e-8)
    np.testing.assert_allclose(imp.total, total, rtol=1e-8)
    assert imp.names == ["INC", "CRIME"]
    # the same draws from the covariance of (beta, theta, alpha), zeros included
    at = [0, 1, *(2 + i for i in keep), *(4 + i for i in keep), 6]
    cov = np.zeros((7, 7))
    cov[np.ix_(at, at)] = m.vm[1:, 1:]
    ref = mess_impacts(w, m.alpha, m.betas[1:3, 0], theta, cov=cov, draws=50)
    for key in ("direct", "indirect", "total"):
        np.testing.assert_allclose(imp.se[key], ref.se[key], rtol=1e-6)
    assert "WITH SLX" in m.title


def test_ml_lag_and_mess_agree_without_dependence():
    """At rho = alpha = 0 the models are the same, and so are their SEs of X."""
    op, y, x = raster(0.0, 40)
    lag = torchspreg.ML_Lag(y, x, op, method="ord", spat_impacts=None)
    mess = ML_MESS(y, x, op, spat_impacts=None)
    assert mess.rho == pytest.approx(lag.rho, abs=1e-3)
    np.testing.assert_allclose(mess.betas[:-1], lag.betas[:-1], atol=1e-3)
    np.testing.assert_allclose(mess.std_err[:-1], lag.std_err[:-1], rtol=2e-2)
    assert mess.logll == pytest.approx(lag.logll, abs=0.1)
