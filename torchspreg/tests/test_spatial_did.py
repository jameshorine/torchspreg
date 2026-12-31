"""Difference-in-differences with spatial spillovers: two-way PanelFE with the
exposure W D_t (user guide, spatial-did), against known effects and a
regression with explicit unit and period dummies (#246)."""

import numpy as np
import pytest
import spreg
import torch
from _parity import CLOSED_RTOL
from libpysal.weights import lat2W
from scipy.linalg import helmert

from torchspreg import PanelFE, PanelOperator, RasterWeights, lm_tests, moran_res

TAU, DELTA, BETA = 1.0, 0.6, 0.5
KW = dict(slx_lags=1, slx_vars=[True, False], time_effects=True)
NAMES = dict(name_y="y", name_x=["D", "X"])


def dense_queen(side):
    """Row-standardized queen weights, cell by cell (independent of the package)."""
    r, c = (a.ravel() for a in np.indices((side, side)))
    dist = np.maximum(abs(r[:, None] - r), abs(c[:, None] - c))
    W = (dist == 1).astype(float)
    return W / W.sum(1, keepdims=True)


def layout(side, kind):
    """Treated cells: a block with holes plus scattered cells (a solid block makes
    D and W D nearly collinear), or cells no two of which are neighbours."""
    r, c = (a.ravel() for a in np.indices((side, side)))
    if kind == "clustered":
        block = (r < side // 2) & (c < side // 2 + 1)
        return np.where(block, (r + 2 * c) % 5 > 0, (r + 2 * c) % 9 == 0)
    return (r % 2 == 0) & (c % 2 == 0)


def simulate(side=20, T=6, kind="clustered", sigma=1.0, seed=0):
    """A panel treated from period T // 2 on, with effects correlated with D."""
    rng = np.random.default_rng(seed)
    N, d = side * side, layout(side, kind)
    D = np.outer(np.arange(T) >= T // 2, d).astype(float)
    WD = D @ dense_queen(side).T
    alpha = 2.0 * d + rng.normal(size=N)
    X = 0.5 * alpha + rng.normal(size=(T, N))
    y = alpha + np.linspace(0, 1, T)[:, None] + TAU * D + DELTA * WD + BETA * X
    y = y + sigma * rng.normal(size=(T, N))
    return {
        "N": N,
        "T": T,
        "y": y.reshape(-1, 1),
        "x": np.column_stack([D.ravel(), X.ravel()]),
        "WD": WD.reshape(-1, 1),
        "w": RasterWeights(np.ones((side, side), dtype=bool), contiguity="queen"),
    }


def coef(m, name, what="betas"):
    return np.ravel(getattr(m, what))[m.name_x.index(name)]


def test_exact_without_noise():
    p = simulate(sigma=0.0)
    m = PanelFE(p["y"], p["x"], p["w"], **KW, **NAMES)
    got = [coef(m, n) for n in ("D", "W_D", "X")]
    np.testing.assert_allclose(got, [TAU, DELTA, BETA], rtol=1e-10)


def test_recovers_effects():
    p = simulate()
    m = PanelFE(p["y"], p["x"], p["w"], **KW, **NAMES)
    for name, true in (("D", TAU), ("W_D", DELTA), ("X", BETA)):
        se = coef(m, name, "std_err")
        assert abs(coef(m, name) - true) < 3 * se, name
        assert se < true / 3, name  # precise enough for the check to mean something
    assert "FIXED EFFECTS PANEL  WITH SLX(TWO-WAY)" in m.summary
    assert " W_D " in m.summary


@pytest.mark.parametrize("kind", ["clustered", "spread"])
def test_equals_dummy_regression(kind):
    """Estimates, standard errors and degrees of freedom of dense two-way FE."""
    p = simulate(side=10, T=4, kind=kind, seed=1)
    N, T = p["N"], p["T"]
    units = np.kron(np.ones((T, 1)), np.eye(N))
    periods = np.kron(np.eye(T)[:, 1:], np.ones((N, 1)))
    Z = np.hstack([p["x"], periods, p["WD"], units])  # PanelFE's order, then units
    b = np.linalg.solve(Z.T @ Z, Z.T @ p["y"])
    u = p["y"] - Z @ b
    df = N * T - Z.shape[1]
    sig2 = (u**2).sum() / df
    vm = sig2 * np.linalg.inv(Z.T @ Z)

    m = PanelFE(p["y"], p["x"], p["w"], **KW, **NAMES)
    k = len(m.name_x)
    assert m.name_x == ["D", "X", "time_2", "time_3", "time_4", "W_D"]
    assert m.df_resid == df == N * T - N - k
    np.testing.assert_allclose(m.betas, b[:k], rtol=CLOSED_RTOL)
    np.testing.assert_allclose(m.sig2, sig2, rtol=CLOSED_RTOL)
    np.testing.assert_allclose(m.std_err, np.sqrt(np.diag(vm))[:k], rtol=CLOSED_RTOL)
    np.testing.assert_allclose(m.u, u, atol=1e-10)
    np.testing.assert_allclose(m.fixed_effects, b[k:], atol=1e-10)


@pytest.mark.parametrize(("kind", "sign"), [("clustered", 1), ("spread", -1)])
def test_omitted_spillover_bias(kind, sign):
    """tau without W D = tau + delta pi, pi from regressing W D on D and X."""
    p = simulate(kind=kind, seed=2)
    full = PanelFE(p["y"], p["x"], p["w"], **KW, **NAMES)
    short = PanelFE(p["y"], p["x"], p["w"], time_effects=True, **NAMES)
    aux = PanelFE(p["WD"], p["x"], p["w"], time_effects=True, **NAMES)
    gap = coef(short, "D") - coef(full, "D")
    np.testing.assert_allclose(gap, coef(full, "W_D") * coef(aux, "D"), rtol=1e-8)
    assert np.sign(gap) == sign


def test_residual_contrasts():
    """T - 1 orthonormal contrasts give the same regression with N (T - 1) rows,
    whose residuals the spatial tests take; they find a spatial error."""
    p = simulate(seed=3)
    N, T = p["N"], p["T"]
    F = helmert(T)
    P = PanelOperator(p["w"], T - 1)

    def contrasts(a):
        return np.tensordot(F, a.reshape(T, N, -1), 1).reshape((T - 1) * N, -1)

    def check(y):
        m = PanelFE(y, p["x"], p["w"], **KW, **NAMES)
        yc, xc, u = contrasts(m.y), contrasts(m.x), contrasts(m.u)
        b = np.linalg.lstsq(xc, yc, rcond=None)[0]
        np.testing.assert_allclose(b, m.betas, rtol=1e-8)
        np.testing.assert_allclose(yc - xc @ b, u, atol=1e-10)
        assert len(u) - xc.shape[1] == m.df_resid
        np.testing.assert_allclose((u**2).sum() / m.df_resid, m.sig2, rtol=1e-10)
        return moran_res(u, xc, P)["p_norm"], lm_tests(u, yc, xc, P, "lme")["lme"][1]

    assert min(check(p["y"])) > 0.01  # independent errors
    e = torch.from_numpy(np.random.default_rng(4).normal(size=(N * T, 1)))
    We = PanelOperator(p["w"], T) @ e
    assert max(check(p["y"] + 2.0 * We.numpy())) < 1e-6


def test_matches_spreg():
    if not hasattr(pytest.importorskip("spreg.panel_utils"), "time_inv_check"):
        pytest.skip("this spreg's panel module predates time effects (< 1.9.2)")
    p = simulate(side=10, T=4, seed=5)
    w = lat2W(10, 10, rook=False)
    w.transform = "r"
    ref = spreg.PanelFE(p["y"], p["x"], w, **KW, **NAMES)
    ours = PanelFE(p["y"], p["x"], p["w"], **KW, **NAMES)
    assert ours.name_x == ref.name_x
    np.testing.assert_allclose(ours.betas, ref.betas, rtol=CLOSED_RTOL)
    np.testing.assert_allclose(ours.std_err, ref.std_err, rtol=CLOSED_RTOL)
