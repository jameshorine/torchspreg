import numpy as np
import pytest
import torch

from torchspreg import SpatialError, SpatialLag
from torchspreg.nn import SpatialErrorNLL, SpatialLagNLL


def _X(columbus):
    return torch.from_numpy(np.column_stack([np.ones(49), columbus["x"]]))


@pytest.mark.parametrize(
    ("nll_cls", "fit_cls"),
    [(SpatialLagNLL, SpatialLag), (SpatialErrorNLL, SpatialError)],
)
def test_nll_equals_ml_at_estimate(columbus, nll_cls, fit_cls):
    X = _X(columbus)
    y = torch.from_numpy(columbus["y"])
    fit = fit_cls(columbus["w"], method="full").fit(y, X)
    nll = nll_cls(columbus["w"], method="full")
    mean = X @ torch.from_numpy(fit.betas[:3])
    rho = torch.tensor(fit.spatial, dtype=torch.float64)
    assert float(nll(y, mean, rho)) == pytest.approx(-fit.logll, rel=1e-9)
    assert float(nll(y, mean, rho, torch.tensor(fit.sig2))) == pytest.approx(
        -fit.logll, rel=1e-9
    )


@pytest.mark.parametrize(
    ("nll_cls", "fit_cls"),
    [(SpatialLagNLL, SpatialLag), (SpatialErrorNLL, SpatialError)],
)
def test_gradient_training_reaches_mle(columbus, nll_cls, fit_cls):
    X = _X(columbus)
    y = torch.from_numpy(columbus["y"])
    fit = fit_cls(columbus["w"], method="full", epsilon=1e-10).fit(y, X)
    nll = nll_cls(columbus["w"], method="cheb", probes="exact", order=80)
    beta = torch.zeros(3, 1, dtype=torch.float64, requires_grad=True)
    raw = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [beta, raw],
        max_iter=200,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-14,
    )

    def closure():
        opt.zero_grad()
        loss = nll(y, X @ beta, torch.tanh(raw))
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    assert float(torch.tanh(raw).detach()) == pytest.approx(fit.spatial, abs=1e-5)
    np.testing.assert_allclose(beta.detach().numpy(), fit.betas[:3], rtol=1e-5)


def test_nll_rejects_lu(columbus):
    with pytest.raises(ValueError, match="differentiable"):
        SpatialLagNLL(columbus["w"], method="lu")


def test_nll_shape_check(columbus):
    nll = SpatialLagNLL(columbus["w"], method="full")
    with pytest.raises(ValueError, match="single column"):
        nll(
            torch.zeros(49, 2, dtype=torch.float64),
            torch.zeros(49, 2, dtype=torch.float64),
            torch.tensor(0.1),
        )
