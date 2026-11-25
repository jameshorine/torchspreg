r"""Differentiable spatial likelihoods as ``torch.nn`` modules.

These let a spatial lag or spatial error likelihood serve as the loss of any
torch model, so the mean can come from a neural network, a GAM, or anything
else that autograd can differentiate:

* :class:`SpatialLagNLL` -- :math:`y = \rho W y + \mu(X) + \varepsilon`
* :class:`SpatialErrorNLL` -- :math:`y = \mu(X) + u,\; u = \lambda W u + \varepsilon`

Both include the log-Jacobian :math:`\log|I - \rho W|`, computed matrix-free
(``method="cheb"`` by default), and are differentiable in the mean, the
spatial parameter and :math:`\sigma^2`. Keep the spatial parameter in (-1, 1),
for example with ``rho = torch.tanh(raw_rho)``.

Examples
--------
>>> import numpy as np, torch
>>> from torchspreg import RasterWeights
>>> from torchspreg.nn import SpatialLagNLL
>>> op = RasterWeights(np.ones((20, 20), dtype=bool), contiguity="rook")
>>> nll = SpatialLagNLL(op, method="cheb", probes="exact", order=40)
>>> y = torch.randn(op.n, dtype=torch.float64)
>>> raw = torch.zeros((), dtype=torch.float64, requires_grad=True)
>>> loss = nll(y, torch.zeros_like(y), torch.tanh(raw))
>>> loss.backward()
>>> raw.grad is not None
True
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ._config import to_cpu64, to_device
from .logdet import make_logdet
from .operators import as_operator

__all__ = ["SpatialLagNLL", "SpatialErrorNLL"]

_LN2PI = math.log(2.0 * math.pi)


class _SpatialNLL(nn.Module):
    def __init__(self, w, method="cheb", device=None, dtype=None, **logdet_kw):
        super().__init__()
        self.op = as_operator(w, device=device, dtype=dtype)
        self.logdet = make_logdet(self.op, method, **logdet_kw)
        if not self.logdet.differentiable:
            raise ValueError(f"method {method!r} is not differentiable in rho")

    def _nll(self, r, spatial, sigma2):
        n = r.shape[0]
        ssr = to_cpu64((r * r).sum())
        logdet = self.logdet(spatial)
        if sigma2 is None:
            # sigma^2 profiled out at its ML value ssr / n
            return 0.5 * n * (_LN2PI + torch.log(ssr / n) + 1.0) - logdet
        sigma2 = to_cpu64(torch.as_tensor(sigma2))
        return 0.5 * n * (_LN2PI + torch.log(sigma2)) + 0.5 * ssr / sigma2 - logdet

    def _prep(self, y, mean):
        y = y.reshape(self.op.n, -1)
        mean = mean.reshape(self.op.n, -1)
        if y.shape[1] != 1 or mean.shape[1] != 1:
            raise ValueError("y and mean must each be a single column")
        dev, dt = self.op.device, self.op.dtype
        return to_device(y, dev, dt), to_device(mean, dev, dt)


class SpatialLagNLL(_SpatialNLL):
    r"""Negative log-likelihood of :math:`y = \rho W y + \mu + \varepsilon`.

    Parameters
    ----------
    w : weights or WeightsOperator
        Row-standardized spatial weights.
    method : {"cheb", "mc", "full", "ord"}
        Log-determinant method (must be differentiable; not ``"lu"``).
    device, dtype
        Device and dtype for n-length work.
    **logdet_kw
        ``order``, ``probes``, ``probe_batch``, ``seed`` for matrix-free methods.
    """

    def forward(self, y, mean, rho, sigma2=None):
        """Return the negative log-likelihood (scalar float64 CPU tensor).

        Parameters
        ----------
        y : torch.Tensor, shape (n,) or (n, 1)
            Observed outcome.
        mean : torch.Tensor, shape (n,) or (n, 1)
            Mean component :math:`\\mu` (e.g. ``X @ beta`` or a network output).
        rho : torch.Tensor (scalar)
            Spatial autoregressive parameter in (-1, 1).
        sigma2 : torch.Tensor (scalar), optional
            Error variance. If omitted it is profiled out (concentrated
            likelihood), which is usually the better training objective.
        """
        y, mean = self._prep(y, mean)
        rho_d = to_device(torch.as_tensor(rho), self.op.device, self.op.dtype)
        r = y - rho_d * self.op.matmat(y) - mean
        return self._nll(r, torch.as_tensor(rho), sigma2)


class SpatialErrorNLL(_SpatialNLL):
    r"""Negative log-likelihood of
    :math:`y = \mu + u,\; u = \lambda W u + \varepsilon`.

    Parameters are the same as :class:`SpatialLagNLL`.
    """

    def forward(self, y, mean, lam, sigma2=None):
        """Return the negative log-likelihood (scalar float64 CPU tensor).

        Parameters
        ----------
        y, mean : torch.Tensor, shape (n,) or (n, 1)
            Observed outcome and mean component.
        lam : torch.Tensor (scalar)
            Spatial error parameter in (-1, 1).
        sigma2 : torch.Tensor (scalar), optional
            Error variance; profiled out when omitted.
        """
        y, mean = self._prep(y, mean)
        lam_d = to_device(torch.as_tensor(lam), self.op.device, self.op.dtype)
        u = y - mean
        e = u - lam_d * self.op.matmat(u)
        return self._nll(e, torch.as_tensor(lam), sigma2)
