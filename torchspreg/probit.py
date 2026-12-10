r"""Classic (non-spatial) probit on any device (``spreg.probit``).

:func:`fit_probit` is the torch-native estimator; :class:`BaseProbit` and
:class:`Probit` are drop-in counterparts of the ``spreg`` classes, with the
same arguments, attributes and summary.

The model is :math:`P(y_i = 1) = \Phi(x_i'\beta)`. With :math:`q_i = 2y_i - 1`
and the inverse Mills ratio :math:`\lambda_i = q_i\,\phi(q_i x_i'\beta) /
\Phi(q_i x_i'\beta)`, the log likelihood, gradient and Hessian are

.. math::

    \ell = \sum_i \log\Phi(q_i x_i'\beta), \qquad
    g = X'\lambda, \qquad
    H = -X'\operatorname{diag}\{\lambda \circ (\lambda + X\beta)\}X .

Everything that scales with ``n`` is elementwise on the device: one pass
over row blocks of ``X`` gives :math:`\ell`, :math:`g` and :math:`H` (the
``k x k`` Gram matrix accumulated in float64 on the CPU, as in
:mod:`torchspreg.ols`). :math:`\log\Phi` and :math:`\lambda` are computed from
``erfc`` and ``erfcx``, so they stay finite in the tails where spreg's
``log(norm.cdf(.))`` gives ``-inf`` and its ratio ``0/0``. The optimizer works
on the CPU in float64: spreg's Newton-Raphson (stopping when
:math:`g'H^{-1}g < 10^{-4}`, from the OLS start), or SciPy's BFGS and
Newton-CG exactly as spreg calls them. Nothing ``n x n`` is formed, and the
peak memory is ``X`` plus one row block and the ``n``-vectors of the result.

The fit measures, the likelihood-ratio test, the average partial effects and
the spatial tests on the residuals are in :mod:`torchspreg.diagnostics_probit`.

Examples
--------
>>> import geopandas as gpd, libpysal, torchspreg
>>> from torchspreg.probit import Probit
>>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
>>> y = (gdf[["CRIME"]] > 40).astype(float)
>>> reg = Probit(y, gdf[["INC", "HOVAL"]], name_ds="columbus")
>>> reg.betas.ravel().round(6)
array([ 3.353811, -0.199653, -0.029514])
>>> round(float(reg.mcfadrho), 4)
0.3869
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize as sopt
import torch

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from . import diagnostics_probit as PD  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64
from ._facade import SpregFacade
from .ols import _blocks, _colsum, _cross, _device_of, _tensor

__all__ = ["ProbitFit", "fit_probit", "newton", "BaseProbit", "Probit"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.probit.BaseProbit": (
        "torchspreg.probit.fit_probit: log-likelihood, score and Hessian from "
        "one pass over row blocks on the device (erfc/erfcx, finite in the tails)"
    ),
    "spreg.probit.newton": (
        "torchspreg.probit.newton: the same iteration and stopping rule"
    ),
    "spreg.diagnostics_probit.sp_tests, moran_KP (Probit spat_diag)": (
        "torchspreg.diagnostics_probit.sp_tests, moran_KP: one W product and "
        "exact traces/weighted forms of the WeightsOperator (no W W, W W' or "
        "n x n diagonal); chi2.sf for spreg's chisqprob"
    ),
    "spreg.output._probit_out (sptests_only, Probit sp_tests)": (
        "torchspreg.diagnostics_probit._sp_tests_out: the same table text"
    ),
    "spreg.diagnostics.se_betas, t_stat (Probit)": (
        "torchspreg.diagnostics.se_betas, t_stat (z_stat=True) on betas and vm"
    ),
}

OPTIMIZERS = ("newton", "bfgs", "ncg")
_SQRT1_2 = math.sqrt(0.5)
_SQRT_2_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
#: below this, ``scipy.stats.norm.cdf`` underflows to 0 in float64, and
#: spreg's ``log(norm.cdf(.))`` is ``-inf`` (see ``_Likelihood``)
CDF_UNDERFLOW = -37.6771


# ---------------------------------------------------------------------------
# elementwise kernels (any device, MPS included)
# ---------------------------------------------------------------------------
def ndtr(z: torch.Tensor) -> torch.Tensor:
    r"""Standard normal CDF :math:`\Phi(z) = \tfrac12\operatorname{erfc}(-z/\sqrt2)`.

    ``torch.special.ndtr`` computes :math:`\tfrac12(1 + \operatorname{erf}(z/\sqrt2))`,
    which cancels in the lower tail (it is 0 below ``z = -8.3`` in float64);
    ``erfc`` keeps the relative accuracy of SciPy's ``ndtr``.

    Parameters
    ----------
    z : torch.Tensor

    Returns
    -------
    torch.Tensor
    """
    return 0.5 * torch.special.erfc(-z * _SQRT1_2)


def log_ndtr(z: torch.Tensor) -> torch.Tensor:
    r""":math:`\log\Phi(z)`, finite for every finite ``z``.

    ``torch.special.log_ndtr`` is not implemented on MPS; this uses
    :math:`\Phi(z) = \tfrac12\operatorname{erfcx}(a)e^{-a^2}` with
    :math:`a = -z/\sqrt2` for ``z < 0`` and
    :math:`\log(1 - \tfrac12\operatorname{erfc}(z/\sqrt2))` otherwise.

    Parameters
    ----------
    z : torch.Tensor

    Returns
    -------
    torch.Tensor
    """
    a = z.abs() * _SQRT1_2
    lower = torch.log(0.5 * torch.special.erfcx(a)) - a * a
    upper = torch.log1p(-0.5 * torch.special.erfc(a))
    return torch.where(z < 0, lower, upper)


def mills(z: torch.Tensor) -> torch.Tensor:
    r"""Inverse Mills ratio :math:`\phi(z)/\Phi(z)`, finite for every ``z``.

    For ``z < 0`` it is :math:`\sqrt{2/\pi}/\operatorname{erfcx}(-z/\sqrt2)`
    (no ``0/0`` in the lower tail).

    Parameters
    ----------
    z : torch.Tensor

    Returns
    -------
    torch.Tensor
    """
    a = z.abs() * _SQRT1_2
    lower = _SQRT_2_PI / torch.special.erfcx(a)
    upper = torch.exp(-a * a) * _INV_SQRT_2PI / (1.0 - 0.5 * torch.special.erfc(a))
    return torch.where(z < 0, lower, upper)


# ---------------------------------------------------------------------------
# torch-native estimator
# ---------------------------------------------------------------------------
@dataclass
class ProbitFit:
    r"""Result of :func:`fit_probit` (NumPy, float64).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
        Coefficients.
    vm : ndarray, shape (k, k)
        Variance-covariance matrix, :math:`-H^{-1}` at ``betas``.
    logl : float
        Log likelihood at ``betas``.
    xmean : ndarray, shape (k, 1)
        Column means of ``X``.
    xb : ndarray, shape (n, 1)
        Linear index :math:`X\beta`.
    predy : ndarray, shape (n, 1)
        Predicted probabilities :math:`\Phi(X\beta)`.
    predybin : ndarray of int64, shape (n, 1)
        ``1`` where ``predy > 0.5``.
    phiy : ndarray, shape (n, 1)
        Normal density :math:`\phi(X\beta)`.
    u_naive : ndarray, shape (n, 1)
        Naive residuals ``y - predy``.
    u_gen : ndarray, shape (n, 1)
        Generalized residuals :math:`\phi\,(y - \Phi)/(\Phi(1 - \Phi))`,
        computed as :math:`q\,\phi(qX\beta)/\Phi(qX\beta)` (equal, and finite
        in the tails).
    gradient : ndarray, shape (k,)
        Score at ``betas``.
    warning : bool
        The optimizer hit ``maxiter`` (Newton) or reported a warning flag
        (BFGS, Newton-CG), as spreg.
    iterations : int or None
        Newton iterations (None for SciPy's optimizers).
    passes : int
        Passes over the data (each one ``l``, ``g`` and possibly ``H``).
    optim : str
        Optimizer.
    n, k : int
        Observations and regressors.
    device : torch.device
        Device of the ``n``-length work.
    dtype : torch.dtype
        Its floating dtype.
    phimean : float
        Mean of ``phiy`` (the ``"phimean"`` scale of the marginal effects).
    """

    betas: np.ndarray
    vm: np.ndarray
    logl: float
    xmean: np.ndarray
    xb: np.ndarray
    predy: np.ndarray
    predybin: np.ndarray
    phiy: np.ndarray
    u_naive: np.ndarray
    u_gen: np.ndarray
    gradient: np.ndarray
    warning: bool
    iterations: int | None
    passes: int
    optim: str
    n: int
    k: int
    device: torch.device
    dtype: torch.dtype
    phimean: float = field(default=float("nan"))

    @property
    def std_err(self) -> np.ndarray:
        """Standard errors, shape ``(k,)``."""
        return np.sqrt(np.diag(self.vm))


class _Likelihood:
    """Passes over row blocks of ``[X, q]``; caches the last evaluation.

    SciPy calls the objective and the gradient at the same point one after
    the other; the cache makes that one pass.
    """

    def __init__(self, Y: torch.Tensor, X: torch.Tensor):
        self.X, self.Q = X, 2.0 * Y - 1.0
        self.n, self.k = X.shape
        self.blocks = _blocks(self.n, self.k)
        self.passes = 0
        self._key = None
        self._val = None

    def _beta(self, par) -> torch.Tensor:
        b = torch.as_tensor(np.asarray(par, dtype=np.float64).reshape(-1, 1))
        return b.to(self.X.dtype).to(self.X.device)

    def __call__(self, par, hessian: bool = False, spreg_tails: bool = False):
        r"""``(ll, g, H)`` at ``par``; ``H`` is None unless ``hessian``.

        With ``spreg_tails``, an observation with :math:`q x'\beta` below
        :data:`CDF_UNDERFLOW` makes the log likelihood ``-inf`` and its
        Mills ratio ``phi / 0`` (``inf``, or ``nan`` where the density
        underflows too), as spreg's float64 ``log(norm.cdf(.))`` and
        ``norm.pdf / norm.cdf``. SciPy's line searches react to these
        non-finite trial values, so this keeps BFGS and Newton-CG on spreg's
        path; it only arises at trial points far from the optimum.
        """
        par = np.asarray(par, dtype=np.float64).reshape(-1)
        key = (par.tobytes(), spreg_tails)
        if self._key == key and (self._val[2] is not None or not hessian):
            return self._val
        b = self._beta(par)
        ll, g = 0.0, np.zeros(self.k)
        H = np.zeros((self.k, self.k)) if hessian else None
        for s in self.blocks:
            Xb, qb = self.X[s], self.Q[s]
            xb = Xb @ b
            z = qb * xb
            lam = qb * mills(z)
            if spreg_tails and bool((z < CDF_UNDERFLOW).any()):
                low = z < CDF_UNDERFLOW
                phi = torch.exp(-0.5 * z * z) * _INV_SQRT_2PI
                lam = torch.where(low, qb * phi / 0.0, lam)
                ll = -math.inf
            else:
                ll += float(_colsum(log_ndtr(z))[0])
            g += _cross(Xb, lam)[:, 0]
            if hessian:
                H -= _cross(Xb * (lam * (lam + xb)), Xb)
        self.passes += 1
        self._key, self._val = key, (ll, g, H)
        return self._val

    def start(self) -> np.ndarray:
        """OLS coefficients of ``y`` on ``X`` (spreg's starting values)."""
        xtx, xty = np.zeros((self.k, self.k)), np.zeros(self.k)
        for s in self.blocks:
            Xb = self.X[s]
            xtx += _cross(Xb, Xb)
            xty += _cross(Xb, (self.Q[s] + 1.0) * 0.5)[:, 0]
        self.passes += 1
        return np.linalg.solve(xtx, xty).reshape(-1, 1)

    def final(self, betas: np.ndarray):
        """Everything at ``betas`` in one pass: ``ll, g, H`` and the n-vectors."""
        b = self._beta(betas)
        ll, g = 0.0, np.zeros(self.k)
        H = np.zeros((self.k, self.k))
        xsum, phisum = np.zeros(self.k), 0.0
        keys = ("xb", "predy", "phiy", "u_naive", "u_gen")
        out = {key: np.empty((self.n, 1)) for key in keys}
        for s in self.blocks:
            Xb, qb = self.X[s], self.Q[s]
            xb = Xb @ b
            z = qb * xb
            lam = qb * mills(z)
            ll += float(_colsum(log_ndtr(z))[0])
            g += _cross(Xb, lam)[:, 0]
            H -= _cross(Xb * (lam * (lam + xb)), Xb)
            xsum += _colsum(Xb)
            predy = ndtr(xb)
            phiy = torch.exp(-0.5 * xb * xb) * _INV_SQRT_2PI
            phisum += float(_colsum(phiy)[0])
            yb = (qb + 1.0) * 0.5
            for key, val in zip(keys, (xb, predy, phiy, yb - predy, lam), strict=True):
                out[key][s] = as_cpu64(val)
        self.passes += 1
        out["xmean"] = (xsum / self.n).reshape(-1, 1)
        out["phimean"] = phisum / self.n
        return ll, g, H, out


def newton(flogl, start, fgrad, fhess, maxiter):
    r"""spreg's Newton-Raphson iteration (``spreg.probit.newton``).

    Iterates :math:`\beta \leftarrow \beta - H^{-1}g` until
    :math:`m = g'(-H)^{-1}g < 10^{-4}` or ``maxiter`` steps.

    Parameters
    ----------
    flogl : callable
        Negative log likelihood of the parameters.
    start : ndarray, shape (k, 1)
        Starting values.
    fgrad, fhess : callable
        Gradient and Hessian of the log likelihood.
    maxiter : int
        Maximum number of iterations.

    Returns
    -------
    par : ndarray, shape (k, 1)
        Estimates.
    flogl : float
        ``flogl(par)``.
    warn : int
        1 if ``maxiter`` was reached, else 0.
    iterations : int
        Number of steps taken (spreg returns only the first three values).
    """
    iteration, par, m = 0, start, 1.0
    while iteration < maxiter and m >= 1e-04:
        Hi = -np.linalg.inv(fhess(par))
        g = np.asarray(fgrad(par)).reshape(start.shape)
        Hg = Hi @ g
        par = par + Hg
        iteration += 1
        m = (g.T @ Hg).item()
    warn = int(iteration == maxiter)
    return par, flogl(par), warn, iteration


def _optimize(lik: _Likelihood, start, optim: str, maxiter: int):
    """spreg's ``BaseProbit.par_est``: ``(betas, warning, iterations)``."""
    if optim == "newton":
        par, _, warn, iterations = newton(
            lambda par: -lik(par)[0],
            start,
            lambda par: lik(par, hessian=True)[1],
            lambda par: lik(par, hessian=True)[2],
            maxiter,
        )
        return par.reshape(-1, 1), warn > 0, iterations
    flogl = lambda par: -lik(par, spreg_tails=True)[0]  # noqa: E731
    fgrad = lambda par: -lik(par, spreg_tails=True)[1]  # noqa: E731
    if optim == "bfgs":
        res = sopt.fmin_bfgs(flogl, start, fgrad, full_output=1, disp=0)
        warn = res[6]
    else:
        res = sopt.fmin_ncg(
            flogl,
            start,
            fgrad,
            fhess=lambda par: -lik(par, hessian=True, spreg_tails=True)[2],
            full_output=1,
            disp=0,
        )
        warn = res[5]
    return np.asarray(res[0], dtype=np.float64).reshape(-1, 1), warn > 0, None


def _check_binary(Y: torch.Tensor) -> None:
    if not bool(((Y == 0) | (Y == 1)).all()):
        raise ValueError("y must be binary (0 or 1)")


def fit_probit(
    y,
    x,
    *,
    optim: str = "newton",
    bstart=None,
    maxiter: int = 100,
    device=None,
    dtype=None,
) -> ProbitFit:
    r"""Maximum likelihood probit of a binary ``y`` on ``X``.

    Parameters
    ----------
    y : array-like or torch.Tensor, shape (n,) or (n, 1)
        Binary dependent variable (0 or 1).
    x : array-like or torch.Tensor, shape (n, k)
        Regressors, including the constant if wanted (none is added).
    optim : {"newton", "bfgs", "ncg"}
        spreg's Newton-Raphson, or SciPy's ``fmin_bfgs`` or ``fmin_ncg``
        (called as spreg calls them, with analytic gradient and Hessian).
    bstart : sequence of float, optional
        Starting values; the OLS coefficients by default.
    maxiter : int
        Maximum number of Newton iterations (spreg ignores it for BFGS and
        Newton-CG, and so does this function).
    device : str or torch.device, optional
        Device of the ``n``-length work. Defaults to that of a tensor ``x``,
        else the CPU.
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).

    Returns
    -------
    ProbitFit

    Raises
    ------
    ValueError
        If ``optim`` is unknown, ``bstart`` has the wrong length or ``y`` is
        not binary.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.column_stack([np.ones(5000), rng.normal(size=(5000, 2))])
    >>> y = (X @ [0.5, 1.0, -1.0] + rng.normal(size=5000) > 0).astype(float)
    >>> fit = fit_probit(y, X)
    >>> fit.betas.ravel().round(1)
    array([ 0.5,  1. , -1. ])
    """
    optim = str(optim).lower()
    if optim not in OPTIMIZERS:
        raise ValueError(f"optim must be one of {OPTIMIZERS}, got {optim!r}")
    dev, dt = _device_of(x, device, dtype)
    X = _tensor(x, dev, dt, "x")
    Y = _tensor(y, dev, dt, "y")
    n, k = X.shape
    if Y.shape != (n, 1):
        raise ValueError(f"y must have shape ({n},) or ({n}, 1), got {tuple(Y.shape)}")
    _check_binary(Y)
    lik = _Likelihood(Y, X)
    if bstart is not None and bstart is not False:
        start = np.asarray(bstart, dtype=np.float64).reshape(-1, 1)
        if start.shape[0] != k:
            raise ValueError("Incompatible number of parameters in starting values")
    else:
        start = lik.start()
    betas, warning, iterations = _optimize(lik, start, optim, maxiter)
    ll, g, H, out = lik.final(betas)
    return ProbitFit(
        betas=betas,
        vm=-np.linalg.inv(H),
        logl=ll,
        xmean=out["xmean"],
        xb=out["xb"],
        predy=out["predy"],
        predybin=(out["predy"] > 0.5) * 1,
        phiy=out["phiy"],
        u_naive=out["u_naive"],
        u_gen=out["u_gen"],
        gradient=g,
        warning=bool(warning),
        iterations=iterations,
        passes=lik.passes,
        optim=optim,
        n=n,
        k=k,
        device=X.device,
        dtype=X.dtype,
        phimean=out["phimean"],
    )


# ---------------------------------------------------------------------------
# spreg-compatible classes
# ---------------------------------------------------------------------------
@attributes(
    "mean_y sig2n sig2n_k std_y utu x y",
)
class BaseProbit(SpregFacade):
    r"""Probit without checks or diagnostics (``spreg.probit.BaseProbit``).

    Parameters
    ----------
    y : array, shape (n, 1)
        Binary dependent variable.
    x : array, shape (n, k)
        Regressors, including the constant if wanted (none is added).
    optim : {"newton", "bfgs", "ncg"}
        Optimizer: spreg's Newton-Raphson, or SciPy's BFGS or Newton-CG.
    bstart : list or False
        Starting values (the OLS coefficients when False).
    maxiter : int
        Maximum number of Newton iterations.
    device : str or torch.device, optional
        Device of the ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
        Coefficients.
    vm : ndarray, shape (k, k)
        Variance-covariance matrix (inverse of the negative Hessian).
    logl : float
        Log likelihood.
    xmean : ndarray, shape (k, 1)
        Column means of ``x`` (for the marginal effects).
    q : ndarray, shape (n, 1)
        ``2 y - 1``.
    xb, predy, phiy : ndarray, shape (n, 1)
        Linear index, probabilities :math:`\Phi(x'\beta)` and densities
        :math:`\phi(x'\beta)`.
    predybin : ndarray of int64, shape (n, 1)
        ``1`` where ``predy > 0.5``.
    u_naive, u_gen : ndarray, shape (n, 1)
        Naive (``y - predy``) and generalized residuals.
    u : ndarray, shape (n, 1)
        ``u_naive`` (the facade's residuals).
    warning : bool
        The optimizer did not converge cleanly (as spreg).
    n, k : int
        Observations and regressors.
    optim, bstart, maxiter
        The options.
    torch_fit : ProbitFit
        The underlying torchspreg result.
    device, dtype
        Device and dtype of the fit.
    """

    # a plain instance attribute, as in spreg's BaseProbit (which does not
    # derive from RegressionPropsVM and its cached ``vm`` property)
    vm = None

    def __init__(
        self,
        y,
        x,
        optim="newton",
        bstart=False,
        maxiter=100,
        device=None,
        dtype=None,
    ):
        self._fit_probit(y, x, optim, bstart, maxiter, device, dtype)

    def _fit_probit(self, y, x, optim, bstart, maxiter, device, dtype, X=None):
        """Fit and set spreg's BaseProbit attributes."""
        fit = fit_probit(
            y,
            x if X is None else X,
            optim=optim,
            bstart=None if bstart is None or bstart is False else bstart,
            maxiter=maxiter,
            device=device,
            dtype=dtype,
        )
        self.y = y
        self.q = 2 * y - 1
        self._set_fit(
            fit,
            x=x,
            xmean=fit.xmean,
            optim=optim,
            bstart=bstart,
            maxiter=maxiter,
            betas=fit.betas,
            warning=fit.warning,
            logl=float(fit.logl),
            vm=fit.vm,
            xb=fit.xb,
            predy=fit.predy,
            predybin=fit.predybin,
            phiy=fit.phiy,
            u_naive=fit.u_naive,
            u_gen=fit.u_gen,
            u=fit.u_naive,
        )
        self.device, self.dtype = fit.device, fit.dtype


@attributes(
    "device dtype k mean_y n name_ds name_w name_x name_y sig2n sig2n_k std_y utu x y",
)
class Probit(BaseProbit):
    """Classic probit with fit measures and marginal effects (``spreg.Probit``).

    A drop-in counterpart of :class:`spreg.Probit`: same arguments, attribute
    names, types and summary. The likelihood passes run on any torch device
    (see :func:`fit_probit`); the diagnostics come from
    :mod:`torchspreg.diagnostics_probit`.

    Parameters
    ----------
    y : array or pandas object, shape (n, 1) or (n,)
        Binary dependent variable.
    x : array or pandas object, shape (n, k)
        Independent variables, excluding the constant.
    w : Graph, W, sparse matrix or WeightsOperator, optional
        Spatial weights; needed for ``slx_lags > 0`` and ``spat_diag``. Stored
        as given in ``w``. In those cases a WeightsOperator sets the device of
        the fit (moved to ``device``/``dtype`` when they are given).
    slx_lags : int
        Number of spatial lags of ``x`` to include (SLX probit); the lags are
        built on the device (:func:`torchspreg.spatial_lags`).
    slx_vars : "All" or list of bool
        Which columns of ``x`` are lagged.
    optim : {"newton", "bfgs", "ncg"}
        Optimizer: spreg's Newton-Raphson, or SciPy's BFGS or Newton-CG.
    bstart : list or False
        Starting values (the OLS coefficients when False).
    scalem : {"phimean", "xmean"}
        Scale of the marginal effects: the mean density (average partial
        effects) or the density at the means of ``x``.
    predflag : bool
        Stored as spreg does. spreg does not pass it on to its report, so the
        confusion matrix is not printed either; it is in ``predtable``.
    maxiter : int
        Maximum number of Newton iterations.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    spat_diag : bool
        Spatial tests on the residuals: Pinkse, Kelejian-Prucha and
        Pinkse-Slade (:func:`~torchspreg.diagnostics_probit.sp_tests`).
    latex : bool
        LaTeX summary tables.
    lr_df : int, optional
        Degrees of freedom of the LR test. spreg uses ``k``, counting the
        constant, although the null model imposes ``k - 1`` restrictions;
        None keeps spreg's ``k``, pass ``k - 1`` for the textbook test (see
        :func:`torchspreg.diagnostics_probit.probit_lrtest`).
    device : str or torch.device, optional
        Device of the ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas, vm, std_err, z_stat
        Coefficients, their variance matrix, standard errors and
        ``(z, p-value)`` pairs.
    logl : float
        Log likelihood.
    predtable : dict
        Prediction table (:func:`~torchspreg.diagnostics_probit.pred_table`).
    fit : dict
        ``TPR``, ``TNR``, ``BA`` and ``PREDPC`` (percentages).
    predpc : float
        ``fit["PREDPC"]``.
    LRtest : dict
        ``L0``, ``likr``, ``df`` and ``p-value`` of the LR test that all slopes
        are zero.
    L0 : float
        Log likelihood of the constant-only model.
    LR : tuple
        ``(likr, p-value)``.
    mcfadrho : float
        McFadden's rho, ``1 - logl / L0``.
    scale : ndarray
        Scale of the marginal effects (shape ``(1,)`` for ``"phimean"``,
        ``(1, 1)`` for ``"xmean"``, as spreg).
    slopes, slopes_std_err : ndarray, shape (k - 1, 1)
        Marginal effects and their delta-method standard errors.
    slopes_vm : ndarray, shape (k - 1, k - 1)
        Their variance-covariance matrix.
    slopes_z_stat : list of tuple
        ``(z, p-value)`` of the marginal effects.
    Pinkse_error, KP_error, PS_error : ndarray, shape (2,)
        ``[statistic, p-value]`` of the spatial tests. Only with
        ``spat_diag=True``.
    q, xb, predy, predybin, phiy, u_naive, u_gen, u, xmean, warning
        As :class:`BaseProbit`.
    w
        The weights as given.
    slx_lags, optim, bstart, scalem, predflag, maxiter
        The options.
    slx_vars : "All" or list of bool
        The ``slx_vars`` option. Only with ``slx_lags > 0``.
    title, summary, output, other_top, other_mid
        spreg's report.
    torch_fit : ProbitFit
        The underlying torchspreg result.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y = (gdf[["CRIME"]] > 40).astype(float)
    >>> reg = Probit(y, gdf[["INC", "HOVAL"]], w, slx_lags=1)
    >>> reg.name_x
    ['CONSTANT', 'INC', 'HOVAL', 'W_INC', 'W_HOVAL']
    >>> reg.fit["PREDPC"] > 80
    np.True_
    """

    def __init__(
        self,
        y,
        x,
        w=None,
        slx_lags=0,
        slx_vars="All",
        optim="newton",
        bstart=False,
        scalem="phimean",
        predflag=False,
        maxiter=100,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        spat_diag=False,
        latex=False,
        lr_df=None,
        device=None,
        dtype=None,
    ):
        if spat_diag and w is None:
            raise ValueError("A weights matrix w must be provided for spat_diag.")
        if scalem not in PD.SCALEM:
            raise ValueError(f"scalem must be one of {PD.SCALEM}, got {scalem!r}")
        y, x, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        X = op = None
        if slx_lags > 0:
            op = self._set_weights(w, name_w, device=device, dtype=dtype)
            X, x, _ = self._slx(op, x, slx_lags, slx_vars)
        else:
            self.name_w = C.name_w(name_w, w)
            self.slx_lags = slx_lags
            if spat_diag:
                op = PD._operator(w, self.n, device=device, dtype=dtype)
        if op is not None:
            device, dtype = op.device, op.dtype
        self._fit_probit(y, x, optim, bstart, maxiter, device, dtype, X=X)

        self.title = "CLASSIC PROBIT ESTIMATOR"
        if slx_lags > 0:
            self.title += " WITH SPATIALLY LAGGED X (SLX)"
        self.scalem = scalem
        self.predflag = predflag
        self.w = w

        self.std_err = D.se_betas(self.vm)
        self.z_stat = D.t_stat(self.betas, self.vm, z_stat=True)

        self.predtable = PD.pred_table(self)
        self.fit = PD.probit_fit(self)
        self.predpc = self.fit["PREDPC"]
        self.LRtest = PD.probit_lrtest(self, df=lr_df)
        self.L0 = self.LRtest["L0"]
        self.LR = (self.LRtest["likr"], self.LRtest["p-value"])
        self.mcfadrho = PD.mcfad_rho(self)
        (
            self.scale,
            self.slopes,
            self.slopes_vm,
            self.slopes_std_err,
            self.slopes_z_stat,
        ) = PD.probit_ape(self)
        if spat_diag:
            (
                self.Pinkse_error,
                self.KP_error,
                self.PS_error,
            ) = PD._sp_tests(
                op, self.predy, self.phiy, self.u_naive, self.u_gen, self.xb
            )

        self._set_output(self.name_x, ["o"] + ["x"] * (len(self.name_x) - 1))
        self.other_top, self.other_mid, other_end = C._probit_out(
            reg=self, spat_diag=spat_diag
        )
        self._summarize(vm=vm, robust=None, other_end=other_end, latex=latex)
