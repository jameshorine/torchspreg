r"""Matrix exponential spatial specification (MESS) by maximum likelihood.

.. math::

    e^{\alpha W} y = X\beta + \varepsilon, \qquad
    \varepsilon \sim N(0, \sigma^2 I)

(LeSage and Pace, 2007). The matrix exponential takes the place of the spatial
lag model's :math:`I - \rho W`; with a row-standardized ``W`` the two have the
same row sums at :math:`\rho = 1 - e^{\alpha}`, so a negative
:math:`\alpha` is positive spatial dependence.

Its log-determinant is :math:`\log|e^{\alpha W}| = \alpha\,\mathrm{tr}(W) = 0`
for weights with a zero diagonal. The likelihood therefore needs no
log-determinant and its information matrix only :math:`\mathrm{tr}(W^2)` and
:math:`\mathrm{tr}(W'W)`, which are exact for sparse and raster weights: nothing
in the fit is then stochastic or ``n x n``, at any ``n``. A custom operator that
defines only products gets them from random probes.
"""

from __future__ import annotations

import contextlib
import math
import warnings

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from ._attrdoc import attributes
from ._config import CPU64, as_cpu64, to_cpu64, to_device
from ._facade import SpregFacade
from ._output import pr2_spatial
from ._probes import probe_batches
from ._spreg_compat import _impact_selection
from .dgp import _expm_action, _growth, _taylor_order
from .impacts import Impacts, Multipliers
from .logdet import EigLogDet
from .models import _LN2PI, MLFit, _Columns, _gram, _SpatialML, _sum_sq
from .operators import WeightsOperator, as_operator
from .solve import _DENSE_TRACE_MAX_N, Traces

__all__ = ["ML_MESS", "SpatialMESS", "mess_impacts"]

#: grid on [-1, 1] around each centre; brackets the minimum
_GRID = np.linspace(-1.0, 1.0, 81)
#: centres 0, 2, ..., _SCAN on both sides are always searched, further ones up
#: to _MAX_CENTRE while the best point is at the edge (alpha times _growth(W))
_SCAN, _MAX_CENTRE = 4, 30


@contextlib.contextmanager
def _any_scale():
    """Drop ``as_operator``'s warning: alpha has no search interval that
    assumes row-standardized weights."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The weights are not row-standardized")
        yield


def _operator(w, device=None, dtype=None) -> WeightsOperator:
    with _any_scale():
        return as_operator(w, device=device, dtype=dtype)


@attributes("device dtype epsilon model op")
class SpatialMESS:
    r"""Maximum-likelihood matrix exponential spatial specification.

    :math:`e^{\alpha W} y = X\beta + \varepsilon`

    Parameters
    ----------
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights with a zero diagonal. The model is defined for any
        scaling of ``W``; :math:`\rho = 1 - e^{\alpha}` needs a
        row-standardized one.
    device : str or torch.device, optional
        Device for ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype for ``n``-length work (float64; float32 on MPS).
    epsilon : float
        Absolute tolerance on alpha for the bounded scalar search.

    Notes
    -----
    With ``M`` the projection off ``X``, the concentrated likelihood is
    maximal where :math:`\lVert M e^{\alpha W} y \rVert^2` is minimal. Around a
    centre :math:`c`, :math:`e^{\alpha W} y = \sum_j (\alpha - c)^j\, W^j
    (e^{cW} y) / j!`, so the sum of squares is a polynomial in
    :math:`\alpha - c` whose coefficients are one Gram matrix: products with
    ``W`` are needed per centre, not per evaluation.

    The likelihood can have more than one maximum, in particular with spatial
    lags of the regressors in ``X``. The search therefore covers
    :math:`|\alpha| \le 5` (for row-standardized weights) on a fine grid, and
    goes further while the best point is at the edge, before it refines the
    best one.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, numpy as np
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> g = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> X = np.column_stack([np.ones(49), gdf[["INC", "CRIME"]]])
    >>> fit = SpatialMESS(g).fit(gdf["HOVAL"], X)
    >>> round(fit.spatial, 4)
    -0.2001
    """

    model = "mess"
    _prepare = _SpatialML._prepare

    def __init__(self, w, device=None, dtype=None, epsilon: float = 1e-7):
        self.op = _operator(w, device=device, dtype=dtype)
        self.device, self.dtype = self.op.device, self.op.dtype
        self.epsilon = float(epsilon)

    def _sum_of_squares(self, z, cols, XtX, g):
        """``t -> ||M e^{(t / g) W} z||^2`` for ``|t| <= 1``."""
        q, k = _taylor_order(1.0, self.dtype), cols.k
        E = torch.empty(z.shape[0], q + 1, device=self.device, dtype=self.dtype)
        v = z
        for j in range(q + 1):  # M W^j z / j!, one column at a time
            if j:
                v = self.op.matmat(v) / (j * g)
            b = np.linalg.solve(XtX, cols.gram(v)[:k, k])
            E[:, j : j + 1] = v - cols.predict(b)
        G = _gram(E)

        def sse(t):
            p = np.asarray(t, dtype=np.float64)[..., None] ** np.arange(q + 1)
            return np.maximum(np.einsum("...i,ij,...j", p, G, p), np.finfo(float).tiny)

        return sse

    def _search(self, y, cols, XtX):
        """The alpha that minimizes the sum of squares, and evaluations used."""
        if self.op.trace_wtw == 0.0:
            raise ValueError("the weights have no links, so alpha is not identified")
        g, nfev = _growth(self.op), 0
        best, at = math.inf, 0.0  # smallest sum of squares and its alpha * g
        for side in (-1, 1):
            z, centre = y, 0
            while abs(centre) <= _SCAN or at == centre - side:
                if abs(centre) > _MAX_CENTRE:
                    raise ValueError(
                        "no maximum of the likelihood was found for |alpha| up to "
                        f"{_MAX_CENTRE / g:.3g}"
                    )
                if centre:
                    z = _expm_action(self.op, 2 * side / g, z)
                if centre or side < 0:  # the window around 0 is searched once
                    f = self._sum_of_squares(z, cols, XtX, g)(_GRID)
                    nfev += _GRID.size
                    i = int(np.argmin(f))
                    if f[i] < best:
                        best, at = float(f[i]), centre + _GRID[i]
                centre += 2 * side
        # expand again at the best grid point, for accuracy
        sse = self._sum_of_squares(_expm_action(self.op, at / g, y), cols, XtX, g)
        step = _GRID[1] - _GRID[0]
        res = minimize_scalar(
            lambda t: math.log(sse(t)),
            bounds=(-step, step),
            method="bounded",
            options={"xatol": self.epsilon * g},
        )
        return float((at + res.x) / g), nfev + int(res.nfev)

    def fit(self, y, X) -> MLFit:
        r"""Fit the model.

        Parameters
        ----------
        y : array-like or torch.Tensor, shape (n,) or (n, 1)
            Dependent variable.
        X : array-like or torch.Tensor, shape (n, k)
            Regressors, including a constant column if wanted.

        Returns
        -------
        MLFit
            ``betas`` are the regression coefficients, then alpha, which is
            also ``spatial``. ``u`` is :math:`e^{\alpha W}y - X\beta`,
            ``predy`` is ``y - u``, and ``extra`` has the reduced-form
            ``predy_e`` :math:`= e^{-\alpha W}X\beta` and ``e_pred``. ``vm1``
            is the covariance matrix of (beta, alpha, sigma^2) from the
            expected information matrix. ``traces`` holds
            :math:`\mathrm{tr}(W) = 0`, :math:`\mathrm{tr}(W^2)` and
            :math:`\mathrm{tr}(W'W)`.
        """
        y_t, X_t = self._prepare(y, X)
        n, k = X_t.shape
        cols = _Columns(X_t)
        XtX = cols.gram()
        alpha, nfev = self._search(y_t, cols, XtX)

        Sy = _expm_action(self.op, alpha, y_t)
        b = np.linalg.solve(XtX, cols.gram(Sy)[:k, k])
        xb = cols.predict(b)
        u_t = Sy - xb
        sig2 = _sum_sq(u_t) / n
        logll = -0.5 * n * (_LN2PI + math.log(sig2) + 1.0)
        predy_e_t = _expm_action(self.op, -alpha, xb)

        # d e^{aW}/da = W e^{aW}: the score is -e'W(Xb + e) / sig2
        Gq = cols.gram(self.op.matmat(xb))
        Xq, qq = Gq[:k, k], Gq[k, k]
        t2, t3 = self.op.trace_w2, self.op.trace_wtw
        info = np.zeros((k + 2, k + 2))
        info[:k, :k] = XtX / sig2
        info[:k, k] = info[k, :k] = -Xq / sig2
        info[k, k] = t2 + t3 + qq / sig2
        info[k + 1, k + 1] = n / (2.0 * sig2**2)
        vm1 = np.linalg.inv(info)

        se = self.op.estimate_se
        y_np, u, predy_e = as_cpu64(y_t), as_cpu64(u_t), as_cpu64(predy_e_t)
        return MLFit(
            model=self.model,
            betas=np.vstack([b[:, None], [[alpha]]]),
            spatial=alpha,
            sig2=sig2,
            logll=logll,
            u=u,
            predy=y_np - u,
            vm=vm1[:-1, :-1],
            vm1=vm1,
            traces=Traces(
                t1=0.0,
                t2=t2,
                t3=t3,
                t3_se=se.get("trace_wtw", 0.0),
                how="stochastic" if se else "exact",
            ),
            method="none",
            n=n,
            nfev=nfev,
            logdet_error_bound=0.0,
            extra={"predy_e": predy_e, "e_pred": y_np - predy_e},
        )

    def log_likelihood(self, y, X, beta, alpha, sigma2) -> torch.Tensor:
        r"""Full log-likelihood, differentiable in ``beta``, ``alpha``, ``sigma2``.

        .. math::

            \ell = -\tfrac{n}{2}\log(2\pi\sigma^2)
            - \tfrac{1}{2\sigma^2}\lVert e^{\alpha W} y - X\beta \rVert^2

        Parameters
        ----------
        y, X : array-like or torch.Tensor
            Data, as in :meth:`fit`.
        beta : torch.Tensor, shape (k,) or (k, 1)
        alpha, sigma2 : torch.Tensor (scalar)

        Returns
        -------
        torch.Tensor
            Scalar float64 tensor on the CPU.
        """
        y_t, X_t = self._prepare(y, X)
        beta = torch.as_tensor(beta, **CPU64).reshape(-1, 1)
        alpha = torch.as_tensor(alpha, **CPU64)
        sigma2 = torch.as_tensor(sigma2, **CPU64)
        r = _expm_action(
            self.op, to_device(alpha, self.device, self.dtype), y_t
        ) - X_t @ to_device(beta, self.device, self.dtype)
        ssr = to_cpu64((r * r).sum())
        return -0.5 * y_t.shape[0] * (_LN2PI + torch.log(sigma2)) - 0.5 * ssr / sigma2


# -- impacts ---------------------------------------------------------------------
def _row_sum_moments(op, P: int, g: float) -> np.ndarray:
    """``1'(W/g)^p 1 / n`` for ``p = 0, ..., P``."""
    v = torch.ones(op.n, 1, device=op.device, dtype=op.dtype)
    out = [1.0]
    for _ in range(P):
        v = op.matmat(v) / g
        out.append(float(as_cpu64(v).mean()))
    return np.array(out)


def _trace_moments(op, P: int, g: float, how: str, probes, probe_batch, seed):
    """``tr((W/g)^p) / n`` for ``p = 0, ..., P``, and the values by probe if any."""
    if how == "dense":
        lam = np.asarray(EigLogDet(op).eigenvalues) / g
        return np.array([(lam**p).real.mean() for p in range(P + 1)]), None
    per, exact = [], False
    for Z, exact in probe_batches(  # noqa: B007 (exact is the same for all blocks)
        op.n, probes, probe_batch, seed, op.device, op.dtype
    ):
        R, rows = Z, [as_cpu64((Z * Z).sum(0))]
        for _ in range(P):
            R = op.matmat(R) / g
            rows.append(as_cpu64((Z * R).sum(0)))
        per.append(np.stack(rows))
    per = np.concatenate(per, axis=1) / op.n
    if exact:
        return per.sum(1), None
    per[:3] = np.array([1.0, 0.0, op.trace_w2 / op.n / g**2])[:, None]  # known exactly
    return per.mean(1), per


def mess_impacts(
    w,
    alpha: float,
    beta,
    theta=None,
    *,
    names=None,
    cov=None,
    draws: int = 0,
    draw_seed: int = 0,
    how: str = "auto",
    probes: int | str = 32,
    probe_batch: int = 16,
    seed: int = 1,
) -> Impacts:
    r"""Direct, indirect and total impacts of a MESS model.

    The effect of regressor :math:`r` is the matrix :math:`S_r = e^{-\alpha W}
    (\beta_r I + \sum_j \theta_{jr} W^j)`. Its average diagonal is the direct
    impact and its average row sum the total impact (LeSage and Pace, 2009).
    Both are power series in :math:`-\alpha` with coefficients
    :math:`\mathrm{tr}(W^p)/(n\,p!)` and :math:`1'W^p1/(n\,p!)`. With a
    row-standardized ``W`` without isolates, the total is
    :math:`e^{-\alpha}(\beta_r + \sum_j \theta_{jr})`.

    Parameters
    ----------
    w : Graph, W, sparse matrix, or WeightsOperator
        Spatial weights of the fit.
    alpha : float
        Spatial parameter.
    beta : array-like, shape (k,)
        Coefficients of the regressors (without the constant).
    theta : array-like, shape (slx_lags, k), optional
        Coefficients of :math:`W^j X` for ``j = 1, ..., slx_lags``, with zeros
        for regressors that are not lagged.
    names : list of str, optional
        Variable names.
    cov : array-like, optional
        Covariance matrix of ``(beta, theta.ravel(), alpha)``. Required when
        ``draws > 0``.
    draws : int
        Number of draws from the asymptotic normal distribution of the
        estimates used to simulate standard errors.
    draw_seed : int
        Seed of the NumPy generator for the draws.
    how : {"auto", "dense", "stochastic"}
        Traces from the eigenvalues of ``W`` (exact, ``O(n^3)``, CPU) or from
        Hutchinson probes (matrix-free; :math:`p \le 2` exact). ``"auto"`` is
        dense for ``n <= 5000``.
    probes, probe_batch, seed
        Hutchinson settings; ``probes="exact"`` uses every unit vector.

    Returns
    -------
    torchspreg.impacts.Impacts
        ``multipliers`` holds the average direct, indirect and total
        multipliers of :math:`e^{-\alpha W}`.

    Examples
    --------
    >>> import libpysal, torchspreg
    >>> w = libpysal.weights.lat2W(10, 10, rook=True)
    >>> w.transform = "r"
    >>> imp = torchspreg.mess_impacts(w, -0.7, [2.0])
    >>> imp.to_frame().round(4).to_numpy().tolist()
    [[2.1418, 1.8857, 4.0275]]
    """
    op = _operator(w)
    if how == "auto":
        how = "dense" if op.n <= _DENSE_TRACE_MAX_N else "stochastic"
    if how not in ("dense", "stochastic"):
        raise ValueError(f"how must be 'auto', 'dense' or 'stochastic', got {how!r}")
    alpha = float(alpha)
    beta = np.asarray(beta, dtype=np.float64).ravel()
    k = beta.size
    theta = np.zeros((0, k)) if theta is None else np.asarray(theta, dtype=np.float64)
    theta = theta.reshape(-1, k)
    lags = theta.shape[0]
    names = [f"x{i + 1}" for i in range(k)] if names is None else list(names)

    params = np.concatenate([beta, theta.ravel(), [alpha]])[None]
    if draws:
        if cov is None:
            raise ValueError("cov is required when draws > 0")
        cov = np.asarray(cov, dtype=np.float64)
        if cov.shape != (params.size, params.size):
            raise ValueError(f"cov must have shape {(params.size, params.size)}")
        rng = np.random.default_rng(draw_seed)
        sim = rng.multivariate_normal(params[0], cov, size=int(draws), method="eigh")
        params = np.vstack([params, sim])

    # powers of W / g, which stay in the range of float32
    g = _growth(op)
    a = params[:, -1] * g
    P = _taylor_order(float(np.abs(a).max()), torch.float64)
    tr, per = _trace_moments(op, P + lags, g, how, probes, probe_batch, seed)
    rs = _row_sum_moments(op, P + lags, g)
    # (-a)^p / p!, one row per parameter vector
    c = np.cumprod(
        np.hstack([np.ones((a.size, 1)), -a[:, None] / np.arange(1, P + 1)]), axis=1
    )
    direct_m = np.stack([g**j * (c @ tr[j : j + P + 1]) for j in range(lags + 1)])
    total_m = np.stack([g**j * (c @ rs[j : j + P + 1]) for j in range(lags + 1)])
    coefs = params[:, :-1].reshape(-1, lags + 1, k)
    direct = np.einsum("jd,djk->dk", direct_m, coefs)
    total = np.einsum("jd,djk->dk", total_m, coefs)
    effects = {"direct": direct, "indirect": total - direct, "total": total}

    adi_se = [0.0] * (lags + 1)
    if per is not None and per.shape[1] > 1:
        for j in range(lags + 1):
            v = g**j * (c[0] @ per[j : j + P + 1])
            adi_se[j] = float(v.std(ddof=1) / math.sqrt(v.size))
    adi, ati = float(direct_m[0, 0]), float(total_m[0, 0])
    sims = {key: v[1:] for key, v in effects.items()} if draws else None
    return Impacts(
        method="full",
        durbin="lesage-pace",
        names=names,
        **{key: v[0] for key, v in effects.items()},
        multipliers=Multipliers(
            method="full",
            adi=adi,
            aii=ati - adi,
            ati=ati,
            pow=P,
            adi_se=adi_se[0],
            durbin=tuple(direct_m[1:, 0].tolist()),
            durbin_se=tuple(adi_se[1:]),
            how=how,
        ),
        se=sims and {key: v.std(0, ddof=1) for key, v in sims.items()},
        draws=sims,
    )


# -- spreg-style interface ---------------------------------------------------------
@attributes(
    (
        "device dtype epsilon k mean_y n name_ds name_w name_x name_y other_top "
        "output sig2n sig2n_k slx_lags slx_vars std_y title utu x y"
    ),
    warning="warning",
)
class ML_MESS(SpregFacade):
    r"""ML matrix exponential spatial specification, with spreg's interface.

    :math:`e^{\alpha W} y = X\beta + \varepsilon`, an alternative to the
    spatial lag model (:class:`ML_Lag`) whose likelihood has no
    log-determinant (LeSage and Pace, 2007). A negative alpha is positive
    spatial dependence; :math:`\rho = 1 - e^{\alpha}` is the comparable
    spatial lag coefficient. spreg has no such estimator: arguments,
    attributes and summary follow :class:`ML_Lag`.

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Independent variables, excluding the constant.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix, or WeightsOperator
        Spatial weights (row-standardized).
    slx_lags : int
        Number of spatial lags of ``x`` to include
        (:func:`torchspreg.spatial_lags`).
    slx_vars : "All" or list of bool
        Which columns of ``x`` are lagged.
    epsilon : float
        Tolerance on alpha for the bounded scalar search.
    spat_impacts : {"full", None}
        Report direct, indirect and total impacts
        (:func:`torchspreg.mess_impacts`). Direct impacts are average
        diagonals, spatial lags of ``x`` included: ``durbin="lesage-pace"``
        of :class:`ML_Lag`.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device : str or torch.device, optional
        Device for n-length computation (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    impacts_kw : dict, optional
        Options for :func:`torchspreg.mess_impacts`: ``draws`` (simulated
        standard errors), ``how``, ``probes``, ...

    Attributes
    ----------
    betas : array, shape (k, 1)
        Coefficients (``x``, then their spatial lags); alpha is last.
    alpha : float
        Spatial parameter.
    rho : float
        Comparable spatial lag coefficient, :math:`1 - e^{\alpha}`.
    u : array, shape (n, 1)
        Residuals, :math:`e^{\alpha W}y - X\beta`.
    predy, predy_e, e_pred : array, shape (n, 1)
        ``y - u``, the reduced-form predictions :math:`e^{-\alpha W}X\beta`
        and their errors.
    sig2 : float
        ML residual variance.
    logll, aic, schwarz, pr2, pr2_e : float
        Fit statistics.
    vm : array, shape (k, k)
        Variance-covariance matrix of ``betas``.
    vm1 : array, shape (k + 1, k + 1)
        Variance-covariance matrix including sigma^2.
    std_err : array
        Standard errors.
    z_stat : list of tuple
        z statistics and p-values.
    sp_multipliers : dict
        ``{"full": (adi, aii, ati)}``: average direct, indirect and total
        multipliers. Only when ``spat_impacts`` is not None.
    impacts : dict
        ``{"full": torchspreg.impacts.Impacts}``, with simulated standard
        errors when ``impacts_kw["draws"]`` is set. Only when
        ``spat_impacts`` is not None.
    summary : str
        Summary in spreg's format.
    torch_fit : MLFit
        The underlying :class:`SpatialMESS` result.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y = gdf[["HOVAL"]].to_numpy()
    >>> x = gdf[["INC", "CRIME"]].to_numpy()
    >>> m = torchspreg.ML_MESS(y, x, w, name_y="HOVAL", name_x=["INC", "CRIME"])
    >>> round(float(m.alpha), 4), round(float(m.rho), 4)
    (-0.2001, 0.1813)
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="All",
        epsilon=0.0000001,
        spat_impacts="full",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        impacts_kw=None,
    ):
        if spat_impacts not in ("full", None):
            raise ValueError(
                f"spat_impacts must be 'full' or None, got {spat_impacts!r}"
            )
        y, x, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        with _any_scale():
            op = self._set_weights(w, name_w, device=device, dtype=dtype)
        if not op.row_standardized:
            warnings.warn(
                "The weights are not row-standardized, so rho = 1 - exp(alpha) is "
                "not comparable with the coefficient of a spatial lag model.",
                UserWarning,
                stacklevel=2,
            )
        kx = len(self.name_x)
        X, x, k_lagged = self._slx(op, x, slx_lags, slx_vars)
        fit = SpatialMESS(op, epsilon=epsilon).fit(y, X)
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            epsilon=epsilon,
            alpha=np.float64(fit.spatial),
            rho=np.float64(-math.expm1(fit.spatial)),
            logll=np.float64(fit.logll),
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            predy_e=fit.extra["predy_e"],
            e_pred=fit.extra["e_pred"],
            vm1=fit.vm1,
            vm=fit.vm,
        )
        self.sig2 = self.sig2n  # no allowance for division by n-k (as ML_Lag)
        self.k += 1

        self.title = "MAXIMUM LIKELIHOOD MATRIX EXPONENTIAL SPATIAL SPECIFICATION"
        if slx_lags:
            self.title += " WITH SLX"
        self.name_x.append("alpha")
        self._ml_criteria()
        var_types = ["o"] + ["x"] * (kx - 1) + ["wx"] * k_lagged * slx_lags + ["rho"]
        self._set_output(self.name_x, var_types)
        # reduced-form fit; ML_Lag's helper would leave it out for alpha > log 2
        self.pr2_e = pr2_spatial(self)
        self.other_top = f"{'Spatial Pseudo R-squared':<20s}:  {self.pr2_e:5.4f}\n"
        self.other_top += self._ml_top()
        self.other_top += f"{'rho = 1 - exp(alpha)':<20s}:{self.rho:12.4f}\n"
        other_end = (
            self._mess_impacts(op, **(impacts_kw or {})) if spat_impacts else None
        )
        self._summarize(vm=vm, other_end=other_end, latex=latex)

    def _mess_impacts(self, op, **kw) -> str:
        """Set ``sp_multipliers`` and ``impacts``; return their summary block."""
        S = _impact_selection(self, self.slx_lags, self.slx_vars)
        k = (S.shape[0] - 1) // (self.slx_lags + 1)
        params = S @ self.betas.ravel()
        names = list(self.output.loc[self.output["var_type"] == "x", "var_names"])
        imp = mess_impacts(
            op,
            params[-1],
            params[:k],
            params[k:-1].reshape(self.slx_lags, k),
            names=names,
            cov=S @ self.vm @ S.T,
            **kw,
        )
        mult = imp.multipliers
        self.sp_multipliers = {"full": (mult.adi, mult.aii, mult.ati)}
        self.impacts = {"full": imp}
        text = "\nMESS MODEL IMPACTS\n"
        text += "            Variable         Direct        Indirect          Total\n"
        for row in zip(names, imp.direct, imp.indirect, imp.total, strict=True):
            text += "{:>20}   {:12.4f}    {:12.4f}    {:12.4f}\n".format(*row)
        return text
