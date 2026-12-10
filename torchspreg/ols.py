# The report keeps spreg's %-format strings verbatim, for identical summaries.
# ruff: noqa: UP031
r"""Ordinary and weighted least squares on any device (``spreg.ols``).

:func:`fit_ols` is the torch-native estimator; :class:`OLS`, :class:`BaseOLS`
and :class:`BaseWLS` are drop-in counterparts of the ``spreg`` classes, with
the same arguments, attributes and summary.

The ``n``-length work is two passes over row blocks of ``[X, y]`` on the
device: the first accumulates the centred Gram matrix (each block is shifted
by the mean of the first block before its cross products are formed, which
keeps float32 on MPS accurate; the sums are accumulated in float64 on the
CPU), the second forms the residuals, again from shifted blocks, and, for
White standard errors, the middle of the sandwich. Every ``k x k`` matrix is
float64 on the CPU. Nothing larger than one row block is copied, so the peak
memory is ``X`` itself plus ``O(n m)`` for the residuals of ``m`` dependent
variables. HAC standard errors are the exception: their kernel product needs
``X \circ u`` in full.

Many dependent variables with a shared ``X`` (Monte Carlo replications) are
fitted together: ``y`` of shape ``(n, m)`` gives ``betas`` of shape ``(k, m)``
from the same two passes.

OLS with spatial diagnostics
----------------------------
>>> import geopandas as gpd, libpysal, torchspreg
>>> from libpysal.graph import Graph
>>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
>>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
>>> reg = torchspreg.OLS(
...     gdf[["HOVAL"]], gdf[["INC", "CRIME"]], w,
...     spat_diag=True, moran=True, white_test=True, name_ds="columbus",
... )  # doctest: +SKIP
>>> print(reg.summary)  # doctest: +SKIP

The non-spatial diagnostics come from :mod:`torchspreg.diagnostics`, the LM
tests and Moran's I of the residuals from :mod:`torchspreg.diagnostics_sp`
(matrix-free, any :class:`~torchspreg.WeightsOperator`) and the robust
covariance from :mod:`torchspreg.robust`. Pass ``device="cuda"`` or
``device="mps"`` to run the ``n``-length work there.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch
from libpysal import weights as lps_weights

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype, to_device
from ._facade import SpregFacade
from .diagnostics_sp import SpatialDiagCache
from .models import _as_column_tensor
from .operators import WeightsOperator, spreg_matmat
from .robust import as_kernel, check_robust

__all__ = ["OLSFit", "fit_ols", "BaseOLS", "BaseWLS", "OLS"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.output._nonspat_top (ml=False)": (
        "OLS._nonspat_top: the F test from the Gram of [X, y] of the fit "
        "(diagnostics.f_stat), without another pass over the data"
    ),
    "spreg.output._nonspat_mid": (
        "OLS._nonspat_mid: condition number, Jarque-Bera, Breusch-Pagan, "
        "Koenker-Bassett and White from torchspreg.diagnostics on the device "
        "(spreg forms the n x k(k+1)/2 White products on the host)"
    ),
    "spreg.output._summary_vif": (
        "OLS._summary_vif: diagnostics.vif, one inverse instead of k regressions"
    ),
    "spreg.output._spat_diag_out (OLS)": (
        "OLS._spat_diag_out: LM tests and Moran's I from diagnostics_sp, "
        "matrix-free on any WeightsOperator (spreg's spDcache needs a libpysal W)"
    ),
    "spreg.user_output.flex_wx (OLS)": (
        "OLS._slx: spatial lags of X through the WeightsOperator on the device"
    ),
    "spreg.robust.robust_vm (OLS)": (
        "ols._fit: the same sandwich from shifted columns [X - 1c', 1] summed "
        "over row blocks (float32-safe); HAC through KernelWeights.matmat"
    ),
}

# elements per streamed row block (32 MB in float64), as in diagnostics
_CHUNK = 1 << 22
# rows per partial sum in reduced precision
_SUB = 1024
_CLASSIC = ["lme", "lml", "rlme", "rlml", "sarma"]
_KOLEY_BERA = ["lmwx", "lmspdurbin", "rlmdurlag", "rlmwx", "lmslxerr"]
# diagnostics_sp test name -> spreg.OLS attribute
_LM_ATTR = {
    "lme": "lm_error",
    "lml": "lm_lag",
    "rlme": "rlm_error",
    "rlml": "rlm_lag",
    "sarma": "lm_sarma",
    "lmwx": "lm_wx",
    "lmspdurbin": "lm_spdurbin",
    "rlmwx": "rlm_wx",
    "rlmdurlag": "rlm_durlag",
    "lmslxerr": "lm_slxerr",
}


# ---------------------------------------------------------------------------
# torch-native estimator
# ---------------------------------------------------------------------------
@dataclass
class OLSFit:
    r"""Result of :func:`fit_ols` (NumPy, float64).

    Every array has a trailing axis (or, for ``vm``, a leading one) over the
    ``m`` dependent variables, also when ``m == 1``.

    Attributes
    ----------
    betas : ndarray, shape (k, m)
        Coefficients.
    u : ndarray, shape (n, m)
        Residuals ``y - predy`` (on the original scale for WLS).
    predy : ndarray, shape (n, m)
        Predicted values ``X betas``.
    xtx, xtxi : ndarray, shape (k, k)
        :math:`X'X` and its inverse (or pseudo-inverse); for WLS, of the
        weighted :math:`X`.
    xty : ndarray, shape (k, m)
        :math:`X'y` (weighted for WLS).
    yty : ndarray, shape (m,)
        :math:`y'y` (weighted for WLS).
    utu : ndarray, shape (m,)
        Residual sums of squares (weighted for WLS).
    sig2 : ndarray, shape (m,)
        :math:`u'u/(n - k)` with ``sig2n_k``, else :math:`u'u/n`.
    vm : ndarray, shape (m, k, k)
        Variance-covariance matrix of each column of ``betas``.
    n, k : int
        Observations and regressors.
    robust : {None, "white", "hac"}
        Covariance estimator of ``vm``.
    sig2n_k, pinv, weighted : bool
        Options of the fit.
    device : torch.device
        Device of the ``n``-length work.
    dtype : torch.dtype
        Its floating dtype.
    """

    betas: np.ndarray
    u: np.ndarray
    predy: np.ndarray
    xtx: np.ndarray
    xtxi: np.ndarray
    xty: np.ndarray
    yty: np.ndarray
    utu: np.ndarray
    sig2: np.ndarray
    vm: np.ndarray
    n: int
    k: int
    robust: str | None
    sig2n_k: bool
    pinv: bool
    weighted: bool
    device: torch.device
    dtype: torch.dtype

    @property
    def m(self) -> int:
        """Number of dependent variables."""
        return self.betas.shape[1]

    @property
    def std_err(self) -> np.ndarray:
        """Standard errors, shape ``(k, m)``."""
        return np.sqrt(np.diagonal(self.vm, axis1=1, axis2=2)).T

    def gram(self, j: int = 0) -> np.ndarray:
        """Gram matrix of ``[X, y_j]``, shape ``(k + 1, k + 1)``.

        Input to :func:`torchspreg.diagnostics.f_stat` and
        :func:`~torchspreg.diagnostics.nested_rss` without another pass over
        the data.
        """
        k = self.k
        G = np.empty((k + 1, k + 1))
        G[:k, :k] = self.xtx
        G[:k, k] = G[k, :k] = self.xty[:, j]
        G[k, k] = self.yty[j]
        return G


def _tensor(a, device, dtype, name: str) -> torch.Tensor:
    """A 2-D tensor on ``device`` without copying a matching array.

    Unlike ``models._as_column_tensor`` there is no ``isfinite`` scan here,
    whose temporaries are as large as ``X``: non-finite values are caught in
    the Gram matrix instead (see :func:`_fit`).
    """
    if isinstance(a, torch.Tensor):
        t = a.detach()
    else:
        arr = np.asarray(a, dtype=np.float64)
        if not arr.flags.writeable:  # e.g. pandas copy-on-write views
            arr = arr.copy()
        t = torch.from_numpy(arr)
    if t.ndim == 1:
        t = t.reshape(-1, 1)
    if t.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D")
    return to_device(t, device, dtype).contiguous()


def _blocks(n: int, p: int):
    step = max(1, _CHUNK // max(p, 1))
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


def _shift(A: torch.Tensor) -> torch.Tensor:
    """Column means of a block; a constant column is shifted by its value."""
    return torch.where(A.amin(0) == A.amax(0), A[0], A.mean(0))


def _partials(A: torch.Tensor):
    """Split rows into ``(full, rest)``: full sub-blocks of :data:`_SUB` rows."""
    r = A.shape[0]
    if A.dtype == torch.float64 or r < 2 * _SUB:
        return 0, r
    return r - r % _SUB, r


def _cross(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
    """``A'B`` in float64 on the CPU.

    In reduced precision, the products are summed over sub-blocks of
    :data:`_SUB` rows on the device and the partial sums in float64:
    float32 accumulation over long blocks is biased (about 5e-5 relative
    over 2e5 rows).
    """
    full, r = _partials(A)
    out = np.zeros((A.shape[1], B.shape[1]))
    if full:
        Ab = A[:full].reshape(-1, _SUB, A.shape[1]).transpose(1, 2)
        out += as_cpu64(torch.bmm(Ab, B[:full].reshape(-1, _SUB, B.shape[1]))).sum(0)
    if full < r:
        out += as_cpu64(A[full:].T @ B[full:])
    return out


def _colsum(A: torch.Tensor) -> np.ndarray:
    """Column sums in float64 (partial sums as in :func:`_cross`)."""
    full, r = _partials(A)
    out = np.zeros(A.shape[1])
    if full:
        out += as_cpu64(A[:full].reshape(-1, _SUB, A.shape[1]).sum(1)).sum(0)
    if full < r:
        rest = A[full:]
        out += as_cpu64(rest.new_ones(rest.shape[0]) @ rest)  # faster than sum(0)
    return out


def _inverse(xtx: np.ndarray, xty: np.ndarray, pinv: bool):
    """``(X'X)^-1`` (or the pseudo-inverse) and the coefficients."""
    if pinv:
        xtxi = np.linalg.pinv(xtx)
        return xtxi, xtxi @ xty
    d = np.sqrt(np.diag(xtx))
    if not np.all(d > 0.0):
        raise np.linalg.LinAlgError("Singular matrix")
    Gs = xtx / np.outer(d, d)  # equilibrated
    xtxi = np.linalg.inv(Gs) / np.outer(d, d)
    betas = np.linalg.solve(Gs, xty / d[:, None]) / d[:, None]
    return xtxi, betas


def _shifted(A: torch.Tensor, c: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """``[(A - c) * u, u]``, the rows of ``Z o u`` with ``Z = [A - 1c', 1]``."""
    return torch.cat([(A - c) * u, u], dim=1)


def _fit(
    Y: torch.Tensor,
    X: torch.Tensor,
    sw: torch.Tensor | None,
    *,
    robust: str | None,
    kernel,
    sig2n_k: bool,
    pinv: bool,
) -> tuple[OLSFit, torch.Tensor]:
    """OLS of the columns of ``Y`` on ``X`` (device tensors, same dtype).

    ``sw`` holds the square roots of the WLS weights, shape ``(n, 1)``.
    Returns the fit and the residuals ``U`` (original scale) on the device.

    The robust middle :math:`\\Psi_0 = (X \\circ u)'K(X \\circ u)` (``K = I``
    for White) is :math:`T'\\Psi_Z T` with :math:`X = ZT`,
    :math:`Z = [X - 1c', 1]` and :math:`T = [I; c']`: the device only sees
    the shifted columns, so large column means do not cost float32 accuracy.
    White's is summed over the row blocks of the residual pass; HAC's needs
    ``Z o u`` in full for the product with ``K``
    (:meth:`~torchspreg.robust.KernelWeights.matmat`).
    """
    n, k = X.shape
    m = Y.shape[1]
    blocks = _blocks(n, k + m)
    dev, dt = X.device, X.dtype

    def scaled(r):
        if sw is None:
            return X[r], Y[r]
        return X[r] * sw[r], Y[r] * sw[r]

    with torch.no_grad():
        # pass 1: centred Gram of [X, Y] (weighted for WLS), without Y'Y cross terms
        A0, B0 = scaled(blocks[0])
        cx, cy = _shift(A0), B0.mean(0)
        Sxx, Sxy = np.zeros((k, k)), np.zeros((k, m))
        syy, sx, sy = np.zeros(m), np.zeros(k), np.zeros(m)
        for r in blocks:
            A, B = scaled(r)
            Ac, Bc = A - cx, B - cy
            Sxx += _cross(Ac, Ac)
            Sxy += _cross(Ac, Bc)
            syy += _colsum(Bc * Bc)
            sx += _colsum(Ac)
            sy += _colsum(Bc)
        mx, my = as_cpu64(cx) + sx / n, as_cpu64(cy) + sy / n
        xtx = Sxx - np.outer(sx, sx) / n + n * np.outer(mx, mx)
        xtx = 0.5 * (xtx + xtx.T)
        xty = Sxy - np.outer(sx, sy) / n + n * np.outer(mx, my)
        yty = syy - sy**2 / n + n * my**2
        if not (np.isfinite(np.diag(Sxx)).all() and np.isfinite(syy).all()):
            raise ValueError("x or y contains non-finite values")
        xtxi, betas = _inverse(xtx, xty, pinv)

        # pass 2: residuals on the original scale, from shifted blocks
        X0, Y0 = X[blocks[0]], Y[blocks[0]]
        px, py = _shift(X0), Y0.mean(0)
        delta = as_cpu64(px) @ betas - as_cpu64(py)  # float64, small
        b_t = torch.from_numpy(betas).to(dt).to(dev)
        delta_t = torch.from_numpy(delta).to(dt).to(dev)
        U = torch.empty((n, m), device=dev, dtype=dt)
        utu = np.zeros(m)
        white = robust is not None and kernel is None
        psiz = np.zeros((m, k + 1, k + 1))
        for r in blocks:
            Ur = (Y[r] - py) - (X[r] - px) @ b_t - delta_t
            U[r] = Ur
            Uw = Ur if sw is None else Ur * sw[r]
            utu += _colsum(Uw * Uw)
            if white:
                A = scaled(r)[0]
                for j in range(m):
                    Zu = _shifted(A, cx, Uw[:, j : j + 1])
                    psiz[j] += _cross(Zu, Zu)
        if robust is not None and kernel is not None:
            A = X if sw is None else X * sw
            Uw = U if sw is None else U * sw
            for j in range(m):
                Zu = _shifted(A, cx, Uw[:, j : j + 1])
                psiz[j] = _cross(Zu, kernel.matmat(Zu))
        predy = as_cpu64(Y - U)
        u = as_cpu64(U)

    sig2 = utu / (n - k) if sig2n_k else utu / n
    if robust is None:
        vm = sig2[:, None, None] * xtxi
    else:
        T = np.vstack([np.eye(k), as_cpu64(cx)[None, :]])
        psi0 = T.T @ psiz @ T
        if white and sig2n_k:
            psi0 = psi0 * (n / (n - k))
        vm = xtxi @ psi0 @ xtxi
    label = None if robust is None else ("hac" if kernel is not None else "white")
    fit = OLSFit(
        betas=betas,
        u=u,
        predy=predy,
        xtx=xtx,
        xtxi=xtxi,
        xty=xty,
        yty=yty,
        utu=utu,
        sig2=sig2,
        vm=vm,
        n=n,
        k=k,
        robust=label,
        sig2n_k=sig2n_k,
        pinv=pinv,
        weighted=sw is not None,
        device=dev,
        dtype=dt,
    )
    return fit, U


def _sqrt_weights(weights, n: int, device, dtype) -> torch.Tensor:
    sw = _as_column_tensor(weights, device, dtype, "weights")
    if sw.shape != (n, 1):
        raise ValueError(f"weights must have shape ({n},) or ({n}, 1)")
    if (sw < 0).any():
        raise ValueError("weights must be non-negative")
    return sw.sqrt()


def _device_of(x, device, dtype):
    """Default to the device (and floating dtype) of a tensor input."""
    if device is None and isinstance(x, torch.Tensor):
        device = x.device
        if dtype is None and x.is_floating_point():
            dtype = x.dtype
    return resolve_device_dtype(device, dtype)


def fit_ols(
    y,
    x,
    *,
    weights=None,
    robust=None,
    gwk=None,
    sig2n_k: bool = True,
    pinv: bool = False,
    device=None,
    dtype=None,
) -> OLSFit:
    r"""Ordinary (or weighted) least squares of one or many ``y`` on ``X``.

    Parameters
    ----------
    y : array-like or torch.Tensor, shape (n,), (n, 1) or (n, m)
        Dependent variable(s). Columns share ``X`` and are fitted in the same
        passes over the data.
    x : array-like or torch.Tensor, shape (n, k)
        Regressors, including the constant if wanted (none is added).
    weights : array-like or torch.Tensor, shape (n,) or (n, 1), optional
        Non-negative observation weights: rows of ``[X, y]`` are scaled by
        their square roots (WLS). ``u`` and ``predy`` stay on the original
        scale; ``utu``, ``sig2`` and ``vm`` are those of the weighted fit.
    robust : {None, "white", "hac", "ogmm"}
        Covariance: classic, White (1980) or HAC (Kelejian and Prucha 2007)
        with kernel weights ``gwk``. ``"ogmm"`` gives White, as in spreg's
        OLS.
    gwk : kernel weights, optional
        Required with ``robust="hac"``: anything
        :func:`~torchspreg.robust.as_kernel` accepts, with a unit diagonal.
    sig2n_k : bool
        Divide :math:`u'u` by ``n - k`` (else ``n``) for ``sig2``; with White
        standard errors, rescale by ``n / (n - k)``.
    pinv : bool
        Use the pseudo-inverse of :math:`X'X`.
    device : str or torch.device, optional
        Device of the ``n``-length work. Defaults to that of a tensor ``x``,
        else the CPU.
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).

    Returns
    -------
    OLSFit

    Raises
    ------
    numpy.linalg.LinAlgError
        If :math:`X'X` is singular and ``pinv`` is False.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = np.column_stack([np.ones(200), rng.normal(size=(200, 2))])
    >>> Y = X @ [[1.0, 0.0], [2.0, 1.0], [0.0, -1.0]] + rng.normal(size=(200, 2))
    >>> fit = fit_ols(Y, X)  # two regressions, one pass over X
    >>> fit.betas.shape, fit.vm.shape
    ((3, 2), (2, 3, 3))
    >>> bool(np.allclose(fit.betas, np.linalg.lstsq(X, Y, rcond=None)[0]))
    True
    """
    dev, dt = _device_of(x, device, dtype)
    X = _tensor(x, dev, dt, "x")
    Y = _tensor(y, dev, dt, "y")
    n = X.shape[0]
    if Y.shape[0] != n:
        raise ValueError(f"y has {Y.shape[0]} rows but x has {n}")
    kernel = check_robust(robust, gwk, n, dev, dt)
    sw = None if weights is None else _sqrt_weights(weights, n, dev, dt)
    fit, _ = _fit(
        Y,
        X,
        sw,
        robust=robust.lower() if robust else None,
        kernel=kernel,
        sig2n_k=sig2n_k,
        pinv=pinv,
    )
    return fit


# ---------------------------------------------------------------------------
# spreg-compatible classes
# ---------------------------------------------------------------------------
def _robust_kernel(robust, gwk, n, device, dtype):
    """spreg's choice of covariance: any non-None ``robust`` is robust, and
    ``gwk`` (when given) makes it HAC, whatever ``robust`` says."""
    if robust is None:
        return None, None
    return robust, (None if gwk is None else as_kernel(gwk, n, device, dtype))


def _f64(values) -> tuple:
    return tuple(np.float64(v) for v in values)


def _f64_dict(d: dict) -> dict:
    return {k: v if isinstance(v, int) else np.float64(v) for k, v in d.items()}


class BaseOLS(SpregFacade):
    """Ordinary least squares without checks or diagnostics (``spreg.ols.BaseOLS``).

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Regressors, including the constant if wanted (none is added).
    robust : {None, "white", "hac", "ogmm"}
        Any value other than None gives a robust ``vm``: HAC when ``gwk`` is
        given, else White (spreg's rule, so ``"ogmm"`` is White).
    gwk : kernel weights, optional
        Kernel weights for HAC (anything
        :func:`~torchspreg.robust.as_kernel` accepts).
    sig2n_k : bool
        ``sig2`` divides by ``n - k`` (else ``n``).
    pinv : bool
        Use the pseudo-inverse of :math:`X'X`.
    device : str or torch.device, optional
        Device of the ``n``-length work (``"cpu"``, ``"cuda"``, ``"mps"``).
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
        Coefficients.
    u, predy : ndarray, shape (n, 1)
        Residuals and predicted values.
    n, k : int
        Observations and regressors.
    y, x : ndarray
        The data.
    xtx, xtxi : ndarray, shape (k, k)
        :math:`X'X` and its inverse.
    sig2 : float
        Residual variance (``sig2n_k`` or ``sig2n``).
    vm : ndarray, shape (k, k)
        Variance-covariance matrix of ``betas``.
    mean_y, std_y, utu, sig2n, sig2n_k : float
        spreg's cached properties.
    torch_fit : OLSFit
        The underlying torchspreg result.
    device, dtype
        Device and dtype of the fit.
    """

    def __init__(
        self,
        y,
        x,
        robust=None,
        gwk=None,
        sig2n_k=True,
        pinv=False,
        device=None,
        dtype=None,
    ):
        dev, dt = _device_of(x, device, dtype)
        self._fit_base(y, x, robust, gwk, sig2n_k, pinv, dev, dt)

    def _fit_base(self, y, x, robust, gwk, sig2n_k, pinv, dev, dt, *, X=None, sw=None):
        """Fit and set spreg's BaseOLS attributes; return the device tensors."""
        Y = _tensor(y, dev, dt, "y")
        if X is None:
            X = _tensor(x, dev, dt, "x")
        robust, kernel = _robust_kernel(robust, gwk, X.shape[0], dev, dt)
        fit, U = _fit(
            Y, X, sw, robust=robust, kernel=kernel, sig2n_k=sig2n_k, pinv=pinv
        )
        self._set_fit(
            fit,
            x=x,
            xtx=fit.xtx,
            xtxi=fit.xtxi,
            betas=fit.betas,
            predy=fit.predy,
            u=fit.u,
            y=y,
        )
        self.device, self.dtype = fit.device, fit.dtype
        self.utu = fit.utu[0]
        self.sig2 = self.sig2n_k if sig2n_k else self.sig2n
        if robust is not None:
            self.vm = fit.vm[0]
        return Y, X, U


@attributes(
    "device dtype mean_y sig2n sig2n_k std_y torch_fit utu",
)
class BaseWLS(BaseOLS):
    """Weighted least squares (``spreg.ols.BaseWLS``).

    OLS of ``y * sqrt(w)`` on ``x * sqrt(w)`` with the pseudo-inverse;
    ``predy`` and ``u`` are then reset to the original scale, while ``xtx``,
    ``xtxi``, ``utu``, ``sig2`` and ``vm`` stay those of the weighted fit.

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Regressors, including the constant if wanted.
    w : array, shape (n, 1) or (n,)
        Non-negative observation weights.
    robust, gwk, sig2n_k, device, dtype
        As for :class:`BaseOLS`.

    Attributes
    ----------
    weights : array
        ``w`` as given.
    betas, u, predy, n, k, y, x, xtx, xtxi, sig2, vm
        As for :class:`BaseOLS` (see above for the scale).
    """

    def __init__(
        self, y, x, w, robust=None, gwk=None, sig2n_k=True, device=None, dtype=None
    ):
        dev, dt = _device_of(x, device, dtype)
        sw = _sqrt_weights(w, np.shape(x)[0], dev, dt)
        self._fit_base(y, x, robust, gwk, sig2n_k, True, dev, dt, sw=sw)
        self.weights = w


@attributes(
    (
        "k mean_y n name_ds name_gwk name_w name_x name_y other_mid other_top robust "
        "sig2n sig2n_k slx_lags std_y title x y"
    ),
    warning="warning",
)
class OLS(BaseOLS):
    """Ordinary least squares with spreg's diagnostics (``spreg.OLS``).

    A drop-in counterpart of :class:`spreg.OLS`: same arguments, attribute
    names, types, shapes and summary. The fit and every diagnostic run on the
    torchspreg core on any device, and the spatial diagnostics are
    matrix-free, so ``w`` can be any :class:`~torchspreg.WeightsOperator`
    (e.g. a :class:`~torchspreg.RasterWeights` with millions of cells).

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, k)
        Independent variables, excluding the constant.
    w : Graph, W, sparse matrix or WeightsOperator, optional
        Spatial weights; required for ``spat_diag``, ``moran`` and
        ``slx_lags``.
    robust : {None, "white", "hac", "ogmm"}
        Robust standard errors. As in spreg, ``"ogmm"`` passes the check and
        gives White standard errors in OLS, and ``gwk`` makes any robust
        option HAC.
    gwk : kernel weights, optional
        Kernel weights for HAC with a unit diagonal: a libpysal ``Kernel``, a
        :class:`~torchspreg.robust.KernelWeights`, a ``Graph`` with
        ``assign_self_weight(1)`` or a sparse matrix.
    slx_lags : int
        Number of spatial lags of ``x`` added as regressors (SLX).
    slx_vars : "All" or list of bool
        Columns of ``x`` (after constant removal) that are lagged.
    regimes : list, array or pandas.Series, optional
        Regime of each observation: the fit becomes
        :class:`~torchspreg.OLS_Regimes` (as in spreg; ``vif`` is dropped).
    sig2n_k : bool
        ``sig2`` divides by ``n - k`` (else ``n``).
    nonspat_diag : bool
        Fit statistics, condition number, Jarque-Bera, Breusch-Pagan and
        Koenker-Bassett tests.
    spat_diag : bool
        LM tests for spatial dependence (and the Koley-Bera tests without
        ``slx_lags``). Disabled, with a warning, for HAC.
    moran : bool
        Also Moran's I of the residuals (with ``spat_diag``).
    white_test : bool
        White's test (with ``nonspat_diag``; not with White or HAC errors).
    vif : bool
        Variance inflation factors in the summary.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_gwk, name_ds : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX coefficient table.
    device : str or torch.device, optional
        Device for the ``n``-length work. Defaults to the device of a
        :class:`~torchspreg.WeightsOperator` ``w``, else the CPU.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    **kwargs
        Options of :class:`~torchspreg.OLS_Regimes`; ignored without
        ``regimes`` (as in spreg).

    Attributes
    ----------
    betas : ndarray, shape (k, 1)
        Coefficients.
    u, predy : ndarray, shape (n, 1)
        Residuals and predicted values.
    vm : ndarray, shape (k, k)
        Variance-covariance matrix of ``betas``.
    std_err : ndarray, shape (k,)
        Standard errors.
    t_stat : list of tuple
        t statistics and p-values.
    r2, ar2 : float
        R-squared and adjusted R-squared.
    sig2, utu : float
        Residual variance and sum of squared residuals.
    sig2ML, logll, aic, schwarz : float
        ML residual variance, log-likelihood, Akaike and Schwarz criteria.
        Only with ``nonspat_diag=True``.
    f_stat : tuple
        F statistic and p-value. Only with ``nonspat_diag=True``.
    mulColli : float
        Condition number of :math:`X'X`. Only with ``nonspat_diag=True``.
    jarque_bera, breusch_pagan, koenker_bassett : dict
        Test results (a message when ``X`` is too collinear). Only with
        ``nonspat_diag=True``.
    white : dict or str
        White's test. Only with ``nonspat_diag=True`` and ``white_test=True``.
    lm_error, lm_lag, rlm_error, rlm_lag, lm_sarma : tuple
        LM tests. Only with ``spat_diag=True``.
    lm_wx, rlm_wx, lm_spdurbin, rlm_durlag, lm_slxerr : tuple
        Koley-Bera tests. Only with ``spat_diag=True`` and without
        ``slx_lags``.
    moran_res : tuple
        Moran's I, its z-value and p-value. Only with ``spat_diag=True`` and
        ``moran=True``.
    xtx, xtxi : ndarray
        :math:`X'X` and its inverse.
    output : pandas.DataFrame
        Coefficient table.
    summary : str
        spreg-formatted summary.
    torch_fit : OLSFit
        The underlying torchspreg result.
    device, dtype
        Device and dtype of the fit.

    Notes
    -----
    spreg's ``robust="ogmm"`` is meant for GMM models; in OLS it passes the
    check, prints the optimal-GMM line in the summary and gives White standard
    errors. This is mirrored for parity.

    Examples
    --------
    >>> import geopandas as gpd, libpysal, torchspreg
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> reg = torchspreg.OLS(gdf[["HOVAL"]], gdf[["INC", "CRIME"]], w,
    ...                      spat_diag=True, moran=True)  # doctest: +SKIP
    >>> round(float(reg.betas[2, 0]), 4)  # doctest: +SKIP
    -0.4849
    """

    def __init__(
        self,
        y,
        x,
        w=None,
        robust=None,
        gwk=None,
        slx_lags=0,
        slx_vars="All",
        regimes=None,
        sig2n_k=True,
        nonspat_diag=True,
        spat_diag=False,
        moran=False,
        white_test=False,
        vif=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_gwk=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        if regimes is not None:
            from .ols_regimes import OLS_Regimes

            self.__class__ = OLS_Regimes
            self.__init__(
                y=y,
                x=x,
                regimes=regimes,
                w=w,
                robust=robust,
                gwk=gwk,
                slx_lags=slx_lags,
                sig2n_k=sig2n_k,
                nonspat_diag=nonspat_diag,
                spat_diag=spat_diag,
                moran=moran,
                white_test=white_test,
                vm=vm,
                name_y=name_y,
                name_x=name_x,
                name_w=name_w,
                name_gwk=name_gwk,
                name_ds=name_ds,
                latex=latex,
                device=device,
                dtype=dtype,
                **kwargs,
            )
            return
        n = C.USER.check_arrays(y, x)
        if isinstance(w, WeightsOperator) and device is None and dtype is None:
            dev, dt = w.device, w.dtype
        else:
            dev, dt = resolve_device_dtype(device, dtype)
        kernel = check_robust(robust, gwk, n, dev, dt)  # validated once
        spat_diag, warn = C.USER.check_spat_diag(
            spat_diag=spat_diag, w=w, robust=robust, slx_lags=slx_lags
        )
        C.set_warn(self, warn)
        if robust in ["hac", "white"] and white_test:
            C.set_warn(
                self,
                "White test not available when standard errors are estimated by "
                "HAC or White correction.",
            )
            white_test = False

        y, x, _, _ = self._check_data(
            y, x, name_y=name_y, name_x=name_x, name_ds=name_ds
        )
        if slx_lags == 1 and isinstance(w, lps_weights.Kernel):
            # spreg's check_weights(allow_wk=True): kernel weights lag X
            # without the unit diagonal
            w = lps_weights.fill_diagonal(w, val=0.0)
        with warnings.catch_warnings():  # OLS needs no row-standardized W
            warnings.filterwarnings("ignore", "The weights are not row-standardized")
            op = self._set_weights(
                w,
                name_w,
                device=dev,
                dtype=dt,
                required=bool(spat_diag or moran or slx_lags > 0),
            )
        X = _tensor(x, dev, dt, "x")
        if slx_lags > 0:
            x, X = self._slx(x, X, op, slx_lags, slx_vars)

        gwk_op = gwk if kernel is None else kernel
        Y, X, U = self._fit_base(y, x, robust, gwk_op, sig2n_k, False, dev, dt, X=X)
        self.slx_lags = slx_lags
        self.title = "ORDINARY LEAST SQUARES"
        if slx_lags > 0:
            self.title += " WITH SPATIALLY LAGGED X (SLX)"
        self.robust = C.USER.set_robust(robust)
        self.name_gwk = C.name_w(name_gwk, gwk)
        var_types = ["o"] + ["x"] * (len(self.name_x) - 1)
        self._set_output(self.name_x, var_types)
        self.other_top, self.other_mid, other_end = ("", "", "")
        if nonspat_diag:
            self.other_mid += self._nonspat_mid(U, X, white_test)
            self.other_top += self._nonspat_top()
        if vif:
            self.other_mid += self._summary_vif(X)
        if spat_diag:
            x_lag = np.array(var_types) == "x"
            other_end += self._spat_diag_out(U, Y, X, op, moran, x_lag)
        self._summarize(vm=vm, robust=robust, other_end=other_end, latex=latex)

    # -- SLX -------------------------------------------------------------------
    def _slx(self, x, X, op, slx_lags, slx_vars):
        """Append ``W x, W^2 x, ...`` (spreg's ``flex_wx``), formed on the device."""
        names = self.name_x[1:]
        cols = np.arange(1, X.shape[1])
        if isinstance(slx_vars, list):
            if len(slx_vars) != len(names):
                raise ValueError("Mismatch number of columns and length slx_vars")
            keep = np.asarray(slx_vars, dtype=bool)
            cols, names = cols[keep], [s for s, b in zip(names, keep, strict=True) if b]
        with torch.no_grad():
            lag, lags = X[:, torch.from_numpy(cols).to(X.device)], []
            for _ in range(slx_lags):
                lag = spreg_matmat(op, lag)
                lags.append(lag)
            WX = torch.cat(lags, dim=1)
        self.name_x += C.USER.set_name_spatial_lags(names, slx_lags)
        return np.hstack([x, as_cpu64(WX)]), torch.cat([X, WX], dim=1)

    # -- report ------------------------------------------------------------------
    def _nonspat_top(self, f_stat=None) -> str:
        """Fit statistics (spreg's ``_nonspat_top`` with ``ml=False``).

        ``f_stat`` defaults to :func:`~torchspreg.diagnostics.f_stat` on the
        Gram of the fit (constant first in ``X``).
        """
        n, k = self.n, self.k
        self.sig2ML = self.sig2n
        if f_stat is None:
            f_stat = D.f_stat(self.torch_fit.gram(0), n)
        self.f_stat = _f64(f_stat)
        self.logll = np.float64(D.log_likelihood(self.utu, n))
        self.aic = np.float64(D.akaike(self.logll, k))
        self.schwarz = np.float64(D.schwarz(self.logll, k, n))
        rows = [
            ("%12.6g", "Sum squared residual", self.utu),
            ("%12.4f", "F-statistic", self.f_stat[0]),
            ("%12.3f", "Sigma-square", self.sig2),
            ("%12.4g", "Prob(F-statistic)", self.f_stat[1]),
            ("%12.3f", "S.E. of regression", np.sqrt(self.sig2)),
            ("%12.3f", "Log likelihood", self.logll),
            ("%12.3f", "Sigma-square ML", self.sig2ML),
            ("%12.3f", "Akaike info criterion", self.aic),
            ("%12.4f", "S.E of regression ML", np.sqrt(self.sig2ML)),
            ("%12.3f", "Schwarz criterion", self.schwarz),
        ]
        out = ""
        for (fa, la, va), (fb, lb, vb) in zip(rows[::2], rows[1::2], strict=True):
            line = "%-20s:" + fa + "                %-22s:" + fb + "\n"
            out += line % (la, float(va), lb, float(vb))
        return out

    def _nonspat_mid(self, U, X, white_test: bool, het=None) -> str:
        """Collinearity, normality and heteroskedasticity (``_nonspat_mid``).

        ``het(white_test)`` may supply the Breusch-Pagan, Koenker-Bassett and
        White results (``None`` without ``white_test``) instead of
        :mod:`torchspreg.diagnostics` on ``U`` and ``X``.
        """
        self.mulColli = D.condition_index(self.xtx)
        self.jarque_bera = _f64_dict(D.jarque_bera(U))
        if het is None:
            bp, kb = D.breusch_pagan(U, X), D.koenker_bassett(U, X)
            wh = D.white(U, X) if white_test else None
        else:
            bp, kb, wh = het(white_test)
        self.breusch_pagan = _f64_dict(bp)
        self.koenker_bassett = _f64_dict(kb)
        if white_test:
            self.white = wh if isinstance(wh, str) else _f64_dict(wh)
        row = "%-27s      %2d   %12.3f        %9.4f\n"
        head = "TEST                             DF        VALUE           PROB\n"
        out = "\nREGRESSION DIAGNOSTICS\n"
        if self.mulColli:
            out += "MULTICOLLINEARITY CONDITION NUMBER %15.3f\n\n" % self.mulColli
        jb = self.jarque_bera
        out += "TEST ON NORMALITY OF ERRORS\n" + head
        out += "%-27s      %2d %14.3f        %9.4f\n\n" % (
            "Jarque-Bera",
            jb["df"],
            jb["jb"],
            jb["pvalue"],
        )
        bp, kb = self.breusch_pagan, self.koenker_bassett
        out += "DIAGNOSTICS FOR HETEROSKEDASTICITY\nRANDOM COEFFICIENTS\n" + head
        out += row % ("Breusch-Pagan test", bp["df"], bp["bp"], bp["pvalue"])
        out += row % ("Koenker-Bassett test", kb["df"], kb["kb"], kb["pvalue"])
        if white_test and self.white:
            out += "\nSPECIFICATION ROBUST TEST\n"
            if isinstance(self.white, str):
                out += self.white + "\n"
            else:
                wh = self.white
                out += head + row % ("White", wh["df"], wh["wh"], wh["pvalue"])
        return out

    def _summary_vif(self, X) -> str:
        """Variance inflation factors (spreg's ``_summary_vif``)."""
        vif = D.vif(X)
        out = "\nVARIANCE INFLATION FACTOR\n"
        out += "            Variable             VIF      Tolerance\n"
        for i in range(1, len(self.name_x)):
            out += "%20s    %12.4f   %12.4f\n" % (self.name_x[i], *vif[i])
        return out

    def _spat_diag_out(self, U, Y, X, op, moran: bool, x_lag) -> str:
        """LM tests and Moran's I (spreg's ``_spat_diag_out`` for OLS)."""
        cache = SpatialDiagCache(U, X, op, Y)
        lm = cache.lm_tests(_CLASSIC)
        koley_bera = False
        if self.slx_lags == 0:
            try:
                lm.update(cache.lm_tests(_KOLEY_BERA, x_lag))
                koley_bera = True
            except (ValueError, np.linalg.LinAlgError):
                pass
        for name, value in lm.items():
            setattr(self, _LM_ATTR[name], _f64(value))
        if moran:
            mi = cache.moran(z=True)
            self.moran_res = _f64((mi["I"], mi["zI"], mi["p_norm"]))
        return _spat_diag_text(self, moran, koley_bera)


def _spat_diag_text(reg, moran: bool, koley_bera: bool) -> str:
    """spreg's OLS spatial-dependence block from the test attributes of ``reg``."""
    row = "%-27s      %2d   %12.3f        %9.4f\n"
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n- SARERR -\n"
    if not moran:
        out += "TEST                              DF       VALUE           PROB\n"
    else:
        out += "TEST                           MI/DF       VALUE           PROB\n"
        out += "%-27s  %8.4f    %9.3f        %9.4f\n" % (
            "Moran's I (error)",
            *reg.moran_res,
        )
    out += row % ("Lagrange Multiplier (lag)", 1, *reg.lm_lag)
    out += row % ("Robust LM (lag)", 1, *reg.rlm_lag)
    out += row % ("Lagrange Multiplier (error)", 1, *reg.lm_error)
    out += row % ("Robust LM (error)", 1, *reg.rlm_error)
    out += row % ("Lagrange Multiplier (SARMA)", 2, *reg.lm_sarma)
    if koley_bera:
        out += (
            "\n- Spatial Durbin -\n"
            "TEST                              DF       VALUE           PROB\n"
        )
        out += row % ("LM test for WX", reg.k - 1, *reg.lm_wx)
        out += row % ("Robust LM WX test", reg.k - 1, *reg.rlm_wx)
        out += row % ("Lagrange Multiplier (lag)", 1, *reg.lm_lag)
        out += row % ("Robust LM Lag - SDM", 1, *reg.rlm_durlag)
        out += row % ("Joint test for SDM", reg.k, *reg.lm_spdurbin)
    return out
