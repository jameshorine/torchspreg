"""Heteroskedasticity- and autocorrelation-robust covariance (spreg ``robust``).

:func:`robust_vm` mirrors ``spreg.robust.robust_vm``: White (1980) when no
kernel is given, and the spatial HAC estimator of Kelejian and Prucha (2007)
with kernel weights ``K``. Both have the form

.. math::

    V = P\\,\\Psi_0\\,P', \\qquad \\Psi_0 = (X \\circ u)'\\,K\\,(X \\circ u),

with ``K = I`` for White, ``P = (X'X)^{-1}`` for OLS and
``P = [Z'H(H'H)^{-1}H'Z]^{-1} Z'H(H'H)^{-1}`` (with ``X`` replaced by the
instruments ``H``) for 2SLS. :math:`\\Psi_0` is one Gram (White) or one sparse
product with ``K`` (HAC) on the device of the data; the ``k x k`` sandwich runs
on the CPU in float64.

:class:`KernelWeights` holds ``K``. Unlike a spatial weights operator it may
have a non-zero diagonal (spreg requires ones there) and is never expected to
be row-standardized.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree

from ._config import as_cpu64, moved_dtype, resolve_device_dtype, to_cpu64, to_device
from .operators import WeightsOperator, _to_csr, _to_torch_sparse

__all__ = [
    "KernelWeights",
    "as_kernel",
    "check_robust",
    "robust_psi0",
    "robust_vm",
    "hac_multi",
]

_EPS = 1.0000001  # libpysal's widening of the k-nearest-neighbour bandwidth

# libpysal.weights.Kernel kernel functions of z = d_ij / h_i (Anselin and Rey 2014)
_KERNELS = {
    "triangular": lambda z: 1.0 - z,
    "uniform": lambda z: np.full_like(z, 0.5),
    "quadratic": lambda z: 0.75 * (1.0 - z**2),
    "quartic": lambda z: (15.0 / 16.0) * (1.0 - z**2) ** 2,
    "gaussian": lambda z: np.exp(-(z**2) / 2.0),
}


class KernelWeights:
    """Kernel weights ``K`` for HAC covariance, as a sparse operator.

    The diagonal may be non-zero and all values must lie in ``[0, 1]``
    (spreg's rule for ``gwk``; :func:`check_robust` also requires a unit
    diagonal). ``K @ X`` is ``libpysal.weights.lag_spatial(K, X)``.

    This is deliberately not a :class:`~torchspreg.operators.WeightsOperator`:
    kernel weights are not spatial weights ``W`` (spreg rejects a ``Kernel``
    as ``w``), and ``as_operator`` rejects them through :attr:`sparse` because
    of their non-zero diagonal.

    Parameters
    ----------
    K : libpysal Kernel, W or Graph, sparse matrix, or array
        Square ``n x n`` kernel weights. A libpysal ``Graph`` kernel needs its
        self-weights assigned, e.g.
        ``Graph.build_kernel(pts, kernel="triangular", k=5,
        bandwidth="adaptive").assign_self_weight(1)``. The input is copied.
    device : str or torch.device, optional
        Device for products with ``K``. Defaults to CPU.
    dtype : torch.dtype, optional
        Floating dtype. Defaults to float64 (float32 on MPS).

    Attributes
    ----------
    n : int
        Number of observations.
    device : torch.device
        Device of products with ``K``.
    dtype : torch.dtype
        Floating dtype of those products.
    unit_diagonal : bool
        Every diagonal entry equals one.
    function : str or None
        Kernel function, when built by :meth:`from_coordinates`.
    bandwidth : numpy.ndarray or None
        Bandwidth of each row, shape ``(n,)``, when built by
        :meth:`from_coordinates`.

    Raises
    ------
    ValueError
        If ``K`` is not square, or has values that are not finite or outside
        ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np, torch
    >>> pts = np.array([[0.0, 0], [1, 0], [3, 0], [3, 1]])
    >>> K = KernelWeights.from_coordinates(pts, k=1, fixed=False)
    >>> K.unit_diagonal
    True
    >>> K.matmat(torch.ones(4, dtype=torch.float64))
    tensor([1.0000, 1.0000, 1.0000, 1.0000], dtype=torch.float64)
    """

    function: str | None = None
    bandwidth: np.ndarray | None = None

    def __init__(self, K, device=None, dtype=None):
        csr = sp.csr_array(_to_csr(K), copy=True)  # never alter the caller's
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"kernel weights must be square, got shape {csr.shape}")
        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        if not np.all(np.isfinite(csr.data)):
            raise ValueError("kernel weights contain non-finite values")
        if csr.nnz and (csr.data.min() < 0.0 or csr.data.max() > 1.0):
            raise ValueError("kernel weights must lie in [0, 1]")
        self._csr, self.n = csr, csr.shape[0]
        self.device, self.dtype = resolve_device_dtype(device, dtype)
        self._K = _to_torch_sparse(csr, self.device, self.dtype)
        self.unit_diagonal = bool(np.all(csr.diagonal() == 1.0))

    @property
    def sparse(self) -> sp.csr_array:
        """``K`` as a SciPy CSR array (libpysal's ``W.sparse``)."""
        return self._csr

    def to_scipy(self) -> sp.csr_array:
        """A copy of ``K`` as a SciPy CSR array."""
        return self._csr.copy()

    def matmat(self, X: torch.Tensor) -> torch.Tensor:
        """Return ``K @ X`` for ``X`` of shape ``(n,)`` or ``(n, p)``.

        ``X`` must be on :attr:`device` with :attr:`dtype`.
        """
        if X.shape[0] != self.n:
            raise ValueError(f"expected {self.n} rows, got {X.shape[0]}")
        out = torch.sparse.mm(self._K, X.reshape(self.n, -1).contiguous())
        return out.reshape(X.shape)

    def __matmul__(self, X: torch.Tensor) -> torch.Tensor:
        return self.matmat(X)

    @classmethod
    def from_coordinates(
        cls,
        coords,
        k: int = 2,
        function: str = "triangular",
        fixed: bool = True,
        bandwidth=None,
        diagonal: bool = False,
        normalize: bool = True,
        eps: float = _EPS,
        device=None,
        dtype=None,
    ) -> KernelWeights:
        """Kernel weights from point coordinates, as ``libpysal.weights.Kernel``.

        With :math:`z_{ij} = d_{ij} / h_i` (Euclidean distance over the
        bandwidth of row ``i``), ``K[i, j]`` is the kernel function of
        :math:`z_{ij}` for every ``j`` within :math:`h_i` of ``i``, including
        ``i`` itself.

        Parameters
        ----------
        coords : array-like, shape (n, d), or GeoSeries/GeoDataFrame
            Coordinates. Geometries are reduced to their centroids, as in
            ``Kernel.from_dataframe``.
        k : int
            Nearest neighbours (excluding the point itself) that set the
            bandwidth when ``bandwidth`` is None.
        function : {"triangular", "uniform", "quadratic", "quartic", "gaussian"}
            Kernel function (libpysal's definitions).
        fixed : bool
            True: one bandwidth, the largest k-th neighbour distance, and all
            points within it are neighbours. False (adaptive): each row's
            bandwidth is its own k-th neighbour distance and its neighbours are
            its ``k + 1`` nearest points (itself included).
        bandwidth : float or array-like of shape (n,), optional
            Explicit bandwidth(s); neighbours are the points within them.
        diagonal : bool
            Set the diagonal to one (needed for HAC with kernels whose value at
            zero is not one).
        normalize : bool
            Scale the Gaussian kernel by :math:`(2\\pi)^{-1/2}`.
        eps : float
            Factor that widens the k-nearest-neighbour bandwidth so the k-th
            neighbour is inside it.
        device, dtype
            As for :class:`KernelWeights`.

        Returns
        -------
        KernelWeights
            Equal to ``libpysal.weights.Kernel(coords, ...).sparse``.

        Notes
        -----
        Neighbour searches use a ``scipy.spatial.cKDTree`` on all cores; no
        dense distance matrix is formed. The tree has libpysal's leaf size, so
        points tied at the k-th distance are broken the same way.
        """
        f = function.lower()
        if f not in _KERNELS:
            raise ValueError(f"function must be one of {sorted(_KERNELS)}")
        if hasattr(coords, "geometry"):
            from libpysal.weights.util import get_points_array

            coords = get_points_array(coords.geometry)
        X = np.asarray(coords, dtype=np.float64)
        n = X.shape[0]
        if bandwidth is None and not 1 <= k < n:
            raise ValueError(f"k must be between 1 and n - 1 = {n - 1}, got {k}")
        tree = cKDTree(X, leafsize=10)  # libpysal's leaf size: same tie-breaks
        if bandwidth is None:
            dist, nbr = tree.query(X, k=k + 1, workers=-1)
            h = dist.max(axis=1) * eps if not fixed else np.full(n, dist.max() * eps)
        else:
            h = np.broadcast_to(np.asarray(bandwidth, np.float64).reshape(-1), (n,))
        if bandwidth is None and not fixed:
            rows = np.repeat(np.arange(n), k + 1)
            cols, d = nbr.ravel(), dist.ravel()
        else:
            # pairs within each row's bandwidth, with the tree's own distances
            pairs = tree.sparse_distance_matrix(tree, h.max(), output_type="ndarray")
            pairs = pairs[pairs["v"] <= h[pairs["i"]]]
            rows, cols, d = pairs["i"], pairs["j"], pairs["v"]
        vals = _KERNELS[f](d / h[rows])
        if f == "gaussian" and normalize:
            vals = vals * (2.0 * np.pi) ** -0.5
        if diagonal:
            vals = np.where(rows == cols, 1.0, vals)
        op = cls(sp.csr_array((vals, (rows, cols)), shape=(n, n)), device, dtype)
        op.function, op.bandwidth = f, np.array(h)
        return op

    def to(self, device=None, dtype=None) -> KernelWeights:
        """Copy to another device and/or dtype (``None`` keeps the current)."""
        device = self.device if device is None else device
        dtype = moved_dtype(self.dtype, device, dtype)
        op = KernelWeights(self._csr, device, dtype)
        op.function, op.bandwidth = self.function, self.bandwidth
        return op

    def __repr__(self) -> str:
        return (
            f"KernelWeights(n={self.n}, nnz={self._csr.nnz}, function={self.function},"
            f" device={self.device}, dtype={self.dtype})"
        )


def as_kernel(gwk, n=None, device=None, dtype=None) -> KernelWeights:
    """Convert kernel weights to a :class:`KernelWeights` operator.

    Parameters
    ----------
    gwk : KernelWeights, libpysal Kernel, W or Graph, sparse matrix, or array
        Kernel weights.
    n : int, optional
        Expected number of observations.
    device, dtype
        Device and dtype for products with ``K``. For an existing operator,
        ``None`` keeps its current setting.

    Returns
    -------
    KernelWeights
    """
    if isinstance(gwk, KernelWeights):
        same = (device is None or torch.device(device) == gwk.device) and (
            dtype is None or dtype == gwk.dtype
        )
        K = gwk if same else gwk.to(device, dtype)
    elif isinstance(gwk, WeightsOperator):
        K = KernelWeights(gwk.to_scipy(), device or gwk.device, dtype or gwk.dtype)
    else:
        K = KernelWeights(gwk, device, dtype)
    if n is not None and K.n != n:
        raise ValueError(
            f"kernel weights describe {K.n} observations but the data have {n} rows"
        )
    return K


def check_robust(robust, gwk, n=None, device=None, dtype=None):
    """Validate ``robust`` and ``gwk`` as ``spreg.user_output.check_robust``.

    Unlike spreg, any kernel weights input accepted by :func:`as_kernel` is
    allowed (spreg only takes a libpysal ``Kernel``).

    Parameters
    ----------
    robust : {None, "white", "hac", "ogmm"}
        Robust covariance requested (case-insensitive).
    gwk : kernel weights or None
        Required for ``"hac"``.
    n, device, dtype
        Passed to :func:`as_kernel`.

    Returns
    -------
    KernelWeights or None
        The kernel operator for ``"hac"``, otherwise None.

    Raises
    ------
    ValueError
        For an unknown ``robust``, a missing ``gwk`` with ``"hac"``, or kernel
        weights whose diagonal is not all ones.
    """
    if not robust:
        return None
    r = robust.lower()
    if r not in ("white", "hac", "ogmm"):
        raise ValueError("robust must be None, 'white', 'hac' or 'ogmm'")
    if r != "hac":
        return None
    if gwk is None:
        raise ValueError("HAC requires kernel weights gwk")
    K = as_kernel(gwk, n, device, dtype)
    if not K.unit_diagonal:
        raise ValueError(
            "All entries on the diagonal of the kernel weights must equal 1 (for a "
            "Graph use .assign_self_weight(1); for coordinates diagonal=True)."
        )
    return K


def _tensor(a) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a
    if sp.issparse(a):
        a = a.toarray()
    return torch.from_numpy(np.asarray(a, dtype=np.float64))


def _cpu64(a) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return as_cpu64(a)
    return np.asarray(a.toarray() if sp.issparse(a) else a, dtype=np.float64)


def _bread(reg, tsls: bool) -> np.ndarray:
    """``P`` of the sandwich: ``varb Z'H(H'H)^-1`` for 2SLS, ``(X'X)^-1`` for OLS."""
    if tsls:
        return _cpu64(reg.varb) @ _cpu64(reg.zthhthi)
    return _cpu64(reg.xtxi)


def robust_psi0(X, u, gwk=None, device=None, dtype=None) -> np.ndarray:
    """Middle of the sandwich, :math:`\\Psi_0 = (X \\circ u)'K(X \\circ u)`.

    Parameters
    ----------
    X : array-like or torch.Tensor, shape (n, k)
        Regressors (OLS) or instruments ``H`` (2SLS).
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.
    gwk : kernel weights, optional
        ``K`` for HAC (anything :func:`as_kernel` accepts). None gives White,
        ``K = I``.
    device, dtype
        Device and dtype of the n-length work. By default those of ``gwk``
        when it is an operator, else of ``X`` when it is a tensor, else CPU
        float64.

    Returns
    -------
    numpy.ndarray, shape (k, k)
        float64. Not symmetric when ``K`` is not (e.g. adaptive bandwidths),
        as in spreg.
    """
    X, u = _tensor(X), _tensor(u).reshape(-1, 1)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if device is None and dtype is None:
        if isinstance(gwk, (KernelWeights, WeightsOperator)):
            device, dtype = gwk.device, gwk.dtype
        elif X.is_floating_point():
            device, dtype = X.device, X.dtype
    device, dtype = resolve_device_dtype(device, dtype)
    K = None if gwk is None else as_kernel(gwk, X.shape[0], device, dtype)
    with torch.no_grad():
        xu = to_device(X, device, dtype) * to_device(u, device, dtype)
        return to_cpu64(xu.T @ (xu if K is None else K.matmat(xu))).numpy()


def robust_vm(reg, gwk=None, sig2n_k=False, device=None, dtype=None) -> np.ndarray:
    """Robust variance-covariance of an OLS or 2SLS fit (``spreg.robust.robust_vm``).

    White's estimator without ``gwk``; HAC with kernel weights ``gwk``.

    Parameters
    ----------
    reg : regression result
        An OLS result with ``x``, ``u`` and ``xtxi``, or a 2SLS result (TSLS,
        GM_Lag) with ``h``, ``u``, ``varb`` and ``zthhthi``, as spreg's base
        classes store them. Arrays may be NumPy or torch tensors on any device.
    gwk : kernel weights, optional
        ``K`` for HAC (anything :func:`as_kernel` accepts).
    sig2n_k : bool
        White only: rescale by ``n / (n - k)``, with ``reg.n`` and ``reg.k``
        when present (else from the shapes of ``x``/``h`` and ``varb``).
    device, dtype
        Device and dtype of the n-length work (see :func:`robust_psi0`).

    Returns
    -------
    numpy.ndarray, shape (k, k)
        float64.

    Examples
    --------
    >>> import numpy as np
    >>> from types import SimpleNamespace
    >>> rng = np.random.default_rng(0)
    >>> x = np.hstack([np.ones((50, 1)), rng.normal(size=(50, 1))])
    >>> u = rng.normal(size=(50, 1))
    >>> reg = SimpleNamespace(x=x, u=u, xtxi=np.linalg.inv(x.T @ x))
    >>> robust_vm(reg).shape
    (2, 2)
    """
    tsls = hasattr(reg, "h")
    X = reg.h if tsls else reg.x
    psi0 = robust_psi0(X, reg.u, gwk, device, dtype)
    if gwk is None and sig2n_k:
        n = getattr(reg, "n", X.shape[0])
        k = getattr(reg, "k", (reg.varb if tsls else reg.xtxi).shape[0])
        psi0 = psi0 * (n / (n - k))
    psi1 = _bread(reg, tsls)
    return psi1 @ psi0 @ psi1.T


def hac_multi(reg, gwk, constant=False, device=None, dtype=None) -> None:
    """HAC covariance for separate-regime fits (``spreg.robust.hac_multi``).

    One :math:`\\Psi_0` from the pooled ``reg.hac_var`` and residuals ``reg.u``
    is shared by every regime in ``reg.multi``; each regime's ``vm`` is set and
    placed in the block diagonal of ``reg.vm``. Modifies ``reg`` in place.

    Parameters
    ----------
    reg : regimes regression result
        With ``hac_var``, ``u``, ``multi`` (a dict of per-regime results with
        ``varb`` and ``zthhthi``, or ``xtxi``), ``kr``, ``vm`` and ``name_gwk``.
    gwk : kernel weights
        ``K`` (anything :func:`as_kernel` accepts).
    constant : bool
        ``reg.hac_var`` already has a constant; otherwise one is added (as
        ``spreg.user_output.check_constant`` does).
    device, dtype
        Device and dtype of the n-length work (see :func:`robust_psi0`).
    """
    if not constant:
        from spreg.user_output import check_constant

        reg.hac_var = check_constant(reg.hac_var)[0]
    psi0 = robust_psi0(reg.hac_var, reg.u, gwk, device, dtype)
    kr = reg.kr
    for c, m in enumerate(reg.multi):
        r = reg.multi[m]
        r.robust, r.name_gwk = "hac", reg.name_gwk
        psi1 = _bread(r, hasattr(r, "zthhthi"))
        r.vm = psi1 @ psi0 @ psi1.T
        reg.vm[c * kr : (c + 1) * kr, c * kr : (c + 1) * kr] = r.vm
