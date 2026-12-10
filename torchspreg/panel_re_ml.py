r"""Random-effects spatial panel models by maximum likelihood (Elhorst 2003, 2014).

:class:`ML_LagRE` and :class:`ML_ErrorRE` mirror ``spreg.panel``;
:class:`Panel_RE_Lag` and :class:`Panel_RE_Error` mirror the deprecated
``spreg.panel_re``. :func:`~torchspreg.panel_Hausman` compares them with the
fixed-effects fits.

**Lag model.** Quasi-demeaning :math:`z_{it} - (1 - \phi)\bar z_i` splits
every Gram matrix into a within and a between part,
:math:`G(\phi) = G_w + T\phi^2 G_b`, so spreg's alternating searches over
:math:`\phi` and :math:`\rho` run on ``(k + 2) x (k + 2)`` matrices after one
pass over the data. The log-determinant is ``T`` times any cross-sectional
method; the traces come from :func:`~torchspreg.info_traces`.

**Error model.** With :math:`B = I - \lambda W` and
:math:`\phi = \sigma^2_u / \sigma^2`, the concentrated likelihood needs, at
the ``N`` level,

.. math::

    M = I_N + T\phi\, B B', \qquad \log|M|, \qquad U' M^{-1} U,
    \quad U = B [\bar y, \bar X].

The within part is a quadratic in :math:`\lambda` from one product with
:math:`I_T \otimes W`. With an exact method (``"lu"``, ``"full"``, ``"ord"``)
``M`` (sparse, pattern of :math:`WW'`) is factored by a sparse LU and the fit
follows spreg's joint L-BFGS-B search. With ``"cheb"`` or ``"mc"`` nothing
is factored: one batch of Lanczos runs on :math:`BB'` per :math:`\lambda`
gives :math:`\log|M|` (stochastic Lanczos quadrature, Ubaru, Chen and Saad
2017) and :math:`U'M^{-1}U` (Gauss quadrature) for every :math:`\phi`, so
:math:`\phi` is profiled out and :math:`\lambda` found by a bounded search.

The information matrix uses traces of :math:`G = WB^{-1}`,
:math:`H = M^{-1}`, :math:`S = G + G'` and :math:`P = BB'` (dense up to
``N = 5000``, as :func:`~torchspreg.info_traces`; above, Hutchinson with
conjugate gradients). Nothing ``NT x NT`` is formed, and nothing ``N x N``
on the matrix-free path.

spreg helpers
-------------
==========================================  ================================
spreg                                       torchspreg
==========================================  ================================
``panel.BaseML_LagRE``,                     ``_fit_lag`` (Gram split, no
``panel_re.BasePanel_RE_Lag``               quasi-demeaned copies per step)
``panel.BaseML_ErrorRE``                    ``_ErrorRE`` (sparse LU or
                                            Lanczos on :math:`BB'`)
``panel_utils._error_re_filter``            ``_ErrorRE.finish`` (Cholesky
                                            for ``N <= 5000``, else
                                            :math:`M^{-1/2}` by Lanczos)
``panel_re.BasePanel_RE_Error``             ``_ErrorRE`` on the symmetric
                                            similar matrix of ``W``
``lag_c_loglik_sp``, ``phi_c_loglik``       closures on Gram matrices
``err_c_loglik_ord``                        ``_ErrorRE.value`` (no
                                            eigendecomposition)
``w.full()``, ``spinv(I - rho W)``          :func:`~torchspreg.info_traces`
``inverse_prod(kron(I_T, W), ...)``         :func:`~torchspreg.resolvent`
==========================================  ================================

spreg defects
-------------
- ``ML_LagRE``: the information matrix has wrong, asymmetric :math:`\phi`
  entries (spreg PR 215, open). The default uses PR 215's
  :math:`2N/\phi^2`, :math:`-2\operatorname{tr}(WA^{-1})/\phi` and
  :math:`-N/(\phi\sigma^2)`; ``spreg_compat=True`` keeps spreg's. Only the
  :math:`\phi` row and column of ``vm`` change.
- ``Panel_RE_Error``: spreg's L-BFGS-B over :math:`(\lambda, \phi)` on
  (-1, 1) can step to :math:`\lambda = 1`, where the log-likelihood is
  infinite, stop at the start value and fail with a singular information
  matrix (NCOVR east); at :math:`\phi = 0` its gradient in :math:`\phi`
  vanishes, so it can also stall there. The default searches
  :math:`(\lambda, \phi^2)` on (-0.999, 0.999) x [0, inf) as
  ``ML_ErrorRE`` (spreg PR 213); ``spreg_compat=True`` keeps spreg's search.
- ``Panel_RE_Error``: spreg's final betas filter the unit means with the
  symmetric similar matrix where its likelihood uses ``W``, which mixes
  eigenvector coordinates with ``W``'s: they change with the signs of the
  eigenvectors (by 0.4% on spreg's test data). torchspreg's betas are those
  of the likelihood; ``lam``, ``phi`` and ``logll`` match spreg's.

``ML_ErrorRE`` is spreg's as corrected by spreg PR 213. The deprecated
classes keep their own conventions: ``Panel_RE_Lag`` omits
:math:`(N/2)\log\phi^2` from ``logll``; ``Panel_RE_Error`` uses
:math:`\sigma^2_u = \phi^2\sigma^2`, filters the unit means with the
symmetric similar matrix of ``W`` and has its own information matrix. Its
``e_filtered`` uses the symmetric square root (spreg's depends on the signs of
eigenvectors); only its between part differs, not its sum of squares.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.linalg import splu

from . import _spreg_compat as C  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_device
from ._probes import probe_batches
from .logdet import make_logdet
from .models import _gram
from .operators import WeightsOperator, spreg_matmat
from .panel import PanelData, PanelOperator, demean_panel, panel_means
from .panel_ml import PanelLogDet, _PanelMLFacade
from .solve import _DENSE_TRACE_MAX_N, info_traces, resolvent

__all__ = [
    "ML_ErrorRE",
    "ML_LagRE",
    "Panel_RE_Error",
    "Panel_RE_Lag",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.panel.BaseML_LagRE, panel_re.BasePanel_RE_Lag (ML_LagRE)": (
        "panel_re_ml._fit_lag: phi and rho searches on within and between "
        "Grams ((k + 2) x (k + 2)), traces from info_traces (spreg: w.full(), "
        "spinv); spreg PR 215's phi information entries, spreg_compat=True "
        "keeps spreg's"
    ),
    "spreg.panel.BaseML_ErrorRE, panel_utils._error_re_filter (ML_ErrorRE)": (
        "panel_re_ml._ErrorRE: sparse LU of I + T phi BB', or Lanczos "
        "quadrature on BB' (spreg: w.full(), dense Cholesky and inverses)"
    ),
    "spreg.panel_re.BasePanel_RE_Error, err_c_loglik_ord (Panel_RE_Error)": (
        "panel_re_ml._ErrorRE on the symmetric similar matrix of W, without "
        "its eigendecomposition; betas of the likelihood (spreg's depend on "
        "eigenvector signs)"
    ),
    "spreg.summary_output.Panel_FE_Lag, Panel_FE_Error (Panel_RE_Lag, "
    "Panel_RE_Error)": "panel_ml._PanelMLFacade._legacy_summary",
    "spreg.output._summary_impacts (ML_LagRE)": (
        "summary_impacts: matrix-free multipliers on the N-level W"
    ),
}

_LN2PI = math.log(2.0 * math.pi)
_DEPRECATED = "This function is deprecated and was superseded by spreg.{} in panel.py"
_MATRIX_FREE = ("cheb", "mc")
#: solves inside Hutchinson trace estimates (Monte Carlo error dominates)
_TRACE_TOL = 1e-9


# ---------------------------------------------------------------------------
# Krylov kernels (columns are independent problems)
# ---------------------------------------------------------------------------
def _floor_tol(tol: float, dtype: torch.dtype) -> float:
    return max(float(tol), 10.0 * float(torch.finfo(dtype).eps))


def _cg(apply, B: torch.Tensor, tol: float = 1e-10, maxiter: int = 2000):
    """Conjugate gradients for an SPD ``apply`` on each column of ``B``."""
    tol = _floor_tol(tol, B.dtype)
    X = torch.zeros_like(B)
    R = B.clone()
    P = R.clone()
    rs = (R * R).sum(0)
    stop = tol * tol * rs
    active = rs > 0
    for _ in range(maxiter):
        if not bool(active.any()):
            return X
        AP = apply(P)
        pap = (P * AP).sum(0)
        alpha = torch.where(active, rs / torch.where(active, pap, 1.0), 0.0)
        X = X + alpha * P
        R = R - alpha * AP
        rs_new = (R * R).sum(0)
        active = active & (rs_new > stop)
        beta = torch.where(active, rs_new / torch.where(rs > 0, rs, 1.0), 0.0)
        P = R + beta * P
        rs = rs_new
    if bool(active.any()):
        warnings.warn(
            f"conjugate gradients did not reach tol={tol:g} in {maxiter} iterations",
            RuntimeWarning,
            stacklevel=2,
        )
    return X


def _lanczos(apply, Z: torch.Tensor, steps: int, coef: np.ndarray | None = None):
    """Lanczos on each column of ``Z`` without reorthogonalization.

    Returns the tridiagonals ``(alpha, beta)`` as float64 arrays of shape
    ``(p, m)`` and ``(p, m - 1)`` and the column norms. With ``coef``
    (``(p, m)``), returns :math:`\\sum_j c_j q_j` instead (the second pass of
    a matrix function times a vector; no basis is stored).
    """
    steps = max(1, min(int(steps), Z.shape[0]))
    norms = Z.norm(dim=0)
    Q = Z / torch.where(norms > 0, norms, 1.0)
    Qp = torch.zeros_like(Q)
    b = torch.zeros_like(norms)
    out = None if coef is None else torch.zeros_like(Z)
    if coef is not None:
        coef_t = to_device(torch.from_numpy(coef), Z.device, Z.dtype)
    alphas, betas = [], []
    for j in range(steps):
        if out is not None:
            out = out + coef_t[:, j] * Q
        V = apply(Q) - b * Qp
        a = (Q * V).sum(0)
        alphas.append(a)
        if j == steps - 1:
            break
        V = V - a * Q
        b = V.norm(dim=0)
        live = b > 1e3 * float(torch.finfo(Z.dtype).eps) * (a.abs() + b + 1e-300)
        b = torch.where(live, b, 0.0)
        betas.append(b)
        Qp, Q = Q, torch.where(live, V / torch.where(live, b, 1.0), 0.0)
    if out is not None:
        return out
    alpha = as_cpu64(torch.stack(alphas, 1))
    beta = as_cpu64(torch.stack(betas, 1)) if betas else np.zeros((Z.shape[1], 0))
    return alpha, beta, as_cpu64(norms)


def _gauss(alpha: np.ndarray, beta: np.ndarray):
    """Gauss nodes and weights of each Lanczos tridiagonal (rows)."""
    T = torch.diag_embed(torch.from_numpy(alpha))
    if beta.shape[1]:
        bt = torch.from_numpy(beta)
        T = T + torch.diag_embed(bt, 1) + torch.diag_embed(bt, -1)
    theta, Y = torch.linalg.eigh(T)
    return theta.numpy(), Y.numpy()


def _matrix_function(apply, u: torch.Tensor, f, steps: int) -> torch.Tensor:
    """:math:`f(A) u` for symmetric ``A`` by two-pass Lanczos."""
    alpha, beta, norms = _lanczos(apply, u, steps)
    theta, Y = _gauss(alpha, beta)
    # f(A) u ~ |u| Q Y f(Theta) Y' e1
    coef = np.einsum("pij,pj,pj->pi", Y, f(theta), Y[:, 0, :]) * norms[:, None]
    return _lanczos(apply, u, steps, coef=coef)


def _rademacher(n: int, p: int, seed: int, device, dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    Z = torch.randint(0, 2, (n, p), generator=gen, dtype=torch.int8)
    return to_device(Z.to(torch.float64) * 2 - 1, device, dtype)


# ---------------------------------------------------------------------------
# the error model
# ---------------------------------------------------------------------------
class _Between:
    """The ``N``-level matrix ``V`` of :math:`B = I - \\lambda V`: ``W``, or
    its symmetric similar matrix :math:`D^{1/2} W D^{-1/2}` (``D`` the
    neighbour counts, spreg's ``w_utils.symmetrize``)."""

    def __init__(self, cross: WeightsOperator, symmetrized: bool):
        self.cross, self.symmetrized = cross, symmetrized
        self.N = cross.n
        self._csr = None
        if symmetrized:
            Wc = sp.csr_array(cross.to_scipy())
            d = np.asarray((Wc != 0).sum(axis=1), dtype=np.float64).ravel()
            if np.any(d == 0):
                raise ValueError("Panel_RE_Error needs weights without islands")
            s = np.sqrt(d)
            S = sp.csr_array(sp.diags_array(s) @ Wc @ sp.diags_array(1.0 / s))
            asym = abs(S - S.T).max() if S.nnz else 0.0
            if asym > 1e-10 * max(abs(S).max(), 1.0):
                raise NotImplementedError(
                    "Panel_RE_Error needs row-standardized weights with a "
                    "symmetric binary pattern (spreg's symmetric branch); use "
                    "ML_ErrorRE"
                )
            self._csr = S
            self.s = to_device(
                torch.from_numpy(s).reshape(-1, 1), cross.device, cross.dtype
            )

    @property
    def csr(self) -> sp.csr_array:
        if self._csr is None:
            self._csr = sp.csr_array(self.cross.to_scipy())
        return self._csr

    def mv(self, Z: torch.Tensor) -> torch.Tensor:
        if self.symmetrized:
            return self.s * spreg_matmat(self.cross, Z / self.s)
        return spreg_matmat(self.cross, Z)

    def rmv(self, Z: torch.Tensor) -> torch.Tensor:
        return self.mv(Z) if self.symmetrized else self.cross.rmatmat(Z)

    def B(self, lam: float, Z):
        return Z - lam * self.mv(Z)

    def Bt(self, lam: float, Z):
        return Z - lam * self.rmv(Z)

    def binv(self, lam: float, Z, tol: float = 1e-12):
        """:math:`B^{-1} Z` (similar to the resolvent of ``W``)."""
        if self.symmetrized:
            return self.s * resolvent(self.cross, lam, Z / self.s, tol=tol)
        return resolvent(self.cross, lam, Z, tol=tol)


class _ExactM:
    """Sparse LU of :math:`M = I + c BB'` (CPU, float64)."""

    def __init__(self, V: sp.csr_array, lam: float, c: float):
        n = V.shape[0]
        eye = sp.eye_array(n, format="csr")
        B = eye - lam * V
        self.M = sp.csc_array(eye + c * (B @ B.T))
        self.lu = splu(
            self.M,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        self.logdet = float(np.log(np.abs(self.lu.U.diagonal())).sum())

    def solve(self, R: np.ndarray) -> np.ndarray:
        return np.asarray(self.lu.solve(np.ascontiguousarray(R)))


class _ErrorRE:
    """Concentrated likelihood and estimates of the RE spatial error model.

    ``symmetrized=True, normalize=False`` give the deprecated model (``V`` the
    symmetric similar matrix, ``e'e`` not divided by ``N T``; the caller
    passes the ratio :math:`\\phi^2`).
    """

    def __init__(
        self,
        data: PanelData,
        cross_logdet,
        *,
        symmetrized: bool = False,
        normalize: bool = True,
        exact: bool = True,
        slq_probes: int = 16,
        slq_steps: int = 20,
        cg_tol: float = 1e-10,
        vm_traces: str = "auto",
        trace_probes: int = 32,
        seed: int = 1,
    ):
        op: PanelOperator = data.op
        self.op, self.N, self.T = op, op.N, op.T
        self.n = self.N * self.T
        self.logdet = cross_logdet
        self.normalize, self.exact = normalize, exact
        self.slq_steps, self.cg_tol = int(slq_steps), float(cg_tol)
        self.vm_traces, self.trace_probes, self.seed = vm_traces, trace_probes, seed
        Z = torch.cat([data.Y, data.X], dim=1)
        self.k1 = Z.shape[1]
        self.D = demean_panel(Z, self.N, self.T)
        self.WD = op.matmat(self.D)
        G = _gram(torch.cat([self.D, self.WD], dim=1))
        k1 = self.k1
        self.Gdd, self.Gdw, self.Gww = G[:k1, :k1], G[:k1, k1:], G[k1:, k1:]
        self.between = _Between(op.op, symmetrized)
        self.Zbar = panel_means(Z, self.T)
        self.VZbar = self.between.mv(self.Zbar)
        self.Zbar64, self.VZbar64 = as_cpu64(self.Zbar), as_cpu64(self.VZbar)
        if not exact:
            if slq_probes == "exact":  # columns of the identity: exact traces
                self.probes = torch.eye(self.N, dtype=op.dtype, device=op.device)
                self._probe_scale = float(self.N)
            else:
                self.probes = _rademacher(
                    self.N, int(slq_probes), seed, op.device, op.dtype
                )
                self._probe_scale = 1.0
            cross = op.op
            self._frob = cross.trace_w2 if symmetrized else cross.trace_wtw
        self.nfev = 0

    # -- pieces ----------------------------------------------------------------
    def within(self, lam: float) -> np.ndarray:
        return self.Gdd - lam * (self.Gdw + self.Gdw.T) + lam * lam * self.Gww

    def value(self, G: np.ndarray, ld_m: float, lam: float) -> float:
        """Negative concentrated log-likelihood without Gaussian constants."""
        b = np.linalg.solve(G[1:, 1:], G[1:, 0])
        ee = G[0, 0] - G[0, 1:] @ b
        if not ee > 0:
            return np.inf
        ee = ee / self.n if self.normalize else ee
        try:  # |lam| = 1 (spreg's legacy bound): B may be singular, as spreg's inf
            with np.errstate(divide="ignore", invalid="ignore"):
                log_b = self.logdet.value(lam)
        except RuntimeError:
            return np.inf
        if not math.isfinite(log_b):
            return np.inf
        return 0.5 * self.n * math.log(ee) + 0.5 * ld_m - self.T * log_b

    def _apply_a(self, lam):
        bt = self.between
        return lambda V: bt.B(lam, bt.Bt(lam, V))

    def _apply_m(self, lam, c):
        a = self._apply_a(lam)
        return lambda V: V + c * a(V)

    # -- exact path (spreg's search) -----------------------------------------
    def exact_value(self, lam: float, ratio: float) -> float:
        self.nfev += 1
        m = _ExactM(self.between.csr, lam, self.T * ratio)
        U = self.Zbar64 - lam * self.VZbar64
        G = self.within(lam) + self.T * (U.T @ m.solve(U))
        return self.value(G, m.logdet, lam)

    # -- matrix-free path ------------------------------------------------------
    def _quadrature(self, lam: float):
        """Lanczos on :math:`A = BB'` from the SLQ probes, the columns of ``U``
        and their pairwise sums."""
        U = self.Zbar - lam * self.VZbar
        nu = as_cpu64(U.norm(dim=0))
        Un = U / to_device(
            torch.from_numpy(np.where(nu > 0, nu, 1.0)), U.device, U.dtype
        )
        k1 = self.k1
        pairs = [(i, j) for i in range(k1) for j in range(i + 1, k1)]
        cols = [self.probes, Un]
        if pairs:
            ii, jj = (list(t) for t in zip(*pairs, strict=True))
            cols.append(Un[:, ii] + Un[:, jj])
        alpha, beta, norms = _lanczos(
            self._apply_a(lam), torch.cat(cols, dim=1), self.slq_steps
        )
        theta, Y = _gauss(alpha, beta)
        w = Y[:, 0, :] ** 2 * (norms**2)[:, None]
        p = self.probes.shape[1]
        # tr(A) = |B|_F^2 = N + lam^2 tr(V'V) (zero diagonal): control variate
        tr_a = self.N + lam * lam * self._frob
        za = alpha[:p, 0] * norms[:p] ** 2  # z'Az
        return dict(theta=theta, w=w, nu=nu, pairs=pairs, tr_a=tr_a, za=za)

    def _slq(self, quad: dict, c: float) -> float:
        """:math:`\\log|I + cA|` by SLQ, with the linear part of
        :math:`\\log(1 + c\\theta)` traced exactly."""
        p = self.probes.shape[1]
        theta, w = quad["theta"][:p], quad["w"][:p]
        a1 = c / (1.0 + c * quad["tr_a"] / self.N)
        est = (w * np.log1p(c * theta)).sum(1) - a1 * quad["za"]
        return float(est.mean()) * self._probe_scale + a1 * quad["tr_a"]

    def _profile(self, lam: float):
        """``(value, ratio)`` minimizing over the ratio at ``lam``."""
        self.nfev += 1
        quad = self._quadrature(lam)
        p, k1, T = self.probes.shape[1], self.k1, self.T
        theta, w, pairs = quad["theta"][p:], quad["w"][p:], quad["pairs"]
        Gw = self.within(lam)
        scale = np.outer(quad["nu"], quad["nu"])

        def f(s):
            c = T * s / (1.0 - s)
            q = (w / (1.0 + c * theta)).sum(1)
            Q = np.diag(q[:k1])
            for m, (i, j) in enumerate(pairs):
                Q[i, j] = Q[j, i] = 0.5 * (q[k1 + m] - q[i] - q[j])
            return self.value(Gw + T * Q * scale, self._slq(quad, c), lam)

        res = minimize_scalar(
            f, bounds=(0.0, 1.0 - 1e-12), method="bounded", options={"xatol": 1e-11}
        )
        return float(res.fun), float(res.x / (1.0 - res.x))

    def ld_m_slq(self, lam: float, ratio: float) -> float:
        return self._slq(self._quadrature(lam), self.T * ratio)

    # -- estimates ---------------------------------------------------------------
    def finish(self, lam: float, ratio: float, cholesky: bool) -> dict:
        """Betas, residuals and variances at ``(lam, ratio)``."""
        T, n = self.T, self.n
        U = self.Zbar - lam * self.VZbar
        U64 = self.Zbar64 - lam * self.VZbar64
        m = None
        if self.exact:
            m = _ExactM(self.between.csr, lam, T * ratio)
            MU, ld_m = m.solve(U64), m.logdet
        else:
            MU = as_cpu64(_cg(self._apply_m(lam, T * ratio), U, self.cg_tol))
            ld_m = self.ld_m_slq(lam, ratio)
        G = self.within(lam) + T * (U64.T @ MU)
        value = self.value(G, ld_m, lam)
        xsxs = G[1:, 1:]
        b = np.linalg.solve(xsxs, G[1:, 0])
        ee = G[0, 0] - G[0, 1:] @ b
        sig2 = ee / n
        v = to_device(
            torch.from_numpy(np.r_[1.0, -b]).reshape(-1, 1), U.device, U.dtype
        )
        within = (self.D - lam * self.WD) @ v
        rb = U @ v  # B (ybar - xbar b)
        if cholesky and m is not None:
            L = np.linalg.cholesky(m.M.toarray())
            wb = solve_triangular(L, as_cpu64(rb), lower=True, check_finite=False)
            wb = to_device(torch.from_numpy(wb), U.device, U.dtype)
        else:
            c = T * ratio
            wb = _matrix_function(
                self._apply_a(lam),
                rb,
                lambda t: 1.0 / np.sqrt(1.0 + c * t),
                4 * self.slq_steps,
            )
        e_filtered = within + wb.repeat(T, 1)
        return dict(
            b=b,
            sig2=sig2,
            varb=sig2 * np.linalg.inv(xsxs),
            value=value,
            e_filtered=as_cpu64(e_filtered),
            m=m,
        )

    def _h_solver(self, lam, ratio, m, tol=_TRACE_TOL):
        if m is not None:

            def solve(R):
                out = m.solve(as_cpu64(R))
                return to_device(torch.from_numpy(out), R.device, R.dtype)

            return solve
        apply = self._apply_m(lam, self.T * ratio)
        return lambda R: _cg(apply, R, tol)

    def _how(self) -> str:
        how = self.vm_traces
        if how == "auto":
            how = "dense" if self.N <= _DENSE_TRACE_MAX_N else "stochastic"
        if how not in ("dense", "stochastic"):
            raise ValueError(
                f"vm_traces must be 'auto', 'dense' or 'stochastic', got {how!r}"
            )
        return how

    def _probe_blocks(self):
        """Hutchinson probes: Rademacher, or identity columns for ``"exact"``."""
        return probe_batches(
            self.N, self.trace_probes, 16, self.seed + 1, self.op.device, self.op.dtype
        )

    def information(self, lam: float, ratio: float, sig2: float, m) -> np.ndarray:
        """Information of (lambda, sigma2_u, sigma2), spreg's ``BaseML_ErrorRE``."""
        T, N, s = self.T, self.N, sig2
        if self._how() == "dense":
            W = self.between.cross.to_scipy().toarray()
            Bd = np.eye(N) - lam * W
            G = np.linalg.solve(Bd.T, W.T).T
            S = G + G.T
            P = Bd @ Bd.T
            H = np.linalg.inv(np.eye(N) + T * ratio * P)
            HS, HP = H @ S, H @ P
            t = dict(
                hshs=np.sum(HS * HS.T),
                hshp=np.sum(HS * HP.T),
                hsh=np.sum(HS * H),
                hphp=np.sum(HP * HP.T),
                hph=np.sum(HP * H),
                hh=np.sum(H * H),
            )
            tS, tSS = 2.0 * np.trace(G), np.sum(S * S)
        else:
            tr = info_traces(
                self.between.cross,
                lam,
                logdet=self.logdet,
                how="stochastic",
                probes=self.trace_probes,
            )
            tS, tSS = 2.0 * tr.t1, 2.0 * (tr.t2 + tr.t3)
            t = self._h_traces(lam, ratio, m)
        info = np.empty((3, 3))
        info[0, 0] = ((T - 1) * tSS + t["hshs"]) / 2
        info[0, 1] = T / s * t["hshp"] / 2
        info[0, 2] = ((T - 1) * tS / s + t["hsh"] / s) / 2
        info[1, 1] = (T / s) ** 2 * t["hphp"] / 2
        info[1, 2] = T / s**2 * t["hph"] / 2
        info[2, 2] = ((T - 1) * N / s**2 + t["hh"] / s**2) / 2
        il = np.tril_indices(3, -1)
        info[il] = info.T[il]
        return info

    def _h_traces(self, lam, ratio, m) -> dict:
        bt, H = self.between, self._h_solver(lam, ratio, m)
        W = bt.cross

        def S(Z):
            tol = _TRACE_TOL
            return W.matmat(resolvent(W, lam, Z, tol=tol)) + resolvent(
                W, lam, W.rmatmat(Z), tol=tol, transpose=True
            )

        def P(Z):
            return bt.B(lam, bt.Bt(lam, Z))

        acc = dict.fromkeys(("hshs", "hshp", "hsh", "hphp", "hph", "hh"), 0.0)
        count, exact = 0, False
        for Z, block_exact in self._probe_blocks():
            exact = block_exact
            Hz = H(Z)
            HSz, HPz = H(S(Z)), H(P(Z))
            SHz, PHz = S(Hz), P(Hz)
            for key, (a, c) in dict(
                hshs=(SHz, HSz),
                hshp=(SHz, HPz),
                hsh=(SHz, Hz),
                hphp=(PHz, HPz),
                hph=(PHz, Hz),
                hh=(Hz, Hz),
            ).items():
                acc[key] += float(as_cpu64((a * c).sum()))
            count += Z.shape[1]
        return {key: val / (1 if exact else count) for key, val in acc.items()}

    def legacy_vm(self, lam, phi, sig2, varb) -> np.ndarray:
        """``spreg.panel_re.BasePanel_RE_Error``'s covariance (its formulas)."""
        T, N, s = self.T, self.N, sig2
        c = T * phi  # spreg's vi uses phi, not phi^2
        if self._how() == "dense":
            Sd = self.between.csr.toarray()
            Bs = np.eye(N) - lam * Sd
            Bi = np.linalg.inv(Bs)
            B2 = Bs @ Bs
            q = np.linalg.inv(np.eye(N) + c * B2)
            q2 = q @ q
            SBi = Sd @ Bi
            tr = [
                2 * np.trace(SBi),
                np.sum(B2 * q),
                np.trace(q),
                2 * np.sum(SBi * q),
                np.sum(q2 * B2),
                2 * np.sum((Sd @ Bs) * q2),
                2 * np.sum(SBi * q2),
            ]
        else:
            tr = self._legacy_traces(lam, c)
        tr1, tr2, tr3, tr4, tr5, tr6, tr7 = tr
        v1 = [
            (T - 1) / 2 * tr1**2 + 1 / 2 * tr4**2,
            T / (2 * s) * tr6,
            (T - 1) / (2 * s) * tr1 + 1 / (2 * s) * tr7,
        ]
        v2 = [T / (2 * s) * tr6, T**2 / (2.0 * s**2) * tr2**2, T / (2.0 * s**2) * tr5]
        v3 = [v1[2], v2[2], 1 / (2.0 * s**2) * ((T - 1) * N + tr3**2)]
        vm1 = np.linalg.inv(np.column_stack([v1, v2, v3]))
        k = varb.shape[0]
        vm = np.zeros((k + 2, k + 2))
        vm[:k, :k], vm[k:, k:] = varb, vm1[:2, :2]
        return vm

    def _legacy_traces(self, lam, c) -> list:
        bt = self.between
        apply = lambda V: V + c * bt.B(lam, bt.B(lam, V))  # noqa: E731
        tr = info_traces(
            bt.cross,
            lam,
            logdet=self.logdet,
            how="stochastic",
            probes=self.trace_probes,
        )
        acc = np.zeros(6)
        count, exact = 0, False
        for Z, block_exact in self._probe_blocks():
            exact = block_exact
            qz = _cg(apply, Z, _TRACE_TOL)
            Bz, Bqz = bt.B(lam, Z), bt.B(lam, qz)
            SBiz = bt.mv(bt.binv(lam, Z, _TRACE_TOL))
            SBqz = bt.mv(Bqz)
            SBiqz = bt.mv(bt.binv(lam, qz, _TRACE_TOL))
            for i, (a, b) in enumerate(
                [(Bz, Bqz), (Z, qz), (SBiz, qz), (Bqz, Bqz), (SBqz, qz), (SBiqz, qz)]
            ):
                acc[i] += float(as_cpu64((a * b).sum()))
            count += Z.shape[1]
        acc /= 1 if exact else count
        return [2 * tr.t1, acc[0], acc[1], 2 * acc[2], acc[3], 2 * acc[4], 2 * acc[5]]


# ---------------------------------------------------------------------------
# the lag model
# ---------------------------------------------------------------------------
def _fit_lag(
    data: PanelData,
    cross_logdet,
    *,
    phi_bounds,
    rho_bounds,
    epsilon: float,
    jacobian: bool,
    spreg_compat: bool,
    vm_traces: str,
    trace_probes: int,
) -> dict:
    """spreg's alternating phi / rho searches on within and between Grams."""
    op: PanelOperator = data.op
    N, T = op.N, op.T
    n = N * T
    Y, X = data.Y, data.X
    k = X.shape[1]
    Ym, Xm = panel_means(Y, T), panel_means(X, T)
    Dy, Dx = demean_panel(Y, N, T), demean_panel(X, N, T)
    WDy, WYm = op.matmat(Dy), spreg_matmat(op.op, Ym)
    Gw = _gram(torch.cat([Dx, Dy, WDy], dim=1))
    Gb = _gram(torch.cat([Xm, Ym, WYm], dim=1))
    logdet = PanelLogDet(cross_logdet, T)

    def gram(phi):
        return Gw + T * phi * phi * Gb

    def search(f, bounds):
        return minimize_scalar(
            f, bounds=bounds, method="bounded", options={"xatol": epsilon}
        )

    G = gram(1.0)  # the raw data
    b = np.linalg.inv(G[:k, :k]) @ G[:k, k]
    rho, phi = 0.1, 0.1
    for _ in range(100):
        phiold = phi
        v = np.r_[-b, 1.0, -rho]
        ew, eb = v @ Gw @ v, v @ Gb @ v
        res_phi = search(
            lambda p, ew=ew, eb=eb: (
                0.5 * n * math.log(ew + T * p * p * eb) - 0.5 * N * math.log(p * p)
            ),
            phi_bounds,
        )
        phi = float(res_phi.x)
        G = gram(phi)
        xtxi = np.linalg.inv(G[:k, :k])
        b0, b1 = xtxi @ G[:k, k], xtxi @ G[:k, k + 1]
        e00 = G[k, k] - G[:k, k] @ b0
        e01 = G[k, k + 1] - G[:k, k] @ b1
        e11 = G[k + 1, k + 1] - G[:k, k + 1] @ b1
        res_rho = search(
            lambda r, e00=e00, e01=e01, e11=e11: (
                0.5 * n * math.log((e00 - 2 * r * e01 + r * r * e11) / n)
                - logdet.value(r)
            ),
            rho_bounds,
        )
        rho = float(res_rho.x)
        b = b0 - rho * b1
        if abs(phiold - phi) <= 1e-7:
            break

    logll = -float(res_rho.fun) - 0.5 * n * (_LN2PI + 1.0)
    if jacobian:
        logll += 0.5 * N * math.log(phi**2)
    dev = dict(device=Y.device, dtype=Y.dtype)
    y = Dy + phi * Ym.repeat(T, 1)
    x = Dx + phi * Xm.repeat(T, 1)
    yl = WDy + phi * WYm.repeat(T, 1)
    bt = to_device(torch.from_numpy(b).reshape(-1, 1), **dev)
    xb = x @ bt
    u = y - rho * yl - xb
    predy_e = resolvent(op, rho, xb)
    q = op.matmat(predy_e)  # (I_T kron W A^-1) X b
    Gq = _gram(torch.cat([x, q], dim=1))
    xTwpy, wpy2 = Gq[:k, k], Gq[k, k]
    y64, u64, pe64 = as_cpu64(y), as_cpu64(u), as_cpu64(predy_e)
    sig2 = float((u64.T @ u64)[0, 0]) / n
    tr = info_traces(
        op.op, rho, logdet=cross_logdet, how=vm_traces, probes=trace_probes
    )
    s = sig2
    v = np.zeros((k + 3, k + 3))
    v[:k, :k] = G[:k, :k] / s
    v[k, :k] = v[:k, k] = xTwpy / s
    v[k, k] = T * (tr.t2 + tr.t3) + wpy2 / s
    v[k + 2, k] = v[k, k + 2] = T * tr.t1 / s
    v[k + 2, k + 2] = n / (2.0 * s**2)
    if spreg_compat:  # spreg's (asymmetric) phi entries
        v[k + 1, k] = v[k, k + 1] = -tr.t1 / s
        v[k + 1, k + 1] = N * (1 + 1 / phi**2)
        v[k + 2, k + 1] = -N / s
        v[k + 1, k + 2] = -N / s**2
    else:  # spreg PR 215
        v[k + 1, k] = v[k, k + 1] = -2 * tr.t1 / phi
        v[k + 1, k + 1] = 2 * N / phi**2
        v[k + 2, k + 1] = v[k + 1, k + 2] = -N / (phi * s)
    vm1 = np.linalg.inv(v)
    return dict(
        betas=np.vstack([b.reshape(-1, 1), [[rho]], [[phi]]]),
        rho=rho,
        phi=phi,
        logll=logll,
        y=y64,
        x=as_cpu64(x),
        u=u64,
        predy=y64 - u64,
        predy_e=pe64,
        e_pred=y64 - pe64,
        sig2=sig2,
        vm1=vm1,
        varb=np.linalg.inv(v[: k + 1, : k + 1]),
        traces=tr,
    )


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
_PARAMS = """
    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant (one is added).
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional ``N x N`` weights (row-standardized)."""
_SPREG_PARAMS = """
    slx_lags : int
        Number of spatial lags of ``x``.
    slx_vars : "all" or list of bool
        Variables to lag.
    time_effects : bool
        Add time dummies (first period omitted).
    epsilon : float
        Tolerance of the searches.
"""
_NAMES = """    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds : optional
        Names for the summary.
"""
_TORCH = """    method : {"lu", "full", "ord", "cheb", "mc"}
        Cross-sectional log-determinant method. spreg uses LU (and dense
        algebra for the error model); ``"cheb"`` and ``"mc"`` are matrix-free.
    device : str or torch.device, optional
        Device for the ``N T``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    vm_traces : {"auto", "dense", "stochastic"}
        Information-matrix traces: dense up to ``N = 5000`` with ``"auto"``.
"""
_ERROR_TORCH = """    slq_probes : int or "exact"
        Matrix-free methods: Rademacher probes for :math:`\\log|M|`
        (``"exact"``: the ``N`` columns of the identity, for small ``N``).
    slq_steps : int
        Lanczos steps for :math:`\\log|M|` and the quadratic forms.
    trace_probes : int or "exact"
        Hutchinson probes for stochastic traces.
"""


class _REFacade(_PanelMLFacade):
    """Shared steps of the random-effects facades."""

    def _setup(self, y, x, w, title, method, device, dtype, logdet_kw, **kw):
        self.method = C.check_method(method)
        data = self._prepare(
            y, x, w, title=title, add_constant=True, device=device, dtype=dtype, **kw
        )
        cross = data.op.op
        self._cross_logdet = make_logdet(cross, self.method.lower(), **logdet_kw)
        return data

    def _fit_error(
        self,
        data,
        *,
        legacy,
        epsilon,
        spreg_compat=False,
        x0=(0.0, 0.1),
        vm_traces="auto",
        slq_probes=16,
        slq_steps=20,
        trace_probes=32,
    ):
        exact = self.method.lower() not in _MATRIX_FREE
        core = _ErrorRE(
            data,
            self._cross_logdet,
            symmetrized=legacy,
            normalize=not legacy,
            exact=exact,
            slq_probes=slq_probes,
            slq_steps=slq_steps,
            vm_traces=vm_traces,
            trace_probes=trace_probes,
        )
        if exact and spreg_compat:  # spreg.panel_re: (lambda, phi), phi^2 = ratio
            res = minimize(
                lambda p: core.exact_value(p[0], p[1] ** 2),
                x0,
                bounds=((-1.0, 1.0), (0.0, 10000.0)),
                method="L-BFGS-B",
            )
            lam, phi = (float(v) for v in res.x)
            ratio = phi**2
        elif exact:  # spreg.panel (PR 213): the ratio itself, so 0 is reachable
            res = minimize(
                lambda p: core.exact_value(p[0], p[1]),
                x0,
                bounds=((-0.999, 0.999), (0.0, None)),
                method="L-BFGS-B",
                jac="3-point",
                options={"ftol": 1e-12, "gtol": epsilon},
            )
            lam, ratio = (float(v) for v in res.x)
            phi = math.sqrt(ratio) if legacy else ratio
        else:
            res = minimize_scalar(
                lambda lam: core._profile(lam)[0],
                bounds=(-0.999, 0.999),
                method="bounded",
                options={"xatol": epsilon},
            )
            lam = float(res.x)
            ratio = core._profile(lam)[1]
            phi = math.sqrt(ratio) if legacy else ratio
        cholesky = exact and not legacy and core.N <= _DENSE_TRACE_MAX_N
        out = core.finish(lam, ratio, cholesky)
        n = core.n
        b, sig2 = out["b"], out["sig2"]
        u = data.Y - data.X @ to_device(
            torch.from_numpy(b).reshape(-1, 1), data.Y.device, data.Y.dtype
        )
        u64 = as_cpu64(u)
        sig2_u = np.array([[ratio * sig2]])
        betas = np.vstack([b.reshape(-1, 1), [[lam]], sig2_u])
        self._set_fit(
            core,
            data.op,
            y=data.y,
            x=data.x,
            betas=betas,
            lam=np.float64(lam),
            phi=np.float64(phi),
            sig2=np.array([[sig2]]),
            sig2_u=sig2_u,
            u=u64,
            predy=data.y - u64,
            e_filtered=out["e_filtered"],
            logll=np.float64(-out["value"] - 0.5 * n * (_LN2PI + 1.0)),
            varb=out["varb"],
            epsilon=epsilon,
        )
        if legacy:
            self.vm = core.legacy_vm(lam, phi, sig2, out["varb"])
        else:
            k = b.size
            info = core.information(lam, ratio, sig2, out["m"])
            vm1 = np.zeros((k + 3, k + 3))
            vm1[:k, :k], vm1[k:, k:] = out["varb"], np.linalg.inv(info)
            self.vm1, self.vm = vm1, vm1[:-1, :-1]
        self.nfev = core.nfev

    def _fit_lag(self, data, *, legacy, epsilon, spreg_compat, vm_traces, trace_probes):
        bounds = (
            ((0.0, 1.0), (-1.0, 1.0)) if legacy else ((1e-8, 0.99999999), (-0.99, 0.99))
        )
        fit = _fit_lag(
            data,
            self._cross_logdet,
            phi_bounds=bounds[0],
            rho_bounds=bounds[1],
            epsilon=epsilon,
            jacobian=not legacy,
            spreg_compat=spreg_compat or legacy,
            vm_traces=vm_traces,
            trace_probes=trace_probes,
        )
        self._set_fit(
            fit,
            data.op,
            y=fit["y"],
            x=fit["x"],
            betas=fit["betas"],
            rho=np.float64(fit["rho"]),
            phi=np.float64(fit["phi"]),
            logll=np.float64(fit["logll"]),
            u=fit["u"],
            predy=fit["predy"],
            predy_e=fit["predy_e"],
            e_pred=fit["e_pred"],
            sig2=np.array([[fit["sig2"]]]),
            vm1=fit["vm1"],
            vm=fit["vm1"][:-1, :-1],
            varb=fit["varb"],
            epsilon=epsilon,
        )


@attributes(
    (
        "device dtype epsilon k mean_y method n name_ds name_w name_x name_y other_mid "
        "other_top output sig2n sig2n_k slx_lags slx_vars std_y t title utu warning"
    ),
)
class ML_LagRE(_REFacade):
    __doc__ = (
        """Random-effects spatial lag panel model by ML, with spreg's interface.

    The counterpart of :class:`spreg.ML_LagRE` (Elhorst 2003): alternating
    searches over the quasi-demeaning weight :math:`\\phi` and :math:`\\rho`,
    each on ``(k + 2) x (k + 2)`` Gram matrices. ``phi`` is reported as a
    coefficient; ``y``, ``x``, ``u`` and ``predy`` are the quasi-demeaned
    data, as in spreg.
"""
        + _PARAMS
        + _SPREG_PARAMS
        + """    spat_impacts : str, list of str, or None
        Spatial impacts (``"simple"``, ``"full"``, ``"power"``, ``"all"``).
"""
        + _NAMES
        + """    latex : bool
        LaTeX summary tables.
"""
        + _TORCH
        + """    trace_probes : int
        Hutchinson probes for stochastic traces.
    spreg_compat : bool
        Keep spreg's :math:`\\phi` entries of the information matrix (spreg
        PR 215 corrects them; the default).
    impacts_kw : dict, optional
        Options for :func:`torchspreg.impacts.spatial_impacts`.
    **logdet_kw
        Options for ``"cheb"``/``"mc"``.

    Attributes
    ----------
    betas : ndarray, shape (k + 2, 1)
        Coefficients, then rho and phi.
    rho, phi : float
    y, x, u, predy, predy_e, e_pred : ndarray
        Quasi-demeaned data, residuals and predictions.
    sig2 : ndarray, shape (1, 1)
    vm, vm1, varb : ndarray
        Covariance of ``betas``, with sigma^2 last, and of (beta, rho).
    logll, aic, schwarz, pr2, std_err, z_stat
        Fit statistics, as spreg.
    sp_multipliers, impacts : dict
        Spatial multipliers and :class:`~torchspreg.impacts.Impacts` by
        method. Only when ``spat_impacts`` is not None.
    summary : str
    torch_fit : dict

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1))
    >>> e = 1.0 + 2.0 * x + mu + rng.normal(scale=0.3, size=(N * T, 1))
    >>> A = np.eye(N) - 0.5 * W
    >>> y = np.vstack([np.linalg.solve(A, e[t * N:(t + 1) * N]) for t in range(T)])
    >>> m = ML_LagRE(y, x, W, spat_impacts=None)
    >>> np.round(m.betas[1:3].ravel(), 1)
    array([2. , 0.5])
    """
    )

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        epsilon=0.0000001,
        spat_impacts="simple",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        trace_probes=32,
        spreg_compat=False,
        impacts_kw=None,
        **logdet_kw,
    ):
        data = self._setup(
            y,
            x,
            w,
            "ML SPATIAL LAG PANEL - RANDOM EFFECTS",
            method,
            device,
            dtype,
            logdet_kw,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        self._fit_lag(
            data,
            legacy=False,
            epsilon=epsilon,
            spreg_compat=spreg_compat,
            vm_traces=vm_traces,
            trace_probes=trace_probes,
        )
        self.k += 2  # rho and phi
        self._names(name_ds, name_w, w)
        self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        self.name_x.append("phi")
        self._ml_criteria()
        self._set_output(
            self.name_x, self._var_types(data, constant=True) + ["rho", "phi"]
        )
        self.other_top, self.other_mid = self._ml_top(), ""
        kw = {"logdet": self._cross_logdet, **(impacts_kw or {})}
        other_end = self._impacts(
            spat_impacts, data.op.op, self.slx_lags, self.slx_vars, **kw
        )
        self._summarize(vm=vm, other_end=other_end or "", latex=latex)


@attributes(
    (
        "device dtype epsilon k mean_y method n name_ds name_w name_x name_y nfev "
        "output sig2n sig2n_k slx_lags slx_vars std_y t title torch_fit utu warning x "
        "y"
    ),
)
class ML_ErrorRE(_REFacade):
    __doc__ = (
        """Random-effects spatial error panel model by ML, with spreg's interface.

    The counterpart of :class:`spreg.ML_ErrorRE` as corrected by spreg PR 213
    (Elhorst 2003): a joint search over :math:`\\lambda \\in (-0.999, 0.999)`
    and :math:`\\phi = \\sigma^2_u / \\sigma^2 \\ge 0`. Exact methods factor
    :math:`M = I + T\\phi BB'` by a sparse LU; ``"cheb"`` and ``"mc"`` use
    Lanczos quadrature and profile :math:`\\phi` out (module docstring).
"""
        + _PARAMS
        + _SPREG_PARAMS
        + _NAMES
        + """    latex : bool
        LaTeX summary tables.
"""
        + _TORCH
        + _ERROR_TORCH
        + """    **logdet_kw
        Options for ``"cheb"``/``"mc"`` (``log|I - lambda W|``).

    Attributes
    ----------
    betas : ndarray, shape (k + 2, 1)
        Coefficients, then lambda and sigma2_u.
    lam, phi : float
        :math:`\\lambda` and :math:`\\sigma^2_u / \\sigma^2`.
    sig2, sig2_u : ndarray, shape (1, 1)
    u, predy, e_filtered : ndarray, shape (N T, 1)
        Residuals, predictions and GLS-filtered residuals.
    vm : ndarray, shape (k + 2, k + 2)
    vm1 : ndarray, shape (k + 3, k + 3)
        Covariance of (beta, lambda, sigma2_u, sigma2).
    varb : ndarray, shape (k, k)
    logll, aic, schwarz, pr2, std_err, z_stat
        Fit statistics, as spreg.
    summary : str

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1))
    >>> e = rng.normal(scale=0.3, size=(N * T, 1))
    >>> m = ML_ErrorRE(1.0 + 2.0 * x + mu + e, x, W)
    >>> round(float(m.betas[1, 0]), 1)
    2.0
    """
    )

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        epsilon=0.0000001,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        slq_probes=16,
        slq_steps=20,
        trace_probes=32,
        **logdet_kw,
    ):
        data = self._setup(
            y,
            x,
            w,
            "ML SPATIAL ERROR PANEL MODEL (SEM) - RANDOM EFFECTS",
            method,
            device,
            dtype,
            logdet_kw,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        self._fit_error(
            data,
            legacy=False,
            epsilon=epsilon,
            vm_traces=vm_traces,
            slq_probes=slq_probes,
            slq_steps=slq_steps,
            trace_probes=trace_probes,
        )
        self._names(name_ds, name_w, w)
        self.name_x.extend(["lambda", "sigma2_u"])
        self._ml_criteria()
        self._set_output(
            self.name_x,
            self._var_types(data, constant=True) + ["lambda", "sigma2_u"],
        )
        self._summarize(vm=vm, other_end=False, latex=latex)


@attributes(
    (
        "aic betas device dtype e_pred epsilon k logll mean_y method n name_ds name_w "
        "name_x name_y phi pr2 pr2_e predy predy_e rho schwarz sig2 sig2n sig2n_k "
        "slx_lags slx_vars std_err std_y summary t title torch_fit u utu varb vm vm1 "
        "warning x y z_stat"
    ),
)
class Panel_RE_Lag(_REFacade):
    """Deprecated alias of :class:`ML_LagRE` (``spreg.panel_re.Panel_RE_Lag``).

    The same alternating fit without SLX, time effects or impacts, with
    spreg's deprecated conventions: :math:`\\phi` on (0, 1) and :math:`\\rho`
    on (-1, 1), ``logll`` without :math:`(N/2)\\log\\phi^2`, ``k`` counting
    rho but not phi, spreg's information matrix and the legacy summary.

    Parameters
    ----------
    y, x, w, epsilon, vm, name_y, name_x, name_w, name_ds
        As :class:`ML_LagRE`.
    method, device, dtype, vm_traces, trace_probes, **logdet_kw
        As :class:`ML_LagRE`.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 50, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> y = x + np.tile(rng.normal(size=(N, 1)), (T, 1)) + rng.normal(size=(N * T, 1))
    >>> old, new = Panel_RE_Lag(y, x, W), ML_LagRE(y, x, W, spat_impacts=None)
    >>> bool(np.isclose(old.logll, new.logll - N / 2 * np.log(new.phi**2), rtol=1e-6))
    True
    """

    def __init__(
        self,
        y,
        x,
        w,
        epsilon=0.0000001,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        trace_probes=32,
        **logdet_kw,
    ):
        C.set_warn(self, _DEPRECATED.format("ML_LagRE"))
        data = self._setup(
            y,
            x,
            w,
            "MAXIMUM LIKELIHOOD SPATIAL LAG PANEL - RANDOM EFFECTS",
            method,
            device,
            dtype,
            logdet_kw,
            name_y=name_y,
            name_x=name_x,
        )
        self._fit_lag(
            data,
            legacy=True,
            epsilon=epsilon,
            spreg_compat=True,
            vm_traces=vm_traces,
            trace_probes=trace_probes,
        )
        self.k += 1  # rho (spreg's deprecated count)
        self._names(name_ds, name_w, w)
        self.name_x.append(C.USER.set_name_yend_sp(self.name_y))
        self.name_x.append("phi")
        self._ml_criteria()
        self._legacy_summary(vm, lag=True)


@attributes(
    (
        "aic betas device dtype e_filtered epsilon k lam logll mean_y method n name_ds "
        "name_w name_x name_y nfev phi pr2 predy schwarz sig2 sig2_u sig2n sig2n_k "
        "slx_lags slx_vars std_err std_y summary t title torch_fit u utu varb vm "
        "warning x y z_stat"
    ),
)
class Panel_RE_Error(_REFacade):
    """Deprecated alias of :class:`ML_ErrorRE` (``spreg.panel_re``).

    spreg's earlier likelihood with :math:`\\sigma^2_u = \\phi^2\\sigma^2`:
    the unit means are filtered with the symmetric similar matrix
    :math:`D^{1/2} W D^{-1/2}` of a row-standardized ``W`` with a symmetric
    pattern, without its eigendecomposition. Its fit differs from
    :class:`ML_ErrorRE`; ``logll`` omits :math:`(NT/2)\\log(NT)`, the
    covariance is spreg's and the summary is the legacy one.

    Parameters
    ----------
    y, x, w, epsilon, vm, name_y, name_x, name_w, name_ds
        As :class:`ML_ErrorRE`.
    spreg_compat : bool
        Use spreg's search: L-BFGS-B over :math:`(\\lambda, \\phi)` on
        (-1, 1) x (0, 10^4), with default tolerances. The default searches
        :math:`(\\lambda, \\phi^2)` as :class:`ML_ErrorRE`. Exact methods
        only; ``"cheb"`` and ``"mc"`` always profile :math:`\\phi` out.
    method, device, dtype, vm_traces, slq_probes, slq_steps, trace_probes
        As :class:`ML_ErrorRE`.
    **logdet_kw
        Options for ``"cheb"``/``"mc"``.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 100, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> x = rng.normal(size=(N * T, 1))
    >>> e = rng.normal(scale=0.3, size=(N * T, 1))
    >>> m = Panel_RE_Error(1.0 + 2.0 * x + mu + e, x, W)
    >>> round(float(m.betas[1, 0]), 1)
    2.0
    """

    def __init__(
        self,
        y,
        x,
        w,
        epsilon=0.0000001,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        spreg_compat=False,
        method="lu",
        device=None,
        dtype=None,
        vm_traces="auto",
        slq_probes=16,
        slq_steps=20,
        trace_probes=32,
        **logdet_kw,
    ):
        C.set_warn(self, _DEPRECATED.format("ML_ErrorRE"))
        data = self._setup(
            y,
            x,
            w,
            "MAXIMUM LIKELIHOOD SPATIAL ERROR PANEL - RANDOM EFFECTS",
            method,
            device,
            dtype,
            logdet_kw,
            name_y=name_y,
            name_x=name_x,
        )
        self._fit_error(
            data,
            legacy=True,
            epsilon=epsilon,
            spreg_compat=spreg_compat,
            vm_traces=vm_traces,
            slq_probes=slq_probes,
            slq_steps=slq_steps,
            trace_probes=trace_probes,
        )
        self._names(name_ds, name_w, w)
        self.name_x.extend(["lambda", "sig2_u"])
        self._ml_criteria()
        self._legacy_summary(vm, lag=False)
