r"""GM spatial error panels: pooled (Arraiz et al. 2010) and random effects
(Kapoor, Kelejian and Prucha 2007).

=======================  ==========================  ============================
Class                    Model                       spreg
=======================  ==========================  ============================
:class:`GM_ErrorPooled`  pooled SEM, het GM          ``spreg.GM_ErrorPooled``
:class:`GM_ErrorRE`      RE SEM, KKP moments, GLS    ``spreg.GM_ErrorRE``
:class:`GM_KKP`          deprecated, with regimes    ``spreg.sp_panels.GM_KKP``
=======================  ==========================  ============================

:class:`GM_ErrorPooled` runs the heteroskedastic GM engine of
:class:`~torchspreg.GM_Error_Het` on :class:`~torchspreg.PanelOperator`.
:class:`GM_ErrorRE` estimates :math:`\lambda, \sigma^2_v` from three within
moments, then :math:`\lambda, \sigma^2_v, \sigma^2_1` from six moments weighted
by :math:`\Xi`, then GLS on filtered data with
:math:`\theta = 1 - \sigma_v / \sigma_1`.

spreg forms ``kron(I_T, W)`` and ``Q1 = kron(J_T / T, I_N)`` as ``NT x NT``
sparse matrices. Here ``W u`` and ``W W u`` come from products on ``(T, N)``
blocks, ``Q1`` is a mean over periods, and the traces in :math:`\Xi`
(:func:`kkp_tau`) come from the exact trace kernels (Hutchinson estimates for
an operator that only has products). Nothing ``N x N`` or ``NT x NT`` is formed.

spreg defect fixed (spreg PR 216, open): with ``full_weights=True`` spreg's
``_get_Tau`` divides :math:`T_{12}` by ``N`` twice and drops the factor 2 of
:math:`T_{22}`, so :math:`\Xi` is not the :math:`T_W` of KKP (2007).
``spreg_compat=True`` reproduces spreg.

References
----------
Kapoor, M., Kelejian, H. H. and Prucha, I. R. (2007). Panel data models with
spatially correlated error components. *Journal of Econometrics* 140(1),
97-130.

Arraiz, I., Drukker, D. M., Kelejian, H. H. and Prucha, I. R. (2010). A
spatial Cliff-Ord-type model with heteroskedastic innovations: small and large
sample results. *Journal of Regional Science* 50(2), 592-614.

Baltagi, B. H., Song, S. H. and Koh, W. (2003). Testing panel data regression
models with spatial error correlation. *Journal of Econometrics* 117(1),
123-150.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from . import _spreg_compat as C  # noqa: N812
from . import diagnostics as D  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, to_device
from .error_sp import GMFit, _host64, _ols, _times, optim_moments
from .error_sp_het import _fit_gm_error_het
from .panel import (
    _TEST_HEAD,
    PanelOperator,
    _as_tensor,
    _cross_section,
    _PanelFacade,
)
from .regimes import Chow, RegimeDesign, check_reg_list

__all__ = [
    "GM_ErrorPooled",
    "GM_ErrorRE",
    "GM_KKP",
    "KKPFit",
    "fit_gm_error_re",
    "kkp_moments",
    "kkp_tau",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.panel.BaseGM_ErrorPooled (GM_ErrorPooled)": (
        "panel_gm._fit_pooled: the GM_Error_Het engine on PanelOperator "
        "(spreg forms kron(I_T, W))"
    ),
    "spreg.panel.BaseGM_ErrorRE (GM_ErrorRE)": (
        "panel_gm.fit_gm_error_re: W u per period on (T, N) blocks, Q1 as a "
        "mean over periods (spreg: sparse kron(I_T, W) and kron(J_T / T, I_N))"
    ),
    "spreg.panel.BaseGM_ErrorRE._moments_kkp (GM_ErrorRE)": (
        "panel_gm.kkp_moments: the same (T, N) formulas, on the device"
    ),
    "spreg.panel.BaseGM_ErrorRE._get_Tau (GM_ErrorRE)": (
        "panel_gm.kkp_tau: exact trace kernels (spreg forms W'W); T_W of KKP "
        "2007 as spreg PR 216, spreg_compat=True keeps spreg's"
    ),
    "spreg.sp_panels.BaseGM_KKP, _moments_kkp, _get_Tau (GM_KKP)": (
        "panel_gm.fit_gm_error_re, kkp_moments, kkp_tau"
    ),
    "spreg.sp_panels._get_panel_data (GM_KKP)": "panel_gm._kkp_panel_data",
    "spreg.regimes.Regimes_Frame (GM_KKP)": (
        "torchspreg.regimes.RegimeDesign.expand_dense: the N T x k R design on "
        "the device"
    ),
    "spreg.summary_output.GM_Panels (GM_KKP)": (
        "panel_gm.GM_KKP._legacy_summary: the deprecated layout and Chow test"
    ),
}

_RULE = "-" * 84 + "\n"
_BSK_WARN = (
    "Warning: The properties of the LM Conditional RE test using GM have not been\n"
    "         established. We recommend using ML_ErrorPooled.\n"
)
_KKP_DEPRECATED = (
    "This function is deprecated and was superseded by spreg.GM_ErrorRE in panel.py"
)


# ---------------------------------------------------------------------------
# KKP moments and weights
# ---------------------------------------------------------------------------
def _period_lags(op: PanelOperator, U: torch.Tensor):
    """``u``, ``W u`` and ``W W u`` as ``(T, N)`` blocks.

    CPU float64 sparse weights take spreg's exact NumPy path (``W @ u_mat.T``
    with SciPy's CSR kernel), so the moments match spreg to the last bit.
    """
    T, N = op.T, op.N
    csr = getattr(op.op, "_csr", None)
    if csr is not None and op.op.device.type == "cpu" and _host64(U):
        u = U.numpy().reshape(T, N)
        ub = (csr @ u.T).T
        return u, ub, (csr @ ub.T).T, np.tile
    WU = op.matmat(U)
    WWU = op.matmat(WU)
    return U.reshape(T, N), WU.reshape(T, N), WWU.reshape(T, N), None


def kkp_moments(op: PanelOperator, u, i: int, trace_wtw=None) -> list[np.ndarray]:
    r"""KKP (2007) moments ``[G, g]`` under ``Q0`` (within) or ``Q1`` (between).

    spreg's ``BaseGM_ErrorRE._moments_kkp``. With :math:`\bar u = (I_T
    \otimes W) u`, :math:`\bar{\bar u} = (I_T \otimes W)\bar u` and
    :math:`Q_0 = (I_T - J_T/T) \otimes I_N`, :math:`Q_1 = J_T/T \otimes I_N`:

    .. math::

        g = \frac{1}{c}\begin{bmatrix} u'Qu \\ \bar u'Q\bar u \\ u'Q\bar u
        \end{bmatrix},\quad
        G = \frac{1}{c}\begin{bmatrix}
            2u'Q\bar u & -\bar u'Q\bar u & a \\
            2\bar{\bar u}'Q\bar u & -\bar{\bar u}'Q\bar{\bar u} &
            a \operatorname{tr}(W'W)/N \\
            u'Q\bar{\bar u} + \bar u'Q\bar u & -\bar u'Q\bar{\bar u} & 0
        \end{bmatrix}

    with :math:`c = a = N(T-1)` for ``Q0``; for ``Q1``, :math:`c = N` and the
    variance column moves to a fourth column (:math:`\sigma^2_1`).

    Parameters
    ----------
    op : PanelOperator
        :math:`I_T \otimes W`.
    u : torch.Tensor, shape (N T, 1)
        Residuals, time-major, on ``op.device``.
    i : {0, 1}
        ``Q0`` or ``Q1``.
    trace_wtw : float, optional
        :math:`\operatorname{tr}(W'W)` (``op.op.trace_wtw`` by default).

    Returns
    -------
    list of numpy.ndarray
        ``[G, g]``: G is ``(3, 3)`` for ``Q0`` and ``(3, 4)`` for ``Q1``.
    """
    if i not in (0, 1):
        raise ValueError(f"i must be 0 (Q0) or 1 (Q1), got {i!r}")
    T, N = op.T, op.N
    trw = op.op.trace_wtw if trace_wtw is None else trace_wtw
    with torch.no_grad():
        U = u.detach().reshape(-1, 1)
        um, ub, ubb, tile = _period_lags(op, U)

        def q(a):
            m = a.mean(0)
            if i == 0:
                return a - m
            return tile(m, (T, 1)) if tile is not None else m.expand_as(a)

        def s(a, b):
            return float((a * b).sum())

        qu, qub, qubb = q(um), q(ub), q(ubb)
        G11, G12 = 2 * s(um, qub), -s(ub, qub)
        G21, G22 = 2 * s(ubb, qub), -s(ubb, qubb)
        G31, G32 = s(um, qubb) + s(ub, qub), -s(ub, qubb)
        g = np.array([[s(um, qu), s(ub, qub), s(um, qub)]]).T
    if i == 0:
        c = N * (T - 1)
        G = np.array([[G11, G12, c], [G21, G22, trw * (T - 1)], [G31, G32, 0]]) / c
        return [G, g / c]
    G = np.array([[G11, G12, 0, N], [G21, G22, 0, trw], [G31, G32, 0, 0]]) / N
    return [G, g / N]


def kkp_tau(op, spreg_compat: bool = False) -> np.ndarray:
    r"""The matrix :math:`T_W` of KKP (2007), spreg's ``_get_Tau``.

    .. math::

        T_W = \frac1N \begin{bmatrix}
            2N & 2\operatorname{tr}(W'W) & 0 \\
            \cdot & 2\operatorname{tr}((W'W)^2) & \operatorname{tr}(W'W(W + W'))\\
            \cdot & \cdot & \operatorname{tr}(WW + W'W)
        \end{bmatrix}

    from the exact trace kernels of ``op``
    (:attr:`~torchspreg.operators.WeightsOperator.trace_wtw`, ``frob_wtw``,
    ``trace_wtww``, ``trace_w2``).

    Parameters
    ----------
    op : WeightsOperator
        Cross-sectional weights.
    spreg_compat : bool
        spreg's values: :math:`T_{12}` divided by ``N`` twice and
        :math:`T_{22}` without its factor 2 (fixed by spreg PR 216).

    Returns
    -------
    numpy.ndarray, shape (3, 3)

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> from torchspreg import as_operator
    >>> W = as_operator(sp.csr_array(np.array([[0, 1.0], [1.0, 0]])))
    >>> kkp_tau(W)
    array([[2., 2., 0.],
           [2., 2., 0.],
           [0., 0., 2.]])
    """
    N, trw = op.n, op.trace_wtw
    t23 = 2 * op.trace_wtww  # tr(W'W W') = tr(W'W W)
    t33 = op.trace_w2 + trw
    t12, t22 = 2 * trw, 2 * op.frob_wtw
    if spreg_compat:
        t12, t22 = t12 / N, t22 / 2
    return np.array([[2 * N, t12, 0], [t12, t22, t23], [0, t23, t33]]) / N


def _q1_quad(op: PanelOperator, V: torch.Tensor) -> float:
    r""":math:`v' Q_1 v = T \sum_i \bar v_i^2` (spreg's sparse ``Q1``)."""
    T, N = op.T, op.N
    if _host64(V):
        v = V.numpy().reshape(-1)
        m = (v.reshape(T, N) * (1.0 / T)).sum(0)
        return float(np.dot(v, np.tile(m, T)))
    m = V.reshape(T, N).mean(0)
    return float(T * (as_cpu64(m) ** 2).sum())


def _filter(op: PanelOperator, lam: float, B: torch.Tensor) -> torch.Tensor:
    return B - lam * op.matmat(B)


def _quasi_demean(op: PanelOperator, theta: float, B: torch.Tensor) -> torch.Tensor:
    """:math:`(I - \\theta Q_1) B`."""
    blocks = op.to_blocks(B)
    return op.from_blocks(blocks - theta * blocks.mean(0, keepdim=True))


@dataclass
class KKPFit:
    """Result of :func:`fit_gm_error_re`.

    Attributes
    ----------
    betas : numpy.ndarray, shape (k + 3, 1)
        Coefficients, then lambda, sigma2_v and sigma2_1.
    lam, sig2_v, sig2_1, theta : float
        Spatial parameter, variance components and GLS weight.
    u, predy, e_filtered : numpy.ndarray, shape (N T, 1)
    vm : numpy.ndarray, shape (k, k)
        Covariance of the coefficients (the GLS OLS, as spreg).
    xtx : numpy.ndarray, shape (k, k)
        ``X'X`` of the first-step OLS.
    extra : dict
        ``tau`` (``3 x 3``), the first-step values ``lam1``, ``sig2_v1``,
        ``sig2_11`` and the moments ``moments``.
    """

    betas: np.ndarray
    lam: float
    sig2_v: float
    sig2_1: float
    theta: float
    u: np.ndarray
    predy: np.ndarray
    e_filtered: np.ndarray
    vm: np.ndarray
    xtx: np.ndarray
    extra: dict = field(default_factory=dict)


def fit_gm_error_re(
    op: PanelOperator, Y, X, full_weights: bool = False, spreg_compat: bool = False
) -> KKPFit:
    r"""KKP (2007) GM random-effects spatial error model (``BaseGM_ErrorRE``).

    1. OLS; :math:`\lambda, \sigma^2_v` from the three ``Q0`` moments;
       :math:`\sigma^2_1 = \hat\varepsilon' Q_1 \hat\varepsilon / N`.
    2. :math:`\lambda, \sigma^2_v, \sigma^2_1` from the six moments weighted
       by :math:`\Xi = \operatorname{diag}(\sigma_v^4/(T-1), \sigma_1^4)
       \otimes T_W` (:math:`T_W = I_3` unless ``full_weights``).
    3. OLS of :math:`(I - \theta Q_1)(I - \lambda W)` ``[y, X]``.

    Parameters
    ----------
    op : PanelOperator
        :math:`I_T \otimes W` (``T >= 2``).
    Y : torch.Tensor, shape (N T, 1)
    X : torch.Tensor, shape (N T, k)
        With the constant; on ``op.device``.
    full_weights : bool
        Weight the moments with :func:`kkp_tau`.
    spreg_compat : bool
        spreg's ``_get_Tau`` (see :func:`kkp_tau`).

    Returns
    -------
    KKPFit
    """
    T, N = op.T, op.N
    if T < 2:
        raise ValueError("the KKP estimator needs at least two periods")
    with torch.no_grad():
        ols = _ols(Y, X)
        trw = op.op.trace_wtw
        m0 = kkp_moments(op, ols.u, 0, trw)
        lam1, sv1 = optim_moments(m0, all_par=True)
        s11 = _q1_quad(op, _filter(op, lam1, ols.u)) / N
        tau = kkp_tau(op.op, spreg_compat) if full_weights else np.eye(3)
        xi = np.kron(np.diag([sv1 * sv1 / (T - 1), s11 * s11]), tau)
        m1 = kkp_moments(op, ols.u, 1, trw)
        G = np.vstack((np.hstack((m0[0], np.zeros((3, 1)))), m1[0]))
        g = np.vstack((m0[1], m1[1]))
        lam, sv, s1 = optim_moments(
            [G, g], vcX=xi, all_par=True, start=[lam1, sv1, s11]
        )
        lam, sv, s1 = float(lam), float(sv), float(s1)
        theta = 1 - np.sqrt(sv) / np.sqrt(s1)
        ys = _quasi_demean(op, theta, _filter(op, lam, Y))
        xs = _quasi_demean(op, theta, _filter(op, lam, X))
        gls = _ols(ys, xs)
        n, k = X.shape
        sig2 = float(np.sum(as_cpu64(gls.u) ** 2)) / (n - k)
        predy = _times(X, gls.betas)
        U = Y - predy
        e_f = U - lam * op.matmat(U)
    extra = dict(tau=tau, lam1=lam1, sig2_v1=sv1, sig2_11=s11, moments=[G, g])
    return KKPFit(
        betas=np.vstack((gls.betas, [[lam], [sv], [s1]])),
        lam=lam,
        sig2_v=sv,
        sig2_1=s1,
        theta=float(theta),
        u=as_cpu64(U),
        predy=as_cpu64(predy),
        e_filtered=as_cpu64(e_f),
        vm=sig2 * gls.xtxi,
        xtx=ols.xtx,
        extra=extra,
    )


def _fit_pooled(op: PanelOperator, Y, X, max_iter=1, step1c=False, **het) -> GMFit:
    """spreg's ``BaseGM_ErrorPooled``: het GM on the panel operator."""
    kw = dict(hard_bound=False, psi="exact", psi_probes=64, seed=0) | het
    return _fit_gm_error_het(op, Y, X, max_iter, 0.00001, step1c, **kw)


# ---------------------------------------------------------------------------
# facades
# ---------------------------------------------------------------------------
_KKP_PARAMS = """
    full_weights : bool
        Weight the six moments by :func:`kkp_tau` (otherwise the identity in
        each block of three).
    spreg_compat : bool
        Reproduce spreg's ``full_weights`` weighting (spreg PR 216 fixes it;
        see :func:`kkp_tau`).
    device : str or torch.device, optional
        Device for the ``N T``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS)."""


class _GMPanelFacade(_PanelFacade):
    #: spreg's GM classes store ``vm`` as a plain attribute
    vm = None

    def _set_kkp(self, fit: KKPFit, op, y, x) -> None:
        self._set_fit(
            fit,
            op,
            y=y,
            x=x,
            xtx=fit.xtx,
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            vm=fit.vm,
        )
        self.lam, self.sig2_v, self.sig2_1 = fit.lam, fit.sig2_v, fit.sig2_1


@attributes(
    (
        "device dtype k mean_y n name_ds name_w name_x name_y other_top sig2n sig2n_k "
        "slx_lags slx_vars std_y title utu warning x y"
    ),
)
class GM_ErrorPooled(_GMPanelFacade):
    """Pooled spatial error panel model by GM, with spreg's interface.

    The counterpart of :class:`spreg.GM_ErrorPooled`: the ``T`` periods share
    the coefficients and :math:`\\lambda`, estimated by the heteroskedastic GM
    procedure of :class:`~torchspreg.GM_Error_Het` on :math:`I_T \\otimes W`.

    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant.
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional ``N x N`` weights.
    slx_lags : int
        Number of spatial lags of ``x``.
    slx_vars : "all" or list of bool
        Variables to lag.
    time_effects : bool
        Add time dummies (first period omitted).
    nonspat_diag : bool
        Run the BSK ``LMC_RE`` test (:func:`~torchspreg.BSK_tests`) at this
        fit's lambda and residuals; stored as ``bsk``.
    max_iter : int
        Iterations of steps 2a and 2b (Arraiz et al. 2010).
    step1c : bool
        Include step 1c.
    vm : bool
        Append the variance matrix to the summary.
    name_y, name_x, name_w, name_ds : optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    device : str or torch.device, optional
        Device for the ``N T``-length work.
    dtype : torch.dtype, optional
        Floating dtype (float64 by default; float32 on MPS).
    psi, psi_probes, seed
        As :class:`~torchspreg.GM_Error_Het`.

    Attributes
    ----------
    betas : ndarray, shape (k + 1, 1)
        Coefficients, lambda last.
    u, predy, e_filtered : ndarray, shape (N T, 1)
    vm : ndarray, shape (k + 1, k + 1)
        Covariance of the betas and lambda.
    iteration, iter_stop, step1c, xtx
        As :class:`~torchspreg.GM_Error_Het`.
    t : int
        Number of periods.
    w : object
        The weights as passed.
    bsk : pandas.DataFrame
        The ``LMC_RE`` test (with ``nonspat_diag``).
    pr2, std_err, z_stat, summary, output
    torch_fit : GMFit

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 200, 3
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> y = 1.0 + 2.0 * x + rng.normal(scale=0.3, size=(N * T, 1))
    >>> m = GM_ErrorPooled(y, x, W, nonspat_diag=False)
    >>> np.round(m.betas[:2].ravel(), 1)
    array([1., 2.])
    """

    def __init__(
        self,
        y,
        x,
        w,
        slx_lags=0,
        slx_vars="all",
        time_effects=False,
        nonspat_diag=True,
        max_iter=1,
        step1c=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        latex=False,
        device=None,
        dtype=None,
        psi="exact",
        psi_probes=64,
        seed=0,
    ):
        data = self._prepare(
            y,
            x,
            w,
            title="GMM POOLED SPATIAL ERROR MODEL (SEM)",
            add_constant=True,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        fit = _fit_pooled(
            data.op,
            data.Y,
            data.X,
            max_iter,
            step1c,
            psi=psi,
            psi_probes=psi_probes,
            seed=seed,
        )
        self._set_fit(
            fit,
            data.op,
            y=data.y,
            x=data.x,
            xtx=fit.extra["xtx"],
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            vm=fit.vm,
        )
        self.step1c, self.iteration = step1c, fit.iteration
        self.iter_stop = C.iter_msg(self.iteration, max_iter)
        for msg in fit.extra["warns"]:
            C.set_warn(self, msg)
        self.w = w
        self._names(name_ds, name_w, w)
        self.name_x.append("lambda")
        self._set_output(self.name_x, self._var_types(data, constant=True) + ["lambda"])
        self.other_top = C._summary_iteration(self)
        other_end = ""
        if nonspat_diag:
            from .diagnostics_panel import _bsk, _bsk_text

            self.bsk = _bsk(self, data.op, ["LMC_RE"])
            other_end = "\nDIAGNOSTIC TESTS\n" + _RULE + _TEST_HEAD
            other_end += _bsk_text(self.bsk) + _BSK_WARN
        self._summarize(vm=vm, other_end=other_end, latex=latex)


@attributes(
    (
        "device dtype k mean_y n name_ds name_w name_x name_y sig2n sig2n_k slx_lags "
        "slx_vars std_y title utu warning x y"
    ),
)
class GM_ErrorRE(_GMPanelFacade):
    __doc__ = (
        r"""Random-effects spatial error panel model by GM (KKP 2007), spreg's
    interface.

    The counterpart of :class:`spreg.GM_ErrorRE` (:func:`fit_gm_error_re`).
    ``betas`` appends :math:`\lambda`, :math:`\sigma^2_v` and
    :math:`\sigma^2_1`; ``vm`` covers the coefficients only, as spreg.

    Parameters
    ----------
    y, x, w, slx_lags, slx_vars, time_effects
        As :class:`GM_ErrorPooled`.
    regimes : None
        Not implemented (``NotImplementedError``), as spreg.
    vm, name_y, name_x, name_w, name_ds, latex
        As :class:`GM_ErrorPooled`.
    name_regimes : str, optional
        Ignored (spreg's signature)."""
        + _KKP_PARAMS
        + r"""

    Attributes
    ----------
    betas : ndarray, shape (k + 3, 1)
    lam, sig2_v, sig2_1 : float
        The last three entries of ``betas``.
    u, predy, e_filtered : ndarray, shape (N T, 1)
    vm : ndarray, shape (k, k)
    xtx : ndarray, shape (k, k)
        ``X'X`` of the first-step OLS.
    t : int
        Number of periods.
    pr2, std_err, z_stat, summary, output
    torch_fit : KKPFit
        Also ``theta`` and the moment weights ``extra["tau"]``.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> N, T = 300, 4
    >>> W = sp.diags_array([np.ones(N - 1), np.ones(N - 1)], offsets=[-1, 1])
    >>> W = sp.csr_array(W / W.sum(1)[:, None])
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(N * T, 1))
    >>> mu = np.tile(rng.normal(size=(N, 1)), (T, 1))
    >>> m = GM_ErrorRE(1.0 + 2.0 * x + mu + rng.normal(size=(N * T, 1)), x, W)
    >>> np.round(m.betas[:2].ravel(), 1)
    array([1., 2.])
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
        full_weights=False,
        regimes=None,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,  # noqa: ARG002 (spreg's signature)
        latex=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        data = self._prepare(
            y,
            x,
            w,
            title="GMM SPATIAL ERROR PANEL MODEL - RANDOM EFFECTS (KKP)",
            add_constant=True,
            name_y=name_y,
            name_x=name_x,
            slx_lags=slx_lags,
            slx_vars=slx_vars,
            time_effects=time_effects,
            device=device,
            dtype=dtype,
        )
        if time_effects:
            self.title += " WITH TIME EFFECTS"
        if regimes is not None:
            raise NotImplementedError(
                "Regimes are not currently implemented for GM_ErrorRE."
            )
        fit = fit_gm_error_re(data.op, data.Y, data.X, full_weights, spreg_compat)
        self._set_kkp(fit, data.op, data.y, data.x)
        self._names(name_ds, name_w, w)
        self.name_x.extend(["lambda", " sigma2_v", "sigma2_1"])  # spreg's space
        types = self._var_types(data, constant=True)
        self._set_output(self.name_x, types + ["lambda", "sigma2_v", "sigma2_1"])
        self._summarize(vm=vm, other_end=False, latex=latex)


# ---------------------------------------------------------------------------
# the deprecated GM_KKP
# ---------------------------------------------------------------------------
def _strip_digits(name: str) -> str:
    return "".join(c for c in name if not c.isdigit())


def _kkp_panel_data(y, x, N: int, name_y, name_x):
    """spreg's ``sp_panels._get_panel_data``: wide or long, names."""
    if isinstance(y, pd.Series | pd.DataFrame):
        if name_y is None:
            name_y = y.columns.to_list() if hasattr(y, "columns") else y.name
        y = y.to_numpy()
    if isinstance(x, pd.Series | pd.DataFrame):
        if name_x is None:
            name_x = x.columns.to_list() if hasattr(x, "columns") else x.name
        x = x.to_numpy()
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    if y.shape[0] % N:
        raise ValueError("y must be ntx1 or nxt, and w must be an nxn weights object.")
    n, T = y.shape
    k = x.shape[1] // T
    if x.shape[0] not in (n, n * T) or x.shape[1] not in (k, k * T):
        raise ValueError(
            "X must have either n rows and k*t columns or n*t rows and k columns."
        )
    if T > 1:
        y = y.reshape(-1, 1, order="F")
        x = np.column_stack(
            [x[:, T * j : T * (j + 1)].reshape(-1, order="F") for j in range(k)]
        )
    if name_y:
        if not isinstance(name_y, str | list):
            raise ValueError("name_y must either be strings or a list of strings.")
        if isinstance(name_y, list):
            name_y = _strip_digits(name_y[0]) if len(name_y) > 1 else name_y[0]
    if name_x:
        if len(name_x) not in (k, k * T):
            raise ValueError(
                "Names of columns in X must have exactly either k or k*t elements."
            )
        if len(name_x) > k:
            name_x = [_strip_digits(name_x[j * T]) for j in range(k)]
    return y, x, name_y, name_x


@attributes(
    (
        "device dtype k mean_y name_ds name_w name_x name_y pr2 sig2n sig2n_k std_err "
        "std_y title utu warning y z_stat"
    ),
    regimes=(
        "cols2regi constant_regi kf kr kryd name_regimes name_x_r nr regime_err_sep "
        "regimes regimes_set"
    ),
)
class GM_KKP(_GMPanelFacade):
    __doc__ = (
        r"""Deprecated alias of :class:`GM_ErrorRE` (``spreg.sp_panels.GM_KKP``).

    The same fit, plus regimes (every coefficient varies by regime) with the
    Chow test, and spreg's legacy summary. As spreg, ``n`` is the number of
    units ``N`` (the summary's observations and degrees of freedom); no
    SLX or time effects.

    Parameters
    ----------
    y : array or pandas object, shape (N, T) or (N T, 1)
        Dependent variable, wide or long (time-major).
    x : array or pandas object, shape (N, k T) or (N T, k)
        Regressors without a constant.
    w : Graph, W, sparse matrix, WeightsOperator or PanelOperator
        Cross-sectional ``N x N`` weights.
    regimes : list or array, length N or N T, optional
        Regime of each unit (repeated over periods) or observation.
    vm, name_y, name_x, name_w, name_ds
        As :class:`GM_ErrorRE`.
    name_regimes : str, optional
        Name of the regimes variable."""
        + _KKP_PARAMS
        + r"""

    Attributes
    ----------
    betas, lam, sig2_v, sig2_1, u, predy, e_filtered, vm, xtx, t
        As :class:`GM_ErrorRE`.
    n : int
        ``N``, as spreg.
    x : ndarray or scipy.sparse.csr_array
        The regimes design is sparse, as spreg.
    chow : Chow
        Chow tests across regimes. Only with ``regimes``, which also sets
        ``kr``, ``kf``, ``kryd``, ``nr``, ``regimes_set`` and ``name_x_r``.
    summary : str
    torch_fit : KKPFit
    """
    )

    def __init__(
        self,
        y,
        x,
        w,
        full_weights=False,
        regimes=None,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        C.set_warn(self, _KKP_DEPRECATED)
        C.USER.check_arrays(y, x)
        cross = _cross_section(w, device, dtype)
        N = cross.n
        bigy, bigx, name_y, name_x = _kkp_panel_data(y, x, N, name_y, name_x)
        x_c, name_x, warn = C.USER.check_constant(bigx, name_x)
        C.set_warn(self, warn)
        self.title = "GM SPATIAL ERROR PANEL MODEL - RANDOM EFFECTS (KKP)"
        self.name_x = C.USER.set_name_x(name_x, x_c)
        op = PanelOperator(cross, bigy.shape[0] // N)
        Y = to_device(_as_tensor(bigy), op.device, op.dtype)
        X = to_device(_as_tensor(np.ascontiguousarray(x_c)), op.device, op.dtype)
        x_attr = x_c
        if regimes is not None:
            X, x_attr = self._regimes(regimes, name_regimes, X, op)
        fit = fit_gm_error_re(op, Y, X, full_weights, spreg_compat)
        self._set_kkp(fit, op, bigy, x_attr)
        self.t, self.n = op.T, N
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        self.name_x.extend(["lambda", " sigma2_v", "sigma2_1"])
        self.name_w = C.name_w(name_w, w)
        if regimes is not None:
            self.kf += 3
            self.chow = Chow(self)
            self.title += " WITH REGIMES"
        self._legacy_summary(vm, regimes is not None)

    def _regimes(self, regimes, name_regimes, X, op: PanelOperator):
        """spreg's ``_set_regimes`` and ``Regimes_Frame``: every column by regime."""
        self.regimes = regimes
        self.name_regimes = C.USER.set_name_ds(name_regimes)
        self.constant_regi, self.cols2regi, self.regime_err_sep = "many", "all", False
        reg, _ = check_reg_list(regimes, None, len(regimes))
        if len(reg) == op.N:
            reg = np.tile(np.asarray(reg), op.T)
        elif len(reg) != op.n:
            raise ValueError(
                "The length of 'regimes' must be either equal to n or n*t."
            )
        k = X.shape[1] - 1
        design = RegimeDesign(reg, k, "many", "all", self.name_x[1:])
        self.regimes_set = design.regimes_set
        self.name_x_r = self.name_x
        self.name_x = design.name_x
        self.kr, self.kf, self.kryd, self.nr = design.kr, design.kf, 0, design.nr
        return design.expand_dense(X), design.expand(X)

    def _legacy_summary(self, vm: bool, regimes: bool) -> None:
        """spreg's ``summary_output.GM_Panels``."""
        from .panel_ml import _pr2

        k = len(self.vm)
        self.std_err = D.se_betas(self.vm)
        self.z_stat = D.t_stat(self.betas, self.vm, z_stat=True)
        self.pr2 = _pr2(self.y, self.predy)
        s = "REGRESSION\n----------\n"
        title = "SUMMARY OF OUTPUT: " + self.title + "\n"
        s += title + "-" * (len(title) - 1) + "\n"
        s += f"{'Data set':<20s}:{self.name_ds:>12s}\n"
        s += f"{'Weights matrix':<20s}:{self.name_w:>12s}\n"
        gap = " " * 16
        s += (
            f"{'Dependent Variable':<20s}:{self.name_y:>12s}{gap}"
            f"{'Number of Observations':<22s}:{self.n:12d}\n"
            f"{'Mean dependent var':<20s}:{self.mean_y:12.4f}{gap}"
            f"{'Number of Variables':<22s}:{self.k:12d}\n"
            f"{'S.D. dependent var':<20s}:{self.std_y:12.4f}{gap}"
            f"{'Degrees of Freedom':<22s}:{self.n - self.k:12d}\n"
        )
        s += f"{'Pseudo R-squared':<20s}:{self.pr2:12.4f}\n"
        s += "\n" + _RULE
        s += "            Variable     Coefficient       Std.Error     z-Statistic"
        s += "     Probability\n" + _RULE
        for i in range(k):
            s += (
                f"{self.name_x[i]:>20s}    {self.betas[i][0]:12.7f}    "
                f"{self.std_err[i]:12.7f}    {self.z_stat[i][0]:12.7f}    "
                f"{self.z_stat[i][1]:12.7f}\n"
            )
        for i in range(k, len(self.betas)):
            s += f"{self.name_x[i]:>20s}    {self.betas[i][0]:12.7f}    \n"
        s += _RULE
        if regimes:
            s += f"Regimes variable: {self.name_regimes}\n"
        s += getattr(self, "warning", "")
        if vm:
            s += "\nCOEFFICIENTS VARIANCE MATRIX\n----------------------------\n"
            s += "".join(f"{name:>12s}" for name in self.name_x) + "\n"
            for row in self.vm:
                s += "".join(f"{v:12.6f}" for v in row) + "\n"
        if regimes:
            s += self._chow_text()
        s += "================================ END OF REPORT "
        s += "====================================="
        self.summary = s

    def _chow_text(self) -> str:
        """spreg's ``summary_chow``: the constant, then variables sorted by name."""
        joint, regi = self.chow.joint, self.chow.regi
        names = self.name_x_r[1:]
        order = [0] + (np.argsort(names) + 1).tolist()
        names = ["CONSTANT", *names]
        s = "\nREGIMES DIAGNOSTICS - CHOW TEST\n"
        s += "                 VARIABLE        DF        VALUE           PROB\n"
        for i in order:
            s += (
                f"{names[i]:>25s}        {self.nr - 1:2d}    {regi[i, 0]:12.3f}"
                f"        {regi[i, 1]:9.4f}\n"
            )
        s += (
            f"{'Global test':>25s}        {self.kr * (self.nr - 1):2d}    "
            f"{joint[0]:12.3f}        {joint[1]:9.4f}\n"
        )
        return s
