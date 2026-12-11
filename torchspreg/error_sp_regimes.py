r"""GM error models with regimes (spreg ``error_sp(_het, _hom)_regimes``).

The KP98 (Kelejian and Prucha 1998, 1999), heteroskedastic (Arraiz et al.
2010) and homoskedastic (Drukker et al. 2013) GM error, endogenous-error and
combo models with coefficients by regime:

==========================  ================================================
Class                       Model
==========================  ================================================
:class:`GM_Error_Regimes`   KP98 error model
GM_Endog_Error_Regimes      KP98 error model with endogenous variables
:class:`GM_Combo_Regimes`   KP98 SARAR (``W y`` instrumented)
``*_Het_Regimes``           the same with the heteroskedastic GM steps
``*_Hom_Regimes``           the same with the homoskedastic GM steps
:class:`GMM_Error_Regimes`  one entry point: ``estimator`` x model
==========================  ================================================

Two fits, chosen by spreg's option rules:

- pooled (default): one regression on the regime design, a global
  :math:`\lambda` (and :math:`\rho`), Chow tests;
- separate (``regime_err_sep``; ``regime_lag_sep`` in the combo models): one
  model per regime on its restricted, re-standardized ``W``
  (:func:`~torchspreg.regimes.w_regime`), every coefficient by regime.

As spreg, the pooled fits filter the columns ``[1, X]`` and then split them by
regime, :math:`(W X)_r`. KP98 pooled fits are built from segment Grams of
``[Z, H]`` (no ``n x K`` design). The het and hom pooled fits use the expanded
design as a dense ``n x K`` tensor, because spreg's covariance filters the
regime columns, :math:`X_r - \lambda W X_r`. Nothing ``n x n`` is formed; the
hom traces come from the trace kernels (:class:`~torchspreg.GM_Error_Hom`).

Differences from spreg (``spreg_compat=False``, the default):

- pooled ``GM_Endog_Error_Het_Regimes``, ``GM_Combo_Het_Regimes`` and the
  three ``*_Hom_Regimes``: the data are filtered with the current
  :math:`\lambda` in every iteration (spreg filters with the first-step
  :math:`\lambda_1` throughout, so ``max_iter`` does not change the betas),
  and ``GM_Combo_Het_Regimes`` clips :math:`\rho` to ``[-0.9, 0.9]`` as
  :class:`~torchspreg.GM_Combo_Het` (spreg's pooled regimes classes do not
  clip);
- separate ``GM_Endog_Error_Het_Regimes``: the last coefficient is not clipped
  (as :class:`~torchspreg.GM_Endog_Error_Het`), and :math:`\lambda` is named
  ``r_lambda`` (spreg: ``rlambda``);
- pooled heteroskedastic fits warn when :math:`\lambda` reaches the bound;
- combo models with ``regime_lag_sep`` and ``slx_lags > 0``: :math:`W y` and
  its instruments use the regime ``W`` and :math:`\rho` is reported per
  regime (spreg uses the full ``W`` and treats :math:`W y` as an ordinary
  endogenous variable); with ``yend`` and SLX the instruments start at
  :math:`W^{s+1} X` (:func:`~torchspreg.twosls_sp.set_endog`);
- the combo models warn about ``cols2regi`` only when a flag is False (spreg
  also warns for ``cols2regi="all"``);
- the Chow test of pooled endogenous models locates the coefficients by the
  design (as :class:`~torchspreg.TSLS_Regimes`).

``spreg_compat=True`` reproduces all of these. In both modes the het and hom
classes pass ``hard_bound`` to the moment solver, so they raise as soon as any
:math:`\lambda` step reaches :math:`\pm 0.99`, as spreg. spreg's hom classes
fail on SciPy 2.0 (``get_vc_hom`` uses ``scipy.sparse.csr``); these do not.

References
----------
Kelejian, H. H. and Prucha, I. R. (1998). *Journal of Real Estate Finance and
Economics* 17(1), 99-121.

Kelejian, H. H. and Prucha, I. R. (1999). *International Economic Review*
40(2), 509-533.

Arraiz, I., Drukker, D. M., Kelejian, H. H. and Prucha, I. R. (2010).
*Journal of Regional Science* 50(2), 592-614.

Drukker, D. M., Egger, P. and Prucha, I. R. (2013). *Econometric Reviews*
32(5-6), 686-733.

Anselin, L. (1990). Spatial dependence and spatial structural instability in
applied regression analysis. *Journal of Regional Science* 30(2), 185-207.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
from numpy import linalg as la

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64
from ._facade import RegimeResult, SpregFacade
from .error_sp import (
    _dev,
    _fit_gm_endog_error,
    _fit_gm_error,
    _lags,
    _ols,
    _sp_att,
    _times,
    _tsls,
    moments_2eqs,
    moments_kp98,
    optim_moments,
    spatial_filter,
)
from .error_sp_het import (
    _LAM_WARN,
    _RHO_WARN,
    _check_iter,
    _clip,
    _fit_gm_endog_error_het,
    _fit_gm_error_het,
    _get_P_hat,
    _Het,
    _omega_gs2sls,
    _vm_het,
)
from .error_sp_hom import (
    _fit_gm_endog_error_hom,
    _fit_gm_error_hom,
    _Hom,
    _vm_hom,
    _vm_hom_ols,
)
from .operators import as_operator, spreg_matmat
from .twosls_regimes import _assemble, _assemble_vec, _chow, _expand_csr, _make_design
from .twosls_sp import set_endog

__all__ = [
    "GMM_Error_Regimes",
    "GM_Combo_Het_Regimes",
    "GM_Combo_Hom_Regimes",
    "GM_Combo_Regimes",
    "GM_Endog_Error_Het_Regimes",
    "GM_Endog_Error_Hom_Regimes",
    "GM_Endog_Error_Regimes",
    "GM_Error_Het_Regimes",
    "GM_Error_Hom_Regimes",
    "GM_Error_Regimes",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.error_sp_regimes.GM_Error_Regimes, GM_Endog_Error_Regimes, "
    "GM_Combo_Regimes": (
        "torchspreg.error_sp_regimes: pooled KP98 fits from segment Grams of "
        "[Z, H] on the implicit regime design; separate fits per restricted "
        "operator (no w_subset, no multiprocessing)"
    ),
    "spreg.error_sp_het_regimes.GM_Error_Het_Regimes, "
    "GM_Endog_Error_Het_Regimes, GM_Combo_Het_Regimes": (
        "torchspreg.error_sp_regimes: pooled fits on the dense n x K regime "
        "design (spreg's covariance filters X_r), A1 and Psi matrix-free as "
        "GM_*_Het; separate fits per restricted operator"
    ),
    "spreg.error_sp_hom_regimes.GM_Error_Hom_Regimes, "
    "GM_Endog_Error_Hom_Regimes, GM_Combo_Hom_Regimes": (
        "torchspreg.error_sp_regimes: pooled fits on the dense n x K regime "
        "design, A1/A2 traces from the trace kernels as GM_*_Hom (no get_vc_hom, "
        "so no scipy.sparse.csr); separate fits per restricted operator"
    ),
    "spreg.error_sp_regimes.GMM_Error_Regimes (GMM_Error_Regimes)": (
        "torchspreg.error_sp_regimes.GMM_Error_Regimes: the same dispatch over "
        "estimator x model"
    ),
    "spreg.utils.set_endog (GM_Combo_Regimes)": (
        "twosls_sp.set_endog; with regime_lag_sep on the union of the regime "
        "W's, one product for all regimes"
    ),
}

_SLX_WARN = "WX is computed using the complete W, i.e. not trimmed by regimes."
_SEP_ERR = "All coefficients must vary across regimes if regime_err_sep = True."
_LAG_SEP_WARN = "regime_err_sep set to True when regime_lag_sep=True."
_ERR_SEP_WARN = "regime_err_sep set to False when regime_lag_sep=False."
_C2R_WARN = (
    "All coefficients must vary across regimes if regime_err_sep = True, so "
    "setting cols2regi = 'all'."
)
_COLS = ["var_names", "var_type", "regime", "equation"]


# ===========================================================================
# pooled fits on the regime design
# ===========================================================================
def _predict(design, Z, b) -> torch.Tensor:
    return design.predict(Z, b).reshape(-1, 1)


def _rols(design, yt, Z):
    """OLS on the regime design from segment Grams (spreg ``BaseOLS``)."""
    seg = design.segment_gram(Z, yt)
    xtxi = la.inv(design.gram(seg))
    b = xtxi @ design.cross(seg)[:, None]
    return b, xtxi, yt - _predict(design, Z, b)


def _r2sls(design, yt, Z, Hb, hcols):
    """2SLS on the regime design from segment Grams of ``[Z, Hb]`` (``BaseTSLS``).

    ``hcols`` gives the base column (of ``Hb``) and regime of each instrument.
    """
    p, nr = Z.shape[1], design.nr
    seg = design.segment_gram(torch.cat([Z, Hb], 1), yt)
    hc = hcols.copy()
    hc[:, 0] += p
    hth = _assemble(seg.xtx, hc, hc, nr)
    zth = _assemble(seg.xtx, design.cols, hc, nr)
    hty = _assemble_vec(seg.xty, hc, nr)[:, None]
    try:
        hthi = la.inv(hth)
    except la.LinAlgError as exc:
        raise ValueError("H'H singular - no inverse") from exc
    f1 = zth @ hthi
    varb = la.inv(f1 @ zth.T)
    b = (varb @ f1) @ hty
    return b, varb, yt - _predict(design, Z, b)


def _hcols(design, kq: int) -> np.ndarray:
    """Instruments ``[x by design, q by regime]`` over the base ``[Z_x, q]``."""
    px = design.p - design.k_yend
    xcols = design.cols[design.cols[:, 0] < px]
    qcols = [(px + j, r) for r in range(design.nr) for j in range(kq)]
    return np.vstack([xcols, np.array(qcols, np.int64).reshape(-1, 2)])


def _dense(A, cols, design) -> torch.Tensor:
    """The expanded columns ``cols`` of the base ``A`` as a dense ``n x m`` tensor."""
    idx = design._index(A.device)
    j = torch.as_tensor(cols[:, 0], device=A.device)
    r = torch.as_tensor(cols[:, 1], device=A.device)
    keep = (idx[:, None] == r[None, :]) | (r[None, :] < 0)
    return A[:, j] * keep.to(A.dtype)


def _result(op, yt, predy, b, lam, vm, **extra) -> dict:
    u = yt - predy
    return dict(
        betas=np.vstack((b, [[lam]])),
        lam=float(lam),
        u=as_cpu64(u),
        predy=as_cpu64(predy),
        e_filtered=as_cpu64(u - lam * spreg_matmat(op, u)),
        vm=vm,
        **extra,
    )


def _pooled_kp98(op, design, yt, Z, Q=None) -> dict:
    """KP98 with regimes: (2S)LS, GM lambda, (2S)LS on the filtered data."""
    n = op.n
    with torch.no_grad():
        if Q is None:
            _, _, u = _rols(design, yt, Z)
        else:
            hcols = _hcols(design, Q.shape[1])
            Hb = torch.cat([Z[:, : design.p - design.k_yend], Q], 1)
            _, _, u = _r2sls(design, yt, Z, Hb, hcols)
        lam = optim_moments(moments_kp98(op, u))
        ys, Zs = spatial_filter(op, lam, yt), spatial_filter(op, lam, Z)
        if Q is None:
            b, xtxi, us = _rols(design, ys, Zs)
            us = as_cpu64(us)
            sig2 = np.sum(us**2) / n  # spreg's sig2n, a numpy float
            vm = sig2 * xtxi
        else:
            b, varb, us = _r2sls(design, ys, Zs, Hb, hcols)
            us = as_cpu64(us)
            sig2 = np.dot(us.T, us).item() / n
            vm = sig2 * varb
        return _result(op, yt, _predict(design, Z, b), b, lam, vm, sig2=sig2)


def _bound(value, hard_bound, msg, warns) -> None:
    if abs(value) >= 0.99:
        if hard_bound:
            raise ValueError(msg)
        warns.append(msg)


def _pooled_het_error(op, design, yt, Z, it, hard_bound, compat, psi) -> dict:
    """spreg's pooled ``GM_Error_Het_Regimes`` on the dense regime design."""
    max_iter, epsilon, step1c = it
    het = _Het(op, *psi)
    hb = dict(hard_bound=hard_bound)
    with torch.no_grad():
        Xd = design.expand_dense(Z)
        u = _ols(yt, Xd).u
        moments = moments_2eqs(het.a1, op, u)
        lam = optim_moments(moments, **hb)
        if step1c:
            lam = optim_moments(moments, het.vc(het.sigma(u, lam)), **hb)
        iteration, eps = 0, np.inf
        while iteration < max_iter and eps > epsilon:
            Xs = design.expand_dense(spatial_filter(op, lam, Z))
            ols_s = _ols(spatial_filter(op, lam, yt), Xs)
            u = yt - _times(Xd, ols_s.betas)
            vc_i = het.vc(het.sigma(u, lam))
            moments_i = moments_2eqs(het.a1, op, u)
            lam3 = optim_moments(moments_i, vc_i, **hb)
            eps, lam = abs(lam3 - lam), lam3
            iteration += 1
        warns = []
        if not compat:
            _bound(lam, False, _LAM_WARN, warns)
        vc3 = het.vc(het.sigma(u, lam))
        # spreg filters the regime columns here: X_r - lam W X_r
        vm = _vm_het(het, moments_i[0], lam, Xd, u, vc3)
        out = _result(op, yt, _times(Xd, ols_s.betas), ols_s.betas, lam, vm)
    return out | dict(iteration=iteration, warns=warns, psi=vc3, psi_se=het.psi_se)


def _pooled_het_endog(
    op, design, yt, Z, Q, it, inv_method, hard_bound, clip, compat, psi
) -> dict:
    """spreg's pooled ``GM_Endog_Error_Het_Regimes`` on the dense regime design.

    ``compat`` filters with the first-step lambda in every iteration (spreg).
    """
    max_iter, epsilon, step1c = it
    het = _Het(op, *psi)
    hb = dict(hard_bound=hard_bound)
    kx = len(design.name_x)
    with torch.no_grad():
        Zd = design.expand_dense(Z)
        Hb = torch.cat([Z[:, : design.p - design.k_yend], Q], 1)
        H = _dense(Hb, _hcols(design, Q.shape[1]), design)
        tsls = _tsls(yt, Zd[:, :kx], Zd[:, kx:], H)
        _clip(tsls, clip, yt)
        moments = moments_2eqs(het.a1, op, tsls.u)
        lam1 = lam = optim_moments(moments, **hb)
        if step1c:
            zs = spatial_filter(op, lam, Zd)
            vc1, _ = het.vc_tsls(
                tsls.u, lam, tsls.pfora1a2, zs, H, inv_method, filt=False
            )
            lam = optim_moments(moments, vc1, **hb)
        iteration, eps = 0, np.inf
        while iteration < max_iter and eps > epsilon:
            lf = lam1 if compat else lam
            Zs = design.expand_dense(spatial_filter(op, lf, Z))
            tsls_s = _tsls(spatial_filter(op, lf, yt), Zs[:, :kx], Zs[:, kx:], H)
            _clip(tsls_s, clip)
            u = yt - _times(Zd, tsls_s.betas)
            vc2, _ = het.vc_tsls(u, lam, tsls_s.pfora1a2, Zs, H, inv_method)
            moments_i = moments_2eqs(het.a1, op, u)
            lam3 = optim_moments(moments_i, vc2, **hb)
            eps, lam = abs(lam3 - lam), lam3
            iteration += 1
        warns = []
        if not compat:
            _bound(lam, False, _LAM_WARN, warns)
            if clip:
                _bound(float(tsls_s.betas[-1, 0]), hard_bound, _RHO_WARN, warns)
        zs = spatial_filter(op, lam, Zd)
        P = _get_P_hat(H, tsls.hthi, zs)
        vc3, a = het.vc_tsls(u, lam, P, zs, H, inv_method)
        vm = _omega_gs2sls(het, lam, H, u, moments_i[0], vc3, a, P)
        out = _result(op, yt, _times(Zd, tsls_s.betas), tsls_s.betas, lam, vm)
    return out | dict(iteration=iteration, warns=warns, psi=vc3, psi_se=het.psi_se)


def _pooled_hom(op, design, yt, Z, Q, opts, compat) -> dict:
    """spreg's pooled ``GM_(Endog_)Error_Hom_Regimes`` on the dense regime design.

    ``Q`` None is the error model. ``compat`` filters with the first-step
    lambda in every iteration (spreg).
    """
    max_iter, epsilon, _ = opts["it"]
    hom = _Hom(op, opts["A1"])
    hb = dict(hard_bound=opts["hard_bound"])
    kx = len(design.name_x)
    with torch.no_grad():
        Zd = design.expand_dense(Z)
        if Q is None:
            u = _ols(yt, Zd).u
        else:
            Hb = torch.cat([Z[:, : design.p - design.k_yend], Q], 1)
            H = _dense(Hb, _hcols(design, Q.shape[1]), design)
            tsls = _tsls(yt, Zd[:, :kx], Zd[:, kx:], H)
            u = tsls.u
        lam1 = lam = optim_moments(hom.moments(u), **hb)
        iteration, eps = 0, np.inf
        while iteration < max_iter and eps > epsilon:
            lf = lam1 if compat else lam
            Zs = design.expand_dense(spatial_filter(op, lf, Z))
            ys = spatial_filter(op, lf, yt)
            if Q is None:
                b = _ols(ys, Zs).betas
            else:
                b = _tsls(ys, Zs[:, :kx], Zs[:, kx:], H).betas
            u = yt - _times(Zd, b)
            moments = hom.moments(u)
            e = spatial_filter(op, lam, u)
            if Q is None:
                psi = hom.psi(e)
            else:
                psi = hom.psi(e, hom.a1a2(e, Zs, H, tsls.hthi)[0])
            lam2 = optim_moments(moments, psi, **hb)
            eps, lam = abs(lam2 - lam), lam2
            iteration += 1
        # spreg filters the regime columns here: X_r - lam W X_r
        if Q is None:
            vm, sig2 = _vm_hom_ols(hom, Zd, u, lam, moments[0])
        else:
            vm, sig2 = _vm_hom(hom, H, tsls.hthi, Zd, u, lam, moments[0])
        out = _result(op, yt, _times(Zd, b), b, lam, vm, sig2=sig2)
    return out | dict(iteration=iteration, warns=[], psi=psi)


# ===========================================================================
# facade base
# ===========================================================================
class _RegimeModel(RegimeResult):
    """One regime's GM model (an entry of ``multi``); ``vm`` is an attribute."""

    vm = None


_TITLES = {
    # (kind, est): (pooled, pooled with SLX)
    ("error", "kp98"): (
        "GM SPATIALLY WEIGHTED MODEL - REGIMES",
        "GM SPATIALLY WEIGHTED MODEL + SLX (SLX-Error) - REGIMES",
    ),
    ("endog", "kp98"): (
        "GM SPATIALLY WEIGHTED 2SLS - REGIMES",
        "GM SPATIALLY WEIGHTED 2SLS WITH SLX (SLX-Error) - REGIMES",
    ),
    ("combo", "kp98"): (
        "SPATIALLY WEIGHTED 2SLS - GM-COMBO MODEL - REGIMES",
        "SPATIALLY WEIGHTED 2SLS - GM-COMBO WITH SLX (GNSM) - REGIMES",
    ),
    ("error", "het"): (
        "GM SPATIALLY WEIGHTED MODEL (HET) - REGIMES",
        "GM SPATIALLY WEIGHTED MODEL + SLX (Error-HET) - REGIMES",
    ),
    ("endog", "het"): (
        "GM SPATIALLY WEIGHTED 2SLS (HET) - REGIMES",
        "GM SPATIALLY WEIGHTED 2SLS + SLX (Error-HET) - REGIMES",
    ),
    ("combo", "het"): (
        "GM SPATIALLY WEIGHTED 2SLS-COMBO MODEL (HET) - REGIMES",
        "GM SPATIALLY WEIGHTED 2SLS-COMBO + SLX (GNSM-HET) - REGIMES",
    ),
    ("error", "hom"): (
        "GM SPATIALLY WEIGHTED MODEL (HOM) - REGIMES",
        "GM SPATIALLY WEIGHTED MODEL + SLX (Error-HOM) - REGIMES",
    ),
    ("endog", "hom"): (
        "GM SPATIALLY WEIGHTED 2SLS (HOM) - REGIMES",
        "GM SPATIALLY WEIGHTED 2SLS WITH SLX (Error-HOM) - REGIMES",
    ),
    ("combo", "hom"): (
        "GM SPATIALLY WEIGHTED 2SLS-COMBO MODEL (HOM) - REGIMES",
        "GM SPATIALLY WEIGHTED 2SLS-COMBO WITH SLX (GNSM-HOM) - REGIMES",
    ),
}
# per-regime titles: (kind, est) -> {(slx, lag): title}
_SUB_TITLES = {
    ("error", "kp98"): {
        (False, False): "GM SPATIALLY WEIGHTED LEAST SQUARES ESTIMATION - REGIME %s",
        (True, False): "GM SPATIALLY WEIGHTED LEAST SQUARES ESTIMATION - REGIME %s",
    },
    ("endog", "kp98"): {
        (False, True): "SPATIALLY WEIGHTED 2SLS - GM-COMBO MODEL - REGIME %s",
        (False, False): "SPATIALLY WEIGHTED 2SLS (GM) - REGIME %s",
        (True, True): "GM SPATIAL COMBO MODEL + SLX (GNSM) - REGIME %s",
        (True, False): "GM SPATIALLY WEIGHTED 2SLS + SLX (SLX-Error) - REGIME %s",
    },
    ("error", "het"): {
        (False, False): "GM SPATIALLY WEIGHTED LS (HET) - REGIME %s",
        (True, False): "GM SPATIALLY WEIGHTED LS + SLX (Error-HET) - REGIME %s",
    },
    ("endog", "het"): {
        (False, True): "GM SPATIALLY WEIGHTED 2SLS-COMBO MODEL (HET)- REGIME %s",
        (False, False): "GM SPATIALLY WEIGHTED 2SLS (HET) - REGIME %s",
        (True, True): "GM SPATIAL COMBO MODEL + SLX (GNSM-HET) - REGIME %s",
        (True, False): "GM SPATIALLY WEIGHTED 2SLS + SLX (Error-HET) - REGIME %s",
    },
    ("error", "hom"): {  # spreg's titles say 2SLS
        (False, False): "GM SPATIALLY WEIGHTED 2SLS (HOM) - REGIME %s",
        (True, False): "GM SPATIALLY WEIGHTED 2SLS + SLX (Error-HOM) - REGIME %s",
    },
    ("endog", "hom"): {
        (False, True): "GM SPATIALLY WEIGHTED 2SLS-COMBO MODEL (HOM)- REGIME %s",
        (False, False): "GM SPATIALLY WEIGHTED 2SLS (HOM) - REGIME %s",
        (True, True): "GM SPATIAL COMBO MODEL + SLX (GNSM-HOM) - REGIME %s",
        (True, False): "GM SPATIALLY WEIGHTED 2SLS + SLX (Error-HOM) - REGIME %s",
    },
}


class _GMRegimes(SpregFacade):
    """Shared input handling, pooled and separate fits of the GM regimes models."""

    #: spreg's GM classes store ``vm`` as a plain attribute
    vm = None

    # -- inputs ------------------------------------------------------------------
    def _start(self, y, x, yend, q, w, name_y, device, dtype):
        U = C.USER  # noqa: N806
        n = U.check_arrays(y, x) if yend is None else U.check_arrays(y, x, yend, q)
        y, name_y = U.check_y(y, n, name_y)
        if w is None:
            raise ValueError("A weights matrix w must be provided for this model.")
        op = as_operator(w, n=n, device=device, dtype=dtype)
        return n, y, name_y, op

    def _x(self, x, name_x):
        x_constant, name_x, warn = C.USER.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        return x_constant, C.USER.set_name_x(name_x, x_constant, constant=True)

    def _regimes(self, regimes, name_regimes, n, k):
        regimes, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        self.name_regimes = C.USER.set_name_ds(name_regimes)
        self.regimes_set, index = R.regime_index(regimes)
        self.regimes = regimes
        R.check_regimes(self.regimes_set, n, k)
        return index

    def _chow(self, design) -> None:
        if self._compat:
            self.chow = R.Chow(self)
        else:
            K = design.K
            self.chow = _chow(design.cols, design.nr, self.betas[:K], self.vm[:K, :K])

    def _pooled_frame(self, design, names) -> None:
        self.output = pd.DataFrame(names, columns=["var_names"])
        self.output["var_type"] = design.var_types + ["lambda"]
        self.output["regime"] = design.rlist + ["_Global"]
        self.output["equation"] = 0

    def _set_iteration(self, fit, est, opts) -> None:
        max_iter, _, step1c = opts["it"]
        if est == "het":
            self.step1c = step1c
        else:
            self.A1 = opts["A1"]
        self.iteration = fit["iteration"]
        self.iter_stop = C.iter_msg(self.iteration, max_iter)
        for msg in fit["warns"]:
            C.set_warn(self, msg)

    # -- separate fits -------------------------------------------------------------
    def _separate(self, kind, est, op, w, index, data, names, opts) -> None:
        """One model per regime on its restricted ``W`` (spreg's ``*_multi``).

        ``data`` = (y, x_constant, yend, q) NumPy; ``names`` = (name_x, name_yend,
        name_q); ``opts`` holds ``slx_lags``, ``add_lag`` (w_lags, lag_q, base,
        tensors) or None, ``it``, ``inv_method``, ``hard_bound``, ``psi``,
        ``clip``, ``A1``, ``title_slx`` and ``vm``/``latex``.
        """
        het, iterative = est == "het", est != "kp98"
        y, xk, yend, q = data
        name_x, name_yend, name_q = names
        compat, tags = self._compat, self.regimes_set
        ids_all = R._regime_ids(index, len(tags))
        regi_ids = dict(zip(tags, ids_all, strict=True))
        Xc, name_x, warn = R.check_const_regi(xk, name_x, index, tags)
        C.set_warn(self, warn)
        endog = kind != "error"
        self.name_x_r = name_x + (name_yend if endog else [])
        t = R._spreg_transform(w, op, True)
        w_i, wwarn = {}, {}
        for r in tags:
            w_i[r], wwarn[r] = R.w_regime(op, regi_ids[r], r, transform=t)
        add_lag = opts["add_lag"]
        with torch.no_grad():
            yt, Xt = _dev(y, op), _dev(Xc, op)
            if endog:
                Yt = None if yend is None else _dev(yend, op)
                Qt = None if q is None else _dev(q, op)
                if add_lag is not None:
                    op_u = R.w_regimes_union(w, w_i, tags).to(op.device, op.dtype)
                    w_lags, lag_q, base = add_lag
                    base = Xt[:, 1:] if base is None else base
                    Yt, Qt, _ = set_endog(op_u, yt, base, Yt, Qt, w_lags, lag_q)
        lag = add_lag is not None
        titles = _SUB_TITLES[("endog" if endog else "error", est)]
        title = titles[(bool(opts["title_slx"]), lag)]
        results, frames = {}, []
        for r in tags:
            ids = regi_ids[r]
            sel = torch.as_tensor(ids, device=yt.device)
            m = _RegimeModel()
            if not endog:
                fit = self._fit_error_r(w_i[r], yt[sel], Xt[sel], est, opts)
                m._set_fit(fit, w_i[r], x=Xc[ids], y=y[ids], **self._attrs(fit, est))
            else:
                ye, h = Yt[sel], torch.cat([Xt[sel], Qt[sel]], 1)
                fit = self._fit_endog_r(w_i[r], yt[sel], Xt[sel], ye, h, est, opts)
                ye_np = as_cpu64(ye)
                extra = dict(x=Xc[ids], y=y[ids], yend=ye_np)
                extra["z"] = np.hstack((Xc[ids], ye_np))
                if iterative:
                    extra["q"] = as_cpu64(Qt[sel])
                    extra["h"] = np.hstack((Xc[ids], extra["q"]))
                    extra["hth"] = fit.extra["hth"]
                m._set_fit(fit, w_i[r], k=extra["z"].shape[1], **extra)
                for key, val in self._attrs(fit, est).items():
                    setattr(m, key, val)
            if iterative:
                if het:
                    m.step1c = opts["it"][2]
                else:
                    m.A1 = opts["A1"]
                m.iteration = fit.iteration
                m.iter_stop = C.iter_msg(fit.iteration, opts["it"][0])
                for msg in fit.extra.get("warns", ()):
                    C.set_warn(m, msg)
            C.set_warn(m, wwarn[r])
            if lag:
                m.rho = m.betas[-2]
                wy = as_cpu64(ye[:, -1:])
                m.predy_e, m.e_pred, warn = _sp_att(w_i[r], m.y, m.predy, wy, m.rho)
                C.set_warn(m, warn)
            if not (iterative and endog):
                m.w = w_i[r]  # spreg's het/hom endogenous fits keep no w
            m.title = title % r
            m.name_ds = self.name_ds
            m.name_y = f"{r}_{self.name_y}"
            if endog:
                m.name_x = [f"{r}_{i}" for i in name_x]
                m.name_yend = [f"{r}_{i}" for i in name_yend]
                sep = "" if (het and compat) else "_"
                m.name_z = m.name_x + m.name_yend + [f"{r}{sep}lambda"]
                m.name_q = [f"{r}_{i}" for i in name_q]
                m.name_h = m.name_x + m.name_q
            else:
                m.name_x = [f"{r}_{i}" for i in [*name_x, "lambda"]]
            m.name_w = self.name_w
            m.name_regimes = self.name_regimes
            if endog:
                m.other_top = C._spat_pseudo_r2(m) if lag else ""
                types = ["o"] + ["x"] * (len(m.name_x) - 1)
                if lag:
                    types += ["yend"] * (len(m.name_yend) - 1) + ["rho", "lambda"]
                else:
                    types += ["yend"] * len(m.name_yend) + ["lambda"]
                vnames = m.name_z
            else:
                vnames = m.name_x
                types = ["x"] * (len(vnames) - 1) + ["lambda"]
                if iterative:
                    types[0] = "o"
            if iterative:
                m.other_top = getattr(m, "other_top", "") + C._summary_iteration(m)
            frames.append(
                pd.DataFrame(
                    {"var_names": vnames, "var_type": types, "regime": r, "equation": r}
                )
            )
            results[r] = m
        self._stack(results, regi_ids, frames, endog, lag)

    @staticmethod
    def _attrs(fit, est) -> dict:
        out = dict(
            betas=fit.betas,
            u=fit.u,
            predy=fit.predy,
            e_filtered=fit.e_filtered,
            vm=fit.vm,
        )
        if est != "het":
            out["sig2"] = fit.extra["sig2"]
        if est != "kp98" and "xtx" in fit.extra:
            out["xtx"] = fit.extra["xtx"]
        return out

    @staticmethod
    def _fit_error_r(op_r, y, X, est, opts):
        if est == "kp98":
            return _fit_gm_error(op_r, y, X)
        max_iter, epsilon, step1c = opts["it"]
        if est == "hom":
            return _fit_gm_error_hom(
                op_r, y, X, max_iter, epsilon, opts["A1"], opts["hard_bound"]
            )
        return _fit_gm_error_het(
            op_r, y, X, max_iter, epsilon, step1c, opts["hard_bound"], *opts["psi"]
        )

    @staticmethod
    def _fit_endog_r(op_r, y, X, yend, h, est, opts):
        if est == "kp98":
            fit = _fit_gm_endog_error(op_r, y, X, yend, h)
            fit.extra["sig2"] = float(fit.extra["sig2"])
            return fit
        max_iter, epsilon, step1c = opts["it"]
        if est == "hom":
            return _fit_gm_endog_error_hom(
                op_r, y, X, yend, h, max_iter, epsilon, opts["A1"], opts["hard_bound"]
            )
        return _fit_gm_endog_error_het(
            op_r, y, X, yend, h, max_iter, epsilon, step1c, opts["inv_method"],
            opts["hard_bound"], opts["clip"], *opts["psi"],
        )  # fmt: skip

    def _stack(self, results, regi_ids, frames, endog, lag) -> None:
        """Stack the regime models as spreg (block-diagonal ``vm``)."""
        first = next(iter(results.values()))
        kb = first.betas.shape[0]  # coefficients per regime, lambda included
        kv = first.vm.shape[0]  # KP98: lambda has no variance
        self.kryd, self.kf, self.nr = 0, 0, len(results)
        self.kr = kv
        self.vm = np.zeros((self.nr * kv, self.nr * kv))
        self.betas = np.zeros((self.nr * kb, 1))
        arrays = ["u", "predy", "e_filtered"] + (["predy_e", "e_pred"] if lag else [])
        for a in arrays:
            setattr(self, a, np.zeros((self.n, 1)))
        self.name_y, self.name_x = [], []
        if endog:
            self.name_yend, self.name_q, self.name_z, self.name_h = [], [], [], []
        for c, (r, m) in enumerate(results.items()):
            self.vm[c * kv : (c + 1) * kv, c * kv : (c + 1) * kv] = m.vm
            self.betas[c * kb : (c + 1) * kb] = m.betas
            for a in arrays:
                getattr(self, a)[regi_ids[r]] = getattr(m, a)
            self.name_y += m.name_y  # a string: spreg extends by characters
            self.name_x += m.name_x
            if endog:
                self.name_yend += m.name_yend
                self.name_q += m.name_q
                self.name_z += m.name_z
                self.name_h += m.name_h
        empty = pd.DataFrame(columns=_COLS)
        with warnings.catch_warnings():  # spreg concatenates onto an empty frame
            warnings.simplefilter("ignore", FutureWarning)
            self.output = pd.concat([empty, *frames], ignore_index=True)
        self.chow = R.Chow(self)  # no global variables
        self.multi = results
        self.torch_fit = {r: m.torch_fit for r, m in results.items()}
        self.device, self.dtype = first.device, first.dtype

    # -- pooled fits -------------------------------------------------------------
    def _pooled_error(self, est, op, index, y, xk, name_x, c2r, slx_lags, opts):
        design = _make_design(
            index, self.regimes_set, xk.shape[1], self.constant_regi, c2r[1:],
            name_x, 0, None,
        )  # fmt: skip
        with torch.no_grad():
            Z = design.columns(xk, device=op.device, dtype=op.dtype)
            yt = _dev(y, op)
        if est == "het":
            fit = _pooled_het_error(
                op, design, yt, Z, opts["it"], opts["hard_bound"], self._compat,
                opts["psi"],
            )  # fmt: skip
        elif est == "hom":
            fit = _pooled_hom(op, design, yt, Z, None, opts, self._compat)
        else:
            fit = _pooled_kp98(op, design, yt, Z)
        self._set_fit(
            fit, op, y=y, x=design.expand(design.columns(xk)), betas=fit["betas"],
            u=fit["u"], predy=fit["predy"], e_filtered=fit["e_filtered"], vm=fit["vm"],
        )  # fmt: skip
        if est != "kp98":
            self._set_iteration(fit, est, opts)
        if est != "het":
            self.sig2 = fit["sig2"]
        self.kr, self.kf, self.kryd, self.nr = design.kr, design.kf, 0, design.nr
        self.kf += 1
        self.title = _TITLES[("error", est)][slx_lags > 0]
        self.name_x = design.name_x + ["lambda"]
        self._chow(design)
        self._pooled_frame(design, self.name_x)
        if est != "kp98":
            self.other_top = C._summary_iteration(self)
        self._summarize(vm=opts["vm"], latex=opts["latex"])

    def _pooled_endog(self, kind, est, op, index, data, names, c2r, opts):
        """Pooled endogenous or combo model; ``data`` are NumPy arrays."""
        y, xk, yend, q = data
        name_x, name_yend, name_q = names
        tags, nr = self.regimes_set, len(self.regimes_set)
        design = _make_design(
            index, tags, xk.shape[1], self.constant_regi, c2r[1:], name_x,
            yend.shape[1], name_yend,
        )  # fmt: skip
        with torch.no_grad():
            Z = design.columns(xk, yend, device=op.device, dtype=op.dtype)
            Q, yt = _dev(q, op), _dev(y, op)
        if est == "het":
            fit = _pooled_het_endog(
                op, design, yt, Z, Q, opts["it"], opts["inv_method"],
                opts["hard_bound"], opts["clip"], self._compat, opts["psi"],
            )  # fmt: skip
        elif est == "hom":
            fit = _pooled_hom(op, design, yt, Z, Q, opts, self._compat)
        else:
            fit = _pooled_kp98(op, design, yt, Z, Q)
        hcols = _hcols(design, q.shape[1])
        cons = [np.ones((self.n, 1))] if self.constant_regi else []
        A = np.hstack([*cons, xk, yend])
        kx = len(design.name_x)
        attrs = dict(
            y=y,
            x=_expand_csr(A, index, design.cols[:kx], nr),
            yend=_expand_csr(A, index, design.cols[kx:], nr),
            z=_expand_csr(A, index, design.cols, nr),
            k=design.K,
            betas=fit["betas"],
            u=fit["u"],
            predy=fit["predy"],
            e_filtered=fit["e_filtered"],
            vm=fit["vm"],
        )
        if est != "kp98":
            Ah = np.hstack([A[:, : design.p - design.k_yend], q])
            attrs["h"] = _expand_csr(Ah, index, hcols, nr)
        if est != "het":
            attrs["sig2"] = fit["sig2"]
        self._set_fit(fit, op, **attrs)
        if est != "kp98":
            self._set_iteration(fit, est, opts)
        self.kr, self.kf, self.kryd, self.nr = design.kr, design.kf, design.kryd, nr
        self.kf += 1
        self.name_x, self.name_yend = design.name_x, design.name_yend
        self.name_z = self.name_x + self.name_yend + ["lambda"]
        self.name_q = R.set_name_x_regimes(
            name_q, None, [True] * len(name_q), tags, ["x"] * len(name_q)
        )[0]
        self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        self._chow(design)
        self._pooled_frame(design, self.name_z)
        self.title = _TITLES[(kind, est)][opts["title_slx"] > 0]
        top = ""
        if kind == "combo":
            self.rho = self.betas[-2]
            wy = yend[:, -1:]
            self.predy_e, self.e_pred, warn = _sp_att(op, y, self.predy, wy, self.rho)
            C.set_warn(self, warn)
            self.output.iat[-2, self.output.columns.get_loc("var_type")] = "rho"
            top = C._spat_pseudo_r2(self)
        if est != "kp98":
            top += C._summary_iteration(self)
        if top:
            self.other_top = top
        self._summarize(vm=opts["vm"], latex=opts["latex"])


def _opts(**kw) -> dict:
    base = dict(
        add_lag=None, it=(1, 1e-5, False), inv_method="power_exp", hard_bound=False,
        psi=("exact", 64, 0), clip=False, A1="het", title_slx=0, vm=False,
        latex=False,
    )  # fmt: skip
    return base | kw


# ===========================================================================
# error models
# ===========================================================================
class _ErrorRegimes(_GMRegimes):
    def _fit_error(
        self, est, y, x, regimes, w, constant_regi, cols2regi, regime_err_sep,
        slx_lags, slx_vars, names, device, dtype, opts,
    ):  # fmt: skip
        name_y, name_x, name_w, name_ds, name_regimes = names
        n, y, name_y, op = self._start(y, x, None, None, w, name_y, device, dtype)
        x_constant, name_x = self._x(x, name_x)
        x_constant, name_x = self._regimes_slx(
            op, x_constant, name_x, slx_lags, slx_vars
        )
        self.name_x_r = C.USER.set_name_x(name_x, x_constant)
        self.constant_regi, self.cols2regi = constant_regi, cols2regi
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_y = C.USER.set_name_y(name_y)
        self.name_w = C.name_w(name_w, w)
        self.n, self.y = n, y
        index = self._regimes(regimes, name_regimes, n, x_constant.shape[1])
        c2r = R.check_cols2regi(constant_regi, cols2regi, x_constant)
        if est == "het":
            self.step1c = opts["it"][2]
        self.regime_err_sep = regime_err_sep
        if regime_err_sep:
            if set(c2r) != {True}:
                raise ValueError(_SEP_ERR)
            opts["title_slx"] = slx_lags
            self._separate(
                "error", est, op, w, index, (y, x_constant, None, None),
                (name_x, None, None), opts,
            )  # fmt: skip
            self._summarize(vm=opts["vm"], latex=opts["latex"])
        else:
            self._pooled_error(
                est, op, index, y, x_constant, name_x, c2r, slx_lags, opts
            )


_COMMON = """
    constant_regi : {"many", "one"}
        A constant per regime or one global constant.
    cols2regi : "all" or list of bool
        Whether each variable varies by regime."""

_HET = """
    max_iter : int
        Maximum iterations of steps 2a and 2b.
    epsilon : float
        Convergence tolerance on lambda.
    step1c : bool
        Re-estimate the first lambda with the efficient weighting.
    psi, psi_probes, seed
        How :math:`\\Psi` is computed (see :func:`~torchspreg.error_sp_het.psi_het`).
    hard_bound : bool
        Raise as soon as a lambda step reaches :math:`\\pm 0.99`."""

_TAIL = """
    cores : bool
        Ignored: the regimes run in one process.
    vm : bool
        Include the variance-covariance matrix in the summary.
    name_y, name_x, name_w, name_ds, name_regimes : str or list, optional
        Names for the summary.
    latex : bool
        LaTeX summary tables.
    spreg_compat : bool
        Reproduce spreg (module notes).
    device, dtype
        Device and floating dtype of the n-length work."""

_ATTRS = """
    Attributes
    ----------
    betas : numpy.ndarray
        Coefficients by regime, then lambda (separate fits: per regime, each
        with its lambda).
    vm : numpy.ndarray
        Covariance of the betas (KP98: lambda excluded, as spreg).
    u, predy, e_filtered : numpy.ndarray, shape (n, 1)
        Residuals, predictions and filtered residuals.
    chow : Chow
        Chow tests across regimes.
    kr, kf, kryd, nr : int
        spreg's regime counts.
    multi : dict
        Separate fits: one model per regime (with its ``w``). Only when the
        regimes are fitted separately.
    x : scipy.sparse.csr_array
        The regime design. Not set when the regimes are fitted separately.
    summary, output
        spreg's summary and coefficient table.
    torch_fit : dict
        The torch result(s)."""


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_regimes name_w "
        "name_x name_x_r name_y regime_err_sep regimes regimes_set sig2n std_y utu y"
    ),
    sep="k pr2 sig2n_k std_err title z_stat",
    warning="warning",
    chow="output_chow",
)
class GM_Error_Regimes(_ErrorRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""KP98 GM spatial error model with regimes (``spreg.GM_Error_Regimes``).

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Exogenous variables, excluding the constant.
    regimes : list, array or Series, shape (n,)
        Regime of each observation.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights."""
        + _COMMON
        + r"""
    regime_err_sep : bool
        One model per regime (every coefficient must vary).
    regime_lag_sep : bool
        Ignored, as spreg.
    slx_lags : int
        Spatial lags of ``x``, from the full ``W``.
    slx_vars : "all" or list of bool
        Columns of ``x`` to lag."""
        + _TAIL
        + "\n"
        + _ATTRS
        + r"""
    sig2 : float
        Residual variance of the filtered regression. Not set when the
        regimes are fitted separately.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Error_Regimes(gdf[["HOVAL"]], gdf[["INC", "CRIME"]],
    ...                      gdf["NSA"].tolist(), w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.1351
    """
    )

    def __init__(
        self,
        y,
        x,
        regimes,
        w,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        slx_lags=0,
        slx_vars="all",
        cores=False,  # noqa: ARG002
        name_ds=None,
        name_regimes=None,
        latex=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        self._compat = bool(spreg_compat)
        self._fit_error(
            "kp98", y, x, regimes, w, constant_regi, cols2regi, regime_err_sep,
            slx_lags, slx_vars, (name_y, name_x, name_w, name_ds, name_regimes),
            device, dtype, _opts(vm=vm, latex=latex),
        )  # fmt: skip


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_regimes name_w "
        "name_x name_x_r name_y regime_err_sep regimes regimes_set sig2n std_y utu y"
    ),
    sep="k other_top pr2 sig2n_k std_err title z_stat",
    warning="warning",
    chow="output_chow",
)
class GM_Error_Het_Regimes(_ErrorRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""Heteroskedastic GM error model with regimes.

    ``spreg.GM_Error_Het_Regimes``.

    Parameters
    ----------
    y, x, regimes, w
        See :class:`GM_Error_Regimes`."""
        + _HET
        + _COMMON
        + r"""
    regime_err_sep, regime_lag_sep, slx_lags, slx_vars
        See :class:`GM_Error_Regimes`."""
        + _TAIL
        + "\n"
        + _ATTRS
        + r"""
    iteration, iter_stop, step1c
        Iterations, stop reason and the step-1c flag. Not set (except
        ``step1c``) when the regimes are fitted separately.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Error_Het_Regimes(gdf[["HOVAL"]], gdf[["INC", "CRIME"]],
    ...                          gdf["NSA"].tolist(), w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.1447
    """
    )

    def __init__(
        self,
        y,
        x,
        regimes,
        w,
        max_iter=1,
        epsilon=0.00001,
        step1c=False,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        slx_lags=0,
        slx_vars="all",
        cores=False,  # noqa: ARG002
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        psi="exact",
        psi_probes=64,
        seed=0,
    ):
        _check_iter(max_iter, epsilon)
        self._compat = bool(spreg_compat)
        opts = _opts(
            it=(max_iter, epsilon, step1c), hard_bound=hard_bound,
            psi=(psi, psi_probes, seed), vm=vm, latex=latex,
        )  # fmt: skip
        self._fit_error(
            "het", y, x, regimes, w, constant_regi, cols2regi, regime_err_sep,
            slx_lags, slx_vars, (name_y, name_x, name_w, name_ds, name_regimes),
            device, dtype, opts,
        )  # fmt: skip


# ===========================================================================
# endogenous-error and combo models
# ===========================================================================
class _EndogRegimes(_GMRegimes):
    def _fit_endog(
        self, est, y, x, yend, q, regimes, w, constant_regi, cols2regi,
        regime_err_sep, slx_lags, names, device, dtype, opts,
    ):  # fmt: skip
        """spreg's ``GM_Endog_Error(_Het)_Regimes``."""
        U = C.USER  # noqa: N806
        name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes = names
        n, y, name_y, op = self._start(y, x, yend, q, w, name_y, device, dtype)
        yend, q, name_yend, name_q = U.check_endog([yend, q], [name_yend, name_q])
        self.constant_regi, self.cols2regi = constant_regi, cols2regi
        self.name_ds = U.set_name_ds(name_ds)
        x_constant, name_x = self._x(x, name_x)
        if slx_lags > 0:
            with torch.no_grad():
                lag = torch.cat(_lags(op, _dev(x_constant, op), slx_lags), 1)
            x_constant = np.hstack((x_constant, as_cpu64(lag)))
            name_x = name_x + U.set_name_spatial_lags(name_x, slx_lags)
        index = self._regimes(regimes, name_regimes, n, x_constant.shape[1])
        self.name_w = C.name_w(name_w, w)
        self.n, self.y = n, y
        if est == "het":
            self.step1c = opts["it"][2]
        name_yend = U.set_name_yend(name_yend, yend)
        self.name_y = U.set_name_y(name_y)
        name_q = U.set_name_q(name_q, q)
        self.name_x_r = U.set_name_x(name_x, x_constant) + name_yend
        c2r = R.check_cols2regi(constant_regi, cols2regi, x_constant, yend=yend)
        opts["title_slx"] = slx_lags
        self._dispatch(
            "endog", est, op, w, index, regime_err_sep, c2r,
            (y, x_constant, yend, q), (name_x, name_yend, name_q), opts,
        )  # fmt: skip

    def _dispatch(self, kind, est, op, w, index, err_sep, c2r, data, names, opts):
        self.regime_err_sep = err_sep
        if err_sep:
            if set(c2r) != {True}:
                raise ValueError(_SEP_ERR)
            self._separate(kind, est, op, w, index, data, names, opts)
            self._summarize(vm=opts["vm"], latex=opts["latex"])
        else:
            self._pooled_endog(kind, est, op, index, data, names, c2r, opts)

    def _fit_combo(
        self, est, y, x, regimes, yend, q, w, slx_lags, w_lags, lag_q,
        constant_regi, cols2regi, regime_err_sep, regime_lag_sep, names, device,
        dtype, opts,
    ):  # fmt: skip
        """spreg's ``GM_Combo(_Het)_Regimes``."""
        U = C.USER  # noqa: N806
        compat = self._compat
        name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes = names
        if regime_lag_sep and not regime_err_sep:
            C.set_warn(self, _LAG_SEP_WARN)
            regime_err_sep = True
        if regime_err_sep and not regime_lag_sep:
            C.set_warn(self, _ERR_SEP_WARN)
            regime_err_sep = False
        n, y, name_y, op = self._start(y, x, None, None, w, name_y, device, dtype)
        yend, q, name_yend, name_q = U.check_endog([yend, q], [name_yend, name_q])
        x_constant, name_x = self._x(x, name_x)
        self.name_y = U.set_name_y(name_y)
        name_yend = U.set_name_yend(name_yend, yend)
        name_q = U.set_name_q(name_q, q)
        regimes_c, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        if regime_err_sep:
            # spreg iterates over the string "all" too, so it always warns
            spurious = isinstance(cols2regi, str)
            if (spurious and compat) or (
                not spurious and any(c is not True for c in cols2regi)
            ):
                C.set_warn(self, _C2R_WARN)
            cols2regi = "all"
        with torch.no_grad():
            yt, xt = _dev(y, op), _dev(x_constant, op)
            Yt = None if yend is None else _dev(yend, op)
            Qt = None if q is None else _dev(q, op)
        add_lag = None
        if slx_lags > 0:
            name_slx = U.set_name_spatial_lags(name_x, slx_lags)
            name_q.extend(
                U.set_name_q_sp(
                    name_slx[-len(name_x) :], w_lags, name_q, lag_q, force_all=True
                )
            )
            name_x = name_x + name_slx
            with torch.no_grad():
                if regime_lag_sep and not compat:  # W y from the regime W's
                    lags = _lags(op, xt, slx_lags)
                    wx = torch.cat(lags, 1)
                    add_lag = (w_lags, lag_q, lags[-1])
                    yend2, q2 = Yt, Qt
                else:
                    yend2, q2, wx = set_endog(
                        op, yt, xt, Yt, Qt, w_lags, lag_q, slx_lags,
                        spreg_compat=compat,
                    )  # fmt: skip
            x_constant = np.hstack((x_constant, as_cpu64(wx)))
            ye = (
                np.empty((1, (0 if yend is None else yend.shape[1]) + 1))
                if add_lag is not None
                else as_cpu64(yend2)
            )
            c2r = R.check_cols2regi(
                constant_regi, cols2regi, x_constant[:, :-1], yend=ye, add_cons=False
            )
        else:
            name_q.extend(
                U.set_name_q_sp(name_x, w_lags, name_q, lag_q, force_all=True)
            )
            yend2, q2 = Yt, Qt
            c2r = R.check_cols2regi(
                constant_regi, cols2regi, x_constant, yend=yend, add_cons=False
            )
        self.regime_err_sep, self.regime_lag_sep = regime_err_sep, regime_lag_sep
        if regime_lag_sep:
            if slx_lags == 0:
                add_lag = (w_lags, lag_q, None)
            elif add_lag is None:
                c2r += [True]
        else:
            c2r += [False]
            if slx_lags == 0:
                with torch.no_grad():
                    yend2, q2, _ = set_endog(op, yt, xt, Yt, Qt, w_lags, lag_q)
        name_yend.append(U.set_name_yend_sp(self.name_y))
        # spreg's GM_Endog_Error_Regimes(summ=False) from here
        self.constant_regi, self.cols2regi = constant_regi, c2r
        self.name_ds = U.set_name_ds(name_ds)
        index = self._regimes(regimes_c, name_regimes, n, x_constant.shape[1])
        self.name_w = C.name_w(name_w, w)
        self.n, self.y = n, y
        if est == "het":
            self.step1c = opts["it"][2]
        yend_np = None if yend2 is None else as_cpu64(yend2)
        q_np = None if q2 is None else as_cpu64(q2)
        self.name_x_r = U.set_name_x(name_x, x_constant) + name_yend
        ye = yend_np if add_lag is None else np.empty((1, len(name_yend) - 1))
        c2r_full = R.check_cols2regi(constant_regi, c2r, x_constant, yend=ye)
        opts["clip"] = True if regime_err_sep else not compat
        opts["title_slx"] = slx_lags if (regime_err_sep and not compat) else 0
        if add_lag is not None:
            c2r += [True]  # spreg's multi adds W y
            c2r_full = c2r_full + [True]
            opts["add_lag"] = add_lag
        if not regime_err_sep:
            opts["title_slx"] = slx_lags
        self._dispatch(
            "combo", est, op, w, index, regime_err_sep, c2r_full,
            (y, x_constant, yend_np, q_np), (name_x, name_yend, name_q), opts,
        )  # fmt: skip


_ENDOG = """
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Exogenous variables, excluding the constant.
    yend : array, shape (n, p)
        Endogenous variables.
    q : array, shape (n, m)
        External instruments (by regime).
    regimes : list, array or Series, shape (n,)
        Regime of each observation.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights."""

_ENDOG_TAIL = """
    regime_err_sep : bool
        One model per regime (every coefficient must vary).
    regime_lag_sep : bool
        Ignored, as spreg.
    slx_lags : int
        Spatial lags of every column of ``x``, from the full ``W``.""" + _TAIL.replace(
    "name_w,", "name_yend, name_q, name_w,"
)

_COMBO_TAIL = """
    w_lags : int
        Orders of spatial lags of ``x`` in the instruments of :math:`W y`.
    lag_q : bool
        Also lag ``q``.
    slx_lags : int
        Spatial lags of every column of ``x`` (general nesting model).
    regime_err_sep : bool
        Reset to False without ``regime_lag_sep``.
    regime_lag_sep : bool
        One model per regime with its own :math:`\\rho` and :math:`\\lambda`
        (forces ``regime_err_sep`` and ``cols2regi="all"``).""" + _TAIL.replace(
    "name_w,", "name_yend, name_q, name_w,"
)

_COMBO_ATTRS = """
    rho : numpy.ndarray, shape (1,)
        Global :math:`\\rho` (per regime in ``multi``). Not set when the
        regimes are fitted separately.
    predy_e, e_pred : numpy.ndarray, shape (n, 1)
        Reduced-form predictions and their errors. Not set for some
        combinations of options, as in spreg.
    pr2_e : float
        Spatial pseudo R-squared. Not set when the regimes are fitted
        separately or when :math:`|\\rho| \\ge 1`."""


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_h name_q "
        "name_regimes name_w name_x name_x_r name_y name_yend name_z regime_err_sep "
        "regimes regimes_set sig2n std_y utu y"
    ),
    sep="k pr2 sig2 sig2n_k std_err title yend z z_stat",
    chow="output_chow",
)
class GM_Endog_Error_Regimes(_EndogRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""KP98 GM spatial error model with endogenous variables and regimes.

    ``spreg.GM_Endog_Error_Regimes``.

    Parameters
    ----------"""
        + _ENDOG
        + _COMMON
        + _ENDOG_TAIL
        + "\n"
        + _ATTRS
        + r"""

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Endog_Error_Regimes(gdf[["HOVAL"]], gdf[["INC"]], gdf[["CRIME"]],
    ...                            gdf[["DISCBD"]], gdf["NSA"].tolist(), w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.179
    """
    )

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        regimes,
        w,
        cores=False,  # noqa: ARG002
        vm=False,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        slx_lags=0,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        self._compat = bool(spreg_compat)
        names = (name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes)
        self._fit_endog(
            "kp98", y, x, yend, q, regimes, w, constant_regi, cols2regi,
            regime_err_sep, slx_lags, names, device, dtype, _opts(vm=vm, latex=latex),
        )  # fmt: skip


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_h name_q "
        "name_regimes name_w name_x name_x_r name_y name_yend name_z regime_err_sep "
        "regimes regimes_set sig2n std_y utu y"
    ),
    sep="k other_top pr2 sig2n_k std_err title yend z z_stat",
    chow="output_chow",
)
class GM_Endog_Error_Het_Regimes(_EndogRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""Heteroskedastic GS2SLS error model with endogenous variables and regimes.

    ``spreg.GM_Endog_Error_Het_Regimes``.

    Parameters
    ----------"""
        + _ENDOG
        + _HET
        + r"""
    inv_method : str
        How :math:`(I - \lambda W')^{-1} a` is applied in step 1c (see
        :class:`~torchspreg.GM_Endog_Error_Het`)."""
        + _COMMON
        + _ENDOG_TAIL
        + "\n"
        + _ATTRS
        + r"""
    h : scipy.sparse.csr_array
        Instruments. Not set when the regimes are fitted separately.
    iteration, iter_stop, step1c
        Iterations, stop reason and the step-1c flag. Not set (except
        ``step1c``) when the regimes are fitted separately.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Endog_Error_Het_Regimes(gdf[["HOVAL"]], gdf[["INC"]], gdf[["CRIME"]],
    ...                                gdf[["DISCBD"]], gdf["NSA"].tolist(), w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.1813
    """
    )

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        regimes,
        w,
        max_iter=1,
        epsilon=0.00001,
        step1c=False,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        slx_lags=0,
        inv_method="power_exp",
        cores=False,  # noqa: ARG002
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        psi="exact",
        psi_probes=64,
        seed=0,
    ):
        _check_iter(max_iter, epsilon)
        self._compat = bool(spreg_compat)
        names = (name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes)
        opts = _opts(
            it=(max_iter, epsilon, step1c), inv_method=inv_method,
            hard_bound=hard_bound, psi=(psi, psi_probes, seed),
            clip=self._compat and regime_err_sep, vm=vm, latex=latex,
        )  # fmt: skip
        self._fit_endog(
            "het", y, x, yend, q, regimes, w, constant_regi, cols2regi,
            regime_err_sep, slx_lags, names, device, dtype, opts,
        )  # fmt: skip


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_h name_q "
        "name_regimes name_w name_x name_x_r name_y name_yend name_z regime_err_sep "
        "regime_lag_sep regimes regimes_set sig2n std_y utu y"
    ),
    sep="k other_top pr2 sig2 sig2n_k std_err title yend z z_stat",
    warning="warning",
    chow="output_chow",
)
class GM_Combo_Regimes(_EndogRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""KP98 GM SARAR (combo) model with regimes (``spreg.GM_Combo_Regimes``).

    Parameters
    ----------
    y : array, shape (n, 1)
        Dependent variable.
    x : array, shape (n, k)
        Exogenous variables, excluding the constant.
    regimes : list, array or Series, shape (n,)
        Regime of each observation.
    yend, q : array, optional
        Other endogenous variables and their external instruments.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights."""
        + _COMMON
        + _COMBO_TAIL
        + "\n"
        + _ATTRS
        + _COMBO_ATTRS
        + r"""

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Combo_Regimes(gdf[["HOVAL"]], gdf[["INC"]], gdf["NSA"].tolist(),
    ...                      gdf[["CRIME"]], gdf[["DISCBD"]], w=w)
    >>> round(float(m.rho[0]), 4)
    -0.0485
    """
    )

    def __init__(
        self,
        y,
        x,
        regimes,
        yend=None,
        q=None,
        w=None,
        slx_lags=0,
        w_lags=1,
        lag_q=True,
        cores=False,  # noqa: ARG002
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        self._compat = bool(spreg_compat)
        names = (name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes)
        self._fit_combo(
            "kp98", y, x, regimes, yend, q, w, slx_lags, w_lags, lag_q,
            constant_regi, cols2regi, regime_err_sep, regime_lag_sep, names,
            device, dtype, _opts(vm=vm, latex=latex),
        )  # fmt: skip


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_h name_q "
        "name_regimes name_w name_x name_x_r name_y name_yend name_z regime_err_sep "
        "regime_lag_sep regimes regimes_set sig2n std_y utu y"
    ),
    sep="h k other_top pr2 sig2n_k std_err title yend z z_stat",
    warning="warning",
    chow="output_chow",
)
class GM_Combo_Het_Regimes(_EndogRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""Heteroskedastic GS2SLS combo model with regimes.

    ``spreg.GM_Combo_Het_Regimes``.

    Parameters
    ----------
    y, x, regimes, yend, q, w
        See :class:`GM_Combo_Regimes`."""
        + _HET
        + r"""
    inv_method : str
        See :class:`GM_Endog_Error_Het_Regimes`."""
        + _COMMON
        + _COMBO_TAIL
        + "\n"
        + _ATTRS
        + _COMBO_ATTRS
        + r"""
    iteration, iter_stop, step1c
        Iterations, stop reason and the step-1c flag. Not set (except
        ``step1c``) when the regimes are fitted separately.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Combo_Het_Regimes(gdf[["HOVAL"]], gdf[["INC"]], gdf["NSA"].tolist(),
    ...                          gdf[["CRIME"]], gdf[["DISCBD"]], w=w)
    >>> m.iteration
    1
    """
    )

    def __init__(
        self,
        y,
        x,
        regimes,
        yend=None,
        q=None,
        w=None,
        slx_lags=0,
        w_lags=1,
        lag_q=True,
        max_iter=1,
        epsilon=0.00001,
        step1c=False,
        cores=False,  # noqa: ARG002
        inv_method="power_exp",
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
        psi="exact",
        psi_probes=64,
        seed=0,
    ):
        _check_iter(max_iter, epsilon)
        self._compat = bool(spreg_compat)
        names = (name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes)
        opts = _opts(
            it=(max_iter, epsilon, step1c), inv_method=inv_method,
            hard_bound=hard_bound, psi=(psi, psi_probes, seed), vm=vm, latex=latex,
        )  # fmt: skip
        self._fit_combo(
            "het", y, x, regimes, yend, q, w, slx_lags, w_lags, lag_q,
            constant_regi, cols2regi, regime_err_sep, regime_lag_sep, names,
            device, dtype, opts,
        )  # fmt: skip


# ===========================================================================
# homoskedastic variants (spreg error_sp_hom_regimes)
# ===========================================================================
_HOM = """
    max_iter : int
        Maximum iterations of steps 2a and 2b.
    epsilon : float
        Convergence tolerance on lambda.
    A1 : {"het", "hom", "hom_sc"}
        The first moment matrix (see :class:`~torchspreg.GM_Error_Hom`).
    hard_bound : bool
        Raise as soon as a lambda step reaches :math:`\\pm 0.99`."""

_HOM_ATTRS = """
    sig2 : float
        Variance of the filtered residuals. Not set when the regimes are
        fitted separately.
    iteration, iter_stop, A1
        Iterations, stop reason and the ``A1`` option. Not set when the
        regimes are fitted separately."""

#: hom ``vm`` includes lambda
_ATTRS_HOM = _ATTRS.replace(" (KP98: lambda excluded, as spreg)", ", lambda included")


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_regimes name_w "
        "name_x name_x_r name_y regime_err_sep regimes regimes_set sig2n std_y utu y"
    ),
    sep="k other_top pr2 sig2n_k std_err title z_stat",
    warning="warning",
    chow="output_chow",
)
class GM_Error_Hom_Regimes(_ErrorRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""Homoskedastic GM error model with regimes.

    ``spreg.GM_Error_Hom_Regimes`` (Drukker et al. 2013).

    Parameters
    ----------
    y, x, regimes, w
        See :class:`GM_Error_Regimes`."""
        + _HOM
        + _COMMON
        + r"""
    regime_err_sep, regime_lag_sep, slx_lags, slx_vars
        See :class:`GM_Error_Regimes`."""
        + _TAIL
        + "\n"
        + _ATTRS_HOM
        + _HOM_ATTRS
        + r"""

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Error_Hom_Regimes(gdf[["HOVAL"]], gdf[["INC", "CRIME"]],
    ...                          gdf["NSA"].tolist(), w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.1439
    """
    )

    def __init__(
        self,
        y,
        x,
        regimes,
        w,
        max_iter=1,
        epsilon=0.00001,
        A1="het",
        cores=False,  # noqa: ARG002
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        slx_lags=0,
        slx_vars="all",
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        _check_iter(max_iter, epsilon)
        self._compat = bool(spreg_compat)
        opts = _opts(
            it=(max_iter, epsilon, False), A1=A1, hard_bound=hard_bound, vm=vm,
            latex=latex,
        )  # fmt: skip
        self._fit_error(
            "hom", y, x, regimes, w, constant_regi, cols2regi, regime_err_sep,
            slx_lags, slx_vars, (name_y, name_x, name_w, name_ds, name_regimes),
            device, dtype, opts,
        )  # fmt: skip


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_h name_q "
        "name_regimes name_w name_x name_x_r name_y name_yend name_z regime_err_sep "
        "regimes regimes_set sig2n std_y utu y"
    ),
    sep="k other_top pr2 sig2n_k std_err title yend z z_stat",
    chow="output_chow",
)
class GM_Endog_Error_Hom_Regimes(_EndogRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""Homoskedastic GS2SLS error model with endogenous variables and regimes.

    ``spreg.GM_Endog_Error_Hom_Regimes``.

    Parameters
    ----------"""
        + _ENDOG
        + _HOM
        + _COMMON
        + _ENDOG_TAIL
        + "\n"
        + _ATTRS_HOM
        + r"""
    h : scipy.sparse.csr_array
        Instruments. Not set when the regimes are fitted separately."""
        + _HOM_ATTRS
        + r"""

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Endog_Error_Hom_Regimes(gdf[["HOVAL"]], gdf[["INC"]], gdf[["CRIME"]],
    ...                                gdf[["DISCBD"]], gdf["NSA"].tolist(), w)
    >>> round(float(m.betas[-1, 0]), 4)
    0.1824
    """
    )

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        regimes,
        w,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,  # noqa: ARG002 (ignored, as spreg)
        slx_lags=0,
        max_iter=1,
        epsilon=0.00001,
        A1="het",
        cores=False,  # noqa: ARG002
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        _check_iter(max_iter, epsilon)
        self._compat = bool(spreg_compat)
        names = (name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes)
        opts = _opts(
            it=(max_iter, epsilon, False), A1=A1, hard_bound=hard_bound, vm=vm,
            latex=latex,
        )  # fmt: skip
        self._fit_endog(
            "hom", y, x, yend, q, regimes, w, constant_regi, cols2regi,
            regime_err_sep, slx_lags, names, device, dtype, opts,
        )  # fmt: skip


@attributes(
    (
        "cols2regi constant_regi device dtype mean_y n name_ds name_h name_q "
        "name_regimes name_w name_x name_x_r name_y name_yend name_z regime_err_sep "
        "regime_lag_sep regimes regimes_set sig2n std_y utu y"
    ),
    sep="h k other_top pr2 sig2n_k std_err title yend z z_stat",
    warning="warning",
    chow="output_chow",
)
class GM_Combo_Hom_Regimes(_EndogRegimes):  # noqa: N801 (spreg's name)
    __doc__ = (
        r"""Homoskedastic GS2SLS combo model with regimes.

    ``spreg.GM_Combo_Hom_Regimes``. :math:`\rho` is not clipped (as
    :class:`~torchspreg.GM_Combo_Hom`).

    Parameters
    ----------
    y, x, regimes, yend, q, w
        See :class:`GM_Combo_Regimes`."""
        + _HOM
        + _COMMON
        + _COMBO_TAIL
        + "\n"
        + _ATTRS_HOM
        + _COMBO_ATTRS
        + _HOM_ATTRS
        + r"""

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GM_Combo_Hom_Regimes(gdf[["HOVAL"]], gdf[["INC"]], gdf["NSA"].tolist(),
    ...                          gdf[["CRIME"]], gdf[["DISCBD"]], w=w)
    >>> round(float(m.rho[0]), 4)
    -0.0697
    """
    )

    def __init__(
        self,
        y,
        x,
        regimes,
        yend=None,
        q=None,
        w=None,
        slx_lags=0,
        w_lags=1,
        lag_q=True,
        cores=False,  # noqa: ARG002
        max_iter=1,
        epsilon=0.00001,
        A1="het",
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,
        vm=False,
        name_y=None,
        name_x=None,
        name_yend=None,
        name_q=None,
        name_w=None,
        name_ds=None,
        name_regimes=None,
        latex=False,
        hard_bound=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        _check_iter(max_iter, epsilon)
        self._compat = bool(spreg_compat)
        names = (name_y, name_x, name_yend, name_q, name_w, name_ds, name_regimes)
        opts = _opts(
            it=(max_iter, epsilon, False), A1=A1, hard_bound=hard_bound, vm=vm,
            latex=latex,
        )  # fmt: skip
        self._fit_combo(
            "hom", y, x, regimes, yend, q, w, slx_lags, w_lags, lag_q,
            constant_regi, cols2regi, regime_err_sep, regime_lag_sep, names,
            device, dtype, opts,
        )  # fmt: skip


# ===========================================================================
# GMM_Error_Regimes
# ===========================================================================
_GMM_WARN = (
    "Combination of arguments passed to GMM_Error_Regimes not allowed. Using "
    "default arguments instead."
)
_ESTIMATORS = {
    # estimator: (error, endogenous, combo)
    "het": (GM_Error_Het_Regimes, GM_Endog_Error_Het_Regimes, GM_Combo_Het_Regimes),
    "hom": (GM_Error_Hom_Regimes, GM_Endog_Error_Hom_Regimes, GM_Combo_Hom_Regimes),
    "kp98": (GM_Error_Regimes, GM_Endog_Error_Regimes, GM_Combo_Regimes),
}


@attributes(
    (
        "betas chow cols2regi constant_regi device dtype e_filtered kf kr kryd mean_y "
        "n name_ds name_regimes name_w name_x name_x_r name_y nr output predy "
        "regime_err_sep regimes regimes_set sig2n std_y summary torch_fit u utu vm y"
    ),
    dispatch=(
        "A1 h iter_stop iteration name_h name_q name_yend name_z other_top sig2 step1c "
        "yend z"
    ),
    add_wy="e_pred pr2_e predy_e regime_lag_sep rho",
    sep="k pr2 sig2n_k std_err title x z_stat",
    multi="multi",
    warning="warning",
    chow="output_chow",
)
class GMM_Error_Regimes(  # noqa: N801 (spreg's name)
    GM_Error_Regimes,
    GM_Combo_Regimes,
    GM_Endog_Error_Regimes,
    GM_Error_Het_Regimes,
    GM_Combo_Het_Regimes,
    GM_Endog_Error_Het_Regimes,
    GM_Error_Hom_Regimes,
    GM_Combo_Hom_Regimes,
    GM_Endog_Error_Hom_Regimes,
):
    """GM error models with regimes through one entry point.

    ``spreg.GMM_Error_Regimes``: dispatches on ``estimator`` and on the model
    (``add_wy`` for the combo model, else ``yend`` for the endogenous model).
    An unknown estimator falls back to :class:`GM_Error_Het_Regimes` with a
    warning and without ``**kwargs`` (``device`` and ``dtype`` are kept), as
    spreg.

    Parameters
    ----------
    y, x, regimes, w
        See :class:`GM_Error_Regimes`.
    yend, q : array, optional
        Endogenous variables and their external instruments.
    estimator : {"het", "hom", "kp98"}
        Heteroskedastic, homoskedastic or KP98 GM steps.
    constant_regi, cols2regi, regime_err_sep, slx_lags, vm, latex
        As in the dispatched class.
    regime_lag_sep : bool
        Combo models only.
    add_wy : bool
        Add :math:`W y` (combo model).
    name_y, name_x, name_w, name_regimes, name_yend, name_q, name_ds : optional
        Names for the summary.
    **kwargs
        Passed to the dispatched class (``max_iter``, ``A1``, ``step1c``,
        ``w_lags``, ``spreg_compat``, ``device``, ...).

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> m = GMM_Error_Regimes(gdf[["HOVAL"]], gdf[["INC", "CRIME"]],
    ...                       gdf["NSA"].tolist(), w, estimator="hom")
    >>> m.title
    'GM SPATIALLY WEIGHTED MODEL (HOM) - REGIMES'
    """

    def __init__(
        self,
        y,
        x,
        regimes,
        w,
        yend=None,
        q=None,
        estimator="het",
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        regime_lag_sep=False,
        add_wy=False,
        slx_lags=0,
        vm=False,
        name_y=None,
        name_x=None,
        name_w=None,
        name_regimes=None,
        name_yend=None,
        name_q=None,
        name_ds=None,
        latex=False,
        **kwargs,
    ):
        common = dict(
            y=y, x=x, regimes=regimes, w=w, slx_lags=slx_lags, vm=vm,
            name_y=name_y, name_x=name_x, constant_regi=constant_regi,
            cols2regi=cols2regi, regime_err_sep=regime_err_sep, name_w=name_w,
            name_regimes=name_regimes, name_ds=name_ds, latex=latex,
        )  # fmt: skip
        if estimator not in _ESTIMATORS:
            C.set_warn(self, _GMM_WARN)
            keep = {k: kwargs[k] for k in ("device", "dtype") if k in kwargs}
            GM_Error_Het_Regimes.__init__(self, **common, **keep)
            return
        error, endog, combo = _ESTIMATORS[estimator]
        endog_kw = dict(yend=yend, q=q, name_yend=name_yend, name_q=name_q)
        if add_wy:
            combo.__init__(
                self, **common, **endog_kw, regime_lag_sep=regime_lag_sep, **kwargs
            )
        elif yend is not None:
            endog.__init__(self, **common, **endog_kw, **kwargs)
        else:
            error.__init__(self, **common, **kwargs)
