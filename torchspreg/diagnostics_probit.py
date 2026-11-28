r"""Non-spatial diagnostics of the probit model (``spreg.diagnostics_probit``).

Each function takes a fitted probit (:class:`torchspreg.probit.Probit`, its
``spreg`` counterpart, or any object with the attributes listed) and returns
spreg's values with spreg's types. The ``n``-length inputs (``y``,
``predybin``, ``phiy``) may be NumPy arrays or torch tensors on any device
(brought to the CPU for the counts and means); the rest is ``k x k`` algebra
in float64.

======================  ==================================================
function                result
======================  ==================================================
:func:`pred_table`      prediction table (confusion matrix margins/cells)
:func:`probit_fit`      TPR, TNR, balanced accuracy and percent correct
:func:`probit_lrtest`   LR test that all slopes are zero
:func:`mcfad_rho`       McFadden's rho
:func:`probit_ape`      marginal effects with a delta-method variance
:func:`sp_tests`        Pinkse, Kelejian-Prucha and Pinkse-Slade tests
:func:`moran_KP`        Kelejian-Prucha Moran test with known variances
======================  ==================================================

p-values come from :func:`scipy.stats.chi2.sf` and
:func:`scipy.stats.norm.sf` directly (spreg's ``probit_lrtest`` calls the
``scipy.stats.chisqprob`` that spreg patches back into SciPy when
``spreg.sur_error`` is imported).

The spatial tests need one product of ``W`` with three residual columns and
four exact traces from the :class:`~torchspreg.WeightsOperator`; nothing
``n x n`` is formed (spreg forms ``W W``, ``W W'`` and an ``n x n``
diagonal).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from ._config import as_cpu64, to_cpu64, to_device
from .operators import SparseWeights, WeightsOperator, _to_csr, spreg_matmat

__all__ = [
    "SCALEM",
    "pred_table",
    "probit_fit",
    "probit_lrtest",
    "mcfad_rho",
    "probit_ape",
    "sp_tests",
    "moran_KP",
]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.diagnostics_probit (pred_table, probit_fit, probit_lrtest, "
    "mcfad_rho, probit_ape)": (
        "torchspreg.diagnostics_probit: the same values and types; inputs may "
        "be tensors, chi2.sf without spreg's scipy.stats.chisqprob patch, and "
        "an LR df option"
    ),
}

#: scales of the marginal effects
SCALEM = ("phimean", "xmean")


def _np(a) -> np.ndarray:
    """A NumPy view of an array; tensors come to the CPU in float64."""
    return as_cpu64(a) if isinstance(a, torch.Tensor) else np.asarray(a)


def pred_table(reg) -> dict:
    """Prediction table of a discrete choice model.

    Parameters
    ----------
    reg : fitted probit
        With ``y`` (binary), ``predybin`` (0/1 predictions) and ``n``.

    Returns
    -------
    dict
        ``actpos``, ``actneg`` (observed 1s and 0s, int), ``predpos``,
        ``predneg`` (predicted 1s and 0s), ``truepos``, ``falsepos``,
        ``trueneg``, ``falseneg`` (cells, ``numpy.int64``), as spreg.
    """
    y, pred = _np(reg.y), _np(reg.predybin)
    act1, act0 = y == 1, y == 0
    pred1, pred0 = pred == 1, pred == 0
    pos = y.sum()
    ppos = np.int64(pred1.sum())
    return {
        "actpos": int(pos),
        "actneg": int(reg.n - pos),
        "predpos": ppos,
        "predneg": reg.n - ppos,
        "truepos": np.int64((pred1 & act1).sum()),
        "trueneg": np.int64((pred0 & act0).sum()),
        "falsepos": np.int64((pred1 & act0).sum()),
        "falseneg": np.int64((pred0 & act1).sum()),
    }


def probit_fit(reg) -> dict:
    """Measures of fit from the prediction table.

    Parameters
    ----------
    reg : fitted probit
        With ``predtable`` (:func:`pred_table`) and ``n``.

    Returns
    -------
    dict
        ``TPR`` (true positive rate, sensitivity), ``TNR`` (true negative
        rate, specificity), ``BA`` (balanced accuracy, their mean) and
        ``PREDPC`` (percent correctly predicted), all in percent.
    """
    t = reg.predtable
    fit = {
        "TPR": np.float64(100.0 * t["truepos"] / t["actpos"]),
        "TNR": np.float64(100.0 * t["trueneg"] / t["actneg"]),
    }
    fit["BA"] = (fit["TPR"] + fit["TNR"]) / 2.0
    fit["PREDPC"] = np.float64(100.0 * (t["truepos"] + t["trueneg"]) / reg.n)
    return fit


def probit_lrtest(regprob, df=None) -> dict:
    r"""Likelihood-ratio test that all slopes are zero.

    The null model has only a constant, with log likelihood
    :math:`L_0 = n\{P\log P + (1 - P)\log(1 - P)\}` for the sample share
    :math:`P` of ones, and :math:`LR = 2(\ell - L_0)`.

    Parameters
    ----------
    regprob : fitted probit
        With ``y``, ``n``, ``k`` and ``logl``.
    df : int, optional
        Degrees of freedom of the chi-squared reference. spreg uses ``k``,
        counting the constant, although the null imposes ``k - 1``
        restrictions; None keeps spreg's ``k`` (for parity), and
        ``regprob.k - 1`` gives the textbook test.

    Returns
    -------
    dict
        ``L0``, ``likr`` (the statistic), ``df`` and ``p-value``.
    """
    P = np.mean(_np(regprob.y))
    L0 = regprob.n * (P * np.log(P) + (1 - P) * np.log(1 - P))
    LR = -2.0 * (L0 - regprob.logl)
    df = regprob.k if df is None else int(df)
    return {"L0": L0, "likr": LR, "df": df, "p-value": stats.chi2.sf(LR, df)}


def mcfad_rho(regprob) -> np.float64:
    """McFadden's rho, ``1 - logl / L0``.

    Parameters
    ----------
    regprob : fitted probit
        With ``logl`` and ``L0`` (:func:`probit_lrtest`).

    Returns
    -------
    numpy.float64
    """
    return np.float64(1.0 - (regprob.logl / regprob.L0))


def probit_ape(regprob):
    r"""Marginal effects of the slopes and their delta-method variance.

    The effect of :math:`x_j` is :math:`s\,\beta_j` with scale :math:`s` the
    mean density :math:`\bar\phi = n^{-1}\sum_i\phi(x_i'\beta)`
    (``scalem="phimean"``, average partial effects) or the density at the
    means, :math:`\phi(\bar x'\beta)` (``"xmean"``). Their variance is
    spreg's :math:`s^2 D V D'` with :math:`D = I - (\bar x'\beta)\,\beta\bar
    x'`, the Jacobian of :math:`\phi(\bar x'\beta)\beta` scaled by
    :math:`\phi(\bar x'\beta)`, which spreg uses for both scales. For
    ``"phimean"`` this is an approximation: the exact delta-method Jacobian
    of the average effects is :math:`n^{-1}\sum_i\phi_i(I - x_i'\beta\,\beta
    x_i')` (Greene, 2003, ch. 21).

    Parameters
    ----------
    regprob : fitted probit
        With ``scalem``, ``betas``, ``vm``, ``xmean``, ``k`` and, for
        ``"phimean"``, ``phiy``.

    Returns
    -------
    scale : ndarray
        Shape ``(1,)`` for ``"phimean"``, ``(1, 1)`` for ``"xmean"`` (as
        spreg).
    slopes : ndarray, shape (k - 1, 1)
        Marginal effects (no constant).
    slopes_vm : ndarray, shape (k - 1, k - 1)
        Their variance-covariance matrix.
    slopes_std_err : ndarray, shape (k - 1, 1)
        Their standard errors.
    slopes_z_stat : list of tuple
        ``(z, two-sided p-value)`` per effect.

    Raises
    ------
    ValueError
        If ``scalem`` is neither ``"phimean"`` nor ``"xmean"``.
    """
    betas = np.asarray(regprob.betas, dtype=np.float64)
    xmean = np.asarray(regprob.xmean, dtype=np.float64)
    xmb = xmean.T @ betas
    if regprob.scalem == "xmean":
        scale = stats.norm.pdf(xmb)
    elif regprob.scalem == "phimean":
        scale = np.mean(_np(regprob.phiy), axis=0)
    else:
        raise ValueError(f"scalem must be one of {SCALEM}, got {regprob.scalem!r}")
    slopes = (betas[1:, 0] * scale).reshape(-1, 1)
    dfdb = np.eye(regprob.k) - xmb * (betas @ xmean.T)
    slopes_vm = (scale**2) * ((dfdb @ np.asarray(regprob.vm)) @ dfdb.T)
    slopes_vm = slopes_vm[1:, 1:]
    slopes_std_err = np.sqrt(slopes_vm.diagonal()).reshape(-1, 1)
    z = slopes / slopes_std_err
    slopes_z_stat = [
        (z[i, 0], stats.norm.sf(abs(z[i, 0])) * 2) for i in range(len(slopes))
    ]
    return scale, slopes, slopes_vm, slopes_std_err, slopes_z_stat


# ---------------------------------------------------------------------------
# spatial tests on the probit residuals
# ---------------------------------------------------------------------------
def _operator(w, n=None, device=None, dtype=None) -> WeightsOperator:
    """Weights as an operator for the probit tests.

    A :class:`~torchspreg.WeightsOperator` is used as given (moved when
    ``device`` or ``dtype`` is set); anything else becomes a
    :class:`~torchspreg.SparseWeights` (CPU float64 by default, the parity
    path). Unlike :func:`~torchspreg.as_operator`, ``W`` need not be
    row-standardized or have a zero diagonal, as in spreg.
    """
    if w is None:
        raise ValueError("the spatial tests need weights: pass w")
    if isinstance(w, WeightsOperator):
        op = w if device is None and dtype is None else w.to(device, dtype)
    else:
        csr = _to_csr(w)
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"weights must be square, got shape {csr.shape}")
        op = SparseWeights(csr, device=device, dtype=dtype)
    if n is not None and op.n != n:
        raise ValueError(
            f"weights describe {op.n} observations but the data have {n} rows"
        )
    return op


def _col(a) -> np.ndarray:
    """A float64 ``(n, 1)`` column from an array, Series or tensor."""
    return np.asarray(_np(a), dtype=np.float64).reshape(-1, 1)


def _kp(op: WeightsOperator, utwu: float, sig2i: np.ndarray) -> np.ndarray:
    r"""KP Moran from :math:`u'Wu` and the variances (exact weighted traces)."""
    den = op.hadamard_form(sig2i, "w*wt") + op.hadamard_form(sig2i, "w*w")
    moran = utwu / np.sqrt(den)
    return np.array([moran, stats.norm.sf(abs(moran)) * 2.0])


def _sp_tests(op: WeightsOperator, Phi, phi, u_naive, u_gen, xb=None):
    """The three tests from the probit's ``n``-vectors (see :func:`sp_tests`)."""
    Phi, phi, u_naive, u_gen = map(_col, (Phi, phi, u_naive, u_gen))
    # Phi(xb) Phi(-xb) stays positive where 1 - Phi rounds to 0
    Phi_prod = Phi * (1.0 - Phi if xb is None else stats.norm.cdf(-_col(xb)))
    sig2 = np.sum((phi * phi) / Phi_prod) / op.n
    u_std = u_naive / np.sqrt(Phi_prod)
    U = np.hstack([u_gen, u_std, u_naive])
    WU = to_cpu64(spreg_matmat(op, to_device(torch.from_numpy(U), op.device, op.dtype)))
    WU = WU.numpy()
    num = [float(U[:, j] @ WU[:, j]) for j in range(3)]
    tr = op.trace_w2 + op.trace_wtw  # tr(WW) + tr(WW') = tr(WW) + tr(W'W)
    lm = num[0] ** 2 / (sig2**2 * tr)
    ps = num[1] ** 2 / tr
    return (
        np.array([lm, stats.chi2.sf(lm, 1)]),
        _kp(op, num[2], Phi_prod),
        np.array([ps, stats.chi2.sf(ps, 1)]),
    )


def _sp_tests_out(LM_err, moran, ps) -> str:  # noqa: N803
    """spreg's table of the three tests (``_probit_out(sptests_only=True)``)."""
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                          DF             VALUE           PROB\n"
    rows = (
        ("Kelejian-Prucha (error)", moran),
        ("Pinkse (error)", LM_err),
        ("Pinkse-Slade (error)", ps),
    )
    for name, (stat, p) in rows:
        out += f"{name:<23}      {1:2d}       {stat:12.3f}        {p:9.4f}\n"
    return out + "\n"


def sp_tests(regprob=None, obj_list=None, *, w=None, verbose=None):
    r"""Tests for spatial error dependence in a probit.

    With :math:`\Phi_i, \phi_i` the fitted probabilities and densities,
    :math:`\sigma_i^2 = \Phi_i(1 - \Phi_i)`, naive residuals :math:`u` and
    generalized residuals :math:`g`:

    ======================  ==================================================
    test                    statistic
    ======================  ==================================================
    Pinkse                  :math:`(g'Wg)^2 / (\bar s^2 T)`, with
                            :math:`\bar s = n^{-1}\sum_i\phi_i^2/\sigma_i^2`
    Kelejian-Prucha         :math:`u'Wu / \sqrt{\operatorname{tr}(W\Sigma
                            W\Sigma) + \operatorname{tr}(W'\Sigma W\Sigma)}`
    Pinkse-Slade            :math:`(v'Wv)^2 / T`, :math:`v_i = u_i/\sigma_i`
    ======================  ==================================================

    where :math:`T = \operatorname{tr}(WW) + \operatorname{tr}(W'W)` and
    :math:`\Sigma = \operatorname{diag}(\sigma_i^2)`. Pinkse and Pinkse-Slade
    are :math:`\chi^2_1`, Kelejian-Prucha is standard normal (two-sided).
    The weighted traces are :math:`\sum_{ij} w_{ij}w_{ji}\sigma_i^2\sigma_j^2`
    and :math:`\sum_{ij} w_{ij}^2\sigma_i^2\sigma_j^2`
    (:meth:`~torchspreg.WeightsOperator.hadamard_form`): exact in
    :math:`O(\mathrm{nnz})` for sparse and raster weights, Hutchinson
    estimates for an operator with products only. When the linear index is
    known, :math:`1 - \Phi_i` is computed as :math:`\Phi(-x_i'\beta)`, which
    stays positive in the tails.

    Parameters
    ----------
    regprob : fitted probit, optional
        With ``predy``, ``phiy``, ``u_naive``, ``u_gen`` and ``w`` (the
        :class:`~torchspreg.probit.Probit` facade, spreg's ``Probit``, or a
        :class:`~torchspreg.probit.ProbitFit` with ``w=``); ``xb`` is used
        when present.
    obj_list : list, optional
        ``[w, fittedvalues, resid_response, resid_generalized]`` from a
        statsmodels ``ProbitResults`` (``fittedvalues`` is the linear index),
        as spreg.
    w : Graph, W, sparse matrix or WeightsOperator, optional
        Weights to use instead of ``regprob.w``. A WeightsOperator is used on
        its device; other weights become a CPU float64
        :class:`~torchspreg.SparseWeights`.
    verbose : bool, optional
        Print spreg's table. None prints for ``obj_list`` only, as spreg.

    Returns
    -------
    LM_err, moran, ps : ndarray, shape (2,)
        ``[statistic, p-value]`` of the Pinkse, Kelejian-Prucha and
        Pinkse-Slade tests (spreg's ``Pinkse_error``, ``KP_error``,
        ``PS_error``).

    Raises
    ------
    ValueError
        If neither input is given, no weights are found, or the weights do
        not match ``n``.

    References
    ----------
    Pinkse, J. (2004). Moran-flavored tests with nuisance parameters:
    examples. In Anselin, Florax and Rey (eds), *Advances in Spatial
    Econometrics*, 67-77. Pinkse, J. and Slade, M. E. (1998). Contracting in
    space. *Journal of Econometrics* 85(1), 125-154. Kelejian, H. H. and
    Prucha, I. R. (2001). On the asymptotic distribution of the Moran I test
    statistic with applications. *Journal of Econometrics* 104(2), 219-257.
    Amaral, P. V., Anselin, L. and Arribas-Bel, D. (2013). Testing for
    spatial error dependence in probit models. *Letters in Spatial and
    Resource Sciences* 6(2), 91-101.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> from torchspreg.probit import Probit
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> w = Graph.build_contiguity(gdf, rook=False).transform("r")
    >>> y = (gdf[["CRIME"]] > 40).astype(float)
    >>> reg = Probit(y, gdf[["INC", "HOVAL"]], w)
    >>> LM_err, moran, ps = sp_tests(reg)
    >>> moran.round(4)
    array([1.7213, 0.0852])
    """
    if regprob is not None:
        op = _operator(getattr(regprob, "w", None) if w is None else w, regprob.n)
        args = (regprob.predy, regprob.phiy, regprob.u_naive, regprob.u_gen)
        xb = getattr(regprob, "xb", None)
    elif obj_list is not None:
        w_list, xb, u_naive, u_gen = obj_list
        op = _operator(w_list if w is None else w)
        xb = _col(xb)
        args = (stats.norm.cdf(xb), stats.norm.pdf(xb), u_naive, u_gen)
    else:
        raise ValueError("give regprob or obj_list")
    LM_err, moran, ps = _sp_tests(op, *args, xb=xb)
    if verbose or (verbose is None and regprob is None):
        print("PROBIT MODEL " + _sp_tests_out(LM_err, moran, ps)[1:])
    return LM_err, moran, ps


def moran_KP(w, u, sig2i):  # noqa: N802
    r"""Kelejian-Prucha Moran test of residuals with known variances.

    :math:`I = u'Wu / \sqrt{\operatorname{tr}(W\Sigma W\Sigma) +
    \operatorname{tr}(W'\Sigma W\Sigma)}` with :math:`\Sigma =
    \operatorname{diag}(\sigma_i^2)`, standard normal under the null
    (Kelejian and Prucha, 2001). One product with ``W`` and the exact
    weighted traces of :func:`sp_tests`; nothing ``n x n``.

    Parameters
    ----------
    w : Graph, W, sparse matrix or WeightsOperator
        Spatial weights (an operator is used on its device).
    u : array-like or torch.Tensor, shape (n,) or (n, 1)
        Residuals.
    sig2i : array-like or torch.Tensor, shape (n,) or (n, 1)
        Variance of each residual.

    Returns
    -------
    ndarray, shape (2,)
        ``[I, two-sided p-value]``.

    Examples
    --------
    >>> import numpy as np, scipy.sparse as sp
    >>> W = sp.csr_array(np.array([[0, 1.0], [1.0, 0]]))
    >>> moran_KP(W, np.array([1.0, 1.0]), np.ones(2)).round(4)
    array([1.    , 0.3173])
    """
    u, sig2i = _col(u), _col(sig2i)
    op = _operator(w, u.shape[0])
    Wu = to_cpu64(spreg_matmat(op, to_device(torch.from_numpy(u), op.device, op.dtype)))
    return _kp(op, float(u[:, 0] @ Wu.numpy()[:, 0]), sig2i)
