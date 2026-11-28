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
======================  ==================================================

p-values come from :func:`scipy.stats.chi2.sf` and
:func:`scipy.stats.norm.sf` directly (spreg's ``probit_lrtest`` calls the
``scipy.stats.chisqprob`` that spreg patches back into SciPy when
``spreg.sur_error`` is imported).

The spatial tests on the probit residuals (Pinkse, Kelejian-Prucha,
Pinkse-Slade; ``spreg.diagnostics_probit.sp_tests``) are not here yet.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from ._config import as_cpu64

__all__ = [
    "SCALEM",
    "pred_table",
    "probit_fit",
    "probit_lrtest",
    "mcfad_rho",
    "probit_ape",
]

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
