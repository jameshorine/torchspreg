r"""Seemingly unrelated regressions and three-stage least squares (``spreg.sur``).

:class:`SUR` and :class:`ThreeSLS` are drop-in counterparts of ``spreg.SUR``
and ``spreg.ThreeSLS`` (two-step and iterated FGLS, Zellner 1962; 3SLS,
Zellner and Theil 1962), with the same arguments, attributes, diagnostics and
summary; :class:`BaseSUR` and :class:`BaseThreeSLS` are the estimators without
names or diagnostics. For ``G`` equations :math:`y_r = X_r \beta_r +
\varepsilon_r` with :math:`E[\varepsilon_r \varepsilon_s'] = \sigma_{rs} I`,

.. math::

    \hat\beta = \left[X'(\Sigma^{-1} \otimes I)X\right]^{-1}
                X'(\Sigma^{-1} \otimes I)y ,

with :math:`\Sigma` from the OLS residuals (two-step) or iterated to
convergence of :math:`\log|\Sigma|` (``iter=True``, maximum likelihood). 3SLS
replaces :math:`X_r` by :math:`\hat Z_r = [X_r, \hat Y_r]`, the endogenous
variables projected on the instruments :math:`H_r = [X_r, Q_r]`, and starts
from the 2SLS residuals.

The ``n``-length work is one streamed Gram matrix of the distinct columns of
all equations, ``[X_1, Y_{e1}, Q_1, \dots, y_1, \dots, y_G]``, on the device
(each row block is centred before its products are formed and the sums are
accumulated in float64 on the CPU, so float32 on MPS stays accurate), and one
pass for the residuals and predicted values. Every :math:`X_r'X_s`,
:math:`X_r'y_s`, first-stage projection and residual covariance
:math:`E'E` of every iteration is then ``(sum k)``-sized algebra on the CPU,
so iterating costs no further passes over the data. With ``regimes`` the
regime design is implicit: its cross products are sums of the Gram matrices
of each regime's rows. The weights enter only the spatial diagnostics of
:class:`SUR` (:func:`~torchspreg.diagnostics_sur.surLMe`,
:func:`~torchspreg.diagnostics_sur.surLMlag`), as one product of a
:class:`~torchspreg.WeightsOperator` with ``n x 3G`` columns and its exact
traces; nothing ``n x n`` is formed.

The summary is spreg's legacy ``spreg.summary_output.SUR`` report, reused
as is.

Examples
--------
>>> import geopandas as gpd, libpysal
>>> from torchspreg.sur import SUR
>>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
>>> reg = SUR(
...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]], df=df, name_ds="nat"
... )  # doctest: +SKIP
>>> print(reg.summary)  # doctest: +SKIP
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as la
import scipy.sparse as sp
import spreg.summary_output as SUMMARY  # noqa: N812
import torch

from . import _spreg_compat as C  # noqa: N812
from ._config import as_cpu64, resolve_device_dtype
from .diagnostics_sur import _lme, _lmlag, _operator, sur_chow, sur_lmtest
from .diagnostics_sur import sur_lrtest, sur_setp
from .ols import _cross
from .sur_utils import (
    _as_2d,
    _sur_est,
    _Stack,
    check_k,
    regime_csr,
    regime_index,
    sur_corr,
    sur_dictxy,
    sur_dictZ,
)

__all__ = ["BaseSUR", "BaseThreeSLS", "SUR", "ThreeSLS"]


def _device_of(bigy, device, dtype):
    """Default to the device (and floating dtype) of a tensor ``bigy[0]``."""
    first = bigy[0]
    if device is None and isinstance(first, torch.Tensor):
        device = first.device
        if dtype is None and first.is_floating_point():
            dtype = first.dtype
    return resolve_device_dtype(device, dtype)


def _check_keys(*dicts) -> int:
    n_eq = len(dicts[0])
    for d in dicts:
        if sorted(d.keys()) != list(range(n_eq)):
            raise ValueError("equation dictionaries must have the keys 0 .. n_eq - 1")
    return n_eq


def _inv(a: np.ndarray, message: str) -> np.ndarray:
    try:
        return la.inv(a)
    except la.LinAlgError as err:
        raise la.LinAlgError(message) from err


def _hstack(a, b):
    """``[a, b]`` as spreg's ``sphstack``: NumPy, SciPy sparse or torch."""
    if sp.issparse(a) or sp.issparse(b):
        return sp.hstack((a, b), format="csr")
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return torch.cat([torch.as_tensor(a), torch.as_tensor(b).to(a)], dim=1)
    return np.hstack((a, b))


def _keep(a, reg, nr):
    """The attribute value of one input: the regime design with regimes."""
    if reg is None:
        return a
    x = as_cpu64(a) if isinstance(a, torch.Tensor) else a
    return regime_csr(x, reg, nr)


class _System:
    """Shared fitting state of SUR and 3SLS: stack, designs, residual algebra."""

    def __init__(self, st: _Stack, iy, n: int):
        self.st, self.iy, self.n = st, iy, n
        self.ey = [st.design([i]) for i in iy]

    def cross_dicts(self, T):
        """``{(r, s): T_r'T_s}`` and ``{(r, s): T_r'y_s}``."""
        m = len(T)
        st = self.st
        ZZ = {(r, s): st.cross(T[r], T[s]) for r in range(m) for s in range(m)}
        Zy = {(r, s): st.cross(T[r], self.ey[s]) for r in range(m) for s in range(m)}
        return ZZ, Zy

    def resid_coef(self, T, b) -> np.ndarray:
        """Coefficients of ``E = [y_r - Z_r b_r]`` on the stack, ``(nr, p, m)``."""
        return np.concatenate([self.ey[r] - T[r] @ b[r] for r in range(len(T))], axis=2)

    def sigma(self, T, b) -> np.ndarray:
        """:math:`E'E / n` from the Gram matrices, without forming ``E``."""
        c = self.resid_coef(T, b)
        return self.st.rcross(c, c) / self.n


class BaseSUR:
    r"""SUR estimation, two-step or iterated, without names or diagnostics.

    The counterpart of ``spreg.sur.BaseSUR``.

    Parameters
    ----------
    bigy : dict
        Dependent variable by equation (keys ``0 .. n_eq - 1``), each of
        shape (n, 1): arrays or torch tensors.
    bigX : dict
        Explanatory variables by equation, including the constant (arrays,
        SciPy sparse matrices or tensors).
    iter : bool
        Iterate the FGLS estimator (maximum likelihood).
    maxiter : int
        Maximum number of iterations (spreg's loop runs up to ``maxiter + 1``).
    epsilon : float
        Stop when :math:`\log|\Sigma|` changes by at most ``epsilon``.
    verbose : bool
        Print the iteration number and :math:`\log|\Sigma|` before and after.
    device : str or torch.device, optional
        Device of the ``n``-length work. Defaults to that of a tensor
        ``bigy[0]``, else the CPU.
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    bigy, bigX : dict
        The data by equation.
    bigXX, bigXy : dict
        :math:`X_r'X_s` and :math:`X_r'y_s`, keyed by ``(r, s)``.
    n_eq, n : int
        Number of equations and of observations per equation.
    bigK : ndarray, shape (n_eq, 1)
        Number of variables by equation.
    bOLS, bSUR : dict
        OLS and SUR coefficients by equation.
    olsE, bigE, bigYP : ndarray, shape (n, n_eq)
        OLS residuals, SUR residuals and SUR predicted values.
    varb : ndarray
        Variance matrix of the SUR coefficients.
    sig, sig_ols : ndarray, shape (n_eq, n_eq)
        :math:`\Sigma` of the last FGLS step and of the OLS residuals.
    ldetS0, ldetS1 : float
        :math:`\log|\Sigma|` of the null (diagonal OLS :math:`\Sigma`) and of
        the SUR model.
    niter : int
        Number of iterations (1 without ``iter``).
    corr : ndarray, shape (n_eq, n_eq)
        Error correlation matrix.
    llik : float
        Log likelihood.
    device, dtype
        Device and dtype the fit ran on.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> e = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=n)
    >>> X = {r: np.column_stack([np.ones(n), rng.normal(size=n)]) for r in range(2)}
    >>> y = {r: X[r] @ [[1.0], [2.0]] + e[:, [r]] for r in range(2)}
    >>> reg = BaseSUR(y, X, iter=True)
    >>> reg.varb.shape, round(float(reg.corr[0, 1]), 2)
    ((4, 4), 0.62)
    """

    def __init__(
        self,
        bigy,
        bigX,  # noqa: N803
        iter=False,  # noqa: A002
        maxiter=5,
        epsilon=0.00001,
        verbose=False,
        *,
        device=None,
        dtype=None,
    ):
        self._fit_sur(bigy, bigX, iter, maxiter, epsilon, verbose, device, dtype)
        del self._system

    def _fit_sur(  # noqa: PLR0913
        self, bigy, bigX, iter, maxiter, epsilon, verbose, device, dtype, reg=None, nr=1  # noqa: A002, N803
    ):
        """Fit and set spreg's ``BaseSUR`` attributes; keep ``_system``."""
        n_eq = _check_keys(bigy, bigX)
        device, dtype = _device_of(bigy, device, dtype)
        st = _Stack(device, dtype, regimes=reg, nr=nr)
        ix = [st.add(bigX[r], f"bigX[{r}]") for r in range(n_eq)]
        iy = [st.add(bigy[r], f"bigy[{r}]") for r in range(n_eq)]
        if any(len(i) != 1 for i in iy):
            raise ValueError("each bigy[r] must be a single column")
        st.finish()
        n = st.n
        sy = _System(st, iy, n)
        TX = [st.design([ix[r]], regimized=reg is not None) for r in range(n_eq)]

        self.bigy = {r: _as_2d(bigy[r], "bigy") for r in range(n_eq)}
        self.bigX = {r: _keep(_as_2d(bigX[r], "bigX"), reg, nr) for r in range(n_eq)}
        self.n_eq, self.n = n_eq, n
        self.bigK = np.array([[T.shape[2]] for T in TX], dtype=np.int_)
        self.bigXX, self.bigXy = sy.cross_dicts(TX)
        self.bOLS = {
            r: la.inv(self.bigXX[(r, r)]) @ self.bigXy[(r, r)] for r in range(n_eq)
        }
        # two-step FGLS from the OLS residuals (spreg's sequence of steps)
        sig = sy.sigma(TX, self.bOLS)
        bSUR, varb = _sur_est(self.bigXX, self.bigXy, sig, self.bigK)
        self.sig_ols = sig
        self.ldetS0 = det0 = np.log(np.diag(sig)).sum()
        det1 = la.slogdet(sig)[1]
        if iter:  # iterated FGLS aka ML
            n_iter = 0
            while np.abs(det1 - det0) > epsilon and n_iter <= maxiter:
                n_iter += 1
                det0 = det1
                sig = sy.sigma(TX, bSUR)  # residuals of the previous step
                bSUR, varb = _sur_est(self.bigXX, self.bigXy, sig, self.bigK)
                det1 = la.slogdet(sig)[1]
                if verbose:
                    print(n_iter, det0, det1)
            self.niter = n_iter
        else:
            self.niter = 1
        self.ldetS1 = det1
        self.bSUR, self.varb, self.sig = bSUR, varb, sig
        # one pass: OLS residuals, SUR residuals, SUR predicted values
        pred = np.concatenate([TX[r] @ bSUR[r] for r in range(n_eq)], axis=2)
        coef = np.concatenate(
            [sy.resid_coef(TX, self.bOLS), sy.resid_coef(TX, bSUR), pred], axis=2
        )
        out = st.apply(coef)
        self.olsE = as_cpu64(out[:, :n_eq])
        self.bigE = as_cpu64(out[:, n_eq : 2 * n_eq])
        self.bigYP = as_cpu64(out[:, 2 * n_eq :])
        self.corr = sur_corr(self.sig)
        lik = self.n_eq * (1.0 + np.log(2.0 * np.pi)) + self.ldetS1
        self.llik = -(self.n / 2.0) * lik
        self.device, self.dtype = device, dtype
        self._system = (sy, TX, out[:, n_eq : 2 * n_eq], out[:, 2 * n_eq :])


class BaseThreeSLS:
    r"""Three-stage least squares (two step) without names or diagnostics.

    The counterpart of ``spreg.sur.BaseThreeSLS``.

    Parameters
    ----------
    bigy : dict
        Dependent variable by equation, each of shape (n, 1).
    bigX : dict
        Exogenous variables by equation, including the constant.
    bigyend : dict
        Endogenous variables by equation.
    bigq : dict
        External instruments by equation (the instruments are
        :math:`H_r = [X_r, Q_r]`).
    device, dtype
        Device and floating dtype of the ``n``-length work (see
        :class:`BaseSUR`).

    Attributes
    ----------
    bigy : dict
        Dependent variable by equation.
    bigZ : dict
        :math:`Z_r = [X_r, Y_{er}]` by equation.
    bigZHZH, bigZHy : dict
        :math:`\hat Z_r'\hat Z_s` and :math:`\hat Z_r'y_s`, keyed by ``(r, s)``.
    n_eq, n : int
        Number of equations and observations.
    bigK : ndarray, shape (n_eq, 1)
        Number of variables (exogenous and endogenous) by equation.
    b2SLS, b3SLS : dict
        2SLS and 3SLS coefficients by equation.
    tslsE, bigE : ndarray, shape (n, n_eq)
        2SLS and 3SLS residuals.
    varb : ndarray
        Variance matrix of the 3SLS coefficients.
    sig : ndarray, shape (n_eq, n_eq)
        :math:`\Sigma` from the 2SLS residuals.
    corr : ndarray, shape (n_eq, n_eq)
        Error correlation matrix.
    device, dtype
        Device and dtype the fit ran on.

    Raises
    ------
    numpy.linalg.LinAlgError
        If an :math:`H_r'H_r` is singular.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 500
    >>> q = {r: rng.normal(size=(n, 1)) for r in range(2)}
    >>> v = rng.normal(size=(n, 2))
    >>> yend = {r: q[r] + v[:, [r]] for r in range(2)}
    >>> X = {r: np.column_stack([np.ones(n), rng.normal(size=n)]) for r in range(2)}
    >>> y = {r: X[r] @ [[1.0], [1.0]] + yend[r] + v[:, [r]] for r in range(2)}
    >>> reg = BaseThreeSLS(y, X, yend, q)
    >>> [b.shape for b in reg.b3SLS.values()]
    [(3, 1), (3, 1)]
    """

    def __init__(self, bigy, bigX, bigyend, bigq, *, device=None, dtype=None):  # noqa: N803
        self._fit_3sls(bigy, bigX, bigyend, bigq, device, dtype)
        del self._system

    def _fit_3sls(self, bigy, bigX, bigyend, bigq, device, dtype, reg=None, nr=1):  # noqa: N803
        """Fit and set spreg's ``BaseThreeSLS`` attributes; keep ``_system``."""
        n_eq = _check_keys(bigy, bigX, bigyend, bigq)
        device, dtype = _device_of(bigy, device, dtype)
        st = _Stack(device, dtype, regimes=reg, nr=nr)
        ix, ie, iq = [], [], []
        for r in range(n_eq):
            ix.append(st.add(bigX[r], f"bigX[{r}]"))
            ie.append(st.add(bigyend[r], f"bigyend[{r}]"))
            iq.append(st.add(bigq[r], f"bigq[{r}]"))
        iy = [st.add(bigy[r], f"bigy[{r}]") for r in range(n_eq)]
        if any(len(i) != 1 for i in iy):
            raise ValueError("each bigy[r] must be a single column")
        st.finish()
        n = st.n
        sy = _System(st, iy, n)
        regi = reg is not None
        TX = [st.design([ix[r]], regi) for r in range(n_eq)]
        TZ = [st.design([ix[r], ie[r]], regi) for r in range(n_eq)]
        TH = [st.design([ix[r], iq[r]], regi) for r in range(n_eq)]
        TZhat = []
        for r in range(n_eq):
            TE = st.design([ie[r]], regi)
            hthi = _inv(
                st.cross(TH[r], TH[r]),
                "ERROR: singular cross product matrix, check instruments",
            )
            proj = TH[r] @ (hthi @ st.cross(TH[r], TE))  # H_r (H'H)^-1 H'Y_e
            TZhat.append(np.concatenate([TX[r], proj], axis=2))

        self.bigy = {r: _as_2d(bigy[r], "bigy") for r in range(n_eq)}
        self.n_eq, self.n = n_eq, n
        self.bigZ = {
            r: _hstack(
                _keep(_as_2d(bigX[r], "bigX"), reg, nr),
                _keep(_as_2d(bigyend[r], "bigyend"), reg, nr),
            )
            for r in range(n_eq)
        }
        self.bigK = np.array([[T.shape[2]] for T in TZ], dtype=np.int_)
        self.bigZHZH, self.bigZHy = sy.cross_dicts(TZhat)
        self.b2SLS = {
            r: la.inv(self.bigZHZH[(r, r)]) @ self.bigZHy[(r, r)] for r in range(n_eq)
        }
        self.sig = sy.sigma(TZ, self.b2SLS)
        self.b3SLS, self.varb = _sur_est(self.bigZHZH, self.bigZHy, self.sig, self.bigK)
        coef = np.concatenate(
            [sy.resid_coef(TZ, self.b2SLS), sy.resid_coef(TZ, self.b3SLS)], axis=2
        )
        out = st.apply(coef)
        self.tslsE = as_cpu64(out[:, :n_eq])
        self.bigE = as_cpu64(out[:, n_eq:])
        self.corr = sur_corr(self.sig)
        self.device, self.dtype = device, dtype
        self._system = (sy, TZ)


# ---------------------------------------------------------------------------
# spreg-compatible user classes


def _lists_to_dicts(df, lists, space_id, time_id, three_sls=False):
    """spreg's list input: variable names with a data frame (spreg or splm format)."""
    if df is None:
        what = "bigy, bigX, bigyend and bigq" if three_sls else "bigy and bigX"
        raise ValueError(f"Error: df argument is required if {what} are lists")
    bigy, bigX, name_bigy, name_bigX = sur_dictxy(
        df, lists[0], lists[1], space_id=space_id, time_id=time_id
    )
    if not three_sls:
        return bigy, bigX, name_bigy, name_bigX
    form = "plm" if len(lists[0]) == 1 else "spreg"
    kw = dict(form=form, space_id=space_id, time_id=time_id)
    bigyend, name_bigyend = sur_dictZ(df, lists[2], **kw)
    bigq, name_bigq = sur_dictZ(df, lists[3], **kw)
    return bigy, bigX, bigyend, bigq, name_bigy, name_bigX, name_bigyend, name_bigq


def _check_lists(args, names: str) -> bool:
    """True for list input; spreg's errors for mixed or unequal lists."""
    is_list = [isinstance(a, list) for a in args]
    if not any(is_list):
        return False
    if not all(is_list):
        raise ValueError(f"Error: {names} must be all lists or all dictionaries")
    if len({len(a) for a in args}) != 1:
        raise ValueError(f"Error: {names} must have the same number of elements")
    return True


def _regime_names(names, regimes_set):
    """spreg's ``set_name_x_regimes`` with every column varying by regime."""
    return [f"{r}_{nm}" for r in regimes_set for nm in names]


def _set_regimes(reg, regimes, name_regimes, n):
    """spreg's regime attributes; returns the regime index of each observation."""
    reg.constant_regi = "many"
    reg.cols2regi = "all"
    reg.regime_err_sep = False
    reg.name_regimes = C.USER.set_name_ds(name_regimes)
    reg.regimes_set = C._get_regimes_set(regimes)
    reg.regimes = regimes
    reg.nr = len(set(regimes))
    if len(regimes) != n:
        raise ValueError(f"regimes has {len(regimes)} values; expected {n}")
    return regime_index(regimes, reg.regimes_set)


def _chow_regimes(reg, betas, ks):
    """Per-equation Chow tests across regimes (spreg's ``regimes._chow_run``)."""
    out, start = {}, 0
    for r in range(reg.n_eq):
        end = start + betas[r].shape[0]
        out[r] = C._chow_run(
            ks[r], 0, 0, len(reg.regimes_set), betas[r], reg.varb[start:end, start:end]
        )
        start = end
    return out


class SUR(BaseSUR):
    r"""Seemingly unrelated regressions, two-step or iterated, with diagnostics.

    The counterpart of ``spreg.SUR``: the same arguments, attributes and
    summary, with the cross products on ``device``.

    Parameters
    ----------
    bigy : list of str or dict
        Dependent variable of each equation: names in ``df`` (one name with
        ``space_id`` and ``time_id`` for a long panel, the splm format), or a
        dictionary of (n, 1) arrays.
    bigX : list of list of str or dict
        Explanatory variables of each equation: names in ``df`` (a constant is
        added), or a dictionary of arrays that include the constant.
    df : pandas.DataFrame, optional
        Data, required when ``bigy`` and ``bigX`` are lists.
    w : weights, optional
        Spatial weights for ``spat_diag`` (libpysal ``W`` or ``Graph``, SciPy
        sparse or a :class:`~torchspreg.WeightsOperator`); never densified.
    regimes : list, optional
        Regime of each observation; every coefficient varies by regime.
    nonspat_diag : bool
        LR and LM tests on the off-diagonal elements of Sigma.
    spat_diag : bool
        LM tests on spatial error and spatial lag dependence (needs ``w``).
    vm : bool
        Accepted for spreg compatibility (unused, as in spreg).
    iter : bool
        Iterated FGLS (maximum likelihood).
    maxiter : int
        Maximum number of iterations.
    epsilon : float
        Convergence criterion on :math:`\log|\Sigma|`.
    verbose : bool
        Print the iterations.
    name_bigy, name_bigX : dict, optional
        Variable names by equation (from ``df`` with list input).
    name_ds, name_w, name_regimes : str, optional
        Names of the data set, weights and regimes variable.
    space_id, time_id : str or list of str, optional
        Unit and period variables of the splm format (torchspreg only; spreg's
        splm branch cannot run).
    device : str or torch.device, optional
        Device of the ``n``-length work (CPU by default).
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    bSUR, varb, sig, corr, bigE, bigYP, llik, niter
        See :class:`BaseSUR` (also ``bigXX``, ``bigXy``, ``bOLS``, ``olsE``,
        ``sig_ols``, ``ldetS0``, ``ldetS1``, ``bigK``, ``n``, ``n_eq``).
    sur_inf : dict
        Standard error, z value and p-value by equation, shape (k_r, 3).
    lrtest, lmtest : tuple or None
        ``(statistic, df, p-value)`` of the LR and LM tests on Sigma.
    lmEtest, lmlagtest : tuple or None
        ``(statistic, df, p-value)`` of the LM tests on spatial error and lag
        dependence.
    surchow : list of tuple or None
        Chow test of each coefficient across equations (equal ``k`` only).
    chow_regimes : dict
        With regimes: ``(joint, per-variable)`` Chow tests across regimes by
        equation.
    name_bigy, name_bigX, name_ds, name_w, name_regimes
        Names in the summary.
    title, summary : str
        spreg's title and legacy summary report.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> w = libpysal.weights.Queen.from_dataframe(df)  # doctest: +SKIP
    >>> w.transform = "r"  # doctest: +SKIP
    >>> reg = SUR(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    ...     df=df, w=w, spat_diag=True, name_ds="nat",
    ... )  # doctest: +SKIP
    >>> reg.lmtest[0], reg.lrtest[0]  # doctest: +SKIP
    (680.16..., 768.38...)
    """

    def __init__(  # noqa: PLR0913
        self,
        bigy,
        bigX,  # noqa: N803
        df=None,
        w=None,
        regimes=None,
        nonspat_diag=True,
        spat_diag=False,
        vm=False,
        iter=False,  # noqa: A002
        maxiter=5,
        epsilon=0.00001,
        verbose=False,
        name_bigy=None,
        name_bigX=None,  # noqa: N803
        name_ds=None,
        name_w=None,
        name_regimes=None,
        *,
        space_id=None,
        time_id=None,
        device=None,
        dtype=None,
    ):
        if _check_lists([bigy, bigX], "bigy and bigX"):
            bigy, bigX, name_bigy, name_bigX = _lists_to_dicts(
                df, [bigy, bigX], space_id, time_id
            )
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.name_w = C.name_w(name_w, w)
        self.n_eq = n_eq = len(bigy)
        if name_bigy:
            self.name_bigy = name_bigy
        else:
            self.name_bigy = {r: "dep_var_" + str(r) for r in range(n_eq)}
        if name_bigX is None:
            name_bigX = {}
            for r in range(n_eq):
                k = bigX[r].shape[1] - 1
                names = ["var_" + str(i + 1) + "_" + str(r) for i in range(k)]
                name_bigX[r] = ["Constant_" + str(r), *names]

        reg, nr = None, 1
        if regimes is not None:
            n = bigy[0].shape[0]
            reg = _set_regimes(self, regimes, name_regimes, n)
            nr = len(self.regimes_set)
            self.name_x_r = name_bigX
            self.name_bigX = {}
            for r in range(n_eq):
                C.USER.check_regimes(self.regimes_set, n, bigX[r].shape[1])
                self.name_bigX[r] = _regime_names(name_bigX[r], self.regimes_set)
            self.kr, self.kf, self.kryd = bigX[n_eq - 1].shape[1], 0, 0
        else:
            self.name_bigX = name_bigX

        self._fit_sur(
            bigy, bigX, iter, maxiter, epsilon, verbose, device, dtype, reg=reg, nr=nr
        )
        sy, TX, E, YP = self._system
        del self._system

        self.sur_inf = sur_setp(self.bSUR, self.varb)
        if nonspat_diag:
            self.lrtest = sur_lrtest(self.n, self.n_eq, self.ldetS0, self.ldetS1)
            self.lmtest = sur_lmtest(self.n, self.n_eq, self.sig_ols)
        else:
            self.lrtest = self.lmtest = None
        if spat_diag:
            if w is None:
                raise ValueError("Error: spatial weights needed")
            self.lmEtest, self.lmlagtest = self._spat_diag(w, sy, TX, E, YP)
        else:
            self.lmEtest = self.lmlagtest = None
        if check_k(self.bigK):
            self.surchow = sur_chow(self.n_eq, self.bigK, self.bSUR, self.varb)
        else:
            self.surchow = None

        self.title = "SEEMINGLY UNRELATED REGRESSIONS (SUR)"
        if regimes is not None:
            self.title += " - REGIMES"
            ks = [bigX[r].shape[1] for r in range(n_eq)]
            self.chow_regimes = _chow_regimes(self, self.bSUR, ks)
        SUMMARY.SUR(
            reg=self,
            nonspat_diag=nonspat_diag,
            spat_diag=spat_diag,
            surlm=True,
            regimes=regimes is not None,
        )

    def _spat_diag(self, w, sy, TX, E, YP):
        """LM error and lag tests from one product of ``W`` with ``[E, Y, YP]``."""
        st, m = sy.st, self.n_eq
        op = _operator(w, self.n, device=st.device, dtype=st.dtype)
        with torch.no_grad():
            Y = torch.cat([st.column(i) for i in sy.iy], dim=1)
            WE, WY, WYP = op.matmat(torch.cat([E, Y, YP], dim=1)).split(m, dim=1)
            EWE, EWY, inner = _cross(E, WE), _cross(E, WY), _cross(WYP, WYP)
        XtWYP = np.vstack([st.cross_with(T, WYP) for T in TX])
        tr_ww, tr_wtw = op.trace_w2, op.trace_wtw
        lme = _lme(EWE, self.sig, tr_ww, tr_wtw, m)
        lmlag = _lmlag(EWY, inner, XtWYP, self.bigK, self.sig, self.varb, tr_ww, tr_wtw, m)
        return lme, lmlag


class ThreeSLS(BaseThreeSLS):
    r"""Three-stage least squares with diagnostics (``spreg.ThreeSLS``).

    Parameters
    ----------
    bigy : list of str or dict
        Dependent variable of each equation (names in ``df``, or arrays).
    bigX : list of list of str or dict
        Exogenous variables (a constant is added to names; arrays include it).
    bigyend : list of list of str or dict
        Endogenous variables of each equation.
    bigq : list of list of str or dict
        External instruments of each equation.
    df : pandas.DataFrame, optional
        Data, required with list input.
    regimes : list, optional
        Regime of each observation; every coefficient varies by regime.
    nonspat_diag : bool
        Chow tests of the coefficients across equations.
    name_bigy, name_bigX, name_bigyend, name_bigq : dict, optional
        Variable names by equation.
    name_ds, name_regimes : str, optional
        Names of the data set and regimes variable.
    space_id, time_id : str or list of str, optional
        Unit and period variables of the splm format (torchspreg only).
    device, dtype
        Device and floating dtype of the ``n``-length work.

    Attributes
    ----------
    b3SLS, varb, sig, corr, bigE
        See :class:`BaseThreeSLS` (also ``b2SLS``, ``tslsE``, ``bigZ``,
        ``bigZHZH``, ``bigZHy``, ``bigK``, ``n``, ``n_eq``).
    tsls_inf : dict
        Standard error, z value and p-value by equation.
    surchow : list of tuple or None
        Chow test of each coefficient across equations (equal ``k`` only).
    chow_regimes : dict
        With regimes: Chow tests across regimes by equation.
    title, summary : str
        spreg's title and legacy summary report.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> reg = ThreeSLS(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    ...     [["RD80"], ["RD90"]], [["FP79"], ["FP89"]], df=df, name_ds="NAT",
    ... )  # doctest: +SKIP
    >>> reg.b3SLS[0].ravel()  # doctest: +SKIP
    array([6.92426353e+00, 1.42921826e+00, 4.94350...e-04, 3.58292750e+00])
    """

    def __init__(  # noqa: PLR0913
        self,
        bigy,
        bigX,  # noqa: N803
        bigyend,
        bigq,
        df=None,
        regimes=None,
        nonspat_diag=True,
        name_bigy=None,
        name_bigX=None,  # noqa: N803
        name_bigyend=None,
        name_bigq=None,
        name_ds=None,
        name_regimes=None,
        *,
        space_id=None,
        time_id=None,
        device=None,
        dtype=None,
    ):
        lists = [bigy, bigX, bigyend, bigq]
        if _check_lists(lists, "bigy, bigX, bigyend and bigq"):
            (bigy, bigX, bigyend, bigq, name_bigy, name_bigX, name_bigyend, name_bigq) = (
                _lists_to_dicts(df, lists, space_id, time_id, three_sls=True)
            )
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.n_eq = n_eq = len(bigy)
        if name_bigy:
            self.name_bigy = name_bigy
        else:
            self.name_bigy = {r: "dep_var_" + str(r + 1) for r in range(n_eq)}
        if name_bigX is None:
            name_bigX = {}
            for r in range(n_eq):
                k = bigX[r].shape[1] - 1
                names = ["var_" + str(i + 1) + "_" + str(r + 1) for i in range(k)]
                name_bigX[r] = ["Constant_" + str(r + 1), *names]
        if name_bigyend is None:
            name_bigyend = {
                r: ["end_" + str(i + 1) + "_" + str(r + 1) for i in range(bigyend[r].shape[1])]
                for r in range(n_eq)
            }
        if name_bigq is None:
            name_bigq = {
                r: ["inst_" + str(i + 1) + "_" + str(r + 1) for i in range(bigq[r].shape[1])]
                for r in range(n_eq)
            }

        reg, nr = None, 1
        if regimes is not None:
            n = bigy[0].shape[0]
            reg = _set_regimes(self, regimes, name_regimes, n)
            nr = len(self.regimes_set)
            self.name_bigX, self.name_x_r, self.name_bigq, self.name_bigyend = {}, {}, {}, {}
            rs = self.regimes_set
            for r in range(n_eq):
                self.name_x_r[r] = name_bigX[r] + name_bigyend[r]
                C.USER.check_regimes(rs, n, bigX[r].shape[1])
                self.name_bigX[r] = _regime_names(name_bigX[r], rs)
                self.name_bigq[r] = _regime_names(name_bigq[r], rs)
                self.name_bigyend[r] = _regime_names(name_bigyend[r], rs)
            # spreg's Regimes_Frame leaves these from its last call (yend of the
            # last equation, after its instruments)
            ke = bigyend[n_eq - 1].shape[1]
            self.kr, self.kf, self.kryd = bigq[n_eq - 1].shape[1] + ke, 0, ke
        else:
            self.name_bigX, self.name_bigq, self.name_bigyend = (
                name_bigX,
                name_bigq,
                name_bigyend,
            )

        self._fit_3sls(bigy, bigX, bigyend, bigq, device, dtype, reg=reg, nr=nr)
        del self._system

        self.tsls_inf = sur_setp(self.b3SLS, self.varb)
        if check_k(self.bigK):
            self.surchow = sur_chow(self.n_eq, self.bigK, self.b3SLS, self.varb)
        else:
            self.surchow = None

        self.title = "THREE STAGE LEAST SQUARES (3SLS)"
        if regimes is not None:
            self.title += " - REGIMES"
            ks = [bigX[r].shape[1] + bigyend[r].shape[1] for r in range(n_eq)]
            self.chow_regimes = _chow_regimes(self, self.b3SLS, ks)
        SUMMARY.SUR(
            reg=self,
            tsls=True,
            ml=False,
            nonspat_diag=nonspat_diag,
            regimes=regimes is not None,
        )
