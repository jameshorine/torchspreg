# The report keeps spreg's %-format strings verbatim, for identical summaries.
# ruff: noqa: UP031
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

The summary is spreg's legacy report (``spreg.summary_output.SUR``),
reimplemented with the same text.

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

import textwrap

import numpy as np
import numpy.linalg as la
import scipy.sparse as sp
import torch

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype
from .diagnostics_sur import (
    _lme,
    _lmlag,
    _operator,
    sur_chow,
    sur_lmtest,
    sur_lrtest,
    sur_setp,
)
from .ols import _cross
from .operators import spreg_matmat
from .sur_utils import (
    _as_2d,
    _Stack,
    _sur_est,
    check_k,
    regime_csr,
    sur_corr,
    sur_dictxy,
    sur_dictZ,
)

__all__ = ["BaseSUR", "BaseThreeSLS", "SUR", "ThreeSLS"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.summary_output.SUR (SUR, ThreeSLS)": (
        "sur._summary: the legacy report, same text; the global Chow test with "
        "each equation's k (spreg_compat=True: the last equation's, as spreg)"
    ),
    "spreg.sur.BaseSUR, BaseThreeSLS (SUR, ThreeSLS)": (
        "sur.BaseSUR, BaseThreeSLS: one streamed Gram of the distinct columns "
        "on the device; every FGLS step and first stage is (sum k)-sized algebra"
    ),
    "spreg.sur_utils.sur_crossprod (SUR, ThreeSLS)": (
        "sur_utils.sur_crossprod: every Z_r'Z_s and Z_r'y_s from one Gram"
    ),
    "spreg.sur_utils.sur_dictxy, sur_dictZ (SUR, ThreeSLS)": (
        "sur_utils.sur_dictxy, sur_dictZ: also the splm format (spreg's uses "
        "dict.has_key)"
    ),
    "spreg.sur_utils.sur_mat2dict, sur_dict2mat, sur_corr, sur_est, "
    "sur_resids, sur_predict, filter_dict, check_k (SUR, ThreeSLS)": (
        "torchspreg.sur_utils: the same functions"
    ),
    "spreg.regimes.Regimes_Frame (SUR, ThreeSLS)": (
        "sur_utils._Stack: per-regime Grams; regime_csr builds spreg's sparse "
        "bigX attribute"
    ),
    "spreg.regimes._get_regimes_set, spreg.user_output.check_regimes "
    "(SUR, ThreeSLS)": "torchspreg.regimes.regime_index, check_regimes",
    "spreg.regimes._chow_run (SUR, ThreeSLS)": (
        "torchspreg.regimes.chow_test; ThreeSLS passes kryd (spreg's 0 pairs "
        "the wrong coefficients; spreg_compat=True keeps it)"
    ),
    "spreg.diagnostics_sur.surLMe, surLMlag (SUR)": (
        "diagnostics_sur: one product of W with [E, Y, YP] and exact traces; "
        "spreg forms W W and W'W"
    ),
    "spreg.diagnostics_sur.surLMlag score (SUR, issue #35)": (
        "diagnostics_sur._lmlag: column sums of Sigma^-1 * E'WY elementwise "
        "(spreg >= 1.8.3: matrix product; spreg_compat=True keeps it)"
    ),
    "spreg.diagnostics_sur.sur_setp, sur_lrtest, sur_lmtest, sur_chow, "
    "sur_joinrho, lam_setp (SUR, ThreeSLS)": (
        "torchspreg.diagnostics_sur: the same tests"
    ),
}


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


def _attr(a, name, reg=None, nr=1):
    """Attribute value of one input: NumPy for tensors (spreg keeps arrays and
    sparse matrices as given); spreg's sparse regime design with regimes."""
    if isinstance(a, torch.Tensor):
        a = as_cpu64(a.reshape(-1, 1) if a.ndim == 1 else a)
    elif not sp.issparse(a):
        a = _as_2d(a, name)
    if reg is None:
        return a
    return regime_csr(a.toarray() if sp.issparse(a) else a, reg, nr)


def _hstack(a, b):
    """``[a, b]`` as spreg's ``sphstack`` (NumPy or SciPy sparse)."""
    if sp.issparse(a) or sp.issparse(b):
        return sp.hstack((a, b), format="csr")
    return np.hstack((a, b))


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
    >>> reg.varb.shape, round(float(reg.corr[0, 1]), 1)
    ((4, 4), 0.6)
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
        self,
        bigy,
        bigX,  # noqa: N803
        iter,  # noqa: A002
        maxiter,
        epsilon,
        verbose,
        device,
        dtype,
        reg=None,
        nr=1,  # noqa: A002, N803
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

        self.bigy = {r: _attr(bigy[r], "bigy") for r in range(n_eq)}
        self.bigX = {r: _attr(bigX[r], "bigX", reg, nr) for r in range(n_eq)}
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

        self.bigy = {r: _attr(bigy[r], "bigy") for r in range(n_eq)}
        self.n_eq, self.n = n_eq, n
        self.bigZ = {
            r: _hstack(
                _attr(bigX[r], "bigX", reg, nr), _attr(bigyend[r], "bigyend", reg, nr)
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
# spreg's legacy report (spreg.summary_output.SUR)
#
# The layout reproduces spreg.summary_output (BSD-3-Clause, Copyright (c)
# 2007-2018, PySAL Developers), the formatter spreg keeps for the SUR family.

_RULE = "-" * 84 + "\n"
_COEF_HEAD = (
    "\n"
    + _RULE
    + "            Variable     Coefficient       Std.Error     z-Statistic"
    + "     Probability\n"
    + _RULE
)
_COEF = "%20s    %12.7f    %12.7f    %12.7f    %12.7f\n"
_TEST = "%41s        %2d   %10.3f           %6.4f\n"
_TEST_HEAD = (
    "                                     TEST         DF       VALUE           PROB\n"
)
_CHOW = "%25s        %2d    %12.3f        %9.4f\n"
_LM = "%-27s      %2d    %12.3f        %6.4f\n"
_END = "=" * 32 + " END OF REPORT " + "=" * 37


def _equation_head(reg, pos, eq) -> str:
    head = f"SUMMARY OF EQUATION {eq + 1}\n"
    k = int(reg.bigK[pos].item())
    y = reg.bigy[eq]
    return (
        head
        + "-" * (len(head) - 1)
        + "\n"
        + "%-20s:%12s                %-22s:%12d\n"
        % ("Dependent Variable", reg.name_bigy[eq], "Number of Variables", k)
        + "%-20s:%12.4f                %-22s:%12d\n"
        % ("Mean dependent var", np.mean(y), "Degrees of Freedom", reg.n - k)
        + "%-20s:%12.4f\n" % ("S.D. dependent var", np.std(y))
    )


def _coef_rows(reg, betas, inf, eq, nreg) -> str:
    """Coefficient rows: per regime, the exogenous then the endogenous ones."""
    names = reg.name_bigX[eq]
    yend = reg.name_bigyend[eq] if hasattr(reg, "name_bigyend") else None
    rows = []

    def row(name, i):
        return _COEF % (
            name,
            betas[eq][i][0],
            inf[eq][i][0],
            inf[eq][i][1],
            inf[eq][i][2],
        )

    regk = len(names) / nreg
    for k in range(nreg):
        rows += [row(names[i], i) for i in range(int(k * regk), int((k + 1) * regk))]
        if yend is not None:
            h, regke = len(names), len(yend) / nreg
            extra = int(k == nreg - 1 and regke * nreg < len(yend))
            stop = min(int((k + 1) * regke + extra), len(yend))
            rows += [row(yend[j], h + j) for j in range(int(k * regke), stop)]
    return "".join(rows)


def _instruments(reg, eq) -> str:
    wrap = textwrap.TextWrapper(width=76, subsequent_indent=" " * 13)

    def listing(label, names):
        return (
            wrap.fill((label + "".join(f"{nm}, " for nm in sorted(names)))[:-2]) + "\n"
        )

    return listing("Instrumented: ", reg.name_bigyend[eq]) + listing(
        "Instruments: ", reg.name_bigq[eq]
    )


def _chow_within(reg, eq, compat: bool) -> str:
    joint, regi = reg.chow_regimes[eq]
    names = list(reg.name_x_r[eq][1:])
    order = [0, *(np.argsort(names) + 1).tolist()]
    names = ["CONSTANT", *names]
    df = reg.nr - 1
    out = (
        "\nREGIMES DIAGNOSTICS - CHOW TEST WITHIN EQUATION\n"
        "                 VARIABLE        DF        VALUE           PROB\n"
    )
    out += "".join(_CHOW % (names[i], df, regi[i, 0], regi[i, 1]) for i in order)
    kr = reg.kr if compat else regi.shape[0]
    return out + _CHOW % ("Global test", kr * df, joint[0], joint[1])


def _surchow_rows(reg, tsls: bool, nreg: int) -> str:
    """spreg's table of the Chow tests between equations, with its labels."""
    m = len(reg.surchow)
    kend = len(reg.name_bigyend[next(iter(reg.name_bigyend))]) if tsls else 0
    kx, kk = m - kend, m
    out, block = "", 1
    for k in range(m):
        if k < (kk * block - kend) / nreg:
            j = int(k - (block - 1) * kend / nreg)
            label = "".join(f"{reg.name_bigX[i][j]}, " for i in reg.name_bigX)
            kadj = j
        else:
            j = int(k - kx * block / nreg)
            label = "".join(f"{reg.name_bigyend[i][j]}, " for i in reg.name_bigyend)
            kadj = int(kx + k - kx * block / nreg)
        if k + 1 == kk * block / nreg:
            block += 1
        label = label[:38] + "..." if len(label) > 42 else label[:-2]
        stat, df, p = reg.surchow[kadj]
        out += _TEST % (label, df, stat, p)
    return out


def _summary(reg, betas, inf, *, tsls, nonspat_diag, spat_diag, regimes, compat):
    """spreg's legacy SUR / 3SLS report (``spreg.summary_output.SUR``)."""
    nreg = len(reg.regimes_set) if regimes else 1
    title = f"SUMMARY OF OUTPUT: {reg.title}\n"
    out = "REGRESSION\n----------\n" + title + "-" * (len(title) - 1) + "\n"
    out += "%-20s:%12s\n" % ("Data set", reg.name_ds)
    if hasattr(reg, "name_w"):
        out += "%-20s:%12s\n" % ("Weights matrix", reg.name_w)
    out += "%-20s:%12d                %-22s:%12d\n" % (
        "Number of Equations",
        reg.n_eq,
        "Number of Observations",
        reg.n,
    )
    if not tsls:
        out += "%-20s:%12.3f                %-22s:%12d\n" % (
            "Log likelihood (SUR)",
            reg.llik,
            "Number of Iterations",
            reg.niter,
        )
    out += "----------\n\n"
    mid = "Regimes variable: %s\n" % reg.name_regimes if regimes else ""
    for pos, eq in enumerate(reg.name_bigy):
        out += _equation_head(reg, pos, eq) + _COEF_HEAD
        out += _coef_rows(reg, betas, inf, eq, nreg) + _RULE
        if tsls:
            out += _instruments(reg, eq)
        out += mid
        if regimes:
            out += _chow_within(reg, eq, compat)
        out += "\n"
    if nonspat_diag and not tsls:
        out += "\nREGRESSION DIAGNOSTICS\n" + _TEST_HEAD
        for label, t in (
            ("LM test on Sigma", reg.lmtest),
            ("LR test on Sigma", reg.lrtest),
        ):
            out += _TEST % (label, t[1], t[0], t[2])
    if nonspat_diag and reg.surchow is not None:
        out += "\nOTHER DIAGNOSTICS - CHOW TEST BETWEEN EQUATIONS\n"
        out += " " * 32 + "VARIABLES         DF       VALUE           PROB\n"
        out += _surchow_rows(reg, tsls, nreg)
    if spat_diag and not tsls:
        out += "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
        out += "TEST                              DF       VALUE           PROB\n"
        for label, t in (
            ("Lagrange Multiplier (error)", reg.lmEtest),
            ("Lagrange Multiplier (lag)  ", reg.lmlagtest),
        ):
            out += _LM % (label, t[1], t[0], t[2])
    out += "\nERROR CORRELATION MATRIX\n"
    out += "".join("%12s" % f"EQUATION {i + 1}" for i in range(reg.n_eq)) + "\n"
    out += "".join("".join("%12.6f" % v for v in row) + "\n" for row in reg.corr)
    return out + _END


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


def _set_regimes(reg, regimes, name_regimes, n, k_check):
    """spreg's regime attributes; returns the regime index of each observation."""
    if len(regimes) != n:
        raise ValueError(f"regimes has {len(regimes)} values; expected {n}")
    reg.constant_regi = "many"
    reg.cols2regi = "all"
    reg.regime_err_sep = False
    reg.name_regimes = C.USER.set_name_ds(name_regimes)
    reg.regimes_set, index = R.regime_index(regimes)
    reg.regimes = regimes
    reg.nr = len(reg.regimes_set)
    for k in k_check:
        R.check_regimes(reg.regimes_set, n, k)
    return index


def _chow_regimes(reg, betas, kx, ke, compat: bool) -> dict:
    """Chow tests across regimes within each equation.

    The regime design of an equation is ``[X r_1, ..., X r_R, Y_e r_1, ...]``:
    the endogenous variables are regime variables placed after the exogenous
    ones (``kryd`` of :func:`~torchspreg.regimes.chow_test`). spreg passes
    ``kryd = 0`` (``compat``), which pairs the wrong coefficients when an
    equation has endogenous variables.
    """
    out, start = {}, 0
    for r in range(reg.n_eq):
        end = start + betas[r].shape[0]
        kryd = 0 if compat else ke[r]
        out[r] = R.chow_test(
            kx[r] + ke[r], 0, kryd, reg.nr, betas[r], reg.varb[start:end, start:end]
        )
        start = end
    return out


@attributes(
    (
        "bOLS bigK bigXX bigXy bigy device dtype ldetS0 ldetS1 n n_eq name_bigX "
        "name_bigy name_ds name_w olsE sig_ols"
    ),
    regimes=(
        "cols2regi constant_regi kf kr kryd name_regimes name_x_r nr regime_err_sep "
        "regimes regimes_set"
    ),
)
class SUR(BaseSUR):
    r"""Seemingly unrelated regressions, two-step or iterated, with diagnostics.

    The counterpart of ``spreg.SUR``: the same arguments, attributes and
    summary, with the cross products on ``device``.

    Parameters
    ----------
    bigy : list of str or dict
        Dependent variable of each equation: names in ``df`` (one name with
        ``space_id`` and ``time_id`` for a long panel, the splm format), or a
        dictionary of (n, 1) arrays or tensors.
    bigX : list of list of str or dict
        Explanatory variables of each equation: names in ``df`` (a constant is
        added), or a dictionary of arrays that include the constant.
    df : pandas.DataFrame, optional
        Data, required when ``bigy`` and ``bigX`` are lists.
    w : weights, optional
        Spatial weights for ``spat_diag`` (libpysal ``W`` or ``Graph``, SciPy
        sparse or a :class:`~torchspreg.WeightsOperator`); never densified.
    regimes : list or array, optional
        Regime of each observation; every coefficient varies by regime.
    nonspat_diag : bool
        LR and LM tests on the off-diagonal elements of Sigma.
    spat_diag : bool
        LM tests on spatial error and spatial lag dependence (needs ``w``).
    vm : bool
        Unused, as in spreg.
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
        Unit and period variables of the splm format.
    spreg_compat : bool
        Reproduce spreg's degrees of freedom of the global Chow test with
        regimes and its LM lag score (see Notes).
    device : str or torch.device, optional
        Device of the ``n``-length work (CPU by default; that of tensor input).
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
        LM tests on spatial error and lag dependence.
    surchow : list of tuple or None
        Chow test of each coefficient across equations (equal ``k`` only).
    chow_regimes : dict
        ``(joint, per-variable)`` Chow tests across regimes by equation. Only
        with ``regimes``.
    bigX : dict
        With regimes, spreg's ``n x (k R)`` regime design as a CSR array (the
        fit never forms it).
    title, summary : str
        spreg's title and legacy report.

    Notes
    -----
    The splm format works here; spreg's ``sur_dictxy`` fails on it
    (``dict.has_key``). spreg prints the global Chow test of every equation
    with the ``k`` of the last one; torchspreg uses each equation's
    (``spreg_compat=True`` keeps spreg's). spreg 1.8.3 and later compute the
    score of the LM lag test with a matrix product where the elementwise one
    is due (see :func:`~torchspreg.diagnostics_sur.surLMlag`); torchspreg
    gives spreg's documented value, ``spreg_compat=True`` spreg's current one.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> reg = SUR(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    ...     df=df, name_ds="NAT",
    ... )  # doctest: +SKIP
    >>> round(reg.lmtest[0], 3), round(reg.lrtest[0], 3)  # doctest: +SKIP
    (680.168, 768.385)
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
        vm=False,  # noqa: ARG002 (unused, as in spreg)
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
        spreg_compat=False,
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
            self.name_bigy = {r: f"dep_var_{r}" for r in range(n_eq)}
        if name_bigX is None:
            name_bigX = {
                r: [f"Constant_{r}"]
                + [f"var_{i + 1}_{r}" for i in range(bigX[r].shape[1] - 1)]
                for r in range(n_eq)
            }
        kx = [bigX[r].shape[1] for r in range(n_eq)]

        index, nr = None, 1
        if regimes is not None:
            index = _set_regimes(self, regimes, name_regimes, bigy[0].shape[0], kx)
            nr = self.nr
            self.name_x_r = name_bigX
            self.name_bigX = {
                r: _regime_names(name_bigX[r], self.regimes_set) for r in range(n_eq)
            }
            # spreg's Regimes_Frame leaves these from its last call
            self.kr, self.kf, self.kryd = kx[-1], 0, 0
        else:
            self.name_bigX = name_bigX

        self._fit_sur(
            bigy, bigX, iter, maxiter, epsilon, verbose, device, dtype, reg=index, nr=nr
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
            self.lmEtest, self.lmlagtest = self._spat_diag(
                w, sy, TX, E, YP, spreg_compat
            )
        else:
            self.lmEtest = self.lmlagtest = None
        self.surchow = (
            sur_chow(self.n_eq, self.bigK, self.bSUR, self.varb)
            if check_k(self.bigK)
            else None
        )

        self.title = "SEEMINGLY UNRELATED REGRESSIONS (SUR)"
        if regimes is not None:
            self.title += " - REGIMES"
            self.chow_regimes = _chow_regimes(
                self, self.bSUR, kx, [0] * n_eq, spreg_compat
            )
        self.summary = _summary(
            self,
            self.bSUR,
            self.sur_inf,
            tsls=False,
            nonspat_diag=nonspat_diag,
            spat_diag=spat_diag,
            regimes=regimes is not None,
            compat=spreg_compat,
        )

    def _spat_diag(self, w, sy, TX, E, YP, compat=False):
        """LM error and lag tests from one product of ``W`` with ``[E, Y, YP]``."""
        st, m = sy.st, self.n_eq
        op = _operator(w, self.n, device=st.device, dtype=st.dtype)
        with torch.no_grad():
            Y = torch.cat([st.column(i) for i in sy.iy], dim=1)
            WE, WY, WYP = spreg_matmat(op, torch.cat([E, Y, YP], dim=1)).split(m, dim=1)
            EWE, EWY, inner = _cross(E, WE), _cross(E, WY), _cross(WYP, WYP)
        XtWYP = np.vstack([st.cross_with(T, WYP) for T in TX])
        tr_ww, tr_wtw = op.trace_w2, op.trace_wtw
        lme = _lme(EWE, self.sig, tr_ww, tr_wtw, m)
        lmlag = _lmlag(
            EWY, inner, XtWYP, self.bigK, self.sig, self.varb, tr_ww, tr_wtw, m, compat
        )
        return lme, lmlag


@attributes(
    (
        "b2SLS bigK bigZ bigZHZH bigZHy bigy device dtype n n_eq name_bigX name_bigq "
        "name_bigy name_bigyend name_ds tslsE"
    ),
    regimes=(
        "cols2regi constant_regi kf kr kryd name_regimes name_x_r nr regime_err_sep "
        "regimes regimes_set"
    ),
)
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
    regimes : list or array, optional
        Regime of each observation; every coefficient varies by regime.
    nonspat_diag : bool
        Chow tests of the coefficients across equations.
    name_bigy, name_bigX, name_bigyend, name_bigq : dict, optional
        Variable names by equation.
    name_ds, name_regimes : str, optional
        Names of the data set and regimes variable.
    space_id, time_id : str or list of str, optional
        Unit and period variables of the splm format.
    spreg_compat : bool
        Reproduce spreg's Chow tests across regimes (see Notes).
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
        Chow tests across regimes by equation. Only with ``regimes``.
    title, summary : str
        spreg's title and legacy report.

    Notes
    -----
    With regimes, spreg's Chow tests within an equation pair the wrong
    coefficients when it has endogenous variables (it treats the regime
    design ``[X r_1, X r_2, Y_e r_1, Y_e r_2]`` as ``[X r_1, Y_e r_1, X r_2,
    Y_e r_2]``) and print the global test with the instruments' count as
    ``k``. torchspreg tests each variable against its own copy in the other
    regimes; ``spreg_compat=True`` reproduces spreg.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> reg = ThreeSLS(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    ...     [["RD80"], ["RD90"]], [["FP79"], ["FP89"]], df=df, name_ds="NAT",
    ... )  # doctest: +SKIP
    >>> reg.b3SLS[0].ravel().round(4)  # doctest: +SKIP
    array([6.9243, 1.4292, 0.0005, 3.5829])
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
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        lists = [bigy, bigX, bigyend, bigq]
        if _check_lists(lists, "bigy, bigX, bigyend and bigq"):
            (
                bigy,
                bigX,
                bigyend,
                bigq,
                name_bigy,
                name_bigX,
                name_bigyend,
                name_bigq,
            ) = _lists_to_dicts(df, lists, space_id, time_id, three_sls=True)
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.n_eq = n_eq = len(bigy)
        if name_bigy:
            self.name_bigy = name_bigy
        else:
            self.name_bigy = {r: f"dep_var_{r + 1}" for r in range(n_eq)}
        kx = [bigX[r].shape[1] for r in range(n_eq)]
        ke = [bigyend[r].shape[1] for r in range(n_eq)]
        if name_bigX is None:
            name_bigX = {
                r: [f"Constant_{r + 1}"]
                + [f"var_{i + 1}_{r + 1}" for i in range(kx[r] - 1)]
                for r in range(n_eq)
            }
        if name_bigyend is None:
            name_bigyend = {
                r: [f"end_{i + 1}_{r + 1}" for i in range(ke[r])] for r in range(n_eq)
            }
        if name_bigq is None:
            name_bigq = {
                r: [f"inst_{i + 1}_{r + 1}" for i in range(bigq[r].shape[1])]
                for r in range(n_eq)
            }

        index, nr = None, 1
        if regimes is not None:
            index = _set_regimes(self, regimes, name_regimes, bigy[0].shape[0], kx)
            nr, rs = self.nr, self.regimes_set
            self.name_x_r = {r: name_bigX[r] + name_bigyend[r] for r in range(n_eq)}
            self.name_bigX = {r: _regime_names(name_bigX[r], rs) for r in range(n_eq)}
            self.name_bigq = {r: _regime_names(name_bigq[r], rs) for r in range(n_eq)}
            self.name_bigyend = {
                r: _regime_names(name_bigyend[r], rs) for r in range(n_eq)
            }
            # spreg's Regimes_Frame leaves these from its last call (the
            # endogenous variables of the last equation, after its instruments)
            self.kr, self.kf, self.kryd = bigq[n_eq - 1].shape[1] + ke[-1], 0, ke[-1]
        else:
            self.name_bigX, self.name_bigq, self.name_bigyend = (
                name_bigX,
                name_bigq,
                name_bigyend,
            )

        self._fit_3sls(bigy, bigX, bigyend, bigq, device, dtype, reg=index, nr=nr)
        del self._system

        self.tsls_inf = sur_setp(self.b3SLS, self.varb)
        self.surchow = (
            sur_chow(self.n_eq, self.bigK, self.b3SLS, self.varb)
            if check_k(self.bigK)
            else None
        )

        self.title = "THREE STAGE LEAST SQUARES (3SLS)"
        if regimes is not None:
            self.title += " - REGIMES"
            self.chow_regimes = _chow_regimes(self, self.b3SLS, kx, ke, spreg_compat)
        self.summary = _summary(
            self,
            self.b3SLS,
            self.tsls_inf,
            tsls=True,
            nonspat_diag=nonspat_diag,
            spat_diag=False,
            regimes=regimes is not None,
            compat=spreg_compat,
        )
