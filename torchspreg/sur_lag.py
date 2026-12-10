# The report keeps spreg's %-format strings verbatim, for identical summaries.
# ruff: noqa: UP031
r"""Spatial lag SUR by three-stage least squares (``spreg.sur_lag``).

:class:`SURlagIV` is the counterpart of ``spreg.SURlagIV`` (Kelejian and
Prucha 2004; Anselin 2016): each equation

.. math::

    y_r = X_r \beta_r + Y_{er} \gamma_r + \rho_r W y_r + \varepsilon_r

is fitted by 3SLS with :math:`W y_r` (and any :math:`Y_{er}`) instrumented by
:math:`[Q_r, W X_r, \dots, W^l X_r, W Q_r, \dots, W^l Q_r]`, plus
:func:`~torchspreg.diagnostics_sur.sur_joinrho`, the Wald test that every
:math:`\rho_r` is zero.

The spatial lags cost one product of a :class:`~torchspreg.WeightsOperator`
per lag order with the columns of all equations side by side (SciPy's kernel
for CPU float64 sparse weights, as spreg), then the 3SLS of
:class:`~torchspreg.BaseThreeSLS` on one streamed Gram matrix. Nothing
``n x n`` is formed.

With ``regimes`` every coefficient varies by regime; :math:`\rho_r` too with
``regime_lag_sep=True``. As spreg, the lagged instruments are
:math:`W` times the regime design of :math:`X_r` without its first column.
"""

from __future__ import annotations

import numpy as np
import numpy.linalg as la
import scipy.sparse as sp
import torch

from . import _spreg_compat as C  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64
from .diagnostics_sur import _operator, _wald, sur_chow, sur_joinrho, sur_setp
from .operators import spreg_matmat
from .sur import (
    _TEST,
    _TEST_HEAD,
    _attr,
    _check_keys,
    _device_of,
    _inv,
    _regime_names,
    _set_regimes,
    _summary,
    _System,
)
from .sur_utils import (
    _as_2d,
    _Stack,
    _sur_est,
    _to_tensor,
    check_k,
    regime_csr,
    sur_corr,
    sur_dictxy,
    sur_dictZ,
)

__all__ = ["SURlagIV"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.sur_lag.SURlagIV (SURlagIV)": (
        "torchspreg.sur_lag.SURlagIV: Wy and the W^l X, W^l Q instruments from "
        "one product of the WeightsOperator per lag order for all equations "
        "(spreg_matmat), then 3SLS on one streamed Gram; regimes and "
        "bigyend together run (spreg fails)"
    ),
    "spreg.sur_lag._get_spatial_lag (SURlagIV)": (
        "sur_lag.SURlagIV._fit: Wy of every equation in one product"
    ),
    "spreg.summary_output.SUR with tsls and joinrho (SURlagIV)": (
        "sur_lag._report: sur._summary plus the joinrho and Chow rows, same "
        "text; also with a common rho and regimes (spreg's report fails)"
    ),
    "spreg.diagnostics_sur.sur_joinrho with regime_lag_sep (SURlagIV)": (
        "sur_lag._joinrho: every regime's rho (spreg: the last regime's only; "
        "spreg_compat=True keeps it)"
    ),
    "spreg.regimes._chow_run (SURlagIV)": (
        "torchspreg.regimes.chow_test with kryd for the regime endogenous "
        "variables and rho (spreg's 0 pairs the wrong coefficients; "
        "spreg_compat=True keeps it)"
    ),
    "spreg.sur_lag names of bigyend, bigq (SURlagIV)": (
        "the given names are kept (spreg replaces them with end_i_r, inst_i_r; "
        "spreg_compat=True keeps that)"
    ),
}


def _lists_to_dicts(df, bigy, bigX, bigyend, bigq):  # noqa: N803
    """spreg's list input: names in ``df``; ``bigyend``/``bigq`` may be None."""
    args = [bigy, bigX, bigyend, bigq]
    if not any(isinstance(a, list) for a in args):
        return None
    ok = isinstance(bigy, list) and isinstance(bigX, list)
    ok = ok and all(a is None or isinstance(a, list) for a in (bigyend, bigq))
    what = "bigy, bigX, bigyend (if provided) and bigq (if provided)"
    if not ok:
        raise ValueError(f"Error: {what} must be all lists or all dictionaries")
    if len({len(a) for a in args if a is not None}) != 1:
        raise ValueError(f"Error: {what} must have the same number of elements")
    if df is None:
        raise ValueError(f"Error: df argument is required if {what} are lists")
    bigy, bigX, name_bigy, name_bigX = sur_dictxy(df, bigy, bigX)
    bigyend, name_bigyend = sur_dictZ(df, bigyend) if bigyend else (None, None)
    bigq, name_bigq = sur_dictZ(df, bigq) if bigq else (None, None)
    return bigy, bigX, bigyend, bigq, name_bigy, name_bigX, name_bigyend, name_bigq


def _lag_names(names, w_lags):
    """spreg's names of the lagged instruments: ``W_x``, ``WW_x``, ..."""
    return [f"{'W' * (j + 1)}_{nm}" for j in range(w_lags) for nm in names]


def _hstack(parts):
    """``[parts]`` as NumPy, or CSR when any part is sparse (spreg's types)."""
    parts = [p for p in parts if p is not None and p.shape[1]]
    if any(sp.issparse(p) for p in parts):
        return sp.hstack(parts, format="csr")
    return np.hstack(parts)


@attributes(
    (
        "b2SLS bigK bigZ bigZHZH bigZHy bigy device dtype n n_eq name_bigX name_bigq "
        "name_bigy name_bigyend name_ds name_w tslsE w"
    ),
    regimes=(
        "cols2regi constant_regi kf kr kryd name_regimes name_x_r nr regime_err_sep "
        "regimes regimes_set"
    ),
)
class SURlagIV:
    r"""Spatial lag SUR by IV / 3SLS, with diagnostics (``spreg.SURlagIV``).

    Parameters
    ----------
    bigy : list of str or dict
        Dependent variable of each equation: names in ``df``, or a dictionary
        of (n, 1) arrays or tensors.
    bigX : list of list of str or dict
        Exogenous variables (a constant is added to names; arrays include it).
    bigyend, bigq : list of list of str or dict, optional
        Other endogenous variables and their external instruments.
    w : weights
        libpysal ``W`` or ``Graph``, SciPy sparse or a
        :class:`~torchspreg.WeightsOperator`; never densified.
    df : pandas.DataFrame, optional
        Data, required with list input.
    regimes : list or array, optional
        Regime of each observation; every coefficient varies by regime.
    vm : bool
        Unused, as in spreg.
    regime_lag_sep : bool
        With regimes, a :math:`\rho_r` per regime.
    w_lags : int
        Orders of :math:`W^l X` (and :math:`W^l Q`) instruments.
    lag_q : bool
        Also lag the external instruments.
    nonspat_diag : bool
        Chow tests of the coefficients across equations.
    spat_diag : bool
        :func:`~torchspreg.diagnostics_sur.sur_joinrho`.
    name_bigy, name_bigX, name_bigyend, name_bigq : dict, optional
        Variable names by equation.
    name_ds, name_w, name_regimes : str, optional
        Names of the data set, weights and regimes variable.
    spreg_compat : bool
        Reproduce spreg's defects (see Notes).
    device, dtype
        Device and floating dtype of the ``n``-length work (CPU float64 by
        default; that of tensor input).

    Attributes
    ----------
    b3SLS, varb, sig, corr, bigE
        See :class:`~torchspreg.BaseThreeSLS` (also ``b2SLS``, ``tslsE``,
        ``bigZ``, ``bigZHZH``, ``bigZHy``, ``bigK``, ``n``, ``n_eq``).
    bigyend, bigq : dict
        Only with ``bigyend`` / ``bigq`` given: the endogenous variables with
        :math:`Wy_r` and the full instruments, as spreg.
    tsls_inf : dict
        Standard error, z value and p-value by equation.
    joinrho : tuple or None
        ``(statistic, df, p-value)`` of the joint test on the :math:`\rho_r`.
    surchow : list of tuple or None
        Chow test of each coefficient across equations (equal ``k`` only).
    chow_regimes : dict
        ``(joint, per-variable)`` Chow tests by equation. Only with
        ``regimes``.
    title, summary : str
        spreg's title and legacy report.

    Notes
    -----
    Corrected by default; ``spreg_compat=True`` reproduces spreg:

    - names of ``bigyend`` and ``bigq``: spreg replaces them with
      ``end_i_r`` and ``inst_i_r``, even when given;
    - ``regime_lag_sep=True``: spreg's ``joinrho`` tests only the last
      regime's :math:`\rho_r`; torchspreg tests all ``n_eq x n_regimes``;
    - Chow tests within an equation: spreg pairs the wrong coefficients when
      the regime endogenous variables (or :math:`\rho_r`) follow the
      exogenous ones, as in :class:`~torchspreg.ThreeSLS`.

    spreg fails with regimes and ``bigyend`` (it stacks sparse and dense
    arrays) and in the report with a common :math:`\rho_r`; both run here.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> from libpysal.graph import Graph
    >>> df = gpd.read_file(libpysal.examples.get_path("NAT.shp"))  # doctest: +SKIP
    >>> w = Graph.build_contiguity(df, rook=False).transform("r")  # doctest: +SKIP
    >>> reg = SURlagIV(
    ...     ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    ...     [["RD80"], ["RD90"]], [["FP79"], ["FP89"]], w=w, df=df,
    ...     spat_diag=True,
    ... )  # doctest: +SKIP
    >>> reg.b3SLS[1].ravel().round(4)  # doctest: +SKIP
    array([ 5.611 ,  1.3872, -0.1551,  3.1884,  0.2583])

    Dictionary input on a raster:

    >>> import numpy as np
    >>> from torchspreg import RasterWeights
    >>> w = RasterWeights(np.ones((20, 20), bool), "rook")
    >>> rng = np.random.default_rng(0)
    >>> X = {r: np.c_[np.ones(400), rng.normal(size=(400, 2))] for r in range(2)}
    >>> y = {r: X[r] @ [[1], [1], [-1]] + rng.normal(size=(400, 1)) for r in (0, 1)}
    >>> reg = SURlagIV(y, X, w=w, spat_diag=True)
    >>> reg.name_bigq[0], reg.joinrho[1]
    (['W_var_1_1', 'W_var_2_1'], 2)
    """

    def __init__(  # noqa: PLR0912, PLR0913, PLR0915
        self,
        bigy,
        bigX,  # noqa: N803
        bigyend=None,
        bigq=None,
        w=None,
        df=None,
        regimes=None,
        vm=False,  # noqa: ARG002 (unused, as in spreg)
        regime_lag_sep=False,
        w_lags=1,
        lag_q=True,
        nonspat_diag=True,
        spat_diag=False,
        name_bigy=None,
        name_bigX=None,  # noqa: N803
        name_bigyend=None,
        name_bigq=None,
        name_ds=None,
        name_w=None,
        name_regimes=None,
        *,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        lists = _lists_to_dicts(df, bigy, bigX, bigyend, bigq)
        if lists is not None:
            bigy, bigX, bigyend, bigq = lists[:4]
            name_bigy, name_bigX = lists[4:6]
            name_bigyend = lists[6] if name_bigyend is None else name_bigyend
            name_bigq = lists[7] if name_bigq is None else name_bigq
        if w is None:
            raise ValueError("Spatial weights required for SUR-Lag")
        if bigyend is not None and bigq is None:
            raise ValueError("Instruments needed when endogenous variables")
        if int(w_lags) < 1:
            raise ValueError("Lag order must be 1 or higher")
        w_lags = int(w_lags)
        self.name_ds = C.USER.set_name_ds(name_ds)
        self.n_eq = n_eq = _check_keys(
            bigy, bigX, *(d for d in (bigyend, bigq) if d is not None)
        )
        self.w = w
        self.name_w = C.name_w(name_w, w)
        self.name_bigy = name_bigy or {r: f"dep_var_{r + 1}" for r in range(n_eq)}
        kx = [bigX[r].shape[1] for r in range(n_eq)]
        ke = [0 if bigyend is None else bigyend[r].shape[1] for r in range(n_eq)]
        kq = [0 if bigq is None else bigq[r].shape[1] for r in range(n_eq)]
        if name_bigX is None:
            name_bigX = {
                r: [f"Constant_{r + 1}"]
                + [f"var_{i + 1}_{r + 1}" for i in range(kx[r] - 1)]
                for r in range(n_eq)
            }
        if name_bigyend is None or bigyend is None or spreg_compat:
            name_bigyend = {
                r: [f"end_{i + 1}_{r + 1}" for i in range(ke[r])] for r in range(n_eq)
            }
        if name_bigq is None or bigq is None or spreg_compat:
            name_bigq = {
                r: [f"inst_{i + 1}_{r + 1}" for i in range(kq[r])] for r in range(n_eq)
            }
        name_bigyend = {r: list(name_bigyend.get(r, [])) for r in range(n_eq)}
        name_bigq = {r: list(name_bigq.get(r, [])) for r in range(n_eq)}
        for what, names, k in (
            ("name_bigyend", name_bigyend, ke),
            ("name_bigq", name_bigq, kq),
        ):
            if any(len(names[r]) != k[r] for r in range(n_eq)):
                raise ValueError(f"{what} must name every column of each equation")
        wy = {r: f"W_{self.name_bigy[r]}" for r in range(n_eq)}
        sep = bool(regime_lag_sep) and regimes is not None

        index, nr = None, 1
        if regimes is not None:
            n = _as_2d(bigy[0], "bigy[0]").shape[0]
            index = _set_regimes(self, regimes, name_regimes, n, kx)
            nr, rs = self.nr, self.regimes_set
            ends = {r: name_bigyend[r] + [wy[r]] * sep for r in range(n_eq)}
            self.name_x_r = {r: list(name_bigX[r]) + ends[r] for r in range(n_eq)}
            self.name_bigX = {r: _regime_names(name_bigX[r], rs) for r in range(n_eq)}
            self.name_bigq = {r: _regime_names(name_bigq[r], rs) for r in range(n_eq)}
            self.name_bigyend = {
                r: _regime_names(ends[r], rs) + [wy[r]] * (not sep) for r in range(n_eq)
            }
            # spreg's Regimes_Frame leaves these from the last equation's calls
            ke_last = ke[-1] + sep
            self.kr = (kq[-1] if bigq is not None else kx[-1]) + ke_last
            self.kf, self.kryd = 0, ke_last
        else:
            self.name_bigX = name_bigX
            self.name_bigq = name_bigq
            self.name_bigyend = {r: name_bigyend[r] + [wy[r]] for r in range(n_eq)}
        for r in range(n_eq):  # lagged instruments, spreg's order and names
            lagged = _lag_names(self.name_bigX[r][1:], w_lags)
            if bigq is not None and lag_q:
                lagged += _lag_names(self.name_bigq[r], w_lags)
            self.name_bigq[r] = self.name_bigq[r] + lagged

        self._fit(
            bigy, bigX, bigyend, bigq, w, w_lags, lag_q, sep, index, nr, device, dtype
        )

        self.tsls_inf = sur_setp(self.b3SLS, self.varb)
        if not spat_diag:
            self.joinrho = None
        elif sep and not spreg_compat:
            self.joinrho = _joinrho(self, ke, nr)
        else:
            self.joinrho = sur_joinrho(self.n_eq, self.bigK, self.b3SLS, self.varb)
        self.surchow = (
            sur_chow(self.n_eq, self.bigK, self.b3SLS, self.varb)
            if check_k(self.bigK)
            else None
        )
        self.title = "SEEMINGLY UNRELATED REGRESSIONS (SUR) - SPATIAL LAG MODEL"
        if regimes is not None:
            self.title = "SUR - SPATIAL LAG MODEL - REGIMES"
            self.chow_regimes = _chow_regimes(self, kx, ke, sep, spreg_compat)
        self.summary = _report(
            self,
            nonspat_diag=nonspat_diag,
            spat_diag=spat_diag,
            regimes=regimes is not None,
            compat=spreg_compat,
            order=_display_order(self, kx, ke, nr, sep, regimes is not None),
        )

    def _fit(
        self, bigy, bigX, bigyend, bigq, w, w_lags, lag_q, sep, index, nr, device, dtype
    ):  # noqa: N803, PLR0913
        """Spatial lags on the device, then 3SLS on one streamed Gram."""
        n_eq = self.n_eq
        device, dtype = _device_of(bigy, device, dtype)
        X = [_as_2d(bigX[r], f"bigX[{r}]") for r in range(n_eq)]
        Y = [_as_2d(bigy[r], f"bigy[{r}]") for r in range(n_eq)]
        E = (
            None
            if bigyend is None
            else [_as_2d(bigyend[r], "bigyend") for r in range(n_eq)]
        )
        Q = None if bigq is None else [_as_2d(bigq[r], "bigq") for r in range(n_eq)]
        if any(y.shape[1] != 1 for y in Y):
            raise ValueError("each bigy[r] must be a single column")
        n = Y[0].shape[0]
        op = _operator(w, n, device=device, dtype=dtype)

        def dev(a):
            return _to_tensor(a, op.device, op.dtype)

        with torch.no_grad():
            WY = spreg_matmat(op, torch.cat([dev(y) for y in Y], dim=1))
            if index is None:
                regi = lambda t: t  # noqa: E731
            else:
                code = torch.as_tensor(np.asarray(index), device=op.device)
                masks = [(code == j).to(op.dtype)[:, None] for j in range(nr)]
                regi = lambda t: torch.cat([t * m for m in masks], dim=1)  # noqa: E731
            # W^l of [X_1 (regime design) without its first column, ..., Q_1, ...]
            base = [regi(dev(x))[:, 1:] for x in X]
            if Q is not None and lag_q:
                base += [regi(dev(q)) for q in Q]
            sizes = [b.shape[1] for b in base]
            cur, lags = torch.cat(base, dim=1), []
            for _ in range(w_lags):
                cur = spreg_matmat(op, cur)
                lags.append(cur.split(sizes, dim=1))
            WL = [
                torch.cat(
                    [lag[r] for lag in lags]
                    + [lag[n_eq + r] for lag in lags if len(lag) > n_eq],
                    dim=1,
                )
                for r in range(n_eq)
            ]

        st = _Stack(device, dtype, regimes=index, nr=nr)
        none = np.arange(0)
        ix, ie, iw, iq, il = [], [], [], [], []
        for r in range(n_eq):
            ix.append(st.add(X[r], f"bigX[{r}]"))
            ie.append(none if E is None else st.add(E[r], f"bigyend[{r}]"))
            iw.append(st.add(WY[:, r : r + 1]))
            iq.append(none if Q is None else st.add(Q[r], f"bigq[{r}]"))
            il.append(st.add(WL[r]))
        iy = [st.add(Y[r], f"bigy[{r}]") for r in range(n_eq)]
        st.finish()
        sy = _System(st, iy, n)
        rg = index is not None
        TX, TZ, TZhat = [], [], []
        for r in range(n_eq):
            TX.append(st.design([ix[r]], rg))
            if sep:  # [Y_e, Wy] per regime
                TE = st.design([np.concatenate([ie[r], iw[r]])], rg)
            else:  # Y_e per regime, then a common Wy
                TE = np.concatenate(
                    [st.design([ie[r]], rg), st.design([iw[r]])], axis=2
                )
            TH = np.concatenate(
                [TX[r], st.design([iq[r]], rg), st.design([il[r]])], axis=2
            )
            hthi = _inv(
                st.cross(TH, TH),
                "ERROR: singular cross product matrix, check instruments",
            )
            TZ.append(np.concatenate([TX[r], TE], axis=2))
            TZhat.append(
                np.concatenate([TX[r], TH @ (hthi @ st.cross(TH, TE))], axis=2)
            )

        self.bigy = {r: _attr(bigy[r], "bigy") for r in range(n_eq)}
        self.n = n
        wy = as_cpu64(WY)
        wl = [as_cpu64(t) for t in WL]
        csr = (lambda a: regime_csr(a, index, nr)) if rg else (lambda a: a)
        dense = lambda a: a.toarray() if sp.issparse(a) else a  # noqa: E731
        endog = {}
        for r in range(n_eq):
            e = None if E is None else dense(_attr(bigyend[r], "bigyend"))
            if sep:
                endog[r] = csr(np.hstack([a for a in (e, wy[:, [r]]) if a is not None]))
            else:
                endog[r] = _hstack([None if e is None else csr(e), wy[:, [r]]])
        self.bigZ = {
            r: _hstack([csr(dense(_attr(bigX[r], "bigX"))), endog[r]])
            for r in range(n_eq)
        }
        if bigyend is not None:
            self.bigyend = endog
        if bigq is not None:
            self.bigq = {
                r: _hstack([csr(dense(_attr(bigq[r], "bigq"))), wl[r]])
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


def _rho_positions(reg, ke, nr) -> list:
    """Positions of the :math:`\\rho_r` in the stacked coefficients
    (``regime_lag_sep``: ``[X r_1, ..., X r_R, Y_e r_1, rho r_1, ...]``)."""
    out, start = [], 0
    for r in range(reg.n_eq):
        kxr = int(reg.bigK[r, 0]) - nr * (ke[r] + 1)
        out += [start + kxr + j * (ke[r] + 1) + ke[r] for j in range(nr)]
        start += int(reg.bigK[r, 0])
    return out


def _joinrho(reg, ke, nr):
    """Wald test that every :math:`\\rho_r` of every regime is zero."""
    pos = _rho_positions(reg, ke, nr)
    R = np.zeros((len(pos), reg.varb.shape[0]))
    R[np.arange(len(pos)), pos] = 1.0
    b = np.vstack([reg.b3SLS[r] for r in range(reg.n_eq)])
    stat, p = _wald(b, R, reg.varb)
    return (stat, len(pos), p)


def _chow_regimes(reg, kx, ke, sep, compat):
    """Chow tests across regimes within each equation.

    The design is ``[X r_1, ..., X r_R, Y_d r_1, ..., Y_d r_R]`` with
    ``Y_d = [Y_e, Wy]`` (``sep``) or ``Y_e`` followed by a common ``Wy``.
    spreg passes ``kryd = 0`` (``compat``).
    """
    from . import regimes as R  # noqa: N812

    out, start = {}, 0
    for r in range(reg.n_eq):
        end = start + reg.b3SLS[r].shape[0]
        kryd = 0 if compat else ke[r] + sep
        out[r] = R.chow_test(
            kx[r] + ke[r] + sep,
            int(not sep),
            kryd,
            reg.nr,
            reg.b3SLS[r],
            reg.varb[start:end, start:end],
        )
        start = end
    return out


def _display_order(reg, kx, ke, nr, sep, regimes) -> list:
    """Coefficient positions in the report's order: per regime the exogenous
    then the endogenous variables, a common :math:`\\rho_r` last."""
    if not regimes:
        return list(range(int(reg.bigK[0, 0])))
    kd = ke[0] + sep
    kxr = kx[0] * nr
    order = []
    for j in range(nr):
        order += list(range(j * kx[0], (j + 1) * kx[0]))
        order += list(range(kxr + j * kd, kxr + (j + 1) * kd))
    if not sep:
        order.append(kxr + nr * kd)
    return order


def _report(reg, *, nonspat_diag, spat_diag, regimes, compat, order) -> str:
    """spreg's legacy report (``summary_output.SUR`` with ``tsls``, no ML)."""
    text = _summary(
        reg,
        reg.b3SLS,
        reg.tsls_inf,
        tsls=True,
        nonspat_diag=False,
        spat_diag=False,
        regimes=regimes,
        compat=compat,
    )
    head, sep, tail = text.partition("\nERROR CORRELATION MATRIX\n")
    diag = ""
    if spat_diag and reg.joinrho is not None:
        stat, df, p = reg.joinrho
        diag += "\nREGRESSION DIAGNOSTICS\n" + _TEST_HEAD
        diag += _TEST % ("Joint significance (rho)", df, stat, p)
    if nonspat_diag and reg.surchow is not None:
        diag += "\nOTHER DIAGNOSTICS - CHOW TEST BETWEEN EQUATIONS\n"
        diag += " " * 32 + "VARIABLES         DF       VALUE           PROB\n"
        names = {r: reg.name_bigX[r] + reg.name_bigyend[r] for r in range(reg.n_eq)}
        for pos in order:
            label = "".join(f"{names[r][pos]}, " for r in range(reg.n_eq))
            label = label[:38] + "..." if len(label) > 42 else label[:-2]
            stat, df, p = reg.surchow[pos]
            diag += _TEST % (label, df, stat, p)
    return head + diag + sep + tail
