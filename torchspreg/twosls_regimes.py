r"""Two-stage least squares with spatial regimes (``spreg.twosls_regimes``).

:class:`TSLS_Regimes` mirrors ``spreg.TSLS_Regimes``, including two-step
optimal GMM (``robust="ogmm"``, Hansen 1982). The regime design stays implicit
(:class:`~torchspreg.regimes.RegimeDesign`): one pass over the base columns
``A = [1, x, yend, q]`` gives the per-regime Grams :math:`A_r'A_r` and
:math:`A_r'y`, from which :math:`H'H`, :math:`Z'H` and :math:`H'y` of the
expanded ``n x (k R)`` design are assembled in float64 on the CPU.

=====================  ===================================================
Quantity               Computation
=====================  ===================================================
2SLS                   segment Grams of ``[A, y]``
White, OGMM ``S``      segment Gram of :math:`A \circ u`
HAC                    kernel-weighted Gram per regime pair, over the
                       non-zeros of ``K``
Anselin-Kelejian       one product :math:`W'u` and the segment sums of
                       :math:`Z \circ W'u`
=====================  ===================================================

Nothing ``n x n`` is formed. The expanded ``x``, ``z``, ``h``, ``q`` and
``yend`` attributes are sparse with ``n p`` non-zeros, as in spreg.

Differences from spreg (``spreg_compat=False``, the default):

- the Chow test restricts the right coefficients when a global exogenous
  variable precedes regime endogenous ones (spreg's
  :func:`~torchspreg.regimes.buildR1var` assumes globals come last);
- after OGMM in one pooled regression, ``utu``, ``sig2n``, ``sig2n_k``,
  ``sig2`` and the AK test use the OGMM residuals (spreg keeps ``utu`` of the
  2SLS residuals in its cache and sets ``sig2`` to False).

``spreg_compat=True`` reproduces both. In all modes ``vm`` is kept for separate
regressions with ``spat_diag`` (spreg drops it) and ``TSLS(regimes=...)``
passes ``slx_vars`` on (spreg drops it).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import chi2

from . import _spreg_compat as C  # noqa: N812
from . import regimes as R  # noqa: N812
from ._attrdoc import attributes
from ._config import as_cpu64, resolve_device_dtype, to_device
from .operators import _acc_dtype
from .robust import KernelWeights, as_kernel, check_robust
from .twosls import BaseTSLS, _ak_summary, _slx

__all__ = ["RegimeTSLSFit", "TSLS_Regimes", "regime_tsls"]

#: spreg helpers this module reimplements: spreg name -> how torchspreg does
#: it. Collected into :data:`torchspreg._spreg_compat.REIMPLEMENTED`.
_REIMPLEMENTED: dict[str, str] = {
    "spreg.twosls_regimes.TSLS_Regimes": (
        "torchspreg.twosls_regimes.regime_tsls: H'H, Z'H and H'y assembled from "
        "segment Grams of [1, x, yend, q], no n x (k R) design in the fit"
    ),
    "spreg.twosls_regimes._optimal_weight": (
        "twosls_regimes._ogmm: S = (H u)'(H u) as one segment Gram"
    ),
    "spreg.robust.robust_vm (TSLS_Regimes)": (
        "twosls_regimes.regime_tsls: White from a segment Gram of A u; HAC from "
        "kernel-weighted Grams per regime pair over the non-zeros of K"
    ),
    "spreg.regimes.Chow (TSLS_Regimes)": (
        "twosls_regimes._chow: restrictions located by the design columns "
        "(spreg's buildR1var is wrong with kryd > 0 and a global exogenous "
        "variable; spreg_compat=True keeps spreg's)"
    ),
    "spreg.diagnostics_sp.akTest (TSLS_Regimes)": (
        "RegimeTSLSFit.ak_test: u'WZ from one product W'u and segment sums"
    ),
}

_CHUNK = 1 << 22  # elements per streamed block (32 MB in float64)
_OGMM_WARN = "Residuals treated as homoskedastic for the purpose of diagnostics."


# ===========================================================================
# assembly of the implicit design
# ===========================================================================
def _active(cols: np.ndarray, nr: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per regime: positions of its (regime and global) coefficients and columns."""
    j, r = cols[:, 0], cols[:, 1]
    glob = np.flatnonzero(r < 0)
    out = []
    for k in range(nr):
        pos = np.concatenate([np.flatnonzero(r == k), glob])
        out.append((pos, j[pos]))
    return out


def _assemble(G, cols_a, cols_b, nr: int, pairs=None) -> np.ndarray:
    """``A_a' D A_b`` of the expanded designs from per-regime (or regime-pair) blocks.

    ``G[k]`` is the block of regime ``k`` (or of the pair ``pairs[k] = (r, s)``)
    over the base columns; coefficient ``c`` of a design takes base column
    ``cols[c, 0]`` in regime ``cols[c, 1]`` (``-1``: every regime).
    """
    ta, tb = _active(cols_a, nr), _active(cols_b, nr)
    out = np.zeros((len(cols_a), len(cols_b)))
    if pairs is None:
        pairs = [(k, k) for k in range(nr)]
    for k, (r, s) in enumerate(pairs):
        (pa, ja), (pb, jb) = ta[r], tb[s]
        out[np.ix_(pa, pb)] += G[k][np.ix_(ja, jb)]
    return out


def _assemble_vec(V, cols, nr: int) -> np.ndarray:
    """``A' v`` of an expanded design from the per-regime ``A_r' v_r`` (``V[k]``)."""
    out = np.zeros(len(cols))
    for k, (pos, j) in enumerate(_active(cols, nr)):
        out[pos] += V[k][j]
    return out


def _expand_csr(B: np.ndarray, index: np.ndarray, cols: np.ndarray, nr: int):
    """The expanded design as a CSR array (one non-zero per row and base column)."""
    j, r = cols[:, 0], cols[:, 1]
    used = np.unique(j)
    pos = np.empty((nr, used.size), dtype=np.int64)
    for t, jj in enumerate(used):
        c = np.flatnonzero(j == jj)
        if r[c[0]] < 0:
            pos[:, t] = c[0]
        else:
            pos[r[c], t] = c
    order = np.argsort(pos, axis=1)
    pos = np.take_along_axis(pos, order, 1)
    jcol = used[order]
    n, p = B.shape[0], used.size
    data = B[np.arange(n)[:, None], jcol[index]]
    return sp.csr_array(
        (data.ravel(), pos[index].ravel(), np.arange(0, n * p + 1, p)),
        shape=(n, len(cols)),
    )


def _make_design(index, tags, k, constant_regi, cols2regi, name_x, k_yend, name_yend):
    """A :class:`~torchspreg.regimes.RegimeDesign` from an integer regime index.

    Avoids a second ``np.unique`` over the (possibly object) labels.
    """
    d = R.RegimeDesign(
        index,
        k=k,
        constant_regi=constant_regi,
        cols2regi=cols2regi,
        name_x=name_x,
        k_yend=k_yend,
        name_yend=name_yend,
        regimes_set=list(range(len(tags))),
    )
    tags = list(tags)
    if tags != d.regimes_set:
        d.regimes_set = tags
        all_ = isinstance(cols2regi, str) and cols2regi == "all"
        c2r = [True] * (k + k_yend) if all_ else [bool(c) for c in cols2regi]
        const = bool(constant_regi)
        cx = ([constant_regi == "many"] if const else []) + c2r[:k]
        xt = (["o"] if const else []) + ["x"] * k
        d.name_x, d.x_types, d.x_rlist = R.set_name_x_regimes(
            name_x, constant_regi, cx, tags, xt, rlist=True
        )
        if k_yend:
            d.name_yend, d.yend_types, d.yend_rlist = R.set_name_x_regimes(
                name_yend, None, c2r[k:], tags, ["yend"] * k_yend, rlist=True
            )
    return d


def _rmatmat(op, X: torch.Tensor) -> torch.Tensor:
    """``W' X``; SciPy's CSR kernel for CPU float64 sparse weights (as spreg)."""
    csr = getattr(op, "_csr", None)
    if csr is not None and X.device.type == "cpu" and X.dtype == torch.float64:
        return torch.from_numpy(np.asarray(csr.T @ X.numpy()))
    return op.rmatmat(X)


def _inv(a: np.ndarray, message: str) -> np.ndarray:
    try:
        return np.linalg.inv(a)
    except np.linalg.LinAlgError as err:
        raise np.linalg.LinAlgError(message) from err


def _pair_gram(AU: torch.Tensor, idx: torch.Tensor, nr: int, K: KernelWeights):
    r"""Kernel-weighted Gram of ``AU`` for each pair of regimes linked by ``K``.

    Streams over the non-zeros of ``K``; returns ``(T, pairs)`` with ``T`` of
    shape ``(P, p, p)`` (float64) and ``pairs`` the ``P`` pairs ``(r, s)``.
    """
    dev = AU.device
    coo = K.sparse.tocoo()
    rows = torch.from_numpy(coo.row.astype(np.int64)).to(dev)
    cols = torch.from_numpy(coo.col.astype(np.int64)).to(dev)
    acc = _acc_dtype(dev)
    vals = to_device(torch.from_numpy(np.asarray(coo.data, np.float64)), dev, acc)
    pid = idx[rows] * nr + idx[cols]
    uniq, inv = torch.unique(pid, return_inverse=True)
    P, p = uniq.numel(), AU.shape[1]
    T = np.zeros((P, p * p))
    step = max(1, _CHUNK // (p * p))
    with torch.no_grad():
        for s in range(0, rows.numel(), step):
            e = slice(s, s + step)
            a, b = AU[rows[e]].to(acc), AU[cols[e]].to(acc)
            prod = (vals[e, None, None] * a[:, :, None] * b[:, None, :]).reshape(
                -1, p * p
            )
            out = torch.zeros(P, p * p, device=dev, dtype=acc)
            T += as_cpu64(out.index_add_(0, inv[e], prod))
    u = uniq.cpu().numpy()
    return T.reshape(P, p, p), list(
        zip((u // nr).tolist(), (u % nr).tolist(), strict=True)
    )


# ===========================================================================
# the fit
# ===========================================================================
@dataclass
class _Regime:
    """One regime's 2SLS (or OGMM) fit, for separate regressions."""

    betas: np.ndarray
    vm: np.ndarray | None
    varb: np.ndarray
    zthhthi: np.ndarray
    hth: np.ndarray
    hthi: np.ndarray
    htz: np.ndarray
    sig2: float
    utu_first: float
    ids: np.ndarray


@dataclass
class RegimeTSLSFit:
    """2SLS with regimes (``spreg.TSLS_Regimes`` without names or diagnostics).

    Attributes
    ----------
    betas : numpy.ndarray, shape (K, 1)
        Coefficients in spreg's order.
    vm : numpy.ndarray, shape (K, K)
        Their covariance; block diagonal for separate regressions.
    u, predy : numpy.ndarray, shape (n, 1)
        Residuals and predicted values.
    varb, hth, hthi, htz, zthhthi : numpy.ndarray
        spreg's 2SLS matrices of the expanded design (``varb`` is the one the
        AK test uses, also for separate regressions).
    sig2 : float or numpy.ndarray
        Error variance (one per regime for separate regressions).
    utu_first : float
        ``u'u`` of the 2SLS residuals (differs from ``u'u`` after OGMM).
    n, k, l, kstar : int
        Observations, coefficients, instruments and endogenous coefficients.
    kr, kf, kryd, nr : int
        spreg's regime counts (inputs of the Chow test).
    design : RegimeDesign
        The design of ``z``; for separate fits, without the variables
        :func:`~torchspreg.regimes.check_const_regi` removed.
    hcols : numpy.ndarray of int64, shape (l, 2)
        Base column and regime (``-1``: global) of each instrument; the base
        columns are ``[design columns, q]``.
    method : {"pooled", "separate"}
    robust : str or None
    multi : dict
        For separate fits, ``{tag: per-regime fit}``.
    warn : str or None
        spreg's warning for removed variables.
    columns : torch.Tensor, shape (n, p + kq)
        The base columns ``[1, x, yend, q]`` on the device.
    x : array-like or torch.Tensor
        ``x`` as fitted (without removed variables).
    device, dtype
    """

    betas: np.ndarray
    vm: np.ndarray
    u: np.ndarray
    predy: np.ndarray
    varb: np.ndarray
    hth: np.ndarray
    hthi: np.ndarray
    htz: np.ndarray
    zthhthi: np.ndarray
    sig2: Any
    utu_first: float
    n: int
    k: int
    l: int  # noqa: E741
    kstar: int
    kr: int
    kf: int
    kryd: int
    nr: int
    design: R.RegimeDesign
    hcols: np.ndarray
    method: str
    robust: str | None
    columns: torch.Tensor
    x: Any
    device: torch.device
    dtype: torch.dtype
    multi: dict = field(default_factory=dict)
    warn: str | None = None

    def ak_test(self, w, utu=None) -> tuple[np.float64, np.float64]:
        """Anselin-Kelejian test on the stacked regime design with the full ``W``.

        Parameters
        ----------
        w : WeightsOperator
            Spatial weights (``n x n``).
        utu : float, optional
            ``u'u`` for ``sig2n`` (``u'u`` of :attr:`u` by default).

        Returns
        -------
        ak, p : numpy.float64
        """
        dev, dt = w.device, w.dtype
        ut = to_device(torch.from_numpy(np.ascontiguousarray(self.u)), dev, dt)
        with torch.no_grad():
            wtu = _rmatmat(w, ut)  # u'W Z = (W'u)'Z, segment by segment
        uwu = float(self.u.ravel() @ as_cpu64(wtu).ravel())
        utu = float(self.u.ravel() @ self.u.ravel()) if utu is None else float(utu)
        Zb = self.columns[:, : self.design.p]
        idx = self.design._index(Zb.device)
        seg = R.segment_gram(Zb, idx, self.nr, to_device(wtu, Zb.device, Zb.dtype))
        g = _assemble_vec(seg.xty, self.design.cols, self.nr)
        sig2n = utu / self.n
        stat = (uwu / sig2n) ** 2 / (w.s1 + 4.0 * float(g @ self.varb @ g) / sig2n)
        return np.float64(stat), np.float64(chi2.sf(stat, 1))


def _tensor(a, device, dtype) -> torch.Tensor:
    t = a.detach() if isinstance(a, torch.Tensor) else R._tensor(a)
    t = t.reshape(-1, 1) if t.ndim == 1 else t
    return to_device(t, device, dtype)


def _first_stage(G, Gy, iz, ih):
    """Batched 2SLS from per-block Grams (spreg's sequence of inverses)."""
    hth = G[..., ih[:, None], ih]
    zth = G[..., iz[:, None], ih]
    hty = Gy[..., ih, None]
    hthi = _inv(hth, "H'H singular - no inverse")
    f1 = zth @ hthi
    varb = _inv(
        f1 @ np.swapaxes(zth, -1, -2),
        "Singular matrix Z'H(H'H)^-1H'Z - endogenous variable(s) may be part of X",
    )
    return hth, hthi, zth, hty, f1, varb, varb @ f1 @ hty


def _ogmm(zth, hty, S, scale):
    """Two-step GMM with weight ``S^-1`` (spreg's ``_optimal_weight``)."""
    zhs = zth @ np.linalg.inv(S)
    fac2 = np.linalg.inv(zhs @ np.swapaxes(zth, -1, -2))
    return fac2 @ (zhs @ hty), fac2 * scale


def _resid(Zb, yt, idx, C):
    """``predy`` and ``u`` for coefficients ``C[r]`` by regime (float64 NumPy)."""
    with torch.no_grad():
        Cd = to_device(torch.from_numpy(C), Zb.device, Zb.dtype)
        predy = Zb.new_empty(Zb.shape[0])
        step = max(1, _CHUNK // max(Zb.shape[1], 1))
        for s in range(0, Zb.shape[0], step):
            predy[s : s + step] = (Zb[s : s + step] * Cd[idx[s : s + step]]).sum(1)
        u = yt - predy
    return as_cpu64(predy).reshape(-1, 1), as_cpu64(u).reshape(-1, 1)


def _u_gram(A, u, idx, nr):
    """Per-regime Grams of ``A * u``."""
    ut = to_device(torch.from_numpy(u), A.device, A.dtype)
    return R.segment_gram(A * ut, idx, nr).xtx


def regime_tsls(
    y,
    x,
    yend,
    q,
    design: R.RegimeDesign,
    *,
    regime_err_sep=False,
    robust=None,
    gwk=None,
    sig2n_k=True,
    device=None,
    dtype=None,
) -> RegimeTSLSFit:
    r"""2SLS (or two-step optimal GMM) with regime-varying coefficients.

    The per-regime Grams of ``A = [1, x, yend, q]`` and ``y`` are accumulated
    on the device; the ``(K, L)`` algebra runs in float64 on the CPU.

    Parameters
    ----------
    y : array-like or torch.Tensor, shape (n,) or (n, 1)
        Dependent variable.
    x : array-like or torch.Tensor, shape (n, k)
        Exogenous variables without the constant.
    yend : array-like or torch.Tensor, shape (n, k_yend)
        Endogenous variables.
    q : array-like or torch.Tensor, shape (n, kq)
        External instruments; every one varies by regime, as in spreg.
    design : RegimeDesign
        With ``k_yend`` endogenous variables.
    regime_err_sep : bool
        With ``constant_regi="many"`` and every variable by regime, one
        regression per regime (variables constant within a regime are
        removed). Ignored for HAC.
    robust : {None, "white", "hac", "ogmm"}
        White or HAC covariance, or two-step optimal GMM (weight
        :math:`S^{-1}`, :math:`S = (H \circ u)'(H \circ u) / (n - k)`).
    gwk : KernelWeights, optional
        Kernel weights for HAC. In one pooled regression any ``robust`` with
        ``gwk`` gives the HAC covariance, as in spreg.
    sig2n_k : bool
        ``n - k`` degrees of freedom (``n`` with False) for ``sig2``, White and
        ``S``.
    device, dtype
        Where the n-length work runs (default: those of ``x`` for a tensor,
        else CPU float64).

    Returns
    -------
    RegimeTSLSFit

    Examples
    --------
    >>> import numpy as np
    >>> from torchspreg import regimes as R
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> reg = rng.integers(0, 2, n)
    >>> q = rng.normal(size=(n, 1))
    >>> v = rng.normal(size=(n, 1))
    >>> yend, x = q + v, rng.normal(size=(n, 1))
    >>> y = 1.0 + x - (1.0 + reg[:, None]) * yend + v + rng.normal(size=(n, 1))
    >>> design = R.RegimeDesign(reg, k=1, k_yend=1, name_yend=["e"])
    >>> fit = regime_tsls(y, x, yend, q, design)
    >>> design.names
    ['0_CONSTANT', '0_var_1', '1_CONSTANT', '1_var_1', '0_e', '1_e']
    >>> np.round(fit.betas[4:].ravel())
    array([-1., -2.])
    """
    if not design.k_yend:
        raise ValueError("regime_tsls needs endogenous variables (k_yend > 0)")
    robust = robust.lower() if robust else None
    if device is None and dtype is None and isinstance(x, torch.Tensor):
        device, dtype = x.device, x.dtype
    device, dtype = resolve_device_dtype(device, dtype)
    nr = design.nr
    separate = bool(
        regime_err_sep
        and robust != "hac"
        and design.constant_regi == "many"
        and design.kf == 0
    )
    warn = None
    if separate:
        x = x if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)
        Xc, names, warn = R.check_const_regi(
            x, design.var_names, design.index, design.regimes_set
        )
        if len(names) - 1 < design.k:
            x = Xc[:, 1:]
            design = _make_design(
                design.index,
                design.regimes_set,
                len(names) - 1,
                "many",
                "all",
                names[1:],
                design.k_yend,
                None,
            )
    Zb = design.columns(x, yend, device=device, dtype=dtype)
    Q = _tensor(q, device, dtype)
    A = torch.cat([Zb, Q], dim=1)
    pz, kq = design.p, Q.shape[1]
    yt = _tensor(y, device, dtype).reshape(-1)
    idx = design._index(device)
    seg = R.segment_gram(A, idx, nr, yt)
    xcols = design.cols[design.cols[:, 0] < pz - design.k_yend]
    qcols = np.array([(pz + j, r) for r in range(nr) for j in range(kq)], np.int64)
    hcols = np.vstack([xcols, qcols.reshape(-1, 2)])
    # the expanded design's 2SLS (spreg's BaseTSLS); also varb for the AK test
    hth = _assemble(seg.xtx, hcols, hcols, nr)
    zth = _assemble(seg.xtx, design.cols, hcols, nr)
    hty = _assemble_vec(seg.xty, hcols, nr)[:, None]
    hthi = _inv(hth, "H'H singular - no inverse")
    f1 = zth @ hthi
    varb = _inv(
        f1 @ zth.T,
        "Singular matrix Z'H(H'H)^-1H'Z - endogenous variable(s) may be part of X",
    )
    n, K, L = design.n, design.K, len(hcols)
    common = dict(
        varb=varb,
        hth=hth,
        hthi=hthi,
        htz=zth.T.copy(),
        zthhthi=f1,
        n=n,
        k=K,
        l=L,
        kstar=len(design.name_yend),
        kf=design.kf,
        nr=nr,
        design=design,
        hcols=hcols,
        robust=robust,
        columns=A,
        x=x,
        device=device,
        dtype=dtype,
        warn=warn,
    )
    if separate:
        return _fit_separate(A, yt, idx, seg, pz, kq, robust, sig2n_k, common)
    betas = varb @ f1 @ hty
    predy, u = _resid(Zb, yt, idx, design.coef_matrix(betas))
    utu = float(u.ravel() @ u.ravel())
    dof = n - K if sig2n_k else n
    sig2 = utu / dof
    vm = sig2 * varb
    if robust == "ogmm":
        S = _assemble(_u_gram(A, u, idx, nr), hcols, hcols, nr) / dof
        betas, vm = _ogmm(zth, hty, S, dof)
        predy, u = _resid(Zb, yt, idx, design.coef_matrix(betas))
    elif robust:
        if gwk is None:
            psi = _assemble(_u_gram(A, u, idx, nr), hcols, hcols, nr)
            psi = psi * (n / (n - K)) if sig2n_k else psi
        else:
            ut = to_device(torch.from_numpy(u), device, dtype)
            T, pairs = _pair_gram(A * ut, idx, nr, as_kernel(gwk, n, device, dtype))
            psi = _assemble(T, hcols, hcols, nr, pairs)
        P = varb @ f1
        vm = P @ psi @ P.T
    return RegimeTSLSFit(
        betas=betas,
        vm=vm,
        u=u,
        predy=predy,
        sig2=sig2,
        utu_first=utu,
        kr=design.kr,
        kryd=design.kryd,
        method="pooled",
        **common,
    )


def _fit_separate(A, yt, idx, seg, pz, kq, robust, sig2n_k, common) -> RegimeTSLSFit:
    """One 2SLS (or OGMM) per regime from the regime Grams (batched solves)."""
    design, nr = common["design"], common["nr"]
    iz = np.arange(pz)
    ih = np.concatenate([np.arange(pz - design.k_yend), pz + np.arange(kq)])
    hth, hthi, zth, hty, f1, varb, b = _first_stage(seg.xtx, seg.xty, iz, ih)
    Zb = A[:, :pz]
    predy, u = _resid(Zb, yt, idx, b[..., 0])
    ids = R._regime_ids(design.index, nr)
    utu = np.array([float(u[i].ravel() @ u[i].ravel()) for i in ids])
    counts = seg.counts
    dof = counts - pz if sig2n_k else counts
    sig2 = utu / dof
    vm = sig2[:, None, None] * varb
    if robust in ("white", "ogmm"):
        Gu = _u_gram(A, u, idx, nr)[..., ih[:, None], ih]
        if robust == "white":
            psi = Gu * (counts / (counts - pz))[:, None, None] if sig2n_k else Gu
            P = varb @ f1
            vm = P @ psi @ np.swapaxes(P, -1, -2)
        else:
            b, vm = _ogmm(zth, hty, Gu / dof[:, None, None], dof[:, None, None])
            predy, u = _resid(Zb, yt, idx, b[..., 0])
    multi = {}
    for k, tag in enumerate(design.regimes_set):
        multi[tag] = _Regime(
            betas=b[k],
            vm=vm[k] if robust else None,
            varb=varb[k],
            zthhthi=f1[k],
            hth=hth[k],
            hthi=hthi[k],
            htz=np.swapaxes(zth[k], 0, 1).copy(),
            sig2=float(sig2[k]),
            utu_first=float(utu[k]),
            ids=ids[k],
        )
    K = nr * pz
    vm_all = np.zeros((K, K))
    for k in range(nr):
        vm_all[k * pz : (k + 1) * pz, k * pz : (k + 1) * pz] = vm[k]
    return RegimeTSLSFit(
        betas=b.reshape(-1, 1),
        vm=vm_all,
        u=u,
        predy=predy,
        sig2=sig2,
        utu_first=float(utu.sum()),
        kr=pz,
        kryd=0,
        method="separate",
        multi=multi,
        **(common | dict(kf=0)),
    )


# ===========================================================================
# Chow test with the coefficients located by the design
# ===========================================================================
def _chow(cols: np.ndarray, nr: int, betas, vm) -> R.Chow:
    """spreg's Chow test, each regime variable's coefficients found in ``cols``."""
    j, r = cols[:, 0], cols[:, 1]
    K = len(cols)
    rows = []
    for jj in dict.fromkeys(j[r >= 0].tolist()):
        pos = [int(np.flatnonzero((j == jj) & (r == k))[0]) for k in range(nr)]
        m = np.zeros((nr - 1, K))
        m[:, pos[0]] = 1.0
        m[np.arange(nr - 1), pos[1:]] = -1.0
        rows.append(m)
    regi = np.array([R.wald_test(betas, m, np.zeros((nr - 1, 1)), vm) for m in rows])
    rall = np.vstack(rows)
    out = R.Chow.__new__(R.Chow)
    out.joint = R.wald_test(betas, rall, np.zeros((rall.shape[0], 1)), vm)
    out.regi = regi.reshape(-1, 2)
    return out


# ===========================================================================
# spreg facade
# ===========================================================================
@attributes(
    (
        "device dtype k mean_y n name_ds name_gwk name_h name_q name_w name_x name_y "
        "name_yend name_z regimes sig2n sig2n_k std_y utu y"
    ),
    options="hac_var kstar pfora1a2 pr2 robust sig2 std_err z_stat",
    warning="warning",
    chow="output_chow",
)
class TSLS_Regimes(BaseTSLS):  # noqa: N801 (spreg's name)
    r"""Two-stage least squares with regimes (``spreg.TSLS_Regimes``).

    A drop-in counterpart of :class:`spreg.TSLS_Regimes`: same arguments,
    attributes and summary, on the implicit regime design (see the module
    notes for the differences from spreg).

    Parameters
    ----------
    y : array or pandas object, shape (n, 1)
        Dependent variable.
    x : array or pandas object, shape (n, k)
        Exogenous variables, excluding the constant.
    yend : array or pandas object, shape (n, kstar)
        Endogenous variables.
    q : array or pandas object, shape (n, kq)
        External instruments (always by regime).
    regimes : list, array or pandas.Series, shape (n,)
        Regime of each observation.
    w : libpysal.graph.Graph, libpysal.weights.W, sparse matrix or WeightsOperator
        Spatial weights; required for ``spat_diag`` and ``slx_lags > 0``.
    robust : {None, "white", "hac", "ogmm"}
        White or HAC covariance (HAC switches ``regime_err_sep`` off), or
        two-step optimal GMM coefficients and covariance.
    gwk : kernel weights, optional
        For HAC (anything :func:`~torchspreg.robust.as_kernel` accepts).
    slx_lags : int
        Spatial lags of ``x`` (SLX), computed with the full ``W``.
    slx_vars : "all" or list of bool
        Columns of ``x`` to lag.
    sig2n_k : bool
        ``n - k`` degrees of freedom for ``sig2``, White and OGMM.
    spat_diag : bool
        Anselin-Kelejian test on the stacked regime design with the full
        ``W``, also for separate regressions (off for HAC).
    vm : bool
        Include the covariance matrix in the summary.
    constant_regi : {"many", "one"}
        A constant per regime or one global constant.
    cols2regi : "all" or list of bool
        Whether each column of ``x`` then ``yend`` varies by regime.
    regime_err_sep : bool
        One regression per regime (needs ``constant_regi="many"`` and every
        variable by regime).
    cores : bool
        Ignored: the regimes share one pass over the data.
    name_y, name_x, name_yend, name_q : str or list
        Variable names.
    name_regimes, name_w, name_gwk, name_ds : str
        Names of the regimes variable, weights, kernel and data set.
    summ : bool
        Build the summary (and the AK test of pooled fits).
    latex : bool
        LaTeX coefficient tables.
    spreg_compat : bool
        Reproduce spreg's Chow test and its stale ``utu`` after pooled OGMM.
    device : str or torch.device, optional
        Device of the n-length work.
    dtype : torch.dtype, optional
        Its floating dtype (float64 by default; float32 on MPS).

    Attributes
    ----------
    betas, vm, u, predy
        Coefficients, covariance, residuals and predicted values.
    varb
        2SLS matrix of the expanded design.
    hth, hthi, htz, zthhthi
        2SLS matrices of the expanded design. Not set when the regimes are
        fitted separately.
    z, h : scipy.sparse.csr_array
        The expanded design (``n p`` non-zeros).
    x, q, yend : scipy.sparse.csr_array
        The expanded design. Not set when the regimes are fitted separately.
    kr, kf, kryd, nr : int
        spreg's regime counts.
    chow : Chow
        Chow test (``joint``, ``regi``).
    ak_test : tuple of float
        Anselin-Kelejian statistic and p-value. Only with ``spat_diag=True``
        (not with HAC standard errors).
    multi : dict
        Per-regime fits (:class:`~torchspreg.BaseTSLS`). Only when the regimes
        are fitted separately.
    regimes_set, name_regimes, name_x_r, constant_regi, cols2regi, regime_err_sep
        As in spreg.
    summary, output
        spreg-formatted summary and coefficient table.
    title : str
        Model title. Not set when the regimes are fitted separately.
    torch_fit : RegimeTSLSFit
        The torch result.

    Examples
    --------
    >>> import geopandas as gpd, libpysal
    >>> gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    >>> reg = TSLS_Regimes(gdf[["CRIME"]], gdf[["INC"]], gdf[["HOVAL"]],
    ...                    gdf[["DISCBD"]], gdf["NSA"].tolist())
    >>> print(np.round(reg.betas.T, 4))
    [[80.2341  5.4822 82.984   0.4978 -3.7266 -1.2745]]
    >>> round(float(reg.chow.joint[0]), 4)
    1.1354
    """

    def __init__(
        self,
        y,
        x,
        yend,
        q,
        regimes,
        w=None,
        robust=None,
        gwk=None,
        slx_lags=0,
        slx_vars="all",
        sig2n_k=True,
        spat_diag=False,
        vm=False,
        constant_regi="many",
        cols2regi="all",
        regime_err_sep=False,
        name_y=None,
        name_x=None,
        cores=False,  # noqa: ARG002
        name_yend=None,
        name_q=None,
        name_regimes=None,
        name_w=None,
        name_gwk=None,
        name_ds=None,
        summ=True,
        latex=False,
        spreg_compat=False,
        device=None,
        dtype=None,
    ):
        U = C.USER  # noqa: N806
        n = U.check_arrays(y, x)
        y, name_y = U.check_y(y, n, name_y)
        yend, q, name_yend, name_q = U.check_endog([yend, q], [name_yend, name_q])
        if robust == "hac" and regime_err_sep:
            C.set_warn(
                self,
                "Error by regimes is not available for HAC estimation. The error by "
                "regimes has been disabled for this model.",
            )
            regime_err_sep = False
        spat_diag, warn = U.check_spat_diag(
            spat_diag=spat_diag, w=w, robust=robust, slx_lags=slx_lags
        )
        C.set_warn(self, warn)
        x_constant, name_x, warn = U.check_constant(x, name_x, just_rem=True)
        C.set_warn(self, warn)
        name_x = U.set_name_x(name_x, x_constant, constant=True)
        self.n = n
        op = self._set_weights(
            w, name_w, device=device, dtype=dtype, required=spat_diag or slx_lags > 0
        )
        if op is not None:
            device, dtype = op.device, op.dtype
        else:
            device, dtype = resolve_device_dtype(device, dtype)
        kernel = check_robust(robust, gwk, n, device, dtype)
        if robust and kernel is None and gwk is not None:
            kernel = as_kernel(gwk, n, device, dtype)  # spreg's robust_vm
        if slx_lags > 0:
            xc = np.hstack([np.ones((n, 1)), x_constant])
            xc, names = _slx(op, xc, ["CONSTANT", *name_x], slx_lags, slx_vars)
            x_constant, name_x = xc[:, 1:], names[1:]
            C.set_warn(
                self,
                "WX is computed using the complete W, i.e. not trimmed by regimes.",
            )
        self.constant_regi, self.cols2regi = constant_regi, cols2regi
        self.name_ds = U.set_name_ds(name_ds)
        regimes, name_regimes = R.check_reg_list(regimes, name_regimes, n)
        self.name_regimes = U.set_name_ds(name_regimes)
        self.name_gwk = C.name_w(name_gwk, gwk)
        self.name_y = U.set_name_y(name_y)
        name_yend = U.set_name_yend(name_yend, yend)
        name_q = U.set_name_q(name_q, q)
        self.name_x_r = U.set_name_x(name_x, x_constant) + name_yend
        c2r = R.check_cols2regi(
            constant_regi, cols2regi, x_constant, yend=yend, add_cons=False
        )
        self.regimes_set, index = R.regime_index(regimes)
        self.regimes = regimes
        R.check_regimes(self.regimes_set, n, x_constant.shape[1])
        self.regime_err_sep = regime_err_sep
        design = _make_design(
            index,
            self.regimes_set,
            x_constant.shape[1],
            constant_regi,
            c2r,
            name_x,
            yend.shape[1],
            name_yend,
        )
        separate = (
            bool(regime_err_sep) and set(c2r) == {True} and constant_regi == "many"
        )
        fit = regime_tsls(
            y,
            x_constant,
            yend,
            q,
            design,
            regime_err_sep=separate,
            robust=robust,
            gwk=kernel,
            sig2n_k=sig2n_k,
            device=device,
            dtype=dtype,
        )
        self._compat = spreg_compat
        data = (y, np.asarray(fit.x, dtype=np.float64), yend, q)
        names = (name_yend, name_q)
        if separate:
            self._set_separate(
                fit, w, op, robust, slx_lags, sig2n_k, spat_diag, data, names
            )
        else:
            self._set_pooled(fit, robust, slx_lags, sig2n_k, data, names)
        self.torch_fit, self.device, self.dtype = fit, fit.device, fit.dtype
        if not summ:
            return
        diag_out = None
        if spat_diag:
            if not separate:
                self.ak_test = fit.ak_test(op, self.utu)
            diag_out = _ak_summary(*self.ak_test)
        if separate:
            self.output = self.output.sort_values(by="regime")
        self._summarize(vm=vm, robust=robust, other_end=diag_out, latex=latex)

    def _set_sig2(self, reg, utu_first, robust, sig2n_k) -> None:
        """Set ``sig2`` and the cached ``utu`` (spreg's after OGMM if compat)."""
        cache = reg.__dict__.setdefault("_cache", {})
        for key in ("utu", "sig2n", "sig2n_k"):
            cache.pop(key, None)
        if robust == "ogmm" and self._compat:
            # spreg caches utu and sig2n(_k) of the 2SLS residuals, then
            # _optimal_weight sets sig2 to False
            cache["utu"] = np.float64(utu_first)
            _ = reg.sig2n_k if sig2n_k else reg.sig2n
            reg.sig2 = False
        else:
            reg.sig2 = reg.sig2n_k if sig2n_k else reg.sig2n

    # -- one pooled regression ---------------------------------------------------
    def _set_pooled(self, fit, robust, slx_lags, sig2n_k, data, names) -> None:
        y, xc, yend, q = data
        name_yend, name_q = names
        design, nr, index = fit.design, fit.nr, fit.design.index
        kx = len(design.name_x)
        cons = [np.ones((self.n, 1))] if self.constant_regi else []
        A = np.hstack([*cons, xc, yend, q])
        self.name_q = R.set_name_x_regimes(
            name_q, None, [True] * len(name_q), self.regimes_set, ["x"] * len(name_q)
        )[0]
        self.name_x, self.name_yend = design.name_x, design.name_yend
        self.output = pd.DataFrame(self.name_x + self.name_yend, columns=["var_names"])
        self.output["var_type"] = design.var_types
        self.output["regime"] = design.rlist
        self.output["equation"] = 0
        self._set_fit(
            fit,
            None,
            y=y,
            n=self.n,
            x=_expand_csr(A, index, design.cols[:kx], nr),
            kstar=fit.kstar,
            z=_expand_csr(A, index, design.cols, nr),
            h=_expand_csr(A, index, fit.hcols, nr),
            q=_expand_csr(A, index, fit.hcols[kx:], nr),
            yend=_expand_csr(A, index, design.cols[kx:], nr),
            k=fit.k,
            betas=fit.betas,
            varb=fit.varb,
            zthhthi=fit.zthhthi,
            predy=fit.predy,
            u=fit.u,
            hth=fit.hth,
            hthi=fit.hthi,
            htz=fit.htz,
        )
        self.kr, self.kf, self.kryd, self.nr = fit.kr, fit.kf, fit.kryd, fit.nr
        if robust:
            self.vm = fit.vm
        self._set_sig2(self, fit.utu_first, robust, sig2n_k)
        self.title = "TWO STAGE LEAST SQUARES - REGIMES"
        if slx_lags:
            self.title = (
                "TWO STAGE LEAST SQUARES WITH SPATIALLY LAGGED X (2SLS-SLX) - REGIMES"
            )
        if robust == "ogmm":
            C.set_warn(self, _OGMM_WARN)
        self.name_z = self.name_x + self.name_yend
        self.name_h = C.USER.set_name_h(self.name_x, self.name_q)
        if self._compat:
            self.chow = R.Chow(self)
        else:
            self.chow = _chow(design.cols, nr, self.betas, self.vm)
        self.robust = C.USER.set_robust(robust)

    # -- one regression per regime ---------------------------------------------
    def _set_separate(
        self, fit, w, op, robust, slx_lags, sig2n_k, spat_diag, data, names
    ):
        y, xk, yend, q = data
        name_yend, name_q = names
        design = fit.design
        C.set_warn(self, fit.warn)
        name_x = ["CONSTANT", *design.var_names]
        self.name_x_r = name_x + name_yend
        self.y = y
        Xc = np.hstack([np.ones((self.n, 1)), xk])
        self.kryd, self.kr, self.kf = 0, Xc.shape[1] + yend.shape[1], 0
        self.nr = len(self.regimes_set)
        self.k = self.kr * self.nr
        self.vm, self.betas, self.u, self.predy = fit.vm, fit.betas, fit.u, fit.predy
        base_y = self.name_y
        self.name_y, self.name_x, self.name_yend = [], [], []
        self.name_q, self.name_z, self.name_h = [], [], []
        frames, self.multi = [], {}
        for tag in self.regimes_set:
            m = self._regime_model(
                fit.multi[tag], tag, w, robust, slx_lags, sig2n_k,
                (y, Xc, yend, q), (base_y, name_x, name_yend, name_q),
            )  # fmt: skip
            self.multi[tag] = m
            # spreg's += (a string name_y extends the list by its characters)
            self.name_y += m.name_y
            self.name_x += m.name_x
            self.name_yend += m.name_yend
            self.name_q += m.name_q
            self.name_z += m.name_z
            self.name_h += m.name_h
            types = ["o"] + ["x"] * (len(m.name_x) - 1) + ["yend"] * len(m.name_yend)
            frames.append(
                pd.DataFrame(
                    {
                        "var_names": m.name_x + m.name_yend,
                        "var_type": types,
                        "regime": tag,
                        "equation": tag,
                    }
                )
            )
        empty = pd.DataFrame(columns=["var_names", "var_type", "regime", "equation"])
        with warnings.catch_warnings():  # spreg concatenates onto an empty frame
            warnings.simplefilter("ignore", FutureWarning)
            self.output = pd.concat([empty, *frames], ignore_index=True)
        self.hac_var = np.hstack([Xc[:, 1:], q])
        if robust == "ogmm":
            C.set_warn(self, _OGMM_WARN)
        self.chow = R.Chow(self)  # right here: no global variables
        if spat_diag:
            A = np.hstack([Xc, yend, q])
            self.z = _expand_csr(A, design.index, design.cols, self.nr)
            self.h = _expand_csr(A, design.index, fit.hcols, self.nr)
            self.varb = fit.varb
            self.ak_test = fit.ak_test(op)

    def _regime_model(self, r, tag, w, robust, slx_lags, sig2n_k, data, names):
        """spreg's per-regime ``BaseTSLS`` (``_work``) from the regime's fit."""
        y, Xc, yend, q = data
        name_y, name_x, name_yend, name_q = names
        ids = r.ids
        m = BaseTSLS.__new__(BaseTSLS)
        m._set_fit(
            None,
            None,
            y=y[ids],
            x=Xc[ids],
            kstar=yend.shape[1],
            z=np.hstack([Xc[ids], yend[ids]]),
            h=np.hstack([Xc[ids], q[ids]]),
            q=q[ids],
            yend=yend[ids],
            k=Xc.shape[1] + yend.shape[1],
            betas=r.betas,
            varb=r.varb,
            zthhthi=r.zthhthi,
            predy=self.predy[ids],
            u=self.u[ids],
            hth=r.hth,
            hthi=r.hthi,
            htz=r.htz,
        )
        if robust in ("white", "ogmm"):
            m.vm = r.vm
        self._set_sig2(m, r.utu_first, robust, sig2n_k)
        what = "ESTIMATION WITH SLX" if slx_lags else "ESTIMATION"
        m.title = f"TWO STAGE LEAST SQUARES {what} - REGIME {tag}"
        m.robust = C.USER.set_robust(robust)
        m.name_ds = self.name_ds
        m.name_y = f"{tag}_{name_y}"
        m.name_x = [f"{tag}_{i}" for i in name_x]
        m.name_yend = [f"{tag}_{i}" for i in name_yend]
        m.name_z = m.name_x + m.name_yend
        m.name_q = [f"{tag}_{i}" for i in name_q]
        m.name_h = m.name_x + m.name_q
        m.name_w = self.name_w
        m.name_regimes = self.name_regimes
        if w is not None:
            m.w, warn = R.w_regime(w, ids, tag, transform=True)
            C.set_warn(m, warn)
        return m
