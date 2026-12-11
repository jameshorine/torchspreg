"""Attribute-parity harness: a torchspreg facade against its spreg class.

Usage in an estimator's tests::

    from _parity import assert_spreg_parity

    ref, ours = assert_spreg_parity(
        spreg.ML_Lag, torchspreg.ML_Lag, (y, x, w), dict(method="full"),
        tol={"betas": (1e-6, 1e-8)},
    )

Every public attribute of the spreg result (``vars`` plus spreg's cached
properties) must exist on ours with the same type and shape and match within
the tolerances; the summary text must match token by token (numbers within
``summary_rel``) and the ``output`` DataFrame within ``rtol``.
"""

import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# ---------------------------------------------------------------------------
# Tolerance policy (issue #141; CONTRIBUTING.md, "Tolerances"). CI compares
# with spreg on Accelerate (macOS), MKL (Linux, Windows) and OpenBLAS, which
# round differently. Parity tests use these constants, not literals.
# (rtol, atol) pairs: assert_close scales atol by max(1, max |reference|).
# ---------------------------------------------------------------------------
#: closed form (OLS, 2SLS, GM given lambda, exact traces): summation order only
CLOSED_RTOL = 1e-8
CLOSED = (CLOSED_RTOL, 1e-10)
#: iterative fits (bounded search at xatol 1e-7, Brent, L-BFGS-B, GM moment
#: solvers): rounding moves the stopping point (1.4e-6 relative seen in CI)
ITER_RTOL = 1e-5
ITER = (ITER_RTOL, 1e-10)
#: flat directions of iterative fits: error models with SLX lags (equal logL
#: over ~1e-6 in lambda, coefficients move ~1e-5) and GM RE variance
#: components (1.2e-5 relative in CI)
FLAT_RTOL = 1e-4
#: spatial parameters of iterative fits, absolute (|rho|, |lambda| < 1)
ITER_PARAM = (0, ITER_RTOL)
#: per-observation vectors (residuals, predictions) of iterative fits: an entry
#: near 0 carries the coefficients' error times the data's scale, so atol is
#: ITER_RTOL x max |reference| (NCOVR bigE: 3.3e-6 absolute, max 70)
ITER_VEC = (ITER_RTOL, ITER_RTOL)
#: log-likelihoods at an iterative optimum: flat there, so the stopping error
#: enters squared (Panel_RE_Lag's alternating searches: 6.4e-9 on Accelerate)
LOGLL = (1e-7, 0)
#: p-values spreg computes as 1 - cdf: absolute, since rounding to 1 ulp of 1
#: (1.1e-16) loses the statistic of a tiny p (otherwise see assert_p_close)
P_ATOL = 1e-15
#: exact data: y as given; lag columns W x on CPU float64 use SciPy's CSR
#: kernel as spreg does (operators.spreg_matmat), other paths torch.sparse.mm,
#: up to 2 ulp apart (1.4e-14 absolute on Columbus)
DATA_TOL = {"y": (0, 0), "x": (0, 1e-14)}
#: instruments and designs of the GM fits (W x, W^2 x, W y): sparse sums in
#: another order
DESIGN_TOL = dict.fromkeys(("yend", "q", "h", "z"), (1e-12, 1e-14))

#: attribute -> (rtol, atol) for iterative fits (the default)
DEFAULT_TOL = {
    **DATA_TOL,
    **DESIGN_TOL,
    **dict.fromkeys(
        ("betas", "vm", "vm1", "varb", "std_err", "sig2", "pr2", "pr2_e"),
        ITER,
    ),
    "sp_multipliers": ITER,
    **dict.fromkeys(("logll", "aic", "schwarz"), LOGLL),
    "rho": ITER_PARAM,
    "lam": ITER_PARAM,
    # (z, p) pairs: p is compared as |z| (assert_z_stat_close); z near 0 has
    # the coefficients' absolute error
    "z_stat": ITER_VEC,
}
#: other attributes of iterative fits: arrays as per-observation vectors,
#: (statistic, p) and (statistic, df, p) tests with p as the statistic
FALLBACK_TOL = ITER_VEC
#: closed-form fits (closed=True): every float attribute at CLOSED
CLOSED_TOL = DATA_TOL
#: spreg's cached properties (not in ``vars``)
PROPERTIES = ("vm", "mean_y", "std_y", "utu", "sig2n", "sig2n_k")
#: compared separately (text, table)
SPECIAL = {"summary", "output"}


def assert_close(a, b, rtol, atol, where):
    """Recursive comparison with type and shape checks."""
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray), (where, type(b))
        assert a.shape == b.shape, (where, a.shape, b.shape)
        if a.dtype.kind in "fc":
            scale = max(1.0, float(np.abs(a).max())) if a.size else 1.0
            np.testing.assert_allclose(
                b, a, rtol=rtol, atol=atol * scale, err_msg=where
            )
        else:
            np.testing.assert_array_equal(b, a, err_msg=where)
    elif isinstance(a, float | np.floating):
        assert type(a) is type(b), (where, type(a), type(b))
        close = pytest.approx(a, rel=rtol, abs=atol, nan_ok=True)
        assert b == close, (where, a, b, b - a)
    elif isinstance(a, list | tuple):
        assert type(a) is type(b) and len(a) == len(b), (where, b)
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            assert_close(u, v, rtol, atol, f"{where}[{i}]")
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), (where, a.keys(), b.keys())
        for key in a:
            assert_close(a[key], b[key], rtol, atol, f"{where}[{key!r}]")
    elif isinstance(a, pd.DataFrame):
        # e.g. output_chow, which spreg's summary sets only on numpy < 2.5
        assert isinstance(b, pd.DataFrame), (where, type(b))
        pd.testing.assert_frame_equal(b, a, rtol=max(rtol, 1e-12), atol=atol)
    elif isinstance(a, str) and isinstance(b, str):
        # formatted text (e.g. spreg's other_top): same words, numbers within
        # the attribute's tolerance up to the printed precision
        assert_summary_close(a, b, rel=rtol, abs=atol)
    else:
        assert a == b, (where, a, b)


def _printed_unit(token: str) -> float:
    """One unit in the last printed decimal of ``token`` (0 for integers)."""
    mant, _, exp = token.lower().partition("e")
    if "." not in mant:
        return 0.0
    return 10.0 ** ((int(exp) if exp else 0) - len(mant.split(".")[1]))


def assert_z_stat_close(a, b, rtol, atol, where="z_stat"):
    """``z_stat`` pairs (z, p): z within the tolerance, p on the z scale.

    A two-sided p = 2 Phi(-|z|) has d p / p ~ -|z| d z, so a tiny p-value
    amplifies rounding in z: at z = 5.1 a 4e-6 relative move in z (the GM RE
    moment solver's cross-platform spread in test_panel_gm) moves
    p = 3.3e-7 by 1e-4 relative. Mapping p back to |z| = isf(p / 2) checks it
    at the statistic's own tolerance.
    """
    assert type(a) is type(b) and len(a) == len(b), (where, b)
    for i, (u, v) in enumerate(zip(a, b, strict=True)):
        assert len(u) == len(v) == 2, (where, u, v)
        (za, pa), (zb, pb) = u, v
        assert type(pa) is type(pb), (where, type(pa), type(pb))
        assert_close(za, zb, rtol, atol, f"{where}[{i}][0]")
        za_p, zb_p = (np.float64(stats.norm.isf(p / 2)) for p in (pa, pb))
        assert_close(za_p, zb_p, rtol, atol, f"{where}[{i}][1] as |z|")


def p_as_stat(p, df=None):
    """A p-value on its statistic's scale: two-sided normal ``|z|`` or chi2(df)."""
    p = np.asarray(p, dtype=float)
    return stats.norm.isf(p / 2) if df is None else stats.chi2.isf(p, df)


def assert_p_close(p, p_ref, rtol=ITER_RTOL, df=None, where="p-value"):
    """p-values compared as statistics: d log p ~ -z dz, so a tiny p amplifies
    the statistic's rounding (z = 5: 1e-6 in z is 2.5e-5 in p)."""
    np.testing.assert_allclose(
        p_as_stat(p, df), p_as_stat(p_ref, df), rtol=rtol, atol=1e-10, err_msg=where
    )


_CHOW_BLOCK = re.compile(r"\nREGIMES DIAGNOSTICS\n.*?\n +Global test +[^\n]*\n", re.S)


def without_dropped_chow(a: str, b: str) -> tuple[str, str]:
    """Both summaries, minus the Chow block where spreg drops it (#255).

    The one documented difference from spreg's text: on numpy >= 2.5 spreg
    fails to format the Chow block's u'u and drops the block, while
    torchspreg prints it on every numpy. Only when exactly one summary has
    the block, on numpy >= 2.5, is it removed; every other line still has to
    match.
    """
    if np.lib.NumpyVersion(np.__version__) < "2.5.0":
        return a, b
    ha, hb = bool(_CHOW_BLOCK.search(a)), bool(_CHOW_BLOCK.search(b))
    if ha != hb:
        a, b = _CHOW_BLOCK.sub("", a, count=1), _CHOW_BLOCK.sub("", b, count=1)
    return a, b


def assert_summary_close(a: str, b: str, rel=1e-5, abs=1e-6):  # noqa: A002
    """Same text; numbers equal within the tolerance.

    Printed numbers are rounded: two values within ``rel`` can round to
    adjacent printed values (233.40425 moved by 1e-7 relative prints
    233.4042 or 233.4043; 0.58906 against 0.58907), so a decimal number may
    also differ by one unit in its last printed digit (1.5 units absorbs the
    binary representation of the difference). Integers get no such slack.
    The underlying attributes are compared at full precision separately.
    """
    a, b = without_dropped_chow(a, b)
    la, lb = a.splitlines(), b.splitlines()
    assert len(la) == len(lb), (len(la), len(lb))
    for xa, xb in zip(la, lb, strict=True):
        ta, tb = xa.split(), xb.split()
        assert len(ta) == len(tb), (xa, xb)
        for u, v in zip(ta, tb, strict=True):
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                assert u == v, (xa, xb)
            else:
                unit = 1.5 * max(_printed_unit(u), _printed_unit(v))
                close = pytest.approx(fu, rel=rel, abs=max(abs, unit), nan_ok=True)
                assert fv == close, (xa, xb)


def assert_attribute_parity(ref, ours, tol=None, skip=(), *, closed=False):
    """Compare every public attribute of ``ref`` (spreg) with ``ours``.

    ``closed=True`` (closed-form fits) compares every attribute without an
    entry in ``tol`` at :data:`CLOSED`; otherwise :data:`DEFAULT_TOL` applies.
    """
    base, fallback = (CLOSED_TOL, CLOSED) if closed else (DEFAULT_TOL, FALLBACK_TOL)
    tol = base | (tol or {})
    names = {a for a in vars(ref) if not a.startswith("_")}
    missing = names - set(vars(ours))
    assert not missing, f"missing spreg attributes: {sorted(missing)}"
    for attr in sorted((names | set(PROPERTIES)) - SPECIAL - set(skip)):
        rtol, atol = tol.get(attr, fallback)
        a, b = getattr(ref, attr), getattr(ours, attr)
        se = None if closed or attr != "betas" else _std_errors(ref, a)
        if attr == "z_stat" and isinstance(a, list):
            assert_z_stat_close(a, b, rtol, atol)
        elif se is not None:
            assert_se_close(a, b, se, rtol, atol, attr)
        elif not closed and _is_test(a):
            assert_test_close(a, b, rtol, atol, attr)
        else:
            assert_close(a, b, rtol, atol, attr)


def _is_test(a):
    """A (statistic, p) or (statistic, integer df, p) tuple of floats."""
    if not isinstance(a, tuple | list) or len(a) not in (2, 3):
        return False
    if not all(isinstance(v, int | float | np.number) for v in a):
        return False
    return len(a) == 2 or float(a[1]).is_integer()


def assert_test_close(a, b, rtol, atol, where):
    """Statistic within the tolerance, p as the statistic (assert_p_close):
    chi2(df) for a (statistic, df, p) test, two-sided normal otherwise."""
    assert type(a) is type(b) and len(a) == len(b), (where, b)
    assert_close(a[0], b[0], rtol, atol, f"{where}[0]")
    df = None
    if len(a) == 3:
        assert a[1] == b[1], (where, a, b)
        df = a[1]
    assert_p_close(b[-1], a[-1], rtol, df=df, where=f"{where}[-1]")


def _std_errors(ref, betas):
    """sqrt(diag(vm)) shaped as ``betas``; 0 for the trailing entries spreg's
    ``vm`` leaves out (GM lambda, variance components). None without vm."""
    try:
        vm = np.asarray(ref.vm, dtype=float)
    except Exception:
        return None
    if not isinstance(betas, np.ndarray) or betas.ndim != 2 or betas.shape[1] != 1:
        return None
    m = vm.shape[0] if vm.ndim == 2 and vm.shape[0] == vm.shape[1] else 0
    if not 0 < m <= len(betas):
        return None
    se = np.zeros(betas.shape)
    se[:m, 0] = np.sqrt(np.abs(np.diag(vm)))
    return se


def assert_se_close(a, b, se, rtol, atol, where="betas"):
    """Iterative coefficients within ``rtol``, or ITER_RTOL standard errors:
    a coefficient near 0 carries the fit's stopping error over a small value
    (3.5e-5 relative, 2e-3 standard errors, in CI). Entries ``vm`` leaves out
    (se 0: GM lambda, variance components) get ITER_PARAM's absolute atol."""
    assert isinstance(b, np.ndarray) and a.shape == b.shape, (where, b)
    scale = max(1.0, float(np.abs(a).max())) if a.size else 1.0
    floor = np.where(se > 0, ITER_RTOL * se, ITER_PARAM[1])
    bound = rtol * np.abs(a) + np.maximum(atol * scale, floor)
    bad = np.abs(b - a) > bound
    assert not bad.any(), (where, a[bad], b[bad], bound[bad])


def assert_spreg_parity(
    ref_cls,
    our_cls,
    args,
    kwargs=None,
    *,
    our_args=None,
    our_kwargs=None,
    tol=None,
    skip=(),
    closed=False,
    summary_rel=ITER_RTOL,
    output_rtol=1e-4,
):
    """Fit both classes and compare attributes, summary and ``output``.

    Parameters
    ----------
    ref_cls, our_cls : type
        The spreg class and its torchspreg facade.
    args, kwargs
        Positional and keyword arguments for both.
    our_args, our_kwargs : optional
        Replacement arguments for ours (e.g. a Graph where spreg gets a W) and
        torchspreg-only keywords.
    tol : dict, optional
        ``attribute -> (rtol, atol)`` overriding :data:`DEFAULT_TOL`.
    skip : iterable of str
        Attributes not compared.
    closed : bool
        Closed-form fit: attributes without a ``tol`` entry at :data:`CLOSED`.
    summary_rel, output_rtol : float
        Tolerances on the summary numbers and the ``output`` table.

    Returns
    -------
    ref, ours
    """
    kwargs = kwargs or {}
    ref = ref_cls(*args, **kwargs)
    ours = our_cls(*(our_args or args), **kwargs, **(our_kwargs or {}))
    assert_attribute_parity(ref, ours, tol, skip, closed=closed)
    if "summary" not in skip:
        assert_summary_close(ref.summary, ours.summary, rel=summary_rel)
    if "output" not in skip:
        pd.testing.assert_frame_equal(ours.output, ref.output, rtol=output_rtol)
    return ref, ours
