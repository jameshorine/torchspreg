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

import numpy as np
import pandas as pd
import pytest

#: attribute -> (rtol, atol); atol is scaled by max(1, |reference|) for arrays
DEFAULT_TOL = {
    "y": (0, 0),
    # lag columns W x: CPU float64 sparse weights use SciPy's CSR kernel as
    # spreg does (operators.spreg_matmat), so they match exactly; other paths
    # use torch.sparse.mm, up to 2 ulp apart (1.4e-14 absolute on Columbus).
    # 1e-14 of the largest entry bounds both; original columns are exact.
    "x": (0, 1e-14),
    "betas": (1e-6, 1e-8),
    "vm": (2e-6, 1e-10),
    "vm1": (2e-6, 1e-10),
    "std_err": (1e-6, 1e-10),
    "logll": (1e-9, 0),
    "aic": (1e-9, 0),
    "schwarz": (1e-9, 0),
    "rho": (0, 1e-6),
    "lam": (0, 1e-6),
    "sig2": (1e-6, 0),
    "pr2": (1e-6, 0),
    "pr2_e": (1e-6, 0),
    "z_stat": (1e-4, 1e-12),
    "sp_multipliers": (1e-6, 0),
}
FALLBACK_TOL = (1e-6, 1e-6)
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
    else:
        assert a == b, (where, a, b)


def _last_digit(token: str) -> float:
    """One unit in the last printed decimal of ``token`` (0 if none)."""
    mantissa = token.lower().split("e")[0]
    if "." not in mantissa:
        return 0.0
    exp = token.lower().split("e")[1] if "e" in token.lower() else "0"
    return 10.0 ** (int(exp) - len(mantissa.split(".")[1]))


def assert_summary_close(a: str, b: str, rel=1e-5, abs=1e-6):  # noqa: A002
    """Same text; numbers equal within the tolerance.

    Printed numbers are rounded, so two values a few ulp apart can straddle a
    rounding boundary (0.58906 against 0.58907, a 1.7e-5 relative change);
    one unit in the last printed digit is also accepted. The underlying
    attributes are compared at full precision separately.
    """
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
                unit = max(_last_digit(u), _last_digit(v)) * (1 + 1e-9)
                close = pytest.approx(fu, rel=rel, abs=max(abs, unit), nan_ok=True)
                assert fv == close, (xa, xb)


def assert_attribute_parity(ref, ours, tol=None, skip=()):
    """Compare every public attribute of ``ref`` (spreg) with ``ours``."""
    tol = DEFAULT_TOL | (tol or {})
    names = {a for a in vars(ref) if not a.startswith("_")}
    missing = names - set(vars(ours))
    assert not missing, f"missing spreg attributes: {sorted(missing)}"
    for attr in sorted((names | set(PROPERTIES)) - SPECIAL - set(skip)):
        rtol, atol = tol.get(attr, FALLBACK_TOL)
        assert_close(getattr(ref, attr), getattr(ours, attr), rtol, atol, attr)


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
    summary_rel=1e-5,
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
    summary_rel, output_rtol : float
        Tolerances on the summary numbers and the ``output`` table.

    Returns
    -------
    ref, ours
    """
    kwargs = kwargs or {}
    ref = ref_cls(*args, **kwargs)
    ours = our_cls(*(our_args or args), **kwargs, **(our_kwargs or {}))
    assert_attribute_parity(ref, ours, tol, skip)
    if "summary" not in skip:
        assert_summary_close(ref.summary, ours.summary, rel=summary_rel)
    if "output" not in skip:
        pd.testing.assert_frame_equal(ours.output, ref.output, rtol=output_rtol)
    return ref, ours
