"""Input checks and naming rules of the spreg-compatible facades.

torchspreg's own versions of the :mod:`spreg.user_output` helpers the facades
use, so that names, warnings and errors are the same as spreg's without
importing spreg (#82). The behaviour follows spreg 1.9.2; the one difference
is that :func:`check_y` leaves out spreg's stray ``print`` of the type.

Portions follow spreg (BSD-3-Clause):
Copyright (c) 2007-, PySAL Developers. All rights reserved.
"""

from __future__ import annotations

import contextlib
import copy
import warnings
from itertools import compress

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse
from scipy.sparse import hstack as sp_hstack

__all__ = [
    "check_arrays",
    "check_constant",
    "check_endog",
    "check_numeric_bool",
    "check_spat_diag",
    "check_y",
    "set_name_ds",
    "set_name_h",
    "set_name_q",
    "set_name_q_sp",
    "set_name_spatial_lags",
    "set_name_w",
    "set_name_x",
    "set_name_y",
    "set_name_yend",
    "set_name_yend_sp",
    "set_robust",
]

_REIMPLEMENTED: dict[str, str] = {
    "spreg.user_output (check_arrays, check_y, check_endog, check_constant, "
    "check_numeric_bool, check_spat_diag)": (
        "torchspreg._user: the same checks, messages and warnings"
    ),
    "spreg.user_output (set_name_ds, set_name_y, set_name_x, set_name_yend, "
    "set_name_q, set_name_h, set_name_yend_sp, set_name_spatial_lags, "
    "set_name_q_sp, set_name_w, set_robust)": ("torchspreg._user: the same names"),
}


# --------------------------------------------------------------------- names
def set_name_ds(name_ds):
    """Data set name, ``"unknown"`` if not given."""
    return name_ds or "unknown"


def set_name_y(name_y):
    """Dependent variable name, ``"dep_var"`` if not given."""
    return name_y or "dep_var"


def set_name_x(name_x, x, constant=False):
    """Regressor names with ``"CONSTANT"`` first unless ``constant``.

    Without names: ``var_1, var_2, ...`` for the columns of ``x`` (which holds
    the constant column unless ``constant``).
    """
    if not name_x:
        name_x = [f"var_{i + 1}" for i in range(x.shape[1] - 1 + int(constant))]
    else:
        name_x = name_x[:]
    if not constant:
        name_x.insert(0, "CONSTANT")
    return name_x


def set_name_yend(name_yend, yend):
    """Endogenous variable names: ``endogenous_1, ...`` if not given."""
    if yend is None:
        return []
    if not name_yend:
        return [f"endogenous_{i + 1}" for i in range(len(yend[0]))]
    return name_yend[:]


def set_name_q(name_q, q, q_lags=0):
    """Instrument names: ``instrument_1, ...`` (or ``lag_1, ...``) if not given."""
    if q is not None:
        if not name_q:
            return [f"instrument_{i + 1}" for i in range(len(q[0]))]
        return name_q[:]
    if q_lags > 0:
        if not name_q:
            return [f"lag_{i + 1}" for i in range(q_lags)]
        return name_q[:]
    return []


def set_name_yend_sp(name_y):
    """Name of the spatial lag of ``y``: ``W_<name_y>``."""
    return "W_" + name_y


def set_name_spatial_lags(names, w_lags, slx_vars="all", additional=0):
    """``W_x, W2_x, ...`` for ``w_lags`` lags of ``names``.

    ``slx_vars`` other than ``"all"`` is a boolean mask of ``names``. With
    ``additional > 0`` returns ``(lag_names, extra_names)``, the extra lags
    numbered after the first ``w_lags``.
    """
    if slx_vars != "all":
        names = list(compress(names, slx_vars))
    lag_names = ["W_" + s for s in names]
    for i in range(w_lags - 1):
        lag_names += [f"W{i + 2}_{s}" for s in names]
    if additional > 0:
        extra = []
        for j in range(additional):
            extra += [f"W{j + w_lags + 1}_{s}" for s in names]
        return lag_names, extra
    return lag_names


def set_name_q_sp(name_x, w_lags, name_q, lag_q, force_all=False):
    """Names of the spatial instruments ``W x, W^2 x, ...`` (spreg's numbering).

    The constant (first of ``name_x``) is dropped unless ``force_all``; the
    instruments ``name_q`` are lagged too when ``lag_q``. A variable that is
    itself a lag ``W_v`` continues ``v``'s numbering, and a name that already
    exists gets the next free power.
    """
    names = name_x if force_all else name_x[1:]
    if lag_q:
        names = names + name_q
    out = []
    existing = set(names)
    count: dict[str, int] = {}
    for name in names:
        if not name.startswith("W_"):
            count[name] = 2
        elif name[2:] not in count:
            count[name[2:]] = 2
    for _ in range(w_lags):
        for name in names:
            if name.startswith("W_"):
                base = name[2:]
                lag_name = f"W{count[base]}_{base}"
                count[base] += 1
            elif "W_" + name not in existing:
                lag_name = "W_" + name
            else:
                lag_name = f"W{count[name]}_{name}"
                count[name] += 1
            out.append(lag_name)
            existing.add(lag_name)
    return out


def set_name_h(name_x, name_q):
    """Names of the instrument matrix ``H = [X, Q]``."""
    return name_x + name_q


def set_robust(robust):
    """``"unadjusted"`` when no robust covariance is asked for."""
    return robust or "unadjusted"


def set_name_w(name_w, w):
    """Weights name: ``None`` without weights, else ``name_w`` or ``"unknown"``."""
    if w is None:
        return None
    return "unknown" if name_w is None else name_w


# -------------------------------------------------------------------- checks
def check_numeric_bool(array) -> None:
    """Reject boolean, non-numeric and non-finite input (``None`` passes)."""
    if array is None:
        return
    if issparse(array):
        array = array.data
    if np.issubdtype(array.dtype, np.bool_):
        raise ValueError(
            "The array contains boolean elements, which are not supported. "
            "Please convert them to integers."
        )
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(
            "The array contains non-numeric elements, which are not supported."
        )
    if not np.isfinite(array).all():
        raise ValueError(
            "The array contains NaN or infinite values, which are not supported."
        )


def check_arrays(*arrays) -> int:
    """Check 2-D, more rows than columns, finite and equal length; return n.

    ``None`` entries are skipped; pandas objects are converted first.
    """
    rows = []
    for a in arrays:
        if a is None:
            continue
        if isinstance(a, pd.Series | pd.DataFrame):
            a = a.to_numpy()
        if not isinstance(a, np.ndarray | csr_matrix):
            raise Exception(
                "all input data must be either numpy arrays or sparse csr matrices"
            )
        shape = a.shape
        if len(shape) > 2:
            raise Exception("all input arrays must have two dimensions")
        if len(shape) == 1:
            shape = (shape[0], 1)
        if shape[0] < shape[1]:
            raise Exception("one or more input arrays have more columns than rows")
        if not np.isfinite(a.sum()):
            raise Exception("one or more input arrays have missing/NaN values")
        rows.append(shape[0])
    if len(set(rows)) > 1:
        raise Exception("arrays not all of same length")
    return rows[0]


def check_y(y, n, name_y=None):
    """Return ``y`` as an ``(n, 1)`` array and its name (from pandas if unset)."""
    if isinstance(y, pd.Series | pd.DataFrame):
        if not name_y:
            try:
                name_y = y.name
            except AttributeError:
                name_y = y.columns.to_list()
                if len(name_y) == 1:
                    name_y = name_y[0]
        y = y.to_numpy()
    if not isinstance(y, np.ndarray):
        raise Exception("y must be a numpy array or a pandas Series")
    if y.ndim > 2:
        raise Exception("all input arrays must have two dimensions")
    msg = "y must be a single column array matching the length of other arrays"
    if y.ndim == 1:
        try:
            y = y.reshape(n, 1)
        except ValueError:
            raise Exception(msg) from None
    if y.shape != (n, 1):
        raise Exception(msg)
    check_numeric_bool(y)
    return y, name_y


def check_endog(arrays, names):
    """Convert pandas entries of ``arrays`` (names from them if unset), make
    1-D arrays columns, and check each; return ``(*arrays, *names)``.
    ``arrays`` and ``names`` are lists, updated in place as in spreg."""
    for i in range(len(arrays)):
        if isinstance(arrays[i], pd.Series | pd.DataFrame):
            if not names[i]:
                try:
                    names[i] = [arrays[i].name]
                except AttributeError:
                    names[i] = arrays[i].columns.to_list()
            arrays[i] = arrays[i].to_numpy()
        if arrays[i] is not None and arrays[i].ndim == 1:
            arrays[i].shape = (arrays[i].shape[0], 1)
        check_numeric_bool(arrays[i])
    return (*arrays, *names)


def check_spat_diag(spat_diag, w, robust=None, slx_lags=None):
    """Turn spatial diagnostics off where spreg does; return ``(spat_diag, warn)``.

    Off for HAC, and for SLX models with libpysal kernel weights.
    """
    warn = None
    if robust == "hac" and spat_diag:
        warn = (
            "Spatial diagnostics are not available for HAC estimation.\n"
            "Hence, spatial diagnostics have been disabled for this model."
        )
        spat_diag = False
    if spat_diag and slx_lags and slx_lags > 0 and _is_libpysal_kernel(w):
        warn = (
            "\nSpatial diagnostics are not currently available for SLX models "
            "with kernel weights.\nHence, spatial diagnostics have been disabled "
            "for this model."
        )
        spat_diag = False
    return spat_diag, warn


def _is_libpysal_kernel(w) -> bool:
    from libpysal.weights import Kernel

    return isinstance(w, Kernel)


def check_constant(x, name_x=None, just_rem=False):
    """Drop constant columns of ``x`` and, unless ``just_rem``, prepend ones.

    Returns ``(x, kept_names, warn)``; ``warn`` names the removed columns.
    Names come from a pandas ``x`` when ``name_x`` is None.
    """
    if isinstance(x, pd.Series | pd.DataFrame):
        if name_x is None:
            try:
                name_x = x.columns.to_list()
            except AttributeError:
                name_x = [x.name]
        x = x.to_numpy()
    check_numeric_bool(x)
    xc = copy.copy(x)
    keep_x = copy.copy(name_x)
    warn = None
    if xc.ndim == 1:
        xc = xc.reshape(-1, 1)
    if isinstance(xc, np.ndarray):
        diffs = np.ptp(xc, axis=0)
        if np.any(diffs == 0):
            xc = np.delete(xc, np.nonzero(diffs == 0), 1)
    else:
        with _sparse_matrix_ok():
            diffs = (xc.max(axis=0).toarray() - xc.min(axis=0).toarray())[0]
            if np.any(diffs == 0):
                xc = xc[:, np.nonzero(diffs > 0)[0]]
    if np.any(diffs == 0):
        dropped = np.nonzero(diffs == 0)[0]
        if keep_x:
            removed = [keep_x[i] for i in dropped]
            warn = f"Variable(s) {removed} removed for being constant."
            keep_x[:] = [keep_x[i] for i in np.nonzero(diffs > 0)[0]]
        elif dropped.size == 1:
            warn = "One variable has been removed for being constant."
        else:
            warn = f"{dropped.size} variables have been removed for being constant."
    if just_rem:
        return xc, keep_x, warn
    ones = np.ones((xc.shape[0], 1))
    if isinstance(xc, np.ndarray):
        return np.hstack((ones, xc)), keep_x, warn
    with _sparse_matrix_ok():
        return sp_hstack((ones, xc), format="csr"), keep_x, warn


@contextlib.contextmanager
def _sparse_matrix_ok():
    """Keep a caller's scipy ``*_matrix`` type, as spreg does, without
    repeating scipy's deprecation of those classes (scipy >= 2.0) for each
    internal step; the caller already gets it when building the matrix."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".* is being replaced by", DeprecationWarning)
        yield
