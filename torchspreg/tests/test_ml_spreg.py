"""Parity of the spreg-style facades with spreg itself."""

import numpy as np
import pandas as pd
import pytest
import spreg

import torchspreg

MODELS = {
    "lag": (spreg.ML_Lag, torchspreg.ML_Lag, "rho"),
    "error": (spreg.ML_Error, torchspreg.ML_Error, "lam"),
}
CASES = [("columbus", "w"), ("columbus", "graph"), ("baltim", "w")]
NAMES = {
    "columbus": dict(
        name_y="HOVAL",
        name_x=["INC", "CRIME"],
        name_ds="columbus",
        name_w="columbus_queen",
    ),
    "baltim": dict(
        name_y="PRICE",
        name_x=["NROOM", "AGE", "SQFT"],
        name_ds="baltim",
        name_w="baltim_knn4",
    ),
}
# attribute -> (rtol, atol)
TOL = {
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
}
DEFAULT_TOL = (1e-6, 1e-6)
SKIP = {
    "summary",
    "output",
    "_cache",
    "_var_type",
    "_ML_Lag__summary",
    "_ML_Error__summary",
    "z_stat",
    "sp_multipliers",
}


def _fit_pair(request, model, data_name, w_key, method, **kw):
    data = request.getfixturevalue(data_name)
    ref_cls, our_cls, _ = MODELS[model]
    names = NAMES[data_name]
    ref = ref_cls(data["y"], data["x"], data["w"], method=method, **names, **kw)
    ours = our_cls(data["y"], data["x"], data[w_key], method=method, **names, **kw)
    return ref, ours


@pytest.mark.parametrize("method", ["full", "ord", "lu"])
@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.parametrize(("data_name", "w_key"), CASES)
def test_attribute_parity(request, model, data_name, w_key, method):
    ref, ours = _fit_pair(request, model, data_name, w_key, method)
    ref_attrs = {a for a in vars(ref) if not a.startswith("_")}
    missing = ref_attrs - set(vars(ours))
    assert not missing, f"missing spreg attributes: {missing}"

    for attr in sorted(ref_attrs - SKIP):
        a, b = getattr(ref, attr), getattr(ours, attr)
        if attr in ("y", "x"):
            np.testing.assert_array_equal(a, b)
            continue
        if isinstance(a, np.ndarray):
            assert isinstance(b, np.ndarray), attr
            assert a.shape == b.shape, attr
            rtol, atol = TOL.get(attr, DEFAULT_TOL)
            scale = max(1.0, float(np.abs(a).max()))
            np.testing.assert_allclose(b, a, rtol=rtol, atol=atol * scale, err_msg=attr)
        elif isinstance(a, float | np.floating):
            assert type(a) is type(b), (attr, type(a), type(b))
            rtol, atol = TOL.get(attr, DEFAULT_TOL)
            assert b == pytest.approx(a, rel=rtol, abs=atol), attr
        else:
            assert a == b, attr

    # vm lives in spreg's property cache
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=2e-6, atol=1e-12)
    for (za, pa), (zb, pb) in zip(ref.z_stat, ours.z_stat, strict=True):
        assert zb == pytest.approx(za, rel=1e-5)
        assert pb == pytest.approx(pa, rel=1e-4, abs=1e-12)


def _assert_summary_close(a: str, b: str, rel=1e-5):
    """Same text; numbers equal up to the optimizer tolerance."""
    la, lb = a.splitlines(), b.splitlines()
    assert len(la) == len(lb)
    for xa, xb in zip(la, lb, strict=True):
        ta, tb = xa.split(), xb.split()
        assert len(ta) == len(tb), (xa, xb)
        for u, v in zip(ta, tb, strict=True):
            try:
                fu, fv = float(u), float(v)
            except ValueError:
                assert u == v, (xa, xb)
            else:
                assert fv == pytest.approx(fu, rel=rel, abs=1e-6), (xa, xb)


@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.parametrize("vm", [False, True])
def test_summary_matches(request, model, vm):
    ref, ours = _fit_pair(request, model, "columbus", "graph", "full", vm=vm)
    _assert_summary_close(ref.summary, ours.summary)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=1e-6)


def test_lag_impacts_match(columbus):
    ref = spreg.ML_Lag(columbus["y"], columbus["x"], columbus["w"])
    ours = torchspreg.ML_Lag(columbus["y"], columbus["x"], columbus["w"])
    a, b = ref.sp_multipliers["simple"], ours.sp_multipliers["simple"]
    np.testing.assert_allclose(
        np.asarray(b, dtype=float), np.asarray(a, dtype=float), rtol=1e-6
    )


@pytest.mark.parametrize("model", ["lag", "error"])
def test_matrix_free_methods_match_full(columbus, model):
    ref_cls, our_cls, key = MODELS[model]
    ref = ref_cls(columbus["y"], columbus["x"], columbus["w"], method="full")
    ours = our_cls(
        columbus["y"],
        columbus["x"],
        columbus["graph"],
        method="cheb",
        probes="exact",
        order=80,
    )
    assert float(getattr(ours, key)) == pytest.approx(
        float(getattr(ref, key)), abs=1e-6
    )
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=1e-5)
    assert "METHOD = CHEB" in ours.summary.upper()


def test_unsupported_options(columbus):
    y, x, w = columbus["y"], columbus["x"], columbus["w"]
    with pytest.raises(NotImplementedError, match="slx"):
        torchspreg.ML_Lag(y, x, w, slx_lags=1)
    with pytest.raises(NotImplementedError, match="regimes"):
        torchspreg.ML_Error(y, x, w, regimes=np.zeros(49))
    with pytest.raises(NotImplementedError, match="simple"):
        torchspreg.ML_Lag(y, x, w, spat_impacts="full")
    with pytest.raises(ValueError, match="unsupported method"):
        torchspreg.ML_Lag(y, x, w, method="magic")
    m = torchspreg.ML_Lag(y, x, w, spat_impacts=None)
    assert not hasattr(m, "sp_multipliers")


def test_default_names(columbus):
    m = torchspreg.ML_Error(columbus["y"], columbus["x"], columbus["w"])
    assert m.name_x == ["CONSTANT", "var_1", "var_2", "lambda"]
    assert m.name_w == "unknown" and m.name_ds == "unknown"
    assert m.name_y == "dep_var"
