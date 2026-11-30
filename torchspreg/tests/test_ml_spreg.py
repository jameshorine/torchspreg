"""Parity of the spreg-style facades with spreg itself."""

import numpy as np
import pandas as pd
import pytest
import spreg
from _parity import ITER_PARAM, ITER_RTOL, assert_attribute_parity, assert_summary_close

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
#: ML_Lag / ML_Error are iterative (_parity.DEFAULT_TOL); y and x as given
TOL = {"x": (0, 0)}
#: compared separately: text, table, and spreg's 'full' multipliers (np.float64
#: where ours are float)
SKIP = ("summary", "output", "sp_multipliers")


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
    # vm (spreg's cached property) and z_stat (p as |z|) included
    assert_attribute_parity(ref, ours, TOL, skip=SKIP)


@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.parametrize("vm", [False, True])
def test_summary_matches(request, model, vm):
    ref, ours = _fit_pair(request, model, "columbus", "graph", "full", vm=vm)
    assert_summary_close(ref.summary, ours.summary, rel=ITER_RTOL)
    pd.testing.assert_frame_equal(ours.output, ref.output, rtol=ITER_RTOL)


def test_lag_impacts_match(columbus):
    ref = spreg.ML_Lag(columbus["y"], columbus["x"], columbus["w"])
    ours = torchspreg.ML_Lag(columbus["y"], columbus["x"], columbus["w"])
    a, b = ref.sp_multipliers["simple"], ours.sp_multipliers["simple"]
    np.testing.assert_allclose(
        np.asarray(b, dtype=float), np.asarray(a, dtype=float), rtol=ITER_RTOL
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
        float(getattr(ref, key)), abs=ITER_PARAM[1]
    )
    np.testing.assert_allclose(ours.vm, ref.vm, rtol=ITER_RTOL)
    assert "METHOD = CHEB" in ours.summary.upper()


def test_unsupported_options(columbus):
    y, x, w = columbus["y"], columbus["x"], columbus["w"]
    with pytest.raises(ValueError, match="At least 2 regimes"):  # ML_Error_Regimes
        torchspreg.ML_Error(y, x, w, regimes=np.zeros(49))
    with pytest.raises(ValueError, match="unsupported method"):
        torchspreg.ML_Lag(y, x, w, method="magic")
    m = torchspreg.ML_Lag(y, x, w, spat_impacts=None)
    assert not hasattr(m, "sp_multipliers")


def test_default_names(columbus):
    m = torchspreg.ML_Error(columbus["y"], columbus["x"], columbus["w"])
    assert m.name_x == ["CONSTANT", "var_1", "var_2", "lambda"]
    assert m.name_w == "unknown" and m.name_ds == "unknown"
    assert m.name_y == "dep_var"
