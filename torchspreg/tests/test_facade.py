"""The shared spreg-compatible facade layer and its parity harness."""

import copy
import json
import pkgutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import spreg
from _parity import (
    CLOSED_RTOL,
    ITER_PARAM,
    ITER_RTOL,
    PROPERTIES,
    assert_attribute_parity,
    assert_p_close,
    assert_spreg_parity,
)
from scipy import stats

import torchspreg
from torchspreg import _spreg_compat as C  # noqa: N812
from torchspreg._facade import SpregFacade
from torchspreg.operators import as_operator

DATA = Path(__file__).parent / "data"
MODELS = {
    "lag": (spreg.ML_Lag, torchspreg.ML_Lag),
    "error": (spreg.ML_Error, torchspreg.ML_Error),
}
NAMES = {
    "columbus": dict(name_y="HOVAL", name_x=["INC", "CRIME"], name_ds="columbus"),
    "baltim": dict(name_y="PRICE", name_x=["NROOM", "AGE", "SQFT"], name_w="knn4"),
}


def test_no_spreg_at_run_time():
    """torchspreg imports, fits and prints its summary with spreg blocked (#82)."""
    code = textwrap.dedent(
        """
        import builtins, sys
        real = builtins.__import__
        def guard(name, *args, **kwargs):
            if name == "spreg" or name.startswith("spreg."):
                raise ImportError("spreg is blocked")
            return real(name, *args, **kwargs)
        builtins.__import__ = guard
        import numpy as np
        import scipy.sparse as sp
        import torchspreg
        rng = np.random.default_rng(0)
        n = 49
        A = sp.csr_matrix(rng.random((n, n)) * (rng.random((n, n)) < 0.1))
        A = A + A.T
        A.setdiag(0)
        A.eliminate_zeros()
        A.data[:] = 1.0
        d = np.asarray(A.sum(1)).ravel()
        d[d == 0] = 1.0
        W = sp.diags(1.0 / d) @ A
        x = rng.normal(size=(n, 2))
        y = x @ [1.0, -1.0] + rng.normal(size=n)
        ols = torchspreg.OLS(y, x, w=W, spat_diag=True)
        for model in (ols, torchspreg.ML_Lag(y, x, W)):
            assert "END OF REPORT" in model.summary
        assert not any(m == "spreg" or m.startswith("spreg.") for m in sys.modules)
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_reused_is_empty():
    """No spreg helper runs at run time (#82)."""
    assert C.REUSED == {}


def test_reimplemented_keeps_snapshot():
    """The per-module ``_REIMPLEMENTED`` dicts keep every pre-#107 entry.

    New estimators add entries, so the snapshot (131 entries, equal to the
    merged dict when it was taken) must be a subset, unchanged.
    """
    snapshot = json.loads((DATA / "reimplemented_snapshot.json").read_text())
    assert snapshot.items() <= C.REIMPLEMENTED.items()


def test_reimplemented_rejects_duplicates(monkeypatch):
    key = next(iter(torchspreg.ols._REIMPLEMENTED))
    monkeypatch.setitem(torchspreg.probit._REIMPLEMENTED, key, "twice")
    with pytest.raises(ValueError, match="is in both"):
        C.collect_reimplemented()


def test_compat_unknown_attribute():
    with pytest.raises(AttributeError):
        C._not_a_helper  # noqa: B018


@pytest.mark.parametrize("method", ["full", "lu", "ord"])
@pytest.mark.parametrize("model", ["lag", "error"])
@pytest.mark.parametrize(
    ("data_name", "w_key"), [("columbus", "graph"), ("baltim", "w")]
)
def test_ml_facades_full_parity(request, model, data_name, w_key, method):
    data = request.getfixturevalue(data_name)
    ref_cls, our_cls = MODELS[model]
    kw = dict(method=method, vm=True, **NAMES[data_name])
    _, ours = assert_spreg_parity(
        ref_cls,
        our_cls,
        (data["y"], data["x"], data["w"]),
        kw,
        our_args=(data["y"], data["x"], data[w_key]),
    )
    assert isinstance(ours, SpregFacade)
    assert ours.torch_fit.model == model


@pytest.mark.parametrize("model", ["lag", "error"])
def test_pandas_inputs_and_constant_warning(columbus, model):
    gdf = columbus["gdf"].assign(ONE=1.0)
    y, x = gdf["HOVAL"], gdf[["INC", "ONE", "CRIME"]]
    ref_cls, our_cls = MODELS[model]
    ref, ours = assert_spreg_parity(
        ref_cls, our_cls, (y, x, columbus["w"]), our_args=(y, x, columbus["graph"])
    )
    assert "removed for being constant" in ours.warning
    assert ours.name_y == "HOVAL" and ours.name_x[:3] == ["CONSTANT", "INC", "CRIME"]


def test_harness_detects_a_mismatch(columbus):
    args = (columbus["y"], columbus["x"], columbus["w"])
    ref, ours = spreg.ML_Lag(*args), torchspreg.ML_Lag(*args)
    ours.betas = ours.betas * (1 + 1e-4)
    with pytest.raises(AssertionError, match="betas"):
        assert_attribute_parity(ref, ours)
    del ours.pr2_e
    with pytest.raises(AssertionError, match="pr2_e"):
        assert_attribute_parity(ref, ours)


def test_policy_detects_differences(columbus):
    """The tolerance policy still fails a result moved past it (issue #141)."""
    args = (columbus["y"], columbus["x"], columbus["w"])
    ref, ours = spreg.ML_Lag(*args), torchspreg.ML_Lag(*args)
    assert_attribute_parity(ref, ours)
    for attr, move in (
        ("betas", lambda b: b * (1 + 3 * ITER_RTOL)),
        ("rho", lambda r: r + 3 * ITER_PARAM[1]),
        ("u", lambda u: u + np.eye(len(u), 1) * 3 * ITER_RTOL * np.abs(u).max()),
    ):
        moved = copy.copy(ours)
        setattr(moved, attr, move(getattr(ours, attr)))
        with pytest.raises(AssertionError, match=attr):
            assert_attribute_parity(ref, moved)
    # the coefficient nearest 0 (in standard errors) moved past its floor
    se = np.sqrt(np.diag(ref.vm))[:, None]
    i = int(np.argmin(np.abs(ref.betas) / se))
    moved = copy.copy(ours)
    moved.betas = ours.betas.copy()
    moved.betas[i] += 3 * ITER_RTOL * (abs(ref.betas[i, 0]) + se[i, 0])
    with pytest.raises(AssertionError, match="betas"):
        assert_attribute_parity(ref, moved)
    # a (statistic, p) test: p moved as a 3 x ITER_RTOL move of the statistic
    test = (9.0, float(2 * stats.norm.sf(9.0)))
    near = (test[0], float(2 * stats.norm.sf(9.0 * (1 + 0.3 * ITER_RTOL))))
    far = (test[0], float(2 * stats.norm.sf(9.0 * (1 + 3 * ITER_RTOL))))
    tests = [SimpleNamespace(test=t) for t in (test, near, far)]
    assert_attribute_parity(tests[0], tests[1], skip=PROPERTIES)
    with pytest.raises(AssertionError, match="test"):
        assert_attribute_parity(tests[0], tests[2], skip=PROPERTIES)
    # closed form: 10 x CLOSED_RTOL fails, though within the iterative policy
    ref, ours = spreg.OLS(*args[:2]), torchspreg.OLS(*args[:2])
    assert_attribute_parity(ref, ours, closed=True)
    ours.betas = ours.betas * (1 + 10 * CLOSED_RTOL)
    assert_attribute_parity(ref, ours)
    with pytest.raises(AssertionError, match="betas"):
        assert_attribute_parity(ref, ours, closed=True)
    # p-values as statistics: a tiny p moved 3 x ITER_RTOL in z fails
    z = np.array([2.0, 9.0])
    p = 2 * stats.norm.sf(z)
    assert_p_close(2 * stats.norm.sf(z * (1 + 0.3 * ITER_RTOL)), p)
    with pytest.raises(AssertionError):
        assert_p_close(2 * stats.norm.sf(z * (1 + 3 * ITER_RTOL)), p)


class _Toy(SpregFacade):
    """A minimal facade: TSLS-style inputs, no fit."""

    def __init__(self, y, x, yend=None, q=None, w=None, **names):
        name_w = names.pop("name_w", None)
        self.y, self.x, self.yend, self.q = self._check_data(y, x, yend, q, **names)
        self.op = self._set_weights(w, name_w, required=False)


def test_base_names_and_weights(columbus):
    y, x, w = columbus["y"], columbus["x"], columbus["graph"]
    toy = _Toy(y, x[:, :1], yend=x[:, 1:], q=y * 2, w=w, name_ds="col")
    assert toy.name_x == ["CONSTANT", "var_1"]
    assert toy.name_yend == ["endogenous_1"]
    assert toy.name_q == ["instrument_1"]
    assert toy.name_h == ["CONSTANT", "var_1", "instrument_1"]
    assert (toy.name_ds, toy.name_y, toy.name_w) == ("col", "dep_var", "unknown")
    assert toy.op.n == 49 and toy.x.shape == (49, 2)

    plain = _Toy(y, x)
    assert plain.op is None and plain.name_w is None
    assert not hasattr(plain, "name_yend") and not hasattr(plain, "name_q")
    with pytest.raises(ValueError, match="w must be provided"):
        SpregFacade()._set_weights(None)
    with pytest.raises(ValueError, match="data have 10 rows"):
        _Toy(y[:10], x[:10], w=w)


def test_weights_operator_input(columbus):
    op = as_operator(columbus["graph"])
    m = torchspreg.ML_Error(columbus["y"], columbus["x"], op, name_w="queen")
    ref = spreg.ML_Error(columbus["y"], columbus["x"], columbus["w"], name_w="queen")
    assert m.name_w == "queen"
    assert m.lam == pytest.approx(ref.lam, abs=ITER_PARAM[1])
    assert m.device == op.device and m.dtype == op.dtype


def test_set_output_and_set_fit():
    reg = SpregFacade()
    reg._set_fit("fit", x=np.ones((5, 3)), y=np.arange(5.0)[:, None])
    assert (reg.n, reg.k, reg.torch_fit) == (5, 3, "fit")
    assert reg.mean_y == 2.0
    reg._set_output(["CONSTANT", "a", "rho"], ["o", "x", "rho"])
    expected = pd.DataFrame(
        {
            "var_names": ["CONSTANT", "a", "rho"],
            "var_type": ["o", "x", "rho"],
            "regime": 0,
            "equation": 0,
        }
    )
    pd.testing.assert_frame_equal(reg.output, expected)
    assert reg._impacts(None) is None


def test_slx_names_and_columns(columbus):
    y, x, w = columbus["y"], columbus["x"], columbus["graph"]
    toy = _Toy(y, x, w=w, name_x=["INC", "CRIME"])
    X, xs, k_lagged = toy._slx(toy.op, toy.x)
    assert X is toy.x and xs is toy.x and k_lagged == 0
    assert (toy.slx_lags, toy.slx_vars) == (0, "All")
    X, xs, k_lagged = toy._slx(toy.op, toy.x, 2, [False, True])
    assert toy.name_x == ["CONSTANT", "INC", "CRIME", "W_CRIME", "W2_CRIME"]
    assert k_lagged == 1 and xs.shape == (49, 5) and tuple(X.shape) == (49, 5)
    np.testing.assert_array_equal(xs[:, :3], toy.x)
    np.testing.assert_allclose(xs[:, 3], toy.op.to_scipy() @ toy.x[:, 2])


def test_public_exports():
    # the order of __all__ is checked by ruff (RUF022)
    assert all(hasattr(torchspreg, name) for name in torchspreg.__all__)
    for info in pkgutil.iter_modules(torchspreg.__path__):
        if info.name.startswith("_") or info.name == "tests":
            continue
        mod = getattr(torchspreg, info.name)
        assert all(hasattr(mod, name) for name in mod.__all__), info.name
    assert torchspreg.spatial_lags is torchspreg.models.spatial_lags
    assert torchspreg.Impacts is torchspreg.impacts.Impacts
    assert torchspreg.Probit is torchspreg.probit.Probit
    assert torchspreg.NSLX is torchspreg.nslx.NSLX
    assert torchspreg.SURlagIV is torchspreg.sur_lag.SURlagIV
