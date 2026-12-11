"""torchspreg without spreg, and the summary style option (#82).

The models here are the ones no other test fits without spreg (the rest of the
suite fits the others in the CI environment without spreg, ``ci/314-min.yaml``).
Nothing here uses spreg unless a test says so.
"""

import contextlib
import importlib
import io

import numpy as np
import pytest
from _nospreg import have_spreg, stub_removed

import torchspreg
from torchspreg import _style

HAVE_SPREG = have_spreg()


@pytest.fixture
def data(columbus):
    rng = np.random.default_rng(0)
    y, x, w = columbus["y"], columbus["x"], columbus["w"]
    n = y.shape[0]
    yend = x[:, 1:] + rng.normal(size=(n, 1))
    q = rng.normal(size=(n, 1)) + yend
    yb = (y > np.median(y)).astype(float)
    return {"y": y, "x": x, "w": w, "yend": yend, "q": q, "xs": x[:, :1], "yb": yb}


def _panel(w, t=3):
    rng = np.random.default_rng(1)
    n = w.n
    x = rng.normal(size=(n, t))
    y = 1.0 + 0.5 * x + rng.normal(size=(n, t))
    return y, x


_CASES = {
    "BaseOLS": lambda d: torchspreg.BaseOLS(
        d["y"], np.hstack([np.ones_like(d["y"]), d["x"]])
    ),
    "BaseWLS": lambda d: torchspreg.BaseWLS(
        d["y"],
        np.hstack([np.ones_like(d["y"]), d["x"]]),
        np.full((d["y"].shape[0], 1), 2.0),
    ),
    "BaseTSLS": lambda d: torchspreg.BaseTSLS(
        d["y"], np.hstack([np.ones_like(d["y"]), d["xs"]]), d["yend"], d["q"]
    ),
    "BaseGM_Lag": lambda d: torchspreg.BaseGM_Lag(
        d["y"], np.hstack([np.ones_like(d["y"]), d["x"]]), w=d["w"]
    ),
    "BaseProbit": lambda d: torchspreg.BaseProbit(
        d["yb"], np.hstack([np.ones_like(d["y"]), d["x"]])
    ),
    "GM_Error": lambda d: torchspreg.GM_Error(d["y"], d["x"], d["w"]),
    "GM_Endog_Error": lambda d: torchspreg.GM_Endog_Error(
        d["y"], d["xs"], d["yend"], d["q"], d["w"]
    ),
    "GM_Endog_Error_Het": lambda d: torchspreg.GM_Endog_Error_Het(
        d["y"], d["xs"], d["yend"], d["q"], d["w"]
    ),
    "GM_Endog_Error_Hom": lambda d: torchspreg.GM_Endog_Error_Hom(
        d["y"], d["xs"], d["yend"], d["q"], d["w"]
    ),
    "GM_Combo_Het": lambda d: torchspreg.GM_Combo_Het(d["y"], d["x"], w=d["w"]),
    "TSLS_Endog_Regimes": lambda d: torchspreg.TSLS_Endog_Regimes(
        d["y"], d["xs"], d["yend"], d["q"], w=d["w"], n_clusters=2, quorum=8
    ),
    "GM_Lag_Endog_Regimes": lambda d: torchspreg.GM_Lag_Endog_Regimes(
        d["y"], d["x"], d["w"], n_clusters=2, quorum=8, spat_impacts=None
    ),
    "Panel_FE_Lag": lambda d: torchspreg.Panel_FE_Lag(*_panel(d["w"]), d["w"]),
    "Panel_FE_Error": lambda d: torchspreg.Panel_FE_Error(*_panel(d["w"]), d["w"]),
    "Panel_RE_Lag": lambda d: torchspreg.Panel_RE_Lag(*_panel(d["w"]), d["w"]),
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_fits(data, name):
    """Each model fits and, if it has one, prints its summary."""
    with warnings_ignored():
        reg = _CASES[name](data)
    assert np.all(np.isfinite(np.asarray(reg.betas, dtype=float)))
    if hasattr(reg, "summary"):
        assert "END OF REPORT" in reg.summary


def test_diagnostics(data):
    """LMtests and MoranRes run on an OLS fit."""
    ols = torchspreg.OLS(data["y"], data["x"])
    lm = torchspreg.LMtests(ols, data["w"])
    assert np.isfinite(lm.lme[0])
    assert np.isfinite(torchspreg.MoranRes(ols, data["w"], z=True).I)


@contextlib.contextmanager
def warnings_ignored():
    """The endogenous-regimes models warn about small clusters on columbus."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


# -- summary style -------------------------------------------------------------
def test_default_style():
    assert torchspreg.get_summary_style() == "torchspreg"


def test_unknown_style():
    with pytest.raises(ValueError, match="summary style must be one of"):
        torchspreg.set_summary_style("stata")
    assert torchspreg.get_summary_style() == "torchspreg"


@pytest.mark.skipif(HAVE_SPREG, reason="spreg is installed")
def test_spreg_style_without_spreg():
    """Asking for spreg's report without spreg names the extra to install."""
    with (
        stub_removed(),
        pytest.raises(ImportError, match=r'pip install "torchspreg\[spreg\]"'),
    ):
        torchspreg.set_summary_style("spreg")
    assert torchspreg.get_summary_style() == "torchspreg"


@pytest.mark.skipif(not HAVE_SPREG, reason="needs spreg")
def test_spreg_style_builds_with_spreg(columbus, monkeypatch):
    """Under the spreg style, spreg's output builds the summary."""
    spreg_output = importlib.import_module("spreg.output")
    calls = []
    real = spreg_output.output

    def spy(**kwargs):
        calls.append(type(kwargs["reg"]).__name__)
        return real(**kwargs)

    monkeypatch.setattr(spreg_output, "output", spy)
    y, x, w = columbus["y"], columbus["x"], columbus["w"]
    ours = torchspreg.ML_Lag(y, x, w).summary
    calls.clear()  # the exact-report fixture also runs spreg's output
    with torchspreg.set_summary_style("spreg"):
        assert torchspreg.get_summary_style() == "spreg"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            theirs = torchspreg.ML_Lag(y, x, w).summary
    assert calls == ["ML_Lag"]
    assert out.getvalue() == ""  # spreg's stray print is swallowed (#117)
    assert torchspreg.get_summary_style() == "torchspreg"
    assert theirs == ours


@pytest.mark.skipif(not HAVE_SPREG, reason="needs spreg")
def test_set_style_for_the_session(columbus):
    """Called without ``with``, the style stays until it is set again."""
    torchspreg.set_summary_style("spreg")
    assert torchspreg.get_summary_style() == "spreg"
    torchspreg.set_summary_style("torchspreg")
    assert _style.get_summary_style() == "torchspreg"
