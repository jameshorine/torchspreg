"""The Chow block and ``output_chow`` exist on every numpy (#255)."""

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import pytest
from _parity import without_dropped_chow
from libpysal.graph import Graph

import torchspreg


@pytest.fixture(scope="module")
def columbus():
    gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
    w = Graph.build_contiguity(gdf, rook=False).transform("r")
    return gdf[["CRIME"]].values, gdf[["INC", "HOVAL"]].values, w, gdf["NSA"].values


@pytest.mark.parametrize(
    "model", ["OLS_Regimes", "ML_Lag_Regimes", "GM_Error_Het_Regimes"]
)
def test_output_chow_on_every_numpy(columbus, model):
    y, x, w, regimes = columbus
    kw = {} if model == "OLS_Regimes" else {"w": w}
    m = getattr(torchspreg, model)(y, x, regimes=regimes, **kw)
    assert isinstance(m.output_chow, pd.DataFrame)
    assert m.output_chow["var_names"].iloc[-1] == "Global test"
    assert "REGIMES DIAGNOSTICS" in m.summary
    assert "Overall SSR" in m.summary
    # the global test in the table is the one in ``chow``
    assert m.output_chow["value"].iloc[-1] == pytest.approx(m.chow.joint[0])


_BLOCK = (
    "\nREGIMES DIAGNOSTICS\nOverall SSR         :        100.00\n"
    "\n- CHOW TEST -\n                 VARIABLE        DF        VALUE           PROB\n"
    "         Global test              3          1.000           0.8000\n"
)
_WITH = "HEAD\nRegimes variable: r\n" + _BLOCK + "TAIL\n"
_WITHOUT = "HEAD\nRegimes variable: r\nTAIL\n"


def test_exception_removes_only_the_dropped_block(monkeypatch):
    monkeypatch.setattr(np, "__version__", "2.5.0")
    assert without_dropped_chow(_WITH, _WITHOUT) == (_WITHOUT, _WITHOUT)
    assert without_dropped_chow(_WITHOUT, _WITH) == (_WITHOUT, _WITHOUT)
    # both or neither have the block: compared as they are
    assert without_dropped_chow(_WITH, _WITH) == (_WITH, _WITH)
    assert without_dropped_chow(_WITHOUT, _WITHOUT) == (_WITHOUT, _WITHOUT)
    # any other difference still shows
    a, b = without_dropped_chow(_WITH.replace("HEAD", "OTHER"), _WITHOUT)
    assert a != b


def test_no_exception_before_numpy_2_5(monkeypatch):
    monkeypatch.setattr(np, "__version__", "2.4.9")
    assert without_dropped_chow(_WITH, _WITHOUT) == (_WITH, _WITHOUT)
