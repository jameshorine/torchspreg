import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
from _utils import ACCEL, DEVICES, HAS_CUDA, HAS_MPS, device_dtype  # noqa: F401
from libpysal.graph import Graph

from torchspreg import PrecisionWarning


@pytest.fixture
def quiet_precision():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PrecisionWarning)
        yield


@pytest.fixture
def columbus():
    path = libpysal.examples.get_path("columbus.shp")
    gdf = gpd.read_file(path)
    y = np.array(gdf[["HOVAL"]], dtype=float)
    x = np.array(gdf[["INC", "CRIME"]], dtype=float)
    g = Graph.build_contiguity(gdf, rook=False).transform("r")
    w = g.to_W()
    g_rook = Graph.build_contiguity(gdf, rook=True).transform("r")
    return {"y": y, "x": x, "w": w, "graph": g, "graph_rook": g_rook, "gdf": gdf}


@pytest.fixture
def baltim():
    path = libpysal.examples.get_path("baltim.shp")
    gdf = gpd.read_file(path)
    y = np.array(gdf[["PRICE"]], dtype=float)
    x = np.array(gdf[["NROOM", "AGE", "SQFT"]], dtype=float)
    g = Graph.build_knn(gdf, k=4).transform("r")
    return {"y": y, "x": x, "w": g.to_W(), "graph": g}
