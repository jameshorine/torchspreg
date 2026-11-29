import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pytest
from libpysal.graph import Graph

from torchspreg import PrecisionWarning

# Registered here rather than in pyproject.toml so they also apply to the
# installed test suite (pytest --pyargs torchspreg).
_MARKERS = (
    "mps: requires an Apple MPS device",
    "cuda: requires a CUDA device",
    "slow: long-running test",
)
_FILTERS = (
    "error",
    # torch emits this whenever a sparse CSR tensor is constructed
    "ignore:Sparse CSR tensor support is in beta:UserWarning",
    # --- upstream warnings raised inside spreg (the reference implementation) ---
    # ML_Error passes tol= to the bounded scalar minimizer
    "ignore:Method 'bounded' does not support relative tolerance:RuntimeWarning",
    # spreg.output uses DataFrame methods with inplace=True (pandas >= 3.1)
    "ignore:The inplace keyword in DataFrame:Warning",
    # spreg.w_utils.symmetrize sets ndarray.shape (numpy >= 2.5)
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning",
    # scipy 2.0 (dev) deprecates the sparse *_matrix classes and identity/eye/diags;
    # spreg, libpysal and pandas still use them. Filtered by module, so the same
    # calls in torchspreg still fail the tests.
    "ignore:.* is being replaced by:DeprecationWarning:(spreg|libpysal|pandas)",
    # spreg.output._summary_chow formats the (1, 1) array u'u with "%f" (numpy < 2.5;
    # numpy >= 2.5 raises and spreg drops the Chow block from the summary; #133)
    "ignore:Conversion of an array with ndim > 0 to a scalar:DeprecationWarning:spreg",
    # spreg.diagnostics.condition_index casts complex eigenvalues to float
    "ignore:Casting complex values to real:numpy.exceptions.ComplexWarning:spreg",
    # tests that build csr_matrix inputs, as libpysal does, to call spreg directly
    "ignore:.* is being replaced by:DeprecationWarning:test_",
    # spreg.sputils.spinv passes CSR to splu / spsolve
    "ignore:splu converted its input to CSC format:Warning",
    "ignore:spsolve is more efficient when sparse b is in the CSC:Warning",
)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="also run tests marked slow (scale tests; CI runs them)",
    )


def pytest_configure(config):
    for marker in _MARKERS:
        config.addinivalue_line("markers", marker)
    for f in _FILTERS:
        config.addinivalue_line("filterwarnings", f)


def pytest_collection_modifyitems(config, items):
    # slow tests are opt-in: --runslow, or selected explicitly with -m slow
    markexpr = config.getoption("markexpr", "") or ""
    if config.getoption("--runslow") or (
        "slow" in markexpr and "not slow" not in markexpr
    ):
        return
    skip = pytest.mark.skip(reason="slow test: pass --runslow to run it")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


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
