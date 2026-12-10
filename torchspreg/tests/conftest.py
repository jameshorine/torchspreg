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
    # forward-mode autograd (torch.func.jacfwd) loads torch's jvp decompositions,
    # which call torch.jit.script on first use (deprecated in torch; FutureWarning
    # or DeprecationWarning depending on the torch and Python versions)
    "ignore:`torch.jit.script` is (not supported|deprecated):Warning:torch",
    # tests that build csr_matrix inputs, as libpysal does, to call spreg directly
    "ignore:.* is being replaced by:DeprecationWarning:test_",
    # spreg.sputils.spinv passes CSR to splu / spsolve
    "ignore:splu converted its input to CSC format:Warning",
    "ignore:spsolve is more efficient when sparse b is in the CSC:Warning",
)


def pytest_configure(config):
    for marker in _MARKERS:
        config.addinivalue_line("markers", marker)
    for f in _FILTERS:
        config.addinivalue_line("filterwarnings", f)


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


@pytest.fixture(autouse=True)
def _attributes_documented(monkeypatch):
    """Check every model built in a test against its docstring (#250, #251)."""
    from _attrcheck import model_classes, wrap_init

    for cls in model_classes():
        monkeypatch.setattr(cls, "__init__", wrap_init(cls))
