"""torchspreg: matrix-free, differentiable spatial econometrics in PyTorch.

The torch-native core lives in :mod:`torchspreg.models` (``SpatialLag``,
``SpatialError``), :mod:`torchspreg.operators`, :mod:`torchspreg.logdet`,
:mod:`torchspreg.solve` and :mod:`torchspreg.nn`. ``ML_Lag`` and ``ML_Error``
mirror the interface of the corresponding ``spreg`` classes. Example data are in
:mod:`torchspreg.datasets`.
"""

import contextlib
from importlib.metadata import PackageNotFoundError, version

from . import datasets, dgp, nn
from ._config import PrecisionWarning
from .logdet import (
    ChebLogDet,
    DenseLogDet,
    EigLogDet,
    LogDet,
    LULogDet,
    TaylorLogDet,
    make_logdet,
)
from .ml_error import ML_Error
from .ml_lag import ML_Lag
from .models import MLFit, SpatialError, SpatialLag
from .operators import (
    A1Operator,
    A2Operator,
    RasterWeights,
    SparseWeights,
    WeightsOperator,
    as_operator,
)
from .solve import Traces, info_traces, resolvent

__all__ = [
    "A1Operator",
    "A2Operator",
    "ChebLogDet",
    "DenseLogDet",
    "EigLogDet",
    "LULogDet",
    "LogDet",
    "MLFit",
    "ML_Error",
    "ML_Lag",
    "PrecisionWarning",
    "RasterWeights",
    "SparseWeights",
    "SpatialError",
    "SpatialLag",
    "TaylorLogDet",
    "Traces",
    "WeightsOperator",
    "as_operator",
    "datasets",
    "dgp",
    "info_traces",
    "make_logdet",
    "nn",
    "resolvent",
]

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("torchspreg")
