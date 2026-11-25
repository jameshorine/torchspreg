"""torchspreg: matrix-free, differentiable spatial econometrics in PyTorch.

The torch-native core lives in :mod:`torchspreg.models` (``SpatialLag``,
``SpatialError``, ``spatial_lags``), :mod:`torchspreg.operators`,
:mod:`torchspreg.logdet`, :mod:`torchspreg.solve` and :mod:`torchspreg.nn`.
``ML_Lag`` and ``ML_Error`` mirror the interface of the corresponding ``spreg``
classes. Regression diagnostics are in :mod:`torchspreg.diagnostics` and
:mod:`torchspreg.diagnostics_sp`, robust covariance in :mod:`torchspreg.robust`
and spatial impacts in :mod:`torchspreg.impacts`. Example data are in
:mod:`torchspreg.datasets`.
"""

import contextlib
from importlib.metadata import PackageNotFoundError, version

from . import datasets, dgp, diagnostics, diagnostics_sp, impacts, nn, robust
from ._config import PrecisionWarning
from .diagnostics_sp import LMtests, MoranRes, lm_tests, moran_res
from .impacts import Impacts, Multipliers, spatial_impacts, spmultiplier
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
from .models import MLFit, SpatialError, SpatialLag, comfac_test, spatial_lags
from .operators import (
    A1Operator,
    A2Operator,
    RasterWeights,
    SparseWeights,
    WeightsOperator,
    as_operator,
)
from .robust import KernelWeights, as_kernel, robust_vm
from .solve import Traces, info_traces, resolvent

__all__ = [
    "A1Operator",
    "A2Operator",
    "ChebLogDet",
    "DenseLogDet",
    "EigLogDet",
    "Impacts",
    "KernelWeights",
    "LMtests",
    "LULogDet",
    "LogDet",
    "MLFit",
    "ML_Error",
    "ML_Lag",
    "MoranRes",
    "Multipliers",
    "PrecisionWarning",
    "RasterWeights",
    "SparseWeights",
    "SpatialError",
    "SpatialLag",
    "TaylorLogDet",
    "Traces",
    "WeightsOperator",
    "as_kernel",
    "as_operator",
    "comfac_test",
    "datasets",
    "dgp",
    "diagnostics",
    "diagnostics_sp",
    "impacts",
    "info_traces",
    "lm_tests",
    "make_logdet",
    "moran_res",
    "nn",
    "resolvent",
    "robust",
    "robust_vm",
    "spatial_impacts",
    "spatial_lags",
    "spmultiplier",
]

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("torchspreg")
