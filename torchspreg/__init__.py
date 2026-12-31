"""torchspreg: matrix-free, differentiable spatial econometrics in PyTorch.

The torch-native core lives in :mod:`torchspreg.models` (``SpatialLag``,
``SpatialError``, ``spatial_lags``), :mod:`torchspreg.operators`,
:mod:`torchspreg.logdet`, :mod:`torchspreg.solve` and :mod:`torchspreg.nn`.
``ML_Lag`` and ``ML_Error`` mirror the interface of the corresponding ``spreg``
classes. Regression diagnostics are in :mod:`torchspreg.diagnostics` and
:mod:`torchspreg.diagnostics_sp`, robust covariance in :mod:`torchspreg.robust`,
spatial impacts in :mod:`torchspreg.impacts`, the matrix exponential spatial
specification in :mod:`torchspreg.mess`, spatial regimes in
:mod:`torchspreg.regimes`, panel models in :mod:`torchspreg.panel` and
:mod:`torchspreg.panel_ml`, and specification search in
:mod:`torchspreg.spsearch`. Example data are in :mod:`torchspreg.datasets`.
"""

import contextlib
from importlib.metadata import PackageNotFoundError, version

from . import (
    datasets,
    dgp,
    diagnostics,
    diagnostics_panel,
    diagnostics_probit,
    diagnostics_sp,
    diagnostics_sur,
    error_sp,
    error_sp_het,
    error_sp_regimes,
    impacts,
    mess,
    nn,
    nslx,
    ols,
    ols_regimes,
    panel,
    panel_gm,
    panel_ml,
    panel_re_ml,
    probit,
    regimes,
    robust,
    skater_reg,
    spsearch,
    sur,
    sur_error,
    sur_lag,
    sur_utils,
    twosls,
    twosls_regimes,
)
from ._config import PrecisionWarning
from ._style import get_summary_style, set_summary_style
from .diagnostics_panel import (
    BSK_tests,
    panel_Hausman,
    panel_lm_tests,
    panel_LMerror,
    panel_LMlag,
    panel_rLMerror,
    panel_rLMlag,
)
from .diagnostics_sp import (
    LMtests,
    MoranRes,
    lm_tests,
    moran_res,
)
from .error_sp import (
    GM_Combo,
    GM_Endog_Error,
    GM_Error,
)
from .error_sp_het import (
    GM_Combo_Het,
    GM_Endog_Error_Het,
    GM_Error_Het,
)
from .error_sp_hom import (
    GM_Combo_Hom,
    GM_Endog_Error_Hom,
    GM_Error_Hom,
    GMM_Error,
)
from .error_sp_regimes import (
    GM_Combo_Het_Regimes,
    GM_Combo_Hom_Regimes,
    GM_Combo_Regimes,
    GM_Endog_Error_Het_Regimes,
    GM_Endog_Error_Hom_Regimes,
    GM_Endog_Error_Regimes,
    GM_Error_Het_Regimes,
    GM_Error_Hom_Regimes,
    GM_Error_Regimes,
    GMM_Error_Regimes,
)
from .impacts import (
    Impacts,
    Multipliers,
    i_multipliers,
    spatial_impacts,
    spmultiplier,
)
from .logdet import (
    ChebLogDet,
    DenseLogDet,
    EigLogDet,
    LogDet,
    LULogDet,
    TaylorLogDet,
    make_logdet,
)
from .mess import (
    ML_MESS,
    SpatialMESS,
    mess_impacts,
)
from .ml_error import (
    ML_Error,
    ML_Error_Regimes,
)
from .ml_lag import (
    ML_Lag,
    ML_Lag_Regimes,
)
from .models import (
    MLFit,
    SpatialError,
    SpatialLag,
    comfac_test,
    spatial_lags,
)
from .nslx import (
    NSLX,
    BaseNSLX,
    NSLXFit,
    NSLXWeights,
    fit_nslx,
    nslx_weights,
)
from .ols import (
    OLS,
    BaseOLS,
    BaseWLS,
    OLSFit,
    fit_ols,
)
from .ols_regimes import OLS_Regimes
from .operators import (
    A1Operator,
    A2Operator,
    RasterWeights,
    SparseWeights,
    WeightsOperator,
    as_operator,
)
from .panel import (
    PanelFE,
    PanelOperator,
    PanelRE,
    PooledOLS,
)
from .panel_gm import (
    GM_KKP,
    GM_ErrorPooled,
    GM_ErrorRE,
)
from .panel_ml import (
    ML_ErrorFE,
    ML_ErrorPooled,
    ML_LagFE,
    ML_LagPooled,
    Panel_FE_Error,
    Panel_FE_Lag,
)
from .panel_re_ml import (
    ML_ErrorRE,
    ML_LagRE,
    Panel_RE_Error,
    Panel_RE_Lag,
)
from .probit import (
    BaseProbit,
    Probit,
    ProbitFit,
    fit_probit,
)
from .robust import (
    KernelWeights,
    as_kernel,
    robust_vm,
)
from .skater_reg import (
    GM_Lag_Endog_Regimes,
    OLS_Endog_Regimes,
    Skater_reg,
    TSLS_Endog_Regimes,
    optim_k,
)
from .solve import (
    Traces,
    info_traces,
    resolvent,
)
from .spsearch import (
    gets_gns,
    gets_sdm,
    stge_classic,
    stge_kb,
    stge_pre,
)
from .sur import (
    SUR,
    BaseSUR,
    BaseThreeSLS,
    ThreeSLS,
)
from .sur_error import (
    BaseSURerrorGM,
    BaseSURerrorML,
    SURerrorGM,
    SURerrorML,
)
from .sur_lag import SURlagIV
from .twosls import (
    TSLS,
    BaseTSLS,
    TSLSFit,
    tsls_fit,
)
from .twosls_regimes import TSLS_Regimes
from .twosls_sp import (
    BaseGM_Lag,
    GM_Lag,
)
from .twosls_sp_regimes import GM_Lag_Regimes

__all__ = [
    "GM_KKP",
    "ML_MESS",
    "NSLX",
    "OLS",
    "SUR",
    "TSLS",
    "A1Operator",
    "A2Operator",
    "BSK_tests",
    "BaseGM_Lag",
    "BaseNSLX",
    "BaseOLS",
    "BaseProbit",
    "BaseSUR",
    "BaseSURerrorGM",
    "BaseSURerrorML",
    "BaseTSLS",
    "BaseThreeSLS",
    "BaseWLS",
    "ChebLogDet",
    "DenseLogDet",
    "EigLogDet",
    "GMM_Error",
    "GMM_Error_Regimes",
    "GM_Combo",
    "GM_Combo_Het",
    "GM_Combo_Het_Regimes",
    "GM_Combo_Hom",
    "GM_Combo_Hom_Regimes",
    "GM_Combo_Regimes",
    "GM_Endog_Error",
    "GM_Endog_Error_Het",
    "GM_Endog_Error_Het_Regimes",
    "GM_Endog_Error_Hom",
    "GM_Endog_Error_Hom_Regimes",
    "GM_Endog_Error_Regimes",
    "GM_Error",
    "GM_ErrorPooled",
    "GM_ErrorRE",
    "GM_Error_Het",
    "GM_Error_Het_Regimes",
    "GM_Error_Hom",
    "GM_Error_Hom_Regimes",
    "GM_Error_Regimes",
    "GM_Lag",
    "GM_Lag_Endog_Regimes",
    "GM_Lag_Regimes",
    "Impacts",
    "KernelWeights",
    "LMtests",
    "LULogDet",
    "LogDet",
    "MLFit",
    "ML_Error",
    "ML_ErrorFE",
    "ML_ErrorPooled",
    "ML_ErrorRE",
    "ML_Error_Regimes",
    "ML_Lag",
    "ML_LagFE",
    "ML_LagPooled",
    "ML_LagRE",
    "ML_Lag_Regimes",
    "MoranRes",
    "Multipliers",
    "NSLXFit",
    "NSLXWeights",
    "OLSFit",
    "OLS_Endog_Regimes",
    "OLS_Regimes",
    "PanelFE",
    "PanelOperator",
    "PanelRE",
    "Panel_FE_Error",
    "Panel_FE_Lag",
    "Panel_RE_Error",
    "Panel_RE_Lag",
    "PooledOLS",
    "PrecisionWarning",
    "Probit",
    "ProbitFit",
    "RasterWeights",
    "SURerrorGM",
    "SURerrorML",
    "SURlagIV",
    "Skater_reg",
    "SparseWeights",
    "SpatialError",
    "SpatialLag",
    "SpatialMESS",
    "TSLSFit",
    "TSLS_Endog_Regimes",
    "TSLS_Regimes",
    "TaylorLogDet",
    "ThreeSLS",
    "Traces",
    "WeightsOperator",
    "as_kernel",
    "as_operator",
    "comfac_test",
    "datasets",
    "dgp",
    "diagnostics",
    "diagnostics_panel",
    "diagnostics_probit",
    "diagnostics_sp",
    "diagnostics_sur",
    "error_sp",
    "error_sp_het",
    "error_sp_regimes",
    "fit_nslx",
    "fit_ols",
    "fit_probit",
    "get_summary_style",
    "gets_gns",
    "gets_sdm",
    "i_multipliers",
    "impacts",
    "info_traces",
    "lm_tests",
    "make_logdet",
    "mess",
    "mess_impacts",
    "moran_res",
    "nn",
    "nslx",
    "nslx_weights",
    "ols",
    "ols_regimes",
    "optim_k",
    "panel",
    "panel_Hausman",
    "panel_LMerror",
    "panel_LMlag",
    "panel_gm",
    "panel_lm_tests",
    "panel_ml",
    "panel_rLMerror",
    "panel_rLMlag",
    "panel_re_ml",
    "probit",
    "regimes",
    "resolvent",
    "robust",
    "robust_vm",
    "set_summary_style",
    "skater_reg",
    "spatial_impacts",
    "spatial_lags",
    "spmultiplier",
    "spsearch",
    "stge_classic",
    "stge_kb",
    "stge_pre",
    "sur",
    "sur_error",
    "sur_lag",
    "sur_utils",
    "tsls_fit",
    "twosls",
    "twosls_regimes",
    "twosls_sp_regimes",
]

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("torchspreg")
