"""Glue to spreg's input checks and summary output.

The facades reuse spreg's own helpers so that names, attribute types and the
printed summary are identical to ``spreg``. Several are private spreg functions.
They are listed in :data:`REUSED` and resolved lazily, so a helper that spreg
renames or removes breaks only the facades that use it (and the named test
``test_facade.py::test_spreg_helper_drift``), not ``import torchspreg``. CI
runs against the latest spreg release and spreg ``main``.

Helpers whose spreg version would densify or require a libpysal ``W`` are
reimplemented instead and listed in :data:`REIMPLEMENTED` (spreg function:
how torchspreg does it); the impacts report, for example, comes from the
matrix-free :mod:`torchspreg.impacts`. No spreg code runs for these.
"""

from __future__ import annotations

import contextlib
import importlib
import io

import numpy as np
import spreg.diagnostics as DIAG  # noqa: N812
import spreg.user_output as USER  # noqa: N812
import torch
from spreg.utils import RegressionPropsVM, RegressionPropsY, iter_msg, set_warn

from . import impacts as I  # noqa: N812
from ._config import as_cpu64, to_device
from .models import comfac_test, spatial_lags

__all__ = [
    "DIAG",
    "REIMPLEMENTED",
    "REUSED",
    "SUPPORTED_METHODS",
    "USER",
    "RegressionPropsVM",
    "RegressionPropsY",
    "check_method",
    "check_unsupported",
    "flex_wx",
    "iter_msg",
    "name_w",
    "quiet_output",
    "regime_impact_selection",
    "regime_spat_diag_out",
    "set_warn",
    "spat_diag_out",
    "summary_impacts",
]

#: spreg helpers the facades call: name -> (module, parameters torchspreg passes).
#: The private (underscore) ones are resolved lazily through ``__getattr__``.
REUSED: dict[str, tuple[str, tuple[str, ...]]] = {
    "output": ("spreg.output", ("reg", "vm", "other_end", "robust", "latex")),
    "_nonspat_top": ("spreg.output", ("reg", "ml")),
    "_spat_pseudo_r2": ("spreg.output", ("reg",)),
    "_summary_dwh": ("spreg.output", ("reg",)),
    "_summary_iteration": ("spreg.output", ("reg",)),
    "_probit_out": ("spreg.output", ("reg", "spat_diag")),
    "_nslx_out": ("spreg.output", ("reg", "section")),
    "_summary_impacts": (
        "spreg.output",
        ("reg", "w", "spat_impacts", "slx_lags", "slx_vars"),
    ),
    "pr2_aspatial": ("spreg.diagnostics_tsls", ("tslsreg",)),
    "pr2_spatial": ("spreg.diagnostics_tsls", ("tslsreg",)),
    "akaike": ("spreg.diagnostics", ("reg",)),
    "schwarz": ("spreg.diagnostics", ("reg",)),
    "set_warn": ("spreg.utils", ("reg", "warn")),
    "iter_msg": ("spreg.utils", ("iteration", "max_iter")),
    "RegressionPropsY": ("spreg.utils", ()),
    "RegressionPropsVM": ("spreg.utils", ()),
    "check_arrays": ("spreg.user_output", ()),
    "check_y": ("spreg.user_output", ("y", "n", "name_y")),
    "check_endog": ("spreg.user_output", ("arrays", "names")),
    "check_constant": ("spreg.user_output", ("x", "name_x", "just_rem")),
    "check_numeric_bool": ("spreg.user_output", ("array",)),
    "check_robust": ("spreg.user_output", ("robust", "wk")),
    "check_spat_diag": ("spreg.user_output", ("spat_diag", "w", "robust", "slx_lags")),
    "set_robust": ("spreg.user_output", ("robust",)),
    "set_name_ds": ("spreg.user_output", ("name_ds",)),
    "set_name_y": ("spreg.user_output", ("name_y",)),
    "set_name_x": ("spreg.user_output", ("name_x", "x", "constant")),
    "set_name_yend": ("spreg.user_output", ("name_yend", "yend")),
    "set_name_q": ("spreg.user_output", ("name_q", "q")),
    "set_name_h": ("spreg.user_output", ("name_x", "name_q")),
    "set_name_yend_sp": ("spreg.user_output", ("name_y",)),
    "set_name_spatial_lags": ("spreg.user_output", ("names", "w_lags", "slx_vars")),
    "set_name_q_sp": (
        "spreg.user_output",
        ("name_x", "w_lags", "name_q", "lag_q", "force_all"),
    ),
    "set_name_w": ("spreg.user_output", ("name_w", "w")),
    "_sp_effects": (
        "spreg.sputils",
        ("reg", "variables", "spmult", "slx_lags", "slx_vars"),
    ),
}

#: spreg helpers torchspreg replaces, and why.
REIMPLEMENTED: dict[str, str] = {
    "spreg.user_output.check_weights": (
        "torchspreg.operators.as_operator: any weights (Graph, W, sparse, "
        "WeightsOperator) without building a libpysal W or densifying"
    ),
    "spreg.utils.RegressionProps_basic": (
        "SpregFacade._set_fit: arrays come back from the torch fit"
    ),
    "spreg.user_output.flex_wx": (
        "flex_wx: the spatial lags of x are built on the operator's device"
    ),
    "spreg.utils.get_lags": (
        "torchspreg.spatial_lags: one operator product per lag order, on the "
        "device (also get_lags_split and the panel form)"
    ),
    "spreg.diagnostics_sp.comfac_test": (
        "torchspreg.comfac_test: the same Wald test, k x k algebra on vm"
    ),
    "spreg.output._spat_diag_out": (
        "spat_diag_out: the ML common factor block without touching w"
    ),
    "spreg.output._spat_diag_out (TSLS)": (
        "torchspreg.twosls._ak_summary (type 'yend'): spreg's spDcache needs a "
        "libpysal W and forms (W' + W) W"
    ),
    "spreg.diagnostics_sp.akTest": (
        "torchspreg.diagnostics_sp.akTest / AKtest: from one product W [u, Z] "
        "and the exact traces S0, S1"
    ),
    "spreg.diagnostics.dwh": (
        "torchspreg.diagnostics.dwh: first stages and the augmented regression "
        "from the Gram of [Z, H, y], without a pass over the data"
    ),
    "spreg.user_output.flex_wx (TSLS)": (
        "torchspreg.twosls._slx: W^j X through the WeightsOperator on the device"
    ),
    "spreg.sputils.spmultiplier": (
        "torchspreg.impacts.spmultiplier: 'full' and 'power' multipliers from "
        "eigenvalues or trace moments, without the dense inverse or powers of W"
    ),
    "spreg.sputils.i_multipliers": (
        "torchspreg.impacts.i_multipliers: row and column sums from two "
        "resolvent solves, the diagonal by probing or Rademacher probes"
    ),
    "spreg.sputils._sp_effects": (
        "torchspreg.impacts.spatial_impacts: direct, indirect and total "
        "effects, spatial Durbin included (spreg or LeSage-Pace convention)"
    ),
    "spreg.output._summary_impacts": (
        "summary_impacts: spreg's impacts block from torchspreg.impacts "
        "(the weights stay an operator)"
    ),
    "spreg.output._nonspat_top (ml=False)": (
        "OLS._nonspat_top: the F test from the Gram of [X, y] of the fit "
        "(diagnostics.f_stat), without another pass over the data"
    ),
    "spreg.output._nonspat_mid": (
        "OLS._nonspat_mid: condition number, Jarque-Bera, Breusch-Pagan, "
        "Koenker-Bassett and White from torchspreg.diagnostics on the device "
        "(spreg forms the n x k(k+1)/2 White products on the host)"
    ),
    "spreg.output._summary_vif": (
        "OLS._summary_vif: diagnostics.vif, one inverse instead of k regressions"
    ),
    "spreg.output._spat_diag_out (OLS)": (
        "OLS._spat_diag_out: LM tests and Moran's I from diagnostics_sp, "
        "matrix-free on any WeightsOperator (spreg's spDcache needs a libpysal W)"
    ),
    "spreg.user_output.flex_wx (OLS)": (
        "OLS._slx: spatial lags of X through the WeightsOperator on the device"
    ),
    "spreg.robust.robust_vm (OLS)": (
        "ols._fit: the same sandwich from shifted columns [X - 1c', 1] summed "
        "over row blocks (float32-safe); HAC through KernelWeights.matmat"
    ),
    "spreg.error_sp._momentsGM_Error": (
        "error_sp.moments_kp98: two products with W and the exact tr(W'W), "
        "without forming W'W"
    ),
    "spreg.utils._moments2eqs": (
        "error_sp.moments_2eqs: A1 applied matrix-free (A1Operator)"
    ),
    "spreg.utils.optim_moments": (
        "error_sp.optim_moments: same L-BFGS-B start, scaling and bounds, "
        "on the k x k moments"
    ),
    "spreg.utils.get_spFilter": (
        "error_sp.spatial_filter: on the device, panels without kron(I_T, W)"
    ),
    "spreg.utils.set_endog": (
        "error_sp._set_endog: lags with WeightsOperator products (needs a W)"
    ),
    "spreg.user_output.flex_wx (GM)": (
        "error_sp._flex_wx: lags with WeightsOperator products (needs a W)"
    ),
    "spreg.utils.sp_att": (
        "error_sp._sp_att: (I - rho W)^-1 by the matrix-free resolvent"
    ),
    "spreg.utils.set_endog (GM_Lag)": (
        "twosls_sp.set_endog: W y and W^j X by WeightsOperator products; with "
        "yend and slx_lags the instruments start at W^(s+1) X unless "
        "spreg_compat=True"
    ),
    "spreg.utils.sp_att (GM_Lag)": (
        "twosls_sp.sp_att: (I - rho W)^-1 (predy - rho W y) by one resolvent "
        "solve on the device, with hard_bound"
    ),
    "spreg.output._spat_diag_out (GM_Lag)": (
        "GM_Lag._spat_diag: the AK test from W [u, Z] and S1, and the common "
        "factor test on vm, without a libpysal W"
    ),
    "spreg.error_sp_het.get_vc_het": (
        "error_sp_het.psi_het: Hadamard forms of W, no A1 E A1 product"
    ),
    "spreg.error_sp_het.get_vm_het": (
        "error_sp_het._vm_het: Sigma as a vector, Grams on the device"
    ),
    "spreg.error_sp_het.get_a1a2": (
        "error_sp_het._Het.a1a2: transposed resolvent instead of inverse_prod"
    ),
    "spreg.panel_utils.prepare_panel": (
        "panel.prepare_panel: takes any weights; SLX lags by PanelOperator"
    ),
    "spreg.panel_utils.check_panel": (
        "panel.check_panel: the number of units instead of a libpysal W"
    ),
    "spreg.panel_utils.demean_panel": (
        "panel.demean_panel: means of a (T, N, k) view, no kron(J_T, I_N)"
    ),
    "spreg.panel_utils.time_inv_check": (
        "panel.time_inv_check: also on tensors, with a float32 threshold"
    ),
    "spreg.utils.get_lags (panel)": (
        "panel.PanelOperator: W per period on (N, T p) blocks, no kron(I_T, W)"
    ),
    "spreg.output._nonspat_mid (PooledOLS)": (
        "PooledOLS._nonspat_mid: torchspreg.diagnostics on the device"
    ),
    "spreg.error_sp_het.get_Omega_GS2SLS": (
        "error_sp_het._omega_gs2sls: H'Sigma H and H'Sigma [a1 a2] as Grams"
    ),
    "spreg.utils.get_A1_hom, get_A2_hom": (
        "operators.A1Operator, A2Operator: applied matrix-free, exact traces"
    ),
    "spreg.error_sp_hom.moments_hom": (
        "error_sp_hom.moments_hom: A1 and A2 applied to [u, W u]"
    ),
    "spreg.error_sp_hom.get_vc_hom": (
        "error_sp_hom.psi_hom: traces from the trace kernels, no A1 A1 product; "
        "no scipy.sparse.csr reference (removed in SciPy 2.0)"
    ),
    "spreg.error_sp_hom.get_omega_hom, get_omega_hom_ols": (
        "error_sp_hom._vm_hom, _vm_hom_ols: k x k Grams on the device"
    ),
    "spreg.regimes.w_regimes": (
        "torchspreg.regimes.w_regimes (also w_regime, w_regimes_union): "
        "operators from a masked CSR or a label-aware raster stencil, no "
        "libpysal w_subset"
    ),
    "spreg.regimes.Regimes_Frame": (
        "torchspreg.regimes.RegimeDesign: an integer regime index and "
        "per-regime Grams instead of the n x (k R) sparse design (regimeX_setup, "
        "x2xsp)"
    ),
    "spreg.regimes.Wald": (
        "torchspreg.regimes.Wald: accepts an array q (spreg's `if not q` raises)"
    ),
    "spreg.regimes._get_weighted_var": (
        "torchspreg.regimes.regime_ols: group-wise FGLS from regime-weighted "
        "segment Grams, without rescaling y and X"
    ),
    "spreg.ols_regimes.OLS_Regimes._ols_regimes_multi": (
        "OLS_Regimes._fit_multi: batched per-regime solves from segment Grams "
        "(no processes); per-regime diagnostics on the device"
    ),
    "spreg.robust.robust_vm (OLS_Regimes)": (
        "torchspreg.regimes.regime_ols: White from per-regime Grams of Z o u; "
        "HAC from the n p-entry sparse X o u"
    ),
    "spreg.output._nonspat_mid (OLS_Regimes)": (
        "ols_regimes._het_tests: Breusch-Pagan, Koenker-Bassett and White from "
        "the sparse regime design; White only over products that can be non-zero, "
        "with the rank of the regressors"
    ),
    "spreg.output._nonspat_top (OLS_Regimes)": (
        "ols_regimes._f_stat: spreg's F test from predy (the constant may be "
        "per regime)"
    ),
    "spreg.output._spat_diag_out (OLS_Regimes)": (
        "OLS_Regimes._spat_diag: LM tests from W [u, y, predy] on any operator, "
        "Moran's moments from W X of the sparse design; no Koley-Bera tests"
    ),
    "spreg.regimes.check_const_regi": (
        "torchspreg.regimes.check_const_regi: per-regime ranges from one "
        "scatter_reduce on the device"
    ),
    "spreg.ml_error.BaseML_Error.get_x_lag": (
        "SpatialError.fit(design=..., wx='split'): (W X)_r from the regime Grams "
        "of [Z, W Z], without the n x K design"
    ),
    "spreg.output._summary_impacts (ML regimes)": (
        "regime_impact_selection + summary_impacts: spreg's selection of the "
        "regime coefficients, multipliers from torchspreg.impacts"
    ),
    "spreg.output._spat_diag_out (ML regimes)": (
        "regime_spat_diag_out: the common factor test on vm, without a W"
    ),
    "spreg.ml_lag_regimes._work, spreg.ml_error_regimes._work_error": (
        "torchspreg.regimes.separate_ml: one SpatialLag or SpatialError per "
        "regime operator, on the device"
    ),
    "spreg.twosls_regimes.TSLS_Regimes": (
        "torchspreg.twosls_regimes.regime_tsls: H'H, Z'H and H'y assembled from "
        "segment Grams of [1, x, yend, q], no n x (k R) design in the fit"
    ),
    "spreg.twosls_regimes._optimal_weight": (
        "twosls_regimes._ogmm: S = (H u)'(H u) as one segment Gram"
    ),
    "spreg.robust.robust_vm (TSLS_Regimes)": (
        "twosls_regimes.regime_tsls: White from a segment Gram of A u; HAC from "
        "kernel-weighted Grams per regime pair over the non-zeros of K"
    ),
    "spreg.regimes.Chow (TSLS_Regimes)": (
        "twosls_regimes._chow: restrictions located by the design columns "
        "(spreg's buildR1var is wrong with kryd > 0 and a global exogenous "
        "variable; spreg_compat=True keeps spreg's)"
    ),
    "spreg.diagnostics_sp.akTest (TSLS_Regimes)": (
        "RegimeTSLSFit.ak_test: u'WZ from one product W'u and segment sums"
    ),
    "spreg.twosls_sp_regimes.GM_Lag_Regimes": (
        "torchspreg.twosls_sp_regimes.GM_Lag_Regimes: W y and the instruments by "
        "products with the block-diagonal regime operator; separate fits batched "
        "by regime_tsls (no w_subset per regime, no multiprocessing)"
    ),
    "spreg.utils.set_endog_sparse": (
        "twosls_sp.set_endog on the union of the regime W's: W_r y_r and "
        "W_r X_r of every regime from one product (spreg's duplicates "
        "instruments for w_lags >= 3)"
    ),
    "spreg.twosls_sp_regimes.GM_Lag_Regimes.sp_att_reg": (
        "GM_Lag_Regimes._rho_by_regime: one resolvent solve per regime on its "
        "restricted operator"
    ),
    "spreg.output._summary_impacts (GM_Lag_Regimes)": (
        "GM_Lag_Regimes._pooled_impacts: torchspreg.impacts.spmultiplier on the "
        "operator; spreg's _sp_effects with spreg_compat, else by name and by "
        "regime with regime_lag_sep"
    ),
    "spreg.output._spat_diag_out (GM_Lag_Regimes)": (
        "twosls_sp_regimes._diag_out: AK from W [u, Z] on the (regime) "
        "operator and the common factor test on vm"
    ),
    "spreg.diagnostics_panel.panel_LMlag, panel_LMerror, panel_rLMlag, "
    "panel_rLMerror": (
        "torchspreg.diagnostics_panel: I_T kron W by PanelOperator, (W yhat)'M "
        "(W yhat) by projection and exact traces; spreg forms the dense NT x NT "
        "annihilator and calls w.full()"
    ),
    "spreg.error_sp_regimes.GM_Error_Regimes, GM_Endog_Error_Regimes, "
    "GM_Combo_Regimes": (
        "torchspreg.error_sp_regimes: pooled KP98 fits from segment Grams of "
        "[Z, H] on the implicit regime design; separate fits per restricted "
        "operator (no w_subset, no multiprocessing)"
    ),
    "spreg.error_sp_het_regimes.GM_Error_Het_Regimes, "
    "GM_Endog_Error_Het_Regimes, GM_Combo_Het_Regimes": (
        "torchspreg.error_sp_regimes: pooled fits on the dense n x K regime "
        "design (spreg's covariance filters X_r), A1 and Psi matrix-free as "
        "GM_*_Het; separate fits per restricted operator"
    ),
    "spreg.error_sp_hom_regimes.GM_Error_Hom_Regimes, "
    "GM_Endog_Error_Hom_Regimes, GM_Combo_Hom_Regimes": (
        "torchspreg.error_sp_regimes: pooled fits on the dense n x K regime "
        "design, A1/A2 traces from the trace kernels as GM_*_Hom (no get_vc_hom, "
        "so no scipy.sparse.csr); separate fits per restricted operator"
    ),
    "spreg.error_sp_regimes.GMM_Error_Regimes (GMM_Error_Regimes)": (
        "torchspreg.error_sp_regimes.GMM_Error_Regimes: the same dispatch over "
        "estimator x model"
    ),
    "spreg.utils.set_endog (GM_Combo_Regimes)": (
        "twosls_sp.set_endog; with regime_lag_sep on the union of the regime "
        "W's, one product for all regimes"
    ),
    "spreg.summary_output.SUR (SUR, ThreeSLS)": (
        "sur._summary: the legacy report, same text; the global Chow test with "
        "each equation's k (spreg_compat=True: the last equation's, as spreg)"
    ),
    "spreg.sur.BaseSUR, BaseThreeSLS (SUR, ThreeSLS)": (
        "sur.BaseSUR, BaseThreeSLS: one streamed Gram of the distinct columns "
        "on the device; every FGLS step and first stage is (sum k)-sized algebra"
    ),
    "spreg.sur_utils.sur_crossprod (SUR, ThreeSLS)": (
        "sur_utils.sur_crossprod: every Z_r'Z_s and Z_r'y_s from one Gram"
    ),
    "spreg.sur_utils.sur_dictxy, sur_dictZ (SUR, ThreeSLS)": (
        "sur_utils.sur_dictxy, sur_dictZ: also the splm format (spreg's uses "
        "dict.has_key)"
    ),
    "spreg.sur_utils.sur_mat2dict, sur_dict2mat, sur_corr, sur_est, "
    "sur_resids, sur_predict, filter_dict, check_k (SUR, ThreeSLS)": (
        "torchspreg.sur_utils: the same functions"
    ),
    "spreg.regimes.Regimes_Frame (SUR, ThreeSLS)": (
        "sur_utils._Stack: per-regime Grams; regime_csr builds spreg's sparse "
        "bigX attribute"
    ),
    "spreg.regimes._get_regimes_set, spreg.user_output.check_regimes "
    "(SUR, ThreeSLS)": "torchspreg.regimes.regime_index, check_regimes",
    "spreg.regimes._chow_run (SUR, ThreeSLS)": (
        "torchspreg.regimes.chow_test; ThreeSLS passes kryd (spreg's 0 pairs "
        "the wrong coefficients; spreg_compat=True keeps it)"
    ),
    "spreg.diagnostics_sur.surLMe, surLMlag (SUR)": (
        "diagnostics_sur: one product of W with [E, Y, YP] and exact traces; "
        "spreg forms W W and W'W"
    ),
    "spreg.diagnostics_sur.surLMlag score (SUR, issue #35)": (
        "diagnostics_sur._lmlag: column sums of Sigma^-1 * E'WY elementwise "
        "(spreg >= 1.8.3: matrix product; spreg_compat=True keeps it)"
    ),
    "spreg.diagnostics_sur.sur_setp, sur_lrtest, sur_lmtest, sur_chow, "
    "sur_joinrho, lam_setp (SUR, ThreeSLS)": (
        "torchspreg.diagnostics_sur: the same tests"
    ),
    "spreg.sur_lag.SURlagIV (SURlagIV)": (
        "torchspreg.sur_lag.SURlagIV: Wy and the W^l X, W^l Q instruments from "
        "one product of the WeightsOperator per lag order for all equations "
        "(spreg_matmat), then 3SLS on one streamed Gram; regimes and "
        "bigyend together run (spreg fails)"
    ),
    "spreg.sur_lag._get_spatial_lag (SURlagIV)": (
        "sur_lag.SURlagIV._fit: Wy of every equation in one product"
    ),
    "spreg.summary_output.SUR with tsls and joinrho (SURlagIV)": (
        "sur_lag._report: sur._summary plus the joinrho and Chow rows, same "
        "text; also with a common rho and regimes (spreg's report fails)"
    ),
    "spreg.diagnostics_sur.sur_joinrho with regime_lag_sep (SURlagIV)": (
        "sur_lag._joinrho: every regime's rho (spreg: the last regime's only; "
        "spreg_compat=True keeps it)"
    ),
    "spreg.regimes._chow_run (SURlagIV)": (
        "torchspreg.regimes.chow_test with kryd for the regime endogenous "
        "variables and rho (spreg's 0 pairs the wrong coefficients; "
        "spreg_compat=True keeps it)"
    ),
    "spreg.sur_lag names of bigyend, bigq (SURlagIV)": (
        "the given names are kept (spreg replaces them with end_i_r, inst_i_r; "
        "spreg_compat=True keeps that)"
    ),
    "spreg.panel.BaseML_LagFE, BaseML_ErrorFE (ML_LagFE, ML_ErrorFE)": (
        "torchspreg.panel_ml.PanelSpatialLag / PanelSpatialError: T times any "
        "N-level log-determinant and traces (spreg: LU, w.full(), dense inverse, "
        "kron(I_T, .) in the information matrix)"
    ),
    "spreg.panel.BaseML_ErrorPooled (ML_ErrorPooled)": (
        "torchspreg.panel_ml.PanelSpatialError on PanelOperator, any method "
        "(spreg forces LU on kron(I_T, W))"
    ),
    "spreg.panel_fe.lag_c_loglik_sp, err_c_loglik_sp (ML_LagFE)": (
        "torchspreg.panel_ml.PanelLogDet: T log|I - rho W| from any LogDet"
    ),
    "spreg.utils.inverse_prod (ML_LagFE)": (
        "torchspreg.resolvent on PanelOperator: (N, T) blocks, no kron(I_T, W)"
    ),
    "spreg.summary_output.Panel_FE_Lag, Panel_FE_Error (Panel_FE_Lag)": (
        "panel_ml._PanelMLFacade._legacy_summary: the deprecated layout"
    ),
    "spreg.probit.BaseProbit": (
        "torchspreg.probit.fit_probit: log-likelihood, score and Hessian from "
        "one pass over row blocks on the device (erfc/erfcx, finite in the tails)"
    ),
    "spreg.probit.newton": (
        "torchspreg.probit.newton: the same iteration and stopping rule"
    ),
    "spreg.diagnostics_probit (pred_table, probit_fit, probit_lrtest, "
    "mcfad_rho, probit_ape)": (
        "torchspreg.diagnostics_probit: the same values and types; inputs may "
        "be tensors, chi2.sf without spreg's scipy.stats.chisqprob patch, and "
        "an LR df option"
    ),
    "spreg.diagnostics_probit.sp_tests, moran_KP (Probit spat_diag)": (
        "torchspreg.diagnostics_probit.sp_tests, moran_KP: one W product and "
        "exact traces/weighted forms of the WeightsOperator (no W W, W W' or "
        "n x n diagonal); chi2.sf for spreg's chisqprob"
    ),
    "spreg.output._probit_out (sptests_only, Probit sp_tests)": (
        "torchspreg.diagnostics_probit._sp_tests_out: the same table text"
    ),
    "spreg.diagnostics.se_betas, t_stat (Probit)": (
        "torchspreg.diagnostics.se_betas, t_stat (z_stat=True) on betas and vm"
    ),
    "spreg.utils.make_wnslx (NSLX)": (
        "nslx.nslx_weights: one multithreaded scipy k-d tree query into n x k "
        "arrays (arc distances as libpysal's Arc_KDTree); to_csr() gives "
        "spreg's matrix"
    ),
    "spreg.user_output.check_coords (NSLX)": (
        "nslx._check_coords: arrays, DataFrame columns or a point GeoSeries "
        "(any index; spreg's reads data[0])"
    ),
    "spreg.nslx.nlmod, _nltransform, nslxobj (NSLX)": (
        "nslx.fit_nslx: W(alpha) x from n x k arrays on the device, the "
        "Jacobian by reverse-mode autograd (spreg's analytic gradients are "
        "wrong: an extra log(alpha d) for 'exponential', NaN for 'power')"
    ),
    "spreg.diagnostics.log_likelihood, akaike, schwarz (NSLX)": (
        "torchspreg.diagnostics.log_likelihood, akaike, schwarz from utu, n, k"
    ),
    "spreg.diagnostics_panel.BSK_tests (BSK_tests)": (
        "torchspreg.diagnostics_panel.BSK_tests: products of W and W' per "
        "period, exact trace kernels and the ML traces for LMC_RE (spreg: "
        "w.full() and inv(B'B)); spreg PR 220 fixes, spreg_compat=True keeps "
        "spreg's LMJ p-value"
    ),
    "spreg.panel.BaseML_LagRE, panel_re.BasePanel_RE_Lag (ML_LagRE)": (
        "panel_re_ml._fit_lag: phi and rho searches on within and between "
        "Grams ((k + 2) x (k + 2)), traces from info_traces (spreg: w.full(), "
        "spinv); spreg PR 215's phi information entries, spreg_compat=True "
        "keeps spreg's"
    ),
    "spreg.panel.BaseML_ErrorRE, panel_utils._error_re_filter (ML_ErrorRE)": (
        "panel_re_ml._ErrorRE: sparse LU of I + T phi BB', or Lanczos "
        "quadrature on BB' (spreg: w.full(), dense Cholesky and inverses)"
    ),
    "spreg.panel_re.BasePanel_RE_Error, err_c_loglik_ord (Panel_RE_Error)": (
        "panel_re_ml._ErrorRE on the symmetric similar matrix of W, without "
        "its eigendecomposition; betas of the likelihood (spreg's depend on "
        "eigenvector signs)"
    ),
    "spreg.summary_output.Panel_FE_Lag, Panel_FE_Error (Panel_RE_Lag, "
    "Panel_RE_Error)": "panel_ml._PanelMLFacade._legacy_summary",
    "spreg.output._summary_impacts (ML_LagRE)": (
        "summary_impacts: matrix-free multipliers on the N-level W"
    ),
    "spreg.diagnostics_panel.panel_Hausman (panel_Hausman)": (
        "torchspreg.diagnostics_panel.panel_Hausman: the same k x k algebra on "
        "the fits' betas and varb"
    ),
    "spreg.sur_error.BaseSURerrorGM, _momentsGM_sur_Error (SURerrorGM)": (
        "sur_error: one Gram of [X_r, y_r, W X_r, W y_r]; KP98 moments of the "
        "n x G OLS residuals from two products with W; filtered cross "
        "products and the FGLS step are p x p algebra"
    ),
    "spreg.sur_error.BaseSURerrorML, clik, jacob (SURerrorML)": (
        "sur_error: Sigma(lambda) from the same Gram, one LogDet for every "
        "lambda (LU as spreg, or matrix-free); spreg's L-BFGS-B steps"
    ),
    "spreg.ml_error.err_c_loglik_sp (SURerrorML)": (
        "sur_error._err_start: Gram algebra and the LogDet; with regimes "
        "spreg's returns inf on its sparse design (spreg_compat=True keeps "
        "spreg's start values and errllik = -inf)"
    ),
    "spreg.sur_error.surerrvm (SURerrorML)": (
        "sur_error.surerrvm: dense D_i once per equation for small n, else "
        "log-determinant derivatives and shared-probe Hutchinson traces; "
        "spreg inverts a dense n x n matrix G (G + 1) / 2 times"
    ),
    "spreg.summary_output.SUR (SURerrorGM, SURerrorML)": (
        "sur_error._summary: the legacy report with lambda, same text"
    ),
    "spreg.regimes.buildR, wald_test (SURerrorML)": (
        "torchspreg.regimes.buildR, wald_test"
    ),
    "spreg.skater_reg.Skater_reg.fit (Skater_reg)": (
        "skater_reg.Skater_reg.fit: dissimilarities on the W edges (spreg: "
        "dense n x n euclidean_distances), the MST with scipy.sparse.csgraph, "
        "every cut of a tree scored from prefix sums of z z' over its DFS order; "
        "W is not mutated (spreg sets W.transform = 'b')"
    ),
    "spreg.skater_reg.Skater_reg.score_spreg, score_stats, find_cut (Skater_reg)": (
        "skater_reg._RegScorer: OLS and 2SLS SSR from per-group Grams and "
        "residuals, batched k x k solves for the candidate cuts; statsmodels "
        "is not needed for model_family='statsmodels'"
    ),
    "spreg.utils.optim_k (Skater_reg)": (
        "skater_reg.optim_k: Mojena's rule two, spreg's arithmetic"
    ),
    "spreg.utils.set_endog (GM_Lag_Endog_Regimes)": (
        "skater_reg.Skater_reg._scorer: W y and W x by operators.spreg_matmat"
    ),
    "spreg.panel.BaseGM_ErrorPooled (GM_ErrorPooled)": (
        "panel_gm._fit_pooled: the GM_Error_Het engine on PanelOperator "
        "(spreg forms kron(I_T, W))"
    ),
    "spreg.panel.BaseGM_ErrorRE (GM_ErrorRE)": (
        "panel_gm.fit_gm_error_re: W u per period on (T, N) blocks, Q1 as a "
        "mean over periods (spreg: sparse kron(I_T, W) and kron(J_T / T, I_N))"
    ),
    "spreg.panel.BaseGM_ErrorRE._moments_kkp (GM_ErrorRE)": (
        "panel_gm.kkp_moments: the same (T, N) formulas, on the device"
    ),
    "spreg.panel.BaseGM_ErrorRE._get_Tau (GM_ErrorRE)": (
        "panel_gm.kkp_tau: exact trace kernels (spreg forms W'W); T_W of KKP "
        "2007 as spreg PR 216, spreg_compat=True keeps spreg's"
    ),
    "spreg.sp_panels.BaseGM_KKP, _moments_kkp, _get_Tau (GM_KKP)": (
        "panel_gm.fit_gm_error_re, kkp_moments, kkp_tau"
    ),
    "spreg.sp_panels._get_panel_data (GM_KKP)": "panel_gm._kkp_panel_data",
    "spreg.regimes.Regimes_Frame (GM_KKP)": (
        "torchspreg.regimes.RegimeDesign.expand_dense: the N T x k R design on "
        "the device"
    ),
    "spreg.summary_output.GM_Panels (GM_KKP)": (
        "panel_gm.GM_KKP._legacy_summary: the deprecated layout and Chow test"
    ),
}

SUPPORTED_METHODS = ("FULL", "LU", "ORD", "CHEB", "MC")

# sentinel so spreg's set_name_w (which tests ``w != None``) never compares a
# Graph or tensor elementwise
_HAS_W = object()


def __getattr__(name: str):
    """Resolve a private spreg helper from :data:`REUSED` on first use."""
    if name.startswith("_") and name in REUSED:
        return getattr(importlib.import_module(REUSED[name][0]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def quiet_output(**kwargs) -> None:
    """Call ``spreg.output.output`` without its stray diagnostic ``print``.

    ``out_part_top`` prints the class name of every non-OLS model (removed by
    the open spreg PR 220); the redirect absorbs it either way.
    """
    from spreg.output import output

    with contextlib.redirect_stdout(io.StringIO()):
        output(**kwargs)


def _impact_selection(reg, slx_lags: int, slx_vars) -> np.ndarray:
    """Matrix ``S`` with ``S @ betas = (beta_x, theta.ravel(), rho)``.

    ``theta`` has one row per lag and zeros for the regressors ``slx_vars``
    leaves unlagged, following ``spreg.sputils._sp_effects``.
    """
    vt = reg.output["var_type"].to_numpy()
    xi, wi = np.flatnonzero(vt == "x"), np.flatnonzero(vt == "wx")
    k = xi.size
    lagged = np.flatnonzero(slx_vars) if isinstance(slx_vars, list) else np.arange(k)
    S = np.zeros((k * (slx_lags + 1) + 1, vt.size))
    S[np.arange(k), xi] = 1.0
    for j in range(slx_lags):
        cols = wi[j * lagged.size : (j + 1) * lagged.size]
        S[k * (j + 1) + lagged, cols] = 1.0
    S[-1, np.flatnonzero(vt == "rho")] = 1.0
    return S


def regime_impact_selection(reg, slx_lags: int):
    """``S`` and names for the impacts of a pooled regimes model.

    spreg's ``_summary_impacts(..., regimes=True)``: the ``x`` coefficients
    other than the regime constants, and for lag ``j`` the coefficient
    ``j * m`` places further on, ``m`` being the number of those variables in
    the first regime (``_sp_effects``).
    """
    out = reg.output
    var = out[out["var_type"] == "x"]
    var = var[~var["var_names"].str.endswith("_CONSTANT")]
    idx = var.index.to_numpy()
    k = idx.size
    S = np.zeros((k * (slx_lags + 1) + 1, len(out)))
    S[np.arange(k), idx] = 1.0
    if slx_lags:
        chunk = int((var["regime"] == out["regime"].iloc[0]).sum())
        for j in range(slx_lags):
            S[k * (j + 1) + np.arange(k), idx + (j + 1) * chunk] = 1.0
    S[-1, np.flatnonzero(out["var_type"].to_numpy() == "rho")] = 1.0
    return S, list(var["var_names"])


def summary_impacts(
    reg,
    op,
    spat_impacts,
    slx_lags=0,
    slx_vars="All",
    *,
    selection=None,
    names=None,
    **kw,
):
    """spreg's impacts report (``spreg.output._summary_impacts``), matrix-free.

    Returns ``(sp_multipliers, text, impacts)``: spreg's dictionary of
    ``(adi, aii, ati)`` by method, the summary text, and a dictionary of
    :class:`torchspreg.impacts.Impacts` by method. ``selection`` and ``names``
    (from :func:`regime_impact_selection`) replace the coefficient selection.
    ``kw`` is passed to :func:`torchspreg.impacts.spatial_impacts`
    (``durbin``, ``draws``, ``series``, ``how``, ``logdet``, ...).
    """
    methods = [spat_impacts] if isinstance(spat_impacts, str) else spat_impacts
    methods = [m.lower() for m in methods]
    text = "\nSPATIAL %s MODEL IMPACTS\n" % ("DURBIN" if slx_lags else "LAG")
    if abs(reg.rho) >= 1:
        text += (
            "Omitted since spatial autoregressive parameter is outside the "
            "boundary (-1, 1).\n"
        )
        return None, text, {}
    if "all" in methods:
        methods = ["simple", "full", "power"]
    S = _impact_selection(reg, slx_lags, slx_vars) if selection is None else selection
    params = S @ np.asarray(reg.betas, dtype=np.float64).ravel()
    k = (S.shape[0] - 1) // (slx_lags + 1)
    if names is None:
        names = list(reg.output.loc[reg.output["var_type"] == "x", "var_names"])
    kw.setdefault("_backend_cache", {})  # eigenvalues or moments shared by methods
    if kw.get("draws"):
        kw["cov"] = S @ np.asarray(reg.vm, dtype=np.float64) @ S.T
    sp_multipliers, impacts = {}, {}
    for m in methods:
        if m not in I.METHODS:
            text += "Method '" + m + "' not supported for spatial impacts.\n"
            m = "simple"
        imp = I.spatial_impacts(
            op,
            params[-1],
            params[:k],
            params[k:-1].reshape(slx_lags, k),
            method=m,
            names=names,
            **kw,
        )
        mult = imp.multipliers
        text += mult.warn
        sp_multipliers[m] = (mult.adi, mult.aii, mult.ati)
        impacts[m] = imp
        text += "Impacts computed using the '" + m + "' method.\n"
        text += "            Variable         Direct        Indirect          Total\n"
        for i, name in enumerate(names):
            text += (
                f"{name:>20}   {imp.direct[i]:12.4f}    "
                f"{imp.indirect[i]:12.4f}    {imp.total[i]:12.4f}\n"
            )
    return sp_multipliers, text, impacts


def check_unsupported(regimes) -> None:
    """Reject spreg options torchspreg does not implement yet."""
    if regimes is not None:
        raise NotImplementedError("regimes are not supported in torchspreg; use spreg.")


def flex_wx(op, x_constant, name_x, slx_lags: int, slx_vars):
    """``spreg.user_output.flex_wx`` on the operator's device.

    Returns ``x_constant`` with the spatial lags of its non-constant columns
    appended, both as a tensor on ``op.device`` (for the fit) and as a float64
    array that keeps the original columns exact (spreg's ``x``), the extended
    names, and the number of lagged variables. As in spreg, ``slx_vars`` other
    than a list means "All".
    """
    x_constant = np.asarray(x_constant, dtype=np.float64)
    X = to_device(torch.from_numpy(x_constant), op.device, op.dtype)
    sel = slx_vars if isinstance(slx_vars, list) else "All"
    WX, names = spatial_lags(op, X[:, 1:], slx_lags, vars=sel, names=name_x[1:])
    bigx = np.hstack([x_constant, as_cpu64(WX)])
    return torch.cat([X, WX], dim=1), bigx, name_x + names, len(names) // slx_lags


def spat_diag_out(reg) -> str:
    """spreg's ML spatial-dependence block (``_spat_diag_out(..., 'yend', ml=True)``).

    Sets ``reg.cfh_test`` when ``slx_lags == 1`` and ``slx_vars`` is "All", as
    spreg; the test is k x k algebra on ``reg.vm``, so ``w`` is never touched.
    """
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                              DF         VALUE           PROB\n"
    if reg.slx_lags == 1 and not isinstance(reg.slx_vars, list):
        vt = reg.output["var_type"]
        ix, iw, ir = (reg.output.index[vt == t].tolist() for t in ("x", "wx", "rho"))
        idx = ix + iw + ir
        reg.cfh_test = comfac_test(
            reg.rho, reg.betas[ix], reg.betas[iw], reg.vm[np.ix_(idx, idx)]
        )
        stat, p = reg.cfh_test
        name = "Common Factor Hypothesis Test"
        out += f"{name:<27s}    {len(iw):2d}   {stat:12.3f}        {p:9.4f}\n"
    return out


def regime_spat_diag_out(reg, slx_vars="All") -> str:
    """spreg's ML spatial-dependence block for a pooled regimes model.

    The common factor test pairs the ``x`` coefficients of every regime (then
    the global ones) with the regime ``wx`` coefficients, as spreg's
    ``_spat_diag_out``. spreg runs it for any ``slx_vars`` (and fails when
    some ``x`` are not lagged); here it is skipped then.
    """
    out = "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
    out += "TEST                              DF         VALUE           PROB\n"
    if reg.slx_lags == 1 and not isinstance(slx_vars, list):
        o = reg.output
        iw = o.index[(o["var_type"] == "wx") & (o["regime"] != "_Global")].tolist()
        ix = []
        for m in o["regime"].unique():
            ix.extend(o.index[(o["regime"] == m) & (o["var_type"] == "x")].tolist())
        idx = ix + iw + o.index[o["var_type"] == "rho"].tolist()
        reg.cfh_test = comfac_test(
            reg.rho, reg.betas[ix], reg.betas[iw], reg.vm[np.ix_(idx, idx)]
        )
        stat, p = reg.cfh_test
        name = "Common Factor Hypothesis Test"
        out += f"{name:<27s}    {len(iw):2d}   {stat:12.3f}        {p:9.4f}\n"
    return out


def check_method(method: str) -> str:
    """Upper-case and validate an ML log-determinant method."""
    m = method.upper()
    if m not in SUPPORTED_METHODS:
        raise ValueError(
            f"{method!r} is an unsupported method; expected one of "
            f"{[s.lower() for s in SUPPORTED_METHODS]}"
        )
    return m


def name_w(name, w) -> str | None:
    """spreg's ``set_name_w`` without comparing ``w`` to ``None`` elementwise."""
    return USER.set_name_w(name, None if w is None else _HAS_W)
