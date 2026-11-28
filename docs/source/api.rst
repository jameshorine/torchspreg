API reference
=============

.. currentmodule:: torchspreg

spreg-compatible models
-----------------------

.. autosummary::
   :toctree: generated/

   OLS
   OLS_Regimes
   TSLS
   TSLS_Regimes
   ML_Lag
   ML_Error
   ML_Lag_Regimes
   ML_Error_Regimes
   GM_Lag
   GM_Lag_Regimes
   GM_Error
   GM_Endog_Error
   GM_Combo
   GM_Error_Het
   GM_Endog_Error_Het
   GM_Combo_Het
   GM_Error_Hom
   GM_Endog_Error_Hom
   GM_Combo_Hom
   GMM_Error
   GM_Error_Regimes
   GM_Endog_Error_Regimes
   GM_Combo_Regimes
   GM_Error_Het_Regimes
   GM_Endog_Error_Het_Regimes
   GM_Combo_Het_Regimes
   GM_Error_Hom_Regimes
   GM_Endog_Error_Hom_Regimes
   GM_Combo_Hom_Regimes
   GMM_Error_Regimes
   OLS_Endog_Regimes
   TSLS_Endog_Regimes
   GM_Lag_Endog_Regimes
   Probit
   NSLX

Panels
------

Non-spatial panel estimators and data preparation (:mod:`torchspreg.panel`,
``spreg.panel``); :class:`PanelOperator` applies :math:`I_T \otimes W`
period by period.

.. autosummary::
   :toctree: generated/

   PooledOLS
   PanelFE
   PanelRE
   PanelOperator
   panel.prepare_panel
   panel.PanelData
   panel.PanelFit
   panel.check_panel
   panel.demean_panel
   panel.panel_means
   panel.time_inv_check
   panel.hausman

Spatial panel models by ML (:mod:`torchspreg.panel_ml`, ``spreg.panel`` and
``spreg.panel_fe``): log-determinants and traces of ``W`` times ``T``.

.. autosummary::
   :toctree: generated/

   ML_LagFE
   ML_ErrorFE
   ML_ErrorPooled
   Panel_FE_Lag
   Panel_FE_Error
   panel_ml.PanelSpatialLag
   panel_ml.PanelSpatialError
   panel_ml.PanelLogDet

Spatial error panels by GM (:mod:`torchspreg.panel_gm`, ``spreg.panel`` and
``spreg.sp_panels``): pooled (Arraiz et al. 2010) and random effects (Kapoor,
Kelejian and Prucha 2007).

.. autosummary::
   :toctree: generated/

   GM_ErrorPooled
   GM_ErrorRE
   GM_KKP
   panel_gm.fit_gm_error_re
   panel_gm.kkp_moments
   panel_gm.kkp_tau
   panel_gm.KKPFit

Random-effects spatial panels by ML (:mod:`torchspreg.panel_re_ml`,
``spreg.panel`` and ``spreg.panel_re``): sparse LU or Lanczos quadrature on
:math:`I + T\phi BB'`.

.. autosummary::
   :toctree: generated/

   ML_LagRE
   ML_ErrorRE
   Panel_RE_Lag
   Panel_RE_Error

SUR and 3SLS
------------

Systems of equations (:mod:`torchspreg.sur`, ``spreg.sur``), their utilities
(:mod:`torchspreg.sur_utils`) and tests (:mod:`torchspreg.diagnostics_sur`).

.. autosummary::
   :toctree: generated/

   SUR
   ThreeSLS
   BaseSUR
   BaseThreeSLS
   sur_utils.sur_dictxy
   sur_utils.sur_dictZ
   sur_utils.sur_crossprod
   sur_utils.sur_est
   sur_utils.sur_resids
   sur_utils.sur_predict
   sur_utils.sur_mat2dict
   sur_utils.sur_dict2mat
   sur_utils.sur_corr
   sur_utils.filter_dict
   sur_utils.check_k
   diagnostics_sur.sur_setp
   diagnostics_sur.sur_lrtest
   diagnostics_sur.sur_lmtest
   diagnostics_sur.sur_chow
   diagnostics_sur.sur_joinrho
   diagnostics_sur.lam_setp
   diagnostics_sur.surLMe
   diagnostics_sur.surLMlag

Spatial lag SUR
---------------

Spatial lag SUR by 3SLS (:mod:`torchspreg.sur_lag`, ``spreg.sur_lag``); its
joint test on the lag coefficients is
:func:`~torchspreg.diagnostics_sur.sur_joinrho`.

.. autosummary::
   :toctree: generated/

   SURlagIV

Spatial error SUR
-----------------

Spatial error SUR by GM and ML (:mod:`torchspreg.sur_error`,
``spreg.sur_error``).

.. autosummary::
   :toctree: generated/

   SURerrorGM
   SURerrorML
   BaseSURerrorGM
   BaseSURerrorML
   sur_error.surerrvm

Base estimators
---------------

.. autosummary::
   :toctree: generated/

   BaseOLS
   BaseWLS
   BaseTSLS
   BaseGM_Lag
   fit_ols
   OLSFit
   tsls_fit
   TSLSFit
   BaseProbit
   fit_probit
   ProbitFit
   probit.newton
   BaseNSLX
   fit_nslx
   NSLXFit

Torch-native models
-------------------

.. autosummary::
   :toctree: generated/

   SpatialLag
   SpatialError
   MLFit

Spatial weights
---------------

.. autosummary::
   :toctree: generated/

   as_operator
   WeightsOperator
   SparseWeights
   RasterWeights
   A1Operator
   A2Operator

Every weights operator carries exact traces (``s0``, ``s1``, ``trace_w2``,
``trace_wtw``, ``trace_wtww``, ``frob_wtw``), ``diag_wtw``, Hadamard forms
(``hadamard_form``) and Hutchinson estimates (``estimate``) for operators that
only implement products. ``restrict`` keeps the links within regimes
(:func:`regimes.restrict`).

Log-determinants
----------------

.. autosummary::
   :toctree: generated/

   make_logdet
   LogDet
   DenseLogDet
   EigLogDet
   LULogDet
   ChebLogDet
   TaylorLogDet

Solves and traces
-----------------

.. autosummary::
   :toctree: generated/

   resolvent
   info_traces
   Traces

SLX and spatial Durbin terms
----------------------------

Spatial lags of the regressors built on the device, and the common factor
test of the spatial Durbin model (``ML_Lag(slx_lags=...)``,
``ML_Error(slx_lags=...)``).

.. autosummary::
   :toctree: generated/

   spatial_lags
   comfac_test

The nonlinear SLX model (:class:`NSLX`) uses distance-decay weights from a
``k``-nearest-neighbour graph built once (:mod:`torchspreg.nslx`,
``spreg.utils.make_wnslx``).

.. autosummary::
   :toctree: generated/

   nslx_weights
   NSLXWeights

Diagnostics
-----------

Fit statistics and specification tests (:mod:`torchspreg.diagnostics`,
``spreg.diagnostics``).

.. autosummary::
   :toctree: generated/

   diagnostics.chisqprob
   diagnostics.gram
   diagnostics.nested_rss
   diagnostics.f_stat
   diagnostics.t_stat
   diagnostics.r2
   diagnostics.ar2
   diagnostics.se_betas
   diagnostics.log_likelihood
   diagnostics.akaike
   diagnostics.schwarz
   diagnostics.likratiotest
   diagnostics.vm_trace_se
   diagnostics.condition_index
   diagnostics.jarque_bera
   diagnostics.breusch_pagan
   diagnostics.koenker_bassett
   diagnostics.white
   diagnostics.vif
   diagnostics.constant_check

Spatial diagnostics
-------------------

Matrix-free LM tests and Moran's I of the residuals
(:mod:`torchspreg.diagnostics_sp`, ``spreg.diagnostics_sp``).

.. autosummary::
   :toctree: generated/

   diagnostics_sp.LMtests
   diagnostics_sp.MoranRes
   diagnostics_sp.SpatialDiagCache
   diagnostics_sp.lm_tests
   diagnostics_sp.moran_i
   diagnostics_sp.moran_res

.. A stub page for LM_TESTS would collide with lm_tests on case-insensitive
   file systems, so the constant is documented inline.

.. autodata:: torchspreg.diagnostics_sp.LM_TESTS
   :no-value:

Pooled-panel LM tests without the dense ``NT x NT`` annihilator
(:mod:`torchspreg.diagnostics_panel`, ``spreg.diagnostics_panel``).

.. autosummary::
   :toctree: generated/

   panel_LMlag
   panel_LMerror
   panel_rLMlag
   panel_rLMerror
   panel_lm_tests
   BSK_tests
   diagnostics_panel.lmc_re_terms

Probit diagnostics
------------------

Fit measures, the LR test, marginal effects and spatial tests of a probit
(:mod:`torchspreg.diagnostics_probit`, ``spreg.diagnostics_probit``).

.. autosummary::
   :toctree: generated/

   diagnostics_probit.pred_table
   diagnostics_probit.probit_fit
   diagnostics_probit.probit_lrtest
   diagnostics_probit.mcfad_rho
   diagnostics_probit.probit_ape
   diagnostics_probit.sp_tests
   diagnostics_probit.moran_KP

Specification search
--------------------

spreg's search strategies (:mod:`torchspreg.spsearch`, ``spreg.spsearch``).

.. autosummary::
   :toctree: generated/

   stge_classic
   stge_kb
   stge_pre
   gets_gns
   gets_sdm

Robust covariance
-----------------

White and spatial HAC covariance (:mod:`torchspreg.robust`,
``spreg.robust``).

.. autosummary::
   :toctree: generated/

   robust.KernelWeights
   robust.as_kernel
   robust.check_robust
   robust.robust_psi0
   robust.robust_vm
   robust.hac_multi

Impacts
-------

Matrix-free spatial multipliers, direct, indirect and total impacts, and
observation-level impacts (:mod:`torchspreg.impacts`,
``spreg.sputils.spmultiplier`` and ``i_multipliers``).

.. autosummary::
   :toctree: generated/

   impacts.Multipliers
   impacts.Impacts
   impacts.spmultiplier
   impacts.spatial_impacts
   impacts.i_multipliers

Spatial regimes
---------------

:class:`OLS_Regimes`, regime-restricted weights, the regime design without the
``n x (k R)`` sparse matrix, and Chow and Wald tests (:mod:`torchspreg.regimes`,
``spreg.regimes``).

.. autosummary::
   :toctree: generated/

   regimes.restrict
   regimes.RegimeRasterWeights
   regimes.w_regime
   regimes.w_regimes
   regimes.w_regimes_union
   regimes.regime_index
   regimes.RegimeDesign
   regimes.segment_gram
   regimes.SegmentGram
   regimes.regime_ols
   regimes.RegimeOLSFit
   regimes.stack_multi
   regimes.separate_ml
   regimes.check_reg_list
   regimes.check_regimes
   regimes.check_regi_args
   regimes.check_cols2regi
   regimes.check_const_regi
   regimes.set_name_x_regimes
   regimes.Chow
   regimes.Wald
   regimes.chow_test
   regimes.wald_test
   regimes.buildR
   regimes.buildR1var
   twosls_regimes.regime_tsls
   twosls_regimes.RegimeTSLSFit
   Skater_reg
   optim_k

Differentiable losses
---------------------

.. autosummary::
   :toctree: generated/

   nn.SpatialLagNLL
   nn.SpatialErrorNLL

Example data
------------

.. autosummary::
   :toctree: generated/

   datasets.california_housing
   datasets.pace_barry_weights
   datasets.CaliforniaHousing

Simulation
----------

.. autosummary::
   :toctree: generated/

   dgp.make_error
   dgp.make_x
   dgp.make_wx
   dgp.make_xb
   dgp.make_wxg
   dgp.dgp_errproc
   dgp.dgp_ols
   dgp.dgp_slx
   dgp.dgp_sperror
   dgp.dgp_slxerror
   dgp.dgp_lag
   dgp.dgp_spdurbin
   dgp.dgp_lagerr
   dgp.dgp_gns
   dgp.dgp_mess
   dgp.dgp_probit
   dgp.make_bin
   dgp.make_heterror
   dgp.make_vmult

Warnings
--------

.. autosummary::
   :toctree: generated/

   PrecisionWarning
