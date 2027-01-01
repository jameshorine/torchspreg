:order: 180

Spatial regimes
===============

.. currentmodule:: torchspreg

:class:`OLS_Regimes`, regime-restricted weights, the regime design without the
``n x (k R)`` sparse matrix, and Chow and Wald tests (:mod:`torchspreg.regimes`,
``spreg.regimes``).

.. autosummary::
   :toctree: ../generated/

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
