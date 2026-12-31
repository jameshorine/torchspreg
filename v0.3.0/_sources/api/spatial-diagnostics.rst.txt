:order: 130

Spatial diagnostics
===================

.. currentmodule:: torchspreg

Matrix-free LM tests and Moran's I of the residuals
(:mod:`torchspreg.diagnostics_sp`, ``spreg.diagnostics_sp``).

.. autosummary::
   :toctree: ../generated/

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
   :toctree: ../generated/

   panel_LMlag
   panel_LMerror
   panel_rLMlag
   panel_rLMerror
   panel_lm_tests
   BSK_tests
   diagnostics_panel.lmc_re_terms
