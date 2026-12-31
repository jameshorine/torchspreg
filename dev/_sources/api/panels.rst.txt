:order: 20

Panels
======

.. currentmodule:: torchspreg

Non-spatial panel estimators and data preparation (:mod:`torchspreg.panel`,
``spreg.panel``); :class:`PanelOperator` applies :math:`I_T \otimes W`
period by period.

.. autosummary::
   :toctree: ../generated/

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
   :toctree: ../generated/

   ML_LagFE
   ML_ErrorFE
   ML_LagPooled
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
   :toctree: ../generated/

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
   :toctree: ../generated/

   ML_LagRE
   ML_ErrorRE
   Panel_RE_Lag
   Panel_RE_Error
