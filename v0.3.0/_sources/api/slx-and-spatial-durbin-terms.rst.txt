:order: 110

SLX and spatial Durbin terms
============================

.. currentmodule:: torchspreg

Spatial lags of the regressors built on the device, and the common factor
test of the spatial Durbin model (``ML_Lag(slx_lags=...)``,
``ML_Error(slx_lags=...)``).

.. autosummary::
   :toctree: ../generated/

   spatial_lags
   comfac_test

The nonlinear SLX model (:class:`NSLX`) uses distance-decay weights from a
``k``-nearest-neighbour graph built once (:mod:`torchspreg.nslx`,
``spreg.utils.make_wnslx``).

.. autosummary::
   :toctree: ../generated/

   nslx_weights
   NSLXWeights
