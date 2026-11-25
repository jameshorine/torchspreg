API reference
=============

.. currentmodule:: torchspreg

spreg-compatible models
-----------------------

.. autosummary::
   :toctree: generated/

   ML_Lag
   ML_Error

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
only implement products.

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
