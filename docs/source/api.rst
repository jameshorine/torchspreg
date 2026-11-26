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

Warnings
--------

.. autosummary::
   :toctree: generated/

   PrecisionWarning
