:order: 80

Spatial weights
===============

.. currentmodule:: torchspreg

.. autosummary::
   :toctree: ../generated/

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
