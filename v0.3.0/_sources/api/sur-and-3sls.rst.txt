:order: 30

SUR and 3SLS
============

.. currentmodule:: torchspreg

Systems of equations (:mod:`torchspreg.sur`, ``spreg.sur``), their utilities
(:mod:`torchspreg.sur_utils`) and tests (:mod:`torchspreg.diagnostics_sur`).

.. autosummary::
   :toctree: ../generated/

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
