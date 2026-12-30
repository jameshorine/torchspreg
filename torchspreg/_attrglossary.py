"""Shared descriptions of model attributes, by name (#250).

Used by :func:`torchspreg._attrdoc.attributes` to complete the ``Attributes``
sections of the model docstrings. The wording follows spreg's docstrings,
which are BSD-3-Clause licensed:

    Copyright (c) 2018, pysal-spreg developers. All rights reserved.
    Redistribution and use in source and binary forms, with or without
    modification, are permitted under the BSD 3-Clause License
    (https://github.com/pysal/spreg/blob/main/LICENSE.txt).

``OVERRIDES`` gives the entry for the models where spreg's attribute differs
in meaning, type or shape.
"""

GLOSSARY: dict[str, tuple[str, str]] = {
    "A1": ("str", "Form of the A1 moment matrix: 'het', 'hom' or 'hom_sc'."),
    "adi": ("float", "Average direct impact multiplier."),
    "adi_se": ("float", "Monte Carlo standard error of adi."),
    "aic": ("float", "Akaike information criterion."),
    "aii": ("float", "Average indirect impact multiplier."),
    "ak_test": (
        "tuple of float",
        (
            "Anselin-Kelejian test for residual spatial autocorrelation: (statistic, "
            "p-value)."
        ),
    ),
    "ar2": ("float", "Adjusted R squared."),
    "ati": ("float", "Average total impact multiplier."),
    "b2SLS": ("dict", "2SLS regression coefficients for each equation."),
    "b3SLS": ("dict", "3SLS regression coefficients for each equation."),
    "betas": ("ndarray, shape (k, 1)", "Estimated coefficients."),
    "bigE": ("ndarray, shape (n, n_eq)", "Residuals for each equation."),
    "bigK": (
        "ndarray, shape (n_eq, 1)",
        ("Number of explanatory variables, including the constant, for each equation."),
    ),
    "bigq": ("dict", "Instruments for each equation."),
    "bigX": ("dict", "Explanatory variables for each equation."),
    "bigXlag": ("dict", "Spatially lagged explanatory variables for each equation."),
    "bigXX": ("dict", "Cross products X_r'X_s, keyed by equation pair (r, s)."),
    "bigXy": ("dict", "Cross products X_r'y_s, keyed by equation pair (r, s)."),
    "bigy": ("dict", "Dependent variable for each equation."),
    "bigyend": ("dict", "Endogenous variables for each equation."),
    "bigylag": ("dict", "Spatially lagged dependent variable for each equation."),
    "bigYP": ("ndarray, shape (n, n_eq)", "SUR predicted values for each equation."),
    "bigZ": ("dict", "Exogenous and endogenous variables for each equation."),
    "bigZHy": ("dict", "Cross products Zhat_r'y_s, keyed by equation pair (r, s)."),
    "bigZHZH": ("dict", "Cross products Zhat_r'Zhat_s, keyed by equation pair (r, s)."),
    "bOLS": ("dict", "OLS regression coefficients for each equation."),
    "breusch_pagan": (
        "dict",
        ("Breusch-Pagan heteroskedasticity test: statistic 'bp', 'pvalue' and 'df'."),
    ),
    "bsk": (
        "pandas.DataFrame",
        ("Baltagi-Song-Koh LM tests for random effects and spatial error dependence."),
    ),
    "bstart": (
        "list of float or bool",
        ("Starting values for the betas, or False for the default start."),
    ),
    "bSUR": ("dict", "SUR regression coefficients for each equation."),
    "bSUR0": ("dict", "SUR coefficients estimated without spatial autocorrelation."),
    "cfh_test": (
        "tuple of float",
        ("Common factor hypothesis test: (statistic, p-value)."),
    ),
    "chow": (
        "torchspreg.regimes.Chow",
        ("Chow tests of coefficient stability across regimes, joint and per variable."),
    ),
    "chow_regimes": ("dict", "Chow tests across regimes for each equation."),
    "clikerr": (
        "float",
        (
            "Concentrated log-likelihood of equation-by-equation ML error estimation,"
            " without the constant."
        ),
    ),
    "cliksurerr": (
        "float",
        (
            "Concentrated log-likelihood of the ML SUR error model, without the "
            "constant."
        ),
    ),
    "clusters": (
        "ndarray, shape (n,)",
        ("Regime assigned to each observation by the endogenous regimes search."),
    ),
    "cols2regi": (
        "list of bool or str",
        ("Whether each column of x varies by regime, or 'all'."),
    ),
    "constant_regi": (
        "str",
        (
            "Constant setup for regimes: 'one' (held constant) or 'many' (one per "
            "regime)."
        ),
    ),
    "corr": ("ndarray, shape (n_eq, n_eq)", "Inter-equation error correlation matrix."),
    "d_upper_bound": (
        "list of float",
        ("Upper distance bound for each transformed-distance weights matrix."),
    ),
    "device": ("torch.device", "Device the fit ran on."),
    "df_resid": ("int", "Residual degrees of freedom, N T - N - k."),
    "direct": ("ndarray, shape (k,)", "Direct impacts for each variable."),
    "distance_metric": (
        "str",
        ("Distance metric used to build the transformed-distance weights."),
    ),
    "draws": (
        "dict or None",
        ("Simulated direct, indirect and total impacts; None without simulation."),
    ),
    "dtype": ("torch.dtype", "Floating-point dtype the fit ran in."),
    "durbin": (
        "tuple of float",
        ("Direct multipliers of the spatially lagged regressors, one per SLX lag."),
    ),
    "durbin_se": ("tuple of float", "Monte Carlo standard errors of durbin."),
    "dwh": (
        "tuple of float",
        ("Durbin-Wu-Hausman test for endogeneity: (statistic, p-value)."),
    ),
    "e_filtered": ("ndarray, shape (n, 1)", "Spatially filtered residuals."),
    "e_pred": (
        "ndarray, shape (n, 1)",
        ("Prediction errors from the reduced-form predicted values."),
    ),
    "eI": ("float", "Expected value of Moran's I under the null."),
    "epsilon": ("float", "Tolerance criterion used in the likelihood optimization."),
    "errllik": (
        "float",
        ("Log-likelihood of the error model without SUR, including the constant."),
    ),
    "f_stat": (
        "tuple of float",
        ("F test of joint significance of the slopes: (statistic, p-value)."),
    ),
    "fit": (
        "dict",
        (
            "Measures of fit: TPR, TNR, balanced accuracy and percent correctly "
            "predicted."
        ),
    ),
    "fixed_effects": (
        "ndarray, shape (N, 1)",
        (
            "Estimated individual fixed effects, one per cross-sectional unit; alias "
            "of mu_i."
        ),
    ),
    "h": (
        "ndarray or scipy.sparse.csr_array, shape (n, l)",
        ("Instruments, combining x and q."),
    ),
    "hac_var": (
        "ndarray",
        (
            "Exogenous variables and instruments, without the constant, used for the "
            "HAC covariance."
        ),
    ),
    "hausman_df": ("int", "Degrees of freedom of the Hausman test."),
    "hausman_p": ("float", "P-value of the Hausman test."),
    "hausman_stat": (
        "float",
        ("Chi-square statistic of the Hausman test of random against fixed effects."),
    ),
    "how": ("str", "Trace computation used: 'exact', 'dense' or 'stochastic'."),
    "hth": ("ndarray, shape (l, l)", "Cross product H'H of the instruments."),
    "hthi": ("ndarray, shape (l, l)", "Inverse of H'H."),
    "htz": ("ndarray, shape (l, k)", "Cross product H'Z."),
    "I": ("float", "Moran's I statistic."),
    "ihess": ("ndarray", "Inverse Hessian of the nonlinear least-squares objective."),
    "impacts": (
        "dict",
        ("Direct, indirect and total impacts by method, as Impacts objects."),
    ),
    "indirect": ("ndarray, shape (k,)", "Indirect impacts for each variable."),
    "iter_stop": (
        "str",
        ("Stop criterion reached in the iteration of steps 2a and 2b of Arraiz et al."),
    ),
    "iteration": ("int", "Number of iterations of steps 2a and 2b of Arraiz et al."),
    "jarque_bera": (
        "dict",
        ("Jarque-Bera normality test: statistic 'jb', 'pvalue' and 'df'."),
    ),
    "joinlam": (
        "tuple of float or None",
        (
            "Test of joint significance of lambda across equations: (statistic, df, "
            "p-value)."
        ),
    ),
    "joinrho": (
        "tuple of float or None",
        (
            "Test of joint significance of rho across equations: (statistic, df, "
            "p-value)."
        ),
    ),
    "k": (
        "int",
        (
            "Number of variables for which coefficients are estimated, including the "
            "constant."
        ),
    ),
    "kf": ("int", "Number of variables held fixed (global) across regimes."),
    "knn": (
        "list of int",
        ("Number of nearest neighbors for each transformed-distance weights matrix."),
    ),
    "koenker_bassett": (
        "dict",
        ("Koenker-Bassett heteroskedasticity test: statistic 'kb', 'pvalue' and 'df'."),
    ),
    "KP_error": (
        "ndarray, shape (2,)",
        (
            "Kelejian-Prucha Moran-type test for spatial error correlation: "
            "[statistic, p-value]."
        ),
    ),
    "kr": ("int", "Number of variables that vary by regime."),
    "kryd": ("int", "Number of endogenous variables that vary by regime."),
    "kstar": ("int", "Number of endogenous variables."),
    "L0": ("float", "Log-likelihood of the constant-only null model."),
    "lam": (
        "float",
        ("Estimated spatial autoregressive coefficient of the error, lambda."),
    ),
    "lamols": (
        "ndarray, shape (n_eq, 1)",
        (
            "Spatial autoregressive coefficients from equation-by-equation ML error "
            "estimation."
        ),
    ),
    "lamsetp": (
        "tuple or None",
        ("Inference for lambda: standard errors, z values and p-values."),
    ),
    "lamsur": (
        "ndarray, shape (n_eq, 1)",
        ("Spatial autoregressive coefficients of the SUR error model."),
    ),
    "lamtest": (
        "tuple of float or None",
        ("Test of equal lambda across equations: (statistic, df, p-value)."),
    ),
    "ldetS0": (
        "float",
        ("Log determinant of Sigma for the null model, OLS by equation."),
    ),
    "ldetS1": ("float", "Log determinant of Sigma for the SUR model."),
    "likrlambda": (
        "tuple of float or None",
        (
            "Likelihood ratio test on the spatial autoregressive coefficients: "
            "(statistic, df, p-value)."
        ),
    ),
    "ll": ("float", "Log-likelihood."),
    "llik": (
        "float",
        ("Log-likelihood of the classic SUR estimation, including the constant."),
    ),
    "lm_error": (
        "tuple of float",
        ("LM test for spatial error dependence: (statistic, p-value)."),
    ),
    "lm_lag": (
        "tuple of float",
        ("LM test for spatial lag dependence: (statistic, p-value)."),
    ),
    "lm_sarma": (
        "tuple of float",
        ("LM SARMA test for joint lag and error dependence: (statistic, p-value)."),
    ),
    "lm_slxerr": (
        "tuple of float",
        (
            "Joint LM test for WX and spatial error (SLX-error model): (statistic, "
            "p-value)."
        ),
    ),
    "lm_spdurbin": (
        "tuple of float",
        ("Joint LM test for the spatial Durbin model: (statistic, p-value)."),
    ),
    "lm_wx": (
        "tuple of float",
        ("LM test for spatially lagged regressors WX: (statistic, p-value)."),
    ),
    "lme": (
        "tuple of float",
        ("LM test for spatial error dependence: (statistic, p-value)."),
    ),
    "lmEtest": (
        "tuple of float or None",
        ("LM test for spatial error autocorrelation in SUR: (statistic, df, p-value)."),
    ),
    "lml": (
        "tuple of float",
        ("LM test for spatial lag dependence: (statistic, p-value)."),
    ),
    "lmlagtest": (
        "tuple of float or None",
        ("LM test for spatial lag autocorrelation in SUR: (statistic, df, p-value)."),
    ),
    "lmslxerr": (
        "tuple of float",
        (
            "Joint LM test for WX and spatial error (SLX-error model): (statistic, "
            "p-value)."
        ),
    ),
    "lmspdurbin": (
        "tuple of float",
        ("Joint LM test for the spatial Durbin model: (statistic, p-value)."),
    ),
    "lmtest": (
        "tuple of float or None",
        ("LM test on the off-diagonal elements of Sigma: (statistic, df, p-value)."),
    ),
    "lmwx": (
        "tuple of float",
        ("LM test for spatially lagged regressors WX: (statistic, p-value)."),
    ),
    "logl": ("float", "Log-likelihood of the estimation."),
    "logll": ("float", "Maximized log-likelihood, including constant terms."),
    "LR": (
        "tuple of float",
        ("Likelihood ratio test that all slopes are zero: (statistic, p-value)."),
    ),
    "lrtest": (
        "tuple of float or None",
        (
            "Likelihood ratio test on the off-diagonal elements of Sigma: (statistic,"
            " df, p-value)."
        ),
    ),
    "LRtest": (
        "dict",
        (
            "Likelihood ratio test that all slopes are zero: null log-likelihood, "
            "statistic, df and p-value."
        ),
    ),
    "maxiter": ("int", "Maximum number of iterations."),
    "mcfadrho": ("float", "McFadden's rho, 1 - logl / L0."),
    "mean_mu_i": ("float", "Mean of the individual fixed effects mu_i."),
    "mean_y": ("float", "Mean of the dependent variable."),
    "message": ("str", "Optimizer message on termination."),
    "method": ("str", "Log-determinant (log Jacobian) computation method."),
    "moran_res": (
        "tuple of float",
        ("Moran's I of the residuals: (I, standardized I, p-value)."),
    ),
    "model": ("str", "Model type: ``'lag'`` or ``'error'``."),
    "op": (
        "WeightsOperator",
        "The weights as a matrix-free operator on the fit's device.",
    ),
    "tr3": (
        "str",
        "How the trace of M'M is computed: ``'exact'`` or ``'symmetrized'``.",
    ),
    "trace_probes": ("int", "Number of Hutchinson probes for stochastic traces."),
    "trace_probe_batch": ("int", "Trace probes solved at once."),
    "trace_seed": ("int", "Seed of the trace probes."),
    "vm_traces": (
        "str",
        "How the information-matrix traces are computed: ``'dense'`` or "
        "``'stochastic'``.",
    ),
    "mu_i": (
        "ndarray, shape (N, 1)",
        ("Estimated individual fixed effects, one per cross-sectional unit."),
    ),
    "mulColli": ("float", "Multicollinearity condition number."),
    "multi": ("dict", "Results of each separate regime regression, keyed by regime."),
    "multipliers": (
        "torchspreg.impacts.Multipliers",
        ("Spatial multipliers at the estimated rho."),
    ),
    "n": ("int", "Number of observations."),
    "n2": ("float", "Half the number of observations, n / 2."),
    "n_eq": ("int", "Number of equations."),
    "name_bigq": ("dict", "Names of the instruments for each equation."),
    "name_bigX": ("dict", "Names of the explanatory variables for each equation."),
    "name_bigy": ("dict", "Name of the dependent variable for each equation."),
    "name_bigyend": ("dict", "Names of the endogenous variables for each equation."),
    "name_coords": ("list of str or str", "Names of the coordinate variables."),
    "name_ds": ("str", "Name of the dataset for use in output."),
    "name_gwk": ("str or None", "Name of the kernel weights matrix for use in output."),
    "name_h": ("list of str", "Names of all instruments for use in output."),
    "name_q": ("list of str", "Names of the external instruments for use in output."),
    "name_regimes": ("str", "Name of the regimes variable for use in output."),
    "name_w": ("str", "Name of the weights matrix for use in output."),
    "name_x": ("list of str", "Names of the independent variables for use in output."),
    "name_x0": (
        "list of str",
        (
            "Names of the exogenous variables whose spatial lags form the instruments"
            " in SLX models."
        ),
    ),
    "name_x_r": (
        "list of str",
        ("Names of the variables considered for regimes, before the regime expansion."),
    ),
    "name_y": ("str", "Name of the dependent variable for use in output."),
    "name_yend": (
        "list of str",
        ("Names of the endogenous variables for use in output."),
    ),
    "name_z": (
        "list of str",
        ("Names of the exogenous and endogenous variables for use in output."),
    ),
    "names": ("list of str", "Names of the variables whose impacts are reported."),
    "nfev": ("int", "Number of likelihood evaluations by the optimizer."),
    "nit": ("int", "Number of iterations of the nonlinear optimizer."),
    "niter": ("int", "Number of iterations of the SUR FGLS estimation."),
    "nr": ("int", "Number of regimes."),
    "olsE": ("ndarray, shape (n, n_eq)", "OLS residuals for each equation."),
    "optim": ("str", "Optimization method."),
    "options": ("dict or None", "Options passed to scipy.optimize.minimize."),
    "other_mid": ("str", "Model-specific text for the middle of the summary report."),
    "other_top": ("str", "Model-specific text for the top of the summary report."),
    "output": ("pandas.DataFrame", "Regression results table."),
    "output_chow": (
        "pandas.DataFrame",
        ("Chow test results by variable, with the global test."),
    ),
    "p_norm": ("float", "Two-sided p-value of the standardized Moran's I."),
    "pfora1a2": (
        "ndarray, shape (l, k)",
        ("Product n (Z'H(H'H)^-1)' varb, used in the A1 and A2 moments."),
    ),
    "phi": (
        "float",
        ("Weight on the cross-sectional component, phi^2 = sig2 / (t sig2_u + sig2)."),
    ),
    "phiy": (
        "ndarray, shape (n, 1)",
        ("Standard normal density at the linear index xb."),
    ),
    "Pinkse_error": (
        "ndarray, shape (2,)",
        ("Pinkse LM test for spatial error correlation: [statistic, p-value]."),
    ),
    "pow": ("int", "Highest power of W used in the power-series multipliers."),
    "pr2": ("float", "Pseudo R squared: squared correlation between y and predy."),
    "pr2_e": (
        "float",
        (
            "Spatial pseudo R squared: squared correlation between y and the reduced-"
            "form predy_e."
        ),
    ),
    "predflag": ("bool", "Whether to print the prediction table predtable."),
    "predpc": ("float", "Percent of y correctly predicted."),
    "predtable": (
        "dict",
        ("Prediction table of actual against predicted outcomes, with margins."),
    ),
    "predy": ("ndarray, shape (n, 1)", "Predicted values of y."),
    "predy_e": ("ndarray, shape (n, 1)", "Predicted values from the reduced form."),
    "predybin": (
        "ndarray, shape (n, 1)",
        ("Binary predictions: 1 where predy > 0.5, else 0."),
    ),
    "PS_error": (
        "ndarray, shape (2,)",
        ("Pinkse-Slade LM test for spatial error correlation: [statistic, p-value]."),
    ),
    "q": (
        "ndarray or scipy.sparse.csr_array",
        ("External exogenous variables used as instruments, one column each."),
    ),
    "r2": ("float", "R squared."),
    "regime_err_sep": ("bool", "Whether a separate regression is run for each regime."),
    "regime_lag_sep": (
        "bool",
        ("Whether the spatial lag parameter is estimated separately for each regime."),
    ),
    "regimes": (
        "list or ndarray, shape (n,)",
        ("Regime of each observation, aligned with x."),
    ),
    "regimes_set": ("list", "Unique regime values, in order."),
    "rho": (
        "ndarray, shape (1,)",
        ("Estimated spatial autoregressive coefficient, rho."),
    ),
    "rlm_durlag": (
        "tuple of float",
        (
            "Robust LM test for a spatial lag in the spatial Durbin model: "
            "(statistic, p-value)."
        ),
    ),
    "rlm_error": (
        "tuple of float",
        ("Robust LM test for spatial error dependence: (statistic, p-value)."),
    ),
    "rlm_lag": (
        "tuple of float",
        ("Robust LM test for spatial lag dependence: (statistic, p-value)."),
    ),
    "rlm_wx": (
        "tuple of float",
        ("Robust LM test for spatially lagged regressors WX: (statistic, p-value)."),
    ),
    "rlmdurlag": (
        "tuple of float",
        (
            "Robust LM test for a spatial lag in the spatial Durbin model: "
            "(statistic, p-value)."
        ),
    ),
    "rlme": (
        "tuple of float",
        ("Robust LM test for spatial error dependence: (statistic, p-value)."),
    ),
    "rlml": (
        "tuple of float",
        ("Robust LM test for spatial lag dependence: (statistic, p-value)."),
    ),
    "rlmwx": (
        "tuple of float",
        ("Robust LM test for spatially lagged regressors WX: (statistic, p-value)."),
    ),
    "robust": ("str", "Adjustment for robust standard errors."),
    "sarma": (
        "tuple of float",
        ("LM SARMA test for joint lag and error dependence: (statistic, p-value)."),
    ),
    "scale": ("ndarray, shape (1,) or (1, 1)", "Scale factor of the marginal effects."),
    "scalem": ("str", "Method for scaling the marginal effects: 'phimean' or 'xmean'."),
    "schwarz": ("float", "Schwarz information criterion."),
    "score": ("float", "Total sum of squared residuals of the chosen regimes."),
    "se": (
        "dict or None",
        (
            "Simulated standard errors of the direct, indirect and total impacts; "
            "None without simulation."
        ),
    ),
    "sig": (
        "ndarray, shape (n_eq, n_eq)",
        ("Inter-equation error covariance matrix, Sigma."),
    ),
    "sig2": ("float", "Sigma squared used in computations."),
    "sig2_1": (
        "float",
        ("KKP variance component sigma2_1, equal to sigma2_v + T sigma2_mu."),
    ),
    "sig2_u": ("ndarray, shape (1, 1)", "Variance of the random effects."),
    "sig2_v": ("float", "Variance of the idiosyncratic error component, sigma2_v."),
    "sig2ML": ("float", "Sigma squared, maximum likelihood estimate (u'u / n)."),
    "sig2n": ("float", "Sigma squared computed with n in the denominator."),
    "sig2n_k": ("float", "Sigma squared computed with n - k in the denominator."),
    "sig_ols": ("ndarray, shape (n_eq, n_eq)", "Sigma matrix of the OLS residuals."),
    "sigma2_epsilon": ("float", "Estimated variance of the idiosyncratic errors."),
    "sigma2_mu": ("float", "Estimated variance of the random effects."),
    "sign": ("float", "Residual variance, u'u / n."),
    "slopes": (
        "ndarray, shape (k - 1, 1)",
        ("Marginal effects of the independent variables."),
    ),
    "slopes_std_err": (
        "ndarray, shape (k - 1, 1)",
        ("Standard errors of the marginal effects."),
    ),
    "slopes_vm": (
        "ndarray, shape (k - 1, k - 1)",
        ("Variance-covariance matrix of the marginal effects."),
    ),
    "slopes_z_stat": (
        "list of tuple",
        ("z statistics of the marginal effects: (statistic, p-value) pairs."),
    ),
    "slx_lags": ("int", "Number of spatial lags of x included as SLX terms."),
    "slx_vars": (
        "str or list of bool",
        ("Variables to lag: 'All' or one boolean per column of x."),
    ),
    "sp_multipliers": (
        "dict or None",
        ("Spatial multipliers (adi, aii, ati) by impacts method."),
    ),
    "SSR": (
        "list of float",
        (
            "Total sum of squared residuals for each number of regimes tried, "
            "starting at 2."
        ),
    ),
    "status": ("int", "Optimizer termination status code."),
    "std_err": ("ndarray, shape (k,)", "Standard errors of the betas."),
    "std_y": ("float", "Standard deviation of the dependent variable."),
    "step1c": ("bool", "Whether step 1c of Arraiz et al. is included."),
    "success": ("bool", "Whether the optimizer converged."),
    "summary": ("str", "Summary of regression results and diagnostics."),
    "sur_inf": (
        "dict",
        ("Standard errors, z values and p-values of the coefficients by equation."),
    ),
    "surchow": (
        "list of tuple or None",
        ("Chow tests of each coefficient across equations: (statistic, df, p-value)."),
    ),
    "surerrllik": (
        "float",
        ("Log-likelihood of the SUR error model, including the constant."),
    ),
    "t": ("int", "Number of time periods."),
    "t_stat": (
        "list of tuple",
        ("t statistics of the betas: (statistic, p-value) pairs."),
    ),
    "theta": ("float", "Quasi-demeaning weight: 0 is pooled OLS, 1 is fixed effects."),
    "title": ("str", "Name of the regression method used."),
    "torch_fit": (
        "object",
        (
            "The core fit behind the attributes, in NumPy float64 with the core's "
            "field names: a record such as MLFit, GMFit or TSLSFit, a dict of "
            "them by regime, or a dict of result arrays. See "
            ":ref:`results-torch-fit`."
        ),
    ),
    "total": ("ndarray, shape (k,)", "Total impacts for each variable."),
    "transform": (
        "list of str",
        ("Distance transformation for each weights matrix: 'power' or 'exponential'."),
    ),
    "tsls_inf": (
        "dict",
        (
            "Standard errors, z values and p-values of the 3SLS coefficients by "
            "equation."
        ),
    ),
    "tslsE": ("ndarray, shape (n, n_eq)", "2SLS residuals for each equation."),
    "u": ("ndarray, shape (n, 1)", "Residuals."),
    "u_gen": ("ndarray, shape (n, 1)", "Generalized residuals."),
    "u_naive": ("ndarray, shape (n, 1)", "Naive residuals, y - predy."),
    "utu": ("float", "Sum of squared residuals."),
    "varb": (
        "ndarray, shape (k, k)",
        (
            "Unscaled covariance of the coefficients, (Z'H(H'H)^-1 H'Z)^-1 in 2SLS "
            "models."
        ),
    ),
    "verbose": ("bool", "Whether optimizer progress is printed."),
    "vI": ("float", "Variance of Moran's I under the null."),
    "vm": ("ndarray, shape (k, k)", "Variance-covariance matrix of the betas."),
    "vm1": (
        "ndarray, shape (k + 1, k + 1)",
        ("Variance-covariance matrix of the betas and sigma squared."),
    ),
    "w": ("libpysal.weights.W or libpysal.graph.Graph", "Spatial weights as passed."),
    "warn": ("str", "Warning text, for example about a truncated power series."),
    "warning": ("str", "Warning messages raised during estimation."),
    "weights": (
        "ndarray, shape (n, 1)",
        ("Observation weights used in weighted least squares."),
    ),
    "white": (
        "dict",
        ("White heteroskedasticity test: statistic 'wh', 'pvalue' and 'df'."),
    ),
    "x": (
        "ndarray or scipy.sparse.csr_array, shape (n, k)",
        ("Independent (exogenous) variables, including the constant."),
    ),
    "xb": ("ndarray, shape (n, 1)", "Linear index x'betas."),
    "xmean": (
        "ndarray, shape (k, 1)",
        ("Means of the explanatory variables, used for the marginal effects."),
    ),
    "xtx": ("ndarray, shape (k, k)", "Cross product X'X."),
    "xtxi": ("ndarray, shape (k, k)", "Inverse of X'X."),
    "xw": (
        "ndarray, shape (n, h)",
        ("Columns of x that receive the W(alpha) transformation."),
    ),
    "y": ("ndarray, shape (n, 1)", "Dependent variable."),
    "yend": (
        "ndarray or scipy.sparse.csr_array, shape (n, p)",
        ("Endogenous variables."),
    ),
    "z": (
        "ndarray or scipy.sparse.csr_array, shape (n, k)",
        ("Exogenous and endogenous variables, [x, yend]."),
    ),
    "z_stat": (
        "list of tuple",
        ("z statistics of the betas: (statistic, p-value) pairs."),
    ),
    "zI": ("float", "Standardized Moran's I (z-value)."),
    "zthhthi": ("ndarray, shape (k, l)", "Product Z'H(H'H)^-1."),
}

OVERRIDES: dict[str, tuple[tuple[str, ...], tuple[str, str]]] = {
    "k": (
        (
            "GMM_Error",
            "GMM_Error_Regimes",
            "GM_Combo",
            "GM_Combo_Het",
            "GM_Combo_Het_Regimes",
            "GM_Combo_Hom",
            "GM_Combo_Hom_Regimes",
            "GM_Combo_Regimes",
            "GM_Endog_Error",
            "GM_Endog_Error_Het",
            "GM_Endog_Error_Het_Regimes",
            "GM_Endog_Error_Hom",
            "GM_Endog_Error_Hom_Regimes",
            "GM_Endog_Error_Regimes",
            "GM_Error",
            "GM_ErrorPooled",
            "GM_ErrorRE",
            "GM_Error_Het",
            "GM_Error_Het_Regimes",
            "GM_Error_Hom",
            "GM_Error_Hom_Regimes",
            "GM_Error_Regimes",
            "ML_Error",
            "ML_ErrorFE",
            "ML_ErrorPooled",
            "ML_ErrorRE",
            "ML_Error_Regimes",
            "Panel_FE_Error",
            "Panel_RE_Error",
            "SURerrorGM",
            "SURerrorML",
            "SpatialError",
        ),
        (
            "int",
            "Number of coefficients in ``betas``, lambda excluded (as spreg counts).",
        ),
    ),
    "sig2": (
        (
            "ML_Error",
            "ML_ErrorFE",
            "ML_ErrorPooled",
            "ML_ErrorRE",
            "ML_Error_Regimes",
            "Panel_FE_Error",
            "Panel_RE_Error",
        ),
        (
            "ndarray, shape (1, 1)",
            "Residual variance, kept as a (1, 1) array as in spreg.",
        ),
    ),
    "predy": (
        (
            "BaseProbit",
            "Probit",
        ),
        ("ndarray, shape (n, 1)", "Predicted probabilities."),
    ),
    "warning": (
        (
            "BaseProbit",
            "Probit",
        ),
        ("bool", "True when the optimizer did not converge cleanly."),
    ),
    "w": (
        (
            "BaseNSLX",
            "NSLX",
        ),
        (
            "list of scipy.sparse.csr_array",
            "Transformed-distance weights matrices, one per distance band.",
        ),
    ),
    "n": (
        ("GM_KKP",),
        ("int", "Number of cross-sectional units."),
    ),
}
