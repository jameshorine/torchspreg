"""The torchspreg summary report.

torchspreg's own code for ``model.summary`` (#82). The layout is spreg's,
character for character (spreg 1.9.2 :mod:`spreg.output`), so a summary is
the same as spreg's for the same model; the parity tests check this. The
statistics the report computes from a fitted model (standard errors, t and z
statistics, R-squared, F test, log likelihood, information criteria, pseudo
R-squared) are here too, with spreg's formulas, so no spreg code runs.

Differences from spreg: the stray ``print`` of the class name in spreg's
``out_part_top`` is left out.

Portions follow spreg (BSD-3-Clause):
Copyright (c) 2007-, PySAL Developers. All rights reserved.
"""

from __future__ import annotations

import textwrap
import warnings
from math import pi

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "akaike",
    "ar2",
    "f_stat",
    "log_likelihood",
    "nonspat_top",
    "nslx_out",
    "output",
    "pr2_aspatial",
    "pr2_spatial",
    "probit_out",
    "r2",
    "schwarz",
    "se_betas",
    "spat_pseudo_r2",
    "summary_dwh",
    "summary_iteration",
    "t_stat",
]

_RULE = "-" * 84 + "\n"
_END = "=" * 32 + " END OF REPORT " + "=" * 37

_REIMPLEMENTED: dict[str, str] = {
    "spreg.output.output": "torchspreg._output.output: the same report text",
    "spreg.output._nonspat_top": "torchspreg._output.nonspat_top",
    "spreg.output._spat_pseudo_r2": "torchspreg._output.spat_pseudo_r2",
    "spreg.output._summary_dwh": "torchspreg._output.summary_dwh",
    "spreg.output._summary_iteration": "torchspreg._output.summary_iteration",
    "spreg.output._probit_out": "torchspreg._output.probit_out",
    "spreg.output._nslx_out": "torchspreg._output.nslx_out",
    "spreg.diagnostics.akaike, schwarz (facades)": (
        "torchspreg._output.akaike, schwarz: spreg's formulas on the fitted model"
    ),
    "spreg.diagnostics_tsls.pr2_aspatial, pr2_spatial": (
        "torchspreg._output.pr2_aspatial, pr2_spatial"
    ),
}


# ------------------------------------------------------- statistics on reg
def se_betas(reg) -> np.ndarray:
    """Standard errors, ``sqrt(diag(reg.vm))``."""
    return np.sqrt(reg.vm.diagonal())


def t_stat(reg, z_stat=False) -> list[tuple]:
    """``(t, p)`` for the first ``len(reg.vm)`` coefficients.

    Student t with ``n - k`` degrees of freedom, or the normal with ``z_stat``.
    """
    vm = reg.vm
    t = reg.betas[list(range(len(vm)))].reshape(len(vm)) / np.sqrt(vm.diagonal())
    if z_stat:
        return [(v, stats.norm.sf(abs(v)) * 2) for v in t]
    return [(v, stats.t.sf(abs(v), reg.n - reg.k) * 2) for v in t]


def r2(reg):
    """R-squared, ``1 - u'u / sum((y - mean_y)^2)``."""
    ss_tot = ((reg.y - reg.mean_y) ** 2).sum(0)
    return (1 - reg.utu / ss_tot)[0]


def ar2(reg):
    """Adjusted R-squared."""
    return 1 - (1 - r2(reg)) * (reg.n - 1) / (reg.n - reg.k)


def f_stat(reg) -> tuple:
    """F test that all coefficients but the constant are zero: ``(F, p)``."""
    k, n, utu = reg.k, reg.n, reg.utu
    r = k - 1
    U = np.sum((reg.predy - reg.mean_y) ** 2)
    F = (U / r) / (utu / (n - k))
    return F, stats.f.sf(F, r, n - k)


def log_likelihood(reg):
    """Gaussian log likelihood of a linear model at ``sigma^2 = u'u / n``."""
    n, utu = reg.n, reg.utu
    return -0.5 * (n * np.log(2 * pi) + n * np.log(utu / n) + utu / (utu / n))


def akaike(reg):
    """Akaike criterion: from ``reg.logll`` if set, else from ``u'u``."""
    try:
        return 2.0 * reg.k - 2.0 * reg.logll
    except AttributeError:
        return 2 * reg.k + reg.n * (np.log((2 * np.pi * reg.utu) / reg.n) + 1)


def schwarz(reg):
    """Schwarz criterion: from ``reg.logll`` if set, else from ``u'u``."""
    n, k = reg.n, reg.k
    try:
        return k * np.log(n) - 2.0 * reg.logll
    except AttributeError:
        return k * np.log(n) + n * (np.log((2 * np.pi * reg.utu) / n) + 1)


def pr2_aspatial(reg) -> float:
    """Squared correlation of ``y`` and ``predy``."""
    return float(stats.pearsonr(reg.y.flatten(), reg.predy.flatten())[0] ** 2)


def pr2_spatial(reg) -> float:
    """Squared correlation of ``y`` and ``predy_e`` (reduced-form prediction)."""
    return float(stats.pearsonr(reg.y.flatten(), reg.predy_e.flatten())[0] ** 2)


# ------------------------------------------------------------------ report
def _summary_state(reg) -> dict:
    # spreg keeps this dict in an attribute literally named "__summary"
    return getattr(reg, "__summary")


def output(reg, vm, other_end=False, robust=False, latex=False) -> None:
    """Build ``reg.summary`` and fill ``reg.output`` (spreg's ``output``).

    Sets ``std_err``, ``t_stat`` or ``z_stat`` (and ``r2``/``ar2`` or ``pr2``)
    on each equation, as spreg; afterwards ``reg.output`` holds the
    coefficient table, sorted by equation and regime.
    """
    text = _start(reg)
    eq = None
    for eq in reg.output["equation"].unique():
        try:
            setattr(reg.multi[eq], "__summary", {})
            text, reg.multi[eq] = _top(text, reg, eq)
        except Exception:
            eq = None
            text, reg = _top(text, reg, eq)
        text, reg = _middle(text, reg, robust, m=eq, latex=latex)
    text, reg = _end(text, reg, vm, other_end, m=eq)
    reg.summary = text
    reg._var_type = reg.output["var_type"]
    reg.output.sort_values(by=["equation", "regime"], inplace=True)
    reg.output.drop(["var_type", "regime", "equation"], axis=1, inplace=True)


def _start(reg) -> str:
    setattr(reg, "__summary", {})
    n = len(reg.output)
    reg.output = reg.output.assign(
        coefficients=[None] * n, std_err=[None] * n, zt_stat=[None] * n, prob=[None] * n
    )
    return "REGRESSION RESULTS\n------------------\n"


def _top(text, reg, m):
    r = reg if m is None else reg.multi[m]
    name = r.__class__.__name__
    text += "\nSUMMARY OF OUTPUT: " + r.title + "\n" + _RULE
    text += "%-20s:%12s\n" % ("Data set", r.name_ds)
    try:
        text += "%-20s:%12s\n" % ("Weights matrix", r.name_w)
    except Exception:
        pass
    text += "%-20s:%12s                %-22s:%12d\n" % (
        "Dependent Variable",
        r.name_y,
        "Number of Observations",
        r.n,
    )
    if not name.endswith("Probit"):
        text += "%-20s:%12.4f                %-22s:%12d\n" % (
            "Mean dependent var",
            r.mean_y,
            "Number of Variables",
            r.k,
        )
        text += "%-20s:%12.4f                %-22s:%12d\n" % (
            "S.D. dependent var",
            r.std_y,
            "Degrees of Freedom",
            r.n - r.k,
        )
    r.std_err = se_betas(r)
    if "OLS" in name:
        r.t_stat = t_stat(r)
        r.r2 = r2(r)
        r.ar2 = ar2(r)
        text += "%-20s:%12.4f\n%-20s:%12.4f\n" % (
            "R-squared",
            r.r2,
            "Adjusted R-squared",
            r.ar2,
        )
        _summary_state(r)["summary_zt"] = "t"
    else:
        r.z_stat = t_stat(r, z_stat=True)
        if name not in ("NSLX", "PSM", "LagPSM") and not name.endswith("Probit"):
            r.pr2 = pr2_aspatial(r)
            text += "%-20s:%12.4f\n" % ("Pseudo R-squared", r.pr2)
        _summary_state(r)["summary_zt"] = "z"
    try:
        text += r.other_top
    except Exception:
        pass
    return text, r


def _middle(text, reg, robust, m=None, latex=False):
    if m is None:
        r = reg
        m = reg.output["equation"].unique()[0]
    else:
        r = reg.multi[m]
    coefs = pd.DataFrame(r.betas, columns=["coefficients"])
    coefs["std_err"] = pd.DataFrame(r.std_err)
    try:
        zt = pd.DataFrame(r.z_stat, columns=["zt_stat", "prob"])
    except AttributeError:
        zt = pd.DataFrame(r.t_stat, columns=["zt_stat", "prob"])
    coefs = pd.concat([coefs, zt], axis=1)
    coefs.index = reg.output[reg.output["equation"] == m].index
    reg.output.update(coefs)
    text += "\n"
    if robust:
        if robust == "white":
            text += "White Standard Errors\n"
        elif robust == "hac":
            text += "HAC Standard Errors; Kernel Weights: " + r.name_gwk + "\n"
        elif robust == "ogmm":
            text += (
                "Optimal GMM used to estimate the coefficients and the "
                "variance-covariance matrix\n"
            )
    text += _RULE
    zt_name = _summary_state(r)["summary_zt"]
    m_output = reg.output[reg.output["equation"] == m]
    rows = m_output.iloc[np.lexsort((m_output.index, m_output["regime"]))]
    if latex:
        df = rows.loc[:, ["var_names", "coefficients", "std_err", "zt_stat", "prob"]]
        df = df.set_axis(
            ["Variable", "Coefficient", "Std.Error", zt_name + "-Statistic", "Prob."],
            axis="columns",
        )
        cols = df.columns.difference(["Variable"])
        df[cols] = df[cols].astype(float).map(lambda x: "%12.5f" % x)
        df["Variable"] = df["Variable"].str.replace("_", r"\_").str.replace("%", r"\%")
        text += df.style.hide(axis="index").to_latex(hrules=True)
        text += _RULE
    else:
        text += (
            "            Variable     Coefficient       Std.Error     "
            "%1s-Statistic     Probability\n" % zt_name
        )
        text += _RULE
        for row in rows.itertuples():
            try:
                text += "%20s    %12.5f    %12.5f    %12.5f    %12.5f\n" % (
                    row.var_names,
                    row.coefficients,
                    row.std_err,
                    row.zt_stat,
                    row.prob,
                )
            except TypeError:  # no inference on this coefficient (lambda)
                text += "%20s    %12.5f    \n" % (row.var_names, row.coefficients)
        text += _RULE
    try:
        text += _instruments(r.name_q, r.name_yend)
    except Exception:
        pass
    try:
        text += "Regimes variable: %s\n" % r.name_regimes
        text += _summary_chow(r)
    except Exception:
        pass
    try:
        if r.warning:
            text += r.warning
    except Exception:
        pass
    try:
        text += r.other_mid
    except Exception:
        pass
    return text, reg


def _wrap(s: str) -> str:
    return textwrap.TextWrapper(width=76, subsequent_indent="             ").fill(s)


def _instruments(name_q, name_yend) -> str:
    # spreg appends ", " after every name and then drops the last two
    # characters, which also trims "Instruments: " when there are none
    insts = _wrap(("Instruments: " + "".join(n + ", " for n in sorted(name_q)))[:-2])
    inst2 = _wrap(
        ("Instrumented: " + "".join(n + ", " for n in sorted(name_yend)))[:-2]
    )
    return inst2 + "\n" + insts + "\n"


def _end(text, reg, vm, other_end, m=None):
    if m is not None:
        text += _RULE
        try:
            text += reg.warning
        except Exception:
            pass
        text += "\nGLOBAL DIAGNOSTICS\n"
        try:
            text += _summary_chow(reg)
        except Exception:
            pass
    if other_end:
        text += other_end
    if vm:
        text += _summary_vm(reg)
    text += _END
    return text, reg


def _summary_chow(reg) -> str:
    out = "\nREGIMES DIAGNOSTICS\n"
    try:
        tot_ssr = reg.score
    except AttributeError:
        tot_ssr = np.dot(reg.u.T, reg.u)
    try:
        n_clust = reg.nr
    except AttributeError:
        n_clust = len(set(reg.clusters))
    # spreg formats the (1, 1) array u'u with "%f": numpy < 2.5 warns and
    # prints it, numpy >= 2.5 raises and the caller drops the Chow block
    # (#133). Same outcome here, without passing the warning on to users.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Conversion of an array with ndim > 0", DeprecationWarning
        )
        out += "%-20s:%14.2f\n%-20s:%14d\n" % (
            "Overall SSR",
            tot_ssr,
            "Number of clusters",
            n_clust,
        )
    out += "\n- CHOW TEST -"
    name_x_r = reg.name_x_r
    joint, regi = reg.chow.joint, reg.chow.regi
    out += "\n                 VARIABLE        DF        VALUE           PROB\n"
    if reg.cols2regi == "all" or set(reg.cols2regi) == {True}:
        names = name_x_r[1:]
    else:
        names = [name_x_r[1:][i] for i in np.where(reg.cols2regi)[0]]
    if reg.constant_regi == "many":
        names = ["CONSTANT", *names]
    vt = reg.output.var_type
    if "lambda" in vt.values and vt.value_counts()["lambda"] > 1:
        names += ["lambda"]
    tab = pd.DataFrame()
    tab["var_names"] = names
    tab["df"] = reg.nr - 1
    tab = pd.concat([tab, pd.DataFrame(regi, columns=["value", "prob"])], axis=1)
    glob = {
        "var_names": "Global test",
        "df": reg.kr * (reg.nr - 1),
        "value": joint[0],
        "prob": joint[1],
    }
    tab = pd.concat([tab, pd.DataFrame([glob])], ignore_index=True)
    reg.output_chow = tab
    for row in tab.itertuples():
        out += "%20s             %2d   %12.3f        %9.4f\n" % (
            row.var_names,
            row.df,
            row.value,
            row.prob,
        )
    return out


def _summary_vm(reg) -> str:
    out = "\nCOEFFICIENTS VARIANCE MATRIX\n----------------------------\n"
    try:
        names = reg.name_z
    except AttributeError:
        names = reg.name_x
    out += "".join("%12s" % name for name in names) + "\n"
    for i in range(reg.vm.shape[0]):
        out += "".join("%12.6f" % reg.vm[i][j] for j in range(reg.vm.shape[1]))
        out += "\n"
    return out


# --------------------------------------------------------- report sections
def nonspat_top(reg, ml=False) -> str:
    """Fit block under the header (spreg's ``_nonspat_top``).

    Least squares (``ml=False``) sets ``sig2ML``, ``f_stat``, ``logll``,
    ``aic`` and ``schwarz`` first; ML uses the ones already set.
    """
    if not ml:
        reg.sig2ML = reg.sig2n
        reg.f_stat = f_stat(reg)
        reg.logll = log_likelihood(reg)
        reg.aic = akaike(reg)
        reg.schwarz = schwarz(reg)
        out = "%-20s:%12.6g                %-22s:%12.4f\n" % (
            "Sum squared residual",
            reg.utu,
            "F-statistic",
            reg.f_stat[0],
        )
        out += "%-20s:%12.3f                %-22s:%12.4g\n" % (
            "Sigma-square",
            reg.sig2.item(),
            "Prob(F-statistic)",
            reg.f_stat[1],
        )
        out += "%-20s:%12.3f                %-22s:%12.3f\n" % (
            "S.E. of regression",
            np.sqrt(reg.sig2).item(),
            "Log likelihood",
            reg.logll.item(),
        )
        out += "%-20s:%12.3f                %-22s:%12.3f\n" % (
            "Sigma-square ML",
            reg.sig2ML.item(),
            "Akaike info criterion",
            reg.aic.item(),
        )
        out += "%-20s:%12.4f                %-22s:%12.3f\n" % (
            "S.E of regression ML",
            np.sqrt(reg.sig2ML).item(),
            "Schwarz criterion",
            reg.schwarz.item(),
        )
        return out
    out = "%-20s:%12.4f\n" % ("Log likelihood", reg.logll.item())
    out += "%-20s:%12.4f                %-22s:%12.3f\n" % (
        "Sigma-square ML",
        reg.sig2.item(),
        "Akaike info criterion",
        reg.aic.item(),
    )
    out += "%-20s:%12.4f                %-22s:%12.3f\n" % (
        "S.E of regression",
        np.sqrt(reg.sig2).item(),
        "Schwarz criterion",
        reg.schwarz.item(),
    )
    return out


def spat_pseudo_r2(reg) -> str:
    """Spatial pseudo R-squared line; sets ``reg.pr2_e`` when ``|rho| < 1``."""
    if np.abs(reg.rho) < 1:
        reg.pr2_e = pr2_spatial(reg)
        return "%-20s:  %5.4f\n" % ("Spatial Pseudo R-squared", reg.pr2_e)
    return (
        "Spatial Pseudo R-squared: omitted due to rho outside the boundary (-1, 1).\n"
    )


def summary_dwh(reg) -> str:
    """Durbin-Wu-Hausman block."""
    out = "\nREGRESSION DIAGNOSTICS\n"
    out += "TEST                              DF         VALUE           PROB\n"
    out += "%-27s      %2d   %12.3f        %9.4f\n" % (
        "Durbin-Wu-Hausman test",
        reg.yend.shape[1],
        reg.dwh[0],
        reg.dwh[1],
    )
    return out


def summary_iteration(reg) -> str:
    """Iterations line, with ``Step1c computed`` and ``A1 type`` when set."""
    try:
        niter = reg.niter
    except AttributeError:
        niter = reg.iteration
    txt = "%-20s:%12s\n" % ("N. of iterations", niter)
    try:
        step1c = "Yes" if reg.step1c else "No"
        txt = txt[:-1] + "                %-22s:%12s\n" % ("Step1c computed", step1c)
    except AttributeError:
        pass
    try:
        txt = txt[:-1] + "                %-22s:%12s" % ("A1 type: ", reg.A1)
    except AttributeError:
        pass
    return txt


def nslx_out(reg, section) -> str:
    """NSLX header lines (``section="top"``) or transform lines (``"mid"``)."""
    out = ""
    if section == "top":
        out = "%-20s:%12.3f                %-22s:%12.6g\n" % (
            "Sigma-square",
            reg.sign,
            "Sum squared residual",
            reg.utu,
        )
        out += "%-20s:%12.3f                %-22s:%12.3f\n" % (
            "S.E. of regression",
            np.sqrt(reg.sig2).item(),
            "Log likelihood",
            reg.ll.item(),
        )
        out += "%-20s:%12.3f                %-22s:%12.3f\n" % (
            "Schwarz criterion",
            reg.schwarz.item(),
            "Akaike info criterion",
            reg.aic.item(),
        )
        if len("".join(reg.name_coords)) <= 12:
            out += "%-20s:%12s                %-22s:%12s\n" % (
                "Coordinates",
                reg.name_coords,
                "Distance metric",
                reg.distance_metric,
            )
        else:
            width = 27
            coords = reg.name_coords
            if isinstance(coords, list):
                coords = ", ".join(coords) if len(coords) > 1 else coords[0]
            if len(coords) > width:
                coords = coords[: width - 4] + "..."
            gap = (width - len(coords)) * " "
            out += "%-20s: %12s%s%-22s:%12s\n" % (
                "Coordinates",
                coords,
                gap,
                "Distance metric",
                reg.distance_metric,
            )
    if section == "mid":
        if len(reg.transform) == 1:
            out += "Transformation: " + reg.transform[0] + "\n"
            out += "KNN: " + str(reg.knn[0]) + "\n"
            out += "Distance upper bound: " + str(reg.d_upper_bound[0]) + "\n"
        else:
            params = [reg.transform, reg.knn, reg.d_upper_bound]
            labels = ["Transformation: ", "KNN: ", "Distance upper bound: "]
            for label, p in zip(labels, params, strict=True):
                out += label + _wrap(", ".join(map(str, p))) + "\n"
    return out


def probit_out(reg, spat_diag=False, sptests_only=False, predflag=False):
    """Probit sections: ``(top, mid, end)``, or only the spatial tests text."""
    end = ""
    if not sptests_only:
        top = (
            "%-20s:%12.2f                %-22s:%12d\n"
            "%-20s:%12.2f                %-22s:%12d\n"
        ) % (
            "True positive rate",
            reg.fit["TPR"],
            "Number of Variables",
            reg.k,
            "True negative rate",
            reg.fit["TNR"],
            "Degrees of Freedom",
            reg.n - reg.k,
        )
        if reg.__class__.__name__ == "Probit":
            top += (
                "%-20s:%12.2f                %-22s:%12.4f\n"
                "%-20s:%12.2f                %-22s:%12.4f\n"
                "%-20s:%12.2f                %-22s:%12.4f\n"
            ) % (
                "Balanced accuracy",
                reg.fit["BA"],
                "Log-Likelihood",
                reg.logl,
                "% correctly pred.",
                reg.fit["PREDPC"],
                "LR test",
                reg.LR[0],
                "McFadden's rho",
                reg.mcfadrho,
                "LR test (p-value)",
                reg.LR[1],
            )
            mid = "\nMARGINAL EFFECTS\n"
            if reg.scalem == "phimean":
                mid += "Method: Mean of individual marginal effects\n"
            elif reg.scalem == "xmean":
                mid += "Method: Marginal effects at variables mean\n"
            mid += _RULE
            mid += (
                "            Variable      Slope            Std.Error     "
                "z-Statistic     Probability\n"
            )
            mid += _RULE
            for i in range(len(reg.slopes)):
                mid += "%20s    %12.5f    %12.5f    %12.5f    %12.5f\n" % (
                    reg.name_x[i + 1],
                    reg.slopes[i][0],
                    reg.slopes_std_err[i][0],
                    reg.slopes_z_stat[i][0],
                    reg.slopes_z_stat[i][1],
                )
            mid += _RULE
        else:
            top += "%-20s:%12.2f\n%-20s:%12.2f\n" % (
                "Balanced accuracy",
                reg.fit["BA"],
                "% correctly pred.",
                reg.fit["PREDPC"],
            )
            mid = ""
        if predflag:
            p = reg.predtable
            end += "\nCONFUSION MATRIX\n"
            pos = [p["actpos"], p["predpos"], p["truepos"], p["falseneg"]]
            neg = [p["actneg"], p["predneg"], p["trueneg"], p["falsepos"]]
            rows = ["Observed", "Predicted", "Correctly Predicted", "Wrongly Predicted"]
            end += f"{'':<26}{'Positive (1)':<18}{'Negative (0)':<15}\n"
            for row, a, b in zip(rows, pos, neg, strict=True):
                end += f"{row:<30}{a:<15}{b:<15}\n"
            end += "\n" + _RULE
    if spat_diag or sptests_only:
        end += "\nDIAGNOSTICS FOR SPATIAL DEPENDENCE\n"
        end += "TEST                          DF             VALUE           PROB\n"
        for label, res, tail in (
            ("Kelejian-Prucha (error)", reg.KP_error, "\n"),
            ("Pinkse (error)", reg.Pinkse_error, "\n"),
            ("Pinkse-Slade (error)", reg.PS_error, "\n\n"),
        ):
            end += "%-23s      %2d       %12.3f        %9.4f" % (
                label,
                1,
                res[0],
                res[1],
            )
            end += tail
        if sptests_only:
            return end
    return top, mid, end
