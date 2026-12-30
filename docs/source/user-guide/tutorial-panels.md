---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
tutorial:
  order: 20
  summary: Pooled, fixed or random effects? County homicide over four decades, 1960-90
---

# Tutorial: spatial panels, county homicide 1960-90

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

Do county conditions explain homicide within a county over time, or only the
differences between counties? And which spatial panel model fits? This
tutorial answers both with four decades of county homicide rates:

| Step | Class |
|---|---|
| Pooled {term}`OLS`, tests for unit effects and {term}`spatial error <spatial error model>` | {class}`~torchspreg.PooledOLS`, {func}`~torchspreg.BSK_tests` |
| {term}`Fixed effects`, {term}`spatial lag <spatial lag model>` and error | {class}`~torchspreg.ML_LagFE`, {class}`~torchspreg.ML_ErrorFE` |
| {term}`Random effects`, spatial lag and error | {class}`~torchspreg.ML_LagRE`, {class}`~torchspreg.ML_ErrorRE` |
| Pooled spatial error | {class}`~torchspreg.ML_ErrorPooled` |
| {term}`GM <GMM>` alternatives to {term}`ML <maximum likelihood>` | {class}`~torchspreg.GM_ErrorPooled`, {class}`~torchspreg.GM_ErrorRE` |
| Fixed or random effects | {func}`~torchspreg.panel_Hausman` |

Every fit is checked against spreg at the end. The pooled spatial lag model,
{class}`~torchspreg.ML_LagPooled`, is not in spreg; see {doc}`panels`.

## Data

NCOVR's `NAT.shp` {cite:p}`baller2001` holds the 3,085 counties of the
contiguous US, with each variable measured in four decades (suffixes `60`,
`70`, `80`, `90`). `libpysal.examples.load_example` downloads it on first use:

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import contextlib
import io
import json
import time
import warnings
from pathlib import Path

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import spreg
from libpysal.graph import Graph

import figstyle
import torchspreg
from torchspreg import PanelOperator

figstyle.use()

decades = ["60", "70", "80", "90"]
names = ["HR", "RD", "PS", "UE", "DV", "MA"]
libpysal.examples.load_example("NCOVR")  # downloads once
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
steps = {"read NAT.shp": len(nat)}
nat = nat.dropna(subset=[f"{v}{d}" for v in names for d in decades])
nat = nat.reset_index(drop=True)
steps["drop missing values"] = len(nat)
figstyle.counts(pd.Series(steps, name="counties").to_frame())
```

No value is missing and nothing is transformed. Rows keep the file's order in
every decade, and every model and the spreg reference share it.

| Variable | Meaning | Unit |
|---|---|---|
| `HR` | homicides per 100,000 people, three-year average centred on the census year | rate |
| `RD` | resource deprivation: principal component of % black, log median family income, Gini of family income, % female-headed families, % families in poverty {cite:p}`land1990` | index, standardized within each decade |
| `PS` | population structure: principal component of log population and log population density {cite:p}`land1990` | index, standardized within each decade |
| `UE` | unemployment rate | % |
| `DV` | males aged 14 and over (15 and over in 1980-90) who are divorced | % |
| `MA` | median age | years |

The panel classes take the data **wide**: `y` has one column per decade, and
`x` groups the $T$ columns of each variable. Internally they stack it
**long**, decade by decade (time-major): rows `0:N` are 1960. Names lose their
digits (`HR60` becomes `HR`):

```{code-cell} ipython3
y = nat[[f"HR{d}" for d in decades]]
x = nat[[f"{v}{d}" for v in names[1:] for d in decades]]
N, T = y.shape
print(f"N = {N:,} counties, T = {T} decades, NT = {N * T:,} observations")
print("x columns:", ", ".join(x.columns[:6]), "...")
```

The same data long, with the decade means:

```{code-cell} ipython3
long = pd.DataFrame({v: nat[[f"{v}{d}" for d in decades]].to_numpy().T.ravel()
                     for v in names})                    # time-major
long["decade"] = np.repeat([1960, 1970, 1980, 1990], N)
means = long.groupby("decade")[names].mean()
means = means.where(means.abs() >= 0.005, 0.0)  # RD, PS: 1e-17 noise shows as 0.00
means["HR = 0"] = long.HR.eq(0).groupby(long.decade).sum()
figstyle.counts(figstyle.fixed(means, *names, decimals=2))
```

- Homicide rose from 1960 to 1980 and fell by 1990; divorce and median age
  rose throughout. Every model below has decade effects
  (`time_effects=True`), so these national changes do not count as effects of
  the regressors.
- `RD` and `PS` have mean 0 in every decade: a change in them is a change in
  the county's position relative to other counties that decade.
- Counties with no homicide in a decade keep their zero rate.

Fixed effects use only the variation within counties over time. Its share of
each variable's variance, after removing the decade means:

```{code-cell} ipython3
county = np.tile(np.arange(N), T)
dev = long[names] - long.groupby("decade")[names].transform("mean")
within = dev - dev.groupby(county).transform("mean")
figstyle.fixed((within.var() / dev.var()).rename("within-county share").to_frame(),
               decimals=2)
```

Population structure barely moves within a county (1% of its variance), so
fixed effects estimate its coefficient from little information.

## Weights

{term}`Queen contiguity` on all 3,085 counties, {term}`row-standardized` (zero diagonal):

```{code-cell} ipython3
w = Graph.build_contiguity(nat, rook=False).transform("r")
pd.Series({
    "counties": f"{w.n:,}",
    "nonzero weights": f"{w.nonzero:,}",
    "neighbours, mean": f"{w.cardinalities.mean():.2f}",
    "islands": len(w.isolates),
    "connected components": w.n_components,
}, name="value", dtype=object).to_frame()
```

No county is an {term}`island <isolate>`, so no island policy is needed. The neighbour counts:

```{code-cell} ipython3
figstyle.counts(w.cardinalities.value_counts().sort_index().rename_axis(
    "neighbours").rename("counties").to_frame())
```

The same $N \times N$ weights apply in every decade. The panel weights are
$I_T \otimes W$; {class}`~torchspreg.PanelOperator` applies them to the
$(N, T)$ blocks without forming the {term}`Kronecker product`:

```{code-cell} ipython3
P = PanelOperator(w, T)
print(f"I_T kron W: {P.n:,} x {P.n:,}, applied as T = {P.T} products with W")
```

## Pooled OLS and the Baltagi-Song-Koh tests

Pooled OLS ignores the panel: all counties share one intercept (plus decade
effects). A small helper fits each model with the shared settings and records
its time:

```{code-cell} ipython3
kw = dict(time_effects=True, name_ds="NCOVR 1960-90", name_w="queen")
seconds = {}


def fit(label, cls, **extra):
    t0 = time.perf_counter()
    m = cls(y, x, w, **kw, **extra)
    seconds[label] = time.perf_counter() - t0
    return m


pooled = fit("PooledOLS", torchspreg.PooledOLS)
print(pooled.summary)
```

`time_2` to `time_4` are the decade effects (1970-90 against 1960).

The Baltagi-Song-Koh tests {cite:p}`baltagi2003` ask whether the pooled
residuals hide county effects (random effects), spatial error correlation, or
both. The conditional tests allow for the other effect:

```{code-cell} ipython3
t0 = time.perf_counter()
bsk = torchspreg.BSK_tests(pooled, w)  # refits RE and the pooled SEM as needed
seconds["BSK_tests"] = time.perf_counter() - t0
figstyle.fixed(figstyle.with_p(bsk.set_index("Test").rename_axis(None), "p-value"),
               "Statistic", decimals=2)
```

LM1, LM2 and the two conditional tests are standard normal with one-sided
p-values (the `df` column is spreg's layout); LMJ's p-value is a mixture of
$\chi^2_1$ and $\chi^2_2$.

All five reject ($p < 10^{-50}$): the panel has county effects and spatial
error correlation, and each remains given the other. Pooled OLS is
misspecified.

## Spatial panel models

Fixed effects (FE) give each county its own intercept and use only changes
within counties. Random effects (RE) treat the county intercepts as draws
uncorrelated with the regressors and use both kinds of variation
{cite:p}`elhorst2003,elhorst2014`. Both come with a spatial lag
($\rho W y$) or a spatial error ($\lambda W u$):

```{code-cell} ipython3
models = {
    "pooled OLS": pooled,
    "pooled error": fit("ML_ErrorPooled", torchspreg.ML_ErrorPooled),
    "pooled error GM": fit("GM_ErrorPooled", torchspreg.GM_ErrorPooled),
    "FE lag": fit("ML_LagFE", torchspreg.ML_LagFE),
    "FE error": fit("ML_ErrorFE", torchspreg.ML_ErrorFE),
    "RE lag": fit("ML_LagRE", torchspreg.ML_LagRE),
    "RE error": fit("ML_ErrorRE", torchspreg.ML_ErrorRE),
    "RE error GM": fit("GM_ErrorRE", torchspreg.GM_ErrorRE),
}
print(models["FE error"].summary)
```

The GM models {cite:p}`arraiz2010,kapoor2007` estimate $\lambda$ from moment
conditions instead of the likelihood, so they have no log-likelihood.

## Pooled vs fixed vs random effects

Coefficients ({term}`standard errors <standard error>`) of the five regressors and the spatial
parameter; decade effects are left out:

```{code-cell} ipython3
def column(m):
    b = pd.Series(np.ravel(m.betas), index=m.name_x)
    se = pd.Series(np.ravel(m.std_err), index=m.name_x[:len(np.ravel(m.std_err))])
    rows = {v: f"{b[v]:.3f} ({se[v]:.3f})" for v in names[1:]}
    for label, key in [("rho", "W_HR"), ("lambda", "lambda")]:
        if key in b:
            rows[label] = f"{b[key]:.3f}" + (f" ({se[key]:.3f})" if key in se else "")
    rows["log L"] = f"{float(np.ravel(m.logll)[0]):,.1f}" if hasattr(m, "logll") else ""
    return pd.Series(rows)


order = [*names[1:], "rho", "lambda", "log L"]
pd.DataFrame({k: column(m) for k, m in models.items()}).reindex(order).fillna("").T
```

log L compares only models fitted to the same data: the FE models' is
computed on county-demeaned data.

In the lag models $\beta$ is not the effect of a regressor (the feedback
through $\rho W y$ adds to it), so compare the error models. The fixed-effects
estimates relative to the random-effects ones:

```{code-cell} ipython3
def est(m, what):
    v = np.ravel(getattr(m, what))
    return pd.Series(v, index=m.name_x[:len(v)])[names[1:]]


fe, re = models["FE error"], models["RE error"]
figstyle.fixed(pd.DataFrame({f"{label}, FE / RE": est(fe, what) / est(re, what)
                             for what, label in (("betas", "coefficients"),
                                                 ("std_err", "std. errors"))}).T,
               decimals=2)
```

The error models' coefficients with 95% intervals: pooled and RE nearly
coincide, while FE's sit apart, closer to zero or, for population structure,
reversed and far less precise:

```{code-cell} ipython3
labels = {"RD": "Resource deprivation", "PS": "Population structure",
          "UE": "Unemployment (%)", "DV": "Divorced males (%)",
          "MA": "Median age (years)"}
figstyle.coefficients(
    {k: (est(models[k], "betas"), est(models[k], "std_err"))
     for k in ("pooled error", "RE error", "FE error")},
    names=[labels[v] for v in names[1:]], title="Spatial error models");
```

- **Within vs between.** Pooled-error and RE-error estimates are close; FE
  estimates differ. Resource deprivation's and divorce's are about a third of
  RE's, unemployment's and median age's about half. Population structure's changes
  sign, with a standard error 5.5 times RE's (1% of its variance is within
  counties). Most of the pooled association comes from stable differences
  between counties.
- **Spatial dependence shrinks with fixed effects**: $\lambda$ falls from
  0.380 (pooled) to 0.165. RE's (0.364) barely moves: RE assumes its county
  effects are spatially uncorrelated, so their clustering stays in
  $\lambda$. Much of the spatial correlation of the pooled residuals is
  persistent county effects that cluster in space.
- **GM and ML give similar coefficients.** GM's $\lambda$ is higher in the
  pooled model and slightly lower in the RE model.

The spatial Hausman test {cite:p}`hausman1978,elhorst2014` asks whether the
county effects are uncorrelated with the regressors, as RE assumes:

```{code-cell} ipython3
from scipy import stats

haus, rows = {}, {}
for kind in ("lag", "error"):
    fe_m, re_m = models[f"FE {kind}"], models[f"RE {kind}"]
    haus[kind] = torchspreg.panel_Hausman(fe_m, re_m)
    # the coefficients panel_Hausman compares (spreg's layout)
    b_fe, b_re = np.ravel(fe_m.betas), np.ravel(re_m.betas)
    d = b_fe - b_re[1:-1] if kind == "lag" else b_fe[:-1] - b_re[1:-2]
    V = np.asarray(fe_m.varb) - np.asarray(re_m.varb)[1:, 1:]   # V_FE - V_RE
    rows[f"{kind}, all"] = (*haus[kind], len(d), np.linalg.eigvalsh(V).min())
    d5, V5 = d[:5], V[:5, :5]                                    # the regressors
    H5 = float(d5 @ np.linalg.solve(V5, d5))
    rows[f"{kind}, 5 regressors"] = (H5, stats.chi2.sf(H5, 5), 5,
                                     np.linalg.eigvalsh(V5).min())
hausman = pd.DataFrame(rows, index=["H", "p-value", "df",
                                    "min. eigenvalue of V_FE - V_RE"]).T
hausman = figstyle.fixed(hausman.astype({"df": int}), "H", decimals=1)
figstyle.fixed(figstyle.with_p(hausman, "p-value"), "min. eigenvalue of V_FE - V_RE")
```

- `all`: what `panel_Hausman` compares, as spreg: the regressors, decade
  effects and $\rho$ (lag), or the same without $\lambda$ (error).
- With all of them, $V_{FE} - V_{RE}$ has a negative eigenvalue, so $H$ is
  not a valid $\chi^2$ statistic. On the five regressors it is positive
  definite, and $H$ still rejects.

RE is inconsistent, so fixed effects it is. Between the two FE models, which
have the same number of parameters:

```{code-cell} ipython3
figstyle.fixed(pd.DataFrame({k: {"log L": float(np.ravel(models[k].logll)[0]),
                                  "AIC": float(np.ravel(models[k].aic)[0])}
                              for k in ("FE lag", "FE error")}).T, decimals=1)
```

The error model has the higher log-likelihood.

## Time

The fits of this build, in seconds:

```{code-cell} ipython3
print(f"torchspreg, all models and the BSK tests: {sum(seconds.values()):.1f} s")
figstyle.fixed(pd.Series(seconds, name="seconds").rename_axis("fit").to_frame(),
               decimals=2)
```

spreg fits the same models too, but three of its steps take far longer.
`benchmarks/panel_ncovr.py` times both packages on one machine and records
spreg's estimates; the median of its timed fits:

```{code-cell} ipython3
rec = json.loads((Path(torchspreg.__file__).parents[1] / "benchmarks" / "results"
                  / "panel-ncovr-apple-m2.json").read_text())
env = rec["environment"]
print(f"{env['cpu']}, spreg {env['packages']['spreg']}, {rec['design']['timing']}")
timing = pd.DataFrame({r["model"]: {"torchspreg (s)": r["torchspreg"]["stats"]["median"],
                                    "spreg (s)": r["spreg"]["stats"]["median"]}
                       for r in rec["results"]}).T
timing["spreg / torchspreg"] = timing["spreg (s)"] / timing["torchspreg (s)"]
figstyle.fixed(figstyle.fixed(timing, "torchspreg (s)", "spreg (s)", decimals=2),
               "spreg / torchspreg", decimals=1)
```

Where spreg is slow:

| spreg step | what it does | torchspreg |
|---|---|---|
| `ML_ErrorPooled` | sparse LU of the $NT \times NT$ matrix $I - \lambda (I_T \otimes W)$ at every trial $\lambda$ | $T \log\lvert I_N - \lambda W\rvert$ from one $N \times N$ LU per trial |
| `ML_ErrorRE` | dense $N \times N$ $W$, inverse of $B'B$ and Cholesky factors | sparse LU of $M = I_N + T\phi BB'$ ($B = I_N - \lambda W$, $\phi = \sigma^2_\mu / \sigma^2_\varepsilon$, the county-effect to idiosyncratic variance ratio) |
| `BSK_tests` | refits `ML_ErrorPooled` for the conditional RE test | the same refit, as above |

## Agreement with spreg

spreg fits the same specifications with the weights from `Graph.to_W()`,
whose transform is set to `"r"` as the `Graph` says. spreg 1.9.2 prints class
names while building its summaries; the cell discards them. The cell refits
the models spreg fits in a few seconds; for the slow three it takes spreg's
estimates recorded by `benchmarks/panel_ncovr.py`:

| defect in spreg 1.9.2 | here |
|---|---|
| models with z-statistics print their class name: a leftover `print` in `spreg.output.out_part_top` ([#117](https://github.com/jameshorine/torchspreg/issues/117)) | the torchspreg summary report has no such `print` ([#82](https://github.com/jameshorine/torchspreg/issues/82)) |

```{code-cell} ipython3
wW = w.to_W()
wW.transform = "r"
live = ["PooledOLS", "ML_LagFE", "ML_ErrorFE", "ML_LagRE", "GM_ErrorPooled",
        "GM_ErrorRE"]
t0 = time.perf_counter()
with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
    warnings.simplefilter("ignore")  # spreg's pandas/NumPy warnings
    ref = {c: getattr(spreg, c)(y, x, wW, time_effects=True) for c in live}
    ref_haus = spreg.panel_Hausman(ref["ML_LagFE"], ref["ML_LagRE"])
print(f"spreg, {len(live)} models: {time.perf_counter() - t0:.1f} s")
```

`ML_LagRE`'s standard errors are checked against its `spreg_compat=True` fit
(spreg PR 215, table below); only that of `phi` (`ML_LagRE`'s quasi-demeaning
parameter) moves materially:

```{code-cell} ipython3
compat = torchspreg.ML_LagRE(y, x, w, spreg_compat=True, **kw)
figstyle.fixed(pd.DataFrame({"torchspreg": models["RE lag"].std_err,
                             "spreg_compat=True": compat.std_err,
                             "spreg": ref["ML_LagRE"].std_err},
                            index=compat.name_x).tail(2), decimals=5)
```

```{code-cell} ipython3
ours = {type(m).__name__: m for m in models.values()}
recorded = {r["model"]: r["spreg_estimates"] for r in rec["results"]}
# (rtol, atol) of the parity issues: #33 FE and pooled ML (s.e. at vm's rtol),
# #41 RE ML, #42 GM (s.e. as test_panel_gm); PooledOLS is closed form
issue = {"PooledOLS": "OLS", "ML_LagFE": "#33", "ML_ErrorFE": "#33",
         "ML_ErrorPooled": "#33", "ML_LagRE": "#41", "ML_ErrorRE": "#41",
         "GM_ErrorPooled": "#42", "GM_ErrorRE": "#42"}
TOL = {"OLS": {"betas": (1e-8, 0), "std. errors": (1e-8, 0), "log L": (1e-8, 0)},
       "#33": {"betas": (1e-6, 0), "std. errors": (2e-6, 0), "log L": (1e-9, 0)},
       "#41": {"betas": (1e-6, 1e-8), "std. errors": (1e-5, 1e-10),
               "log L": (1e-8, 0)},
       "#42": {"betas": (1e-6, 0), "std. errors": (1e-5, 1e-10)}}


def check(model, what, a, b, source, tol, names=None):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
    rtol, atol = tol
    diff = np.abs(a - b)
    rel = diff / np.abs(b)
    return {"model": model, "quantity": what, "spreg": source,
            "max abs. diff.": diff.max(), "max rel. diff.": rel.max(),
            "at": "" if names is None else names[int(rel.argmax())],
            "rtol": rtol, "atol": atol,
            "ok": bool(np.all(diff <= atol + rtol * np.abs(b)))}


rows = []
for c, m in ours.items():
    if c in ref:
        b, se = ref[c].betas, ref[c].std_err
        logll = getattr(ref[c], "logll", None)
        source = "refit here"
    else:
        b, se, logll = (recorded[c][k] for k in ("betas", "std_err", "logll"))
        source = "recorded"
    tol = TOL[issue[c]]
    m_se, what = (compat.std_err, "std. errors (compat)") if c == "ML_LagRE" \
        else (m.std_err, "std. errors")
    rows += [check(c, "betas", m.betas, b, source, tol["betas"], m.name_x),
             check(c, what, m_se, se, source, tol["std. errors"], m.name_x)]
    if logll is not None:
        rows.append(check(c, "log L", m.logll, logll, source, tol["log L"]))
stat, ref_stat = bsk["Statistic"].to_numpy(), recorded["BSK_tests"]["statistic"]
rows += [  # BSK: #34 (closed form), LMC RE after two ML fits as test_bsk; Hausman: #41
    check("BSK_tests", "LM1, LM2, LMJ, LMC spatial", stat[:4], ref_stat[:4],
          "recorded", (1e-8, 0)),
    check("BSK_tests", "LMC RE", stat[4], ref_stat[4], "recorded", (1e-5, 0)),
    check("panel_Hausman", "lag H", haus["lag"][0], ref_haus[0], "refit here",
          (1e-6, 0)),
    check("panel_Hausman", "error H", haus["error"][0],
          rec["hausman"]["error"]["spreg"][0], "recorded", (1e-6, 0)),
]
checks = pd.DataFrame(rows)
print(f"all {len(checks)} checks pass: {checks.ok.all()}")
fmt = {"max abs. diff.": "{:.1e}", "max rel. diff.": "{:.1e}", "rtol": "{:.1e}",
       "atol": "{:.1e}"}
checks.assign(**{c: checks[c].map(f.format) for c, f in fmt.items()}).set_index(
    ["model", "quantity"])
```

A check passes when every element meets $|a - b| \le \mathrm{atol} +
\mathrm{rtol}\,|b|$, as in `numpy.testing.assert_allclose`. `ML_LagRE`'s
betas pass only with #41's atol: their largest relative difference, at
`time_3`, exceeds the rtol.

| defect in spreg (fixed by default) | `spreg_compat=True` |
|---|---|
| `ML_LagRE`: asymmetric `phi` entries of the information matrix (spreg PR 215) | keeps spreg's |

Writing this page found one torchspreg defect, fixed in the same change:
`BSK_tests` refitted the pooled spatial error model with an approximate
{term}`log-determinant` for $N$ above 3,000, so here its conditional RE test missed
spreg's by more than the tolerance
([#121](https://github.com/jameshorine/torchspreg/issues/121)).

## Answer

- **Within counties, the links are weaker.** Fixed effects cut resource
  deprivation's and divorce's coefficients to about a third and reverse
  population structure's (from the 1% of its variance within counties); most
  of the pooled association is stable differences between counties.
- **Fixed effects, spatial error.** The {term}`BSK tests` find county effects and
  spatial error correlation; the Hausman test rejects random effects (also on
  the five regressors alone); the FE
  error model has the higher log-likelihood of the two FE models.
- **Much spatial correlation is persistent.** $\lambda$ falls from 0.380
  (pooled) to 0.165 with fixed county effects.
- **Same results as spreg**, in a fraction of spreg's time for the pooled and
  RE error models and the BSK tests.

## Where next

| Topic | Page |
|---|---|
| Panel classes, layouts, and panels on {term}`rasters <raster>` | {doc}`panels` |
| Lag or error model, and {term}`impacts <direct impact>`, on one cross-section | {doc}`tutorial` |
| GMM estimators | {doc}`gmm` |
