---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
tutorial:
  order: 30
  summary: Do the determinants of homicide differ between the US South and the rest of the country?
---

# Tutorial: spatial regimes, South vs rest of the US

Do resource deprivation, population structure, unemployment, divorce and age
relate to homicide in the same way in the South as in the rest of the US?
This tutorial answers that with spatial regimes {cite:p}`anselin1990`:
regressions whose coefficients differ between groups of counties.

| Step | Class |
|---|---|
| OLS by regime, Chow and spatial tests | {class}`~torchspreg.OLS_Regimes` |
| Spatial lag and error by regime, one or two spatial parameters | {class}`~torchspreg.ML_Lag_Regimes`, {class}`~torchspreg.ML_Error_Regimes` |
| Heteroskedasticity-robust error model | {class}`~torchspreg.GM_Error_Het_Regimes` |
| Regimes found by the data | {class}`~torchspreg.Skater_reg`, {class}`~torchspreg.OLS_Endog_Regimes` |

Every result is checked against spreg at the end.

## Data

NCOVR's `NAT.shp` {cite:p}`baller2001` holds the 3,085 counties of the
contiguous US. `libpysal.examples.get_path` downloads it on first use:

```{code-cell} ipython3
import contextlib
import io
import warnings

import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spreg
from libpysal.graph import Graph

import torchspreg

warnings.filterwarnings("ignore", category=FutureWarning)

yname, xnames = "HR90", ["RD90", "PS90", "UE90", "DV90", "MA90"]
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
steps = {"read NAT.shp": len(nat)}
nat = nat.dropna(subset=[yname, *xnames, "SOUTH"]).reset_index(drop=True)
steps["drop missing values"] = len(nat)
pd.Series(steps, name="counties").to_frame()
```

No value is missing and nothing is transformed. Rows stay in the file's
order, which every model and the spreg reference share.

| Variable | Meaning | Unit |
|---|---|---|
| `HR90` | homicides per 100,000 people, three-year average centred on 1990 | rate |
| `RD90` | resource deprivation (principal component of poverty, income, family structure) | standardized index |
| `PS90` | population structure (principal component of population size and density) | standardized index |
| `UE90` | unemployment rate | % |
| `DV90` | males over 14 who are divorced | % |
| `MA90` | median age | years |
| `SOUTH` | 1 for counties in the Census South | indicator |

The regimes are `SOUTH`:

```{code-cell} ipython3
regime = nat["SOUTH"].map({0: "rest", 1: "South"})
print(f"{nat.loc[nat.SOUTH == 1, 'STATE_NAME'].nunique()} states (with DC) "
      "in the South")
nat.groupby(regime)[[yname, *xnames]].mean().assign(
    counties=regime.value_counts()).round(2)
```

Homicide is almost three times higher in the South.

## Weights

Queen contiguity on all 3,085 counties, row-standardized (zero diagonal):

```{code-cell} ipython3
w = Graph.build_contiguity(nat, rook=False).transform("r")
links = w.adjacency.reset_index()
links = links[links.focal != links.neighbor]
south = nat["SOUTH"].to_numpy()
cross = south[links.focal] != south[links.neighbor]
pd.Series({
    "counties": w.n,
    "nonzero weights": w.nonzero,
    "neighbours, mean": round(w.cardinalities.mean(), 2),
    "islands": len(w.isolates),
    "connected components": w.n_components,
    "links across the South border (pairs)": cross.sum() // 2,
    "counties with a neighbour across it": links.focal[cross].nunique(),
}, name="value").to_frame()
```

There are no islands, so no island policy is needed. The neighbour counts:

```{code-cell} ipython3
w.cardinalities.value_counts().sort_index().rename("counties").to_frame().T
```

The border links matter for the separate spatial parameters below: those
fits keep only the links within a regime.

## OLS by regime

`OLS_Regimes` fits every coefficient by regime, with a separate error
variance per regime (spreg's default). The Chow test asks whether a
coefficient is equal in both regimes {cite:p}`chow1960,anselin1990`:

```{code-cell} ipython3
names = dict(name_y=yname, name_x=xnames, name_regimes="SOUTH",
             name_ds="NCOVR 1990", name_w="queen")
y, x, sth = nat[[yname]], nat[xnames], nat["SOUTH"]  # regimes: 0 rest, 1 South
ols = torchspreg.OLS_Regimes(y, x, sth, w=w, spat_diag=True, moran=True,
                             **names)


def by_regime(m, k=6):
    """Coefficients by regime and the Chow test of their equality."""
    b = np.asarray(m.betas).ravel()
    step = len(b) // 2 if len(b) % 2 == 0 else (len(b) - 1) // 2
    chow = np.asarray(m.chow.regi)
    return pd.DataFrame({"rest": b[:k], "South": b[step:step + k],
                         "Chow": chow[:k, 0], "p": chow[:k, 1]},
                        index=["CONSTANT", *xnames])


print(f"joint Chow test: {ols.chow.joint[0]:.1f}, p = {ols.chow.joint[1]:.1e}")
by_regime(ols).round(3)
```

The coefficients differ jointly. One by one, `RD90`, `PS90` and `UE90` differ;
the constant, `DV90` and `MA90` do not (5% level). The three that differ are
larger in absolute value in the South (unemployment's is negative).

The spatial diagnostics of the residuals, on the full $W$:

```{code-cell} ipython3
pd.DataFrame({t: getattr(ols, a)[-2:] for t, a in [
    ("Moran's I (z)", "moran_res"), ("LM lag", "lm_lag"),
    ("robust LM lag", "rlm_lag"), ("LM error", "lm_error"),
    ("robust LM error", "rlm_error")]}, index=["statistic", "p"]).T.round(4)
```

The residuals remain spatially correlated. Robust LM error is significant and
robust LM lag is not: the tests point to a spatial error model. (The z-value
of Moran's I differs from spreg's; see {ref}`regimes-spreg`.)

## Spatial lag and error by regime

Both ML models take one spatial parameter for all counties (pooled, the
default) or one per regime (`regime_lag_sep=True`, `regime_err_sep=True`).
The separate fits use each regime's own weights, without the border links:

```{code-cell} ipython3
fits = {
    "lag, pooled": torchspreg.ML_Lag_Regimes(y, x, sth, w, **names),
    "lag, separate": torchspreg.ML_Lag_Regimes(y, x, sth, w,
                                               regime_lag_sep=True, **names),
    "error, pooled": torchspreg.ML_Error_Regimes(y, x, sth, w, **names),
    "error, separate": torchspreg.ML_Error_Regimes(y, x, sth, w,
                                                   regime_err_sep=True, **names),
}


def spatial(m):
    b = np.asarray(m.betas).ravel()
    if len(b) % 2:  # pooled: one parameter, last
        return b[-1], b[-1], None
    return b[6], b[13], m.chow.regi[6]


rows = {}
for label, m in fits.items():
    rest, south_val, test = spatial(m)
    rows[label] = {"rest": rest, "South": south_val,
                   "Chow (spatial)": None if test is None else test[0],
                   "p (spatial)": None if test is None else test[1],
                   "joint Chow": m.chow.joint[0]}
pd.DataFrame(rows).T.astype(float).round(3)
```

The spatial parameter is about twice as large in the South, in both models,
and the Chow test rejects equal values at the 5% level. Homicide is more
spatially clustered in the South, beyond what the regressors explain.

## Heteroskedasticity

ML assumes a constant error variance within each regime. The
Koenker-Bassett test (Breusch-Pagan, robust to non-normal errors) rejects it
in both:

```{code-cell} ipython3
pd.DataFrame({r: m.koenker_bassett for r, m in ols.multi.items()}).T.rename(
    index={0: "rest", 1: "South"})
```

`GM_Error_Het_Regimes` estimates the error model by GMM with standard errors
robust to heteroskedasticity {cite:p}`arraiz2010`. The Chow p-values across
models:

```{code-cell} ipython3
het = torchspreg.GM_Error_Het_Regimes(y, x, sth, w, **names)
models = {"OLS": ols, **{k: fits[k] for k in fits if k.startswith("error")},
          "GM het": het}
pd.DataFrame({k: by_regime(m)["p"] for k, m in models.items()}).round(3)
```

```{code-cell} ipython3
by_regime(het).round(3)
```

The answer holds in every model: `RD90`, `PS90` and `UE90` differ between the
South and the rest (5% level); `DV90`, `MA90` and the constant do not.

## Regimes found by the data

Is South vs rest the best split? SKATER {cite:p}`assuncao2006` cuts the
minimum spanning tree of $W$ (edges weighted by distances between the
standardized regressors) where the OLS sum of squared residuals (SSR) falls
most {cite:p}`anselin2024endog`. Each region keeps at least `quorum`
counties. The search has no random step, so no seed is needed.
`Skater_reg` records the SSR after each cut:

```{code-cell} ipython3
quorum = 200
k_max = int(0.7 * len(nat) // quorum)  # the search OLS_Endog_Regimes runs
x_std = ((x - x.mean()) / x.std(ddof=0)).to_numpy()
sk = torchspreg.Skater_reg().fit(
    k_max, w, x_std, {"reg": "OLS", "y": y.to_numpy(), "x": x.to_numpy()},
    quorum=quorum, trace=True)
ssr = [step[1][2] for step in sk._trace[1:]]
k = torchspreg.optim_k(ssr)
print(f"optim_k: {k} regimes")
pd.Series(ssr, index=pd.RangeIndex(2, k_max + 1, name="regimes"),
          name="SSR").round(0).to_frame().T
```

{func}`~torchspreg.optim_k` picks the number of regimes by Mojena's rule
{cite:p}`mojena1977`. `OLS_Endog_Regimes` runs the same search and fits
`OLS_Regimes` on the regimes it picks:

```{code-cell} ipython3
endog = torchspreg.OLS_Endog_Regimes(y, x, w, quorum=quorum, name_y=yname,
                                     name_x=xnames)
same = (endog.clusters == sk._trace[k - 1][0]).all()
print(f"same labels as Skater_reg: {same}; joint Chow test: "
      f"{endog.chow.joint[0]:.1f}, p = {endog.chow.joint[1]:.1e}")
pd.crosstab(endog.clusters, regime, rownames=["data-driven"],
            colnames=["SOUTH"], margins=True)
```

```{code-cell} ipython3
maps = nat.assign(regime=regime, found=endog.clusters.astype(str)).to_crs(5070)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, column, cmap, title in [
        (axes[0], "regime", "Set2", "South vs rest"),
        (axes[1], "found", "tab10", f"SKATER, {k} regimes")]:
    maps.plot(column=column, categorical=True, cmap=cmap, legend=True, ax=ax,
              legend_kwds={"loc": "upper center", "bbox_to_anchor": (0.5, 0),
                           "ncols": 5, "frameon": False})
    ax.set_title(title)
    ax.set_axis_off()
```

Three data-driven regimes lie on one side of the line: 0 (West, Midwest)
outside the South, 3 and 4 (Southeast) inside it. Regimes 1 (Northeast and
interior South) and 2 (Texas and its neighbours) straddle it. The fit of each
set of regimes:

```{code-cell} ipython3
pooled = torchspreg.OLS(y, x)
two = torchspreg.OLS_Regimes(y, x, sk._trace[1][0], **names)  # SKATER's first cut
pd.DataFrame({
    "regimes": [1, 2, 2, k],
    "coefficients": [6, 12, 12, 6 * k],
    "SSR": [pooled.utu, ols.utu, two.utu, endog.utu],
}, index=["none (OLS)", "SOUTH", "SKATER, 2", f"SKATER, {k} (optim_k)"]).round(0)
```

With two regimes, the South line fits better than SKATER's first cut: SKATER
cuts one tree edge at a time and cannot find that border. Its five regimes
fit best, with 30 coefficients.

(regimes-spreg)=
## Agreement with spreg

spreg fits the same specifications. A libpysal `Graph` converted with
`to_W()` reports transform `"O"`; spreg reads that transform to weight each
regime's own links, so we set it to `"r"`, as the `Graph` says:

```{code-cell} ipython3
wW = w.to_W()
wW.transform = "r"
Y, X, R = y.to_numpy(), x.to_numpy(), sth.tolist()
with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
    warnings.simplefilter("ignore")  # spreg's progress lines and SciPy notices
    ref = {
        "OLS": spreg.OLS_Regimes(Y, X, R, w=wW, spat_diag=True, moran=True),
        "lag, pooled": spreg.ML_Lag_Regimes(Y, X, R, wW),
        "lag, separate": spreg.ML_Lag_Regimes(Y, X, R, wW, regime_lag_sep=True),
        "error, pooled": spreg.ML_Error_Regimes(Y, X, R, wW),
        "error, separate": spreg.ML_Error_Regimes(Y, X, R, wW,
                                                  regime_err_sep=True),
        "GM het": spreg.GM_Error_Het_Regimes(Y, X, R, wW),
        "endogenous": spreg.OLS_Endog_Regimes(Y, X, wW, quorum=quorum),
    }
ours = {**fits, "OLS": ols, "GM het": het, "endogenous": endog}

# relative tolerances of the parity tests (ML error: flat likelihood in lambda)
rtol = {"OLS": 1e-8, "lag, pooled": 1e-6, "lag, separate": 1e-6,
        "error, pooled": 1e-5, "error, separate": 1e-5, "GM het": 1e-6,
        "endogenous": 1e-8}


def check(model, what, a, b):
    a, b = np.ravel(np.asarray(a, float)), np.ravel(np.asarray(b, float))
    rel = np.max(np.abs(a - b) / np.abs(b))
    return {"model": model, "quantity": what, "max rel. diff.": rel,
            "rtol": rtol[model], "ok": rel <= rtol[model]}


lm = ["lm_lag", "rlm_lag", "lm_error", "rlm_error", "lm_sarma"]
rows = []
for m in rtol:
    rows += [check(m, "betas", ours[m].betas, ref[m].betas),
             check(m, "Chow", np.r_[ours[m].chow.joint[0], ours[m].chow.regi[:, 0]],
                   np.r_[ref[m].chow.joint[0], ref[m].chow.regi[:, 0]])]
rows += [check("OLS", "LM tests", [getattr(ols, a)[0] for a in lm],
               [getattr(ref["OLS"], a)[0] for a in lm]),
         check("endogenous", "SSR trace", endog.SSR, ref["endogenous"].SSR)]
same = (pd.factorize(endog.clusters)[0]
        == pd.factorize(ref["endogenous"].clusters)[0]).all()
rows.append({"model": "endogenous", "quantity": "labels (same partition)",
             "max rel. diff.": 0.0 if same else 1.0, "rtol": 0.0, "ok": same})
checks = pd.DataFrame(rows)
print(f"all {len(checks)} checks pass: {checks.ok.all()}")
checks
```

One statistic differs by design. With separate regressions, spreg computes
the mean and variance of Moran's I with one regime's regressors ($k = 6$);
the residuals come from all of them ($k = 12$). torchspreg uses 12;
`spreg_compat=True` reproduces spreg:

```{code-cell} ipython3
compat = torchspreg.OLS_Regimes(y, x, sth, w=w, spat_diag=True, moran=True,
                                spreg_compat=True, **names)
pd.DataFrame({"torchspreg": ols.moran_res, "spreg_compat=True": compat.moran_res,
              "spreg": ref["OLS"].moran_res},
             index=["Moran's I", "z", "p"]).T
```

| defect in spreg (fixed by default) | `spreg_compat=True` |
|---|---|
| `OLS_Regimes` with separate regressions: Moran's I z-value from $k$ of one regime | keeps spreg's |

## Answer

- **Yes, partly.** Resource deprivation, population structure and
  unemployment relate to homicide differently in the South; divorce, median
  age and the intercept do not.
- **Spatial dependence differs too**: the lag and error parameters are larger
  in the South.
- **Robust to heteroskedasticity**: the GMM estimates give the same answer.
- **The data only partly follow the South line**: two of SKATER's five
  regimes straddle it.

## Where next

| Topic | Page |
|---|---|
| Regime options, raster regimes, the error filter | {doc}`regimes` |
| Lag or error model, and impacts | {doc}`tutorial` |
| GMM estimators | {doc}`gmm` |
