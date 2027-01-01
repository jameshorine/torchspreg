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

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

Do resource deprivation, population structure, unemployment, divorce and age
relate to homicide in the same way in the South as in the rest of the US?
This tutorial answers that with spatial {term}`regimes` {cite:p}`anselin1990`:
regressions whose coefficients differ between groups of counties.

| Step | Class |
|---|---|
| {term}`OLS` by regime, {term}`Chow <Chow test>` and spatial tests | {class}`~torchspreg.OLS_Regimes` |
| {term}`Spatial lag <spatial lag model>` and error by regime, one or two spatial parameters | {class}`~torchspreg.ML_Lag_Regimes`, {class}`~torchspreg.ML_Error_Regimes` |
| {term}`Heteroskedasticity`-robust error model | {class}`~torchspreg.GM_Error_Het_Regimes` |
| Regimes found by the data | {class}`~torchspreg.Skater_reg`, {class}`~torchspreg.OLS_Endog_Regimes` |

Estimates and tests are checked against spreg at the end, with one
documented difference.

## Data

NCOVR's `NAT.shp` {cite:p}`baller2001` holds the 3,085 counties of the
contiguous US. `libpysal.examples.load_example` downloads it on first use:

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import contextlib
import io
import warnings

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import spreg
from libpysal.graph import Graph
from scipy.sparse.csgraph import connected_components

import figstyle
import torchspreg

figstyle.use()

yname, xnames = "HR90", ["RD90", "PS90", "UE90", "DV90", "MA90"]
libpysal.examples.load_example("NCOVR")  # downloads once
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
steps = {"read NAT.shp": len(nat)}
nat = nat.dropna(subset=[yname, *xnames, "SOUTH"]).reset_index(drop=True)
steps["drop missing values"] = len(nat)
figstyle.counts(pd.Series(steps, name="counties").to_frame())
```

No value is missing and nothing is transformed. Rows stay in the file's
order, which every model and the spreg reference share.

| Variable | Meaning | Unit |
|---|---|---|
| `HR90` | homicides per 100,000 people, three-year average centred on 1990 | rate |
| `RD90` | resource deprivation: principal component of % black, log median family income, Gini of family income, % female-headed families, % families in poverty {cite:p}`land1990` | standardized index |
| `PS90` | population structure: principal component of log population and log population density {cite:p}`land1990` | standardized index |
| `UE90` | unemployment rate | % |
| `DV90` | males over 14 who are divorced | % |
| `MA90` | median age | years |
| `SOUTH` | 1 for counties in the Census South | indicator |

The regimes are `SOUTH`:

```{code-cell} ipython3
regime = nat["SOUTH"].map({0: "rest", 1: "South"})
states = set(nat.loc[nat.SOUTH == 1, "STATE_NAME"]) - {"District of Columbia"}
print(f"the South: {len(states)} states and DC")
figstyle.counts(figstyle.fixed(nat.groupby(regime)[[yname, *xnames]].mean().assign(
    counties=regime.value_counts()), yname, *xnames, decimals=2))
```

Homicide is almost three times higher in the South.

## Weights

{term}`Queen contiguity` on all 3,085 counties, {term}`row-standardized` (zero diagonal):

```{code-cell} ipython3
w = Graph.build_contiguity(nat, rook=False).transform("r")
links = w.adjacency.reset_index()
links = links[links.focal != links.neighbor]
south = nat["SOUTH"].to_numpy()
cross = south[links.focal] != south[links.neighbor]
within = [w.sparse[south == r][:, south == r] for r in (0, 1)]  # rest, South
pd.Series({
    "counties": f"{w.n:,}",
    "nonzero weights": f"{w.nonzero:,}",
    "neighbours, mean": f"{w.cardinalities.mean():.2f}",
    "islands": len(w.isolates),
    "connected components": w.n_components,
    "links across the South border (pairs)": cross.sum() // 2,
    "counties with a neighbour across it": links.focal[cross].nunique(),
    "islands within a regime (rest, South)":
        ", ".join(str((a.sum(axis=1) == 0).sum()) for a in within),
    "components within a regime (rest, South)":
        ", ".join(str(connected_components(a)[0]) for a in within),
}, name="value", dtype=object).to_frame()
```

No county is an {term}`island <isolate>`, in the full weights or within a regime, so no island
policy is needed. The neighbour counts:

```{code-cell} ipython3
figstyle.counts(w.cardinalities.value_counts().sort_index().rename_axis(
    "neighbours").rename("counties").to_frame())
```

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


def shown(m):
    """`by_regime` as displayed: coefficients 4 decimals, Chow 2."""
    return figstyle.with_p(figstyle.fixed(figstyle.fixed(by_regime(m), "rest", "South"),
                                          "Chow", decimals=2))


print(f"joint Chow test: {ols.chow.joint[0]:.1f}, p = {ols.chow.joint[1]:.1e}")
shown(ols)
```

The coefficients differ jointly. One by one, `RD90`, `PS90` and `UE90` differ;
the constant, `DV90` and `MA90` do not (5% level). The three that differ are
larger in absolute value in the South (unemployment's is negative).

The spatial diagnostics of the residuals, on the full $W$:

```{code-cell} ipython3
pd.DataFrame({t: getattr(ols, a)[-2:] for t, a in [
    ("Moran's I (z)", "moran_res"), ("LM lag", "lm_lag"),
    ("robust LM lag", "rlm_lag"), ("LM error", "lm_error"),
    ("robust LM error", "rlm_error")]}, index=["statistic", "p"]).T.pipe(figstyle.with_p).pipe(
    figstyle.fixed, "statistic", decimals=2)
```

The residuals remain spatially correlated. Robust {term}`LM <LM test>` error is significant and
robust LM lag is not: the tests point to a {term}`spatial error model`. (The z-value
of {term}`Moran's I` differs from spreg's; see {ref}`regimes-spreg`.)

## Spatial lag and error by regime

Both {term}`ML <maximum likelihood>` models take one spatial parameter for all counties (pooled, the
default) or one per regime (`regime_lag_sep=True`, `regime_err_sep=True`).
The separate fits use each regime's own weights, without the border links,
row-standardized again:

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
spatial_fits = pd.DataFrame(rows).T.astype(float)
spatial_fits = figstyle.fixed(spatial_fits, "rest", "South", decimals=3)
spatial_fits = figstyle.fixed(spatial_fits, "Chow (spatial)", decimals=2)
figstyle.with_p(figstyle.fixed(spatial_fits, "joint Chow", decimals=1), "p (spatial)")
```

The spatial parameter is about twice as large in the South, in both models,
and the Chow test rejects equal values at the 5% level. Homicide is more
spatially clustered in the South, beyond what the regressors explain.

## Heteroskedasticity

The ML fits assume a constant error variance: one for all counties in the
pooled fits, one per regime in the separate ones. The Koenker-Bassett test
(Breusch-Pagan, robust to non-normal errors) rejects it even within each
regime:

```{code-cell} ipython3
kb = pd.DataFrame({r: m.koenker_bassett for r, m in ols.multi.items()}).T
figstyle.fixed(figstyle.with_p(kb.rename(index={0: "rest", 1: "South"}).astype(
    {"kb": float, "df": int, "pvalue": float}), "pvalue"), "kb", decimals=2)
```

`GM_Error_Het_Regimes` estimates the error model by {term}`GMM` with {term}`standard errors <standard error>`
robust to heteroskedasticity {cite:p}`arraiz2010`, here with one $\lambda$
per regime:

```{code-cell} ipython3
het = torchspreg.GM_Error_Het_Regimes(y, x, sth, w, regime_err_sep=True,
                                      **names)
lam, lam_test = spatial(het)[:2], het.chow.regi[6]
print(f"lambda: rest {lam[0]:.3f}, South {lam[1]:.3f}; "
      f"Chow {lam_test[0]:.3f}, p = {lam_test[1]:.3f}")
shown(het)
```

The larger spatial parameter in the South holds without the constant
variance. The Chow p-values of the coefficients in every model:

```{code-cell} ipython3
models = {"OLS": ols, **fits, "GM het": het}
pd.DataFrame({k: by_regime(m)["p"] for k, m in models.items()}).map(figstyle.pvalue)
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
figstyle.fixed(pd.Series(ssr, index=pd.RangeIndex(2, k_max + 1, name="regimes"),
                         name="SSR").to_frame(), decimals=0)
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
figstyle.counts(pd.crosstab(endog.clusters, regime, rownames=["data-driven"],
                            colnames=["SOUTH"], margins=True)).assign(
    **{"largest states": nat.groupby(endog.clusters).STATE_NAME.agg(
        lambda s: ", ".join(s.value_counts().index[:4]))}).fillna("")
```

```{code-cell} ipython3
figstyle.category_map(nat, regime, names={"South": "South"}, other="Rest of US",
                      label="Regime", title="Fixed regimes: South vs rest");
```

```{code-cell} ipython3
largest = nat.groupby(endog.clusters).STATE_NAME.agg(
    lambda s: ", ".join(s.value_counts().index[:2]))
figstyle.facet_categories(
    nat, endog.clusters, title=f"Data-driven regimes (SKATER, {k})",
    titles={r: f"Regime {r}: {states} …" for r, states in largest.items()});
```

Three data-driven regimes lie on one side of the line: 0 (Plains, upper
Midwest, West) outside the South, 3 and 4 (Southeast) inside it. Regimes 1
(Ohio Valley, led by Kentucky and Missouri) and 2 (Texas and its neighbours)
straddle it.

The fit of each set of regimes. SSR always falls as regimes are added, so
the table also gives Schwarz's criterion (lower is better), from the
log-likelihood with one error variance per regime, as `OLS_Regimes` fits:

```{code-cell} ipython3
pooled = torchspreg.OLS(y, x)
two = torchspreg.OLS_Regimes(y, x, sk._trace[1][0], **names)  # SKATER's first cut


def schwarz(m):
    parts = list(m.multi.values()) if hasattr(m, "multi") else [m]
    params = len(np.ravel(m.betas)) + len(parts)  # coefficients + variances
    return -2 * sum(float(p.logll) for p in parts) + params * np.log(len(nat))


fit = {"none (OLS)": pooled, "SOUTH": ols, "SKATER, 2": two,
       f"SKATER, {k} (optim_k)": endog}
pd.DataFrame({
    "regimes": [1, 2, 2, k],
    "coefficients": [len(np.ravel(m.betas)) for m in fit.values()],
    "SSR": [float(m.utu) for m in fit.values()],
    "Schwarz": [schwarz(m) for m in fit.values()],
}, index=list(fit)).pipe(figstyle.fixed, "SSR", "Schwarz", decimals=0)
```

SKATER's tree crosses the South border many times, so one cut cannot follow
it:

```{code-cell} ipython3
tree = sk.minimum_spanning_forest_.tocoo()  # the tree after the cuts
cut = np.array([step[1][:2] for step in sk._trace[1:]], dtype=int)
ends = np.r_[tree.row, cut[:, 0]], np.r_[tree.col, cut[:, 1]]
print(f"tree edges: {len(ends[0]):,}, crossing the South border: "
      f"{(south[ends[0]] != south[ends[1]]).sum()}")
```

With two regimes, the South line fits better than SKATER's first cut. With
five, SKATER fits best on Schwarz's criterion too, at 30 coefficients.

(regimes-spreg)=
## Agreement with spreg

spreg fits the same specifications. A libpysal `Graph` converted with
`to_W()` reports transform `"O"`; spreg reads that transform to weight each
regime's own links, so we set it to `"r"`, as the `Graph` says. spreg 1.9.2
also prints class names while building its summaries; the cell discards them:

| defect in spreg 1.9.2 | here |
|---|---|
| models with z-statistics print their class name: a leftover `print` in `spreg.output.out_part_top` ([#117](https://github.com/jameshorine/torchspreg/issues/117)) | the torchspreg summary report has no such `print` ([#82](https://github.com/jameshorine/torchspreg/issues/82)) |
| on numpy 2.5 or later the summary leaves out the Chow block and `output_chow` is not set: `"%f"` on the (1, 1) array u'u raises, and the error is swallowed | the torchspreg summary report prints the block and sets `output_chow` on every numpy ([#255](https://github.com/jameshorine/torchspreg/issues/255)) |

```{code-cell} ipython3
wW = w.to_W()
wW.transform = "r"
Y, X, R = y.to_numpy(), x.to_numpy(), sth.tolist()
with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
    # spreg 1.9.2 prints class names (#117); its pandas/NumPy/SciPy warnings
    # are cosmetic
    warnings.simplefilter("ignore")
    ref = {
        "OLS": spreg.OLS_Regimes(Y, X, R, w=wW, spat_diag=True, moran=True),
        "lag, pooled": spreg.ML_Lag_Regimes(Y, X, R, wW),
        "lag, separate": spreg.ML_Lag_Regimes(Y, X, R, wW, regime_lag_sep=True),
        "error, pooled": spreg.ML_Error_Regimes(Y, X, R, wW),
        "error, separate": spreg.ML_Error_Regimes(Y, X, R, wW,
                                                  regime_err_sep=True),
        "GM het": spreg.GM_Error_Het_Regimes(Y, X, R, wW, regime_err_sep=True),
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
         check("OLS", "Koenker-Bassett",
               [ols.multi[r].koenker_bassett["kb"] for r in (0, 1)],
               [ref["OLS"].multi[r].koenker_bassett["kb"] for r in (0, 1)]),
         check("endogenous", "SSR trace", endog.SSR, ref["endogenous"].SSR)]
same = (pd.factorize(endog.clusters)[0]
        == pd.factorize(ref["endogenous"].clusters)[0]).all()
rows.append({"model": "endogenous", "quantity": "labels (same partition)",
             "max rel. diff.": 0.0 if same else 1.0, "rtol": 0.0, "ok": same})
checks = pd.DataFrame(rows)
print(f"all {len(checks)} checks pass: {checks.ok.all()}")
checks.assign(**{"max rel. diff.": checks["max rel. diff."].map("{:.1e}".format),
                 "rtol": checks["rtol"].map("{:.1e}".format)}).set_index(
    ["model", "quantity"])
```

One statistic differs by design. With separate regressions, spreg computes
the mean and variance of Moran's I with one regime's regressors ($k = 6$);
the residuals come from all of them ($k = 12$). torchspreg uses 12;
`spreg_compat=True` reproduces spreg:

```{code-cell} ipython3
compat = torchspreg.OLS_Regimes(y, x, sth, w=w, spat_diag=True, moran=True,
                                spreg_compat=True, **names)
moran = pd.DataFrame({"torchspreg": ols.moran_res,
                      "spreg_compat=True": compat.moran_res,
                      "spreg": ref["OLS"].moran_res}, index=["Moran's I", "z", "p"]).T
figstyle.with_p(figstyle.fixed(figstyle.fixed(moran, "Moran's I"), "z", decimals=3), "p")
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
- **Robust to heteroskedasticity**: GMM with one $\lambda$ per regime gives
  the same coefficient answer and the same larger $\lambda$ in the South.
- **The data only partly follow the South line**: two of SKATER's five
  regimes straddle it.

## Where next

| Topic | Page |
|---|---|
| Regime options, {term}`raster` regimes, the error filter | {doc}`regimes` |
| Lag or error model, and {term}`impacts <direct impact>` | {doc}`tutorial` |
| GMM estimators | {doc}`gmm` |
