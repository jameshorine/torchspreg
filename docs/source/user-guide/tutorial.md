---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
tutorial:
  order: 10
  summary: Spatial lag or spatial error? 1990 homicide in the US South
---

# Tutorial: county homicide rates

This tutorial runs a spatial regression analysis from start to finish:

1. fit {term}`OLS` and test its residuals for spatial dependence;
2. fit {term}`spatial lag <spatial lag model>` and {term}`spatial error models <spatial error model>`;
3. compare the models and read the {term}`impacts <direct impact>`;
4. check robustness;
5. switch to the method that scales to millions of observations.

The data are 1990 homicide rates in the 1,412 counties of the US South. This
is the setting of {cite:t}`baller2001`.

## Data and weights

`NAT.shp` (NCOVR, in `libpysal.examples`) holds every county in the
contiguous US. We keep the South:

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
from libpysal.graph import Graph

import figstyle
import torchspreg

figstyle.use()

libpysal.examples.load_example("NCOVR")  # downloads once
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
south = nat[nat["SOUTH"] == 1].reset_index(drop=True)
print(f"{len(south):,} counties")
```

The outcome and regressors:

| Variable | Meaning |
|---|---|
| `HR90` | homicides per 100,000 people |
| `RD90` | resource deprivation (an index of poverty, income and family structure) |
| `PS90` | population structure (an index of population size and density) |
| `UE90` | unemployment rate |
| `DV90` | divorce rate |
| `MA90` | median age |

```{code-cell} ipython3
yname, xnames = "HR90", ["RD90", "PS90", "UE90", "DV90", "MA90"]
y, x = south[[yname]], south[xnames]
```

Rates are high in the Mississippi Delta and across the Deep South, and low in
Appalachia and west Texas. Neighbouring counties look alike:

```{code-cell} ipython3
figstyle.choropleth(south, "HR90", label="Homicides per 100,000 (1990)");
```

The {term}`spatial weights <weights matrix>` say which counties are neighbours. {term}`Queen contiguity`
counts counties that share an edge or a corner. {term}`Row-standardizing <row-standardized>` makes
$Wy$ the average of the neighbours' values:

```{code-cell} ipython3
w = Graph.build_contiguity(south, rook=False).transform("r")
print(f"{w.n:,} counties, {w.cardinalities.mean():.1f} neighbours on average, "
      f"{len(w.isolates)} without neighbours")
```

torchspreg takes `libpysal` weights as they are, as `Graph` or `W`. It also
takes scipy sparse matrices and its own operators. Every model below takes
the same `y`, `x`, `w`.

## OLS and diagnostics

Start with OLS. `spat_diag=True` adds the {term}`Lagrange multiplier <LM test>` (LM) tests for
spatial dependence {cite:p}`anselin1996`; `moran=True` adds {term}`Moran's I` of the
residuals:

```{code-cell} ipython3
names = dict(name_ds="NCOVR South", name_w="queen")
ols = torchspreg.OLS(y, x, w, spat_diag=True, moran=True, **names)
print(ols.summary)
```

How to read the diagnostics:

- **Moran's I** ($z = 7.5$): the residuals are spatially correlated, so OLS
  is misspecified.
- **LM lag** and **LM error** are both large. Each test also reacts to the
  other kind of dependence, so on their own they can't choose between the
  two models.
- **The robust versions** correct for that. Robust LM error is significant
  ($p = 0.02$); robust LM lag is not quite ($p = 0.08$). This points weakly
  to a spatial error model.
- **Breusch-Pagan** rejects constant variance. The models below assume it,
  so we come back to this under {ref}`tutorial-robust`.

## Spatial lag model

The spatial lag model adds the neighbours' average outcome as a regressor:

$$
y = \rho W y + X\beta + \varepsilon .
$$

Homicide in one county then raises it in the next, which raises it in the
next, and so on. `ML_Lag` fits it by {term}`maximum likelihood`.
`spat_impacts="full"` reports what that feedback implies for each regressor:

```{code-cell} ipython3
lag = torchspreg.ML_Lag(y, x, w, spat_impacts="full", **names)
print(lag.summary)
```

$\hat\rho = 0.23$: a county's rate rises by about a quarter of a point for
each point in its neighbours' average.

In this model, $\beta$ is **not** the effect of a regressor. A change in
`RD90` in one county changes its own homicide rate (the **direct** impact)
and, through $\rho W y$, every other county's (the **indirect** impact, or
spillover) {cite:p}`lesage2009`. The impacts table reports the averages:

```{code-cell} ipython3
figstyle.fixed(lag.impacts["full"].to_frame(), decimals=3)
```

A one-unit rise in resource deprivation everywhere raises homicide by 5.2
per 100,000. Of that, 4.1 is direct and 1.2 comes from neighbouring
counties.

## Spatial error model

The spatial error model keeps the regression as it is, and makes the errors
spatially correlated:

$$
y = X\beta + u, \qquad u = \lambda W u + \varepsilon .
$$

Unmeasured factors that cluster in space (regional culture, policing,
reporting practices) produce this pattern. No feedback goes through $y$, so
$\beta$ is the effect itself and there are no impacts to compute:

```{code-cell} ipython3
err = torchspreg.ML_Error(y, x, w, **names)
print(err.summary)
```

## Comparing the models

Both spatial models fit much better than OLS. The likelihood ratio (LR) test
against OLS has one degree of freedom:

```{code-cell} ipython3
from scipy.stats import chi2

rows = {}
for label, m, param in [("OLS", ols, None), ("lag", lag, lag.rho),
                        ("error", err, err.lam)]:
    lr = 2 * (m.logll - ols.logll)
    rows[label] = {"spatial parameter": param, "log L": m.logll, "AIC": m.aic,
                   "LR vs OLS": lr if param is not None else None,
                   "p": chi2.sf(lr, 1) if param is not None else None}
comparison = pd.DataFrame(rows).T.astype(float)
figstyle.with_p(figstyle.fixed(figstyle.fixed(comparison, "spatial parameter", decimals=3),
                               "log L", "AIC", "LR vs OLS", decimals=1))
```

The error model has the lower Akaike information criterion (AIC). That
agrees with the robust LM tests.

### Spatial Durbin model

The {term}`spatial Durbin model` nests both models. It adds the neighbours' average
regressors, $WX$, to the lag model {cite:p}`lesage2009`:

$$
y = \rho W y + X\beta + W X\theta + \varepsilon .
$$

`slx_lags=1` adds $WX$ to `ML_Lag`:

```{code-cell} ipython3
sdm = torchspreg.ML_Lag(y, x, w, slx_lags=1, spat_impacts="full", **names)
print(sdm.summary)
```

The error model is the special case $\theta = -\rho\beta$. The common factor
test rejects that restriction:

```{code-cell} ipython3
stat, p = sdm.cfh_test
print(f"common factor test: {stat:.1f}, p = {p:.1e};  AIC: SDM {sdm.aic:,.1f}, "
      f"error {err.aic:,.1f}")
```

The Durbin model also has the lowest AIC. Its impacts show the spillovers:

```{code-cell} ipython3
figstyle.fixed(sdm.impacts["full"].to_frame(), decimals=3)
```

Unemployment has little direct effect. Its effect runs through the
neighbours: counties near high unemployment have lower homicide rates.
{cite:t}`baller2001` found the same, negative, sign for unemployment.

(tutorial-robust)=
## Robustness: heteroskedasticity

The ML estimators assume constant error variance, and Breusch-Pagan rejected
that. `GM_Error_Het` estimates the error model by {term}`GMM`, with {term}`standard errors <standard error>`
that allow the variance to differ across counties {cite:p}`arraiz2010`:

```{code-cell} ipython3
het = torchspreg.GM_Error_Het(y, x, w, **names)
figstyle.fixed(pd.DataFrame({"ML": err.betas.ravel(), "GMM het": het.betas.ravel(),
                             "ML s.e.": err.std_err, "GMM het s.e.": het.std_err},
                            index=err.name_x), decimals=3)
```

The estimates barely move. The standard errors of `RD90` and `PS90` grow by
about half, and all but `MA90` stay significant.

## At scale: the matrix-free method

Every model so far computed the {term}`log-determinant` $\log|I - \lambda W|$
exactly (`method="full"`). That needs an $n \times n$ matrix and stops
working at tens of thousands of observations. `method="cheb"` estimates it
from products with $W$ alone {cite:p}`pace2004`, so memory grows linearly in
$n$:

```{code-cell} ipython3
cheb = torchspreg.ML_Error(y, x, w, method="cheb", **names)
at_scale = pd.DataFrame({"full": err.betas.ravel(), "cheb": cheb.betas.ravel(),
                         "difference / s.e.": (cheb.betas.ravel() - err.betas.ravel())
                         / err.std_err}, index=err.name_x)
figstyle.fixed(at_scale, "full", "cheb").assign(
    **{"difference / s.e.": at_scale["difference / s.e."].map("{:.1e}".format)})
```

The two methods differ by less than 2% of a standard error. The same call
fits a {term}`raster` with millions of cells. `device="cuda"` or `device="mps"`
runs it on a GPU ({doc}`raster`).

## Where next

| Topic | Page |
|---|---|
| Same results as spreg, side by side | {doc}`quickstart` |
| OLS diagnostics and robust standard errors | {doc}`ols` |
| GMM and {term}`endogenous` regressors | {doc}`gmm` |
| Durbin models and impact methods | {doc}`durbin` |
| Different coefficients by region | {doc}`regimes` |
| Choosing the model by a test sequence | {doc}`spsearch` |
| Panels | {doc}`panels` |
| Millions of cells, GPUs | {doc}`raster` |
| The likelihood as a PyTorch loss | {doc}`differentiable` |
