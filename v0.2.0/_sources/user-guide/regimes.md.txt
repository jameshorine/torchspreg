---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
guide:
  group: Regimes, systems and panels
  order: 70
  summary: Coefficients that differ by region, Chow tests
---

# Spatial regimes

With {term}`regimes`, coefficients differ between groups of observations
{cite:p}`anselin1990`. {class}`~torchspreg.ML_Lag_Regimes` and
{class}`~torchspreg.ML_Error_Regimes` mirror spreg's classes:

| Option | Coefficients | Spatial parameter | {term}`Log-determinant` |
|---|---|---|---|
| default (pooled) | by regime (or global, `cols2regi`) | one, global | full $W$ |
| `regime_lag_sep` / `regime_err_sep` | by regime | one per regime | per regime, on its own $W_r$ |

Pooled fits keep the regime design implicit (an integer regime index and
per-regime Grams, {class}`~torchspreg.regimes.RegimeDesign`); separate fits
run one model per regime operator ({func}`~torchspreg.regimes.separate_ml`).
Both accept the {term}`matrix-free` `"cheb"` and `"mc"` methods.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import time

import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from libpysal.graph import Graph

import figstyle
import torchspreg
from torchspreg import RasterWeights

figstyle.use()

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
y = gdf[["HOVAL"]].to_numpy()
x = gdf[["INC", "CRIME"]].to_numpy()
names = dict(name_y="HOVAL", name_x=["INC", "CRIME"], name_regimes="NSA")
```

## Pooled model and Chow tests

`ML_Lag(..., regimes=...)` returns the same model. The {term}`Chow tests <Chow test>` ask whether
each coefficient, and all of them jointly, are equal across regimes:

```{code-cell} ipython3
lag = torchspreg.ML_Lag_Regimes(y, x, gdf["NSA"], w, **names)
print(lag.summary)
figstyle.fixed(pd.DataFrame(lag.chow.regi, index=lag.name_x_r[:3], columns=["chi2", "p"]),
               "chi2", decimals=3)
```

`NSA` splits Columbus into a southern and a northern regime; the slopes
beside the map show CRIME lowering house values in the north but not clearly in the
south (the Chow test above does not reject equal CRIME slopes at 5%, p = 0.08):

```{code-cell} ipython3
regime_names = {0: "South", 1: "North"}  # NSA = 1 north of the city centre
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=[1, 1.4],
                       layout="constrained")
figstyle.category_map(gdf, "NSA", names=regime_names, label="Regime (NSA)",
                      crs=None, ax=ax[0])
ax[0].set_title("Columbus regimes", pad=24)
ax[0].get_legend().remove()  # the coefficient legend names the same colours
# slopes only: the constants (about 4 and 52) would flatten them on one axis
b = lag.betas.ravel()[:6].reshape(2, 3)[:, 1:]
se = lag.std_err.ravel()[:6].reshape(2, 3)[:, 1:]
figstyle.coefficients(
    {name: (b[r], se[r]) for r, name in regime_names.items()},
    names=["INC", "CRIME"], ax=ax[1], title="Slopes by regime");
```

## Separate models

`regime_lag_sep=True` also lets rho vary. Each regime uses the weights
among its own observations (spreg's `w_regimes`):

```{code-cell} ipython3
sep = torchspreg.ML_Lag_Regimes(y, x, gdf["NSA"], w, regime_lag_sep=True, **names)
figstyle.fixed(pd.DataFrame({regime_names[r]: m.betas.ravel() for r, m in sep.multi.items()},
                            index=["CONSTANT", "INC", "CRIME", "rho"]), decimals=3)
```

## The spatial error filter

In the pooled error model $(I - \lambda W)$ filters the regime design. spreg
lags the full columns and then splits them by regime, $(WX)_r$, not
$W X_r$; the two differ where neighbours lie in another regime.
`spreg_compat=True` (the default) reproduces spreg; `False` fits the model as
written:

```{code-cell} ipython3
fits = {c: torchspreg.ML_Error_Regimes(y, x, gdf["NSA"], w, spreg_compat=c, **names)
        for c in (True, False)}
figstyle.fixed(pd.DataFrame({f"spreg_compat={c}": m.betas.ravel() for c, m in fits.items()},
                            index=fits[True].name_x), decimals=4)
```

## At raster scale

Four quadrant regimes on a 500 × 500 {term}`raster`, each with its own rho. The
separate fits use {term}`Chebyshev log-determinants <Chebyshev log-determinant>` on each quadrant's operator:

```{code-cell} ipython3
side = 500
op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="queen")
rows, cols = np.indices((side, side))
regimes = ((rows >= side // 2) * 2 + (cols >= side // 2)).ravel()
rho = np.array([0.3, 0.5, 0.6, 0.4])
rng = np.random.default_rng(0)
xs = rng.normal(size=(op.n, 1))
xb = 1.0 + 2.0 * xs[:, 0] + rng.normal(size=op.n)
blocks = op.restrict(regimes)  # links within quadrants only
ys = xb.copy()
for _ in range(80):  # y = (I - rho_r W_r)^-1 (X b + e)
    ys = xb + rho[regimes] * blocks.matmat(torch.from_numpy(ys[:, None])).numpy().ravel()

t0 = time.perf_counter()
big = torchspreg.ML_Lag_Regimes(ys[:, None], xs, regimes, op, method="cheb",
                                regime_lag_sep=True, spat_impacts=None)
print(f"n = {op.n:,} in {time.perf_counter() - t0:.1f} s")
quadrants = ["top left", "top right", "bottom left", "bottom right"]
figstyle.fixed(pd.DataFrame({"rho": big.betas[2::3].ravel(), "true": rho},
                            index=pd.Index(quadrants, name="regime")), decimals=3)
```

## Endogenous regimes

The regimes can also come from the data {cite:p}`anselin2024endog`:
SKATER {cite:p}`assuncao2006` cuts the minimum spanning tree of $W$, weighted
by attribute distances, where the regressions' SSR falls most.

| Class | Objective | Model fitted on the regimes |
|---|---|---|
| {class}`~torchspreg.Skater_reg` | {term}`OLS`, {term}`2SLS` or S2SLS lag SSR | none |
| {class}`~torchspreg.OLS_Endog_Regimes` | OLS SSR | {class}`~torchspreg.OLS_Regimes` |
| {class}`~torchspreg.TSLS_Endog_Regimes` | 2SLS SSR | {class}`~torchspreg.TSLS_Regimes` |
| {class}`~torchspreg.GM_Lag_Endog_Regimes` | S2SLS SSR ({term}`instruments <instrument>` $W x$) | {class}`~torchspreg.GM_Lag_Regimes` |

spreg builds an $n \times n$ distance matrix and refits a regression for
every candidate cut. Here distances are computed on the $W$ edges only, and
all cuts of a tree are scored at once: a cut separates a subtree, a
contiguous range of the depth-first order, so its cross products are a
difference of prefix sums. Without `n_clusters`, {func}`~torchspreg.optim_k`
picks the number of regimes from the SSR trace {cite:p}`mojena1977`:

```{code-cell} ipython3
endog = torchspreg.OLS_Endog_Regimes(y, x, w, quorum=6, name_y="HOVAL",
                                     name_x=["INC", "CRIME"])
pd.DataFrame({"SSR": endog.SSR},
             index=pd.Index(range(2, len(endog.SSR) + 2), name="regimes")).round(1)
```

`spreg_compat=True` reproduces spreg, which binarizes the caller's `W` and
instruments the lag model with $W x$ without its first column.

The same search on a 1000 × 1000 raster (four quadrant regimes, $n = 10^6$):

```{code-cell} ipython3
side = 1000
op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
rows, cols = np.indices((side, side))
truth = ((rows >= side // 2) * 2 + (cols >= side // 2)).ravel()
b = np.array([[1.0, 2.0], [3.0, -1.0], [-2.0, 0.5], [0.0, -2.0]])[truth]
xr = rng.normal(size=(op.n, 1))
yr = b[:, :1] + b[:, 1:] * xr + 0.5 * rng.normal(size=(op.n, 1))
coords = np.c_[rows.ravel(), cols.ravel()] / side

t0 = time.perf_counter()
sk = torchspreg.Skater_reg().fit(4, op, coords, {"reg": "OLS", "y": yr, "x": xr},
                                 quorum=10_000)
print(f"n = {op.n:,} in {time.perf_counter() - t0:.1f} s")
pd.crosstab(truth, sk.current_labels_, rownames=["true"], colnames=["found"]).map("{:,}".format)
```
