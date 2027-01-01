---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
guide:
  group: Cross-sectional models
  order: 30
  summary: Spatial Durbin models and impacts
---

# Spatial Durbin and impacts

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

The {term}`spatial Durbin model` adds spatial lags of the regressors to the
{term}`spatial lag model`:

$$
y = \rho W y + X\beta + W X\theta + \varepsilon .
$$

A change in regressor $r$ then moves $y$ by
$S_r = (I - \rho W)^{-1}(\beta_r I + \theta_r W)$, an $n \times n$ matrix. Its
average diagonal is the **direct** impact, its average row sum the **total**
impact, and the difference the **indirect** ({term}`spillover <direct impact>`) impact
{cite:p}`lesage2009`. torchspreg computes them without forming $S_r$.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import contextlib
import io
import time

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import spreg
from libpysal.graph import Graph

import figstyle
import torchspreg
from torchspreg import RasterWeights, dgp

figstyle.use()

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
y = gdf[["HOVAL"]].to_numpy()
x = gdf[["INC", "CRIME"]].to_numpy()
names = dict(name_y="HOVAL", name_x=["INC", "CRIME"], name_ds="columbus", name_w="queen")
```

## Fit

`slx_lags=1` makes {class}`~torchspreg.ML_Lag` a spatial Durbin model;
`spat_impacts="all"` reports impacts by every method:

```{code-cell} ipython3
sdm = torchspreg.ML_Lag(y, x, w, slx_lags=1, spat_impacts="all", **names)
print(sdm.summary)
```

The common factor test does not reject $\theta = -\rho\beta$, under which the
model reduces to a {term}`spatial error model`.

## Impact methods

The methods differ only in the average direct multiplier
$\operatorname{tr}\big((I - \rho W)^{-1}\big)/n$:

- `"simple"` sets it to 1;
- `"full"` computes it from eigenvalues at small $n$ and estimates it with
  stochastic traces at large $n$;
- `"power"` sums its series $\sum_p \rho^p \operatorname{tr}(W^p)/n$.

spreg forms the dense inverse for `"full"` and sparse powers of $W$ for
`"power"`; the multipliers agree:

```{code-cell} ipython3
with contextlib.redirect_stdout(io.StringIO()):
    ref = spreg.ML_Lag(y, x, w.to_W(), slx_lags=1, spat_impacts="all", **names)
sources = {"torchspreg": sdm.sp_multipliers, "spreg": ref.sp_multipliers}
mult = {(m, src): v for src, d in sources.items() for m, v in d.items()}
figstyle.fixed(pd.DataFrame(mult, index=["direct", "indirect", "total"]).T.sort_index(),
               decimals=3)
```

Each method's impacts are an {class}`~torchspreg.impacts.Impacts` in `sdm.impacts`.

## Durbin conventions and standard errors

spreg counts every effect of $WX$ as indirect. LeSage and Pace also count
the part on the diagonal, $\theta_r \operatorname{tr}\big(W(I - \rho
W)^{-1}\big)/n$, as direct: pass `durbin="lesage-pace"`. `draws` simulates
{term}`standard errors <standard error>` from the estimates' asymptotic distribution:

```{code-cell} ipython3
lp = torchspreg.ML_Lag(y, x, w, slx_lags=1, spat_impacts="full",
                       impacts_kw={"durbin": "lesage-pace", "draws": 1000}, **names)
fr = lp.impacts["full"].to_frame()
effects = ["Direct", "Indirect", "Total"]
figstyle.fixed(pd.concat({"spreg": sdm.impacts["full"].to_frame(),
                          "LeSage-Pace": fr[effects]}, axis=1), decimals=3)
```

Totals are the same under both conventions. The simulated standard errors
(LeSage-Pace):

```{code-cell} ipython3
figstyle.fixed(fr[[f"SE {k}" for k in effects]].set_axis(effects, axis=1), decimals=3)
```

With 95% intervals from the draws, only CRIME's direct impact is clearly
below zero; every indirect (spillover) interval spans zero.

```{code-cell} ipython3
figstyle.coefficients(
    {k: (fr[k], fr[f"SE {k}"]) for k in effects},
    names=list(fr.index), title="Impacts on HOVAL (LeSage-Pace)");
```

## At raster scale

A spatial Durbin process on a 200 × 200 {term}`raster` ({doc}`simulation`), fitted
with the {term}`matrix-free` {term}`Chebyshev log-determinant`. The impacts reuse its trace
estimates:

```{code-cell} ipython3
op = RasterWeights(np.ones((200, 200), dtype=bool), contiguity="queen")
beta, theta, rho = np.array([2.0, -1.0]), np.array([0.5, -0.5]), 0.6
xs = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
wxg = dgp.make_wxg(dgp.make_wx(xs, op), theta)
ys = dgp.dgp_spdurbin(dgp.make_error(1, op.n), dgp.make_xb(xs, [1, *beta]), wxg, op, rho=rho)

t0 = time.perf_counter()
big = torchspreg.ML_Lag(ys.numpy(), xs.numpy(), op, slx_lags=1, method="cheb",
                        spat_impacts="full", impacts_kw={"durbin": "lesage-pace"},
                        name_x=["x1", "x2"])
print(f"n = {op.n:,} in {time.perf_counter() - t0:.1f} s")
impacts = big.impacts["full"].to_frame()
impacts["true total"] = (beta + theta) / (1 - rho)
figstyle.fixed(impacts, decimals=3)
```
