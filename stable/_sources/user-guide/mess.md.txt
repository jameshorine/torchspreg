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
  order: 35
  summary: "Matrix exponential spatial specification (MESS): no log-determinant"
---

# Matrix exponential spatial specification

The {term}`MESS` {cite:p}`lesage2007` replaces the $I - \rho W$ of the
{term}`spatial lag model` with a matrix exponential:

$$
e^{\alpha W} y = X\beta + \varepsilon, \qquad
e^{\alpha W} = \sum_{p \ge 0} \frac{\alpha^p}{p!} W^p .
$$

| | Spatial lag | MESS |
|---|---|---|
| Transform of $y$ | $I - \rho W$ | $e^{\alpha W}$ |
| Positive spatial dependence | $\rho > 0$ | $\alpha < 0$ |
| Allowed values | $\lvert\rho\rvert < 1$ | any $\alpha$ |
| {term}`Log-determinant <log-determinant>` | computed or approximated | $\alpha \operatorname{tr}(W) = 0$ |
| Influence of $p$-th order neighbours | $\rho^p$ | $(-\alpha)^p / p!$ |

With {term}`row-standardized` weights, $\rho = 1 - e^{\alpha}$ gives the two
transforms the same row sums. The models are not nested: the influence of
distant neighbours fades geometrically in one and faster than geometrically
in the other.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import math

import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.graph import Graph

import figstyle
import torchspreg
from torchspreg import RasterWeights, dgp

figstyle.use()

p, rho = np.arange(0, 11), 0.7
alpha = math.log(1 - rho)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(p, rho**p, marker="o", label="spatial lag")
ax.plot(p, [(-alpha) ** i / math.factorial(i) for i in p], marker="s", label="MESS")
ax.set(title=f"Influence of p-th order neighbours, ρ = {rho}, α = {alpha:.2f}",
       xlabel="order p", ylabel="weight on $W^p$")
ax.legend();
```

## Fit

{class}`~torchspreg.ML_MESS` takes the arguments of
{class}`~torchspreg.ML_Lag`, without the log-determinant options:

```{code-cell} ipython3
gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
y = gdf[["HOVAL"]].to_numpy()
x = gdf[["INC", "CRIME"]].to_numpy()
names = dict(name_y="HOVAL", name_x=["INC", "CRIME"], name_ds="columbus", name_w="queen")

mess = torchspreg.ML_MESS(y, x, w, **names)
print(mess.summary)
```

The spatial lag model tells the same story here. Both have the same number of
parameters, so their log likelihoods can be compared directly:

```{code-cell} ipython3
lag = torchspreg.ML_Lag(y, x, w, spat_impacts="full", **names)
figstyle.fixed(pd.DataFrame(
    {m.__class__.__name__: [m.rho, m.logll, m.aic] for m in (mess, lag)},
    index=["rho (MESS: 1 − exp(α))", "log likelihood", "AIC"]), decimals=3)
```

## Impacts

A change in regressor $r$ moves $y$ by $S_r = e^{-\alpha W}\beta_r$: the
average diagonal is the {term}`direct impact` and the average row sum the total
impact, $e^{-\alpha}\beta_r$ for row-standardized weights.
{func}`~torchspreg.mess_impacts` computes them from
$\operatorname{tr}(W^p)/n$, without forming $S_r$. `draws` adds simulated
{term}`standard errors <standard error>`:

```{code-cell} ipython3
mess = torchspreg.ML_MESS(y, x, w, impacts_kw={"draws": 1000}, **names)
figstyle.fixed(mess.impacts["full"].to_frame(), decimals=3)
```

`slx_lags=1` adds $WX$. Its diagonal part counts as direct
(`durbin="lesage-pace"` in {doc}`durbin`).

## Without a log-determinant

The likelihood is maximal where the sum of squared residuals of
$e^{\alpha W}y$ on $X$ is minimal. Around a given $\alpha$, that sum is a
polynomial whose coefficients take a few products with $W$. The likelihood can
have two maxima when $X$ includes $WX$, so the search covers
$-5 \le \alpha \le 5$ before it refines the best point, and goes further if
that lies at the edge. The {term}`standard errors <standard error>`
{cite:p}`debarsy2015` need only $\operatorname{tr}(W^2)$ and
$\operatorname{tr}(W'W)$, which are exact for sparse and {term}`raster`
weights. So the whole fit is {term}`matrix-free` with nothing approximated by
random {term}`probes <probe>`, unlike the large-$n$ methods of the spatial lag
model.

{class}`~torchspreg.SpatialMESS` is the fit without the summary. On a
simulated 100 × 100 raster it recovers the parameters:

```{code-cell} ipython3
op = RasterWeights(np.ones((100, 100), dtype=bool), contiguity="queen")  # device="mps", "cuda"
beta, rho = [1.0, 2.0, -1.0], 0.7
xs = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
ys = dgp.dgp_mess(dgp.make_error(1, op.n), dgp.make_xb(xs, beta), op, rho=rho)

fit = torchspreg.SpatialMESS(op).fit(ys, np.column_stack([np.ones(op.n), xs]))
figstyle.fixed(pd.DataFrame(
    {"estimate": fit.betas.ravel(), "standard error": fit.std_err,
     "truth": [*beta, math.log(1 - rho)]},
    index=["const", "x1", "x2", "alpha"]), decimals=3)
```

{meth}`SpatialMESS.log_likelihood <torchspreg.SpatialMESS.log_likelihood>` is
differentiable in every parameter, for use as a loss ({doc}`differentiable`).
