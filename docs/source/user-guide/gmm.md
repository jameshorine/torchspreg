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
  order: 20
  summary: GMM lag, error and SARAR models, endogenous regressors
---

# GMM spatial models

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

The generalized moments estimators need no {term}`log-determinant`, so they are fast
at any $n$. Each class has spreg's name and interface.

| | KP98/99 {cite:p}`kelejian1998,kelejian1999` | Homoskedastic {cite:p}`drukker2013` | {term}`Heteroskedastic <heteroskedasticity>` {cite:p}`arraiz2010` |
|---|---|---|---|
| {term}`Spatial error <spatial error model>` | {class}`~torchspreg.GM_Error` | {class}`~torchspreg.GM_Error_Hom` | {class}`~torchspreg.GM_Error_Het` |
| ... with {term}`endogenous` $x$ | {class}`~torchspreg.GM_Endog_Error` | {class}`~torchspreg.GM_Endog_Error_Hom` | {class}`~torchspreg.GM_Endog_Error_Het` |
| ... and a {term}`spatial lag <spatial lag model>` (SARAR) | {class}`~torchspreg.GM_Combo` | {class}`~torchspreg.GM_Combo_Hom` | {class}`~torchspreg.GM_Combo_Het` |

{class}`~torchspreg.GMM_Error` reaches all nine through `estimator` (`"kp98"`,
`"hom"` or `"het"`), `yend` and `add_wy`, as in spreg. The `_Hom` models add
efficient weighting and a joint variance matrix of the betas and $\lambda$.
Each model has a `_Regimes` counterpart (e.g.
{class}`~torchspreg.GM_Error_Hom_Regimes`), all nine reached through
{class}`~torchspreg.GMM_Error_Regimes` or `GMM_Error(regimes=...)`.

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
import matplotlib.pyplot as plt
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

## Spatial error

```{code-cell} ipython3
het = torchspreg.GM_Error_Het(y, x, w, **names)
print(het.summary)
```

`GM_Error` assumes homoskedastic errors and, as in spreg, reports no standard
error for $\lambda$.

## Endogenous regressors and SARAR

Treat `CRIME` as endogenous, with distance to the CBD as its {term}`instrument`, then
add a spatial lag of `HOVAL` (instrumented by `W_INC` and `W_DISCBD`). All
five fits are compared with spreg's:

```{code-cell} ipython3
inc, crime, discbd = gdf[["INC"]].to_numpy(), gdf[["CRIME"]].to_numpy(), gdf[["DISCBD"]].to_numpy()
fits = {
    "GM_Error": ((y, x, w), {}),
    "GM_Error_Het": ((y, x, w), {}),
    "GM_Endog_Error_Hom": ((y, inc, crime, discbd, w), {}),
    "GM_Endog_Error_Het": ((y, inc, crime, discbd, w), {}),
    "GM_Combo_Het": ((y, inc, crime, discbd), {"w": w}),
}
rows = {}
for name, (args, kw) in fits.items():
    ours = getattr(torchspreg, name)(*args, **kw)
    spreg_args = [a.to_W() if a is w else a for a in args]
    with contextlib.redirect_stdout(io.StringIO()):
        theirs = getattr(spreg, name)(*spreg_args, **{k: v.to_W() for k, v in kw.items()})
    rows[name] = {"lambda": ours.betas[-1, 0],
                  "max |diff| betas vs spreg": np.abs(ours.betas - theirs.betas).max(),
                  "max |diff| std. errors": np.abs(ours.std_err - theirs.std_err).max()}
agree = pd.DataFrame(rows).T
diffs = ["max |diff| betas vs spreg", "max |diff| std. errors"]
figstyle.fixed(agree, "lambda").assign(**{c: agree[c].map("{:.1e}".format) for c in diffs})
```

## Spatial lag: GM_Lag and ML_Lag

{class}`~torchspreg.GM_Lag` estimates the spatial lag model by spatial
{term}`two-stage least squares <2SLS>` {cite:p}`kelejian1998`: $W y$ is instrumented by
$W X$ and $W^2 X$. It needs no log-determinant and no normality; {term}`ML <maximum likelihood>` is more
efficient when the errors are normal.

```{code-cell} ipython3
ml = torchspreg.ML_Lag(y, x, w, **names)
gm = torchspreg.GM_Lag(y, x, w=w, w_lags=2, **names)
figstyle.fixed(pd.DataFrame(
    {"ML_Lag": ml.betas[:, 0], "ML std. error": ml.std_err,
     "GM_Lag": gm.betas[:, 0], "GM std. error": gm.std_err},
    index=gm.name_z,
), decimals=3)
```

The estimates agree within one {term}`GM <GMM>` {term}`standard error`, and the IV standard errors
are larger, most for $\rho$. In the plot, each GM interval covers the ML
estimate and is the wider of the two (the constant is left out):

```{code-cell} ipython3
figstyle.coefficients(
    {"ML_Lag": (ml.betas[1:], ml.std_err[1:]), "GM_Lag": (gm.betas[1:], gm.std_err[1:])},
    names=gm.name_z[1:],
);
```

## Why heteroskedasticity matters

Simulate 100 samples of a spatial error model whose error variance grows with
$x^2$ ({doc}`simulation`), and fit both estimators to each:

```{code-cell} ipython3
op = RasterWeights(np.ones((40, 40), dtype=bool), contiguity="queen")
xs = dgp.make_x(0, op.n, mu=[0], varu=[1], method="normal")
u = dgp.make_heterror(dgp.make_error(1, op.n, reps=100), v=0.2 + 2 * xs**2)
Y = dgp.dgp_sperror(u, dgp.make_xb(xs, [1, 1]), op, lam=0.5).numpy()

t0 = time.perf_counter()
rows = {}
for name in ("GM_Error", "GM_Error_Het"):
    fits = [getattr(torchspreg, name)(Y[:, [r]], xs.numpy(), op) for r in range(Y.shape[1])]
    slope = np.array([f.betas[1, 0] for f in fits])
    rows[name] = {"mean slope": slope.mean(), "sd of slope": slope.std(ddof=1),
                  "mean std. error": np.mean([f.std_err[1] for f in fits]),
                  "mean lambda": np.mean([f.betas[-1, 0] for f in fits])}
print(f"200 fits in {time.perf_counter() - t0:.1f} s")
figstyle.fixed(pd.DataFrame(rows).T, decimals=3)
```

Both are unbiased (truth: slope 1, $\lambda = 0.5$). `GM_Error`'s standard
error is too small by 40%; `GM_Error_Het`'s matches the sampling spread. A
trustworthy standard error sits on top of the spread; `GM_Error`'s falls well
short:

```{code-cell} ipython3
tab = pd.DataFrame(rows).T
fig, ax = plt.subplots(figsize=(7, 2))
yy = np.arange(len(tab))[::-1]
ax.hlines(yy, tab["mean std. error"], tab["sd of slope"], color=figstyle.BASELINE, linewidth=2)
for i, (col, label) in enumerate([("sd of slope", "spread of the 100 slope estimates"),
                                  ("mean std. error", "reported standard error (mean)")]):
    ax.plot(tab[col], yy, "o", color=figstyle.CATEGORICAL[i], markersize=8,
            markeredgecolor=figstyle.SURFACE, markeredgewidth=1.2, label=label)
ax.set_yticks(yy, tab.index)
ax.tick_params(axis="y", labelcolor=figstyle.INK)
ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
xmax = 1.1 * tab[["sd of slope", "mean std. error"]].to_numpy().max()
ax.set(xlabel="standard error of the slope", xlim=(0, xmax), ylim=(-0.6, len(tab) - 0.4))
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, labelcolor=figstyle.INK);
```
