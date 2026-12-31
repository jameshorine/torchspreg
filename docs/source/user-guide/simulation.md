---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
guide:
  group: Scale and simulation
  order: 130
  summary: Simulating spatial data
---

# Simulating spatial data

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

{mod}`torchspreg.dgp` has the functions of `spreg.dgp`, with the same names,
arguments and defaults. They return torch tensors, run on the device of the
weights, simulate many replications at once, and never form an $n \times n$
matrix, so they work at {term}`raster` scale.

| Model | $y$ | Function |
|---|---|---|
| {term}`OLS` | $X\beta + u$ | {func}`~torchspreg.dgp.dgp_ols` |
| {term}`SLX` | $X\beta + WX\gamma + u$ | {func}`~torchspreg.dgp.dgp_slx` |
| {term}`Spatial error <spatial error model>` | $X\beta + (I - \lambda W)^{-1} u$ | {func}`~torchspreg.dgp.dgp_sperror` |
| {term}`Spatial lag <spatial lag model>` | $(I - \rho W)^{-1}(X\beta + u)$ | {func}`~torchspreg.dgp.dgp_lag` |
| Spatial {term}`Durbin <spatial Durbin model>` | $(I - \rho W)^{-1}(X\beta + WX\gamma + u)$ | {func}`~torchspreg.dgp.dgp_spdurbin` |
| SARAR | $(I - \rho W)^{-1}(X\beta + (I - \lambda W)^{-1} u)$ | {func}`~torchspreg.dgp.dgp_lagerr` |
| General nesting | $(I - \rho W)^{-1}(X\beta + WX\gamma + (I - \lambda W)^{-1} u)$ | {func}`~torchspreg.dgp.dgp_gns` |
| {doc}`MESS <mess>` {cite:p}`lesage2007` | $e^{-\alpha W}(X\beta + u)$, $\alpha = \ln(1 - \rho)$ | {func}`~torchspreg.dgp.dgp_mess` |

The error models also take `model="ma"`: $u + \lambda W u$.

## Same draws as spreg

With a NumPy generator, the draws are spreg's, so the data match `spreg.dgp`:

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
import spreg.dgp
import torch
from libpysal.graph import Graph

import figstyle
from torchspreg import RasterWeights, SpatialLag, dgp

figstyle.use()

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")


def simulate(mod, w, seed=12345):
    rng = np.random.default_rng(seed)
    x = mod.make_x(rng, w.n, mu=[0], varu=[6], method="uniform")
    u = mod.make_error(rng, w.n, varu=1)
    return mod.dgp_lag(u, mod.make_xb(x, [1, 2]), w, rho=0.5)


y = simulate(dgp, w)
y_spreg = simulate(spreg.dgp, w.to_W())
print(type(y), tuple(y.shape), f"max |difference|: {np.abs(y.numpy() - y_spreg).max():.1e}")
```

An integer seed (or a `torch.Generator`) draws from the same distributions
but not spreg's stream. Draws are made on the CPU, so every device gets the
same data.

## Replications at once

`reps` gives an $(n, R)$ batch of errors, and every `dgp_*` function treats
its columns as replications. Here are 200 samples of a spatial lag model on a
100 × 100 raster:

```{code-cell} ipython3
op = RasterWeights(np.ones((100, 100), dtype=bool), contiguity="rook")  # device="mps", "cuda"
n, R, rho, beta = op.n, 200, 0.6, [1.0, 2.0, -1.0]

t0 = time.perf_counter()
x = dgp.make_x(0, n, mu=[0, 0], varu=[1, 1], method="normal")
u = dgp.make_error(1, n, reps=R)
Y = dgp.dgp_lag(u, dgp.make_xb(x, beta), op, rho=rho)
print(f"{tuple(Y.shape)} in {time.perf_counter() - t0:.2f} s")
```

What the spatial term does: the error process $(I - \lambda W)^{-1} u$ on
the first draw of $u$, for four values of $\lambda$, each scaled to unit
standard deviation. The larger $\lambda$, the larger the patches of
similar values:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
for ax, lam in zip(axes, [0, 0.6, 0.9, 0.99], strict=True):
    e = dgp.dgp_errproc(u[:, :1], op, lam=lam)[:, 0].numpy()
    im = figstyle.raster(ax, op.unflatten(e / e.std()), label="", title=f"λ = {lam}",
                         signed=True, vmin=-3, vmax=3, colorbar=False)
figstyle.colorbar_for(im, axes, label="standard deviations");
```

OLS on all 200 samples is one least-squares solve. It ignores $\rho$, so
its slopes are biased:

```{code-cell} ipython3
X = torch.column_stack([torch.ones(n, dtype=x.dtype), x])
b = torch.linalg.lstsq(X, Y).solution
pd.DataFrame({"mean OLS estimate": b[1:].mean(1).numpy(), "truth": beta[1:]},
             index=["x1", "x2"]).pipe(figstyle.fixed, decimals=3)
```

Every one of the 200 samples misses, in the same direction:

```{code-cell} ipython3
err = {f"x{j}": (b[j] - beta[j]).numpy() for j in (1, 2)}
edges = np.histogram_bin_edges(np.concatenate([*err.values(), [0]]), bins=40)
fig, ax = plt.subplots(figsize=(8, 3.2))
for name, e in err.items():
    ax.hist(e, bins=edges, label=f"slope of {name}", edgecolor=figstyle.SURFACE,
            linewidth=0.6)
ax.axvline(0, color=figstyle.INK, linewidth=1.5, linestyle="--")
ax.annotate("truth", (0, 1), xycoords=("data", "axes fraction"),
            xytext=(4, -12), textcoords="offset points", fontsize=9)
ax.set(title=f"OLS estimate − truth, {R} samples", xlabel="estimate − truth",
       ylabel="samples")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right");
```

The spatial lag model recovers them:

```{code-cell} ipython3
fit = SpatialLag(op).fit(Y[:, 0].numpy(), X.numpy())
pd.DataFrame({"estimate": fit.betas.ravel(), "truth": [*beta, rho]},
             index=["const", "x1", "x2", "rho"]).pipe(figstyle.fixed, decimals=3)
```

## MESS at a million cells

The matrix exponential is applied by a Taylor series in products $Wv$:

```{code-cell} ipython3
big = RasterWeights(np.ones((1000, 1000), dtype=bool), contiguity="rook")
t0 = time.perf_counter()
xb = dgp.make_xb(dgp.make_x(0, big.n, mu=[0], varu=[1], method="normal"), [1, 2])
y = dgp.dgp_mess(dgp.make_error(1, big.n), xb, big, rho=0.5)
print(f"n = {big.n:,} in {time.perf_counter() - t0:.2f} s")
```

## Heteroskedastic and binary outcomes

{func}`~torchspreg.dgp.make_vmult` and
{func}`~torchspreg.dgp.make_heterror` scale the errors
({doc}`gmm` uses them). {func}`~torchspreg.dgp.make_bin` and
{func}`~torchspreg.dgp.dgp_probit` threshold at the sample mean, as spreg
does, not at 0.
