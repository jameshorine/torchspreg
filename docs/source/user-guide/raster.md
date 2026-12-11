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
  order: 120
  summary: Millions of raster cells, GPUs
---

# Raster scale

`RasterWeights` represents {term}`row-standardized` {term}`rook <rook contiguity>` or {term}`queen contiguity` on a grid as
a {term}`stencil`, so no {term}`weights matrix` is stored. Combined with the {term}`matrix-free`
{term}`Chebyshev log-determinant`, {term}`ML <maximum likelihood>` estimation scales to millions of cells.

```{code-cell} ipython3
import time

import numpy as np
import pandas as pd
import torch

import figstyle
from torchspreg import RasterWeights, SpatialLag, resolvent

figstyle.use()
rng = np.random.default_rng(42)
side = 300
mask = rng.random((side, side)) > 0.03           # 3% nodata cells
op = RasterWeights(mask, contiguity="queen")
n = op.n
print(op, f"isolates={op.n_isolates}, components={op.n_unit}")
```

Simulate $y = \rho W y + X\beta + \varepsilon$ with $\rho = 0.6$. The resolvent
$(I - \rho W)^{-1}$ is applied matrix-free:

```{code-cell} ipython3
X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
beta, rho = np.array([1.0, 2.0, -1.0]), 0.6
y = resolvent(op, rho, torch.from_numpy(X @ beta + rng.standard_normal(n))).numpy()
```

```{code-cell} ipython3
t0 = time.perf_counter()
fit = SpatialLag(op, method="cheb").fit(y, X)
print(f"n = {n:,}   fitted in {time.perf_counter() - t0:.2f}s")
print("log-det truncation bound:", f"{fit.logdet_error_bound:.1e}")
print("trace method:", fit.traces.how, f"(t3 Monte Carlo s.e. {fit.traces.t3_se:.2f})")
estimates = pd.DataFrame({"estimate": fit.betas.ravel(), "s.e.": fit.std_err,
                          "truth": np.r_[beta, rho]}, index=["const", "x1", "x2", "rho"])
figstyle.fixed(estimates, decimals=4)
```

The {term}`log-determinant` is estimated from random {term}`probes <probe>`. Refitting with
different probe seeds moves $\hat\rho$ by a small fraction of its standard
error, so the Monte Carlo noise does not affect inference:

```{code-cell} ipython3
rhos = [SpatialLag(op, method="cheb", seed=s).fit(y, X).spatial for s in range(4)]
print(f"spread / s.e. = {np.ptp(rhos) / fit.std_err[-1]:.3f}")
seeds = pd.DataFrame({"rho-hat": rhos}).rename_axis("probe seed")
figstyle.fixed(seeds, decimals=5)
```

## Observation-level impacts

`i_multipliers` gives each cell's {term}`direct effect <direct impact>` and its effects of and on its
neighbours (`spreg.sputils.i_multipliers`) without the dense inverse: two
resolvent solves for the sums and a probed diagonal. Cells next to nodata or
the edge have fewer neighbours, so they keep more of their own effect:

```{code-cell} ipython3
import matplotlib.pyplot as plt

from torchspreg import i_multipliers

t0 = time.perf_counter()
imp = i_multipliers(op, fit.spatial)
print(f"{time.perf_counter() - t0:.2f}s, diagonal by", imp.attrs["diag"],
      f"(distance {imp.attrs['distance']})")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, col, title in zip(axes, ["Direct", "EonNbrs"],
                          ["Direct effect", "Effect on neighbours"], strict=True):
    grid = np.full(mask.shape, np.nan)
    grid[mask] = imp[col]
    figstyle.raster(ax, grid[:60, :60], label="multiplier", title=title)
```

## From an xarray raster

`RasterWeights.from_dataarray` drops nodata cells with the same rule as
`libpysal.graph.Graph.build_raster_contiguity`, and orders observations the
same way:

```{code-cell} ipython3
import xarray as xr

da = xr.DataArray(
    np.where(mask, y.reshape(-1)[0], -9999.0)[:50, :60],
    dims=("y", "x"),
    coords={"y": np.arange(50.0)[::-1], "x": np.arange(60.0)},
    attrs={"nodata": -9999.0},
)
op_xr = RasterWeights.from_dataarray(da, contiguity="queen")
op_xr
```

## On a GPU

Pass `device="cuda"` or `device="mps"`. On Apple silicon the `n`-length work
runs in {term}`float32 <dtype>`, because Metal has no float64. The likelihood search and
information matrix still use float64 on the CPU.

On CUDA, `dtype=torch.float32` halves GPU memory: one `"cheb"` lag fit at 10⁷
cells peaked at 4.7 GiB in float32 and 9.3 GiB in float64, with the same
$\hat\rho$ to five decimals (preliminary, on a T4:
[#228](https://github.com/jameshorine/torchspreg/issues/228)).

```python
op_gpu = RasterWeights(mask, contiguity="queen", device="mps")
fit_gpu = SpatialLag(op_gpu, method="cheb").fit(y, X)
```
