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
  order: 10
  summary: OLS, LM and Moran diagnostics, robust standard errors
---

# OLS with spatial diagnostics

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

`torchspreg.OLS` is `spreg.OLS`: same arguments, attributes and report. The
spatial diagnostics are {term}`matrix-free`, so they also run on a {term}`raster` with
millions of cells.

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
import warnings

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
y, x = gdf[["HOVAL"]], gdf[["INC", "CRIME"]]
names = dict(name_ds="columbus", name_w="queen")
```

## Diagnostics

`spat_diag=True` adds the {term}`LM tests <LM test>` {cite:p}`anselin1996`; `moran=True` adds
{term}`Moran's I` of the residuals.

```{code-cell} ipython3
reg = torchspreg.OLS(y, x, w, spat_diag=True, moran=True, **names)
print(reg.summary)
```

Moran's I finds residual autocorrelation ($p = 0.02$). On the map, negative
residuals (blue) cluster in the south and west, positive ones (red) in the
north and east:

```{code-cell} ipython3
figstyle.diverging_map(gdf, reg.u.ravel(), label="OLS residual", crs=None, figsize=(6, 5));
```

Of the robust tests, only the error test comes near significance, so a
{term}`spatial error model` is the next step ({doc}`gmm`).

The tests are attributes, as in spreg:

```{code-cell} ipython3
with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
    warnings.simplefilter("ignore")  # spreg's condition number warns on complex eigenvalues
    ref = spreg.OLS(y.to_numpy(), x.to_numpy(), w.to_W(), spat_diag=True)
tests = ["lm_error", "lm_lag", "rlm_error", "rlm_lag", "lm_sarma"]
figstyle.fixed(pd.DataFrame({"torchspreg": [getattr(reg, t)[0] for t in tests],
                            "spreg": [getattr(ref, t)[0] for t in tests]}, index=tests),
               decimals=3)
```

## Robust standard errors

`robust="white"` is {term}`heteroskedasticity`-robust. `robust="hac"` is also robust
to spatial correlation {cite:p}`kelejian2007`; it needs kernel weights with
a unit diagonal:

```{code-cell} ipython3
gwk = Graph.build_kernel(gdf.centroid, kernel="triangular", k=5).assign_self_weight(1)
white = torchspreg.OLS(y, x, robust="white")
hac = torchspreg.OLS(y, x, robust="hac", gwk=gwk)
figstyle.fixed(pd.DataFrame({"OLS": reg.std_err, "White": white.std_err, "HAC": hac.std_err},
                            index=reg.name_x))
```

The three fits share their estimates and differ only in interval width, here
by little (the constant is left out so the slopes are readable):

```{code-cell} ipython3
figstyle.coefficients(
    {label: (fit.betas[1:], fit.std_err[1:])
     for label, fit in {"OLS": reg, "White": white, "HAC": hac}.items()},
    names=reg.name_x[1:],
);
```

## At raster scale

A spatial error process on a 500 × 500 {term}`queen <queen contiguity>` raster, simulated with
{mod}`torchspreg.dgp` ({doc}`simulation`):

```{code-cell} ipython3
op = RasterWeights(np.ones((500, 500), dtype=bool), contiguity="queen")
xs = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
ys = dgp.dgp_sperror(dgp.make_error(1, op.n), dgp.make_xb(xs, [1, 2, -1]), op, lam=0.3)

t0 = time.perf_counter()
big = torchspreg.OLS(ys.numpy(), xs.numpy(), op, spat_diag=True, moran=True)
print(f"n = {op.n:,} in {time.perf_counter() - t0:.2f} s")
lm_names = {"lm_error": "LM error", "lm_lag": "LM lag", "rlm_error": "robust LM error",
            "rlm_lag": "robust LM lag", "lm_sarma": "LM SARMA"}
lm = pd.DataFrame([getattr(big, t) for t in tests],
                  index=[lm_names[t] for t in tests], columns=["statistic", "p"])
figstyle.with_p(figstyle.fixed(lm, "statistic", decimals=2))
```

The robust tests pick the true model: error, not lag.
