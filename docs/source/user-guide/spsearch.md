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
  order: 50
  summary: Choosing a model by a sequence of tests
---

# Specification search

Five strategies {cite:p}`anselin2024spsearch` choose a spatial model from
tests, as `spreg.spsearch` does:

| Function | Starts from | Decides by | Labels |
|---|---|---|---|
| {func}`~torchspreg.stge_classic` | OLS | LM tests, then AK test of GM_Lag {cite:p}`florax2003` | OLS, LAG, ERROR, SARSAR (+ `r`, `_BR`/`_Br`, `_Nr`) |
| {func}`~torchspreg.stge_kb` | OLS | Koley-Bera tests {cite:p}`koley2024` | OLS, LAG, SLX, SDM |
| {func}`~torchspreg.stge_pre` | OLS | Koley-Bera pre-test for SLX, then as classic | ... and SLX, SDM, SLX-ERR, GNS |
| {func}`~torchspreg.gets_gns` | GNS (GMM) | z tests, common factor test | OLS to GNS |
| {func}`~torchspreg.gets_sdm` | SDM (GM_Lag) | z, common factor, AK and LM error tests | OLS to GNS |

Each returns spreg's label and the final model. Every fit and test is the
matrix-free torchspreg counterpart, so a search runs at raster scale.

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

import torchspreg
from torchspreg import RasterWeights, dgp

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)  # in spreg

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=True).transform("r")
y = gdf[["CRIME"]].to_numpy()
x = gdf[["INC", "HOVAL"]].to_numpy()
names = dict(name_y="CRIME", name_x=["INC", "HOVAL"], name_ds="columbus", name_w="rook")
```

## Same labels as spreg

```{code-cell} ipython3
strategies = ["stge_classic", "stge_kb", "stge_pre", "gets_gns", "gets_sdm"]
rows = {}
for p in (0.01, 0.05):
    for f in strategies:
        ours, _ = getattr(torchspreg, f)(y, x, w, p_value=p, mprint=False)
        with contextlib.redirect_stdout(io.StringIO()):
            theirs, _ = getattr(spreg, f)(y, x, w.to_W(), p_value=p, mprint=False)
        rows[(f, p)] = {"torchspreg": ours, "spreg": theirs}
pd.DataFrame(rows).T.unstack()
```

`mprint=True` (the default) prints the label and the final model's summary:

```{code-cell} ipython3
result, finreg = torchspreg.stge_classic(y, x, w, **names)
```

## At raster scale

Spatial lag (SAR), spatial error (SEM) and SARAR processes on a 300 × 300 rook
raster ({doc}`simulation`), each searched by `stge_classic`:

```{code-cell} ipython3
op = RasterWeights(np.ones((300, 300), dtype=bool), contiguity="rook")
xs = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
xb = dgp.make_xb(xs, [1.0, 2.0, -1.0])
u = dgp.make_error(1, op.n)
processes = {
    "SAR": dgp.dgp_lag(u, xb, op, rho=0.4),
    "SEM": dgp.dgp_sperror(u, xb, op, lam=0.4),
    "SARAR": dgp.dgp_lagerr(u, xb, op, rho=0.4, lam=0.4),
}
rows = {}
for name, ys in processes.items():
    t0 = time.perf_counter()
    label, reg = torchspreg.stge_classic(ys.numpy(), xs.numpy(), op, mprint=False)
    rows[name] = {"label": label, "model": type(reg).__name__,
                  "spatial parameters": np.round(reg.betas[3:, 0], 3),
                  "seconds": round(time.perf_counter() - t0, 2)}
print(f"n = {op.n:,}")
pd.DataFrame(rows).T
```

At large $n$ the robust LM tests have power against both alternatives, so a
SAR process can end at `LAG_BR` (both robust tests significant, AK test not)
rather than `LAGr`.

## Options

- `estimator="ml"` estimates the final LAG, SDM, ERROR and SLX-Error models by
  {class}`~torchspreg.ML_Lag` and {class}`~torchspreg.ML_Error`; the search,
  SARSAR and GNS stay GM. Pass `ml_kwargs={"method": "cheb"}` at large $n$.
- `robust` and `sig2n_k` are accepted and ignored, as in spreg;
  `forward_robust=True` passes them to OLS and GM_Lag.
- `device` and `dtype` place every fit.

```{code-cell} ipython3
label, ml = torchspreg.stge_classic(processes["SAR"].numpy(), xs.numpy(), op,
                                    mprint=False, estimator="ml",
                                    ml_kwargs={"method": "cheb"})
label, type(ml).__name__, round(float(ml.rho), 3)
```
