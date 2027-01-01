---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Quick start: a drop-in for spreg

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
A shorter version without spreg [runs in Colab](https://colab.research.google.com/github/jameshorine/torchspreg/blob/main/notebooks/quickstart.ipynb).
:::

`torchspreg.ML_Lag` and `torchspreg.ML_Error` take the same arguments as their
`spreg` counterparts and expose the same attributes and summary. With the exact
{term}`log-determinant` methods (`"full"`, `"lu"`, `"ord"`) they reproduce spreg.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
# spreg.ML_Error passes tol= to scipy's bounded minimizer
warnings.filterwarnings(
    "ignore",
    message="Method 'bounded' does not support relative tolerance",
    category=RuntimeWarning,
)
```

```{code-cell} ipython3
import contextlib
import io

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import spreg
from libpysal.graph import Graph

import figstyle
import torchspreg

figstyle.use()

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
y = gdf[["HOVAL"]].to_numpy()
x = gdf[["INC", "CRIME"]].to_numpy()
names = dict(name_y="HOVAL", name_x=["INC", "CRIME"], name_ds="columbus", name_w="queen")
```

The data are home values in the 49 neighbourhoods of Columbus, Ohio. Low values
cluster in the centre and high values on the east side: neighbours look alike,
and the spatial term models that dependence.

```{code-cell} ipython3
figstyle.choropleth(gdf, "HOVAL", label=r"Home value (\$1,000)", crs=None, figsize=(6, 5));
```

## Spatial lag

```{code-cell} ipython3
lag = torchspreg.ML_Lag(y, x, w, **names)
print(lag.summary)
```

The same model in spreg:

```{code-cell} ipython3
with contextlib.redirect_stdout(io.StringIO()):  # spreg prints its class name
    ref = spreg.ML_Lag(y, x, w.to_W(), **names)
figstyle.fixed(pd.DataFrame(
    {"spreg": ref.betas.ravel(), "torchspreg": lag.betas.ravel(),
     "spreg se": ref.std_err, "torchspreg se": lag.std_err},
    index=lag.name_x,
))
```

## Spatial error

```{code-cell} ipython3
err = torchspreg.ML_Error(y, x, w, **names)
with contextlib.redirect_stdout(io.StringIO()):
    ref_err = spreg.ML_Error(y, x, w.to_W(), **names)
figstyle.fixed(pd.DataFrame(
    {"torchspreg": [err.lam, err.logll], "spreg": [ref_err.lam, ref_err.logll]},
    index=["lambda", "log-likelihood"],
), decimals=6)
```

## Matrix-free methods

`method="cheb"` replaces the exact log-determinant with a {term}`Chebyshev <Chebyshev log-determinant>` expansion
that never forms an `n x n` matrix. On a small dataset the estimate is
indistinguishable from the exact one:

```{code-cell} ipython3
cheb = torchspreg.ML_Lag(y, x, w, method="cheb", **names)
print(f"rho: full {lag.rho:.5f}   cheb {cheb.rho:.5f}")
print(f"truncation bound at the estimate: {cheb.torch_fit.logdet_error_bound:.1e}")
```

## Next

To read coefficients, standard errors, fit statistics and residuals from any
model, see {doc}`results`.
