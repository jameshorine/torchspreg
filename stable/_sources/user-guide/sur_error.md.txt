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
  order: 90
  summary: Spatial error SUR by GM and ML
---

# Spatial error SUR

Each equation of a {term}`SUR` system gets a spatially autoregressive error,
$y_g = X_g \beta_g + u_g$, $u_g = \lambda_g W u_g + \varepsilon_g$, with
$E[\varepsilon_g \varepsilon_h'] = \sigma_{gh} I$
{cite:p}`anselin1988,anselin2016sur`. Both classes mirror `spreg.sur_error`:

| Class | $\lambda_g$ | $\beta$ | Tests |
|---|---|---|---|
| {class}`~torchspreg.SURerrorGM` | KP moments of each equation's {term}`OLS` residuals {cite:p}`kelejian1999` | one FGLS step on filtered data | {term}`Chow <Chow test>` between equations |
| {class}`~torchspreg.SURerrorML` | {term}`ML <maximum likelihood>`, alternating with FGLS | FGLS | LR on $\Sigma$ and on the $\lambda_g$; with `vm`, Wald tests on the $\lambda_g$ |

One Gram matrix of $[X_g, y_g, W X_g, W y_g]$ makes every filtered cross
product and $\Sigma(\lambda)$ a small matrix product. One {term}`log-determinant`
object serves all $\lambda_g$: sparse LU by default (as spreg), or `"cheb"`
and `"mc"` for large $n$. The `vm` traces are dense for $n \le 5000$, else
log-determinant derivatives and {term}`Hutchinson <Hutchinson estimator>` {term}`probes <probe>` shared by the equations.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: the contiguity graph has islands; each fit warns about them.
import warnings

warnings.filterwarnings("ignore")
```

```{code-cell} ipython3

import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.graph import Graph

import figstyle
import torchspreg

figstyle.use()

libpysal.examples.load_example("NCOVR")
gdf = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
ys, xs = ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]]
```

## ML

```{code-cell} ipython3
ml = torchspreg.SURerrorML(
    ys, xs, w, df=gdf, vm=True, spat_diag=True, name_ds="NCOVR", name_w="queen"
)
print(ml.summary)
```

`LR test on lambda` compares with the non-spatial SUR; the `lambda` row of the
Chow tests asks whether $\lambda_1 = \lambda_2$.

The 1990 residuals $u$ come in regional clusters of one colour; after the
filter $\varepsilon = u - \lambda W u$ the colours mix more:

```{code-cell} ipython3
u = ml.bigE[:, 1]
eps = u - ml.lamsur[1, 0] * (w.sparse @ u)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
figstyle.diverging_map(gdf, u, label="1990 residual", title="Residual $u$", ax=axes[0])
axes[0].get_legend().remove()
figstyle.diverging_map(gdf, eps, label="1990 residual",
                       title=r"Filtered $\varepsilon = u - \lambda W u$", ax=axes[1]);
```

## GM

```{code-cell} ipython3
gm = torchspreg.SURerrorGM(ys, xs, w, df=gdf)
figstyle.fixed(pd.DataFrame(
    {"GM": gm.lamsur.ravel(), "ML": ml.lamsur.ravel()},
    index=["lambda_1", "lambda_2"],
), decimals=4)
```

## Notes

- spreg's ML stops when an iteration changes the log likelihood by at most
  `epsilon`; on NCOVR its $\lambda$ are about $2 \times 10^{-7}$ from the joint
  optimum. `method="lu"` follows spreg's steps; `"ord"`, `"cheb"` and `"mc"`
  use the exact gradient.
- With `regimes`, spreg's per-equation ML starts fail (its `errllik` is
  $-\infty$). torchspreg fits each equation; `spreg_compat=True` reproduces
  spreg.
- `method="cheb"` with three equations on a $10^6$-cell {term}`raster` runs in the
  scale benchmarks (`benchmarks/scale/test_sur.py`), on the CPU, on {term}`MPS`
  and on {term}`CUDA` (a T4, [#228](https://github.com/jameshorine/torchspreg/issues/228)).
