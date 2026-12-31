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
  order: 60
  summary: "A worked example: California housing"
---

# Spatial error model: California housing

The {term}`spatial error model` of {cite:t}`pace1997`, fitted to the data they
introduced: 20,640 California census block groups from the 1990 Census
{cite:p}`pace1999data`.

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
import numpy as np
import pandas as pd

import figstyle
import torchspreg
from torchspreg.datasets import california_housing

figstyle.use()

data = california_housing()  # downloads 537 kB once
summary = data.frame.describe().T
summary["count"] = summary["count"].astype(int)
figstyle.fixed(figstyle.counts(summary), *summary.columns[1:], decimals=2)
```

Values cluster in space: the coast from the Bay Area south is expensive; the
Central Valley and the north are not.

```{code-cell} ipython3
libpysal.examples.load_example("NCOVR")  # county outlines; downloads once
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
blocks = gpd.GeoDataFrame(
    {"y": data.y[:, 0]},
    geometry=gpd.points_from_xy(data.frame.longitude, data.frame.latitude),
    crs="EPSG:4326",
)
figstyle.choropleth(
    blocks, "y", label="Median house value (1990)",
    fmt=lambda v: rf"\${np.exp(v) / 1000:,.0f}k", crs="EPSG:3310",
    basemap=nat[nat.STATE_NAME == "California"], markersize=1.5, figsize=(7, 7),
);
```

## Model

The regression is the paper's equation (8):

$$
\begin{aligned}
\ln(\text{median value}_i) ={}& \beta_1 \\
&+ \beta_2\,\text{income}_i \\
&+ \beta_3\,\text{income}_i^2 \\
&+ \beta_4\,\text{income}_i^3 \\
&+ \beta_5 \ln(\text{median age}_i) \\
&+ \beta_6 \ln(\text{total rooms}_i / \text{population}_i) \\
&+ \beta_7 \ln(\text{bedrooms}_i / \text{population}_i) \\
&+ \beta_8 \ln(\text{population}_i / \text{households}_i) \\
&+ \beta_9 \ln(\text{households}_i) \\
&+ u_i
\end{aligned}
$$

Neighbouring block groups share unmeasured location effects, so their errors
are correlated. The spatial error model makes each error depend on its
neighbours':

$$
u = \lambda W u + \varepsilon, \qquad \varepsilon \sim N(0, \sigma^2 I),
$$

with log-likelihood

$$
\ell = -\tfrac{n}{2}\ln(2\pi\sigma^2) + \ln|I - \lambda W|
- \tfrac{1}{2\sigma^2}\,\lVert (I - \lambda W)(y - X\beta) \rVert^2 .
$$

The {term}`log-determinant` $\ln|I - \lambda W|$ is the expensive term; `method`
chooses how to compute it.

$W$ gives each block group weight $1/4$ on its {term}`4 nearest neighbours <k nearest neighbours>`, as the
paper's sparsity (0.019% non-zeros) implies; its equation 6, read literally,
would also keep every block group tied with the 4th. On the 0.01° grid such
ties are common, mostly between block groups at different locations; the paper
does not say how it broke them, so
{func}`~torchspreg.datasets.pace_barry_weights` uses row order.

## OLS: Table 1

```{code-cell} ipython3
X, y = data.X, data.y[:, 0]
beta = np.linalg.lstsq(X, y, rcond=None)[0]
e_ols = y - X @ beta
s2 = e_ols @ e_ols / (X.shape[0] - X.shape[1])
t = beta / np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
paper = data.table1[["ols_beta", "ols_t"]].set_axis(["beta", "t"], axis=1)
table = pd.concat({"here": pd.DataFrame({"beta": beta, "t": t}, index=data.names).round(4),
                   "Table 1": paper}, axis=1)
figstyle.fixed(table, decimals=4, max_decimals=4)
```

Identical to the published four decimals.

## Spatial error: Table 1

`torchspreg.ML_Error` has spreg's interface; `method="lu"` is exact, by sparse
LU factorization as in the paper:

```{code-cell} ipython3
t0 = time.perf_counter()
err = torchspreg.ML_Error(
    data.y, data.X[:, 1:], data.w, method="lu",
    name_y="ln(median value)", name_x=list(data.names[1:]),
    name_ds="California housing", name_w="4 nearest neighbours",
)
print(f"{time.perf_counter() - t0:.1f} s\n")
print(err.summary)
```

```{code-cell} ipython3
b = err.betas[:-1, 0]
paper = data.table1[["sar_beta", "sar_t"]].set_axis(["beta", "t"], axis=1)
table = pd.concat({"here": pd.DataFrame({"beta": b, "t": b / err.std_err[:-1]},
                                       index=data.names).round(4),
                   "Table 1": paper}, axis=1)
table.loc["lambda"] = [round(float(err.lam), 4), np.nan, data.alpha, np.nan]
figstyle.fixed(table, decimals=4, max_decimals=4)
```

$\hat\lambda = 0.857$ (paper: 0.854); tie order alone moves it between 0.845
and 0.857 ({ref}`benchmarks <results-california>`).
As in the paper, housing age changes sign, from positive under {term}`OLS`
($t = 33.6$) to negative ($t = -11.1$), and the spatial prediction
$\hat y = X\hat\beta + \hat\lambda W(y - X\hat\beta)$ (the paper's equation 4)
halves the median absolute error (paper: 0.2101 and 0.1084):

```{code-cell} ipython3
e_sar = y - (X @ b + float(err.lam) * (data.w.sparse @ (y - X @ b)))
figstyle.fixed(pd.DataFrame({"median |error|": [np.median(np.abs(e_ols)),
                                                 np.median(np.abs(e_sar))]},
                             index=["OLS", "spatial error"]), decimals=4)
```

## Matrix-free

`method="mc"` {cite:p}`barry1999` needs only products $Wv$, so it runs on a
GPU and at any $n$. `method="cheb"` {cite:p}`pace2004` is more accurate but
needs a symmetric neighbour relation, which nearest neighbours are not.

```{code-cell} ipython3
from torchspreg import SpatialError, as_operator

op = as_operator(data.w)  # device="mps" or "cuda" for a GPU
rows = {}
for method in ("lu", "mc"):
    t0 = time.perf_counter()
    fit = SpatialError(op, method=method).fit(data.y, data.X)
    rows[method] = {"seconds": time.perf_counter() - t0, "lambda": fit.spatial,
                    "se": fit.std_err[-1], "log-likelihood": fit.logll}
table = pd.DataFrame(rows).T
figstyle.fixed(figstyle.fixed(table, "seconds", "log-likelihood", decimals=1),
               "lambda", "se", decimals=5)
```

`"mc"` moves $\hat\lambda$ by a small fraction of its {term}`standard error`; its
log-likelihood is noisier, so use an exact method for likelihood-ratio tests.

## Beyond the paper: spatial lag

```{code-cell} ipython3
lag = torchspreg.ML_Lag(data.y, data.X[:, 1:], data.w, method="lu")
print(f"rho = {float(lag.rho):.4f}, log-likelihood {float(lag.logll):.2f} "
      f"(spatial error: {float(err.logll):.2f})")
```

The spatial error model fits better, with the same number of parameters.
