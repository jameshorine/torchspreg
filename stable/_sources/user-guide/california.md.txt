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

The spatial error model of {cite:t}`pace1997`, fitted to the data they
introduced: 20,640 California census block groups from the 1990 Census
{cite:p}`pace1999data`.

```{code-cell} ipython3
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import torchspreg
from torchspreg.datasets import california_housing

warnings.filterwarnings("ignore", category=FutureWarning)

data = california_housing()  # downloads 537 kB once
data.frame.describe().T.round(2)
```

Values cluster in space: the coast from the Bay Area south is expensive; the
Central Valley and the north are not.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6, 6.5))
sc = ax.scatter(data.frame.longitude, data.frame.latitude, c=data.y[:, 0], s=1)
fig.colorbar(sc, ax=ax, shrink=0.7, label="ln(median house value)")
ax.set(xlabel="longitude", ylabel="latitude", aspect="equal")
plt.show()
```

## Model

The regression is the paper's equation (8):

$$
\begin{aligned}
\ln(\text{median value}_i) ={}& \beta_1 + \beta_2\,\text{income}_i
  + \beta_3\,\text{income}_i^2 + \beta_4\,\text{income}_i^3
  + \beta_5 \ln(\text{median age}_i) \\
&+ \beta_6 \ln\frac{\text{total rooms}_i}{\text{population}_i}
  + \beta_7 \ln\frac{\text{bedrooms}_i}{\text{population}_i}
  + \beta_8 \ln\frac{\text{population}_i}{\text{households}_i}
  + \beta_9 \ln(\text{households}_i) + u_i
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

The log-determinant $\ln|I - \lambda W|$ is the expensive term; `method`
chooses how to compute it.

$W$ gives each block group weight $1/4$ on its 4 nearest neighbours, as the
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
pd.concat({"here": pd.DataFrame({"beta": beta, "t": t}, index=data.names).round(4),
           "Table 1": paper}, axis=1)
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
table
```

$\hat\lambda = 0.857$ (paper: 0.854); tie order alone moves it between 0.845
and 0.857 ([benchmarks](https://github.com/jameshorine/torchspreg/tree/main/benchmarks#california-housing)).
As in the paper, housing age changes sign, from positive under OLS
($t = 33.6$) to negative ($t = -11.1$), and the spatial prediction
$\hat y = X\hat\beta + \hat\lambda W(y - X\hat\beta)$ (the paper's equation 4)
halves the median absolute error (paper: 0.2101 and 0.1084):

```{code-cell} ipython3
e_sar = y - (X @ b + float(err.lam) * (data.w.sparse @ (y - X @ b)))
pd.Series({"OLS": np.median(np.abs(e_ols)), "spatial error": np.median(np.abs(e_sar))},
          name="median |error|").round(4)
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
pd.DataFrame(rows).T.round(5)
```

`"mc"` moves $\hat\lambda$ by a small fraction of its standard error; its
log-likelihood is noisier, so use an exact method for likelihood-ratio tests.

## Beyond the paper: spatial lag

```{code-cell} ipython3
lag = torchspreg.ML_Lag(data.y, data.X[:, 1:], data.w, method="lu")
print(f"rho = {float(lag.rho):.4f}, log-likelihood {float(lag.logll):.2f} "
      f"(spatial error: {float(err.logll):.2f})")
```

The spatial error model fits better, with the same number of parameters.
