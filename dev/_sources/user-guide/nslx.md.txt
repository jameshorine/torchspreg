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
  order: 40
  summary: Nonlinear SLX with distance-decay weights
---

# Nonlinear SLX

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

The nonlinear {term}`SLX` model lags regressors with weights that decay with distance
at an estimated rate $\alpha$ {cite:p}`halleckvega2015`:

$$
y = X\beta + \sum_i W(\alpha_i) x_i + \varepsilon, \qquad
W(\alpha)_{ij} = e^{-\alpha d_{ij}} \ \text{or}\ (1 - d_{ij})^{\alpha},
$$

where $d_{ij}$ is the distance to each of the $k$ {term}`nearest neighbours <k nearest neighbours>` divided
by the largest. {class}`~torchspreg.NSLX` builds the neighbour graph once and
recomputes the $nk$ weights on the device at each step; nothing $n \times n$
is formed.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import time
import warnings

import numpy as np
import pandas as pd
import spreg

import figstyle
import torchspreg
from torchspreg.nslx import fit_nslx, nslx_weights



def simulate(n, alpha=3.0, k=8, seed=0):
    rng = np.random.default_rng(seed)
    coords, x = rng.uniform(size=(n, 2)), rng.standard_normal((n, 2))
    w = nslx_weights(coords, k).to_csr()
    w.data = np.exp(-alpha * w.data)
    y = 1 + x @ [1.0, -1.0] + w @ x[:, 1] + rng.standard_normal(n)
    return y, x, coords


y, x, coords = simulate(2000)
```

## Fit

`params` gives `(k, distance_upper_bound, transform)` for all lagged
variables or one tuple each; `slx_vars` picks the variables:

```{code-cell} ipython3
kw = dict(params=[(8, np.inf, "exponential")], slx_vars=[False, True])
reg = torchspreg.NSLX(y, x, coords, **kw)
print(reg.summary)
```

## Comparison with spreg

The coefficients agree with spreg's. The {term}`standard errors <standard error>` do not: torchspreg
uses the Gauss-Newton covariance from the exact Jacobian, while spreg's
analytic gradient is wrong. `spreg_compat=True` reproduces spreg's matrix:

```{code-cell} ipython3
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ref = spreg.NSLX(y, x, coords, **kw)
compat = torchspreg.NSLX(y, x, coords, spreg_compat=True, **kw)
print(f"betas: largest relative difference from spreg {np.abs(reg.betas / ref.betas - 1).max():.1e}")
figstyle.fixed(pd.DataFrame(
    {"SE of alpha": [reg.std_err[-1], ref.std_err[-1], compat.std_err[-1]]},
    index=["torchspreg", "spreg", "torchspreg, spreg_compat=True"],
))
```

## At scale

{func}`~torchspreg.nslx.fit_nslx` takes the regressors and a graph from
{func}`~torchspreg.nslx.nslx_weights` directly; pass `device="cuda"` or
`"mps"` for an accelerator:

```{code-cell} ipython3
n = 10**6
y, x, coords = simulate(n, seed=1)
t0 = time.perf_counter()
w = nslx_weights(coords, 8)
fit = fit_nslx(y, np.column_stack([np.ones(n), x]), x[:, [1]], w)
print(f"n = {n:,} in {time.perf_counter() - t0:.1f} s; alpha = {fit.alpha[0]:.3f}")
```
