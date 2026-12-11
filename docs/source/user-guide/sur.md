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
  order: 80
  summary: Seemingly unrelated regressions and 3SLS
---

# SUR

Seemingly unrelated regressions fit $G$ equations
$y_g = X_g \beta_g + \varepsilon_g$ whose errors are correlated across
equations, $E[\varepsilon_g \varepsilon_h'] = \sigma_{gh} I$, by feasible GLS
{cite:p}`zellner1962`. Three-stage least squares adds {term}`endogenous` regressors
{cite:p}`zellner1962threesls`. Both mirror `spreg.sur` {cite:p}`anselin1988`:

| Class | Estimator | Tests |
|---|---|---|
| {class}`~torchspreg.SUR` | two-step FGLS, or iterated to {term}`ML <maximum likelihood>` (`iter=True`) | {term}`LM <LM test>` {cite:p}`breusch1980` and LR on $\Sigma$, {term}`Chow <Chow test>` between equations, LM error and lag with `spat_diag` |
| {class}`~torchspreg.ThreeSLS` | 3SLS from the {term}`2SLS` residuals | Chow between equations |

The data pass is one Gram matrix of all distinct columns, on the device. Every
FGLS iteration and first stage is then $(\sum k)$-sized algebra on the CPU,
so iterating costs no further passes over the data.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: the contiguity graph has islands; each fit warns about them.
import warnings

warnings.filterwarnings("ignore")
```

```{code-cell} ipython3
import time

import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from libpysal.graph import Graph

import figstyle
import torchspreg

figstyle.use()

libpysal.examples.load_example("NCOVR")
gdf = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
```

## Two equations

Homicide rates in 1980 and 1990, each on its own year's population structure
(`PS`) and unemployment (`UE`). Names come from `df`, and a constant is
added to each equation:

```{code-cell} ipython3
reg = torchspreg.SUR(
    ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    df=gdf, w=w, spat_diag=True, iter=True, name_ds="NCOVR", name_w="queen",
)
print(reg.summary)
```

The LM and LR tests reject a diagonal $\Sigma$, so {term}`SUR` is more efficient than
equation-by-equation {term}`OLS`. A county that is above its predicted rate in 1980
tends to be above it in 1990 too; that tilt is the error correlation SUR uses:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(reg.bigE[:, 0], reg.bigE[:, 1], s=4, color=figstyle.CATEGORICAL[0],
           alpha=0.4, linewidths=0)
ax.axhline(0, color=figstyle.BASELINE, linewidth=1, zorder=0)
ax.axvline(0, color=figstyle.BASELINE, linewidth=1, zorder=0)
ax.set_xlabel("1980 residual (homicides per 100,000)")
ax.set_ylabel("1990 residual (homicides per 100,000)")
ax.set_title(f"One dot per county; correlation {reg.corr[0, 1]:.2f}");
```

The Chow tests ask whether each coefficient is the same in both years. Look
for intervals that do not overlap:

```{code-cell} ipython3
se = {g: reg.sur_inf[g][:, 0] for g in range(2)}
figstyle.coefficients(
    {"1980": (reg.bSUR[0], se[0]), "1990": (reg.bSUR[1], se[1])},
    names=["Constant", "Population structure (PS)", "Unemployment (UE)"],
    title="SUR coefficients by year",
);
```

The spatial LM tests {cite:p}`anselin1988sur,anselin1988` need $WE$, $WY$,
$W\hat Y$ (one product with $W$) and the exact traces of $WW$ and $W'W$;
nothing $n \times n$ is formed. Since 1.8.3, spreg's LM lag score uses a matrix
product where an elementwise one belongs. torchspreg uses the elementwise one
(it matches a dense re-derivation and spreg's documented value);
`spreg_compat=True` reproduces spreg.

## Endogenous regressors

{class}`~torchspreg.ThreeSLS` {term}`instruments <instrument>` `RD` (resource deprivation) with
`FP` (share of families below poverty):

```{code-cell} ipython3
tsls = torchspreg.ThreeSLS(
    ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    [["RD80"], ["RD90"]], [["FP79"], ["FP89"]], df=gdf, name_ds="NCOVR",
)
figstyle.fixed(pd.DataFrame({tsls.name_bigy[r]: tsls.b3SLS[r].ravel() for r in tsls.b3SLS},
                            index=["CONSTANT", "PS", "UE", "RD"]))
```

## Regimes

`regimes` lets every coefficient vary by {term}`regime <regimes>`; the summary adds Chow tests
across regimes within each equation. For {class}`~torchspreg.ThreeSLS`,
spreg's Chow tests pair the wrong coefficients (it ignores that the endogenous
variables come after the exogenous ones of every regime); torchspreg fixes them and `spreg_compat=True` reproduces spreg.

```{code-cell} ipython3
south = torchspreg.SUR(
    ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    df=gdf, regimes=gdf["SOUTH"].tolist(), name_regimes="SOUTH",
)
joint, regi = south.chow_regimes[0]
chow = pd.DataFrame(regi, index=south.name_x_r[0], columns=["chi2", "p"])
figstyle.fixed(figstyle.with_p(chow), "chi2", decimals=3)
```

## At scale

Five equations with $10^6$ observations each and correlated errors, iterated
to convergence:

```{code-cell} ipython3
n, G = 10**6, 5
rng = np.random.default_rng(0)
E = rng.multivariate_normal(np.zeros(G), 0.5 * np.eye(G) + 0.5, size=n)
bigX = {g: np.column_stack([np.ones(n), rng.normal(size=(n, 2))]) for g in range(G)}
bigy = {g: bigX[g] @ [[1.0], [0.5], [-0.5]] + E[:, [g]] for g in range(G)}

device = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.perf_counter()
big = torchspreg.BaseSUR(bigy, bigX, iter=True, device=device)
print(f"{device}: {time.perf_counter() - t0:.1f} s, niter = {big.niter}")
eqs = [f"equation {g + 1}" for g in range(G)]
figstyle.fixed(pd.DataFrame(big.corr, index=eqs, columns=eqs), decimals=3)
```
