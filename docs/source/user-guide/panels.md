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
  order: 110
  summary: Fixed, random and pooled spatial panels
---

# Spatial panels

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

A balanced panel observes $N$ units over $T$ periods. torchspreg stacks it
period by period (time-major), as spreg does, so the panel weights are
$I_T \otimes W$. {class}`~torchspreg.PanelOperator` applies them to $(N, T)$
blocks without forming the {term}`Kronecker product`.

| Class | Model | spreg |
|---|---|---|
| {class}`~torchspreg.PooledOLS` | {term}`OLS` on the stacked data | `spreg.PooledOLS` |
| {class}`~torchspreg.PanelFE` | within (unit effects; two-way with `time_effects`) | `spreg.PanelFE` |
| {class}`~torchspreg.PanelRE` | {term}`random effects` GLS {cite:p}`swamy1972` and the Hausman test {cite:p}`hausman1978` | `spreg.PanelRE` |
| {class}`~torchspreg.ML_LagFE` | {term}`fixed-effects <fixed effects>` {term}`spatial lag <spatial lag model>` by {term}`ML <maximum likelihood>` {cite:p}`elhorst2003` | `spreg.ML_LagFE` |
| {class}`~torchspreg.ML_ErrorFE` | fixed-effects {term}`spatial error <spatial error model>` by ML {cite:p}`elhorst2003` | `spreg.ML_ErrorFE` |
| {class}`~torchspreg.ML_LagPooled` | pooled spatial lag by ML {cite:p}`anselin2008panel` | none |
| {class}`~torchspreg.ML_ErrorPooled` | pooled spatial error by ML | `spreg.ML_ErrorPooled` |
| {class}`~torchspreg.ML_LagRE` | random-effects spatial lag by ML {cite:p}`elhorst2003` | `spreg.ML_LagRE` |
| {class}`~torchspreg.ML_ErrorRE` | random-effects spatial error by ML {cite:p}`elhorst2003` | `spreg.ML_ErrorRE` |
| {class}`~torchspreg.GM_ErrorPooled` | pooled spatial error by {term}`heteroskedastic <heteroskedasticity>` {term}`GM <GMM>` {cite:p}`arraiz2010` | `spreg.GM_ErrorPooled` |
| {class}`~torchspreg.GM_ErrorRE` | random-effects spatial error by GM {cite:p}`kapoor2007` | `spreg.GM_ErrorRE` |

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: the contiguity graph has islands; each fit warns about them.
import warnings

warnings.filterwarnings("ignore")
```

```{code-cell} ipython3
import contextlib
import io
import time

import geopandas as gpd
import libpysal
import mapclassify
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spreg
import torch
from libpysal.graph import Graph
from matplotlib.patches import Patch

import figstyle
import torchspreg
from torchspreg import PanelOperator, RasterWeights

figstyle.use()

libpysal.examples.load_example("NCOVR")
gdf = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
east = [9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42, 44, 45, 50, 51, 54]
gdf = gdf[gdf["STFIPS"].isin(east)]
w = Graph.build_contiguity(gdf, rook=False).transform("r")
y = gdf[["HR70", "HR80", "HR90"]]                          # wide: one column per year
x = gdf[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]]  # T columns per variable
```

## Data layout

Wide input has one column per period, and `x` groups the $T$ columns of each
variable. Long input stacks the periods: rows `0:N` are period 1. Names lose
their digits (`HR70` becomes `HR`).

The $N$ counties in each of the $T = 3$ periods, on one colour scale:
southern counties stay high and northeastern ones low in every decade, the
persistent unit effects that fixed and random effects model.

```{code-cell} ipython3
classes = mapclassify.Quantiles(y.to_numpy().ravel(), k=5)  # bins shared by all periods
colors = np.array(figstyle.BLUES[::3])
counties = gdf.to_crs(figstyle.US_ALBERS)
fig, axes = plt.subplots(1, 3, figsize=(8.5, 4.4), gridspec_kw={"wspace": 0})
for ax, col, cls in zip(axes, y.columns, classes.yb.reshape(y.shape).T, strict=True):
    counties.plot(color=colors[cls], edgecolor=figstyle.SURFACE, linewidth=0.1, ax=ax)
    ax.set_title(f"19{col[-2:]}", fontsize=10, fontweight="normal", loc="center")
    ax.set_axis_off()
    ax.margins(0)
lo = [0, *classes.bins[:-1]]
fig.legend([Patch(color=c) for c in colors],
           [f"{a:.1f} to {b:.1f}" for a, b in zip(lo, classes.bins, strict=True)],
           title="Homicides per 100,000", loc="center left", bbox_to_anchor=(0.9, 0.5),
           alignment="left", handlelength=1.2, handleheight=1.2,
           labelcolor=figstyle.INK)
fig.suptitle("Homicide rate, eastern US counties", x=0.125, y=1.0, ha="left",
             fontweight="bold", fontsize=11);
```

## Fixed and random effects

`time_effects=True` adds period dummies (the first omitted), making
{class}`~torchspreg.PanelFE` two-way:

```{code-cell} ipython3
fe = torchspreg.PanelFE(y, x, w, time_effects=True, name_ds="NCOVR east", name_w="queen")
print(fe.summary)
```

{class}`~torchspreg.PanelRE` reports the variance components, the
quasi-demeaning weight $\theta$ and the Hausman test of random against fixed
effects:

```{code-cell} ipython3
re = torchspreg.PanelRE(y, x, w, name_ds="NCOVR east", name_w="queen")
print(re.summary)
```

The Hausman test rejects random effects. It is not robust to spatial
autocorrelation.

The results match spreg's:

```{code-cell} ipython3
with contextlib.redirect_stdout(io.StringIO()):
    ref_fe = spreg.PanelFE(y, x, w.to_W(), time_effects=True)
    ref_re = spreg.PanelRE(y, x, w.to_W(), spat_diag=False)
rows = [f"FE {n}" for n in fe.name_x] + [f"RE {n}" for n in re.name_x] + ["Hausman"]
figstyle.fixed(pd.DataFrame({
    "torchspreg": np.r_[fe.betas[:, 0], re.betas[:, 0], re.hausman_stat],
    "spreg": np.r_[ref_fe.betas[:, 0], ref_re.betas[:, 0], ref_re.hausman_stat],
}, index=rows), decimals=4)
```

{class}`~torchspreg.PooledOLS` takes `robust="white"` and `slx_lags` (spatial
lags of $x$ per period), as do the other two classes for `slx_lags`.

## Baltagi-Song-Koh tests

{func}`~torchspreg.BSK_tests` tests random effects and spatial error
correlation {cite:p}`baltagi2003`. The facades run them as spreg does:

| Test | Null | Residuals | Run by |
|---|---|---|---|
| `LM1` | no random effects | pooled OLS | `PooledOLS(spat_diag=True)` |
| `LM2` | no spatial error | pooled OLS | `PooledOLS(spat_diag=True)` |
| `LMJ` | neither | pooled OLS | `PooledOLS(spat_diag=True)` |
| `LMC_spatial` | no spatial error, given random effects | random effects | `PanelRE(spat_diag=True)` |
| `LMC_RE` | no random effects, given spatial error | pooled ML spatial error | `ML_ErrorPooled(nonspat_diag=True)` |

```{code-cell} ipython3
pooled = torchspreg.PooledOLS(y, x, w, spat_diag=False)
bsk = torchspreg.BSK_tests(pooled, w)  # refits RE and the spatial error model as needed
figstyle.fixed(figstyle.with_p(bsk.set_index("Test").rename_axis(None), "p-value"),
               "Statistic", decimals=3)
```

`LMC_RE` takes its traces from the ML variance instead of spreg's dense
inverse of $B'B$. torchspreg fixes three defects of spreg main (spreg PR 220);
`spreg_compat=True` keeps spreg's LMJ p-value.

## Spatial panels by ML

{class}`~torchspreg.ML_LagFE` and {class}`~torchspreg.ML_ErrorFE` demean by
unit and fit the spatial lag or error model on $I_T \otimes W$
{cite:p}`elhorst2014`, using
$\log|I_{NT} - \rho (I_T \otimes W)| = T \log|I_N - \rho W|$ and traces $T$
times those of $W$. Any {term}`log-determinant` method works (spreg uses LU only).

```{code-cell} ipython3
lag = torchspreg.ML_LagFE(y, x, w, name_ds="NCOVR east", name_w="queen")
print(lag.summary)
```

| spreg convention (kept) | |
|---|---|
| `y`, `x`, `u`, `predy` | demeaned data |
| degrees of freedom | $NT - k$ (the $N$ effects are not counted) |
| `mu_i` | $\bar y_i - \bar x_i'\beta - \rho (W\bar y)_i$ (lag), $\bar y_i - \bar x_i'\beta$ (error) |
| `Panel_FE_Lag`, `Panel_FE_Error` | deprecated: `logll` lower by $(NT/2)\log(NT)$, legacy summary |

## Pooled spatial lag

{class}`~torchspreg.ML_LagPooled` fits one spatial lag model to all periods,
with a common constant and no unit effects {cite:p}`anselin2008panel`:

$$y_t = \rho W y_t + X_t \beta + \varepsilon_t, \qquad t = 1, \dots, T.$$

It is {class}`~torchspreg.ML_Lag` with the weights $I_T \otimes W$.
{func}`~torchspreg.panel_LMlag` tests {class}`~torchspreg.PooledOLS` against it:

```{code-cell} ipython3
stat, p = torchspreg.panel_LMlag(y, x, w)
print(f"LM lag = {stat:.1f} (p-value {p:.4f})")
pooled_lag = torchspreg.ML_LagPooled(y, x, w, name_ds="NCOVR east", name_w="queen")
print(pooled_lag.summary)
```

Differences between units that last over time and are missing from $X$ stay in
the error. They can bias $\beta$ and $\rho$, and the standard errors are then
wrong. In this simulated panel the unit effects are spatially smooth and
correlated with $x$:

```{code-cell} ipython3
raster = RasterWeights(np.ones((30, 30), dtype=bool), contiguity="queen")
rng = np.random.default_rng(0)
A = np.eye(raster.n) - 0.4 * raster.to_scipy().toarray()
effect = np.linalg.solve(A, rng.normal(size=raster.n))
x_sim = rng.normal(size=(5, raster.n)) + 0.5 * effect
y_sim = np.linalg.solve(A, (1 + 2 * x_sim + effect + rng.normal(size=x_sim.shape)).T)
fits = [cls(y_sim.T.reshape(-1, 1), x_sim.reshape(-1, 1), raster, spat_impacts=None)
        for cls in (torchspreg.ML_LagPooled, torchspreg.ML_LagFE)]
figstyle.fixed(pd.DataFrame(
    {"true": [2, 0.4], **{type(m).__name__: m.betas[-2:, 0] for m in fits}},
    index=["x", "rho"]), decimals=3)
```

| Use | When |
|---|---|
| `ML_LagFE` | the same units are observed in every period: the safer default |
| `ML_LagPooled` | the regressors account for the lasting differences between units, or as the model without unit effects to compare with `ML_LagFE` |

The robust test {func}`~torchspreg.panel_rLMlag` can mislead the choice between
lag and error when units or periods differ strongly; demeaning the data first
restores it {cite:p}`millo2025`.

## Random effects by ML

{class}`~torchspreg.ML_LagRE` alternates searches over $\rho$ and the
quasi-demeaning weight $\phi$, as spreg, on $(k+2) \times (k+2)$ Gram
matrices. {class}`~torchspreg.ML_ErrorRE` maximizes over $\lambda$ and
$\phi = \sigma^2_u / \sigma^2$; its likelihood needs
$M = I_N + T\phi BB'$ with $B = I - \lambda W$:

| method | $\log\lvert M\rvert$ and $U'M^{-1}U$ | search |
|---|---|---|
| `"lu"` (default), `"full"`, `"ord"` | sparse LU of $M$ | spreg's joint L-BFGS-B |
| `"cheb"`, `"mc"` | Lanczos quadrature on $BB'$ {cite:p}`ubaru2017` | $\phi$ {term}`profiled out <concentrated likelihood>`, bounded search on $\lambda$ |

spreg forms $W$ densely with Cholesky factors and inverses of size $N$.
{func}`~torchspreg.panel_Hausman` tests random against fixed effects
{cite:p}`elhorst2014`:

```{code-cell} ipython3
re_lag = torchspreg.ML_LagRE(y, x, w, spat_impacts=None)
re_err = torchspreg.ML_ErrorRE(y, x, w)
fe_lag = torchspreg.ML_LagFE(y, x, w, spat_impacts=None)
fe_err = torchspreg.ML_ErrorFE(y, x, w)
with contextlib.redirect_stdout(io.StringIO()):
    W = w.to_W()
    ref_lag, ref_err = spreg.ML_LagRE(y, x, W), spreg.ML_ErrorRE(y, x, W)
figstyle.fixed(pd.DataFrame({
    "torchspreg": np.r_[re_lag.betas[:, 0], re_err.betas[:, 0]],
    "spreg": np.r_[ref_lag.betas[:, 0], ref_err.betas[:, 0]],
}, index=[f"lag {n}" for n in re_lag.name_x] + [f"error {n}" for n in re_err.name_x]),
    decimals=4)
```

```{code-cell} ipython3
figstyle.fixed(pd.DataFrame(
    [torchspreg.panel_Hausman(fe_lag, re_lag), torchspreg.panel_Hausman(fe_err, re_err)],
    index=["lag", "error"], columns=["H", "p-value"],
), "H", decimals=3)
```

| defect in spreg (fixed by default) | `spreg_compat=True` |
|---|---|
| `ML_LagRE`: asymmetric $\phi$ entries of the information matrix (spreg PR 215) | keeps spreg's |
| `Panel_RE_Error`: search on $(\lambda, \phi)$ that can stop at its start value | keeps spreg's |

The deprecated `Panel_RE_Lag` and `Panel_RE_Error` keep spreg's conventions
(no $(N/2)\log\phi^2$ in `logll`; $\sigma^2_u = \phi^2\sigma^2$).
spreg's `Panel_RE_Error` betas depend on the signs of eigenvectors; torchspreg
reports those of its likelihood.

## Spatial error panels by GM

{class}`~torchspreg.GM_ErrorPooled` runs the heteroskedastic GM estimator of
{class}`~torchspreg.GM_Error_Het` on the stacked panel {cite:p}`arraiz2010`.
{class}`~torchspreg.GM_ErrorRE` estimates $\lambda$, $\sigma^2_v$ and
$\sigma^2_1$ from the moments of {cite:t}`kapoor2007`, then fits GLS on the
filtered data. Neither forms $I_T \otimes W$; spreg builds it as an
$NT \times NT$ sparse matrix.

```{code-cell} ipython3
gm_pooled = torchspreg.GM_ErrorPooled(y, x, w)
gm_re = torchspreg.GM_ErrorRE(y, x, w)
with contextlib.redirect_stdout(io.StringIO()):
    ref_pooled, ref_re = spreg.GM_ErrorPooled(y, x, W), spreg.GM_ErrorRE(y, x, W)
figstyle.fixed(pd.DataFrame({
    "torchspreg": np.r_[gm_pooled.betas[:, 0], gm_re.betas[:, 0]],
    "spreg": np.r_[ref_pooled.betas[:, 0], ref_re.betas[:, 0]],
}, index=[f"pooled {n}" for n in gm_pooled.name_x] + [f"RE {n.strip()}" for n in gm_re.name_x]),
    decimals=4)
```

| defect in spreg (fixed by default) | `spreg_compat=True` |
|---|---|
| `GM_ErrorRE(full_weights=True)`: $T_{12}$ divided by $N$ twice, factor 2 of $T_{22}$ dropped (spreg PR 216) | keeps spreg's |

The deprecated `GM_KKP` keeps spreg's legacy layout and {term}`regimes`.

## The panel weights operator

{class}`~torchspreg.PanelOperator` wraps any weights. Its products reshape
$(NT, p)$ data to $(N, Tp)$ and multiply once by $W$; its traces are $T$
times those of $W$:

```{code-cell} ipython3
P = PanelOperator(w, T=3)
X = torch.randn(P.n, 2, dtype=torch.float64)
WX = P @ X                        # = kron(I_3, W) @ X
print(f"P.n = {P.n:,}, WX.shape = ({WX.shape[0]:,}, {WX.shape[1]}), "
      f"trace_wtw ratio = {P.trace_wtw / w.to_W().trcWtW:.1f}")
```

## At raster scale

Fixed and random effects on a 500 × 500 {term}`raster` over 10 periods (2.5 million
observations), with a time-varying regressor correlated with the unit effects
(so FE is consistent and RE is not):

```{code-cell} ipython3
side, T = 500, 10
N = side * side
rng = np.random.default_rng(0)
mu = rng.normal(size=(1, N))
x1 = rng.normal(size=(T, N)) + 0.5 * mu
x2 = rng.normal(size=(T, N))
ys = 1 + 2 * x1 - x2 + mu + rng.normal(size=(T, N))
xs = np.column_stack([x1.ravel(), x2.ravel()])  # long: period by period

op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="queen")
t0 = time.perf_counter()
big_fe = torchspreg.PanelFE(ys.reshape(-1, 1), xs, op, slx_lags=1, name_x=["x1", "x2"])
big_re = torchspreg.PanelRE(ys.reshape(-1, 1), xs, op, name_x=["x1", "x2"])
print(f"n = {big_fe.n:,} in {time.perf_counter() - t0:.1f} s")
table = pd.DataFrame({"FE": big_fe.betas[:, 0], "true": [2, -1, 0, 0]}, index=big_fe.name_x)
figstyle.fixed(table, "FE")
```

RE's estimate of `x1` is biased upward by the unit effects:

```{code-cell} ipython3
figstyle.fixed(pd.DataFrame({"RE": big_re.betas[:, 0]}, index=big_re.name_x), decimals=3)
```

The fixed-effects spatial lag model on the same raster with the {term}`matrix-free`
{term}`Chebyshev log-determinant` ($\rho = 0.5$):

```{code-cell} ipython3
from torchspreg.solve import resolvent

P = PanelOperator(op, T)
ys_lag = resolvent(P, 0.5, torch.from_numpy(ys.reshape(-1, 1))).numpy()
t0 = time.perf_counter()
big_lag = torchspreg.ML_LagFE(ys_lag, xs, op, method="cheb", name_x=["x1", "x2"])
print(f"n = {big_lag.n:,} in {time.perf_counter() - t0:.1f} s")
table = pd.DataFrame({"ML_LagFE": big_lag.betas[:, 0], "true": [2, -1, 0.5]},
                     index=big_lag.name_x)
figstyle.fixed(table, decimals=3)
```
