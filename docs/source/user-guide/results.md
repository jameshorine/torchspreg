---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Working with results

A fitted model keeps its numbers as attributes with spreg's names, types and
shapes: code that reads results from a spreg model reads them from a
torchspreg model unchanged. This page shows the attributes most models share;
each class's API page lists all of its attributes, and says which ones are set
only with certain options.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import figstyle
import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
from libpysal.graph import Graph

import torchspreg

figstyle.use()

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
y, x = gdf[["HOVAL"]], gdf[["INC", "CRIME"]]
names = dict(name_ds="columbus", name_w="queen")

lag = torchspreg.ML_Lag(y, x, w, **names)
err = torchspreg.ML_Error(y, x, w, **names)
```

## Coefficients

`betas` is a `(k, 1)` array in the order of `name_x`. The spatial parameter
is also stored on its own: `rho` for lag models, `lam` for
{class}`~torchspreg.ML_Error`.

```{code-cell} ipython3
coef = pd.Series(lag.betas.ravel(), index=lag.name_x)
coef
```

```{code-cell} ipython3
print(f"rho = {lag.rho:.4f}   lambda = {err.lam:.4f}")
```

## Standard errors and tests

`std_err` holds the standard errors and `vm` the variance-covariance matrix,
both in the order of `betas`. `z_stat` (`t_stat` for {class}`~torchspreg.OLS`)
is a list of `(statistic, p-value)` tuples:

```{code-cell} ipython3
tests = pd.DataFrame(lag.z_stat, columns=["z", "p-value"], index=lag.name_x)
tests.insert(0, "std_err", lag.std_err)
tests
```

```{code-cell} ipython3
pd.DataFrame(lag.vm, index=lag.name_x, columns=lag.name_x)
```

## The coefficient table

`output` is the same table as a DataFrame, ready to filter, join or export:

```{code-cell} ipython3
lag.output
```

## Fit statistics

```{code-cell} ipython3
pd.DataFrame(
    {
        label: {
            "log-likelihood": m.logll,
            "AIC": m.aic,
            "Schwarz": m.schwarz,
            "pseudo R-squared": m.pr2,
            "sigma squared": float(np.squeeze(m.sig2)),
        }
        for label, m in {"ML_Lag": lag, "ML_Error": err}.items()
    }
).round(4)
```

`sig2` is a float in {class}`~torchspreg.ML_Lag` and a `(1, 1)` array in
{class}`~torchspreg.ML_Error`, as in spreg; `float(np.squeeze(m.sig2))`
gives a number for either.

## Residuals and predictions

`u` and `predy` are `(n, 1)` arrays. Lag models add the reduced-form
predictions `predy_e` and their errors `e_pred`; error models add the
spatially filtered residuals `e_filtered`.

```{code-cell} ipython3
resid = pd.DataFrame(
    {"u": lag.u.ravel(), "predy": lag.predy.ravel(), "e_pred": lag.e_pred.ravel(),
     "e_filtered": err.e_filtered.ravel()},
    index=gdf.index,
)
resid.describe().loc[["mean", "std", "min", "max"]].round(3)
```

```{code-cell} ipython3
figstyle.diverging_map(gdf, lag.u.ravel(), label="ML lag residual", crs=None,
                       figsize=(6, 5));
```

## Model-specific results

| Results | Attributes | More |
|---|---|---|
| Impacts (lag models) | `impacts`, `sp_multipliers` | {doc}`durbin` |
| Spatial diagnostics (OLS) | `lm_error`, `lm_lag`, `rlm_error`, `rlm_lag`, `lm_sarma`, `moran_res` | {doc}`ols` |
| Chow tests (regimes) | `chow.joint`, `chow.regi`, `output_chow` | {doc}`regimes` |
| Per-regime fits | `multi` | {doc}`regimes` |
| Torch-native result (tensors, traces, error bounds) | `torch_fit` | {class}`~torchspreg.MLFit` |

With numpy 2.5 or later, regimes summaries leave out the Chow block and
`output_chow` is not set, as in spreg; the tests are always in `chow`.

## Where models differ

The names and shapes are spreg's, so they differ where spreg's do. One model
per family, fitted live when this page is built:

```{code-cell} ipython3
:tags: [remove-input]
libpysal.examples.load_example("NCOVR")
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
east = nat[nat["STFIPS"].isin([9, 10, 11, 12, 13, 23, 24, 25, 33, 34, 36, 37, 42,
                                44, 45, 50, 51, 54])]
binary = (gdf[["CRIME"]] > gdf["CRIME"].median()).astype(float)
fits = {
    "OLS": torchspreg.OLS(y, x, w),
    "TSLS": torchspreg.TSLS(gdf[["CRIME"]], gdf[["INC"]], gdf[["HOVAL"]],
                            gdf[["DISCBD"]]),
    "ML_Lag": lag,
    "ML_Error": err,
    "GM_Lag": torchspreg.GM_Lag(y, x, w=w),
    "GM_Error_Het": torchspreg.GM_Error_Het(y, x, w),
    "GM_Combo_Het": torchspreg.GM_Combo_Het(y, x, w=w),
    "ML_Lag_Regimes": torchspreg.ML_Lag_Regimes(y, x, gdf["NSA"], w),
    "ML_LagFE": torchspreg.ML_LagFE(
        east[["HR70", "HR80", "HR90"]],
        east[["RD70", "RD80", "RD90", "PS70", "PS80", "PS90"]],
        Graph.build_contiguity(east, rook=False).transform("r"),
    ),
    "SUR": torchspreg.SUR(
        ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]], df=nat,
        w=Graph.build_contiguity(nat, rook=False).transform("r"),
    ),
    "Probit": torchspreg.Probit(binary, gdf[["INC", "HOVAL"]], w=w),
}


def first(m, *attrs):
    return next((a for a in attrs if hasattr(m, a)), "—")


def spatial(m):
    found = [a for a in ("rho", "lam") if hasattr(m, a)]
    if "lambda" in list(getattr(m, "name_z", getattr(m, "name_x", []))):
        found.append("lambda: betas[-1]")
    return ", ".join(found) or "—"


def kind(v):
    if isinstance(v, np.ndarray):
        return f"array {v.shape}"
    return "float" if np.isscalar(v) else type(v).__name__


rows = {}
for label, m in fits.items():
    rows[label] = {
        "coefficients": first(m, "betas", "bSUR"),
        "spatial parameter": spatial(m),
        "statistics": first(m, "z_stat", "t_stat", "sur_inf"),
        "log-likelihood": first(m, "logll", "logl", "llik"),
        "sig2": kind(m.sig2) if hasattr(m, "sig2") else "—",
        "k / rows of betas": f"{m.k} / {m.betas.shape[0]}" if hasattr(m, "k") else "—",
    }
pd.DataFrame(rows).T
```

How to read the same quantity everywhere:

| Quantity | Recipe |
|---|---|
| Spatial parameter | `m.rho` or `m.lam`; in the GM error and combo models, lambda is `m.betas[-1, 0]` (the last name in `name_x` or `name_z` is `"lambda"`) |
| `sig2` as a number | `float(np.squeeze(m.sig2))`; the heteroskedastic GM models (`*_Het`) and the GM panel models report only `sig2n` and `sig2n_k` |
| Number of coefficients | `m.betas.shape[0]`; `k` leaves lambda out in the error models, as in spreg |
| Statistics as a table | `m.output`, or `pd.DataFrame(m.z_stat, columns=["z", "p"])` (`t_stat` in OLS) |
| SUR results | dicts by equation: `bSUR[eq]` for coefficients, `sur_inf[eq]` for standard errors, z and p |
| Probit | `logl` for the log-likelihood; `predy` holds probabilities |
