# User guide

Each page covers one family of models or one topic, with runnable examples.
New to torchspreg? Start with the {doc}`tutorial`.

```{toctree}
:hidden:

ols
gmm
durbin
nslx
spsearch
california
regimes
sur
sur_error
sur_lag
panels
raster
simulation
differentiable
```

## Cross-sectional models

| Page | Covers |
|---|---|
| {doc}`ols` | OLS, LM and Moran diagnostics, robust standard errors |
| {doc}`gmm` | GMM lag, error and SARAR models, endogenous regressors |
| {doc}`durbin` | Spatial Durbin models and impacts |
| {doc}`nslx` | Nonlinear SLX with distance-decay weights |
| {doc}`spsearch` | Choosing a model by a sequence of tests |
| {doc}`california` | A worked example: California housing |

## Regimes, systems and panels

| Page | Covers |
|---|---|
| {doc}`regimes` | Coefficients that differ by region, Chow tests |
| {doc}`sur` | Seemingly unrelated regressions and 3SLS |
| {doc}`sur_error` | Spatial error SUR by GM and ML |
| {doc}`sur_lag` | Spatial lag SUR by IV |
| {doc}`panels` | Fixed, random and pooled spatial panels |

## Scale and simulation

| Page | Covers |
|---|---|
| {doc}`raster` | Millions of raster cells, GPUs |
| {doc}`simulation` | Simulating spatial data |
| {doc}`differentiable` | The likelihood as a PyTorch loss |
