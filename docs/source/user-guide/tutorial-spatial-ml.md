---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
tutorial:
  order: 50
  summary: Can a neural network replace Xβ in a spatial lag model, trained on the spatial likelihood?
---

# Tutorial: the spatial likelihood as a PyTorch loss

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

The {term}`spatial lag model`

$$
y = \rho W y + f(X) + \varepsilon, \qquad \varepsilon \sim N(0, \sigma^2 I),
$$

usually has $f(X) = X\beta$. `torchspreg.nn.SpatialLagNLL` is its negative
log-likelihood as a PyTorch loss, so $f$ can be any network and $\rho$ is
trained with it by gradient descent.

| Part | Data | Question |
|---|---|---|
| 1 | simulated, linear $f$ | Does gradient descent reproduce `ML_Lag`? |
| 2 | simulated, nonlinear $f$ | Does a network recover $\rho$ and $f$? What if it ignores $W$? |
| 3 | NCOVR counties, 1990 | What changes on real data? |

## The loss

For given $\rho$ and $f$, the $\sigma^2$ that maximizes the likelihood has a
closed form, $\hat\sigma^2 = \tfrac{1}{n}\lVert y - \rho W y - f(X)\rVert^2$.
Substituting it into the likelihood {term}`profiles out <concentrated likelihood>`
$\sigma^2$, and the negative of what remains is the loss {cite:p}`anselin1988`

$$
\ell(\rho, f) = \tfrac{n}{2}\left[\log 2\pi + \log\left(\tfrac{1}{n}\lVert y - \rho W y - f(X)\rVert^2\right) + 1\right] - \log\lvert I - \rho W\rvert .
$$

- `method="ord"` computes the eigenvalues of $W$ once {cite:p}`ord1975`;
  the {term}`log-determinant` is then exact and cheap at every step.
  `method="cheb"` is the {term}`matrix-free` choice for large $n$ ({doc}`raster`).
- $\rho$ must stay where $I - \rho W$ is invertible. For a {term}`row-standardized`
  $W$ every eigenvalue has modulus at most 1 (real, in $[-1, 1]$, for
  contiguity weights), so $\rho = \tanh(r) \in (-1, 1)$ with an
  unconstrained $r$ always keeps $I - \rho W$ invertible.

Every computation below runs on the CPU in {term}`float64 <dtype>` with fixed seeds:

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import contextlib
import io
import json
import platform
import time
import warnings
from pathlib import Path

import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spreg
import torch
from libpysal.graph import Graph
from scipy.sparse.csgraph import connected_components

import figstyle
import torchspreg
from torchspreg import RasterWeights, dgp, resolvent
from torchspreg.nn import SpatialErrorNLL, SpatialLagNLL

figstyle.use()
DEVICE, DTYPE = "cpu", torch.float64
timings = {}
print(f"torch {torch.__version__}, device {DEVICE}, dtype {DTYPE}, "
      f"{torch.get_num_threads()} threads")
```

One training function serves every model. The mean is any module; with
`spatial=False`, $\rho$ stays at 0 and the loss is the Gaussian
log-likelihood of an ordinary regression:

```{code-cell} ipython3
def train(nll, y, x, mean, spatial=True, epochs=1000, lr=0.05, name=None):
    """Adam on nll(y, mean(x), tanh(r)); returns rho and the history."""
    r = torch.zeros((), dtype=DTYPE, requires_grad=spatial)
    params = [*mean.parameters()] + ([r] if spatial else [])
    opt = torch.optim.Adam(params, lr=lr)
    hist = {"loss": [], "rho": []}
    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        loss = nll(y, mean(x), torch.tanh(r))
        loss.backward()
        opt.step()
        hist["loss"].append(loss.item())
        hist["rho"].append(torch.tanh(r).item())
    if name:
        timings[name] = {"n": len(y), "epochs": epochs,
                         "seconds": time.perf_counter() - t0}
    return torch.tanh(r).item(), hist


def linear(k):
    """f(X) = X beta, with X including the constant; beta starts at 0."""
    lin = torch.nn.Linear(k, 1, bias=False).double()
    torch.nn.init.zeros_(lin.weight)
    return lin
```

## 1. Simulated data, linear $f$

### Weights

A 30 × 30 {term}`raster` with {term}`queen contiguity`, row-standardized, zero diagonal:

```{code-cell} ipython3
op = RasterWeights(np.ones((30, 30), dtype=bool), contiguity="queen")
n = op.n


def describe_weights(S):
    """Units, nonzero weights, neighbour counts, islands, components."""
    card = np.diff(S.indptr)
    print(f"{S.shape[0]:,} units, {S.nnz:,} nonzero weights, "
          f"{(card == 0).sum()} islands, "
          f"{connected_components(S, directed=False)[0]} connected component(s), "
          f"max |row sum - 1| = {np.abs(S.sum(1) - 1).max():.1e}, "
          f"diagonal all zero: {not S.diagonal().any()}")
    counts = pd.Series(card).value_counts().sort_index()
    return figstyle.counts(counts.rename_axis("neighbours").to_frame("units"))


describe_weights(op.to_scipy())
```

Corner cells have 3 neighbours, edge cells 5, interior cells 8. No cell is
an {term}`island <isolate>`, so no island policy is needed.

### Data

$y = (I - \rho W)^{-1}(X\beta + \varepsilon)$ from {mod}`torchspreg.dgp`
({doc}`simulation`):

| Quantity | Value |
|---|---|
| $n$ | 900 |
| $X$ | constant, $x_1, x_2 \sim N(0, 1)$ (`make_x`, seed 1) |
| $\beta$ | (1, 2, −1) |
| $\rho$ | 0.5 |
| $\varepsilon$ | $N(0, 1)$, $\sigma^2 = 1$ (`make_error`, seed 2) |

```{code-cell} ipython3
BETA, RHO = [1.0, 2.0, -1.0], 0.5
x1 = dgp.make_x(1, n, mu=[0, 0], varu=[1, 1], method="normal")
y1 = dgp.dgp_lag(dgp.make_error(2, n, varu=1.0), dgp.make_xb(x1, BETA), op, rho=RHO)
X1 = torch.column_stack([torch.ones(n, dtype=DTYPE), x1])
print(tuple(X1.shape), tuple(y1.shape))
```

```{code-cell} ipython3
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
xb1 = (X1 @ torch.tensor(BETA, dtype=DTYPE)).numpy()
vmax = np.abs(y1.numpy()).max()
for a, (v, title) in zip(ax, [(xb1, "$X\\beta$"), (y1.numpy().ravel(), "$y$")], strict=True):
    im = figstyle.raster(a, op.unflatten(v), label="", title=title, signed=True,
                         colorbar=False, vmin=-vmax, vmax=vmax)
figstyle.colorbar_for(im, list(ax), label="value")
plt.show()
```

- $X\beta$ has no spatial pattern: $x_1$ and $x_2$ are independent draws per
  cell.
- $y$ adds the spatial multiplier $(I - \rho W)^{-1}$: neighbouring cells
  share values, and the map shows patches.

### Gradient descent against `ML_Lag`

`ML_Lag` maximizes the same likelihood with $f(X) = X\beta$, and also
concentrates out $\beta$: for each $\rho$,
$\hat\beta(\rho) = (X^\top X)^{-1} X^\top (I - \rho W) y$ and
$\hat\sigma^2(\rho) = \tfrac{1}{n}\lVert (I - \rho W) y - X\hat\beta(\rho)\rVert^2$,
which leaves the concentrated log-likelihood

$$
\ell_c(\rho) = -\tfrac{n}{2}\left[\log 2\pi + \log\hat\sigma^2(\rho) + 1\right] + \log\lvert I - \rho W\rvert ,
$$

maximized by a bounded one-dimensional search over $\rho$. spreg runs the same
specification as the reference. Every model on this page uses
`method="ord"`. The loss below starts at $\beta = 0$, $\rho = 0$.

| defect in spreg 1.9.2 | here |
|---|---|
| `ML_Lag`, `ML_Error` (and every model with z-statistics) print the class name while building the summary: a leftover `print` in `spreg.output.out_part_top` ([#117](https://github.com/jameshorine/torchspreg/issues/117)) | the torchspreg summary report has no such `print` ([#82](https://github.com/jameshorine/torchspreg/issues/82)) |
| `ML_Error(method="ord")` passes `tol` to SciPy's bounded `minimize_scalar`, which warns that it treats it as an absolute tolerance ([#117](https://github.com/jameshorine/torchspreg/issues/117)) | the `RuntimeWarning` is silenced |

```{code-cell} ipython3
ml1 = torchspreg.ML_Lag(y1.numpy(), x1.numpy(), op, method="ord", name_x=["x1", "x2"])
w1 = Graph.from_sparse(op.to_scipy()).to_W()
with contextlib.redirect_stdout(io.StringIO()):  # spreg 1.9.2 prints "ML_Lag" (#117)
    sp1 = spreg.ML_Lag(y1.numpy(), x1.numpy(), w1, method="ord")

nll1 = SpatialLagNLL(op, method="ord")
lin1 = linear(3)
rho1, hist1 = train(nll1, y1, X1, lin1, epochs=600, name="1. linear, simulated")

gd1 = np.r_[lin1.weight.detach().numpy().ravel(), rho1]
cmp1 = pd.DataFrame({"true": [*BETA, RHO], "spreg ML_Lag": sp1.betas.ravel(),
                     "ML_Lag": ml1.betas.ravel(), "gradient descent": gd1,
                     "SE (ML_Lag)": np.sqrt(np.diag(ml1.vm))}, index=ml1.name_x)
print(f"log-likelihood: ML_Lag {ml1.logll:.4f}, gradient descent {-hist1['loss'][-1]:.4f}")
figstyle.fixed(cmp1, "spreg ML_Lag", "ML_Lag", "gradient descent", "SE (ML_Lag)",
               decimals=6).pipe(figstyle.fixed, "true", decimals=1)
```

```{code-cell} ipython3
TOL = 1e-5
d1 = (cmp1["gradient descent"] - cmp1["ML_Lag"]).abs().max()
d1s = (cmp1["ML_Lag"] - cmp1["spreg ML_Lag"]).abs().max()
z1 = ((cmp1["ML_Lag"] - cmp1["true"]) / cmp1["SE (ML_Lag)"]).abs().max()
ok1 = d1 < TOL and d1s < TOL and z1 < 3
print(f"check: max |gradient descent - ML_Lag| = {d1:.1e}, max |ML_Lag - spreg| = "
      f"{d1s:.1e}, both < {TOL:g}; max |estimate - true| / SE = {z1:.2f} < 3: {ok1}")
assert ok1
```

The path of gradient descent to `ML_Lag`'s optimum:

```{code-cell} ipython3
FLOOR = 1e-12  # below this the gap is floating-point rounding
gap1 = np.maximum(np.abs(np.array(hist1["loss"]) + ml1.logll), FLOOR)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
ax[0].plot(hist1["rho"], label="gradient descent")
ax[0].axhline(ml1.rho, color=figstyle.INK, ls="--", lw=1, label="ML_Lag ρ̂")
ax[0].set(xlabel="epoch", ylabel="ρ", title="ρ over epochs")
ax[0].legend()
ax[1].semilogy(gap1)
ax[1].axhline(FLOOR, color=figstyle.INK_2, ls=":", lw=1)
ax[1].text(600, FLOOR * 3, "rounding floor", ha="right", color=figstyle.INK_2, fontsize=8)
ax[1].set(xlabel="epoch", ylabel="|loss − (−log L of ML_Lag)|",
          title="Gap to the ML_Lag log-likelihood")
plt.show()
print(f"gap below 1e-6 from epoch {int(np.argmax(gap1 < 1e-6))}, "
      f"at the rounding floor from epoch {int(np.argmax(gap1 <= FLOOR))}")
```

- $\rho$ overshoots to about 0.7 in the first epochs, while $\beta$ is far
  from its optimum, then settles on the $\hat\rho$ of `ML_Lag` by about
  epoch 150.
- The gap to the `ML_Lag` log-likelihood falls geometrically, about four orders of magnitude
  per 100 epochs, until it reaches floating-point rounding (printed).

Gradient descent, torchspreg and spreg agree to well within the tolerance,
and every estimate is within 3 {term}`standard errors <standard error>` of its true value. The fixed
seeds make the run reproducible: training again gives the same numbers bit
for bit:

```{code-cell} ipython3
lin_again = linear(3)
rho_again, hist_again = train(nll1, y1, X1, lin_again, epochs=600)
same = hist_again["loss"] == hist1["loss"] and rho_again == rho1
print(f"second run identical (600 losses and rho): {same}")
assert same
```

## 2. Simulated data, nonlinear $f$

### Data

The covariates are spatially smooth, as real covariates usually are: each is
$(I - 0.8 W)^{-1} z$ with $z \sim N(0, I)$, standardized. The true mean is
nonlinear:

$$
f(x) = 0.5 + \sin(2 x_1) + 0.5\, x_2^2 .
$$

| Quantity | Training map | Held-out map |
|---|---|---|
| Weights | 40 × 40 queen raster, $n = 1{,}600$ | same |
| Seeds (`make_x`, `make_error`) | 10, 11 | 20, 21 |
| $\rho$, $\sigma^2$ | 0.5, 0.25 | same |

The held-out map is a second, independent draw. A model is judged on it by
how well it recovers $f$ and predicts $y$:

```{code-cell} ipython3
op2 = RasterWeights(np.ones((40, 40), dtype=bool), contiguity="queen")
n2, RHO2, SIGMA2 = op2.n, 0.5, 0.25


def f_true(x):
    return 0.5 + torch.sin(2 * x[:, 0]) + 0.5 * x[:, 1] ** 2


def simulate(seed):
    z = dgp.make_x(seed, n2, mu=[0, 0], varu=[1, 1], method="normal")
    s = dgp.dgp_errproc(z, op2, lam=0.8)
    x = (s - s.mean(0)) / s.std(0)
    y = dgp.dgp_lag(dgp.make_error(seed + 1, n2, varu=SIGMA2),
                    f_true(x)[:, None], op2, rho=RHO2)
    return x, y


x2, y2 = simulate(10)      # training map
x2h, y2h = simulate(20)    # held-out map
describe_weights(op2.to_scipy())
```

The training map:

```{code-cell} ipython3
fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), layout="constrained")
panels = [(x2[:, 0], "$x_1$", True), (x2[:, 1], "$x_2$", True),
          (f_true(x2), "true $f(x)$", False), (y2.ravel(), "$y$", False)]
for a, (v, title, signed) in zip(ax, panels, strict=True):
    figstyle.raster(a, op2.unflatten(v.numpy()), label="", title=title, signed=signed)
plt.show()
```

- $x_1$ and $x_2$ form patches a few cells wide: the $(I - 0.8W)^{-1}$
  smoothing.
- $f$ follows the covariates' patches. $y$ adds the spatial multiplier
  $(I - \rho W)^{-1}$: its values are larger (mean about twice that of $f$
  at $\rho = 0.5$) and its patches broader.
- Each panel has its own colour scale.

### Three models

| Model | Mean | Spatial term |
|---|---|---|
| {term}`MLP` + $\rho$ | MLP, 2 → 32 → 32 → 1, tanh | $\rho = \tanh(r)$, trained |
| `ML_Lag` | $X\beta$ | $\rho$ by {term}`ML <maximum likelihood>` |
| MLP, no $\rho$ | same MLP | none ($\rho = 0$) |

Both networks start from the same weights (seed 0) and take 1,500 Adam steps
at learning rate 0.01. Training stops after this fixed budget. The loss is
still falling (change over the last 100 steps printed), so each network's
log-likelihood is a lower bound on its maximum. A fourth fit, `ML_Lag` on the
true basis $[\sin(2x_1), x_2^2]$, serves as a yardstick:

```{code-cell} ipython3
def mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32),
        torch.nn.Tanh(), torch.nn.Linear(32, 1)).double()


nll2 = SpatialLagNLL(op2, method="ord")
net_sp, net_ns = mlp(), mlp()
rho_sp, hist_sp = train(nll2, y2, x2, net_sp, epochs=1500, lr=0.01,
                        name="2. MLP + rho, simulated")
_, hist_ns = train(nll2, y2, x2, net_ns, spatial=False, epochs=1500, lr=0.01,
                   name="2. MLP, no rho, simulated")
ml2 = torchspreg.ML_Lag(y2.numpy(), x2.numpy(), op2, method="ord", name_x=["x1", "x2"])


def basis(x):
    return torch.column_stack([torch.sin(2 * x[:, 0]), x[:, 1] ** 2])


ml2o = torchspreg.ML_Lag(y2.numpy(), basis(x2).numpy(), op2, method="ord")
for m, h in {"MLP + rho": hist_sp, "MLP, no rho": hist_ns}.items():
    print(f"{m}: loss change over the last 100 steps {h['loss'][-1] - h['loss'][-101]:.1f}")
```

On the held-out map, each model gives $\hat f(x)$, and its prediction of $y$
from $x$ and $W$ is $(I - \hat\rho W)^{-1} \hat f(x)$:

```{code-cell} ipython3
X2h = torch.column_stack([torch.ones(n2, dtype=DTYPE), x2h])
f_h = f_true(x2h)
with torch.no_grad():
    f_hat = {"MLP + rho": net_sp(x2h).ravel(),
             "ML_Lag (linear)": X2h @ torch.from_numpy(ml2.betas[:3].ravel()),
             "MLP, no rho": net_ns(x2h).ravel()}
ref_f = {"true f, rho": f_h,
         "ML_Lag, true basis": torch.column_stack([torch.ones(n2, dtype=DTYPE), basis(x2h)])
         @ torch.from_numpy(ml2o.betas[:3].ravel())}
rho_hat = {"MLP + rho": rho_sp, "ML_Lag (linear)": ml2.rho, "MLP, no rho": 0.0,
           "true f, rho": RHO2, "ML_Lag, true basis": ml2o.rho}
se_rho = {"ML_Lag (linear)": np.sqrt(ml2.vm[-1, -1]),
          "ML_Lag, true basis": np.sqrt(ml2o.vm[-1, -1])}


def rmse(a, b):
    return (a - b).pow(2).mean().sqrt().item()


res2 = pd.DataFrame({
    m: {"rho": rho_hat[m], "SE of rho": se_rho.get(m, np.nan),
        "RMSE of f (held out)": rmse(fh, f_h),
        "RMSE of y (held out)": rmse(resolvent(op2, rho_hat[m], fh[:, None]), y2h)}
    for m, fh in {**f_hat, **ref_f}.items()}).T
print(f"true rho = {RHO2}; s.d. of true f (held out) = {f_h.std():.3f}")
figstyle.fixed(res2, decimals=3)
```

The last two rows are yardsticks: the true model shows the error in $y$ left
when $f$ and $\rho$ are known; `ML_Lag` on the true basis shows how well $f$
can be estimated from this sample. The check for MLP + $\rho$ (tolerances:
2 SE of the true-basis $\hat\rho$; a quarter of the s.d. of $f$):

```{code-cell} ipython3
tol_rho = 2 * se_rho["ML_Lag, true basis"]
e_rho = abs(rho_sp - RHO2)
e_f = res2.loc["MLP + rho", "RMSE of f (held out)"]
ok2 = e_rho < tol_rho and e_f < f_h.std().item() / 4
print(f"check: |rho - {RHO2}| = {e_rho:.3f} < {tol_rho:.3f}; "
      f"RMSE of f = {e_f:.3f} < {f_h.std().item() / 4:.3f}: {ok2}")
z_lin = (ml2.rho - RHO2) / se_rho["ML_Lag (linear)"]
print(f"ML_Lag (linear): rho is {z_lin:.1f} SE from the true value")
assert ok2
```

- **MLP + $\rho$** recovers $\rho$; its error in $f$ is within a quarter of
  the s.d. of $f$, but well above the true-basis yardstick.
- **`ML_Lag`** cannot represent $f$. The part of $f$ it misses is spatially
  smooth, like the covariates, and $\hat\rho$ absorbs it: $\hat\rho$ is many
  SE too large.
- **MLP, no $\rho$** fits $E[y_i \mid x_i]$, which includes the neighbours'
  share of the mean. Its $\hat f$ is not $f$. It predicts $y$ better than the
  linear model, but worse than MLP + $\rho$.

### Training curves and the learned $f$

```{code-cell} ipython3
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
ax[0].plot(np.array(hist_sp["loss"]) / n2, label="MLP + ρ")
ax[0].plot(np.array(hist_ns["loss"]) / n2, label="MLP, no ρ")
ax[0].set(xlabel="epoch", ylabel="loss / n", title="Training loss")
ax[0].legend()
ax[1].plot(hist_sp["rho"], label="MLP + ρ")
ax[1].axhline(RHO2, color=figstyle.INK, ls="--", lw=1, label="true ρ")
ax[1].axhline(ml2.rho, color="C2", ls=":", lw=1.5, label="ML_Lag (linear)")
ax[1].set(xlabel="epoch", ylabel="ρ", title="ρ over epochs")
ax[1].legend();
```

```{code-cell} ipython3
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True,
                       layout="constrained")
lims = [f_h.min().item() - 0.5, f_h.max().item() + 2.5]
for a, (m, fh) in zip(ax, f_hat.items(), strict=True):
    a.scatter(f_h, fh, s=3, alpha=0.4)
    a.plot(lims, lims, "--", color=figstyle.INK_2, lw=1)
    a.set(title=m, xlabel="true f (held out)", xlim=lims, ylim=lims)
ax[0].set_ylabel("learned f")
plt.show()
fit = {m: np.polyfit(f_h.numpy(), fh.numpy(), 1) for m, fh in f_hat.items()}
pd.DataFrame({m: {"slope": s, "intercept": c, "mean(learned f - true f)":
                  (f_hat[m] - f_h).mean().item()} for m, (s, c) in fit.items()}).T.pipe(
    figstyle.fixed, decimals=2)
```

The network without $\rho$ lies above the diagonal, shifted up by about the
printed mean difference: it has absorbed the neighbours' share of the mean,
$\rho W (I - \rho W)^{-1} f$, into its own $f$.

The learned $f$ along each covariate, with the other held at 0, against the
true curves $0.5 + \sin(2x_1)$ and $0.5 + 0.5x_2^2$:

```{code-cell} ipython3
grid = torch.linspace(-2.5, 2.5, 201, dtype=DTYPE)
zero = torch.zeros_like(grid)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
for j, a in enumerate(ax):
    xg = torch.column_stack([grid, zero] if j == 0 else [zero, grid])
    a.plot(grid, f_true(xg), color=figstyle.INK, ls="--", lw=1.5, label="true f")
    with torch.no_grad():
        a.plot(grid, net_sp(xg).ravel(), label="MLP + ρ")
        a.plot(grid, torch.column_stack([torch.ones_like(grid), xg])
               @ torch.from_numpy(ml2.betas[:3].ravel()), label="ML_Lag (linear)")
        a.plot(grid, net_ns(xg).ravel(), label="MLP, no ρ")
    a.set(xlabel=f"$x_{j + 1}$ (other covariate at 0)",
          title=f"Learned f along $x_{j + 1}$")
ax[0].set_ylabel("f")
ax[1].legend()
plt.show()
```

- MLP + $\rho$ follows both true curves over the bulk of the data; it departs
  at the tails, where there are few cells.
- `ML_Lag` can only fit straight lines; it misses the curvature in $x_2$.
- MLP, no $\rho$ has the right shapes, shifted up by the neighbours' share
  of the mean.

### Held-out predictions

Each model's prediction of $y$ on the held-out map, $(I - \hat\rho W)^{-1}
\hat f(x)$, and its error:

```{code-cell} ipython3
pred2 = {m: resolvent(op2, rho_hat[m], fh[:, None]).ravel() for m, fh in f_hat.items()}
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
vmax = max(y2h.max().item(), pred2["MLP + rho"].max().item())
for a, (v, title) in zip(ax, [(y2h.ravel(), "held-out $y$"),
                              (pred2["MLP + rho"], "predicted $y$, MLP + ρ")], strict=True):
    im = figstyle.raster(a, op2.unflatten(v.numpy()), label="", title=title,
                         colorbar=False, vmin=0, vmax=vmax)
figstyle.colorbar_for(im, list(ax), label="y")
plt.show()

err2 = {m: (p - y2h.ravel()).numpy() for m, p in pred2.items()}
emax = max(np.abs(e).max() for e in err2.values())
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
for a, (m, e) in zip(ax, err2.items(), strict=True):
    im = figstyle.raster(a, op2.unflatten(e), label="", title=m.replace("rho", "ρ"),
                         signed=True,
                         colorbar=False, vmin=-emax, vmax=emax)
figstyle.colorbar_for(im, list(ax), label="predicted − held-out y")
plt.show()
```

- The errors of MLP + $\rho$ look like noise: no patches.
- `ML_Lag` misses in patches, where the covariates take values its straight
  lines cannot follow.
- MLP, no $\rho$ shows no patches either; its errors are a little larger
  than those of MLP + $\rho$ (RMSE of $y$ in the table above).

## 3. Real data: NCOVR counties, 1990

### Data

`NAT.shp` (in `libpysal.examples`) holds the National Consortium on Violence
Research (NCOVR) county data for the contiguous US, from the homicide atlas
behind {cite:t}`baller2001`. Specification as in {doc}`tutorial`, for all
counties:

| Variable | Meaning | Units |
|---|---|---|
| `HR90` | homicide rate (three-year average count centred on 1990) | per 100,000 people |
| `RD90` | resource deprivation | principal component, mean 0, s.d. 1 |
| `PS90` | population structure | principal component, mean 0, s.d. 1 |
| `UE90` | unemployment rate | % |
| `DV90` | divorce rate | % of males over 14 divorced |
| `MA90` | median age | years |

Preprocessing, with the rows left at each step:

```{code-cell} ipython3
yname, xnames = "HR90", ["RD90", "PS90", "UE90", "DV90", "MA90"]
steps = {}
libpysal.examples.load_example("NCOVR")  # downloads once
nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
steps["read NAT.shp"] = len(nat)
nat = nat.dropna(subset=[yname, *xnames])
steps["drop rows with a missing value"] = len(nat)
nat = nat.sort_values("FIPSNO").reset_index(drop=True)
steps["sort by FIPS code (fixed row order)"] = len(nat)
figstyle.counts(pd.Series(steps, name="counties").to_frame())
```

No county is removed. The outcome is not transformed:

```{code-cell} ipython3
summary = nat[[yname, *xnames]].describe().T[["mean", "std", "min", "max"]]
figstyle.fixed(summary.round(2) + 0.0, decimals=2, max_decimals=2)  # + 0.0: no "-0.00"
```

```{code-cell} ipython3
figstyle.choropleth(nat, yname, label="Homicides per 100,000 (1990)",
                    scheme="FisherJenks");
```

Homicide rates are highest across the South, from the Carolinas to Texas,
and in parts of the Southwest. A fifth of the
counties have no homicide in the period, so the classes are natural breaks
(Fisher–Jenks), not quantiles.

### Weights

Queen contiguity, row-standardized:

```{code-cell} ipython3
w3 = Graph.build_contiguity(nat, rook=False).transform("r")
describe_weights(w3.sparse.tocsr())
```

Every county has at least one neighbour and the map is one connected
component, so no island policy is needed.

### Linear $f$: gradient descent against `ML_Lag` and spreg

The predictors are on different scales, so gradient descent works on
standardized predictors, and the coefficients are converted back. spreg's
stray output (#117, part 1) is discarded again.

```{code-cell} ipython3
y3 = nat[[yname]].to_numpy(dtype=float)
x3 = nat[xnames].to_numpy(dtype=float)
n3 = len(y3)
mu3, sd3 = x3.mean(0), x3.std(0)
Y3 = torch.tensor(y3)
Z3 = torch.tensor((x3 - mu3) / sd3)
Z3c = torch.column_stack([torch.ones(n3, dtype=DTYPE), Z3])


def unstandardize(b):
    slopes = b[1:] / sd3
    return np.r_[b[0] - (slopes * mu3).sum(), slopes]


ml3 = torchspreg.ML_Lag(y3, x3, w3, method="ord", name_y=yname, name_x=xnames)
with contextlib.redirect_stdout(io.StringIO()):  # spreg 1.9.2 prints "ML_Lag" (#117)
    sp3 = spreg.ML_Lag(y3, x3, w3.to_W(), method="ord", name_y=yname, name_x=xnames)

nll3 = SpatialLagNLL(w3, method="ord")
lin3 = linear(6)
rho3, hist3 = train(nll3, Y3, Z3c, lin3, epochs=1000, name="3. linear, NCOVR")
gd3 = np.r_[unstandardize(lin3.weight.detach().numpy().ravel()), rho3]

cmp3 = pd.DataFrame({"gradient descent": gd3, "torchspreg ML_Lag": ml3.betas.ravel(),
                     "spreg ML_Lag": sp3.betas.ravel()}, index=ml3.name_x)
figstyle.fixed(cmp3, decimals=6)
```

```{code-cell} ipython3
d_gd = (cmp3["gradient descent"] - cmp3["torchspreg ML_Lag"]).abs().max()
d_sp = (cmp3["torchspreg ML_Lag"] - cmp3["spreg ML_Lag"]).abs().max()
d_ll = abs(-hist3["loss"][-1] - ml3.logll)
ok3 = d_gd < TOL and d_sp < TOL and d_ll < TOL
print(f"check: max |GD - ML_Lag| = {d_gd:.1e}, max |ML_Lag - spreg| = {d_sp:.1e}, "
      f"|log L difference| = {d_ll:.1e}, all < {TOL:g}: {ok3}")
assert ok3
```

The {term}`spatial error <spatial error model>` counterpart, $y = X\beta + u$ with $u = \lambda W u +
\varepsilon$, uses `SpatialErrorNLL` and reproduces `ML_Error` the same way:

```{code-cell} ipython3
me3 = torchspreg.ML_Error(y3, x3, w3, method="ord", name_y=yname, name_x=xnames)
with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # spreg 1.9.2 defects (#117)
    spe3 = spreg.ML_Error(y3, x3, w3.to_W(), method="ord", name_y=yname, name_x=xnames)
enll3 = SpatialErrorNLL(w3, method="ord")
lin3e = linear(6)
lam3, hist3e = train(enll3, Y3, Z3c, lin3e, epochs=1000, name="3. linear error, NCOVR")
gd3e = np.r_[unstandardize(lin3e.weight.detach().numpy().ravel()), lam3]
d_e = np.abs(gd3e - me3.betas.ravel()).max()
d_es = np.abs(me3.betas - spe3.betas).max()
ok3e = d_e < TOL and d_es < TOL
print(f"lambda: gradient descent {lam3:.9f}, ML_Error {me3.lam:.9f}, spreg {spe3.lam:.9f}")
print(f"check: max |GD - ML_Error| = {d_e:.1e}, max |ML_Error - spreg| = {d_es:.1e}, "
      f"both < {TOL:g}: {ok3e}")
assert ok3e
```

torchspreg and spreg differ more for `ML_Error` than for `ML_Lag`: their
scalar searches over $\lambda$ stop at slightly different points (printed).

### Nonlinear $f$

A small network replaces $X\beta$: 5 → 8 → 1 with tanh, 800 Adam steps at
learning rate 0.01, on the standardized predictors. As in part 2, training
stops after a fixed budget, so the network's log L is a lower bound on its
maximum. AIC counts the parameters of $f$ and $\rho$, as spreg's AIC does for
`ML_Lag`:

```{code-cell} ipython3
torch.manual_seed(0)
net3 = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(),
                           torch.nn.Linear(8, 1)).double()
rho3n, hist3n = train(nll3, Y3, Z3, net3, epochs=800, lr=0.01,
                      name="3. MLP + rho, NCOVR")
k_net = sum(p.numel() for p in net3.parameters()) + 1
ll_net = -hist3n["loss"][-1]
res3 = pd.DataFrame({
    "ML_Lag (linear)": {"rho": ml3.rho, "log L": ml3.logll,
                        "parameters": len(ml3.betas), "AIC": ml3.aic},
    "MLP + rho": {"rho": rho3n, "log L": ll_net, "parameters": k_net,
                  "AIC": 2 * k_net - 2 * ll_net}}).T
print(f"MLP + rho: loss change over the last 100 steps "
      f"{hist3n['loss'][-1] - hist3n['loss'][-101]:.1f}")
figstyle.fixed(res3.astype({"parameters": int}), "rho", "log L", "AIC", decimals=3)
```

Training on the NCOVR data:

```{code-cell} ipython3
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
ax[0].plot(np.array(hist3["loss"]) / n3, label="linear, gradient descent")
ax[0].plot(np.array(hist3n["loss"]) / n3, label="MLP + ρ")
ax[0].axhline(-ml3.logll / n3, color=figstyle.INK, ls="--", lw=1, label="ML_Lag")
ax[0].set(xlabel="epoch", ylabel="loss / n", title="Training loss")
ax[0].legend()
ax[1].plot(hist3["rho"], label="linear, gradient descent")
ax[1].plot(hist3n["rho"], label="MLP + ρ")
ax[1].axhline(ml3.rho, color=figstyle.INK, ls="--", lw=1, label="ML_Lag ρ̂")
ax[1].set(xlabel="epoch", ylabel="ρ", title="ρ over epochs")
ax[1].legend()
plt.show()
```

- Gradient descent on the linear model reaches the `ML_Lag` loss by about
  epoch 200 and stays there.
- MLP + $\rho$ passes below the `ML_Lag` line after about 200 epochs: its
  in-sample log L is higher (table above), and it is still falling at epoch
  800.
- Both overshoot $\rho$ early. The linear fit settles on $\hat\rho$ of
  `ML_Lag`; MLP + $\rho$ settles a little above it.

Where the network's $f$ departs from the linear $X\hat\beta$ of `ML_Lag`
(both before the spatial multiplier):

```{code-cell} ipython3
with torch.no_grad():
    f_net3 = net3(Z3).numpy().ravel()
xb3 = ml3.betas[0, 0] + x3 @ ml3.betas[1:-1, 0]
d3 = f_net3 - xb3
figstyle.diverging_map(nat, d3, label="network f − linear Xβ",
                       title="Nonlinear part of the mean");
print(f"network f − linear Xβ: s.d. {d3.std():.2f}, range {d3.min():.1f} to {d3.max():.1f} "
      f"(HR90 s.d. {y3.std():.2f})")
```

- The departures are small next to the spread of `HR90` (printed s.d.).
- Most counties are within half a standard deviation of the linear mean; the
  largest are scattered single counties and small groups, not whole regions.

- In-sample, the network gains more log-likelihood than its extra parameters
  cost in AIC. This suggests a nonlinear relation, no more: the Gaussian
  likelihood ignores the skew of `HR90`, and a held-out check needs a spatial
  cross-validation design (not covered here).
- $\hat\rho$ moves far less than in part 2: here the linear model's misfit
  is not what drives the spatial dependence.

## Training time and devices

The training runs on this page, on the CPU in float64. They are timed when
the page is built, so on the build machine (for the published site, a GitHub
Actions runner), not on the machine of the device results below:

```{code-cell} ipython3
print(f"built on {platform.system()} {platform.machine()}, "
      f"{torch.get_num_threads()} threads")
tt = pd.DataFrame(timings).T
tt["ms / epoch"] = 1e3 * tt["seconds"] / tt["epochs"]
figstyle.counts(tt.astype({"n": int, "epochs": int})).pipe(
    figstyle.fixed, "seconds", "ms / epoch", decimals=2)
```

`benchmarks/spatial_ml_devices.py` trains the part 2 model (with the
matrix-free `method="cheb"`) for the same 1,500 epochs on larger rasters, on
the CPU and on the Apple GPU ({term}`MPS`, float32 only), each configuration
in a fresh process. Total time is setup plus every epoch. Recorded results:

```{code-cell} ipython3
rec = json.loads((Path(torchspreg.__file__).parents[1] / "benchmarks" / "results"
                  / "spatial-ml-devices-apple-m2.json").read_text())
env = rec["environment"]
print(f"{env['cpu']}, torch {env['packages']['torch']}, recorded {rec['created_utc'][:10]}; "
      f"{rec['design']['epochs']:,} epochs, median per epoch over the last "
      f"{rec['design']['timed_epochs']:,}")
dev = pd.DataFrame(rec["results"])
dev["ms / epoch"] = 1e3 * dev["epoch_median_s"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for (device, dtype), g in dev.groupby(["device", "dtype"], sort=False):
    label = f"{device.upper()}, {dtype}"
    ax[0].loglog(g["n"], g["ms / epoch"], "o-", label=label)
    ax[1].loglog(g["n"], g["total_s"], "o-", label=label)
ax[0].set(xlabel="cells n", ylabel="ms per epoch (median)", title="Time per epoch")
ax[1].set(xlabel="cells n", ylabel="seconds",
          title=f"Total training time, {rec['design']['epochs']:,} epochs")
ax[0].legend()
plt.show()
dev = dev.rename(columns={"setup_s": "setup (s)", "total_s": "total (s)",
                          "peak_memory_gib": "peak memory (GiB)"})
dev["n"] = dev["n"].map("{:,}".format)
cols = ["setup (s)", "ms / epoch", "total (s)", "peak memory (GiB)"]
figstyle.fixed(dev.set_index(["n", "device", "dtype"])[cols], *cols, decimals=2)
```

- At 1,600 cells the CPU is faster than MPS in both dtypes.
- At 40,000 cells MPS beats the CPU in float64, but not in float32.
- At a million cells, MPS and the CPU in float32 take about the same time
  per epoch; the CPU in float64 takes about twice as long.
- In total, 1,500 epochs on a million cells take about 3 minutes on MPS or
  the CPU in float32, and about 6 minutes on the CPU in float64. Setup
  (building the operator and the Chebyshev moments) is under 20 seconds of
  that.

## Where next

| Topic | Page |
|---|---|
| The loss on its own, with `method="cheb"` | {doc}`differentiable` |
| Simulating spatial data | {doc}`simulation` |
| Millions of cells, GPUs | {doc}`raster` |
| Spatial lag and error models step by step | {doc}`tutorial` |
