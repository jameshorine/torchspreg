---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
tutorial:
  order: 40
  summary: Which log-determinant and which device for a raster of 10³ to 10⁷ cells?
---

# Tutorial: a raster from 10³ to 10⁷ cells

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

This tutorial fits {term}`spatial lag <spatial lag model>` and error models on a {term}`raster` with nodata
cells, and asks what changes as the raster grows from 10³ to 10⁷ cells:

1. simulate a masked raster with known parameters;
2. build {term}`rook <rook contiguity>` and {term}`queen <queen contiguity>` weights and check them against libpysal;
3. check the estimators against spreg at 10³ cells;
4. fit at 10⁵ cells: exact against {term}`Chebyshev <Chebyshev log-determinant>`, CPU against GPU;
5. map the data, the fitted spatial lag and cell-level {term}`direct impacts <direct impact>`;
6. read the recorded timings, 10³ to 10⁷ cells.

## The raster

The raster is simulated, so the true parameters are known and the page
needs no download. It mimics a satellite product over an island:

| Layer | Definition | Role |
|---|---|---|
| land | inside a wavy coastline | valid |
| islets | 60 small discs at random positions (seed 0); those in the sea are islets | valid; separate components |
| lake | a disc inside the island | nodata |
| gaps | 2% of cells at random (seed 1), as cloud or sensor dropouts | nodata |

The grid covers the unit square at any resolution, so every size has the
same geography. The benchmark script
[`benchmarks/tutorial_raster.py`](https://github.com/jameshorine/torchspreg/blob/dev/benchmarks/tutorial_raster.py)
uses the same code.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
```

```{code-cell} ipython3
import io
import json
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spreg
import torch
import xarray as xr
from libpysal.graph import Graph
from scipy.sparse.csgraph import connected_components

import figstyle
import torchspreg
from torchspreg import RasterWeights, SpatialError, SpatialLag, dgp, i_multipliers

figstyle.use()


def layers(side, seed=0):
    """Land, islets, lake and gap masks on a side x side grid of the unit square."""
    c = (np.arange(side) + 0.5) / side
    yy, xx = np.meshgrid(c, c, indexing="ij")
    r, th = np.hypot(xx - 0.5, yy - 0.5), np.arctan2(yy - 0.5, xx - 0.5)
    land = r < 0.42 + 0.04 * np.sin(3 * th) + 0.03 * np.cos(7 * th)
    rng = np.random.default_rng(seed)
    centres, radii = rng.random((60, 2)), rng.uniform(0.002, 0.012, 60)
    islets = np.zeros_like(land)
    for (cx, cy), rad in zip(centres, radii, strict=True):
        islets |= np.hypot(xx - cx, yy - cy) < rad
    lake = np.hypot(xx - 0.62, yy - 0.40) < 0.08
    gaps = np.random.default_rng(seed + 1).random((side, side)) < 0.02
    return {"land": land, "islets": islets & ~land, "lake": lake, "gaps": gaps}
```

Preparation, step by step. A cell with no valid rook neighbour has no
neighbours' average, so it is dropped (the {term}`island <isolate>` policy); islets of two or
more cells stay, as separate components:

```{code-cell} ipython3
def study_mask(side):
    """Valid cells, and the cells left after each step."""
    lay = layers(side)
    steps = {"grid": side * side}
    mask = lay["land"] | lay["islets"]
    steps["land and islets"] = int(mask.sum())
    mask &= ~lay["lake"]
    steps["minus lake"] = int(mask.sum())
    mask &= ~lay["gaps"]
    steps["minus gaps"] = int(mask.sum())
    op = RasterWeights(mask, "rook")
    mask &= op.unflatten(np.diff(op.to_scipy().indptr), 0) > 0  # neighbours
    steps["minus isolated cells"] = int(mask.sum())
    return mask, steps


SMALL, STUDY = 43, 427  # sides: about 10^3 and 10^5 valid cells
masks, steps = {}, {}
for side in (SMALL, STUDY):
    masks[side], steps[f"{side} x {side}"] = study_mask(side)
steps = pd.DataFrame(steps)
removed = (-steps.diff()).fillna(0).astype(int)
figstyle.counts(steps.join(removed.rename(columns=lambda c: f"removed ({c})")))
```

* Observations are the valid cells in row-major (C) order, the order of
  libpysal and of `RasterWeights.flatten`.
* The analysis uses the 427 × 427 grid (about 10⁵ cells); the 43 × 43 grid
  (about 10³) serves the checks against libpysal and spreg.

## The data

| Variable | Definition |
|---|---|
| `x1` | a spatially autocorrelated field: $(I - 0.9W)^{-1}z$, $z \sim N(0, 1)$, standardized |
| `x2` | $N(0, 1)$ noise |
| $\varepsilon$ | $N(0, 1)$ |
| lag model | $y = (I - \rho W)^{-1}(X\beta + \varepsilon)$, $\rho = 0.7$ |
| error model | $y = X\beta + (I - \lambda W)^{-1}\varepsilon$, $\lambda = 0.7$ |

with $X = [1, x_1, x_2]$, $\beta = (1, 2, -1)$ and $W$ {term}`row-standardized` rook
contiguity. All variables are unitless. {mod}`torchspreg.dgp` draws from
`numpy.random.default_rng(0)` and applies $(I - \rho W)^{-1}$ without a
matrix ({doc}`simulation`):

```{code-cell} ipython3
BETA, RHO = np.array([1.0, 2.0, -1.0]), 0.7
TRUTH = np.r_[BETA, RHO]


def simulate(mask, model, seed=0):
    """X = [1, x1, x2] and y of the lag or error model on the masked raster."""
    op = RasterWeights(mask, "rook")
    rng = np.random.default_rng(seed)
    z = dgp.make_x(rng, op.n, mu=(0, 0), varu=(1, 1), method="normal")
    x1 = dgp.dgp_errproc(z[:, :1], op, lam=0.9, imethod="auto")
    x = torch.cat([(x1 - x1.mean()) / x1.std(), z[:, 1:]], dim=1)
    u = dgp.make_error(rng, op.n)
    xb = dgp.make_xb(x, BETA)
    if model == "lag":
        y = dgp.dgp_lag(u, xb, op, rho=RHO, imethod="auto")
    else:
        y = dgp.dgp_sperror(u, xb, op, lam=RHO, imethod="auto")
    return y.numpy(), np.column_stack([np.ones(op.n), x.numpy()])


data = {(side, model): simulate(masks[side], model)
        for side in (SMALL, STUDY) for model in ("lag", "error")}
```

Blank cells are sea, lake or gaps. The full island on the left; on the
right, the window in the box, between the lake and the east coast. `x1`
comes in patches, and the lag model's $y$ follows them:

```{code-cell} ipython3
op = RasterWeights(masks[STUDY], "rook")
y, X = data[STUDY, "lag"]
WINDOW = np.s_[110:230, 250:420]  # rows, columns of the zoomed window


def show(ax, values, title, window=WINDOW, label="value", **kw):
    figstyle.raster(ax, op.unflatten(values)[window], label=label, title=title, **kw)


fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
show(axes[0], y[:, 0], "y, lag model", window=np.s_[:, :], label="y", signed=True)
axes[0].add_patch(plt.Rectangle((250, 110), 170, 120, fill=False,
                              color=figstyle.INK, linewidth=1.2))
show(axes[1], X[:, 1], "x1, window", label="x1", signed=True)
show(axes[2], y[:, 0], "y, window", label="y", signed=True)
```

## Weights

`RasterWeights` stores no matrix: $Wy$ is the mean of shifted copies of the
grid (a {term}`stencil`). Rook counts the 4 edge neighbours, queen also the 4 corners:

```{code-cell} ipython3
def describe(op):
    card = np.diff(op.to_scipy().indptr)  # neighbours of each cell
    return {"cells": op.n, "nonzero weights": int(card.sum()),
            "mean neighbours": f"{card.mean():.2f}",
            "isolated cells": op.n_isolates,
            "components": op.n_unit + op.n_isolates,
            **{f"{k} neighbours": int((card == k).sum()) for k in range(1, 9)}}


_, component = connected_components(op.to_scipy(), directed=False)
size = np.sort(np.bincount(component))[::-1]
print(f"rook components: the island ({size[0]:,} cells) and {len(size) - 1} "
      f"islets ({size[1:].min()} to {size[1:].max()} cells)")
pd.DataFrame({c: describe(RasterWeights(masks[STUDY], c))
              for c in ("rook", "queen")}, dtype=object).map(
    lambda v: v if isinstance(v, str) else f"{v:,}")
```

* Most cells have the full 4 or 8 neighbours; cells on the coast, the lake
  and the gaps have fewer.
* No cell is isolated: the island policy dropped them.
* Discs that fall on the island merge with it, and touching discs merge
  with each other; the rest are the islets above. Each component adds an
  eigenvalue 1 to $W$ (and, for rook, $-1$); every {term}`log-determinant` method
  handles them exactly.
* The other sizes are in the {ref}`table by size <tutorial-raster-sizes>`.

The models use rook, as the simulation does.

### Same weights as libpysal

`RasterWeights.from_dataarray` reads the nodata value of an `xarray`
raster, as `libpysal.graph.Graph.build_raster_contiguity` does. On the
small grid before the island policy (so with isolated cells), the two give
the same matrix, entry for entry, in the same order. Each valid cell holds
its own id, so the order check can fail:

```{code-cell} ipython3
def to_dataarray(valid, values):
    """A raster with -9999 as nodata outside ``valid``; y runs north to south."""
    c = (np.arange(valid.shape[0]) + 0.5) / valid.shape[0]
    return xr.DataArray(np.where(valid, values, -9999.0), dims=("y", "x"),
                        coords={"y": c[::-1], "x": c}, attrs={"nodata": -9999.0})


lay = layers(SMALL)
raw = (lay["land"] | lay["islets"]) & ~lay["lake"] & ~lay["gaps"]
da = to_dataarray(raw, np.arange(SMALL * SMALL, dtype=float).reshape(SMALL, SMALL))

rows = {}
for contiguity in ("rook", "queen"):
    g = Graph.build_raster_contiguity(da, rook=contiguity == "rook").transform("r")
    ts = RasterWeights.from_dataarray(da, contiguity)
    ids_libpysal = da.to_series().loc[g.unique_ids].to_numpy()
    same_order = np.array_equal(ts.flatten(da.values), ids_libpysal)
    rows[contiguity] = {
        "cells (libpysal, torchspreg)": (g.n, ts.n),
        "isolated (libpysal, torchspreg)": (len(g.isolates), ts.n_isolates),
        "components (libpysal, torchspreg)": (g.n_components,
                                              ts.n_unit + ts.n_isolates),
        "entries that differ": (g.sparse.tocsr() != ts.to_scipy()).nnz,
        "same order": same_order,
    }
pd.DataFrame(rows)
```

## Check against spreg at 10³ cells

`ML_Lag` and `ML_Error` take spreg's arguments and accept a
`RasterWeights` directly. Each log-determinant method is checked against
spreg with the same method; spreg has no {term}`matrix-free` method, so `cheb` and
`mc` are checked against spreg's `LU`. spreg gets its own weights, built by
libpysal from the study raster:

```{code-cell} ipython3
w_small = RasterWeights(masks[SMALL], "rook")
W_libpysal = (Graph.build_raster_contiguity(to_dataarray(masks[SMALL], 1.0), rook=True)
              .transform("r").to_W())
print("libpysal W vs torchspreg, entries that differ:",
      (W_libpysal.sparse != w_small.to_scipy()).nnz)
pairs = {"full": "full", "ord": "ord", "lu": "LU", "cheb": "LU", "mc": "LU"}


def rel(a, b):
    return np.max(np.abs(np.asarray(a) - b) / np.abs(b))


rows, spreg_fits = [], {}
for model in ("lag", "error"):
    y, X = data[SMALL, model]
    cls = torchspreg.ML_Lag if model == "lag" else torchspreg.ML_Error
    ref_cls = spreg.ML_Lag if model == "lag" else spreg.ML_Error
    for ours, theirs in pairs.items():
        ts = cls(y, X[:, 1:], w_small, method=ours)
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")  # spreg's scipy warnings
            sp = spreg_fits[model, theirs] = ref_cls(y, X[:, 1:], W_libpysal,
                                                     method=theirs)
        rows.append({"model": model, "torchspreg": ours, "spreg": theirs,
                     "spatial, abs. diff": abs(ts.betas[-1, 0] - sp.betas[-1, 0]),
                     "betas, rel. diff": rel(ts.betas[:-1], sp.betas[:-1]),
                     "s.e., rel. diff": rel(ts.std_err, sp.std_err),
                     "logL, rel. diff": rel(ts.logll, sp.logll),
                     "max |diff| / s.e.": np.max(np.abs(ts.betas - sp.betas).ravel()
                                                 / sp.std_err)})
check = pd.DataFrame(rows)
exact = check["torchspreg"].isin(["full", "ord", "lu"])
print("full, ord, lu: every difference below 1e-6:",
      bool((check.loc[exact].iloc[:, 3:7] < 1e-6).all().all()))
print("cheb, mc: estimates within 0.25 s.e. of spreg LU:",
      bool((check.loc[~exact, "max |diff| / s.e."] < 0.25).all()))
check.set_index(["model", "torchspreg", "spreg"]).map("{:.1e}".format)
```

* The exact methods reproduce spreg, {term}`standard errors <standard error>` included.
* `cheb` moves the estimates by far less than the 0.25 s.e. tolerance;
  `mc` moves them more.
* 0.25 s.e. is the benchmark suite's rule for approximate log-determinants;
  at 10⁵ cells the page checks a tighter 0.05.

spreg's `ord` takes the eigenvalues from the symmetric matrix similar to
$W$ {cite:p}`ord1975`, and keeps that matrix for the standard errors. The
trace $\operatorname{tr}(M^\top M)$, $M = W(I - \rho W)^{-1}$, changes
under similarity, so its standard errors differ from its own `full` and
`LU`. torchspreg's `ord` keeps spreg's choice:

```{code-cell} ipython3
for model in ("lag", "error"):
    se_ord, se_lu = (spreg_fits[model, m].std_err[-1] for m in ("ord", "LU"))
    print(f"{model}: spreg s.e. of the spatial parameter, ord {se_ord:.5f}, "
          f"LU {se_lu:.5f} ({se_ord / se_lu - 1:+.2%})")
```

## Which log-determinant at which size

The likelihood needs $\log|I - \rho W|$ at every trial $\rho$:

| Method | How | Memory | Use up to |
|---|---|---|---|
| `full` | dense LU of $I - \rho W$ | $8n^2$ bytes | a few thousand cells |
| `ord` | eigenvalues of $W$, once {cite:p}`ord1975` | $8n^2$ bytes | a few thousand cells |
| `lu` | sparse LU of $I - \rho W$ | grows with the nonzeros the factorization adds (fill-in) | about 10⁵ cells |
| `cheb` | Chebyshev series in traces of $W$ {cite:p}`pace2004` | linear in $n$ | any size; needs a symmetric pattern, as rook and queen are |
| `mc` | Taylor series in traces of $W$ {cite:p}`barry1999` | linear in $n$ | any size; any row-standardized $W$ |

`cheb` and `mc` estimate the traces from random {term}`probes <probe>`
{cite:p}`hutchinson1990`, once per fit, on the fit's device. At 10⁵ cells
the dense methods would need

```{code-cell} ipython3
n = int(masks[STUDY].sum())
print(f"8 n^2 = {8 * n**2 / 2**30:,.0f} GiB for n = {n:,}")
```

so the comparison below uses `lu`, the exact method that still fits, as
the reference.

## Exact against Chebyshev at 10⁵ cells

`SpatialLag` and `SpatialError` are the estimators behind `ML_Lag` and
`ML_Error`; they take the {term}`weights operator` and return the estimates and
standard errors without spreg's summary attributes:

```{code-cell} ipython3
fits = {}
for model, cls in [("lag", SpatialLag), ("error", SpatialError)]:
    y, X = data[STUDY, model]
    for method in ("lu", "cheb"):
        fits[model, method] = cls(op, method=method).fit(y, X)

rows = {}
for model in ("lag", "error"):
    lu, cheb = fits[model, "lu"], fits[model, "cheb"]
    se = lu.std_err
    for i, name in enumerate(["const", "x1", "x2", "rho" if model == "lag" else "lambda"]):
        rows[model, name] = {
            "truth": TRUTH[i], "lu": lu.betas[i, 0], "cheb": cheb.betas[i, 0],
            "s.e.": se[i], "(cheb - lu) / s.e.": (cheb.betas[i, 0] - lu.betas[i, 0]) / se[i],
            "(lu - truth) / s.e.": (lu.betas[i, 0] - TRUTH[i]) / se[i],
            "(cheb - truth) / s.e.": (cheb.betas[i, 0] - TRUTH[i]) / se[i]}
est = pd.DataFrame(rows).T
print("cheb within 0.05 s.e. of lu:", bool((est["(cheb - lu) / s.e."].abs() < 0.05).all()))
print("truth within 3 s.e., lu and cheb:",
      bool(est[["(lu - truth) / s.e.", "(cheb - truth) / s.e."]].abs().lt(3).all().all()))
agree = {"(cheb - lu) / s.e.": est["(cheb - lu) / s.e."].map("{:.1e}".format)}
figstyle.fixed(est, "truth", "lu", "cheb", "s.e.").pipe(
    figstyle.fixed, "(lu - truth) / s.e.", "(cheb - truth) / s.e.", decimals=2).assign(**agree)
```

* `cheb` and `lu` agree to within a hundredth of a standard error.
* Both recover the truth: every estimate is within 3 standard errors of it.

## On a GPU: float32

Pass `device="mps"` (Apple silicon) or `device="cuda"`. {term}`MPS` has no {term}`float64 <dtype>`,
so products with $W$ and the trace probes run in float32; the search over
$\rho$ and the information matrix stay in float64 on the CPU. The cell
below uses the GPU of the machine that builds the page; the published docs
are built without one, so there it runs float32 on the CPU:

```{code-cell} ipython3
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
op32 = RasterWeights(masks[STUDY], "rook", device=device, dtype=torch.float32)

rows = {}
for model, cls in [("lag", SpatialLag), ("error", SpatialError)]:
    y, X = data[STUDY, model]
    f64 = fits[model, "cheb"]
    f32 = cls(op32, method="cheb").fit(y, X)
    rows[model] = {"float32 - float64, max / s.e.":
                   np.max(np.abs(f32.betas - f64.betas).ravel() / f64.std_err),
                   "s.e. max rel. diff": np.max(np.abs(f32.std_err / f64.std_err - 1))}
print(f"float32 on {device} against float64 on cpu, both cheb")
pd.DataFrame(rows).T.map("{:.1e}".format)
```

The recorded benchmark run ([`tutorial-raster-small-apple-m2.json`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/results/tutorial-raster-small-apple-m2.json); see {ref}`Timings <tutorial-raster-timings>`)
holds `cheb` fits on MPS in float32 and on the CPU in float64 at each size. At
n ≈ 10³ every fit's standard errors are a dense solve on the CPU, inside the
timed fit, on MPS too:

```{code-cell} ipython3
:tags: [remove-input]

root = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "benchmarks" / "results").is_dir())
rec = json.loads((root / "benchmarks/results/tutorial-raster-small-apple-m2.json").read_text())
env = rec["environment"]
by = {(r["n"], r["model"], r["label"]): r for r in rec["results"] if "skipped" not in r}


def estimates(r):
    return np.r_[r["betas"], r["spatial"]], np.r_[r["std_err"], r["se_spatial"]]


rows = {}
for (n_, model, label), r in by.items():
    if label == "cheb mps":
        (b32, _), (b64, se) = estimates(r), estimates(by[n_, model, "cheb cpu"])
        rows[f"{n_:,}", model] = {"MPS float32 - CPU float64, max / s.e.":
                                  np.max(np.abs(b32 - b64) / se)}
print(f"recorded on {env['cpu']}, MPS float32 against CPU float64, both cheb")
pd.DataFrame(rows).T.rename_axis(["cells", "model"]).map("{:.1e}".format)
```

float32 moves the estimates far less than `cheb` differs from `lu` (the
table above): precision is not what limits a GPU fit.

## Maps: fitted lag and direct impacts

In the lag model, $\hat\rho W y$ is the part of each cell's value that comes
from its neighbours:

```{code-cell} ipython3
y, X = data[STUDY, "lag"]
lag = fits["lag", "lu"]
rho_hat, b1 = lag.spatial, lag.betas[1, 0]
fitted_lag = rho_hat * op.matmat(torch.from_numpy(y[:, 0])).numpy()
```

A unit change in `x1` in cell $i$ changes $y_i$ by
$\beta_1 [(I - \rho W)^{-1}]_{ii}$, the cell's **direct impact**
{cite:p}`lesage2009`. `i_multipliers` gets that diagonal without the
inverse, by probing: solves with vectors whose nonzero cells are more than
`distance` links apart. On the small grid, distance 8 matches the exact
diagonal:

```{code-cell} ipython3
exact_d = i_multipliers(w_small, rho_hat, diag="exact")["Direct"]
probed_d = i_multipliers(w_small, rho_hat, diag="probing", distance=8)["Direct"]
print(f"probing (distance 8) vs exact, max relative difference: "
      f"{np.max(np.abs(probed_d / exact_d - 1)):.1e}")
```

At 10⁵ cells:

```{code-cell} ipython3
imp = i_multipliers(op, rho_hat, diag="probing", distance=8)
direct = b1 * imp["Direct"].to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
show(axes[0], fitted_lag, r"fitted spatial lag $\hat\rho Wy$, window", signed=True,
     label=r"$\hat\rho Wy$")
show(axes[1], direct, "direct impact of x1, window", label="impact",
     vmax=np.quantile(direct, 0.999))  # clip the islet maximum (see below)

card = np.diff(op.to_scipy().indptr)
on_island = component == np.argmax(np.bincount(component))
print(f"beta_1 = {b1:.4f}; direct impact: min {direct.min():.4f}, "
      f"mean {direct.mean():.4f}, max {direct.max():.4f}")
top = np.argmax(direct)
print(f"max: a cell with {card[top]} neighbours, each with "
      f"{set(card[op.to_scipy().tocsr()[[top]].indices].tolist())} neighbour(s), in a "
      f"{np.bincount(component)[component[top]]}-cell islet; "
      f"beta_1 / (1 - rho^2) = {b1 / (1 - rho_hat**2):.4f}")
by_card = (pd.Series(direct[on_island]).groupby(card[on_island]).mean()
           .rename_axis("rook neighbours").to_frame("mean direct impact, main island"))
figstyle.fixed(by_card)
```

* The fitted lag repeats the pattern of $y$.
* The direct impact exceeds $\hat\beta_1$ everywhere: part of a change
  returns to the cell through its neighbours.
* The maximum is the centre of a small T-shaped islet. Its neighbours have
  no other neighbour, so every step away returns in the next, and
  $[(I - \rho W)^{-1}]_{ii} = 1/(1 - \rho^2)$.
* On the main island it is largest on the coast, the lake shore and around
  gaps (the table by neighbour count). There the neighbours have fewer
  neighbours of their own, so each puts more weight back on the cell.

(tutorial-raster-timings)=
## Timings, 10³ to 10⁷ cells

The page does not time large rasters. `benchmarks/tutorial_raster.py`
times each {term}`combination` in a fresh process ({ref}`protocol <tutorial-raster-protocol>`);
its small configuration (10³ to 10⁵ cells, CPU and MPS) is recorded in
[`tutorial-raster-small-apple-m2.json`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/results/tutorial-raster-small-apple-m2.json).
First, the recorded rasters are this page's:

```{code-cell} ipython3
:tags: [remove-input]

recorded = {r["side"]: r for r in rec["design"]["rasters"]}
print("same cells at each step:", all(
    recorded[s]["steps"] == steps[f"{s} x {s}"].to_dict() for s in (SMALL, STUDY)))
rho_small = SpatialLag(w_small, method="lu").fit(*data[SMALL, "lag"]).spatial
print("same rho-hat at 10^3 cells:",
      abs(by[int(masks[SMALL].sum()), "lag", "lu cpu"]["spatial"] - rho_small) < 1e-10)
print(f"{env['cpu']}, {env['memory_gib']:.0f} GiB, {env['threads']['torch_threads']} threads; "
      f"torch {env['packages']['torch']}, spreg {env['packages']['spreg']}; "
      f"commit {env['git_commit'][:7]}; median of {rec['settings']['repeat']} fits "
      f"after {rec['settings']['warmup']} warm-up; load average "
      f"{rec['settings']['load_average']['start'][0]} at start, "
      f"{rec['settings']['load_average']['end'][0]} at end")
```

(tutorial-raster-sizes)=
### Cells and weights at each size

The script counts cells and weights at every size, 10⁶ and 10⁷ included,
on the grid (no fit, no matrix):

```{code-cell} ipython3
:tags: [remove-input]

sizes = {}
for r in rec["design"]["rasters"]:
    st = list(r["steps"].values())  # grid, land and islets, minus lake, gaps, isolated
    sizes[f"{r['side']} x {r['side']}"] = {
        "grid cells": st[0],
        **{f"removed: {k}": a - b for k, a, b in zip(
            ("sea", "lake", "gaps", "isolated cells"), st[:-1], st[1:], strict=True)},
        "valid cells": r["n"],
        **{f"{c} nonzero weights": r[c]["nonzero"] for c in ("rook", "queen")},
        "isolated cells (rook, queen)": (r["rook"]["isolates"], r["queen"]["isolates"]),
        "components (rook, queen)": (r["rook"]["components"], r["queen"]["components"]),
    }
pd.DataFrame(sizes, dtype=object).map(
    lambda v: f"{v:,}" if isinstance(v, (int, np.integer)) else v)
```

* No size has an isolated cell after the island policy. At 43 × 43 no islet
  survives, so the raster is one component.

### Time and memory

torchspreg times include building `RasterWeights`; spreg's libpysal W is
built untimed. Time is the median of the timed fits (the IQR is in the
JSON); memory is the process's peak. Lag model (error-model times are in
the JSON). "—": not measured, either beyond the method's size limit or
pending: 10⁶ and 10⁷ cells
([#2](https://github.com/jameshorine/torchspreg/issues/2)) and CUDA
([#48](https://github.com/jameshorine/torchspreg/issues/48)):

```{code-cell} ipython3
:tags: [remove-cell]

lag = pd.DataFrame([{"method": r["label"], "n": r["n"], "time": r["stats"]["median"],
                     "memory": r["peak_memory_gib"]}
                    for r in rec["results"] if r["model"] == "lag" and "skipped" not in r])
order = ["full cpu", "ord cpu", "lu cpu", "cheb cpu", "mc cpu", "cheb mps", "spreg LU"]
sizes = sorted(r["n"] for r in rec["design"]["rasters"])


def by_size(value):
    t = lag.pivot(index="method", columns="n", values=value).reindex(order, columns=sizes)
    t = figstyle.fixed(t, *t.columns, decimals=3).replace("NaN", "—")
    return t.rename(columns="{:,}".format).rename_axis(index=None, columns="valid cells")
```

Median time (s):

```{code-cell} ipython3
:tags: [remove-input]

by_size("time")
```

Peak memory (GiB):

```{code-cell} ipython3
:tags: [remove-input]

by_size("memory")
```

Speed ratios at the largest recorded size (median times):

```{code-cell} ipython3
:tags: [remove-input]

n5 = max(n for n, _, _ in by)
med = {(m, k): by[n5, m, k]["stats"]["median"] for m in ("lag", "error")
       for k in ("cheb cpu", "cheb mps", "lu cpu", "mc cpu")}
pd.DataFrame({m: {"lu cpu ÷ cheb cpu": med[m, "lu cpu"] / med[m, "cheb cpu"],
                  "mc cpu ÷ cheb cpu": med[m, "mc cpu"] / med[m, "cheb cpu"],
                  "cheb cpu ÷ cheb mps": med[m, "cheb cpu"] / med[m, "cheb mps"]}
              for m in ("lag", "error")}).T.pipe(figstyle.fixed, decimals=2).rename_axis(
    index=None, columns=f"{n5:,} cells")
```

Largest distance from `lu`, in `lu`'s standard errors (every recorded
equivalence check passed):

```{code-cell} ipython3
:tags: [remove-input]

assert rec["equivalence"]["passed"]
dist = pd.DataFrame({(f"{n_:,}", model): {
    lab: max(r["equivalence"]["d_spatial_in_se"], r["equivalence"]["max_d_beta_in_se"])
    for lab in ("cheb cpu", "cheb mps", "mc cpu") if (r := by[n_, model, lab])}
    for (n_, model, lab) in by if lab == "lu cpu"}).T
dist.map("{:.1e}".format).rename_axis(["valid cells", "model"])
```

* At 10³ cells every method takes a fraction of a second, and the exact
  `lu` is the fastest.
* At 10⁵ cells the dense methods are out of reach. On the CPU, `cheb` and
  `mc` are faster than `lu`, and `mc` is the fastest; `cheb` stays closer
  to `lu`. On the GPU, `cheb` is faster again.
* `cheb`'s distance from `lu` does not fall steadily with size: it is
  largest at 10⁴ cells, still under 0.05 s.e.
* Peak memory at 10⁵ cells is lower for `cheb` than for `lu`; most of it
  is the interpreter and libraries, as the 10³ and 10⁴ columns show.
* The 10⁶ and 10⁷ columns and {term}`CUDA` wait for the benchmark machine
  ([#2](https://github.com/jameshorine/torchspreg/issues/2)) and CUDA
  timing ([#48](https://github.com/jameshorine/torchspreg/issues/48)),
  whose run replaces these laptop times. The load average at the end
  includes the benchmark's own threads.

(tutorial-raster-protocol)=
### Protocol

* Each {term}`combination` (estimation method, device) runs in a fresh process: one cold fit, then
  warm-up fits, then the timed fits. The device is synchronized before each
  timer starts and stops.
* The data are simulated untimed; building `RasterWeights` and the
  estimator is timed.
* The JSON records CPU and GPU, memory, threads, package versions, git
  commit, dtype, every estimate and check.
* `--config full` adds 10⁶ and 10⁷ cells, 30 timed fits and spreg up to
  2·10⁴ cells, for the benchmark machine:

```bash
python benchmarks/tutorial_raster.py --config small --devices cpu mps
python benchmarks/tutorial_raster.py --config full --devices cpu cuda
```

## Where next

| Topic | Page |
|---|---|
| Raster weights, impacts, xarray | {doc}`raster` |
| Simulating spatial data | {doc}`simulation` |
| The other log-determinant methods on real data | {doc}`california` |
| Spatial lag or error, from start to finish | {doc}`tutorial` |
