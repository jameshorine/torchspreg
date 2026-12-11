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
  order: 50
  summary: Choosing a model by a sequence of tests
---

# Specification search

:::{note}
This page also runs spreg, which is optional: `pip install "torchspreg[spreg]"` ({doc}`../installation`).
:::

Five strategies {cite:p}`anselin2024spsearch` choose a spatial model from
tests, as `spreg.spsearch` does:

| Function | Starts from | Decides by | Labels |
|---|---|---|---|
| {func}`~torchspreg.stge_classic` | {term}`OLS` | {term}`LM tests <LM test>`, then AK test of GM_Lag {cite:p}`florax2003` | OLS, LAG, ERROR, SARSAR (+ `r`, `_BR`/`_Br`, `_Nr`) |
| {func}`~torchspreg.stge_kb` | OLS | Koley-Bera tests {cite:p}`koley2024` | OLS, LAG, {term}`SLX`, SDM |
| {func}`~torchspreg.stge_pre` | OLS | Koley-Bera pre-test for SLX, then as classic | ... and SLX, SDM, SLX-ERR, GNS |
| {func}`~torchspreg.gets_gns` | GNS ({term}`GMM`) | z tests, common factor test | OLS to GNS |
| {func}`~torchspreg.gets_sdm` | SDM (GM_Lag) | z, common factor, AK and LM error tests | OLS to GNS |

Each returns spreg's label and the final model. Every fit and test is the
{term}`matrix-free` torchspreg counterpart, so a search runs at {term}`raster` scale.

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: dependencies raise FutureWarnings unrelated to this page.
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)  # in spreg
```

```{code-cell} ipython3
import contextlib
import io
import time

import geopandas as gpd
import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spreg
from libpysal.graph import Graph

import figstyle
import torchspreg
from torchspreg import RasterWeights, dgp

figstyle.use()

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=True).transform("r")
y = gdf[["CRIME"]].to_numpy()
x = gdf[["INC", "HOVAL"]].to_numpy()
names = dict(name_y="CRIME", name_x=["INC", "HOVAL"], name_ds="columbus", name_w="rook")
```

## Same labels as spreg

```{code-cell} ipython3
strategies = ["stge_classic", "stge_kb", "stge_pre", "gets_gns", "gets_sdm"]
rows = {}
for p in (0.01, 0.05):
    for f in strategies:
        ours, _ = getattr(torchspreg, f)(y, x, w, p_value=p, mprint=False)
        with contextlib.redirect_stdout(io.StringIO()):
            theirs, _ = getattr(spreg, f)(y, x, w.to_W(), p_value=p, mprint=False)
        rows[(f, p)] = {"torchspreg": ours, "spreg": theirs}
pd.DataFrame(rows).T.unstack()
```

`mprint=True` (the default) prints the label and the final model's summary:

```{code-cell} ipython3
result, finreg = torchspreg.stge_classic(y, x, w, **names)
```

## At raster scale

{term}`Spatial lag <spatial lag model>` (SAR), {term}`spatial error <spatial error model>` (SEM) and SARAR processes on a 300 × 300 {term}`rook <rook contiguity>`
raster ({doc}`simulation`), each searched by `stge_classic`:

```{code-cell} ipython3
op = RasterWeights(np.ones((300, 300), dtype=bool), contiguity="rook")
xs = dgp.make_x(0, op.n, mu=[0, 0], varu=[1, 1], method="normal")
xb = dgp.make_xb(xs, [1.0, 2.0, -1.0])
u = dgp.make_error(1, op.n)
processes = {
    "SAR": dgp.dgp_lag(u, xb, op, rho=0.4),
    "SEM": dgp.dgp_sperror(u, xb, op, lam=0.4),
    "SARAR": dgp.dgp_lagerr(u, xb, op, rho=0.4, lam=0.4),
}
rows = {}
for name, ys in processes.items():
    t0 = time.perf_counter()
    label, reg = torchspreg.stge_classic(ys.numpy(), xs.numpy(), op, mprint=False)
    rows[name] = {"label": label, "model": type(reg).__name__,
                  "spatial parameters": ", ".join(f"{v:.3f}" for v in reg.betas[3:, 0]),
                  "seconds": f"{time.perf_counter() - t0:.2f}"}
print(f"n = {op.n:,}")
pd.DataFrame(rows).T
```

Each process's path from the LM tests on OLS to its label: all three pass
both LM tests, the robust tests send SEM to `ERRORr`, and the AK test
separates SARAR from SAR.

```{code-cell} ipython3
:tags: [hide-input]
# stge_classic's decision tree: node -> (x, y, text); edge -> (parent, child, answer)
nodes = {"lm": (0, 4, "LM lag and\nLM error\nsignificant?"),
         "rlm": (1.5, 2.5, "robust LM lag\nand robust LM\nerror significant?"),
         "ak": (3, 0.5, "AK test of\nGM_Lag\nsignificant?"),
         "OLS": (4.5, 7, "OLS"), "LAG": (4.5, 6, "LAG"), "ERROR": (4.5, 5, "ERROR"),
         "LAGr": (4.5, 4, "LAGr"), "ERRORr": (4.5, 3, "ERRORr"),
         "Nr": (4.5, 2, "LAG_Nr or ERROR_Nr"), "SARSAR": (4.5, 1, "SARSAR"),
         "BR": (4.5, 0, "LAG_BR or ERROR_Br")}
edges = [("lm", "OLS", "neither"), ("lm", "LAG", "lag only"),
         ("lm", "ERROR", "error only"), ("lm", "rlm", "both"),
         ("rlm", "LAGr", "lag only"), ("rlm", "ERRORr", "error only"),
         ("rlm", "Nr", "neither"), ("rlm", "ak", "both"),
         ("ak", "SARSAR", "yes"), ("ak", "BR", "no")]
parent = {c: p for p, c, _ in edges}
leaf = {r: {"LAG_Nr": "Nr", "ERROR_Nr": "Nr", "LAG_BR": "BR", "ERROR_Br": "BR"}.get(
    v["label"].split()[0], v["label"].split()[0]) for r, v in rows.items()}
paths = {r: [] for r in rows}  # the edges from the root to each process's label
for r, node in leaf.items():
    while node in parent:
        paths[r].insert(0, (parent[node], node))
        node = parent[node]


def elbow(p, c, d=0.0):  # right, down or up, right; offset d keeps lines apart
    (px, py, _), (cx, cy, _) = nodes[p], nodes[c]
    tx = px + 0.7 + (d if cy < py else -d)
    return [px, tx, tx, cx], [py + d, py + d, cy + d, cy + d]


fig, ax = plt.subplots(figsize=(9, 4.4))
on_path = {e for path in paths.values() for e in path}
for p, c, answer in edges:
    if (p, c) not in on_path:
        ax.plot(*elbow(p, c), color=figstyle.BASELINE, lw=1, zorder=1)
    ax.text(nodes[p][0] + 0.78, nodes[c][1] + 0.14, answer, fontsize=8,
            color=figstyle.INK_2, va="bottom")
by_height = sorted(rows, key=lambda r: nodes[leaf[r]][1])  # higher label, higher line
for i, r in enumerate(rows):
    d = (by_height.index(r) - 1) * 0.07
    for j, (p, c) in enumerate(paths[r]):
        ax.plot(*elbow(p, c, d), color=figstyle.CATEGORICAL[i], lw=2, zorder=2,
                label=None if j else f"{r} process")
for key, (x0, y0, text) in nodes.items():
    is_leaf, is_end = key not in {p for p, _, _ in edges}, key in leaf.values()
    ax.text(x0, y0, text, ha="left" if is_leaf else "center", va="center", zorder=3,
            fontsize=9, fontweight="bold" if is_end else "normal",
            color=figstyle.INK if is_end or not is_leaf else figstyle.INK_2,
            bbox=dict(boxstyle="round,pad=0.3", fc=figstyle.SURFACE,
                      ec=figstyle.SURFACE if is_leaf else figstyle.BASELINE))
ax.set(xlim=(-0.5, 5.8), ylim=(-0.6, 7.6))
ax.set_axis_off()
ax.legend(loc="lower left", labelcolor=figstyle.INK)
ax.set_title(f"stge_classic on the {op.n:,}-cell raster, p = 0.01");
```

At large $n$ the robust LM tests have power against both alternatives, so a
SAR process can end at `LAG_BR` (both robust tests significant, AK test not)
rather than `LAGr`.

## Options

- `estimator="ml"` estimates the final LAG, SDM, ERROR and SLX-Error models by
  {class}`~torchspreg.ML_Lag` and {class}`~torchspreg.ML_Error`; the search,
  SARSAR and GNS stay GM. Pass `ml_kwargs={"method": "cheb"}` at large $n$.
- `robust` and `sig2n_k` are accepted and ignored, as in spreg;
  `forward_robust=True` passes them to OLS and GM_Lag.
- `device` and `dtype` place every fit.

```{code-cell} ipython3
label, ml = torchspreg.stge_classic(processes["SAR"].numpy(), xs.numpy(), op,
                                    mprint=False, estimator="ml",
                                    ml_kwargs={"method": "cheb"})
print(f"label {label}, final model {type(ml).__name__}, rho = {float(ml.rho):.3f}")
```
