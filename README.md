# torchspreg

[![Continuous Integration](https://github.com/jameshorine/torchspreg/actions/workflows/testing.yml/badge.svg)](https://github.com/jameshorine/torchspreg/actions/workflows/testing.yml)
[![PyPI](https://img.shields.io/pypi/v/torchspreg)](https://pypi.org/project/torchspreg/)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://jameshorine.github.io/torchspreg/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24958459.svg)](https://doi.org/10.5281/zenodo.24958459)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open in Colab: quick start](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jameshorine/torchspreg/blob/main/notebooks/quickstart.ipynb)

**Matrix-free, differentiable spatial econometrics in PyTorch.**

spreg-compatible spatial regression for millions of observations, on CPU,
Apple silicon (MPS) and CUDA. Built for [PySAL](https://pysal.org):

* takes `libpysal` `Graph` or `W` weights, or a raster mask;
* each model has [spreg](https://github.com/pysal/spreg)'s class name,
  arguments, attributes and summary ([scope](#scope));
* reproduces spreg's estimates, 78 to 261 times faster on real data
  ([benchmarks](#benchmarks)), and runs where spreg runs out of memory;
* matrix-free: never forms an n × n matrix, so memory grows with n;
* differentiable: the likelihoods work as PyTorch losses.

**Documentation:** <https://jameshorine.github.io/torchspreg/>. New to it? The
[tutorial](https://jameshorine.github.io/torchspreg/stable/user-guide/tutorial.html)
walks through an analysis from OLS diagnostics to spatial Durbin impacts.

## Installation

```bash
pip install torchspreg
```

`pip install "torchspreg[raster]"` adds `xarray` rasters. spreg is not needed;
`pip install "torchspreg[spreg]"` adds it, for spreg's own report
(`torchspreg.set_summary_style("spreg")`).

## Quick start

[Run it in Colab](https://colab.research.google.com/github/jameshorine/torchspreg/blob/main/notebooks/quickstart.ipynb), or here. A drop-in for spreg:

```python
import geopandas as gpd, libpysal, torchspreg
from libpysal.graph import Graph

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
m = torchspreg.ML_Lag(gdf[["HOVAL"]].to_numpy(), gdf[["INC", "CRIME"]].to_numpy(), w)
print(m.summary)  # same report as spreg.ML_Lag
```

A raster on a GPU:

```python
import numpy as np
from torchspreg import RasterWeights, SpatialLag

rng = np.random.default_rng(0)
mask = rng.random((500, 500)) > 0.03  # True = valid cell
n = int(mask.sum())
X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
y = X @ [1.0, 2.0, -1.0] + rng.standard_normal(n)

op = RasterWeights(mask, contiguity="rook", device="mps")  # or "cuda", "cpu"
fit = SpatialLag(op, method="cheb").fit(y, X)
```

A differentiable loss:

```python
import torch
from torchspreg.nn import SpatialLagNLL

y_t, X_t = torch.from_numpy(y), torch.from_numpy(X)
net = torch.nn.Linear(3, 1).double()  # any torch module
raw_rho = torch.zeros((), dtype=torch.float64, requires_grad=True)
loss = SpatialLagNLL(op)(y_t, net(X_t), torch.tanh(raw_rho))  # y = ρWy + f(X) + ε
loss.backward()
```

## Methods

`method` sets how the log-determinant log|I − ρW| is computed. `"cheb"` and
`"mc"` run on `device="cpu"`, `"mps"` or `"cuda"`. The exact methods accept any
device but compute the log-determinant on the CPU, so the benchmarks run them on
the CPU only.

| `method` | log-determinant | exact | n | log-determinant on |
|---|---|---|---|---|
| `"full"` | dense LU of I − ρW at each trial ρ (as spreg) | yes | ≲ 5,000 | CPU |
| `"ord"` | eigenvalues of W, once (Ord, 1975; as spreg) | yes | ≲ 5,000 | CPU |
| `"lu"` | sparse LU of I − ρW at each trial ρ (Pace & Barry, 1997; as spreg) | yes | ≲ 10⁵ | CPU |
| `"cheb"` | Chebyshev series, randomized traces (Pace & LeSage, 2004) | no | any | the fit's device |
| `"mc"` | power series, randomized traces (Barry & Pace, 1999) | no | any | the fit's device |

`"cheb"` needs W similar to a symmetric matrix: symmetric, or row-standardized
from a symmetric binary relation such as contiguity. `"mc"` takes any
row-standardized W. Definitions and accuracy:
[benchmark design](https://jameshorine.github.io/torchspreg/stable/benchmarks/design.html#log-determinant-methods).

## Benchmarks

Apple M2, each configuration in a fresh process; preliminary
([design, setup and all results](https://jameshorine.github.io/torchspreg/stable/benchmarks/index.html)):

| data | n | method | time (s) | peak memory (GiB) |
|---|---:|---|---:|---:|
| California housing¹, spatial error | 20,640 | spreg `"LU"` | 101 | 10.1 |
| | | torchspreg `"lu"` | 1.3 | 0.36 |
| simulated raster, spatial lag | 10⁶ | spreg `"LU"` | — | — |
| | | torchspreg `"cheb"`, MPS, float32 | 6.4 | 1.66 |
| | | torchspreg `"cheb"`, CPU, float64 | 16 | 1.46 |

—: not feasible (spreg's dense n × n inverse). On California housing, spreg and
torchspreg give the same estimates.

¹ Data: Pace (1999). Model: equation (8) of Pace & Barry (1997), with their
4-nearest-neighbour weights.

On a Colab T4: [GPU checks and preliminary fit times](https://colab.research.google.com/github/jameshorine/torchspreg/blob/main/notebooks/colab_engine_cuda.ipynb).

## Validation

Every estimator that spreg has is tested against it on libpysal example data
(columbus, baltim, NCOVR): attributes, summaries and tests, at rtol 1e-6 to
1e-8. MESS, which spreg lacks, is tested against dense matrix formulas. The
matrix-free methods are checked against the exact ones within their error
bounds, `RasterWeights` against libpysal, and each model at n = 10⁶ on CPU,
MPS and CUDA (a T4, [#228](https://github.com/jameshorine/torchspreg/issues/228);
MESS and `ML_LagPooled` not yet on CUDA). Where spreg has a known defect, torchspreg corrects it by default and
reproduces spreg with `spreg_compat=True`.

## Scope

| Family | Classes |
|---|---|
| OLS and diagnostics | `OLS` (LM tests, Moran's I, White and HAC), `LMtests`, `MoranRes` |
| ML lag and error | `ML_Lag`, `ML_Error`; SLX and spatial Durbin via `slx_lags`; impacts |
| Matrix exponential (MESS) | `ML_MESS`, `SpatialMESS`; not in spreg |
| GMM | `GM_Lag`, `GM_Error`, `GM_Endog_Error`, `GM_Combo` (KP98, `_Het`, `_Hom`), `GMM_Error`, `TSLS` |
| Regimes | `OLS_Regimes`, `TSLS_Regimes`, `GM_Lag_Regimes`, `ML_Lag_Regimes`, `ML_Error_Regimes`, the GM error regimes (KP98, `_Het`, `_Hom`), `GMM_Error_Regimes` |
| Endogenous regimes | `Skater_reg`, `OLS_Endog_Regimes`, `TSLS_Endog_Regimes`, `GM_Lag_Endog_Regimes` |
| Panels | `PooledOLS`, `PanelFE`, `PanelRE`; ML: `ML_LagFE`, `ML_ErrorFE`, `ML_LagPooled` (beyond spreg), `ML_ErrorPooled`, `ML_LagRE`, `ML_ErrorRE`; GM: `GM_ErrorPooled`, `GM_ErrorRE`; `BSK_tests`, `panel_Hausman` |
| Systems | `SUR`, `ThreeSLS`, with spatial LM tests; spatial SUR: `SURerrorGM`, `SURerrorML`, `SURlagIV` |
| Limited dependent | `Probit`, with spatial tests on its residuals |
| Nonlinear SLX | `NSLX` |
| Specification search | `stge_classic`, `stge_kb`, `stge_pre`, `gets_gns`, `gets_sdm` |
| PyTorch | `torchspreg.nn` losses; `SpatialLag`, `SpatialError` on any device |

Every spreg estimator family has a counterpart
([tracking issue](https://github.com/jameshorine/torchspreg/issues/45)).

## Contributing

See [CONTRIBUTING.md](https://github.com/jameshorine/torchspreg/blob/main/CONTRIBUTING.md). The project follows the
[PySAL code of conduct](https://github.com/pysal/governance/blob/main/conduct/code_of_conduct.rst).

## References

* Barry, R. P., & Pace, R. K. (1999). Monte Carlo estimates of the log
  determinant of large sparse matrices. *Linear Algebra and its
  Applications*, 289(1–3), 41–54.
  <https://doi.org/10.1016/S0024-3795(97)10009-X>
* Ord, K. (1975). Estimation methods for models of spatial interaction.
  *Journal of the American Statistical Association*, 70(349), 120–126.
  <https://doi.org/10.1080/01621459.1975.10480272>
* Pace, R. K. (1999). *houses.zip*: 20,640 California census block groups,
  1990 U.S. Census [Data set]. StatLib Datasets Archive, Carnegie Mellon
  University. <https://lib.stat.cmu.edu/datasets/houses.zip>
* Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions.
  *Statistics & Probability Letters*, 33(3), 291–297.
  <https://doi.org/10.1016/S0167-7152(96)00140-X>
* Pace, R. K., & LeSage, J. P. (2004). Chebyshev approximation of
  log-determinants of spatial weight matrices. *Computational Statistics &
  Data Analysis*, 45(2), 179–196.
  <https://doi.org/10.1016/S0167-9473(02)00321-3>

## License

BSD 3-Clause. See [LICENSE](https://github.com/jameshorine/torchspreg/blob/main/LICENSE).
