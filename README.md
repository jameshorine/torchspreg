# torchspreg

[![Continuous Integration](https://github.com/jameshorine/torchspreg/actions/workflows/testing.yml/badge.svg)](https://github.com/jameshorine/torchspreg/actions/workflows/testing.yml)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Matrix-free, differentiable spatial econometrics in PyTorch.**

Maximum-likelihood spatial lag and spatial error models for millions of
observations, on CPU, Apple silicon (MPS) and CUDA. Built for
[PySAL](https://pysal.org):

* takes `libpysal` `Graph` or `W` weights;
* `ML_Lag` and `ML_Error` have [spreg](https://github.com/pysal/spreg)'s
  interface, attributes and summary;
* reproduces spreg's estimates exactly, 78 to 261 times faster on real
  data ([benchmarks](#benchmarks)).

## Installation

```bash
pip install torchspreg
```

`pip install "torchspreg[raster]"` adds `xarray` rasters.

## Quick start

A drop-in for spreg:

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

`method` sets how the log-determinant log|I − ρW| is computed. Every method
runs with `device="cpu"`, `"mps"` or `"cuda"`; the exact ones compute the
log-determinant itself on the CPU.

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
[benchmarks/README.md](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/README.md#methods).

## Benchmarks

Apple M2, each configuration in a fresh process ([details](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/README.md)):

| data | n | spreg `"LU"` | torchspreg |
|---|---:|---|---|
| California housing¹, spatial error | 20,640 | 101 s, 10.1 GiB | `"lu"`: 1.3 s, 0.36 GiB, same estimates |
| simulated raster, spatial lag | 10⁶ | not feasible | `"cheb"`: 6.4 s, 1.66 GiB (MPS, float32); 16 s, 1.46 GiB (CPU, float64) |

¹ Data: Pace (1999). Model: equation (8) of Pace & Barry (1997), with their
4-nearest-neighbour weights.

## Validation

The tests compare every attribute of `spreg.ML_Lag` and `spreg.ML_Error`
(columbus and baltim; `"full"`, `"ord"`, `"lu"`; rtol 1e-6), check the
matrix-free estimators against the exact ones within their error bounds, and
check `RasterWeights` against libpysal.

## Scope

ML lag and error models, with SLX terms (`slx_lags`: spatial Durbin and
SLX-error) and the common factor test; spreg's "simple", "full" and "power"
impacts, matrix-free (`torchspreg.impacts`); matrix-free LM tests and Moran's I
of OLS residuals; White and HAC covariance; and `torchspreg.nn` losses.
Planned: GMM.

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
