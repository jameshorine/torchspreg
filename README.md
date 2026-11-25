# torchspreg

[![Continuous Integration](https://github.com/jameshorine/torchspreg/actions/workflows/testing.yml/badge.svg)](https://github.com/jameshorine/torchspreg/actions/workflows/testing.yml)
[![codecov](https://codecov.io/gh/jameshorine/torchspreg/branch/main/graph/badge.svg)](https://codecov.io/gh/jameshorine/torchspreg)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Matrix-free, differentiable spatial econometrics in PyTorch.**

torchspreg estimates the maximum-likelihood spatial lag and spatial error models
at raster scale, with millions of observations, on CPU, Apple silicon (MPS) and
CUDA. It is built to work with the [PySAL](https://pysal.org) ecosystem:

* It takes `libpysal.graph.Graph` or `libpysal.weights.W` weights.
* Its `ML_Lag` and `ML_Error` classes have the same interface, attributes and
  summary as [`spreg`](https://github.com/pysal/spreg).
* With spreg's own log-determinant methods (`"full"`, `"ord"`, `"lu"`) it
  reproduces spreg's estimates exactly.

## Why

Exact ML estimation forms dense n × n matrices, for the log-determinant
log|I − ρW| and for the standard errors, which stops being feasible somewhere in
the tens of thousands of observations. torchspreg never forms them:

* **Matrix-free.** The log-determinant and the standard errors need only
  products W·v, so they run on GPUs and at any n.
* **Fast search.** After one pass over the data, each likelihood evaluation
  costs O(k³) for k regressors, whatever n is.
* **Rasters.** `RasterWeights` applies rook or queen contiguity as a stencil,
  without storing a weights matrix, and matches libpysal's
  `Graph.build_raster_contiguity` exactly.
* **Differentiable.** The spatial likelihood can be the loss of any torch model
  (`torchspreg.nn`).

## Installation

```bash
pip install torchspreg            # PyPI ("torch")
conda install -c conda-forge torchspreg   # conda-forge ("pytorch"); after the first release
```

For rasters from `xarray`, install the extra: `pip install "torchspreg[raster]"`.

## Quick start

A drop-in replacement for `spreg`:

```python
import geopandas as gpd, libpysal, torchspreg
from libpysal.graph import Graph

gdf = gpd.read_file(libpysal.examples.get_path("columbus.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")

m = torchspreg.ML_Lag(
    gdf[["HOVAL"]].to_numpy(),
    gdf[["INC", "CRIME"]].to_numpy(),
    w,
    name_y="HOVAL",
    name_x=["INC", "CRIME"],
)
print(m.summary)  # same report as spreg.ML_Lag(...).summary
```

At scale, on a GPU:

```python
from torchspreg import RasterWeights, SpatialLag

op = RasterWeights(mask, contiguity="rook", device="mps")  # or "cuda"
fit = SpatialLag(op, method="cheb").fit(y, X)  # y: (n,), X: (n, k)
fit.betas, fit.std_err, fit.logdet_error_bound
```

As a differentiable loss:

```python
from torchspreg.nn import SpatialLagNLL

nll = SpatialLagNLL(op)  # matrix-free log-Jacobian
loss = nll(y, net(X), torch.tanh(raw_rho))  # y = ρWy + f(X) + ε
loss.backward()
```

## Methods

The `method` argument chooses how the log-determinant log|I − ρW| is computed.
The optimizer needs it at every value of ρ it tries, and for large n it is the
whole cost of ML estimation.

| `method` | log-determinant | exact | scale | device |
|---|---|---|---|---|
| `"full"` | dense LU factorization of I − ρW at every trial ρ (as spreg) | yes | n ≲ 5,000 | CPU |
| `"ord"` | eigenvalues of W, computed once (Ord, 1975; as spreg) | yes | n ≲ 5,000 | CPU |
| `"lu"` | sparse LU factorization of I − ρW at every trial ρ (Pace & Barry, 1997; as spreg) | yes | n ≲ 10⁵ | CPU |
| `"cheb"` | Chebyshev series with randomized trace estimates (Pace & LeSage, 2004) | no; error bounded | any n | CPU, MPS, CUDA |
| `"mc"` | power series with randomized trace estimates (Barry & Pace, 1999) | no | any n | CPU, MPS, CUDA |

`"cheb"` needs W with real eigenvalues, that is a symmetric neighbour relation
such as contiguity; `"mc"` accepts any row-standardized W, such as k nearest
neighbours. Their trace estimates add a small random error to the
log-likelihood value but barely move the estimates; use an exact method where
the log-likelihood value itself matters, as in likelihood-ratio tests. The
[benchmarks](benchmarks/README.md#methods) define each method in full and
measure these errors.

## Validation

* The test suite compares every attribute of `spreg.ML_Lag` and
  `spreg.ML_Error` (names, types, shapes and values) on columbus with queen
  weights (as `W` and as `Graph`) and baltim with k-nearest-neighbour weights,
  for `"full"`, `"ord"` and `"lu"`, to spreg's own optimizer tolerance
  (rtol 1e-6).
* It checks the matrix-free estimators against the exact ones within their
  error bounds, `RasterWeights` against libpysal, and float32 MPS fits against
  CPU float64 fits.
* The [California benchmark](benchmarks/README.md#california-housing-pace--barry-1997)
  reproduces the published OLS estimates of Pace & Barry (1997) exactly.

## Benchmarks

On an Apple M2, one fit per fresh process
([details and results](benchmarks/README.md)):

| data | n | spreg `"LU"` | torchspreg |
|---|---:|---|---|
| California housing, spatial error | 20,640 | 96 s, 8.0 GB | 1.0 s, 0.46 GB (`"lu"`, CPU: same estimates) |
| simulated raster, spatial lag | 1,000,000 | not feasible (dense n × n inverse) | 6.1 s, 0.84 GB (`"cheb"`, MPS); 15 s on CPU |

The California data are the 20,640 census block groups of Pace (1999), deposited
with StatLib, from Pace & Barry (1997). The model is the paper's equation (8):
the log median house value on a cubic in median income, the log median housing
age, and the logs of rooms per person, bedrooms per person, persons per
household and households, with the paper's 4-nearest-neighbour weights.

## Scope (v0.1)

v0.1 includes the ML spatial lag and spatial error models, spreg's "simple"
impacts, and the differentiable `nn` losses. Planned: matrix-free LM
diagnostics, full impacts with stochastic traces, SLX and spatial Durbin
models, and GMM estimators.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The project follows the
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

BSD 3-Clause. See [LICENSE](LICENSE).
