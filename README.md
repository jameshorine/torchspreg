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
* It reproduces spreg's estimates exactly when it uses spreg's own
  log-determinant methods (`"full"`, `"lu"`, `"ord"`).

## Why

ML estimation of spatial models needs `log|I − ρW|` and, for standard errors,
traces of `W(I − ρW)⁻¹`. Exact methods form dense `n × n` matrices, which stops
being feasible somewhere in the tens of thousands of observations. torchspreg
never forms those matrices:

* **Log-determinant.** A Chebyshev expansion (Pace & LeSage, 2004) with
  Hutchinson trace estimates. The eigenvalues ±1 and 0 are known from the graph
  structure and handled exactly, and the truncation error has a guaranteed
  bound.
* **Solves and information-matrix traces.** The same Chebyshev series, which
  converges at the conjugate-gradient rate.
* **The ρ search.** After one pass over the data, every likelihood evaluation
  is `O(k³)`, so the search never touches `n`-length arrays.
* **Rasters.** `RasterWeights` applies rook or queen contiguity as a stencil,
  so no weights matrix is stored. It matches
  `Graph.build_raster_contiguity(...).transform("r")` exactly.
* **Autograd.** Everything is differentiable, so the spatial likelihood can be
  the loss for any torch model (`torchspreg.nn`).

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
import numpy as np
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

| `method` | log-determinant | scale | device | differentiable |
|---|---|---|---|---|
| `"full"` | dense `slogdet` (as spreg) | n ≲ 5,000 | CPU | yes |
| `"ord"` | eigenvalues (Ord, 1975; as spreg) | n ≲ 5,000 | CPU | yes |
| `"lu"` | sparse LU (as spreg) | n ≲ 10⁵ | CPU | no |
| `"cheb"` | Chebyshev + Hutchinson, deflated | any n | CPU / MPS / CUDA | yes |
| `"mc"` | Taylor + Monte Carlo (Barry & Pace, 1999) | any n | CPU / MPS / CUDA | yes |

`"cheb"` needs weights with a real spectrum, such as row-standardized
contiguity. `"mc"` covers everything else, for example k-nearest neighbours.

## Validation

The test suite compares every spreg attribute (names, types, shapes and values)
against `spreg.ML_Lag` and `spreg.ML_Error`:

* data: columbus with queen weights (as `W` and as `Graph`), and baltim with
  k-nearest-neighbour weights;
* methods: `full`, `ord` and `lu`;
* tolerance: rtol 1e-6, which is spreg's own optimizer tolerance.

It also checks:

* the matrix-free estimators against the exact ones, within their reported
  error bounds;
* `RasterWeights` against libpysal;
* float32 MPS fits against CPU float64 fits, within 1e-3 standard errors.

## Benchmarks

All timings are on an Apple M2 (8-core CPU, 10-core GPU), in seconds.

### Real data: California housing (Pace & Barry, 1997)

The data are the 20,640 California block groups that Pace & Barry (1997) used
for one of the first large spatial autoregressions. The model is theirs: the
script first reproduces their published OLS table to all 4 decimals. The
weights are 4 nearest neighbours, row-standardized.

| | lag | error | peak memory |
|---|---:|---:|---:|
| spreg `ML_Lag` / `ML_Error`, `method="LU"` | 115.8 | 119.2 | 5.2 GB |
| torchspreg `method="lu"`, CPU | 1.7 | 3.5 | 0.7 GB |
| torchspreg `method="mc"`, CPU | 1.2 | 1.7 | 0.7 GB |
| torchspreg `method="mc"`, MPS (float32) | 0.3 | 0.2 | 0.7 GB |

* **Times** include building the operator but not the weights. The peak memory
  is that of the whole process.
* **Exact.** torchspreg's `"lu"` agrees with spreg to every printed digit. For
  the lag model that is ρ̂ = 0.76270, SE 0.00394, log-likelihood 1157.14.
* **Matrix-free.** `"mc"` estimates ρ and every β within 0.03 standard errors of
  the exact fit. Its log-likelihood is within 2 units, which comes from the
  random trace estimates; use `"lu"` where the log-likelihood value itself
  matters, for example in likelihood-ratio tests.
* **Chebyshev.** `"cheb"` needs a symmetric neighbour relation. With symmetrized
  4-NN weights it takes 1.0 s on CPU and 0.2–0.3 s on MPS. Its estimates are
  within 0.04 standard errors of the exact fit, and its log-likelihood within 1
  unit.

Reproduce with `python benchmarks/california.py --devices cpu mps --spreg`. The
script downloads the data (537 kB) from StatLib once and checks its SHA-256
hash.

### Scale: simulated raster

The data are a simulated rook raster with ρ = 0.7, fitted with `method="cheb"`
(order 120, 32 probes). Times are setup + fit for the lag model; the error model
takes about the same.

| n | torchspreg CPU (float64) | torchspreg MPS (float32) | spreg `ML_Lag(method="lu")` |
|---:|---:|---:|---:|
| 10,000 | 0.13 | 1.0 | 18.9 |
| 1,000,000 | 14.7 | 6.3 | infeasible (dense n×n inverse) |

At n = 10⁶ the estimates were ρ̂ = 0.7005 (SE 0.0005), and the peak resident
memory of the whole benchmark was 1.7 GB. Reproduce with
`python benchmarks/raster_scale.py --side 1000 --devices cpu mps`.

## Scope (v0.1)

v0.1 includes the ML spatial lag and spatial error models, spreg's "simple"
impacts, and the differentiable `nn` losses.

Planned:
* matrix-free LM diagnostics;
* full impacts with stochastic traces;
* SLX / spatial Durbin models;
* GMM estimators.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The project follows the
[PySAL code of conduct](https://github.com/pysal/governance/blob/main/conduct/code_of_conduct.rst).

## References

* Anselin, L. (1988). *Spatial Econometrics: Methods and Models.* Kluwer.
* Barry, R. P., & Pace, R. K. (1999). Monte Carlo estimates of the log determinant
  of large sparse matrices. *Linear Algebra and its Applications*, 289, 41–54.
* Ord, K. (1975). Estimation methods for models of spatial interaction. *JASA*, 70, 120–126.
* Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics &
  Probability Letters*, 33, 291–297.
* Pace, R. K., & LeSage, J. P. (2004). Chebyshev approximation of log-determinants
  of spatial weight matrices. *Computational Statistics & Data Analysis*, 45, 179–196.
* Hutchinson, M. F. (1990). A stochastic estimator of the trace of the influence
  matrix for Laplacian smoothing splines. *Communications in Statistics*, 19, 433–450.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
