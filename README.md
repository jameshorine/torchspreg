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

The likelihood of both models contains the log-determinant log|I − ρW|, and
the optimizer needs it at every value of ρ it tries. For large n this term is
the whole cost of ML estimation. The `method` argument chooses how it is
computed:

| `method` | log-determinant | exact? | scale | device | differentiable |
|---|---|---|---|---|---|
| `"full"` | dense determinant (as spreg) | yes | n ≲ 5,000 | CPU | yes |
| `"ord"` | eigenvalues (Ord, 1975; as spreg) | yes | n ≲ 5,000 | CPU | yes |
| `"lu"` | sparse LU factorization (as spreg) | yes | n ≲ 10⁵ | CPU | no |
| `"cheb"` | Chebyshev series (Pace & LeSage, 2004) | no, error bounded | any n | CPU / MPS / CUDA | yes |
| `"mc"` | power series, Monte Carlo (Barry & Pace, 1999) | no | any n | CPU / MPS / CUDA | yes |

* **`"full"`: dense determinant.** Forms I − ρW as a dense n × n matrix and
  computes its log-determinant (an LU factorization, `torch.linalg.slogdet`)
  at every trial ρ. Exact; O(n³) time and O(n²) memory per evaluation.
* **`"ord"`: eigenvalues.** Computes the eigenvalues ω₁, …, ωₙ of W once; then
  log|I − ρW| = Σᵢ log(1 − ρωᵢ) costs O(n) per trial ρ. Exact; the one-off
  eigendecomposition is O(n³).
* **`"lu"`: sparse LU factorization.** Factors the sparse matrix I − ρW into
  triangular factors L and U (SciPy's SuperLU, with a fill-reducing ordering)
  at every trial ρ, and sums log|Uᵢᵢ|. Exact. Its cost depends on how much the
  factors fill in: about a second at n = 20,000 with nearest-neighbour
  weights. This is the approach of Pace & Barry (1997).
* **`"cheb"`: Chebyshev approximation.** Expands log(1 − ρx) in Chebyshev
  polynomials Tⱼ(x), whose coefficients are known in closed form. Summed over
  the eigenvalues of W this gives
  log|I − ρW| = −n log(1 + a²) − 2 Σⱼ (aʲ/j) tr Tⱼ(W), with
  a = ρ / (1 + √(1 − ρ²)). The traces tr Tⱼ(W) are computed once, before the
  search: the first three exactly, the rest with Hutchinson's (1990)
  estimator, which averages zᵀBz over random ±1 vectors z (32 by default) to
  estimate tr(B). The eigenvalues +1, −1 and 0, which the graph structure
  determines, are handled exactly. The series is cut after 120 terms, with a
  guaranteed bound on the error that adds (`logdet_error_bound`). Only
  products W·v are needed, so it runs on any device and at any n. It needs W
  with real eigenvalues, such as row-standardized weights with a symmetric
  neighbour relation (contiguity).
* **`"mc"`: Monte Carlo approximation.** Uses the power series
  log|I − ρW| = −Σⱼ (ρʲ/j) tr(Wʲ), cut after 100 terms, with the traces
  estimated as for `"cheb"`. It converges more slowly than `"cheb"` as |ρ|
  approaches 1, but it works for any row-standardized W, including
  k-nearest-neighbour weights.

Because `"cheb"` and `"mc"` estimate the traces with random vectors, their
log-likelihood values carry a small random error, typically under 2 units at
n = 20,000. Their estimates of ρ and β are affected far less (see
[Benchmarks](#benchmarks)). Use an exact method where the log-likelihood value
itself matters, for example in likelihood-ratio tests.

**Standard errors** need three traces of M = W(I − ρW)⁻¹: tr(M), tr(M²) and
tr(MᵀM). Up to n = 5,000 they are computed exactly from M. Above that, they are
estimated with random vectors and matrix-free solves (`vm_traces`); for the
differentiable methods, tr(M) and tr(M²) come exactly from derivatives of the
log-determinant. With `"lu"` above n = 5,000 all three are estimated, so its
standard errors agree with spreg's to about 0.1%, while its estimates and
log-likelihood agree to every digit.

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

* Anselin, L. (1988). *Spatial Econometrics: Methods and Models.* Kluwer
  Academic. <https://doi.org/10.1007/978-94-015-7799-1>
* Barry, R. P., & Pace, R. K. (1999). Monte Carlo estimates of the log
  determinant of large sparse matrices. *Linear Algebra and its
  Applications*, 289(1–3), 41–54.
  <https://doi.org/10.1016/S0024-3795(97)10009-X>
* Hutchinson, M. F. (1990). A stochastic estimator of the trace of the
  influence matrix for Laplacian smoothing splines. *Communications in
  Statistics – Simulation and Computation*, 19(2), 433–450.
  <https://doi.org/10.1080/03610919008812866>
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
