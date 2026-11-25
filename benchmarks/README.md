# Benchmarks

Two benchmarks measure the speed, memory and accuracy of torchspreg's maximum
likelihood (ML) estimators against exact computation and against
[spreg](https://github.com/pysal/spreg):

| script | data | results |
|---|---|---|
| [`california.py`](california.py) | real data: the California housing data of Pace & Barry (1997), n = 20,640 | `results/california-4nn[-sym]-<machine>.json` |
| [`raster_scale.py`](raster_scale.py) | simulated rook-contiguity raster, n up to 10⁶ and beyond | `results/raster-<side>x<side>-<machine>.json` |

[`_common.py`](_common.py) holds what both scripts share: process isolation,
the environment record and the JSON writer.

## How the benchmarks run

* **One process per fit.** Every fit runs in a freshly started process, so its
  time and peak memory are its own and cannot be affected by an earlier fit.
* **Timing.** *first* is the first fit in that process: building the weights
  operator plus the fit, including one-off costs such as loading GPU kernels.
  *warm* is the fastest of the later repeats (`--repeat`). spreg runs once.
  The times exclude loading the data and building the weights graph.
* **Memory** is the peak resident memory of the process that ran the fit,
  including the Python interpreter and imported libraries (about 0.3 GB with
  torch).
* **Accuracy** is reported relative to torchspreg's exact `"lu"` fit, in units
  of its standard errors: `|d sp|` for the spatial parameter (ρ or λ) and
  `|d b|` for the largest difference across the coefficients β.
* **Results** are written as JSON to [`results/`](results/), together with the
  command, the package versions, the git commit and the CPU and GPU model.
  Host and user names and local paths are not recorded.

## Methods compared

ML estimation of a spatial model needs the log-determinant log|I − ρW| at
every value of ρ that the optimizer tries. The methods differ in how they
compute it; see the [main README](../README.md#methods) for the full
definitions.

| label | log-determinant | exact? | device |
|---|---|---|---|
| `lu` | sparse LU factorization of I − ρW at every trial ρ | exact | CPU |
| `cheb` | Chebyshev series, traces estimated once with random vectors (Pace & LeSage, 2004) | approximate, error bounded | CPU, MPS, CUDA |
| `mc` | power series, traces estimated once with random vectors (Barry & Pace, 1999) | approximate | CPU, MPS, CUDA |
| `spreg LU` | `spreg.ML_Lag` / `spreg.ML_Error` with `method="LU"`: also a sparse LU, but the standard errors invert I − ρW in full | exact | CPU |

`cheb` requires a symmetric neighbour relation (weights with real
eigenvalues); `mc` and `lu` accept any row-standardized weights.

## California housing (Pace & Barry, 1997)

### Data

> Pace, R. K. (1999). *houses.zip*: 20,640 California census block groups,
> 1990 U.S. Census [Data set]. StatLib Datasets Archive, Carnegie Mellon
> University. Submitted 9 November 1999.
> <https://lib.stat.cmu.edu/datasets/houses.zip>

One observation per California census block group in the 1990 Census, with
the median house value, median income, median housing age, total rooms, total
bedrooms, population, households, and the latitude and longitude of the block
group's centroid. The script downloads the file once (537 kB), checks its
SHA-256 hash (`8b18f0a0…c3708d7`) and caches it. If StatLib cannot be
reached, it uses scikit-learn's copy of the same file
(`sklearn.datasets.fetch_california_housing`), which holds identical values.

### Paper

> Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions.
> *Statistics & Probability Letters*, 33(3), 291–297.
> <https://doi.org/10.1016/S0167-7152(96)00140-X>

The paper introduced these data. It fitted a spatial error model to all 20,640
block groups using sparse matrix factorization; ten likelihood evaluations
took 19 minutes on a 133 MHz Pentium.

### Reference equation

The regression is equation (8) of Pace & Barry (1997):

$$
\begin{aligned}
\ln(\text{median value}_i) ={}& \beta_1 + \beta_2\,\text{income}_i
  + \beta_3\,\text{income}_i^2 + \beta_4\,\text{income}_i^3
  + \beta_5 \ln(\text{median age}_i) \\
&+ \beta_6 \ln\frac{\text{total rooms}_i}{\text{population}_i}
  + \beta_7 \ln\frac{\text{bedrooms}_i}{\text{population}_i}
  + \beta_8 \ln\frac{\text{population}_i}{\text{households}_i}
  + \beta_9 \ln(\text{households}_i) + u_i
\end{aligned}
$$

Writing it as $y = X\beta + u$, the benchmark fits two spatial models:

* **Spatial error**, the paper's model (section II, there with $D$ for $W$ and
  $\alpha$ for $\lambda$):
  $u = \lambda W u + \varepsilon$, that is
  $(I - \lambda W)(y - X\beta) = \varepsilon$, with
  $\varepsilon \sim N(0, \sigma^2 I)$.
* **Spatial lag**, not in the paper: $y = \rho W y + X\beta + \varepsilon$.

### Weights

Equations (6)–(7) of the paper: each block group gives equal weight to its
m = 4 nearest neighbours, by Euclidean distance in longitude and latitude,
with rows summing to one. The coordinates lie on a 0.01° grid, so the script
compares distances in grid units, where they are exact. 12,403 of the 20,640
block groups share their coordinates with another one; the paper does not say
how it chose among such ties, and the script breaks them by row order. Each
row then has exactly 4 neighbours (82,560 links, 0.019% of the matrix), the
sparsity the paper reports.

`--symmetrize` links two block groups if either is among the other's 4 nearest
neighbours, then row-standardizes. This is not the paper's matrix, but it is
what `cheb` needs.

### Checks against the paper

Before fitting, the script reproduces the OLS column of the paper's Table 1:
all 9 coefficients and t statistics, to the 4 decimals published. It stops if
they differ, so a wrong file or a mistake in the specification cannot go
unnoticed.

For the spatial error model, Table 1 reports α̂ = 0.8536:

RESULTS_REPLICATION

### Results

RESULTS_CALIFORNIA

Reproduce with:

```bash
python benchmarks/california.py --devices cpu mps --spreg --ties 12
python benchmarks/california.py --symmetrize --devices cpu mps --spreg
```

## Raster scale

A simulated raster of side × side cells with row-standardized rook contiguity
W (n = side²), from `raster_scale.py`:

* X = [1, x₁, x₂] with x₁, x₂ ~ N(0, 1), β = (1, 2, −1), ε ~ N(0, 1);
* lag: y = (I − ρW)⁻¹(Xβ + ε); error: y = Xβ + (I − ρW)⁻¹ε; ρ = 0.7.

Fits use `method="cheb"` with 120 terms and 32 random vectors.

RESULTS_RASTER

Reproduce with:

```bash
python benchmarks/raster_scale.py --side 100 --devices cpu mps --spreg
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
```

## Running on other hardware

Pass `--devices cuda` on an NVIDIA machine; the results file is named after
the CPU and GPU model, so results from different machines sit side by side in
`results/`.

## References

* Barry, R. P., & Pace, R. K. (1999). Monte Carlo estimates of the log
  determinant of large sparse matrices. *Linear Algebra and its
  Applications*, 289(1–3), 41–54.
  <https://doi.org/10.1016/S0024-3795(97)10009-X>
* Hutchinson, M. F. (1990). A stochastic estimator of the trace of the
  influence matrix for Laplacian smoothing splines. *Communications in
  Statistics – Simulation and Computation*, 19(2), 433–450.
  <https://doi.org/10.1080/03610919008812866>
* Pace, R. K. (1999). *houses.zip* [Data set]. StatLib Datasets Archive,
  Carnegie Mellon University. <https://lib.stat.cmu.edu/datasets/houses.zip>
* Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions.
  *Statistics & Probability Letters*, 33(3), 291–297.
  <https://doi.org/10.1016/S0167-7152(96)00140-X>
* Pace, R. K., & LeSage, J. P. (2004). Chebyshev approximation of
  log-determinants of spatial weight matrices. *Computational Statistics &
  Data Analysis*, 45(2), 179–196.
  <https://doi.org/10.1016/S0167-9473(02)00321-3>
