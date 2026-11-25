# Benchmarks

Two benchmarks measure the speed, memory and accuracy of torchspreg's maximum
likelihood (ML) estimators, against exact computation and against
[spreg](https://github.com/pysal/spreg):

| script | data | results |
|---|---|---|
| [`california.py`](california.py) | real data: the California housing data of Pace & Barry (1997), n = 20,640 | `results/california-4nn[-sym]-<machine>.json` |
| [`raster_scale.py`](raster_scale.py) | a simulated raster with rook contiguity, n up to 10⁶ and beyond | `results/raster-<side>x<side>-<machine>.json` |

[`_common.py`](_common.py) holds what both scripts share: running each fit in
its own process, recording the environment, and writing JSON.

## How the benchmarks run

* **One process per fit.** Every fit runs in a freshly started process, so its
  time and peak memory are its own and no earlier fit can affect them.
* **Time** is in seconds for the first fit in that process: building the
  weights operator plus the fit, including one-off costs such as loading GPU
  kernels. Where the first and later fits differ noticeably (on MPS), the
  fastest later fit is shown as *warm*. Loading the data and building the
  weights graph are not timed. spreg runs once.
* **Memory** is the peak resident memory of the process that ran the fit,
  including the Python interpreter and its libraries: a process that has only
  imported torch and torchspreg already uses 0.41 GB, one that has imported
  spreg and libpysal 0.25 GB.
* **Accuracy** is measured against torchspreg's exact `"lu"` fit, in units of
  its standard errors (SE): the largest difference across the spatial
  parameter (λ or ρ) and the coefficients β.
* **Results** are written as JSON to [`results/`](results/): every fit's
  timings, memory, estimates, standard errors, log-likelihood and traces, with
  the command, package versions, git commit, and CPU and GPU model. Host and
  user names and local paths are not recorded.

## Methods

ML estimation of a spatial model needs the log-determinant log|I − ρW| at
every value of ρ that the optimizer tries, and its standard errors need traces
of M = W(I − ρW)⁻¹. The methods differ in how they compute these.

* **`"lu"`: sparse LU factorization.** Factors the sparse matrix I − ρW into
  triangular factors L and U (SciPy's SuperLU, with a fill-reducing ordering)
  at every trial ρ, and sums log|Uᵢᵢ|. Exact. Its cost depends on how much the
  factors fill in. This is the method of Pace & Barry (1997), and the
  reference for the accuracy columns below. CPU only.
* **`"cheb"`: Chebyshev approximation** (Pace & LeSage, 2004). Expands
  log(1 − ρx) in Chebyshev polynomials Tⱼ(x), whose coefficients are known in
  closed form. Summed over the eigenvalues of W, this gives
  log|I − ρW| = −n log(1 + a²) − 2 Σⱼ (aʲ/j) tr Tⱼ(W), with
  a = ρ / (1 + √(1 − ρ²)). The traces tr Tⱼ(W) are computed once, before the
  search: the first three exactly, the rest with Hutchinson's (1990)
  estimator, which estimates tr(B) as the average of zᵀBz over random ±1
  vectors z (32 by default). The eigenvalues +1, −1 and 0, which the graph
  structure determines, are handled exactly. The series is cut after 120
  terms, with a guaranteed bound on the error that adds
  (`logdet_error_bound` in the results). Only products W·v are needed, so it
  runs on any device and at any n. It needs W with real eigenvalues: a
  symmetric neighbour relation, row-standardized.
* **`"mc"`: Monte Carlo approximation** (Barry & Pace, 1999). Uses the power
  series log|I − ρW| = −Σⱼ (ρʲ/j) tr(Wʲ), cut after 100 terms, with the traces
  estimated as for `"cheb"`. It converges more slowly than `"cheb"` as |ρ|
  approaches 1, but it works for any row-standardized W, including the
  non-symmetric nearest-neighbour weights of the California data.
* **spreg `"LU"`:** `spreg.ML_Error` and `spreg.ML_Lag` with `method="LU"`.
  The log-determinant is the same sparse LU as `"lu"`, but for the standard
  errors spreg inverts I − ρW in full, which needs n² values in memory and
  products of n × n matrices.

The random trace estimates of `"cheb"` and `"mc"` add a small random error to
the log-likelihood value. It moves the estimates far less, as the results
show.

**Standard errors** need tr(M), tr(M²) and tr(MᵀM). Up to n = 5,000 torchspreg
computes them exactly from M; above that it estimates them with random vectors
and matrix-free solves. For `"cheb"` and `"mc"`, tr(M) and tr(M²) are exact
derivatives of the log-determinant. `"lu"` is not differentiable, so above
n = 5,000 it estimates all three: its standard errors then agree with spreg's
to within 0.2% rather than to every digit, while its estimates and
log-likelihood are the same as spreg's.

## California housing (Pace & Barry, 1997)

### Data

> Pace, R. K. (1999). *houses.zip*: 20,640 California census block groups,
> 1990 U.S. Census [Data set]. StatLib Datasets Archive, Carnegie Mellon
> University. Submitted 9 November 1999.
> <https://lib.stat.cmu.edu/datasets/houses.zip>

There is one observation per California census block group in the 1990
Census. The variables are median house value, median income, median housing
age, total rooms, total bedrooms, population, households, and the latitude
and longitude of the block group's centroid. The script downloads the file
once (537 kB), checks its SHA-256 hash and caches it. If StatLib cannot be
reached, it uses scikit-learn's copy of the same file
(`sklearn.datasets.fetch_california_housing`), which holds identical values.

### Paper

> Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions.
> *Statistics & Probability Letters*, 33(3), 291–297.
> <https://doi.org/10.1016/S0167-7152(96)00140-X>

The paper introduced these data. It fitted a spatial error model to all
20,640 block groups with sparse matrix factorization; ten likelihood
evaluations took 19 minutes on a 133 MHz Pentium.

### Reference equation

The regression is equation (8) of Pace & Barry (1997):

```math
\begin{aligned}
\ln(\text{median value}_i) ={}& \beta_1 + \beta_2\,\text{income}_i
  + \beta_3\,\text{income}_i^2 + \beta_4\,\text{income}_i^3
  + \beta_5 \ln(\text{median age}_i) \\
&+ \beta_6 \ln\frac{\text{total rooms}_i}{\text{population}_i}
  + \beta_7 \ln\frac{\text{bedrooms}_i}{\text{population}_i}
  + \beta_8 \ln\frac{\text{population}_i}{\text{households}_i}
  + \beta_9 \ln(\text{households}_i) + u_i
\end{aligned}
```

Writing it as $y = X\beta + u$, the benchmark fits two spatial models:

* **Spatial error**, the paper's model (its section II, where $D$ stands for
  $W$ and $\alpha$ for $\lambda$): $u = \lambda W u + \varepsilon$, that is
  $(I - \lambda W)(y - X\beta) = \varepsilon$, with
  $\varepsilon \sim N(0, \sigma^2 I)$.
* **Spatial lag**, not in the paper: $y = \rho W y + X\beta + \varepsilon$.

### Weights

Equations (6) and (7) of the paper: each block group gives equal weight to its
m = 4 nearest neighbours, by Euclidean distance in longitude and latitude,
with rows summing to one. The coordinates lie on a 0.01° grid, so the script
compares distances in grid units, where they are exact. 12,403 of the 20,640
block groups share their coordinates with another one. The paper does not say
how it chose among such ties; the script breaks them by row order. Each row
then has exactly 4 neighbours (82,560 links, 0.019% of the matrix), the
sparsity the paper reports.

`--symmetrize` links two block groups if either is among the other's 4
nearest neighbours, then row-standardizes. This is not the paper's matrix,
but `"cheb"` needs a symmetric neighbour relation.

### Checks against the paper

* **OLS.** Before fitting, the script reproduces the OLS column of the paper's
  Table 1: all 9 coefficients and t statistics, to the 4 decimals published.
  It stops if they differ, so a wrong file or a mistake in the specification
  cannot go unnoticed.
* **Spatial error model.** Table 1 reports α̂ = 0.8536. With ties broken by
  row order, the script estimates λ̂ = 0.8573, and its coefficients are within
  0.0124 of the paper's. Breaking the ties in other orders alone changes λ̂:
  over row order, reverse row order and 12 random orders (`--ties 12`) it
  ranges from 0.8503 to 0.8573, and the published 0.8536 lies inside that
  range. The difference from the paper is therefore within what its unstated
  tie rule allows.

### Results

Each row gives the time of the spatial error and the spatial lag fit, the
larger of their two peak memories, the largest difference from the exact
`"lu"` estimates over both models, and the log-likelihood difference for each
(error / lag).

The paper's weights (4 nearest neighbours; `"cheb"` does not apply):

| method | device | spatial error | spatial lag | peak memory | largest difference in estimates | log-likelihood difference |
|---|---|---:|---:|---:|---:|---:|
| spreg `"LU"` | CPU | 95.55 s | 94.22 s | 10.13 GB | 0.000 SE | 0.00 / 0.00 |
| `"lu"` | CPU | 1.04 s | 0.66 s | 0.46 GB | reference | reference |
| `"mc"` | CPU | 0.61 s | 0.46 s | 0.45 GB | 0.061 SE | +2.40 / +0.76 |
| `"mc"` | MPS | 0.29 s (0.14 warm) | 0.64 s (0.17 warm) | 0.57 GB | 0.062 SE | +2.42 / +0.76 |

Symmetrized weights (`--symmetrize`):

| method | device | spatial error | spatial lag | peak memory | largest difference in estimates | log-likelihood difference |
|---|---|---:|---:|---:|---:|---:|
| spreg `"LU"` | CPU | 125.78 s | 123.90 s | 11.22 GB | 0.000 SE | 0.00 / 0.00 |
| `"lu"` | CPU | 0.77 s | 0.51 s | 0.47 GB | reference | reference |
| `"cheb"` | CPU | 0.54 s | 0.53 s | 0.46 GB | 0.001 SE | +0.12 / +0.10 |
| `"cheb"` | MPS | 0.59 s (0.15 warm) | 0.61 s (0.17 warm) | 0.58 GB | 0.001 SE | +0.15 / +0.10 |
| `"mc"` | CPU | 0.46 s | 0.54 s | 0.46 GB | 0.022 SE | −1.54 / −0.72 |
| `"mc"` | MPS | 0.27 s (0.12 warm) | 0.30 s (0.13 warm) | 0.58 GB | 0.021 SE | −1.51 / −0.72 |

* **Exact.** torchspreg's `"lu"` and spreg give the same estimates and
  log-likelihood (for the paper's model, λ̂ = 0.85729, log-likelihood 346.56)
  and standard errors within 0.2% (SE 0.00266 for both). torchspreg is 92 to
  242 times faster across the four comparisons and needs 17 to 24 times less
  memory; its fits use about 50 MB beyond the 0.41 GB of an idle process.
* **Chebyshev.** `"cheb"` is within 0.001 SE of the exact estimates, with a
  log-likelihood within 0.15.
* **Monte Carlo.** `"mc"` is within 0.07 SE of the exact estimates, with a
  log-likelihood within 2.5. On the paper's non-symmetric weights it is the
  only matrix-free option.

Reproduce with:

```bash
python benchmarks/california.py --devices cpu mps --spreg --ties 12
python benchmarks/california.py --symmetrize --devices cpu mps --spreg
```

## Raster scale

A simulated raster of side × side cells with row-standardized rook contiguity
W (n = side²):

* X = [1, x₁, x₂] with x₁, x₂ ~ N(0, 1), β = (1, 2, −1), ε ~ N(0, 1), ρ = 0.7;
* lag: y = (I − ρW)⁻¹(Xβ + ε); error: y = Xβ + (I − ρW)⁻¹ε.

Fits use `"cheb"` with 120 terms and 32 random vectors.

| n | model | `"cheb"`, CPU | `"cheb"`, MPS | spreg `"LU"` |
|---:|---|---:|---:|---:|
| 10,000 | lag | 0.12 s, 0.43 GB | 0.55 s (0.10 warm), 0.56 GB | 18.17 s, 6.46 GB |
| 10,000 | error | 0.11 s, 0.43 GB | 0.23 s (0.09 warm), 0.56 GB | 17.85 s, 6.46 GB |
| 1,000,000 | lag | 15.33 s, 1.55 GB | 6.14 s (6.10 warm), 0.84 GB | not run (dense n × n inverse) |
| 1,000,000 | error | 15.18 s, 1.45 GB | 6.35 s (6.30 warm), 0.83 GB | not run (dense n × n inverse) |

At n = 10⁶, ρ̂ = 0.7005 (SE 0.0005) for the lag model and λ̂ = 0.7008
(SE 0.0009) for the error model, against the true 0.7. At n = 10,000,
`"cheb"` and spreg agree to within 0.01 SE.

Reproduce with:

```bash
python benchmarks/raster_scale.py --side 100 --devices cpu mps --spreg
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
```

## Running on other hardware

Pass `--devices cuda` on an NVIDIA machine. Result files are named after the
CPU and GPU model, so results from different machines sit side by side in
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
