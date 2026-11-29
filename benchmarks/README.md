# Benchmarks

Speed, memory and accuracy of torchspreg's ML estimators against exact
computation and [spreg](https://github.com/pysal/spreg).

| script | data | results |
|---|---|---|
| [`california.py`](california.py) | California housing (Pace & Barry, 1997), n = 20,640 | `results/california-4nn[-sym]-<machine>.json` |
| [`raster_scale.py`](raster_scale.py) | simulated rook raster, n up to 10⁶ | `results/raster-<side>x<side>-<machine>.json` |
| [`scaling.py`](scaling.py) | simulated rook raster, n from 10³ to 10⁷, k from 2 to 128 | `results/scaling[-<t>thread]-<machine>.json` |
| [`tutorial_raster.py`](tutorial_raster.py) | the raster tutorial's masked raster (nodata, islets), n ≈ 10³ to 10⁷; `--config small` (laptop) or `full` (#2) | `results/tutorial-raster-<config>[-<t>thread]-<machine>.json` |
| [`scale/`](scale/) | every estimator at n = 10⁶ (OLS and diagnostics at 10⁷), CPU, MPS, CUDA | pass/fail, on the release issue |

## Scale checks

`pytest benchmarks/scale` (dedicated hardware only, protocol #2; plain `pytest`
and CI never collect it). One file per topic: `ols`, `gm`, `ml`, `regimes`,
`panels`, `sur`, `diagnostics`, `probit`, `operators`.

* **Checks:** fits run with no n × n object; peak memory within bounds;
  recovery of the true parameters; float32 on MPS/CUDA agrees with float64 on
  the CPU; NSLX Wald coverage (2,000 replications).
* **When:** before each release, and when operators, log-determinant methods
  or solvers change.
* **Hardware:** MPS and CUDA cases skip without the device; record CPU, GPU
  and RAM with the results. Not for laptops.

## Measurement

* **Processes:** each configuration (model, method, device) runs in a fresh
  process ([`_common.py`](_common.py)), which fits it `--repeat` times; spreg
  fits once.
* **Time:** the first fit in the process, building the weights operator
  included; loading the data and building the weights graph excluded. MPS
  fits, whose first fit also loads GPU kernels, also show the fastest later
  fit (*warm*); for CPU fits it is in the JSON.
* **Precision:** MPS has no float64, so MPS fits run their `n`-length work
  (products with W, trace probes) in float32; CPU, CUDA and spreg fits run in
  float64. The optimizer and information matrix use float64 on the CPU on
  every device.
* **Memory:** the process's peak in GiB (2³⁰ bytes), interpreter and libraries
  included. On macOS this is the peak physical footprint, which includes the
  GPU's share of the shared memory; on Linux the peak resident memory, with
  CUDA memory reported separately.
* **Accuracy** (California): the difference from torchspreg's exact `"lu"`
  fit, in its standard errors (SE), the largest over λ or ρ and β.
* **JSON** in [`results/`](results/): every fit's times, memory, estimates,
  standard errors and log-likelihood (and traces, for California's
  torchspreg fits), with package versions, git commit, and CPU and GPU model.
  No host names, user names or local paths.

## Methods

Every method evaluates log|I − ρW| at each trial ρ:

| method | log-determinant | log-determinant on |
|---|---|---|
| `"full"` | exact: dense LU of I − ρW (`torch.linalg.slogdet`) | CPU |
| `"ord"` | exact: Σᵢ log(1 − ρωᵢ), eigenvalues ωᵢ of W computed once | CPU |
| `"lu"` | exact: sparse LU of I − ρW (SciPy SuperLU), Σᵢ log\|Uᵢᵢ\| | CPU |
| `"cheb"` | −n log(1 + a²) − 2 Σⱼ₌₁¹²⁰ (aʲ/j) tr Tⱼ(W), a = ρ / (1 + √(1 − ρ²)) | the fit's device |
| `"mc"` | −Σⱼ₌₁¹⁰⁰ (ρʲ/j) tr(Wʲ) | the fit's device |
| spreg `"LU"` | as `"lu"`, but inverts I − ρW in full for the standard errors (n² memory) | CPU |

* Every torchspreg method runs on CPU, MPS or CUDA; only the exact
  log-determinant stays on the CPU. Products with W and the trace estimates
  run on the fit's device.
* `"cheb"` (Pace & LeSage, 2004) and `"mc"` (Barry & Pace, 1999) compute their
  traces once, before the search: tr T₁(W) and tr T₂(W) (for `"mc"`, tr W and
  tr W²) exactly, the rest from 32 random ±1 vectors (Hutchinson, 1990). The
  eigenvalues the graph fixes, 1 once per connected component, −1 once per
  bipartite component and 0 once per isolated observation, are handled
  exactly.
* Only the truncation of the series is bounded (`logdet_error_bound`). The
  random error of the traces has no bound; it shows in the log-likelihood far
  more than in the estimates.
* `"cheb"` needs W similar to a symmetric matrix: symmetric, or
  row-standardized from a symmetric binary relation. `"mc"` and `"lu"` take
  any row-standardized W.
* Standard errors need tr(M), tr(M²) and tr(MᵀM), M = W(I − ρW)⁻¹: exact up to
  n = 5,000, estimated with random vectors above. For `"cheb"` and `"mc"`,
  tr(M) and tr(M²) are derivatives of the approximate log-determinant and
  carry its random error; `"lu"`, which is not differentiable, estimates all
  three.

## California housing

**Data.** *houses.zip* from StatLib (Pace, 1999): all California census block
groups of the 1990 Census except those that reported a zero for any variable.
Downloaded once (537 kB), checked by SHA-256 and cached; if StatLib is down,
the archive behind scikit-learn's `fetch_california_housing`, which holds the
same values, is used.

**Paper.** Pace & Barry (1997) introduced the data and fitted a spatial error
model to them: 10 likelihood evaluations, 19 minutes on a 133 MHz Pentium.

**Reference equation** (the paper's equation 8):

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

With $y = X\beta + u$:

* **spatial error** (the paper's model; its $D$, $\alpha$ are our $W$,
  $\lambda$): $u = \lambda W u + \varepsilon$, $\varepsilon \sim N(0, \sigma^2 I)$;
* **spatial lag** (not in the paper): $y = \rho W y + X\beta + \varepsilon$.

**Weights.** Equal weights on each block group's 4 nearest neighbours in
longitude and latitude, rows summing to one: exactly 4 per row (82,560 links),
as the paper's sparsity (m·n non-zeros, 0.019%) implies. Read literally, its
equation 6 would also keep every block group tied at the 4th distance. Such
ties are common, mostly between distinct block groups at equal distance on the
0.01° grid; the paper does not say how it broke them, and the script uses row
order. `--symmetrize` makes the relation symmetric for `"cheb"`; that is not
the paper's matrix.

**Checks against the paper's Table 1:**

* OLS: all 9 coefficients and t statistics reproduced to the published 4
  decimals; the script stops otherwise.
* Spatial error: λ̂ = 0.8573 (paper: 0.8536), coefficients within
  0.0124. The tie order alone moves λ̂ from 0.8453 to 0.8573 over
  26 orders (row, reverse row, and random orders with and without
  keeping coincident block groups together; `--ties 12`), a range that
  contains the published value. Only λ̂ was checked this way.

**Results.** Time and peak memory of the error / lag fit, the largest
difference from `"lu"` over both models, and the log-likelihood difference
(error / lag).

The paper's weights (`"cheb"` does not apply):

| method | device | time, error / lag | peak memory (GiB), error / lag | largest difference in estimates | log-likelihood difference, error / lag |
|---|---|---:|---:|---:|---:|
| spreg `"LU"` | CPU | 100.60 s / 107.64 s | 10.07 / 10.06 | 0.0000 SE | 0.00 / 0.00 |
| `"lu"` | CPU | 1.29 s / 0.62 s | 0.36 / 0.36 | reference | reference |
| `"mc"` | CPU | 0.75 s / 0.48 s | 0.36 / 0.35 | 0.0615 SE | +2.40 / +0.76 |
| `"mc"` | MPS | 0.27 s (0.13 warm) / 0.32 s (0.15 warm) | 0.39 / 0.39 | 0.0617 SE | +2.42 / +0.76 |

Symmetrized weights:

| method | device | time, error / lag | peak memory (GiB), error / lag | largest difference in estimates | log-likelihood difference, error / lag |
|---|---|---:|---:|---:|---:|
| spreg `"LU"` | CPU | 137.69 s / 126.23 s | 17.97 / 18.05 | 0.0000 SE | 0.00 / 0.00 |
| `"lu"` | CPU | 0.89 s / 0.48 s | 0.38 / 0.37 | reference | reference |
| `"cheb"` | CPU | 0.57 s / 0.51 s | 0.37 / 0.36 | 0.0009 SE | +0.12 / +0.10 |
| `"cheb"` | MPS | 0.31 s (0.15 warm) / 0.40 s (0.15 warm) | 0.39 / 0.39 | 0.0011 SE | +0.15 / +0.10 |
| `"mc"` | CPU | 0.55 s / 0.44 s | 0.37 / 0.36 | 0.0217 SE | −1.54 / −0.72 |
| `"mc"` | MPS | 0.28 s (0.12 warm) / 0.27 s (0.11 warm) | 0.39 / 0.39 | 0.0215 SE | −1.51 / −0.72 |

`"lu"` and spreg: same estimates and log-likelihood (paper's weights:
λ̂ = 0.85729, log-likelihood 346.56), standard errors within 0.2%;
78 to 261 times faster and 28 to 48 times
less memory.

```bash
python benchmarks/california.py --devices cpu mps --spreg --ties 12
python benchmarks/california.py --symmetrize --devices cpu mps --spreg
```

## Raster scale

Row-standardized rook contiguity on a side × side raster (n = side²);
X = [1, x₁, x₂] with x₁, x₂ ~ N(0, 1), β = (1, 2, −1), ε ~ N(0, 1), ρ = 0.7;
lag: y = (I − ρW)⁻¹(Xβ + ε); error: y = Xβ + (I − ρW)⁻¹ε.

| n | model | `"cheb"`, CPU | `"cheb"`, MPS | spreg `"LU"` |
|---:|---|---:|---:|---:|
| 10,000 | lag | 0.12 s, 0.34 GiB | 0.25 s (0.10 warm), 0.34 GiB | 16.40 s, 5.13 GiB |
| 10,000 | error | 0.11 s, 0.34 GiB | 0.23 s (0.09 warm), 0.34 GiB | 18.11 s, 5.13 GiB |
| 1,000,000 | lag | 15.51 s, 1.46 GiB | 6.37 s (6.20 warm), 1.66 GiB | not run (dense n × n inverse) |
| 1,000,000 | error | 14.88 s, 1.36 GiB | 6.30 s (6.00 warm), 1.65 GiB | not run (dense n × n inverse) |

At n = 10⁶: ρ̂ = 0.7005 (SE 0.0005), λ̂ = 0.7008 (SE 0.0009).
At n = 10,000 `"cheb"` and spreg agree within 0.01 SE.

```bash
python benchmarks/raster_scale.py --side 100 --devices cpu mps --spreg
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
```

On NVIDIA hardware pass `--devices cuda`; result files are named by CPU and
GPU, so machines do not overwrite each other.

## Scaling design

[`scaling.py`](scaling.py) times both models over n × k × backend:

![Scaling benchmark design: n × k × backend](../docs/source/_static/benchmark-design.png)

* **Levels:** n = 10³ … 10⁷ (raster sides 32, 100, 316, 1000, 3162);
  k = 2, 8, 32, 128; backends spreg `"LU"`, `"lu"` (CPU) and `"cheb"` (CPU,
  MPS, CUDA).
* **Two sweeps, not the full grid:** n at k = 2, and k at n ≈ 10⁵ (side 316),
  a cross of 40 of the 100 cells per model. The log-determinant, which
  dominates the cost, does not depend on k.
* **Memory limits:** spreg runs while n ≤ 2·10⁴ (its standard errors need a
  dense n × n inverse, 74 GiB at 10⁵) and `"lu"` while n ≤ 10⁵; larger cells
  are recorded as skipped. 32 cells run per model.
* **Protocol:** each configuration in a fresh process; 1 cold fit, 2 warm-up
  fits, 30 timed fits (15 for spreg); median, IQR and bootstrap 95% CI; checked
  against `"lu"` before it is recorded. A second run uses 1 thread on the CPU.

```bash
python benchmarks/scaling.py --devices cpu mps
python benchmarks/scaling.py --devices cpu --threads 1
python benchmarks/plot_scaling.py benchmarks/results/scaling-<machine>.json
```

## Scaling (preliminary)

> **Preliminary.** 5 repeats, k ∈ {2, 8}, n ≤ 10⁶, 8 threads, on a laptop. It
> does not meet #2's protocol (≥30 repeats, k up to 128, n up to 10⁷, a
> single-thread run); the full run will replace it.

Apple M2, 8 threads, git commit 7ce129f; median of 5 timed fits after 1
warm-up (setup + fit). Same raster and DGP as above, with k slopes. Every
equivalence check passed (spreg `"LU"` vs `"lu"`; `"cheb"` vs `"lu"`).

![time against n](results/prelim/figures/time-vs-n-apple-m2.png)

![peak memory against n](results/prelim/figures/memory-vs-n-apple-m2.png)

![time against k](results/prelim/figures/time-vs-k-apple-m2.png)

Lag model, k = 2 (error-model times are within 12%):

| n | spreg `"LU"` | `"lu"`, CPU | `"cheb"`, CPU | `"cheb"`, MPS |
|---:|---:|---:|---:|---:|
| 1,024 | 0.15 s, 0.27 GiB | 0.05 s, 0.37 GiB | 0.04 s, 0.37 GiB | 0.11 s, 0.39 GiB |
| 10,000 | 17.3 s, 5.89 GiB | 0.28 s, 0.35 GiB | 0.16 s, 0.34 GiB | 0.11 s, 0.35 GiB |
| 99,856 | not run (74 GiB dense inverse) | 3.77 s, 0.70 GiB | 1.20 s, 0.44 GiB | 0.68 s, 0.43 GiB |
| 1,000,000 | not run | not run | 15.7 s, 1.42 GiB | 5.93 s, 1.65 GiB |

* Speedup over spreg, geometric mean over n ≤ 10⁴: 16×; at n = 10⁴, 62–179×.
* k = 8 costs the same as k = 2 (within 8% for `"lu"`, 2% for `"cheb"`).
* MPS has a fixed cost of about 0.1 s, so it leads only from n ≈ 10⁴.

Results: [`results/prelim/scaling-prelim-apple-m2.json`](results/prelim/scaling-prelim-apple-m2.json).

```bash
python benchmarks/scaling.py --sides 32 100 316 1000 --ks 2 8 --k-side 316 \
    --repeat 5 --repeat-spreg 5 --warmup 1 --devices cpu mps
python benchmarks/plot_scaling.py benchmarks/results/scaling-<machine>.json
```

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
