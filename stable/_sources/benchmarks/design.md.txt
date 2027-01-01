# Design

What the benchmarks measure, and why this way. How they run: {doc}`setup`.
What they found: {doc}`results`.

## Benchmarks in the suite

| Benchmark | Data | Measures | Results |
|---|---|---|---|
| [`scaling.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/scaling.py) | simulated {term}`rook <rook contiguity>` {term}`raster`, n = 10³ … 10⁷, k = 2 … 128 | time and memory against n and k, per {term}`combination` | {ref}`Scaling <results-scaling>` |
| [`california.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/california.py) | California housing {cite:p}`pace1999data`, n = 20,640 | spreg against torchspreg on real data; reproduces {cite:t}`pace1997` | {ref}`California housing <results-california>` |
| [`raster_scale.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/raster_scale.py) | simulated rook raster, n = 10⁴ and 10⁶ | lag and error fits, CPU against {term}`MPS`; recovery of ρ | {ref}`Raster scale <results-raster>` |
| [`tutorial_raster.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/tutorial_raster.py) | the {doc}`raster tutorial's <../user-guide/tutorial-raster>` masked raster (nodata, islets), n ≈ 10³ … 10⁷ | every {term}`log-determinant` method on the CPU, `"cheb"` on each device, spreg `"LU"` on the CPU | {ref}`Raster tutorial <results-tutorial-raster>` |
| [`panel_ncovr.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/panel_ncovr.py) | NCOVR, 3,085 counties, T = 4 | spreg against torchspreg panel fits | {ref}`Panels <results-panels>` |
| [`spatial_ml_devices.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/spatial_ml_devices.py) | simulated {term}`queen <queen contiguity>` raster, n = 1,600 … 10⁶ | training time per epoch and in total, CPU against MPS | {ref}`Spatial ML <results-spatial-ml>` |
| [`scale/`](https://github.com/jameshorine/torchspreg/tree/main/benchmarks/scale) | estimators at n = 10⁶ with the `"cheb"` log-determinant ({term}`OLS` and diagnostics at 10⁷) | pass or fail at scale ({ref}`checks <setup-scale-checks>`) | {ref}`Scale checks <results-scale>` |
| [`asv/`](https://github.com/jameshorine/torchspreg/tree/main/benchmarks/asv) | full rook raster, n ≈ 10⁴ … 10⁶ | kernels: products with W, log-determinant setup and evaluation, solves, traces | — |
| NYC block-level earnings ([#97](https://github.com/jameshorine/torchspreg/issues/97)) | planned | — | pending |

## Scaling design

`scaling.py` times {term}`ML <maximum likelihood>` {term}`spatial lag <spatial lag model>` and {term}`spatial error <spatial error model>` fits as the problem grows.
For each model it is a three-factor design, n × k × {term}`combination` (estimation method and device):

| Factor | Levels |
|---|---|
| n (raster cells) | 10³, 10⁴, 10⁵, 10⁶, 10⁷ (raster sides 32, 100, 316, 1000, 3162) |
| k (slopes besides the constant) | 2, 8, 32, 128 |
| combination | `"lu"` on CPU; `"cheb"` on CPU, MPS and {term}`CUDA`; spreg `"LU"` on CPU as the baseline |

```{image} ../_static/benchmark-design.png
:alt: The n × k × combination design as five stacked layers, one per combination and one for spreg. Each layer samples a cross: n from 10³ to 10⁷ at k = 2, and k from 2 to 128 at n ≈ 10⁵. spreg is not run above n = 2·10⁴ and "lu" not above 10⁵.
:width: 100%
```

* **Two sweeps, not the full grid:** n at k = 2, and k at n ≈ 10⁵ (side 316),
  a cross of 40 of the 100 cells per model.
* **Why:** the log-determinant dominates the cost and does not depend on k; k
  enters only through products with the n × k regressors and a k × k Gram
  matrix.

## Memory limits

* spreg runs while n ≤ 2·10⁴: its {term}`standard errors <standard error>` invert I − ρW densely
  (8n² bytes, 74 GiB at n = 10⁵).
* The exact `"lu"` reference runs while n ≤ 10⁵.
* spreg cells above its limit are recorded as skipped, with the reason;
  `"lu"` cells above its limit are not run and leave no record. That leaves
  32 of the 40 cells run per model.

## Benchmark engine

[`benchmarks/engine`](https://github.com/jameshorine/torchspreg/tree/main/benchmarks/engine)
runs any such design from a file, one design point at a time, with one way to
simulate, fit and record:

| Mode | Question | How |
|---|---|---|
| inference | How accurate are the estimates and standard errors? | many datasets, one fit each; every combination fits the same datasets |
| timing | How long does a fit take? | one dataset; 5 new processes with 6 timed fits each (3 for spreg; to n = 10⁶), in shuffled order |
| reach | What is the largest n that fits in memory, and why not more? | one fit per k and n, going up until the first failure; that n and above are then left out for larger k too |

* Timing mode reports the median of the process medians, with an interval that
  resamples processes and then fits: `scaling.py` runs one process per design
  point, so its interval covers the variation within that process only.
* A failure is a result: its outcome, stage, message and memory are recorded.

How to run it: {ref}`setup-engine`.

## Data-generating process

Simulated benchmarks (`scaling.py`, `raster_scale.py`):

* W: {term}`row-standardized` rook contiguity on a side × side raster, n = side².
* X = [1, x₁, …, x_k], x_j ~ N(0, 1); β = (1, 2, −1, 2, −1, …); ε ~ N(0, 1);
  ρ = 0.7.
* Lag: y = (I − ρW)⁻¹(Xβ + ε). Error: y = Xβ + (I − ρW)⁻¹ε.

## California housing

* **Data:** *houses.zip* from StatLib {cite:p}`pace1999data`: all California
  census block groups of the 1990 Census except those that reported a zero
  for any variable. Downloaded once (537 kB), checked by SHA-256 and cached;
  if StatLib is down, the archive behind scikit-learn's
  `fetch_california_housing`, which holds the same values, is used.
* **Paper:** {cite:t}`pace1997` introduced the data and fitted a spatial error
  model to them: 10 likelihood evaluations, 19 minutes on a 133 MHz Pentium.
* **Model:** the paper's equation 8 (below), as a spatial error model (the
  paper's; its $D$, $\alpha$ are our $W$, $\lambda$) and as a spatial lag
  model (not in the paper).
* **Weights:** equal weights on each block group's {term}`4 nearest neighbours <k nearest neighbours>` in
  longitude and latitude, rows summing to one: exactly 4 per row (82,560
  links), as the paper's sparsity (m·n non-zeros, 0.019%) implies.
* **Ties:** read literally, the paper's equation 6 would also keep every block
  group tied at the 4th distance. Such ties are common, mostly between
  distinct block groups at equal distance on the 0.01° grid; the paper does
  not say how it broke them, and the script uses row order.
* **Symmetrized weights:** `--symmetrize` makes the relation symmetric for
  `"cheb"`; that is not the paper's matrix.

```{math}
\begin{aligned}
\ln(\text{median value}_i) ={}& \beta_1 \\
&+ \beta_2\,\text{income}_i \\
&+ \beta_3\,\text{income}_i^2 \\
&+ \beta_4\,\text{income}_i^3 \\
&+ \beta_5 \ln(\text{median age}_i) \\
&+ \beta_6 \ln(\text{total rooms}_i / \text{population}_i) \\
&+ \beta_7 \ln(\text{bedrooms}_i / \text{population}_i) \\
&+ \beta_8 \ln(\text{population}_i / \text{households}_i) \\
&+ \beta_9 \ln(\text{households}_i) \\
&+ u_i
\end{aligned}
```

## Log-determinant methods

Every method evaluates log|I − ρW| at each trial ρ:

| Method | Log-determinant | Exact | Log-determinant on |
|---|---|---|---|
| `"full"` | dense LU of I − ρW (`torch.linalg.slogdet`) | yes | CPU |
| `"ord"` | Σᵢ log(1 − ρωᵢ), eigenvalues ωᵢ of W computed once {cite:p}`ord1975` | yes | CPU |
| `"lu"` | sparse LU of I − ρW (SciPy SuperLU), Σᵢ log\|Uᵢᵢ\| {cite:p}`pace1997` | yes | CPU |
| `"cheb"` | −n log(1 + a²) − 2 Σⱼ₌₁¹²⁰ (aʲ/j) tr Tⱼ(W), a = ρ / (1 + √(1 − ρ²)) {cite:p}`pace2004` | no | moments on the fit's device; each evaluation on the CPU |
| `"mc"` | −Σⱼ₌₁¹⁰⁰ (ρʲ/j) tr(Wʲ) {cite:p}`barry1999` | no | moments on the fit's device; each evaluation on the CPU |
| spreg `"LU"` | as `"lu"`, but inverts I − ρW in full for the standard errors (n² memory) | yes | CPU |

* `"full"`, `"ord"` and `"lu"` compute the log-determinant on the CPU whatever
  the device, so the benchmarks run them on the CPU only. `"cheb"` and `"mc"`
  run on CPU, MPS or CUDA: products with W and the trace probes run on the
  fit's device; each evaluation at a trial ρ is a short series on the CPU.
* `raster_scale.py` passes `--order` (default 120) to `"mc"` as well, so its
  `"mc"` sums 120 terms.
* `"cheb"` and `"mc"` compute their traces once, before the search: tr T₁(W)
  and tr T₂(W) (for `"mc"`, tr W and tr W²) exactly, the rest from 32 random
  ±1 vectors {cite:p}`hutchinson1990`.
* The eigenvalues the graph fixes (1 once per connected component, −1 once
  per bipartite component, 0 once per isolated observation) are handled
  exactly.
* Only the truncation of the series is bounded (`logdet_error_bound`). The
  random error of the traces has no bound; it shows in the log-likelihood far
  more than in the estimates.
* `"cheb"` needs W similar to a symmetric matrix: symmetric, or
  row-standardized from a symmetric binary relation. `"mc"` and `"lu"` take
  any row-standardized W.
* Standard errors need tr(M), tr(M²) and tr(MᵀM), M = W(I − ρW)⁻¹: exact up to
  n = 5,000 (a dense solve on the CPU, on any device), estimated with random
  vectors above. For `"cheb"` and `"mc"`,
  tr(M) and tr(M²) are derivatives of the approximate log-determinant and
  carry its random error; `"lu"`, which is not differentiable, estimates all
  three.

## Accuracy

Where the exact `"lu"` reference runs (n ≤ 10⁵ in `scaling.py` and
`raster_scale.py`, n ≤ 2·10⁵ in `tutorial_raster.py`), each fit is checked
against it before its time is recorded; a failed check fails the run. Larger
fits have no reference and are recorded unchecked.

| Compared with `"lu"` | Rule |
|---|---|
| spreg `"LU"`, `"full"`, `"ord"` (exact) | spatial parameter within 1e-6; every β and the log-likelihood within 1e-6 relative |
| `"cheb"`, `"mc"` (approximate) | spatial parameter and every β within 0.25 of `"lu"`'s standard errors (SE) |

Results report the difference from `"lu"` in its SE, the largest over λ or ρ
and β, and the log-likelihood difference.

## Fairness

Rules from [#2](https://github.com/jameshorine/torchspreg/issues/2):

* Every combination, and spreg, gets the same data, weights, thread count and precision.
* {term}`float32 <dtype>` where the device forces it (MPS has no float64);
  `spatial_ml_devices.py` also times CPU float32 on purpose.
