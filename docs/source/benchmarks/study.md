# Study: methods, precision and devices

**Status: design.** Planned in
[#169](https://github.com/jameshorine/torchspreg/issues/169); nothing is run
yet. Aimed at a paper.

## Question

ML fits of the spatial lag and error models need $\ln|I - \rho W|$. Exact
methods are slow or need memory that grows faster than n; approximations,
float32 and GPUs are fast. **When is a fast configuration accurate enough?**

The yardstick is sampling error: a configuration is accurate enough when its
numerical error is a small fraction of the estimate's standard error (SE), so
that it changes no inference.

## Prior work

| Work | Covers | Leaves open |
|---|---|---|
| {cite:t}`barry1999` | Monte Carlo log-determinant | — |
| {cite:t}`pace2004` | Chebyshev log-determinant | — |
| {cite:t}`lesage2009`, ch. 4 | the methods, in one book | GPUs, precision |
| {cite:t}`ubaru2017` | stochastic Lanczos log-determinant | spatial models |
| {cite:t}`bivand2013` | comparison of Jacobian methods in R | n > 10⁵, GPUs, float32, an SE yardstick |

New here: n up to 10⁷ without forming W, GPUs and float32, error measured in
SEs, and full ML inference (standard errors from Hutchinson traces), not only
point estimates.

## Hypotheses

| | Hypothesis |
|---|---|
| H1 | `"cheb"` at order 120 moves ρ, β by less than 0.05 SE for \|ρ\| ≤ 0.95 on symmetrizable W. |
| H2 | float32 (float64 for every k × k and scalar quantity) adds less than 0.05 SE at every k (after [#167](https://github.com/jameshorine/torchspreg/issues/167)). |
| H3 | `"mc"` needs at least 32 probes for SEs within 2 % of exact. |
| H4 | GPU speed-up over CPU grows with n; there is a break-even n per device. |

## Part A: accuracy, n ≤ 10⁵

An exact float64 `"lu"` reference exists for every fit.

| Factor | Levels |
|---|---|
| n | 10³, 10⁴, 10⁵ |
| W | rook raster, queen raster, 6 nearest neighbours of random points (not symmetric) |
| ρ, λ | −0.5, 0.3, 0.7, 0.95 |
| k | 2, 32 |
| model | lag, error |
| configuration | see below |
| replications | 200 (n ≤ 10⁴), 50 (n = 10⁵) |

| Configuration | Levels |
|---|---|
| exact | `"lu"` float64 CPU (reference); `"ord"` float64 (n ≤ 10⁴) |
| `"cheb"`, order | 30, 60, 120, 240 (float64 CPU) |
| `"mc"`, probes | 8, 32, 128 (float64 CPU) |
| precision × device | `"cheb"` 120 and `"mc"` 32 in float32 on CPU, MPS, CUDA; float64 on CUDA |

`"cheb"` needs a real spectrum, so it is not run on the nearest-neighbour W.

## Part B: scale, n = 10⁶ and 10⁷

No exact reference. Rook raster; ρ = 0.3, 0.7, 0.95; lag and error; at
10⁶, k = 2 and 32 and 10 replications; at 10⁷, k = 2 and 3 replications. Reference: `"cheb"` order 240 float64; also recovery of the
true parameters.

## Outcomes

| Outcome | Measure |
|---|---|
| Numerical error | \|Δρ\| and max \|Δβ\| in reference SEs; SE ratio; Δ log-likelihood; log-determinant error against `"cheb"`'s bound |
| Statistical accuracy | bias, RMSE, 95 % CI coverage, each configuration with its own SEs |
| Cost | median time and peak memory, protocol [#2](https://github.com/jameshorine/torchspreg/issues/2) |
| Frontier | time against numerical error per configuration (Pareto) |

**Adequate:** numerical error below 0.1 SE in 95 % of replications, and
coverage within Monte Carlo error of the reference's.

## Cost

From the preliminary timings (Apple M2; {doc}`results`), to be checked by a
pilot:

| Part | Fits | Estimate |
|---|---:|---|
| A, n ≤ 10⁴ | about 2·10⁵ | about 8 h |
| A, n = 10⁵ | about 3·10⁴ | about 10 h |
| B | about 600 | about 6 h |

CPU and MPS on dedicated Apple hardware; CUDA on a rented A100
([#48](https://github.com/jameshorine/torchspreg/issues/48)), Part A at
n = 10⁵ and Part B only.

## Deliverables

* `benchmarks/study.py`, reusing `scaling.py`'s harness and equivalence checks.
* JSON results in `benchmarks/results/study/` and a section on {doc}`results`.
* A paper; the software paper (JOSS) is separate.
