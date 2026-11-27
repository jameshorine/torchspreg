# Benchmark design

The scaling benchmark ([`benchmarks/scaling.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/scaling.py))
times ML spatial lag and spatial error fits as the problem grows. For each
model it is a three-factor design, n × k × backend:

| factor | levels |
|---|---|
| n (raster cells) | 10³, 10⁴, 10⁵, 10⁶, 10⁷ (raster sides 32, 100, 316, 1000, 3162) |
| k (slopes besides the constant) | 2, 8, 32, 128 |
| backend | spreg `"LU"`; torchspreg `"lu"` on CPU; `"cheb"` on CPU, MPS and CUDA |

```{image} _static/benchmark-design.png
:alt: The n × k × backend design as five stacked layers, one per backend. Each layer samples a cross: n from 10³ to 10⁷ at k = 2, and k from 2 to 128 at n ≈ 10⁵. spreg is not run above n = 2·10⁴ and "lu" not above 10⁵.
:width: 100%
```

**Two sweeps, not the full grid.** Of the 100 cells per model, the benchmark
samples a cross of 40: n at k = 2, and k at n ≈ 10⁵ (side 316). Cost is
dominated by the log-determinant, which does not depend on k; k enters only
through products with the n × k regressors and a k × k Gram matrix.

**Memory limits.** spreg runs while n ≤ 2·10⁴: its standard errors invert
I − ρW densely (8n² bytes, 74 GiB at n = 10⁵). The exact `"lu"` reference runs
while n ≤ 10⁵. Above these limits the cells are recorded as skipped, with the
reason. That leaves 32 of the 40 cells run per model.

**Data.** Row-standardized rook contiguity on a side × side raster;
X = [1, x₁, …, x_k] with x_j ~ N(0, 1), β = (1, 2, −1, 2, −1, …), ε ~ N(0, 1),
ρ = 0.7.

**Measurement.**

* Each configuration runs in a fresh process: one cold fit, 2 untimed warm-up
  fits, then 30 timed fits (15 for spreg). Times include building the weights
  operator.
* Reported: median, IQR and a bootstrap 95% CI of the median, and peak memory;
  every sample is kept in the JSON.
* Every math library is pinned to the same thread count; a second run uses one
  thread on the CPU backends.
* Before a time is recorded, the fit is checked against `"lu"`: `"cheb"`
  within 0.25 standard errors, spreg exactly (spatial parameter within 1e-6,
  β and log-likelihood within 1e-6 relative). A failed check fails the run.

Results, figures and commands are in
[`benchmarks/README.md`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/README.md).
