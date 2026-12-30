# Benchmark engine

Under construction ([#273](https://github.com/jameshorine/torchspreg/issues/273)):
it plans every design and runs those in inference mode; timing and reach follow.

```bash
python -m benchmarks.engine plan benchmarks/engine/designs/smoke.toml
python -m benchmarks.engine plan DESIGN.toml --n 1000 10000 --set replications=5 --points
python -m benchmarks.engine run benchmarks/engine/designs/smoke.toml
```

`plan` checks a design file, counts its fits and lists what cannot run and why.
It simulates and fits nothing. `run` fits the design and records every fit.
Run them from the repository root.

## Design file

Lists are crossed within a block, and every `[[data]]` block with every
`[[config]]` block. A setting can be one value or a list.

| `[[data]]` | Values | Default |
|---|---|---|
| `n` | 1000, 10_000, … 10^8 (nominal) | required |
| `k` | regressors besides the constant | required |
| `rho` | inside (−1, 1), for `knn` within ±0.999: ρ (lag) or λ (error) | required |
| `w` | `rook`, `queen`, `knn` | `rook` |
| `mask` | `holes` (about 19% nodata), `full` | `holes` |
| `x` | `smooth`, `iid` | `smooth` |

| `[[config]]` | Values | Default |
|---|---|---|
| `estimator` | ML: `ML_Lag`, `ML_Error`, or their core classes `SpatialLag`, `SpatialError`; GM: `GM_Lag`, `GM_Error`; GMM: `GM_Error_Hom` | required |
| `library` | `torchspreg`, `spreg` | `torchspreg` |
| `method` | `lu`, `ord`, `full`, `cheb`, `mc` | required for ML |
| `order` (3 or more), `probes` | `cheb` and `mc` only | 120 (`cheb`) or 100 (`mc`), 32 |
| `vm_traces` | `auto` (dense to n = 5,000), `dense`, `stochastic` | `auto` |
| `trace_probes`, `trace_probe_batch` | stochastic traces only | 32, 16 |
| `w_repr` | `auto` (raster; sparse for kNN), `raster`, `sparse` | `auto` |
| `device`, `dtype` | `cpu`, `cuda`, `mps`; `auto`, `float64`, `float32` | `cpu`, `auto` (float32 on MPS) |

The estimator sets the model of the data. Settings a fit does not use are
dropped; spreg always fits in float64 on the CPU, with its own W.

`[per_n]` settings take one value, or one per n: `{ 1000 = 200, 10_000 = 50 }`.

| Mode | `[per_n]` | Default |
|---|---|---|
| inference | `replications` | required |
| inference | `reference_first`: replications that also fit the reference | 0 |
| inference | `ord_first`: replications that `ord` fits | 20 |
| timing | `processes` | 5 to 10^6, 1 above |
| timing | `fits`: timed fits per process | 6 to 10^6, 10 at 10^7, 5 at 10^8 |
| timing | `spreg_fits`: the same for spreg | 3 to 10^6, 5 above |
| timing | `warmup`: untimed fits after the cold one | 2 |
| inference, timing | `reference_traces`: `vm_traces` of the ML reference | `auto` |

| `[limits]`: largest n | inference | timing | reach |
|---|---|---|---|
| `lu` | 10^6 | 10^5 | none |
| `ord`, `full`, `spreg_ml`, `dense_traces` | 10^4 | 10^4 | none |
| `reference` | none | none | – |

GM and GMM have no size limit in either library, as fits or as references.
`memory_gib` and `fit_seconds` in `[limits]` cap one fit; `reach` needs `memory_gib`.
Fits under different caps are different points.

## References

| Estimators | Reference |
|---|---|
| ML | the same estimator with `lu`, float64, on the CPU |
| GM, GMM | the same spreg class |
| λ of `GM_Error` | has no standard error, so spreg's `GM_Error_Hom` is fitted too |

Inference mode adds references for the first `reference_first` replications;
timing mode adds one untimed fit where the design does not time the reference.

## Running

| `run` option | Meaning |
|---|---|
| `--out DIR` | where the records go; default `benchmarks/results/engine/<name>` (not in git) |
| `--retry-failed` | repeat recorded failures |
| `--allow-mixed` | add to records from another machine, code or package version |

* The same command resumes a run. More `replications` add to what is recorded.
* Fits run one at a time in a separate process, so a crash loses one fit.
* The engine sets no thread counts; each fit records torch's.
* Every configuration of a replication fits the same dataset with the same
  probe seeds. The order of the datasets is shuffled with `order_seed`.
* Times are not benchmark timings: fits share a process, without warm-up.
* `peak_gib` is the process's peak during the fit. It includes `start_gib`, what
  the process already held, so it is an upper bound for the fit.

| Outcome | Meaning |
|---|---|
| `ok` | fitted |
| `not finite` | fitted, but an estimate or standard error is NaN or infinite |
| `error` | an exception; `message` says which and where |
| `out of memory` | refused an allocation, or killed by the system (SIGKILL) |
| `memory cap`, `time cap` | stopped by the engine at `memory_gib` or `fit_seconds` |
| `crashed` | the process ended; `message` has the signal or exit code |
| `cannot run` | not tried; `message` has the reason |

Failures also record the `stage`: simulating data, building W, fitting or
standard errors. Without `memory_gib` a fit is stopped at 90% of the machine's
memory. A fit that runs out of memory in a process that has fitted before is
repeated in a new one before it is recorded.

## Records

```python
from benchmarks.engine.run import run
from benchmarks.engine.store import coefficients, load

path = run("benchmarks/engine/designs/smoke.toml", "out", n=1000)
fits = load(path)  # one row per fit; load(a, b) joins several stores
params = coefficients(fits)  # one row per coefficient
```

| File | Content |
|---|---|
| `fits.jsonl` | one line per fit, written when it ends |
| `runs.jsonl` | per run: system, versions, commit, settings, overrides, outcomes |
| `design-<hash>.toml` | each design that was run |

`load` adds the true coefficients, 95% intervals (estimate ± 1.96 SE) and
`delta_spatial` and `delta_beta`: the distance to the reference on the same
dataset, in the reference's standard errors. A reference fitted later also
serves earlier fits.
