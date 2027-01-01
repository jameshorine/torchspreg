# Benchmark engine

Runs a design file: simulates its data, fits every configuration to them and
records every fit, failures included ([#273](https://github.com/jameshorine/torchspreg/issues/273)).

| Mode | Question | How |
|---|---|---|
| `inference` | How accurate are the estimates and standard errors? | many datasets, one fit each |
| `timing` | How long does a fit take? | one dataset; new processes, warm-up, repeated fits |
| `reach` | What is the largest n that fits in memory, and why not more? | one fit per k and n, going up until it fails |

The engine is not in the PyPI package. Run it from a clone at the release's tag:

```bash
git clone --branch v0.3.1 https://github.com/jameshorine/torchspreg && cd torchspreg
pip install -e ".[spreg]"      # without the extra, spreg fits are recorded as "cannot run"
python -m benchmarks.engine plan benchmarks/engine/designs/smoke.toml     # runs nothing
python -m benchmarks.engine run benchmarks/engine/designs/smoke.toml      # about a minute
python -m benchmarks.engine status benchmarks/engine/designs/smoke.toml
python -m benchmarks.engine summary benchmarks/results/engine/smoke
```

| Design | Mode | Size |
|---|---|---|
| [`smoke.toml`](designs/smoke.toml) | inference | every estimator, n ≤ 10⁴; about a minute |
| [`scaling.toml`](designs/scaling.toml) | timing | n = 10³ to 10⁸ and k = 2 to 128; hours |
| [`reach.toml`](designs/reach.toml) | reach | n = 10³ to 10⁸ under an 8 GiB cap; hours |

### Designs of the benchmark scripts

| Script | Design | Differences |
|---|---|---|
| `scaling.py` | `scaling.toml` | adds n = 10⁸; the same data-generating process, other draws and probe seeds |
| `raster_scale.py` | `scaling.toml` with `--n 10000 1000000` | other draws and probe seeds; `cheb` and `lu`, no `mc` |
| `tutorial_raster.py` | none | its mask (land, islets, lake, gaps) and its regressors (one smooth, one iid) are not data settings |

* On the script's data and probe seeds, `scaling.toml`'s configurations give the
  script's estimates ([test](tests/test_scripts.py)).
* The scripts set the thread count of every library; the engine sets none, so
  their times are comparable only at equal thread counts.
* Compare totals, not setup and fit: the scripts build the estimator, with `cheb`'s
  traces, in the setup; the engine builds it in the fit.

## Design file

| At the top | Values | Default |
|---|---|---|
| `name` | names the default directory of the records | required |
| `mode` | `inference`, `timing`, `reach` | required |
| `seed` | of the data, mask, kNN weights and probes | 0 |
| `order_seed` | of the order of the fits, which is shuffled; reach mode has a [fixed order](#reach) | 0 |
| `beta_file` | a file with `[beta.<name>]` tables ([True coefficients](#true-coefficients)) | none |

Lists are crossed within a block, and every `[[data]]` block with every
`[[config]]` block. A setting of a block can be one value or a list.

| `[[data]]` | Values | Default |
|---|---|---|
| `n` | 1000, 10_000, … 10^8 (nominal) | required |
| `k` | regressors besides the constant | required |
| `rho` | inside (−1, 1), for `knn` within ±0.999: ρ (lag) or λ (error) | required |
| `w` | `rook`, `queen`, `knn` | `rook` |
| `mask` | `holes` (about 19% nodata), `full` | `holes` |
| `x` | `smooth`, `iid` | `smooth` |
| `beta` | name of a `[beta.<name>]` table: the true coefficients | 1, then 2, −1 repeating |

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
| `first` | inference mode: fit only the first m replications; one value, or one per n | all; `ord_first` for `ord` |

The estimator sets the model of the data. Settings a fit does not use are
dropped; spreg always fits in float64 on the CPU, with its own W.

`first` is for a slow configuration. Its replications are the first ones of the
others, so raising `replications` beyond it adds no fit to it. Above `replications` it
means all. It applies to the whole block and is not crossed. If two blocks contain the
same fit, the larger number holds: give the configuration a block of its own.

### Simulated data

| Part | Simulated as |
|---|---|
| y, lag | (I − ρW)⁻¹(Xβ + ε), ε ~ N(0, 1) |
| y, error | Xβ + (I − ρW)⁻¹ε |
| `iid` regressors | N(0, 1) |
| `smooth` regressors | (I − 0.9 W)⁻¹u, u ~ N(0, 1), then standardized |
| `knn` weights | the 6 nearest cells, after moving every centre by up to 0.25 cells per axis |

* W is row-standardized. Mask and W are the same in every replication; the regressors
  and ε are new.
* All configurations of one model (lag or error) fit the same datasets with the same
  probe seeds. The two models have different datasets.

### True coefficients

```toml
[beta.scaled]                  # a named set: one vector per k, the constant first
2 = [1.0, 2.0, -1.0]
8 = [1.0, 1.0, -0.5, 1.0, -0.5, 1.0, -0.5, 1.0, -0.5]

[[data]]
n = [1000, 10_000]
k = [2, 8]
rho = 0.7
beta = "scaled"                # or a list of names
```

* Two sets on the same data setting share the regressors, errors and probe seeds:
  only Xβ differs.
* A set needs a vector of k + 1 finite numbers for every k of the blocks that use it.
* `beta_file = "path.toml"` at the top of a design reads `[beta.<name>]` tables from
  another file, found from the design's directory. Its content is part of the design's
  hash, and a copy is kept with the records as `beta-<hash>.toml`: to run the stored
  design again, point `beta_file` to it.
* A name always means the same values, within a store and in stores that are read
  together. A changed set needs another name; under the same name it needs another
  directory, and the two cannot be read together.

### Settings per n

`[per_n]` settings take one value, or one per n: `{ 1000 = 200, 10_000 = 50 }`.

| Mode | `[per_n]` | Default |
|---|---|---|
| inference | `replications` | required |
| inference | `reference_first`: replications that also fit the reference | 0 |
| inference | `ord_first`: the default `first` of `ord`; 0 leaves `ord` out | 20 |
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
`memory_gib` and `fit_seconds` in `[limits]` cap one fit (in timing mode, one process
with all its fits). Fits under different caps are different points. Reach mode needs
`memory_gib`: a cap, or `"none"` together with `fit_seconds` ([Reach](#reach)). Windows
cannot enforce it, so reach mode does not run there.

`memory_gib` is on the whole process, so on a fit with what the process held before:
`start_gib`, in a new one about 0.35 GiB plus the data (more in inference mode, which
simulates them there). It is also on simulating the data; for reach mode see the table
in [Reach](#reach). The memory is read every 0.1 s, so a shorter peak can pass the cap.

## References

| Estimators | Reference |
|---|---|
| ML | the same estimator with `lu`, float64, on the CPU |
| GM, GMM | the same spreg class |
| λ of `GM_Error` | has no standard error, so spreg's `GM_Error_Hom` is fitted too |

Inference mode adds references for the first `reference_first` replications;
timing mode adds one untimed fit where the design does not time the reference.
A configuration that is itself the reference of others fits the larger of
`reference_first` and its `first`.

## Running

| `run` option | Meaning |
|---|---|
| `--out DIR` | where the records go; default `benchmarks/results/engine/<name>` (not in git) |
| `--auto` | first measure the memory of each configuration, then leave out what cannot fit |
| `--retry-failed` | repeat recorded failures |
| `--allow-mixed` | add to records from another machine, code or package version |

* After the design file, `plan`, `run` and `status` take `--n 1000 10000` (only these
  sizes) and `--set NAME=VALUE` for `seed`, `order_seed`, `name` and every `[per_n]` and
  `[limits]` setting of the mode, one value for all n:
  `run DESIGN.toml --n 1000 10000 --set processes=1 --set fits=3`. The run's line in
  `runs.jsonl` records them. Give `status` the same ones, and the same `--out`.
  `summary` takes one or more directories.
* `plan` does not look at the machine. `run` records what cannot run on it, and `status`
  counts that.
* The same command resumes a run. More `replications` or `processes` add to what is
  recorded. Another `seed`, cap, `fits`, `spreg_fits` or `warmup` makes new points,
  fitted from the start.
* Ctrl-C, `kill` or closing the terminal stops a run, its fit included, and removes its
  datasets. In a script that calls `run`, only Ctrl-C removes them. Where they stay, also
  after a power cut or `kill -9`, delete `benchmark-engine-*` in the system's temporary
  directory (`TMPDIR`).
* `nohup python -m benchmarks.engine run DESIGN.toml < /dev/null &` keeps a run going after
  the terminal is closed. On macOS it needs the `< /dev/null`.
* Fits run one at a time in a separate process, so a crash loses one fit.
* The engine sets no thread counts; each fit records torch's.
* In inference and reach mode, times are not benchmark timings: there is no warm-up.
* `peak_gib` is the process's peak during the fit. It includes `start_gib`, what
  the process already held, so it is an upper bound for the fit.

| Outcome | Meaning |
|---|---|
| `ok` | fitted |
| `not finite` | fitted, but an estimate or standard error is NaN or infinite; `--retry-failed` does not repeat it |
| `error` | an exception; `message` says which and where |
| `out of memory` | refused an allocation, or killed by the system (SIGKILL) |
| `memory cap`, `time cap` | stopped by the engine at `memory_gib` or `fit_seconds` |
| `crashed` | the process ended; `message` has the signal or exit code |
| `cannot run` | not tried: a rule, a limit, the disk or this machine; `message` has the reason. Every run checks it again |
| `not tried` | reach mode: the same configuration failed at a smaller n or k |

Failures also record the `stage`: simulating data, loading data, starting, building W,
fitting, standard errors (torchspreg's ML only; in the others they are part of fitting)
or repeating the fit. In inference and timing mode, a fit without `memory_gib` is stopped
at 90% of the machine's memory. A fit that runs out of memory in a process that has
fitted before is repeated in a new one before it is recorded.

### Timing

* Every process is new: one cold fit, `warmup` fits, then `fits` timed ones. The
  data are simulated once, in another process. Configurations are shuffled.
* `plan` counts every fit; `run`, `status` and `fits.jsonl` count processes.
* **Disk:** since the order is shuffled, the datasets of all sizes are in `TMPDIR` at
  once, each until its last fit. One has about n · (8k + 17) bytes, with kNN n · 76 more:
  7.6 GB in all for `scaling.toml`. One size at a time (`--n`) takes less. Data without
  room are `cannot run`, and the same command tries them again.
* A torchspreg sample is building the weights operator plus the fit. A spreg
  sample is the fit; its weights object is built before, once per process, and that
  time is kept apart as `weights_s`. Building W starts from the mask (rook, queen) or
  from the neighbours already found (kNN), in both libraries.
* `timings(load(path))` gives the median of the process medians, their range and
  a 95% interval from a bootstrap of processes, then of fits within each. Use 5
  processes or more: with 2 the interval covers only about 60%.
* Every process is checked against the reference. An exact method in float64 that
  is off by more than 1e-6 fails the run (`check` = `failed`): the spatial parameter
  absolute, the log-likelihood relative, and a β relative to the larger of itself and
  its standard error. GM and GMM in float64 count as exact. Any other method is
  `flagged` beyond 0.25 standard errors. A result that is not finite counts as off.
* `check` is empty for the reference itself, and where no reference could run: ML above
  the limit of `lu`, GM and GMM without spreg. A failed check stays in its directory:
  after a fix, use another one.

### Reach

* **Order:** up in k, then in n, then one dataset after another, each with its
  configurations as the design lists them; `plan --points` shows it. So a run that ends
  early lacks the largest k. Every fit has a new process. The data are simulated in
  another one and pass through `TMPDIR`, one dataset at a time.
* **After a failure** at n for one k (any outcome from `error` to `crashed` above), the
  configuration is recorded as `not tried` at every larger n for that k, and at that n
  and above for every larger k. `message` names the failure and `stopped_by` is the `id`
  of its point. Each data setting (W, mask, regressors, ρ, set of true coefficients)
  counts on its own. What `cannot run` stays so, whatever failed before.
* If `--retry-failed` turns a failure into a fit, the points that it had ended are tried
  too. With `--n`, failures at other sizes do not count.
* `reach(load(a, b))` has a row per machine, cap, configuration, data setting and k: the
  largest n that fitted, and the first failure above it with its outcome, stage and
  message. Without a failure it shows the first `not tried`, else the first
  `cannot run`. A `not finite` fit counts as fitted, with `finite` = False.
* Use a directory per machine. In a shared one (`--allow-mixed`) a failure on one machine
  also ends the series on the other. Two directories of the same machine and cap are one
  row, so a fit in one hides a failure at that n in the other.
* `memory cap` is the engine's stop; `out of memory` is the system or the GPU refusing.
* Fits on MPS count in the process's memory. On CUDA, `cuda_peak_gib` and
  `cuda_last_gib` give the GPU's; the cap does not apply to it.

| `memory_gib` | A fit is stopped | Simulating its data is stopped |
|---|---|---|
| up to 90% of the machine's memory | at the cap, or after `fit_seconds` | at 90% of the machine's memory |
| above it | at the cap, or after `fit_seconds` | at the cap, or after `fit_seconds` |
| `"none"` | after `fit_seconds`, or by the system | after `fit_seconds`, or by the system |

Where `fit_seconds` limits simulating, it also limits loading the data in the fit's
process. Simulating, loading and fitting each have their own clock.

Above the machine's memory a fit goes on in swap, and `peak_gib` includes what is
swapped out. It is slow, and can take memory from every other program. On macOS the
swap is on the same disk as the datasets: leave room for both. `disk_free_gib` is the
free space when a fit starts, `swap_used_gib` the swap in use then, and
`swap_peak_gib` the most while it runs.

### `--auto`

For designs in inference or timing mode with n above 10⁵. It fits each such
configuration once at n = 10⁴ and 10⁵ and draws a straight line through the two
peaks. The line is an estimate, and can be about 3 times too high for work done in
blocks. So only a point predicted to need 4 times the cap is left out, recorded as
`cannot run`; the cap stops the others. Without `--auto` every point is tried.

## Records

From Python, in a script in the root of the clone:

```python
from benchmarks.engine.run import run
from benchmarks.engine.store import accuracy, coefficients, load, reach, timings

if __name__ == "__main__":  # needed in a script: the fit's process imports it too
    path = run("benchmarks/engine/designs/smoke.toml", "out", n=1000)
    fits = load(path)  # one row per fit; load(a, b) joins several directories
    params = coefficients(fits)  # one row per coefficient
    accuracy(fits)  # inference: bias, SD, mean SE, coverage of the spatial parameter
    # timings(fits) and reach(fits) for the other modes
```

These functions give the same from a table kept with `fits.to_parquet(...)` (it needs
pyarrow). In a CSV file the lists become text.

| File | Content |
|---|---|
| `fits.jsonl` | one line per fit (timing mode: per process, with all its fits), written when it ends; if one was repeated, its last line counts |
| `runs.jsonl` | per run, a line at its start: system, versions, commit, settings, overrides, and the caps on fits (`caps`) and on simulating the data (`data_caps`); and one at its end: status and outcomes. Without the second it still runs or was cut off |
| `design-<hash>.toml` | each design that was run; `.json` if `run` got a dict |
| `beta-<hash>.toml` | its `beta_file`, if it has one |

| Field of a fit | Content |
|---|---|
| `label`, `role` | the configuration's name in the tables; `measured`, `reference`, or `both`: in the design and the reference of others |
| `n`, `n_cells` | the nominal n, and the number of valid cells, which were fitted |
| `r` | the replication (inference) or process (timing), from 0; null: the point cannot run |
| `beta_set`, `beta_true` | name of the set (none: null) and the true coefficients, the constant first |
| `var_xb` | variance of Xβ over the valid cells; missing if no data were simulated |
| `beta`, `se_beta`, `spatial`, `se_spatial` | the estimates and their standard errors |
| `sig2`; `logll`, `nfev` | σ²; of ML also the log-likelihood and, in torchspreg, how often it was evaluated |
| `elapsed_s` | seconds until the outcome; also of a fit that failed |
| `first_in_process` | whether its process had fitted nothing before |
| `memory_gib`, `fit_seconds` | the caps in the design's `[limits]`; missing without one |
| `available_gib`, `swap_used_gib` | the machine's free memory and swap in use when the fit started |
| `swap_peak_gib` | the most swap in use while it ran; more than `swap_used_gib`: it was swapped out, or another program for it |
| `disk_free_gib` | reach mode: free disk space then, where the datasets are written |
| `stopped_by` | reach mode, `not tried`: `id` of the point whose failure is the reason |

| Seconds of | torchspreg | spreg |
|---|---|---|
| inference, reach: building W | `weights_s` | `weights_s` |
| inference, reach: the fit | `fit_s` | `fit_s` |
| timing: building W | `cold_setup_s`, `setup_samples_s` | `weights_s`, in no sample |
| timing: the fit | `cold_fit_s`, `fit_samples_s` | `cold_fit_s`, `fit_samples_s` |
| timing: a sample | `cold_s`, `samples_s`: both | `cold_s`, `samples_s`: the fit |

`load` adds 95% intervals (estimate ± 1.96 SE) and
`delta_spatial` and `delta_beta`: the distance to the reference on the same
dataset, in the reference's standard errors. A reference serves the fits of its own
directory, earlier ones too.
