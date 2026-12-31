# Setup

How the benchmarks run, on what, and how to reproduce them. What they
measure: {doc}`design`.

## Where benchmarks run

Full runs on dedicated hardware only, never on CI or laptops
([#126](https://github.com/jameshorine/torchspreg/issues/126)).

| Machine | {term}`Combinations <combination>` | Status |
|---|---|---|
| CPU box | spreg `"LU"` and every torchspreg method on CPU | full [#2](https://github.com/jameshorine/torchspreg/issues/2) run pending |
| Apple silicon | `"cheb"` and `"mc"` on {term}`MPS` | preliminary runs on an Apple M2 laptop ({doc}`results`) |
| {term}`CUDA` box | `"cheb"` on CUDA | pending ([#48](https://github.com/jameshorine/torchspreg/issues/48)) |
| Colab GPU (T4, L4, A100) | data gathering only, not a benchmark machine: tests, scale checks, precision, memory and the {ref}`engine <setup-engine>` on CUDA; preliminary fit times on a T4, not to be quoted as benchmarks | [validation notebook](https://colab.research.google.com/github/jameshorine/torchspreg/blob/dev/notebooks/colab_cuda_validation.ipynb) ([#228](https://github.com/jameshorine/torchspreg/issues/228)), [engine notebook](https://colab.research.google.com/github/jameshorine/torchspreg/blob/dev/notebooks/colab_engine_cuda.ipynb) ([#48](https://github.com/jameshorine/torchspreg/issues/48), times [#300](https://github.com/jameshorine/torchspreg/issues/300)) |

(setup-scale-checks)=
## Scale checks

`pytest benchmarks/scale`, on dedicated hardware:

* **Checks:** fits run with no n × n object; peak memory within bounds;
  recovery of the true parameters; {term}`float32 <dtype>` on MPS (and on CUDA where a check
  sets it; most CUDA checks run float64) agrees with float64 on the CPU; NSLX Wald coverage (2,000 replications).
* **When:** before each release, and when operators, {term}`log-determinant` methods
  or solvers change.
* **Hardware:** MPS and CUDA cases skip without the device; record CPU, GPU
  and RAM with the results.

## Environment capture

Each JSON records:

* CPU and GPU model, RAM, OS;
* Python, torch, numpy, scipy, pandas, libpysal and spreg versions; BLAS and
  LAPACK builds;
* thread settings;
* the git commit, and whether the code differed from it.

No host names, user names or local paths.

## Timing protocol

From [`_common.py`](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/_common.py):

* Each configuration (model, method, device) runs in a fresh process, so its
  peak memory is its own and no earlier fit affects it.
* In that process: 1 cold fit, 2 untimed warm-up fits, then 30 timed fits
  (15 for spreg).
* Timed: building the {term}`weights operator` and the estimator, then the fit.
  Untimed: loading or simulating the data, and spreg's libpysal W.
* The device is synchronized before every timer start and stop.
* Reported: median, interquartile range (IQR) and a bootstrap 95% CI of the
  median; every sample is kept in the JSON.
* Applies to `scaling.py`, `california.py`, `raster_scale.py` and
  `tutorial_raster.py --config full`. `panel_ncovr.py` times a cold fit and
  `--repeat` fits (default 2); `spatial_ml_devices.py` times 1500 training
  epochs in total and each epoch after the first 5.

## Threads and precision

* Every math library is pinned to the same thread count before the fit
  processes start; a second run uses 1 thread for the fits on the CPU.
  The {ref}`engine <setup-engine>` sets no thread counts; it records torch's.
* Timed CPU, CUDA and spreg fits run in float64, except
  `spatial_ml_devices.py`, which also times CPU float32. The scale and Colab
  checks also run float32 on CUDA, untimed; the engine notebook times it.
* MPS has no float64, so MPS fits run their n-length work (products with W,
  trace {term}`probes <probe>`) in float32.
* The optimizer and information matrix use float64 on the CPU on every device.

## Memory

The process's peak in GiB (2³⁰ bytes), interpreter and libraries included:

| OS | Measure |
|---|---|
| macOS | peak physical footprint, including the GPU's share of the shared memory |
| Linux | peak resident memory (VmHWM); CUDA memory reported separately |

## Commands

```bash
python benchmarks/scaling.py --devices cpu mps            # add cuda on NVIDIA hardware
python benchmarks/scaling.py --devices cpu --threads 1
python benchmarks/plot_scaling.py benchmarks/results/scaling-<machine>.json
python benchmarks/california.py --devices cpu mps --spreg --ties 12
python benchmarks/california.py --symmetrize --devices cpu mps --spreg
python benchmarks/raster_scale.py --side 100 --devices cpu mps --spreg
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
python benchmarks/tutorial_raster.py --config full --devices cpu cuda
python benchmarks/panel_ncovr.py
python benchmarks/spatial_ml_devices.py --devices cpu mps
pytest benchmarks/scale                                   # scale checks
```

(setup-engine)=
## Benchmark engine

The benchmarks are not in the PyPI package. Run them from a clone at the
release's tag, so that the code is the released one:

```bash
git clone --branch v0.3.0 https://github.com/jameshorine/torchspreg && cd torchspreg
pip install -e ".[spreg]"
python -m benchmarks.engine plan benchmarks/engine/designs/scaling.toml   # runs nothing
python -m benchmarks.engine run benchmarks/engine/designs/smoke.toml      # about a minute
python -m benchmarks.engine summary benchmarks/results/engine/smoke
```

Design files, modes, records and options:
[README](https://github.com/jameshorine/torchspreg/blob/main/benchmarks/engine/README.md).

## Outputs

* One JSON per run in
  [`benchmarks/results/`](https://github.com/jameshorine/torchspreg/tree/main/benchmarks/results),
  named `<benchmark>[-<config>][-<t>thread]-<machine>.json`; `<machine>` is the
  CPU and GPU model, so machines do not overwrite each other.
* Figures from `plot_scaling.py` under `results/…/figures/`.
* The engine writes one directory per design under `benchmarks/results/engine/`
  (not in git).
* Scale checks write no JSON: pass or fail, posted on the release issue.
