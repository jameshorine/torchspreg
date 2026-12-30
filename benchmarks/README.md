# Benchmarks

Speed, memory and accuracy of torchspreg's ML estimators against exact
computation and [spreg](https://github.com/pysal/spreg).

The documentation is the reference: [Benchmarks](https://jameshorine.github.io/torchspreg/stable/benchmarks/index.html)
([design](https://jameshorine.github.io/torchspreg/stable/benchmarks/design.html),
[setup](https://jameshorine.github.io/torchspreg/stable/benchmarks/setup.html),
[results](https://jameshorine.github.io/torchspreg/stable/benchmarks/results.html)).
This file lists the scripts and how to run them.

| Script | Writes to [`results/`](results/) |
|---|---|
| [`scaling.py`](scaling.py), [`plot_scaling.py`](plot_scaling.py) | `scaling[-<t>thread]-<machine>.json`, figures |
| [`california.py`](california.py) | `california-4nn[-sym][-<t>thread]-<machine>.json` |
| [`raster_scale.py`](raster_scale.py) | `raster-<side>x<side>[-<t>thread]-<machine>.json` |
| [`tutorial_raster.py`](tutorial_raster.py) | `tutorial-raster-<config>[-<t>thread]-<machine>.json` |
| [`panel_ncovr.py`](panel_ncovr.py) | `panel-ncovr-<machine>.json` |
| [`spatial_ml_devices.py`](spatial_ml_devices.py) | `spatial-ml-devices-<machine>.json` |
| [`engine/`](engine/) | under construction ([#273](https://github.com/jameshorine/torchspreg/issues/273)): one code path for simulated data, fits and records; see its [README](engine/README.md) |
| [`scale/`](scale/) | nothing: pass or fail, posted on the release issue |
| [`_common.py`](_common.py) | shared isolation, timing, statistics, checks and JSON output |

Full runs on dedicated hardware only, never on CI or laptops
([#126](https://github.com/jameshorine/torchspreg/issues/126)).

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
```

## Engine tests

```bash
pytest benchmarks/engine/tests
```

Unit tests at n ≤ 10⁴, run by CI; they time nothing.

## Scale checks

```bash
pytest benchmarks/scale
```

One file per topic: `ols`, `gm`, `ml`, `regimes`, `panels`, `sur`,
`diagnostics`, `probit`, `operators`. Plain `pytest` and CI never collect
them. What they check, and when to run them:
[setup](https://jameshorine.github.io/torchspreg/stable/benchmarks/setup.html#scale-checks).
