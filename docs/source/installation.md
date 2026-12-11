# Installation

torchspreg requires Python 3.13 or later and PyTorch 2.10 or later.

```bash
pip install torchspreg
```

For building weights from `xarray` {term}`rasters <raster>`, install the raster extra:

```bash
pip install "torchspreg[raster]"
```

torchspreg does not need spreg. To print spreg's own report instead of the
torchspreg summary report, install the spreg extra and choose the style:

```bash
pip install "torchspreg[spreg]"
```

```python
torchspreg.set_summary_style("spreg")  # for the session
with torchspreg.set_summary_style("spreg"):  # or for the fits in the block
    model = torchspreg.ML_Lag(y, x, w)
```

The two reports have the same layout; spreg's also reproduces spreg's defects
on the installed numpy ({ref}`regimes-spreg`).

## Devices and precision

| device | default {term}`dtype` | notes |
|---|---|---|
| `cpu` | float64 | all methods |
| `cuda` | float64 | {term}`matrix-free` methods run on the GPU |
| `mps` | float32 | Apple GPUs have no float64; scalar and `k x k` algebra stays in float64 on the CPU |

Only the `n`-length work runs on the device: products with `W`, residuals, and
trace {term}`probes <probe>`. The optimizer, Gram matrices and information matrix always use
float64 on the CPU.
