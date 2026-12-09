# Installation

torchspreg requires Python 3.13 or later and PyTorch 2.10 or later.

```bash
pip install torchspreg
```

For building weights from `xarray` {term}`rasters <raster>`, install the raster extra:

```bash
pip install "torchspreg[raster]"
```

## Devices and precision

| device | default {term}`dtype` | notes |
|---|---|---|
| `cpu` | float64 | all methods |
| `cuda` | float64 | {term}`matrix-free` methods run on the GPU |
| `mps` | float32 | Apple GPUs have no float64; scalar and `k x k` algebra stays in float64 on the CPU |

Only the `n`-length work runs on the device: products with `W`, residuals, and
trace {term}`probes <probe>`. The optimizer, Gram matrices and information matrix always use
float64 on the CPU.
