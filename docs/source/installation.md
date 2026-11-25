# Installation

torchspreg requires Python 3.13 or later and PyTorch 2.10 or later.

```bash
pip install torchspreg
```

From conda-forge (where PyTorch is named `pytorch`), after the first release:

```bash
conda install -c conda-forge torchspreg
```

For building weights from `xarray` rasters, install the raster extra:

```bash
pip install "torchspreg[raster]"
```

## Devices and precision

| device | default dtype | notes |
|---|---|---|
| `cpu` | float64 | all methods |
| `cuda` | float64 | matrix-free methods run on the GPU |
| `mps` | float32 | Apple GPUs have no float64; scalar and `k x k` algebra stays in float64 on the CPU |

Only the `n`-length work runs on the device: products with `W`, residuals, and
trace probes. The optimizer, Gram matrices and information matrix always use
float64 on the CPU.
