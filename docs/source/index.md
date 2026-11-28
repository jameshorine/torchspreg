# torchspreg

**Matrix-free, differentiable spatial econometrics in PyTorch.**

torchspreg estimates maximum-likelihood spatial lag and spatial error models at
raster scale, with millions of observations, on CPU, Apple silicon (MPS) and
CUDA. It is built to work with the PySAL ecosystem. It takes `libpysal`
weights, and its `ML_Lag` and `ML_Error` classes reproduce the interface and
results of [spreg](https://pysal.org/spreg/).

```{toctree}
:maxdepth: 2

installation
user-guide/tutorial
user-guide/quickstart
user-guide/simulation
user-guide/ols
user-guide/gmm
user-guide/durbin
user-guide/regimes
user-guide/panels
user-guide/sur
user-guide/spsearch
user-guide/california
user-guide/raster
user-guide/differentiable
benchmarks
api
references
```
