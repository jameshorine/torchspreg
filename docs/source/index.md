# torchspreg

**Matrix-free, differentiable spatial econometrics in PyTorch.**

torchspreg fits spatial regression models (OLS diagnostics, ML and GMM lag and
error models, Durbin, regimes, panels, SUR and probit) at raster scale, with
millions of observations, on CPU, Apple silicon (MPS) and CUDA. It is built to
work with the PySAL ecosystem: it takes `libpysal` weights, and its classes
reproduce the interface and results of [spreg](https://pysal.org/spreg/).

## Where to start

| If you want to | Read |
|---|---|
| install torchspreg | {doc}`installation` |
| run a spatial regression analysis from start to finish | {doc}`user-guide/tutorial` |
| work through an applied analysis: panels, regimes, rasters, neural networks | {doc}`tutorials` |
| switch from spreg | {doc}`user-guide/quickstart` |
| find a model or topic | {doc}`user-guide/index` |
| look up a class or function | {doc}`api` |

```{toctree}
:caption: Get started
:hidden:

installation
tutorials
user-guide/quickstart
```

```{toctree}
:caption: User guide
:hidden:

user-guide/index
```

```{toctree}
:caption: Benchmarks
:hidden:

benchmarks/index
```

```{toctree}
:caption: Reference
:hidden:

api
references
```
