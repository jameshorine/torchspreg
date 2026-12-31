# torchspreg

**Matrix-free, differentiable spatial econometrics in PyTorch.**

torchspreg fits spatial regression models ({term}`OLS` diagnostics, {term}`ML <maximum likelihood>` and {term}`GMM` lag and
error models, {term}`Durbin <spatial Durbin model>`, {term}`regimes`, panels, {term}`SUR` and probit) at {term}`raster` scale, with
millions of observations, on CPU, Apple silicon ({term}`MPS`) and {term}`CUDA`. It is built to
work with the PySAL ecosystem: it takes `libpysal` weights, and its classes
reproduce the interface and results of [spreg](https://pysal.org/spreg/).

## Where to start

| If you want to | Read |
|---|---|
| install torchspreg | {doc}`installation` |
| run a spatial regression analysis from start to finish | {doc}`user-guide/tutorial` |
| work through an applied analysis: panels, regimes, rasters, neural networks | {doc}`tutorials` |
| switch from spreg | {doc}`user-guide/quickstart` |
| get numbers out of a fitted model | {doc}`user-guide/results` |
| find a model or topic | {doc}`user-guide/index` |
| look up a class or function | {doc}`api` |
| look up a term | {doc}`glossary` |

```{toctree}
:caption: Get started
:hidden:

installation
tutorials
user-guide/quickstart
user-guide/results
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
glossary
references
```
