# Glossary

Terms used across these pages. Each page links a term at its first use.

```{glossary}
:sorted:

2SLS
two-stage least squares
  Two-stage least squares: regress each {term}`endogenous` variable on the
  {term}`instruments <instrument>`, then use the fitted values in place of the
  variable. The spatial lag model by 2SLS uses $WX$, $W^2X$ as instruments for
  $Wy$.

BSK tests
  Baltagi, Song and Koh {term}`LM tests <LM test>` for panels: random effects
  (LM1), spatial error correlation (LM2), and both jointly (LMJ).

Chebyshev log-determinant
  `method="cheb"`: approximates the {term}`log-determinant` by a Chebyshev
  polynomial series in $W$, with the traces estimated by random
  {term}`probes <probe>`. Each probe needs one product $Wx$ per degree: by
  default 120 degrees × 32 probes = 3,840 products, each a {term}`stencil`
  step on a {term}`raster`. {term}`Matrix-free`.

Chow test
  Tests whether coefficients differ across {term}`regimes`.

combination
  One {term}`estimation method` on one {term}`device`, such as `"cheb"` on
  `cuda`. It is real if the {term}`log-determinant` runs on that device:
  `"full"`, `"ord"` and `"lu"` on `cpu` only; `"cheb"` and `"mc"` on `cpu`,
  `cuda` and `mps`.

concentrated likelihood
concentrated out
profiled out
profile likelihood
  For a fixed $\rho$, the best $\beta$ and $\sigma^2$ have closed forms,
  $\hat\beta(\rho) = (X^\top X)^{-1}X^\top(I - \rho W)y$ and
  $\hat\sigma^2(\rho) = e^\top e/n$ with $e = (I - \rho W)y - X\hat\beta(\rho)$.
  Substituting them ("concentrating" or "profiling" them out) leaves a search
  over $\rho$ alone. For the {term}`spatial lag model`:
  $\ell(\rho) = \text{const} - \tfrac{n}{2}\log\hat\sigma^2(\rho) + \log\lvert I - \rho W\rvert$.

CUDA
  NVIDIA's GPU platform; a PyTorch device (`device="cuda"`).

difference-in-differences
DiD
  Estimates a treatment effect as the change in treated units minus the change
  in untreated units. Rests on parallel trends: without treatment, both would
  have changed equally on average.

direct impact
indirect impact
impacts
spillover
  In a model with $\rho W y$, a change in $x_i$ moves $y_i$ (direct impact)
  and, through $(I - \rho W)^{-1}$, other units' $y$ (indirect impact, or
  spillover). Total impact = direct + indirect.

dtype
float32
float64
  Floating-point precision of a tensor: float32 (single, about 7 digits) or
  float64 (double, about 16 digits). {term}`MPS` supports only float32.

endogenous
  A regressor correlated with the error term, such as $Wy$ in the
  {term}`spatial lag model`. {term}`OLS` is then biased; {term}`instruments
  <instrument>` fix it.

fixed effects
  Panel model with one intercept per unit, removed by subtracting each unit's
  mean over time (the within transformation).

GMM
GM
  Generalized method of moments: estimates parameters by matching sample
  moments to their expected values. Needs no {term}`log-determinant` and no
  normality.

HAC
  Heteroskedasticity and autocorrelation consistent {term}`standard errors
  <standard error>`: robust to {term}`heteroskedasticity` and to correlation
  between nearby units, via a distance kernel.

heteroskedasticity
  Error variance that differs across observations. Ordinary
  {term}`standard errors <standard error>` are then wrong.

Hutchinson estimator
probe
  Estimates the trace of a matrix $A$ as the average of $z^\top A z$ over
  random vectors $z$ (probes) {cite:p}`hutchinson1990`. Needs only products
  $Az$, so it is {term}`matrix-free`.

instrument
instrumental variables
  A variable correlated with an {term}`endogenous` regressor but not with the
  error. Used by {term}`2SLS` and {term}`GMM`.

isolate
island
  A unit with no neighbours; its row of $W$ is zero.

k nearest neighbours
  Weights where each unit's neighbours are the $k$ closest units. Not
  symmetric: $j$ can be among $i$'s neighbours without the reverse.

Kronecker product
  $A \otimes B$ replaces each entry $a_{ij}$ of $A$ with the block
  $a_{ij}B$. Panel weights for $T$ periods are $I_T \otimes W$.

LM test
Lagrange multiplier test
  Tests on {term}`OLS` residuals for whether a {term}`spatial lag
  <spatial lag model>` or {term}`spatial error <spatial error model>` term is
  needed. Robust versions allow for the other term.

log-determinant
Jacobian
  $\log\lvert I - \rho W\rvert$, the likelihood term for the spatial
  feedback. Exact methods cost $O(n^3)$ or need a sparse factorization; the
  {term}`Chebyshev <Chebyshev log-determinant>` and {term}`Monte Carlo
  <Monte Carlo log-determinant>` methods approximate it at large $n$.

matrix-free
  Uses only products $Wx$; never stores or factors a dense $n \times n$
  matrix. Memory grows with $n$, not $n^2$.

maximum likelihood
ML
  Estimates parameters by maximizing the likelihood of the data under the
  model, here with normal errors. See {term}`concentrated likelihood`.

MESS
matrix exponential spatial specification
  $e^{\alpha W} y = X\beta + \varepsilon$: like the {term}`spatial lag
  model`, with a matrix exponential in place of $I - \rho W$. Its
  {term}`log-determinant` is zero.

MLP
  Multilayer perceptron: a basic neural network of weighted sums, each
  followed by a nonlinearity such as tanh. "2 → 32 → 32 → 1" means 2 inputs,
  two hidden layers of 32 units and 1 output.

device
  Where torch keeps and computes the n-length arrays of a fit: `cpu`, `cuda`
  or `mps` (`torch.device`).

estimation method
  How a {term}`maximum likelihood` fit computes the {term}`log-determinant`:
  `method="full"`, `"ord"`, `"lu"`, `"cheb"` or `"mc"`.

Monte Carlo log-determinant
  `method="mc"`: approximates the {term}`log-determinant` from a power
  series in $W$ with traces estimated by random {term}`probes <probe>`
  {cite:p}`barry1999`. {term}`Matrix-free`.

Moran's I
  Measures spatial autocorrelation: whether a variable, often regression
  residuals, is similar at neighbouring units.

MPS
  Metal Performance Shaders: Apple silicon's GPU as a PyTorch {term}`device`
  (`device="mps"`). Supports {term}`float32` only.

OLS
  Ordinary least squares: the non-spatial linear regression.

operator
weights operator
  An object that computes $Wx$ (and $W^\top x$) without storing $W$ as a
  dense matrix, for example from a sparse matrix or a {term}`raster`
  {term}`stencil`.

queen contiguity
  Neighbours share an edge or a corner. See {term}`rook contiguity`.

random effects
  Panel model where each unit's offset is a random draw, independent of the
  regressors.

raster
  A grid of cells, as in an image or satellite product. torchspreg builds its
  {term}`contiguity <rook contiguity>` weights from a {term}`stencil`, so no
  $W$ is stored.

regimes
  Groups of observations, each with its own coefficients.

rook contiguity
  Neighbours share an edge. See {term}`queen contiguity`.

row-standardized
  Each row of $W$ sums to 1, so $Wy$ is the average of the neighbours' $y$.

SLX
  Spatial lag of X: the model adds $WX$, the neighbours' covariates.

stencil
  Computes $Wx$ on a {term}`raster` without storing $W$: shift the grid one
  cell in each neighbour direction, add the shifted copies, and divide each
  cell by its number of neighbours. One stencil step is one pass over the
  grid.

spatial Durbin model
Durbin
  The {term}`spatial lag model` plus $WX$: $y = \rho W y + X\beta + WX\theta + \varepsilon$.

spatial error model
SEM
  $y = X\beta + u$, $u = \lambda W u + \varepsilon$: the errors are
  correlated across neighbours.

spatial lag model
SAR
  $y = \rho W y + X\beta + \varepsilon$: each outcome depends on the
  neighbours' outcomes.

standard error
  The estimated standard deviation of an estimate; the basis of z- and
  t-statistics and p-values.

SUR
seemingly unrelated regressions
  Several regression equations whose errors are correlated across
  equations, estimated jointly.

two-way fixed effects
  Panel model with one intercept per unit and one per period. See
  {term}`fixed effects`.

weights matrix
spatial weights
  The $n \times n$ matrix $W$, with $w_{ij} > 0$ when units $i$ and $j$ are
  neighbours and $w_{ii} = 0$.
```
