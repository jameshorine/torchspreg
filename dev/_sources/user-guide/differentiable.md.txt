---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
guide:
  group: Scale and simulation
  order: 140
  summary: The likelihood as a PyTorch loss
---

# Differentiable spatial likelihoods

The log-Jacobian $\log|I - \rho W|$ is differentiable with every method except
`"lu"`. `torchspreg.nn.SpatialLagNLL` is the negative
log-likelihood of

$$ y = \rho W y + f(X) + \varepsilon $$

for **any** mean function $f$, such as a neural network, so spatial
autocorrelation can be estimated jointly with a flexible model.

```{code-cell} ipython3
import numpy as np
import torch

from torchspreg import RasterWeights, SpatialLag, resolvent
from torchspreg.nn import SpatialLagNLL

torch.manual_seed(0)
rng = np.random.default_rng(0)
op = RasterWeights(np.ones((60, 60), dtype=bool), contiguity="rook")
n = op.n



def smooth_field():
    """A spatially smooth, standardized covariate (as raster covariates are)."""
    s = resolvent(op, 0.95, torch.from_numpy(rng.standard_normal(n))).numpy()
    return (s - s.mean()) / s.std()


x = np.column_stack([smooth_field(), smooth_field()])
f_true = np.sin(2 * x[:, 0]) + 0.5 * x[:, 1] ** 2      # a nonlinear mean
rho_true = 0.5
y = resolvent(op, rho_true, torch.from_numpy(f_true + 0.3 * rng.standard_normal(n)))
X = torch.from_numpy(x)
```

A linear spatial lag model cannot represent $f$. Because the covariates are
spatially smooth, the part of $f$ it misses is spatially autocorrelated too,
and $\hat\rho$ absorbs it:

```{code-cell} ipython3
Xl = np.column_stack([np.ones(n), x])
linear = SpatialLag(op, method="cheb").fit(y.numpy(), Xl)
print(f"linear SAR: rho = {linear.spatial:.3f}  (true {rho_true})")
```

Now fit a small MLP and $\rho$ jointly by gradient descent on the exact
spatial likelihood ($\sigma^2$ is profiled out):

```{code-cell} ipython3
net = torch.nn.Sequential(
    torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(),
    torch.nn.Linear(32, 1),
).double()
raw_rho = torch.zeros((), dtype=torch.float64, requires_grad=True)
nll = SpatialLagNLL(op, method="cheb")
opt = torch.optim.Adam([*net.parameters(), raw_rho], lr=1e-2)

for step in range(1500):
    opt.zero_grad()
    loss = nll(y, net(X), torch.tanh(raw_rho))
    loss.backward()
    opt.step()

print(f"neural SAR: rho = {torch.tanh(raw_rho).item():.3f}  (true {rho_true})")
```
