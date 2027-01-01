---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
guide:
  group: Regimes, systems and panels
  order: 115
  summary: Difference-in-differences when treatment spills over to neighbours
---

# Difference-in-differences with spatial spillovers

{term}`Difference-in-differences` (DiD) compares the change in treated units
with the change in untreated units. If treatment also affects neighbours, the
untreated units are no longer a clean comparison. The recipe adds each unit's
exposure to treated neighbours to a {term}`two-way fixed effects` regression
{cite:p}`delgado2015,butts2021`. {class}`~torchspreg.PanelFE` fits it; no new
class is needed.

## The model

$$
y_{it} = \alpha_i + \gamma_t + \tau D_{it} + \delta (W D_t)_i + X_{it}\beta + e_{it}
$$

| Term | Meaning |
|---|---|
| $\alpha_i$, $\gamma_t$ | unit and period effects |
| $D_{it}$ | 1 if unit $i$ is treated in period $t$ |
| $(W D_t)_i$ | exposure: with {term}`row-standardized` $W$, the share of $i$'s neighbours that are treated |
| $\tau$ | direct effect: the effect of a unit's own treatment, its exposure held fixed |
| $\delta$ | spillover effect: the effect of exposure going from 0 to 1 (all neighbours treated), own treatment held fixed |

The model is an {term}`SLX` panel: it has no $\rho W y$, so effects reach
neighbours in $W$ and stop there.

## What identifies the effects

| Assumption | Requires | If it fails |
|---|---|---|
| Parallel trends at every exposure | with no treatment anywhere, the expected change in $y$ given $X$ is the same whatever a unit's $D$ *and* its exposure | $\hat\tau$ and $\hat\delta$ absorb the difference in trends |
| Spillovers only through $W$ | other units' treatment matters only through $(W D_t)_i$, linearly, with the same $\delta$ for treated and untreated units | the rest of the spillover can bias $\hat\tau$ and $\hat\delta$ |
| No anticipation | before treatment starts, outcomes do not respond to a unit's own or its neighbours' future treatment | the pre-treatment periods are not a clean baseline |
| Exposure varies | within at least one treatment group, units differ in exposure | $D$, $W D$ and the period effects are collinear: huge or missing (NaN, blank in the report) {term}`standard errors <standard error>`, or a singular matrix error |

The first and third extend the usual DiD assumptions to exposure
{cite:p}`butts2021`. The first three cannot be proved from the data; the fourth
can be checked.

## What goes wrong without the exposure term

Let $\hat\pi$ be the coefficient of $D$ when $WD$ is regressed on $D$, $X$ and
both sets of effects. By the omitted-variable formula, the regression without
$WD$ gives exactly

$$
\hat\tau_{\text{omit}} = \hat\tau + \hat\delta\,\hat\pi .
$$

With one treatment date and no $X$, $\hat\pi = \bar h_1 - \bar h_0$: the mean
exposure of treated units minus that of untreated units after treatment
starts. The bias depends on the effect one wants:

| Target | Value | Bias of $\hat\tau_{\text{omit}}$ |
|---|---|---|
| direct effect | $\tau$ | $\delta(\bar h_1 - \bar h_0)$: the sign of $\delta$ if treated units cluster, the opposite sign if they are spread apart |
| total effect on the treated | $\tau + \delta \bar h_1$ | $-\delta \bar h_0$: the untreated units' spillover is subtracted {cite:p}`butts2021` |

## Simulated data

A 30 × 30 {term}`raster` with {term}`queen <queen contiguity>` neighbours over
10 periods (9,000 observations). The 30% of cells that score highest on a spatially
smooth variable are treated from period 6 on. That variable also raises
$\alpha_i$, so treated cells differ in level but not in trend. True values:
$\tau = 1$, $\delta = 0.6$, $\beta = 0.5$.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.linalg import helmert

import figstyle
from torchspreg import (BSK_tests, PanelFE, PanelOperator, RasterWeights, lm_tests,
                        moran_res)

figstyle.use()

side, T, start = 30, 10, 5
tau, delta, beta = 1.0, 0.6, 0.5
w = RasterWeights(np.ones((side, side), dtype=bool), contiguity="queen")
N = w.n
post = np.arange(T) >= start

rng = np.random.default_rng(246)
smooth = torch.from_numpy(rng.normal(size=(N, 1)))
for _ in range(6):                               # average over neighbours, six times
    smooth = w @ smooth
score = smooth.numpy().ravel()
score = score / score.std() + 0.5 * rng.normal(size=N)
treated = score > np.quantile(score, 0.7)

alpha = score + rng.normal(size=N)               # unit effects
gamma = np.linspace(0, 1, T)[:, None]            # period effects
X = 0.5 * alpha + rng.normal(size=(T, N))
e = rng.normal(size=(T, N))


def exposure(treated):
    """Share of each unit's neighbours that are treated."""
    return (w @ torch.from_numpy(treated.astype(float))[:, None]).numpy().ravel()


def simulate(treated, e=e):
    """y and [D, X], stacked period by period."""
    D = np.outer(post, treated).astype(float)
    WD = np.outer(post, exposure(treated))
    y = alpha + gamma + tau * D + delta * WD + beta * X + e
    return y.reshape(-1, 1), np.column_stack([D.ravel(), X.ravel()])


y, x = simulate(treated)
h = exposure(treated)
print(f"mean exposure: treated {h[treated].mean():.3f}, untreated {h[~treated].mean():.3f}")
```

Treated cells cluster, so exposure is high inside the clusters and positive
for the untreated cells around them:

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
figstyle.raster(axes[0], w.unflatten(treated.astype(float)), label="", colorbar=False,
                title="Treated cells (dark)")
figstyle.raster(axes[1], w.unflatten(h), label="share of neighbours treated",
                title="Exposure after treatment starts");
```

## Fit

`slx_lags=1` adds spatial lags of the regressors, period by period
($I_T \otimes W$, never formed); `slx_vars` limits them to $D$.
`time_effects=True` adds the period effects.

```{code-cell} ipython3
names = dict(name_y="y", name_x=["D", "X"], name_ds="simulated", name_w="queen")


def fit(y, x, spillover=True):
    slx = dict(slx_lags=1, slx_vars=[True, False]) if spillover else {}
    return PanelFE(y, x, w, time_effects=True, **slx, **names)


did = fit(y, x)
print(did.summary)
```

`D` is $\hat\tau$ and `W_D` is $\hat\delta$. The standard errors use
`df_resid` $= NT - N - k$, with the $T - 1$ period dummies counted in $k$, as
a regression with explicit unit and period dummies does. The report's
"Degrees of Freedom" line is $NT - k$, as in spreg.

Next to the truth and the fit without $WD$:

```{code-cell} ipython3
naive = fit(y, x, spillover=False)


def estimates(m):
    return pd.DataFrame({"estimate": m.betas.ravel(), "s.e.": m.std_err}, index=m.name_x)


table = pd.concat({"with W D": estimates(did), "without W D": estimates(naive)}, axis=1)
table = figstyle.fixed(table.loc[["D", "W_D", "X"]], decimals=3).replace("NaN", "")
table.insert(0, ("", "truth"), [tau, delta, beta])
table
```

With $WD$, all three estimates are within one standard error of the truth.
Without it, $\hat\tau$ is more than six standard errors too high, and its standard
error is smaller: the wrong answer looks more precise. The
omitted-variable formula gives the gap exactly:

```{code-cell} ipython3
b = dict(zip(did.name_x, did.betas.ravel(), strict=True))
WD = did.x[:, [did.name_x.index("W_D")]]
pi = PanelFE(WD, x, w, time_effects=True).betas[0, 0]
print(f"pi = {pi:.4f}, difference in mean exposure = {h[treated].mean() - h[~treated].mean():.4f}")
print(f"tau + delta * pi = {b['D'] + b['W_D'] * pi:.6f}")
print(f"estimate without W D = {naive.betas[0, 0]:.6f}")
```

## Direct, spillover and total effects

Each effect is a combination $a\tau + c\delta$, so its standard error follows
from `vm`, the estimates' covariance matrix:

```{code-cell} ipython3
i, j = did.name_x.index("D"), did.name_x.index("W_D")
V = did.vm[np.ix_([i, j], [i, j])]
effects = {
    "direct effect, exposure fixed": (1, 0),
    "total effect on the treated": (1, h[treated].mean()),
    "spillover on the untreated": (0, h[~treated].mean()),
    "everyone treated, against no one": (1, 1),
}
rows = {}
for name, c in effects.items():
    c = np.array(c)
    rows[name] = {"estimate": c @ [b["D"], b["W_D"]], "s.e.": np.sqrt(c @ V @ c),
                  "truth": c @ [tau, delta]}
figstyle.fixed(pd.DataFrame(rows).T, decimals=3)
```

- Report $\hat\tau$ as the direct effect, not as the policy's total effect.
- The estimate without $WD$ is neither: here it lies above the direct effect
  and below the total effect on the treated.
- The last row holds because every row of $W$ sums to 1 (no {term}`isolates
  <isolate>`). It extrapolates to exposure 1 for every unit.

## The bias depends on where treatment is

Three assignments of treatment with the same true effects, each fitted to 100
fresh draws of the errors:

```{code-cell} ipython3
draws = 100
row, col = np.indices((side, side))
layouts = {
    "clustered": treated,
    "random": rng.permutation(treated),
    "spread apart": ((row % 2 == 0) & (col % 2 == 0)).ravel(),  # no two are neighbours
}
direct, rows = {}, {}
for name, d in layouts.items():
    t = np.empty((draws, 2))
    for r in range(draws):
        data = simulate(d, rng.normal(size=(T, N)))
        t[r] = [fit(*data, spillover=s).betas[0, 0] for s in (True, False)]
    direct[name] = t
    h1, h0 = exposure(d)[d].mean(), exposure(d)[~d].mean()
    rows[name] = {"exposure, treated": h1, "exposure, untreated": h0,
                  "expected bias": delta * (h1 - h0),
                  "mean bias with W D": t[:, 0].mean() - tau,
                  "mean bias without W D": t[:, 1].mean() - tau}
figstyle.fixed(pd.DataFrame(rows).T, decimals=3, max_decimals=3)
```

```{code-cell} ipython3
ax = figstyle.coefficients(
    {label: (np.array([t[:, k].mean() for t in direct.values()]),
             np.array([t[:, k].std() for t in direct.values()]))
     for k, label in enumerate(["with W D", "without W D"])},
    names=list(layouts), title="Estimated direct effect of treatment")
ax.set_xlabel(f"mean of {draws} draws ± 1.96 standard deviations")
ax.axvline(tau, color=figstyle.INK, linewidth=1.2, linestyle="--", zorder=0)
ax.annotate("truth", (tau, 0), xycoords=("data", "axes fraction"), xytext=(-4, 5),
            textcoords="offset points", ha="right", fontsize=9);
```

With $\delta > 0$, the direct effect is overstated when treated cells cluster
and understated when they are spread apart. Random assignment all but removes
this bias, but the regression without $WD$ still misses the spillover, and so
the total effect.

## Check the residuals for spatial correlation

Within residuals sum to zero for each unit, so they are correlated over time
even when the errors are not, and tests that treat them as $NT$ independent
values reject too often. $T - 1$ orthonormal contrasts over time (Helmert)
undo this: they remove $\alpha_i$ and keep independent errors independent. The
same regression then has $N(T-1)$ rows, and {func}`~torchspreg.moran_res`
({term}`Moran's I` with its exact mean and variance) and
{func}`~torchspreg.lm_tests` ({term}`LM tests <LM test>`) apply:

```{code-cell} ipython3
F = helmert(T)                                   # (T-1) x T, orthonormal rows
P = PanelOperator(w, T - 1)


def contrasts(a):
    return np.tensordot(F, a.reshape(T, N, -1), 1).reshape((T - 1) * N, -1)


def spatial_check(m):
    u, yc, xc = contrasts(m.u), contrasts(m.y), contrasts(m.x)
    moran, lm = moran_res(u, xc, P), lm_tests(u, yc, xc, P, tests=["lme", "lml"])
    return pd.DataFrame({"Moran's I (z)": (moran["zI"], moran["p_norm"]),
                         "LM error": lm["lme"], "LM lag": lm["lml"]},
                        index=["statistic", "p"]).T


z = moran_res(contrasts(e), np.ones((P.n, 1)), P)["zI"]
print(f"Moran's I of the simulated errors themselves: z = {z:.2f}")
figstyle.with_p(figstyle.fixed(spatial_check(did), "statistic", decimals=2))
```

The tests reject, yet the errors were drawn independently: this draw is a
false alarm, already present in the errors themselves. Fresh draws show how
the tests behave. The last row is the conditional spatial test of
{func}`~torchspreg.BSK_tests`:

```{code-cell} ipython3
reject = {"with W D": [], "without W D": []}
for _ in range(draws):
    data = simulate(treated, rng.normal(size=(T, N)))
    for label, s in zip(reject, (True, False), strict=True):
        m = fit(*data, spillover=s)
        bsk = BSK_tests(m, w, which="LMC_spatial")["p-value"][0]
        reject[label].append([*(spatial_check(m)["p"] < 0.05), bsk < 0.05])
tests = ["Moran's I", "LM error", "LM lag", "BSK conditional spatial"]
share = pd.DataFrame({k: np.mean(v, axis=0) for k, v in reject.items()}, index=tests)
figstyle.fixed(share, decimals=2).rename_axis("share of draws with p < 0.05")
```

- **With $WD$**, the tests on contrasts reject in close to 5% of draws, as they
  should (100 draws pin a share down to about ±4 points).
- **Without $WD$**, only the LM lag test notices, and not in every draw. A
  clean residual check is no evidence against spillovers; look at $\hat\delta$
  and its standard error instead.
- **`BSK_tests` does not test these residuals.** Given a `PanelFE` fit, it
  refits {term}`random effects` (pooled {term}`OLS` for its marginal tests),
  which assume that $\alpha_i$ is unrelated to treatment and does not cluster
  in space. Here $\alpha_i$ does both, and with $WD$ the test rejects in every
  draw although the errors are independent.

If the tests on contrasts reject in real data, there are three usual reasons:

| Reason | What to do |
|---|---|
| Exposure reaches further than $W$ | Compare several $W$. |
| Errors correlated across space | {class}`~torchspreg.ML_ErrorFE` takes the same arguments and adds a {term}`spatial error <spatial error model>` ({doc}`panels`). Its standard errors do not count the $N$ unit effects: multiply them by $\sqrt{T/(T-1)}$ (1.41 at $T = 2$, 1.05 at $T = 10$). |
| Errors correlated over time | These tests then reject too often even without spatial correlation, and `ML_ErrorFE` does not correct for it. |

## Limits

| Topic | Note |
|---|---|
| One treatment date | $\tau$ and $\delta$ are constant here. If effects change over time, $\hat\tau$ and $\hat\delta$ summarize the post-treatment periods. |
| Staggered adoption | If units start at different dates and effects vary, two-way fixed effects averages many comparisons, some possibly with negative weights, and the spillover bias has no clear sign. {cite:t}`butts2021` instead estimates $\alpha_i$ and $\gamma_t$ from untreated, unexposed observations only. `PanelFE` does not do this; it needs a balanced panel. |
| Choice of $W$ | $W$ decides who counts as exposed, and its scaling sets the unit of $\delta$ (binary $W$: per treated neighbour). Compare several. `slx_lags=2` adds $W^2 D$, which includes a unit's own treatment, so `D` alone is then no longer the whole own effect. |
| Different $\delta$ by treatment status | Pass $D \cdot WD$ as one more column of `x`, left out of `slx_vars`. |
| Standard errors | `PanelFE` assumes independent errors with equal variance; it has no clustered option. Errors positively correlated over time within units make its standard errors too small. |
