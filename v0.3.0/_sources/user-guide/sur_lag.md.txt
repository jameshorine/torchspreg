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
  order: 100
  summary: Spatial lag SUR by IV
---

# Spatial lag SUR

{class}`~torchspreg.SURlagIV` adds a {term}`spatial lag <spatial lag model>` to each equation of a
{doc}`SUR <sur>` system,

$$
y_g = X_g \beta_g + \rho_g W y_g + \varepsilon_g ,
$$

and fits it by 3SLS with $W X_g, \dots, W^l X_g$ as {term}`instruments <instrument>` for $W y_g$
{cite:p}`kelejian2004`, as `spreg.SURlagIV`. Each lag order is one product of
the weights with the columns of all equations; nothing $n \times n$ is formed.

| Option | Effect |
|---|---|
| `bigyend`, `bigq` | other {term}`endogenous` variables and their instruments (lagged too unless `lag_q=False`) |
| `w_lags` | highest order $l$ of the $W^l X$ instruments |
| `spat_diag` | `joinrho`: Wald test that every $\rho_g$ is zero |
| `regimes` | coefficients by {term}`regime <regimes>`; $\rho_g$ too with `regime_lag_sep=True` |

```{code-cell} ipython3
:tags: [remove-cell]
# Hidden setup: the contiguity graph has islands; each fit warns about them.
import warnings

warnings.filterwarnings("ignore")
```

```{code-cell} ipython3

import geopandas as gpd
import libpysal
from libpysal.graph import Graph

import figstyle
import torchspreg

figstyle.use()

libpysal.examples.load_example("NCOVR")
gdf = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
w = Graph.build_contiguity(gdf, rook=False).transform("r")
```

## Homicide rates, 1980 and 1990

Resource deprivation (`RD`) is endogenous, instrumented by the share of
families below the poverty line (`FP`):

```{code-cell} ipython3
reg = torchspreg.SURlagIV(
    ["HR80", "HR90"], [["PS80", "UE80"], ["PS90", "UE90"]],
    [["RD80"], ["RD90"]], [["FP79"], ["FP89"]],
    w=w, df=gdf, spat_diag=True, name_ds="NCOVR", name_w="queen",
)
print(reg.summary)
```

Each year has its own $\rho_g$. Look at where each interval sits against
zero: neighbours' homicide rates add nothing in 1980 once `RD` is in the
model, but do in 1990:

```{code-cell} ipython3
rho = [reg.b3SLS[g][-1, 0] for g in range(2)]  # W_HR is the last coefficient
se = [reg.tsls_inf[g][-1, 0] for g in range(2)]
ax = figstyle.coefficients({"rho": (rho, se)}, names=["1980", "1990"],
                           title=r"Spatial lag $\rho_g$ by year")
ax.set_ylim(-0.6, 1.6);
```

## Differences from spreg

torchspreg corrects these by default; `spreg_compat=True` reproduces spreg.

| spreg | torchspreg |
|---|---|
| replaces the names of `bigyend` and `bigq` with `end_i_r`, `inst_i_r` | keeps them |
| `joinrho` with `regime_lag_sep` tests only the last regime's $\rho_g$ | tests all of them |
| {term}`Chow tests <Chow test>` within an equation pair the wrong coefficients when $\rho_g$ or endogenous variables vary by regime | each variable against its own copy |

spreg also fails with regimes and `bigyend` together, and in the report with
regimes and a common $\rho_g$; both run here.
