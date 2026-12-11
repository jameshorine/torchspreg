"""House style for the figures in the torchspreg docs (#190).

Docs only: notebooks import it, torchspreg never does. ``conf.py`` puts this
folder on the notebook kernels' ``PYTHONPATH``.

>>> import figstyle
>>> figstyle.use()
>>> ax = figstyle.choropleth(gdf, "HR90", label="homicides per 100,000")
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

#: text and chrome
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"

#: categorical slots in fixed order; maps use at most the first 3
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

#: one-hue sequential ramp, light to dark (blue steps 100..700)
BLUES = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]  # fmt: skip

#: blue <-> gray <-> red, the red arm matched to the blue arm's lightness
DIVERGING = [
    "#0e3d7e",
    "#257de0",
    "#9dc8f7",
    "#efefef",
    "#f8aea7",
    "#d74040",
    "#771318",
]

#: equal-area projection for the contiguous US
US_ALBERS = "EPSG:5070"


def number(v: float) -> str:
    """Format a table value: 4 significant digits, thousands separators.

    >>> [number(v) for v in (45.45909, 0.0051901, 1.0, 972931.0, 3.2e-11)]
    ['45.46', '0.00519', '1', '972,931', '3.2e-11']
    """
    if not np.isfinite(v) or v == 0:
        return f"{v:g}"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 1e-3:
        return f"{v:.4g}"
    return f"{v:.1e}"


def pvalue(p: float) -> str:
    """Format a p-value; below 1e-16 (floating-point zero) as ``< 1e-16``.

    >>> [pvalue(p) for p in (0.0, 3.1e-11, 0.07974, float("nan"))]
    ['< 1e-16', '3.1e-11', '0.07974', 'NaN']
    """
    if not np.isfinite(p):
        return "NaN"  # as pandas shows missing values
    return "< 1e-16" if p < 1e-16 else number(p)


def with_p(df, *cols: str):
    """Copy of ``df`` with p-value columns (default ``"p"``) shown by `pvalue`."""
    out = df.copy()
    for c in cols or ("p",):
        out[c] = df[c].map(pvalue)
    return out


def fixed(df, *cols: str, decimals: int = 4, max_decimals: int = 7):
    """Copy of ``df`` with estimate columns in fixed notation, one decimal count each.

    Each column gets ``decimals`` places, or more (up to ``max_decimals``) so
    that its smallest nonzero value keeps 2 significant digits. Default: every
    float column. Column labels may be any hashable (tuples, integers).

    >>> import pandas as pd
    >>> fixed(pd.DataFrame({"b": [-2.0e-04, 0.2101], "se": [8.9e-04, 0.003084]}))
              b       se
    0  -0.00020  0.00089
    1   0.21010  0.00308
    """
    out = df.copy()
    for c in cols or df.select_dtypes("float").columns:
        v = np.asarray(df[c], dtype=float)
        nz = np.abs(v[np.isfinite(v) & (v != 0)])
        need = 1 - int(np.floor(np.log10(nz.min()))) if nz.size else 0
        d = min(max(decimals, need), max_decimals)
        out[c] = [f"{x:,.{d}f}" if np.isfinite(x) else "NaN" for x in v]
    return out


def counts(df):
    """Copy of ``df`` with integer columns shown with thousands separators."""
    out = df.copy()
    for c in df.select_dtypes("integer").columns:
        out[c] = df[c].map("{:,}".format)
    return out


def use() -> None:
    """Apply the house style: figures at 2x, table numbers via `number`."""
    import pandas as pd

    pd.set_option("display.float_format", number)
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
            "image.cmap": "torchspreg_blues",
        }
    )
    try:  # inside a notebook kernel only
        from matplotlib_inline.backend_inline import set_matplotlib_formats

        set_matplotlib_formats("retina")
    except ImportError:
        pass


def _cmap(name: str, colors: list[str]) -> mpl.colors.Colormap:
    cmap = mpl.colors.LinearSegmentedColormap.from_list(name, colors)
    if name not in mpl.colormaps:
        mpl.colormaps.register(cmap)
    return cmap


blues_cmap = _cmap("torchspreg_blues", BLUES)
diverging_cmap = _cmap("torchspreg_diverging", DIVERGING)


def _pick(colors: list[str], k: int) -> list[str]:
    """``k`` evenly spaced colors from ``colors``, ends included."""
    return [colors[i] for i in np.linspace(0, len(colors) - 1, k).round().astype(int)]


def _map_axes(ax, figsize):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    ax.set_aspect("equal")
    return ax


def _legend(ax, colors, labels, title):
    handles = [Patch(facecolor=c, edgecolor="none") for c in colors]
    ax.legend(
        handles,
        labels,
        title=title,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        alignment="left",
        handlelength=1.2,
        handleheight=1.2,
        labelcolor=INK,
    )


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.1f}"


def choropleth(
    gdf,
    column,
    *,
    label: str,
    k: int = 5,
    scheme: str = "Quantiles",
    fmt=None,
    title: str | None = None,
    crs: str | None = US_ALBERS,
    basemap=None,
    markersize: float = 2,
    ax=None,
    figsize=(10, 4.8),
):
    """Map ``column`` in ``k`` classes on the blue ramp.

    Polygons are filled; points are drawn as dots of ``markersize``.
    ``scheme`` is a mapclassify classifier name (``Quantiles``,
    ``NaturalBreaks``, ``EqualInterval``...). The legend lists each class's
    range, formatted by ``fmt`` (a function of one number). ``basemap`` is
    an optional GeoDataFrame drawn in gray underneath. ``crs=None`` keeps the
    data's projection.
    """
    import mapclassify

    if crs is not None:
        gdf = gdf.to_crs(crs)
    values = np.asarray(
        gdf[column] if isinstance(column, str) else column, float
    ).ravel()
    bins = getattr(mapclassify, scheme)(values, k=k)
    colors = _pick(BLUES, k)
    ax = _map_axes(ax, figsize)
    if basemap is not None:
        basemap = basemap.to_crs(gdf.crs)
        basemap.plot(color=GRID, edgecolor=SURFACE, linewidth=0.4, ax=ax)
    points = gdf.geom_type.isin(["Point", "MultiPoint"]).all()
    order = np.argsort(bins.yb, kind="stable") if points else slice(None)
    gdf.iloc[order].plot(
        color=np.array(colors)[bins.yb][order],
        edgecolor="none" if points else SURFACE,
        linewidth=0 if points else 0.15,
        markersize=markersize,
        ax=ax,
    )
    fmt = fmt or _fmt
    lo = [float(values.min())] + list(bins.bins[:-1])
    labels = [f"{fmt(a)} to {fmt(b)}" for a, b in zip(lo, bins.bins, strict=True)]
    _legend(ax, colors, labels, label)
    if title:
        ax.set_title(title)
    return ax


def diverging_map(
    gdf,
    values,
    *,
    label: str,
    title: str | None = None,
    crs: str | None = US_ALBERS,
    ax=None,
    figsize=(10, 4.8),
):
    """Map signed ``values`` (residuals, differences) around zero.

    Seven classes symmetric about zero, cut at 0.5, 1.5 and 2.5 standard
    deviations: blue below, gray near zero, red above.
    """
    if crs is not None:
        gdf = gdf.to_crs(crs)
    v = np.asarray(gdf[values] if isinstance(values, str) else values, float).ravel()
    s = v.std()
    cuts = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]) * s
    idx = np.searchsorted(cuts, v)
    ax = _map_axes(ax, figsize)
    gdf.plot(color=np.array(DIVERGING)[idx], edgecolor=SURFACE, linewidth=0.15, ax=ax)
    sd = ["below −2.5", "−2.5 to −1.5", "−1.5 to −0.5", "−0.5 to 0.5",
          "0.5 to 1.5", "1.5 to 2.5", "above 2.5"]  # fmt: skip
    _legend(ax, DIVERGING, [f"{t} s.d." for t in sd], label)
    if title:
        ax.set_title(title)
    return ax


def category_map(
    gdf,
    column,
    *,
    names: dict,
    label: str,
    title: str | None = None,
    other: str = "Other",
    crs: str | None = US_ALBERS,
    ax=None,
    figsize=(10, 4.8),
):
    """Map up to 3 named categories; anything else is gray ``other``.

    ``names`` maps each code to show (at most 3) to its label, e.g.
    ``{0: "South", 1: "Rest of US"}``. More than 3 categories cannot be told
    apart on a map by every reader: facet or merge them instead.
    """
    if len(names) > 3:
        raise ValueError("at most 3 named categories per map; facet or merge")
    if crs is not None:
        gdf = gdf.to_crs(crs)
    codes = gdf[column] if isinstance(column, str) else np.asarray(column)
    lut = dict(zip(names, CATEGORICAL, strict=False))
    colors = [lut.get(c, GRID) for c in np.asarray(codes)]
    ax = _map_axes(ax, figsize)
    gdf.plot(color=colors, edgecolor=SURFACE, linewidth=0.15, ax=ax)
    handles, labels = list(lut.values()), list(names.values())
    if GRID in colors:
        handles.append(GRID)
        labels.append(other)
    _legend(ax, handles, labels, label)
    if title:
        ax.set_title(title)
    return ax


def coefficients(
    estimates: dict,
    *,
    names: list[str],
    title: str | None = None,
    ax=None,
    level: float = 0.95,
):
    """Dot-and-interval plot of coefficients from one or more models.

    ``estimates`` maps a model label to ``(betas, std_errs)``, both aligned
    with ``names``. At most 3 models (one categorical hue each).
    """
    from scipy.stats import norm

    if len(estimates) > 3:
        raise ValueError("at most 3 models per plot; facet the rest")
    z = norm.ppf(0.5 + level / 2)
    m = len(estimates)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.22 * len(names) * (m + 1) + 1.2))
    offsets = (np.arange(m) - (m - 1) / 2) * 0.24
    y = np.arange(len(names))[::-1]
    for i, (lab, (b, se)) in enumerate(estimates.items()):
        b, se = np.ravel(b), np.ravel(se)
        c = CATEGORICAL[i]
        yy = y + offsets[::-1][i]
        ax.hlines(yy, b - z * se, b + z * se, color=c, linewidth=2)
        ax.plot(b, yy, "o", color=c, markeredgecolor=SURFACE,
                markeredgewidth=1.2, markersize=7, label=lab)  # fmt: skip
    ax.axvline(0, color=BASELINE, linewidth=1, zorder=0)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"estimate with {level:.0%} interval")
    if m > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=m,
                  labelcolor=INK, handletextpad=0.3)  # fmt: skip
    if title:
        ax.set_title(title, pad=24 if m > 1 else 6)
    return ax


def raster(
    ax, grid, *, label: str, title: str | None = None, signed=False, colorbar=True, **kw
):
    """Show a 2-D array as an image; NaN cells (nodata) stay blank.

    A magnitude uses the blue scale; ``signed=True`` uses the diverging
    scale centred on zero. Extra keywords go to ``imshow`` (e.g. ``vmax``).
    ``colorbar=False`` skips the bar, e.g. for panels that share one
    (see :func:`colorbar_for`).
    """
    cmap = (diverging_cmap if signed else blues_cmap).with_extremes(bad=SURFACE)
    if signed and "vmin" not in kw and "vmax" not in kw:
        m = np.nanmax(np.abs(grid))
        kw.update(vmin=-m, vmax=m)
    im = ax.imshow(grid, cmap=cmap, interpolation="nearest", **kw)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    if colorbar:
        colorbar_for(im, ax, label=label)
    return im


def colorbar_for(im, ax, *, label: str):
    """A slim colour bar for ``im``; ``ax`` may be a list of axes sharing it."""
    bar = plt.gcf().colorbar(im, ax=ax, shrink=0.7, aspect=25, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, color=INK_2)
    return bar


def facet_categories(
    gdf,
    codes,
    *,
    titles: dict,
    title: str | None = None,
    ncols: int = 3,
    crs: str | None = US_ALBERS,
    width: float = 12,
):
    """One small map per category, that category in blue and the rest gray.

    For more categories than a single map can show (more than 3).
    ``titles`` maps each code to its panel title, in panel order.
    """
    if crs is not None:
        gdf = gdf.to_crs(crs)
    codes = np.asarray(codes)
    nrows = -(-len(titles) // ncols)
    x0, y0, x1, y1 = gdf.total_bounds
    h = width / ncols * (y1 - y0) / (x1 - x0) + 0.35
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (code, name) in zip(axes, titles.items(), strict=False):
        colors = np.where(codes == code, CATEGORICAL[0], GRID)
        gdf.plot(color=colors, edgecolor=SURFACE, linewidth=0.1, ax=ax)
        _map_axes(ax, None)
        ax.set_title(name, fontsize=10, fontweight="normal")
    for ax in axes[len(titles) :]:
        ax.set_axis_off()
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    return fig
