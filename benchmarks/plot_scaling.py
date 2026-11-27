"""Log-log figures of a scaling sweep (benchmarks/scaling.py).

From a scaling JSON, writes three SVG figures, one panel per model:
    time-vs-n:   median time (setup + fit) with its IQR band, against n (k = 2)
    memory-vs-n: peak memory of the fit process, against n; a dashed line
                 marks the dense n x n matrix spreg's standard errors would
                 need where spreg was skipped (8 n^2 bytes)
    time-vs-k:   median time with its IQR band, against k at the k sweep's n

Each line is one method and device; the colors follow the method and device,
not their order. Files are named <figure>[-<stem suffix>].svg (--format) after the JSON,
e.g. results/scaling-apple-m2.json gives time-vs-n-apple-m2.svg.

Usage
-----
python benchmarks/plot_scaling.py benchmarks/results/scaling-apple-m2.json
python benchmarks/plot_scaling.py results.json --out-dir figures/
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parent / "results" / "figures"

# fixed color per series (categorical slots, in order), never by rank
SERIES = {
    "lu cpu": "#257de0",
    "cheb cpu": "#f47230",
    "cheb mps": "#00b894",
    "cheb cuda": "#6a4ce2",
    "spreg LU": "#ec4647",
}
EXTRA = ["#ee7fac", "#008a17", "#f2a600"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",  # text stays text in the SVG
    }
)


def color(label: str, seen: dict) -> str:
    if label in SERIES:
        return SERIES[label]
    if label not in seen:
        seen[label] = EXTRA[len(seen) % len(EXTRA)]
    return seen[label]


def ok(r: dict) -> bool:
    return "skipped" not in r and r.get("stats") is not None


def series(results, x: str) -> dict:
    """{label: sorted [(x, record)]} of the measured records."""
    out: dict = {}
    for r in results:
        if ok(r):
            out.setdefault(r["label"], []).append((r[x], r))
    return {lab: sorted(v, key=lambda p: p[0]) for lab, v in out.items()}


def panels(models):
    fig, axes = plt.subplots(
        1, len(models), figsize=(4.2 * len(models), 3.6), squeeze=False
    )
    return fig, dict(zip(models, axes[0], strict=True))


SUPERSCRIPT = str.maketrans(
    "-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
)


def tick(x: float, _pos=None) -> str:
    """Plain tick labels: 10 to a power as 10\u00b3, other values as %g."""
    if x <= 0:
        return ""
    e = math.log10(x)
    if abs(e - round(e)) < 1e-9 and abs(e) >= 3:
        return "10" + str(round(e)).translate(SUPERSCRIPT)
    return f"{x:g}"


def minor_tick(x: float, _pos=None) -> str:
    """Label the minor ticks at 2, 3, 5 and 7 times a power of 10."""
    if x <= 0:
        return ""
    mantissa = round(x / 10 ** math.floor(math.log10(x)), 6)
    return tick(x) if mantissa in (2, 3, 5, 7) else ""


def style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=TEXT)
    for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        axis.set_major_formatter(FuncFormatter(tick))
        # under two powers of 10 in view: label the minor ticks too
        decades = math.floor(math.log10(lim[1])) - math.ceil(math.log10(lim[0])) + 1
        axis.set_minor_formatter(
            FuncFormatter(minor_tick) if decades < 2 else NullFormatter()
        )
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def time_lines(ax, by_label: dict, seen: dict) -> None:
    for label, pts in by_label.items():
        xs = [p[0] for p in pts]
        st = [p[1]["stats"] for p in pts]
        c = color(label, seen)
        ax.fill_between(
            xs, [s["q25"] for s in st], [s["q75"] for s in st], color=c, alpha=0.2, lw=0
        )
        ax.plot(xs, [s["median"] for s in st], "-o", color=c, lw=2, ms=4, label=label)


def legend(fig, axes) -> None:
    handles, labels = {}, []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in handles:
                handles[lab] = h
                labels.append(lab)
    fig.legend(
        [handles[lab] for lab in labels],
        labels,
        loc="lower center",
        ncol=min(len(labels), 6),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))


def subtitle(data: dict) -> str:
    env, s = data["environment"], data["settings"]
    return (
        f"{env.get('cpu')}, {s['threads']['threads']} threads; median and IQR of "
        f"{s['repeat']} fits ({s['repeat_spreg']} for spreg) after {s['warmup']} "
        "warm-up"
    )


def plot_time_vs_n(data, models, seen):
    base_k = data["design"]["n_sweep"]["k"]
    fig, axes = panels(models)
    for model, ax in axes.items():
        rs = [
            r
            for r in data["results"]
            if r["model"] == model and r["k"] == base_k and "n" in r["sweeps"]
        ]
        time_lines(ax, series(rs, "n"), seen)
        style(ax, "n (raster cells)", "time, setup + fit (s)", f"{model}, k = {base_k}")
    fig.suptitle(subtitle(data), fontsize=8, color=MUTED, x=0.01, ha="left")
    legend(fig, axes.values())
    return fig


def plot_memory_vs_n(data, models, seen):
    base_k = data["design"]["n_sweep"]["k"]
    fig, axes = panels(models)
    for model, ax in axes.items():
        rs = [
            r
            for r in data["results"]
            if r["model"] == model and r["k"] == base_k and "n" in r["sweeps"]
        ]
        for label, pts in series(rs, "n").items():
            pts = [(n, r) for n, r in pts if r.get("peak_memory_gib") is not None]
            if pts:
                mem = [
                    r["peak_memory_gib"] + (r.get("cuda_peak_gib") or 0) for _, r in pts
                ]
                ax.plot(
                    [n for n, _ in pts],
                    mem,
                    "-o",
                    color=color(label, seen),
                    lw=2,
                    ms=4,
                    label=label,
                )
        dense = sorted(
            (r["n"], r["dense_variance_gib"]) for r in rs if "dense_variance_gib" in r
        )
        if dense:
            ax.plot(
                [n for n, _ in dense],
                [g for _, g in dense],
                "--o",
                mfc="none",
                color=SERIES["spreg LU"],
                lw=1.5,
                label="spreg LU, skipped: dense n x n (8 n^2 bytes)",
            )
        style(ax, "n (raster cells)", "peak memory (GiB)", f"{model}, k = {base_k}")
    fig.suptitle(
        f"{data['environment'].get('cpu')}; peak memory of each fit process, "
        "data included",
        fontsize=8,
        color=MUTED,
        x=0.01,
        ha="left",
    )
    legend(fig, axes.values())
    return fig


def plot_time_vs_k(data, models, seen):
    side = data["design"]["k_sweep"]["side"]
    fig, axes = panels(models)
    for model, ax in axes.items():
        rs = [
            r
            for r in data["results"]
            if r["model"] == model and r["side"] == side and "k" in r["sweeps"]
        ]
        time_lines(ax, series(rs, "k"), seen)
        style(
            ax,
            "k (regressors besides the constant)",
            "time, setup + fit (s)",
            f"{model}, n = {side * side:,}",
        )
        ks = sorted({r["k"] for r in rs})
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.xaxis.set_minor_locator(NullLocator())
    fig.suptitle(subtitle(data), fontsize=8, color=MUTED, x=0.01, ha="left")
    legend(fig, axes.values())
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("json", help="scaling JSON written by benchmarks/scaling.py")
    ap.add_argument(
        "--out-dir", default=str(FIGURES_DIR), help="where to write the figures"
    )
    ap.add_argument(
        "--format", default="svg", choices=["svg", "png", "pdf"], help="(default svg)"
    )
    args = ap.parse_args()

    src = Path(args.json)
    data = json.loads(src.read_text())
    if not data.get("complete", True):
        print(f"note: {src.name} is from an incomplete sweep")
    models = data["settings"]["models"]
    suffix = src.stem.removeprefix("scaling")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen: dict = {}
    for name, make in (
        ("time-vs-n", plot_time_vs_n),
        ("memory-vs-n", plot_memory_vs_n),
        ("time-vs-k", plot_time_vs_k),
    ):
        fig = make(data, models, seen)
        path = out / f"{name}{suffix}.{args.format}"
        meta = {} if args.format == "png" else {"metadata": {"Date": None}}
        fig.savefig(path, bbox_inches="tight", dpi=150, **meta)  # reproducible
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
