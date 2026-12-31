"""Raster tutorial benchmark: ML lag and error on a masked raster, by size and device.

The timing table of docs/source/user-guide/tutorial-raster.md. The raster,
its nodata mask and the data are the page's, at each size:

* Grid: side x side cells on the unit square. ``SIDES`` picks the side so that
  about 10^3, 10^4, ... valid cells remain.
* Mask (``layers``): land inside a wavy coastline, plus 60 islets (seed 0);
  minus a lake and 2% scattered nodata gaps (seed 1). Cells left without a
  rook neighbour are dropped (``study_mask``).
* Weights: row-standardized rook contiguity (``RasterWeights``), no matrix.
* Data (``simulate``, numpy.random.default_rng(0), torchspreg.dgp):
  x1 = standardized SAR field (I - 0.9 W)^{-1} z, x2 ~ N(0, 1), e ~ N(0, 1),
  beta = (1, 2, -1);
  lag:   y = (I - 0.7 W)^{-1} (X beta + e)
  error: y = X beta + (I - 0.7 W)^{-1} e

Combinations of method and device, each while its limit allows (``limits``):
the exact "full" and "ord" (n <= 5,000) and "lu" (CPU); the matrix-free
"cheb" on every device and "mc" on the CPU;
spreg.ML_Lag / ML_Error (method="LU") at small n.

Measurement (see _common.py and #2): each configuration runs in a fresh
process, which times one cold fit, discards --warmup fits and times --repeat
fits (--repeat-spreg for spreg). The device is synchronized before every
timer start and stop. Timed: building the weights operator and the estimator,
then the fit; the data are simulated untimed. The JSON records hardware,
package versions, git commit, dtype, threads and each process's peak memory.

Checks: "full", "ord" and spreg must equal "lu" (spatial parameter within
1e-6, betas and log-likelihood within 1e-6 relative); "cheb"/"mc" must agree
with "lu" within 0.25 of its standard errors. Every fit also records its
distance from the true parameters in its own standard errors. A failed check
makes the script exit non-zero after writing the JSON.

Rasters: cells left at each preparation step, nonzero weights, isolated cells
and components (rook and queen) are recorded for every size in ``SIDES``,
fitted or not; they are counted on the grid and checked against
RasterWeights at the fitted sizes.

Configurations
--------------
small  n ~ 10^3, 10^4, 10^5; warm-up 1, 5 timed fits (3 for spreg); a few
       minutes on a laptop. Recorded in the tutorial.
full   n ~ 10^3 ... 10^7; warm-up 2, 30 timed fits (15 for spreg), the #2
       protocol. For the benchmark machine: 10^7 cells need tens of GiB.

Results: benchmarks/results/tutorial-raster-<config>[-<t>thread]-<machine>.json

Usage
-----
python benchmarks/tutorial_raster.py --config small --devices cpu mps
python benchmarks/tutorial_raster.py --config full --devices cpu cuda
python benchmarks/tutorial_raster.py --config full --devices cpu --threads 1
"""

from __future__ import annotations

import argparse
import io
import os
import warnings
from contextlib import redirect_stdout

import numpy as np
from _common import (
    EQUIVALENCE_RULES,
    OPTIMIZER,
    check_equivalence,
    command_line,
    cuda_peak_gib,
    device_type,
    environment,
    equivalence_failures,
    exit_on_failures,
    fmt_check,
    fmt_memory,
    fmt_time,
    machine_slug,
    pin_threads,
    run_isolated,
    set_torch_threads,
    threads_suffix,
    time_fit,
    timing_record,
    write_json,
)

# torch and torchspreg are imported inside the functions: every fit process
# re-imports this module, and the spreg fits should not load them

BETA = (1.0, 2.0, -1.0)
RHO = 0.7  # rho (lag) and lambda (error)
X1_LAM = 0.9  # spatial smoothness of x1
SEED = 0
# side for about 10^3, ..., 10^7 valid cells (54% of the grid)
SIDES = {3: 43, 4: 135, 5: 427, 6: 1350, 7: 4270}
CONFIGS = {
    "small": {"sizes": (3, 4, 5), "warmup": 1, "repeat": 5, "repeat_spreg": 3},
    "full": {"sizes": (3, 4, 5, 6, 7), "warmup": 2, "repeat": 30, "repeat_spreg": 15},
}
# largest n for each method: dense n x n work, sparse LU fill-in, spreg's
# dense inverse for the standard errors
LIMITS = {"full": 5_000, "ord": 5_000, "lu": 2 * 10**5, "spreg": 2 * 10**4}
SPREG_SMALL_MAX = 2_000  # spreg in the small configuration (seconds, not minutes)


# ---------------------------------------------------------------------------
# the raster and the data (same code as the tutorial page)
# ---------------------------------------------------------------------------
def layers(side, seed=SEED):
    """Land, islets, lake and gap masks on a side x side grid of the unit square."""
    c = (np.arange(side) + 0.5) / side
    yy, xx = np.meshgrid(c, c, indexing="ij")
    r, th = np.hypot(xx - 0.5, yy - 0.5), np.arctan2(yy - 0.5, xx - 0.5)
    land = r < 0.42 + 0.04 * np.sin(3 * th) + 0.03 * np.cos(7 * th)
    rng = np.random.default_rng(seed)
    centres, radii = rng.random((60, 2)), rng.uniform(0.002, 0.012, 60)
    islets = np.zeros_like(land)
    for (cx, cy), rad in zip(centres, radii, strict=True):
        islets |= np.hypot(xx - cx, yy - cy) < rad
    lake = np.hypot(xx - 0.62, yy - 0.40) < 0.08
    gaps = np.random.default_rng(seed + 1).random((side, side)) < 0.02
    return {"land": land, "islets": islets & ~land, "lake": lake, "gaps": gaps}


def study_mask(side):
    """Valid cells, and the cells left at each preparation step.

    The page drops isolated cells with RasterWeights; the grid count here
    gives the same cells (the page checks the recorded steps) and also runs
    at 10^7 cells in seconds.
    """
    lay = layers(side)
    steps = {"grid": side * side}
    mask = lay["land"] | lay["islets"]
    steps["land and islets"] = int(mask.sum())
    mask &= ~lay["lake"]
    steps["minus lake"] = int(mask.sum())
    mask &= ~lay["gaps"]
    steps["minus gaps"] = int(mask.sum())
    keep = np.zeros_like(mask)
    keep[mask] = neighbour_counts(mask, "rook") > 0
    mask &= keep
    steps["minus isolated cells"] = int(mask.sum())
    return mask, steps


def simulate(mask, model, seed=SEED):
    """X = [1, x1, x2] and y of the lag or error model on the masked raster."""
    import torch

    from torchspreg import RasterWeights, dgp

    op = RasterWeights(mask, "rook")
    rng = np.random.default_rng(seed)
    z = dgp.make_x(rng, op.n, mu=(0, 0), varu=(1, 1), method="normal")
    x1 = dgp.dgp_errproc(z[:, :1], op, lam=X1_LAM, imethod="auto")
    x = torch.cat([(x1 - x1.mean()) / x1.std(), z[:, 1:]], dim=1)
    u = dgp.make_error(rng, op.n)
    xb = dgp.make_xb(x, BETA)
    if model == "lag":
        y = dgp.dgp_lag(u, xb, op, rho=RHO, imethod="auto")
    else:
        y = dgp.dgp_sperror(u, xb, op, lam=RHO, imethod="auto")
    X = np.column_stack([np.ones(op.n), x.numpy()])
    return y.numpy(), X


STENCILS = {
    "rook": ((-1, 0), (1, 0), (0, -1), (0, 1)),
    "queen": tuple((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)),
}


def neighbour_counts(mask, contiguity):
    """Valid neighbours of each valid cell, by shifting the mask (no matrix)."""
    m = np.pad(mask, 1)
    side_y, side_x = mask.shape
    card = np.zeros(mask.shape, dtype=np.int64)
    for i, j in STENCILS[contiguity]:
        card += m[1 + i : 1 + i + side_y, 1 + j : 1 + j + side_x]
    return card[mask]


def weights_summary(mask):
    """Nonzero weights, isolated cells and components of rook and queen weights.

    Counted on the grid (numpy shifts, scipy.ndimage.label), so it costs
    seconds even at 10^7 cells; ``check_summary`` compares it with
    RasterWeights at the sizes that are fitted.
    """
    from scipy import ndimage

    out = {}
    for cont in ("rook", "queen"):
        card = neighbour_counts(mask, cont)
        structure = ndimage.generate_binary_structure(2, 1 if cont == "rook" else 2)
        out[cont] = {
            "nonzero": int(card.sum()),
            "isolates": int((card == 0).sum()),
            "components": int(ndimage.label(mask, structure)[1]),
        }
    return out


def check_summary(mask, summary):
    """The grid counts of ``weights_summary`` equal RasterWeights' own."""
    from torchspreg import RasterWeights

    for cont in ("rook", "queen"):
        op = RasterWeights(mask, cont)
        ours = {
            "nonzero": int(op.to_scipy().nnz),
            "isolates": int(op.n_isolates),
            "components": int(op.n_unit + op.n_isolates),
        }
        if ours != summary[cont]:
            raise AssertionError(f"{cont}: grid counts {summary[cont]} != {ours}")


# ---------------------------------------------------------------------------
# fits (each in its own process)
# ---------------------------------------------------------------------------
def _record(fit, se, spatial):
    return {
        "spatial": float(spatial),
        "se_spatial": float(se[-1]),
        "betas": np.asarray(fit.betas).ravel()[:-1],
        "std_err": se[:-1],
        "logll": float(fit.logll),
    }


def fit_torchspreg(model, method, device, mask, y, X, warmup, repeat):
    import torch

    from torchspreg import PrecisionWarning, RasterWeights, SpatialError, SpatialLag

    threads = set_torch_threads()
    cls = SpatialLag if model == "lag" else SpatialError
    dtype = torch.float32 if device_type(device) == "mps" else torch.float64

    def setup():
        op = RasterWeights(mask, "rook", device=device, dtype=dtype)
        return cls(op, method=method)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PrecisionWarning)
        t = time_fit(setup, lambda est: est.fit(y, X), device, warmup, repeat)
    fit = t["result"]
    return {
        "dtype": str(dtype).removeprefix("torch."),
        **threads,
        **timing_record(t),
        **_record(fit, np.asarray(fit.std_err), fit.spatial),
        "logdet_error_bound": fit.logdet_error_bound,
        "cuda_peak_gib": cuda_peak_gib(device),
    }


def fit_spreg(model, mask, y, X, warmup, repeat):
    import spreg
    from libpysal.graph import Graph

    from torchspreg import RasterWeights

    w = Graph.from_sparse(RasterWeights(mask, "rook").to_scipy()).to_W()  # untimed
    cls = spreg.ML_Lag if model == "lag" else spreg.ML_Error

    def fit(_):
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            return cls(y, X[:, 1:], w, method="LU")

    t = time_fit(None, fit, "cpu", warmup, repeat)
    m = t["result"]
    sp = np.squeeze(m.rho if model == "lag" else m.lam)
    return {
        "dtype": "float64",
        **timing_record(t),
        **_record(m, np.asarray(m.std_err), sp),
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def combinations(n, devices, config):
    """(label, method, device) to run at n, and the skipped ones with why."""
    run, skipped = [], []
    for method in ("full", "ord", "lu"):
        if n <= LIMITS[method]:
            run.append((f"{method} cpu", method, "cpu"))
        else:
            skipped.append((f"{method} cpu", f"n > {LIMITS[method]:,}"))
    run += [(f"cheb {d}", "cheb", d) for d in devices]
    run.append(("mc cpu", "mc", "cpu"))
    spreg_max = SPREG_SMALL_MAX if config == "small" else LIMITS["spreg"]
    if n <= spreg_max:
        run.append(("spreg LU", "spreg LU", "cpu"))
    else:
        why = (
            "small configuration: run time"
            if spreg_max == SPREG_SMALL_MAX
            else "dense n x n inverse"
        )
        skipped.append(("spreg LU", f"n > {spreg_max:,} ({why})"))
    return run, skipped


def _check(r, ref):
    if ref is None or r is ref or "skipped" in r or "skipped" in ref:
        return None
    kind = "approximate" if r["method"] in ("cheb", "mc") else "exact"
    return check_equivalence(r, ref, kind)


def _report(r):
    if "skipped" in r:
        print(f"  {r['label']:10s} skipped: {r['skipped']}")
        return
    tag = "  ref " if r["label"] == "lu cpu" else fmt_check(r)
    print(
        f"  {r['label']:10s} {r['dtype']:8s} {r['cold_s']:8.3f}s "
        f"{fmt_time(r['stats'])}  {r['spatial']:8.5f} {r['se_spatial']:8.5f} "
        f"{r['d_truth_max_se']:6.2f}  {tag} {fmt_memory(r)}"
    )


def _loadavg():
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--config", choices=sorted(CONFIGS), default="small")
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument(
        "--models", nargs="+", default=["lag", "error"], choices=["lag", "error"]
    )
    ap.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=None,
        help="powers of ten to run (default: the configuration's)",
    )
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--repeat-spreg", type=int, default=None)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--output", default=None, help="JSON path")
    args = ap.parse_args()
    cfg = dict(CONFIGS[args.config])
    for key in ("warmup", "repeat", "repeat_spreg"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    sizes = tuple(args.sizes or cfg["sizes"])
    threads = pin_threads(args.threads)  # before any fit process starts
    load_start = _loadavg()

    # cells and weights at every size, fitted or not (grid counts, seconds)
    rasters, masks = [], {}
    for k, side in SIDES.items():
        mask, steps = study_mask(side)
        summary = weights_summary(mask)
        if k in sizes:
            check_summary(mask, summary)
            masks[k] = mask
        rasters.append(
            {"size": k, "side": side, "n": int(mask.sum()), "fitted": k in sizes,
             "steps": steps, **summary}
        )  # fmt: skip
        print(f"{side}x{side}: {rasters[-1]}")

    results = []
    for k in sizes:
        side = SIDES[k]
        mask = masks[k]
        n = int(mask.sum())
        run, skipped = combinations(n, args.devices, args.config)
        for model in args.models:
            y, X = simulate(mask, model)
            print(
                f"\n{model.upper()} model, {side}x{side} grid, n = {n:,} valid "
                f"cells; truth rho = {RHO}, beta = {BETA}; cold and median [IQR] "
                f"of {cfg['repeat']} after {cfg['warmup']} warm-up; threads "
                f"{args.threads}\n  {'method':10s} {'dtype':8s} {'cold':>9s} "
                f"{'median [IQR]':>18s}  {'spatial':>8s} {'se':>8s} {'truth':>6s}"
            )
            ref, rows = None, []
            for label, method, device in run:
                if method == "spreg LU":
                    r = run_isolated(
                        fit_spreg, model, mask, y, X, cfg["warmup"], cfg["repeat_spreg"]
                    )
                else:
                    r = run_isolated(
                        fit_torchspreg,
                        model,
                        method,
                        device,
                        mask,
                        y,
                        X,
                        cfg["warmup"],
                        cfg["repeat"],
                    )
                r.update(
                    size=k, side=side, n=n, model=model, method=method,
                    device=device, label=label,
                )  # fmt: skip
                if "skipped" not in r:
                    se = np.r_[r["std_err"], r["se_spatial"]]
                    est = np.r_[r["betas"], r["spatial"]]
                    r["d_truth_in_se"] = (est - np.r_[BETA, RHO]) / se
                    r["d_truth_max_se"] = float(np.max(np.abs(r["d_truth_in_se"])))
                if label == "lu cpu":
                    ref = r
                rows.append(r)
            for r in rows:
                r["equivalence"] = _check(r, ref)
                _report(r)
            for label, why in skipped:
                r = {"size": k, "side": side, "n": n, "model": model}
                r.update(label=label, method=label.split()[0], skipped=why)
                print(f"  {label:10s} not run: {why}")
                rows.append(r)
            results += rows

    failed = equivalence_failures(results)
    name = f"tutorial-raster-{args.config}{threads_suffix(args.threads)}"
    path = write_json(
        f"{name}-{machine_slug(args.devices)}",
        {
            "benchmark": "tutorial_raster",
            "command": command_line(),
            "environment": environment(args.devices),
            "design": {
                "grid": "side x side cells on the unit square",
                "mask": (
                    "land inside a wavy coastline plus 60 islets (seed 0), minus "
                    "a lake and 2% scattered gaps (seed 1), minus cells without "
                    "a rook neighbour"
                ),
                "weights": "rook contiguity, row-standardized (RasterWeights)",
                "x": (
                    f"x1 = standardized (I - {X1_LAM} W)^-1 z, x2 ~ N(0, 1), "
                    f"e ~ N(0, 1); numpy.random.default_rng({SEED})"
                ),
                "beta": BETA,
                "rho": RHO,
                "rasters": rasters,
            },
            "settings": {
                "config": args.config,
                "sizes": sizes,
                "devices": args.devices,
                "limits": LIMITS,
                "spreg_small_max": SPREG_SMALL_MAX,
                **{k: cfg[k] for k in ("warmup", "repeat", "repeat_spreg")},
                "threads": threads,
                # other work on the machine distorts times: 1, 5, 15 min means
                "load_average": {"start": load_start, "end": _loadavg()},
                "optimizer": OPTIMIZER,
                "timed": (
                    "torchspreg: building the raster weights operator and the "
                    "estimator (setup), then the fit; spreg: the fit, from a "
                    "libpysal W built untimed"
                ),
            },
            "equivalence": {
                "rules": EQUIVALENCE_RULES,
                "checks": {
                    "exact": "full, ord, spreg LU vs lu",
                    "approximate": "cheb, mc vs lu",
                },
                "passed": not failed,
                "failed": failed,
            },
            "results": results,
        },
        args.output,
    )
    print(f"\nwrote {os.path.relpath(path)}")
    exit_on_failures(results)


if __name__ == "__main__":
    main()
