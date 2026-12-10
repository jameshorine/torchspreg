"""Scaling sweep: ML spatial lag and error fits against n and k on a raster.

The data are raster_scale.py's: a side x side raster with row-standardized
rook contiguity W (n = side^2), X = [1, x_1..x_k] with x_j ~ N(0, 1),
beta = (1, 2, -1, 2, -1, ...), e ~ N(0, 1), true rho --rho. For k = 2 the
data are exactly raster_scale.simulate's.

Two sweeps, each point a (side, k) pair:
    n: --sides (default 32 100 316 1000 3162, n from about 10^3 to 10^7), k = 2
    k: --ks (default 2 8 32 128) at --k-side (default 316, n about 10^5)
A point in both sweeps is fitted once.

Per point and model:
    "cheb" on each of --devices;
    "lu" on the CPU while n <= --lu-max-n (default 100,000), the reference;
    spreg ML_Lag / ML_Error (method="LU") while n <= --spreg-max-n (default
    20,000). Above it spreg is recorded as skipped, with the memory of the
    dense n x n matrix its standard errors need (8 n^2 bytes), not run.

Measurement (see _common.py): each configuration runs in a fresh process,
which times one cold fit, discards --warmup fits, then times --repeat fits
(--repeat-spreg for spreg), and records its peak memory. Every math library
uses --threads threads.

Equivalence: each fit is checked against "lu" before it is recorded: "cheb"
within 0.25 standard errors, spreg LU exactly (spatial parameter within 1e-6,
betas and log-likelihood within 1e-6 relative). Above --lu-max-n there is no
reference and the check is null. A failed check exits non-zero after the JSON
is written. A fit that dies or raises is recorded as skipped with the reason.

The JSON is rewritten after every point, so an interrupted sweep keeps what it
measured ("complete": false). Results are written to
benchmarks/results/scaling[-<t>thread]-<machine>.json; plot them with
benchmarks/plot_scaling.py.

Usage
-----
python benchmarks/scaling.py --devices cpu mps
python benchmarks/scaling.py --devices cpu --threads 1
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

import numpy as np
from _common import (
    EQUIVALENCE_RULES,
    OPTIMIZER,
    check_equivalence,
    command_line,
    environment,
    equivalence_failures,
    exit_on_failures,
    fmt_check,
    fmt_memory,
    fmt_time,
    machine_slug,
    pin_threads,
    run_isolated,
    speedups,
    threads_suffix,
    write_json,
)
from raster_scale import BETA, fit_spreg, fit_torchspreg, simulate

SPREG = "spreg LU"


def beta_for(k: int) -> np.ndarray:
    """(1, 2, -1, 2, -1, ...): the intercept, then k slopes."""
    return np.concatenate([[1.0], np.resize(BETA[1:], k)])


def simulate_k(side: int, rho: float, model: str, k: int, seed: int = 0):
    """raster_scale.simulate with k regressors (its own data for k = 2)."""
    if k == 2:
        return simulate(side, rho, model, seed)
    import torch

    from torchspreg import RasterWeights, resolvent

    rng = np.random.default_rng(seed)
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    n = op.n
    X = np.column_stack([np.ones(n), rng.standard_normal((n, k))])
    eps = torch.from_numpy(rng.standard_normal(n))
    xb = torch.from_numpy(X @ beta_for(k))
    y = resolvent(op, rho, xb + eps) if model == "lag" else xb + resolvent(op, rho, eps)
    return X, y.numpy().reshape(-1, 1), op.to_scipy()


def dense_variance(n: int) -> dict:
    """Memory of the dense n x n float64 matrix spreg's standard errors need."""
    return {"dense_variance_bytes": 8 * n**2, "dense_variance_gib": 8 * n**2 / 2**30}


def run(fn, *args) -> dict:
    """``run_isolated``, with an exception in the fit recorded as a skip."""
    try:
        return run_isolated(fn, *args)
    except Exception as e:  # noqa: BLE001 - e.g. out of device memory
        last = traceback.format_exception_only(e)[-1].strip()
        return {"skipped": f"fit raised {last}"}


HEADER = (
    f"  {'method':10s} {'dtype':8s} {'cold':>8s} {'median [IQR]':>18s}  "
    f"{'spatial':>8s}  {'check':5s} memory"
)


def report(r: dict, ref: dict | None, kind: str | None) -> None:
    """Check ``r`` against ``ref`` (``kind``: exact or approximate); print it."""
    if "skipped" in r:
        r["equivalence"] = None
        extra = ""
        if "dense_variance_gib" in r:
            extra = f" (dense n x n variance: {r['dense_variance_gib']:,.3g} GiB)"
        print(f"  {r['label']:10s} skipped: {r['skipped']}{extra}")
        return
    if ref is not None and r is not ref and "skipped" not in ref:
        r["equivalence"] = check_equivalence(r, ref, kind)
    else:
        r["equivalence"] = None
    tag = "  ref " if r is ref else fmt_check(r)
    print(
        f"  {r['label']:10s} {r['dtype']:8s} {r['cold_s']:7.3f}s "
        f"{fmt_time(r['stats'])}  {r['spatial']:8.5f}  {tag} {fmt_memory(r)}"
    )


def points(sides, ks, k_side, base_k=2) -> list[dict]:
    """The (side, k) points of both sweeps, in order of size, each once."""
    out = {}
    for side in sides:
        out.setdefault((side, base_k), set()).add("n")
    for k in ks:
        out.setdefault((k_side, k), set()).add("k")
    return [
        {"side": s, "n": s * s, "k": k, "sweeps": sorted(sw)}
        for (s, k), sw in sorted(out.items(), key=lambda p: (p[0][0] ** 2, p[0][1]))
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument(
        "--sides",
        type=int,
        nargs="+",
        default=[32, 100, 316, 1000, 3162],
        help="raster sides of the n sweep (n = side^2; default about 1e3..1e7)",
    )
    ap.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[2, 8, 32, 128],
        help="k of the k sweep",
    )
    ap.add_argument(
        "--k-side", type=int, default=316, help="raster side of the k sweep"
    )
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument(
        "--models", nargs="+", default=["lag", "error"], choices=["lag", "error"]
    )
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--probes", type=int, default=32)
    ap.add_argument("--order", type=int, default=120)
    ap.add_argument(
        "--lu-max-n",
        type=int,
        default=100_000,
        help="largest n for the exact 'lu' reference (default 100,000)",
    )
    ap.add_argument(
        "--spreg-max-n",
        type=int,
        default=20_000,
        help="largest n for spreg; above it spreg needs 8 n^2 bytes (default 20,000)",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="untimed fits after the cold one, per process (default 2)",
    )
    ap.add_argument(
        "--repeat",
        type=int,
        default=30,
        help="timed fits per torchspreg configuration (default 30)",
    )
    ap.add_argument(
        "--repeat-spreg",
        type=int,
        default=15,
        help="timed fits per spreg configuration (default 15)",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count(),
        help=(
            f"threads for every math library (default: all CPUs, {os.cpu_count()}); "
            "1 is the single-thread mode, written to a separate '-1thread' file"
        ),
    )
    ap.add_argument("--output", default=None, help="JSON path")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # a long run reports as it goes
    threads = pin_threads(args.threads)  # before any fit process starts
    timing = (args.warmup, args.repeat)
    kw = {"order": args.order, "probes": args.probes}
    grid = points(args.sides, args.ks, args.k_side)

    env = environment(args.devices)
    name = f"scaling{threads_suffix(args.threads)}-{machine_slug(args.devices)}"
    results = []

    def save(complete: bool):
        failed = equivalence_failures(results)
        return write_json(
            name,
            {
                "benchmark": "scaling",
                "complete": complete,
                "command": command_line(),
                "environment": env,
                "design": {
                    "weights": "rook contiguity, row-standardized",
                    "rho": args.rho,
                    "beta": "(1, 2, -1, 2, -1, ...): intercept, then k slopes",
                    "x": "x_1..x_k ~ N(0, 1); e ~ N(0, 1); seed 0",
                    "n_sweep": {"sides": args.sides, "k": 2},
                    "k_sweep": {"side": args.k_side, "ks": args.ks},
                    "points": grid,
                },
                "settings": {
                    "models": args.models,
                    "method": "cheb",
                    "logdet_kw": kw,
                    "devices": args.devices,
                    "lu_max_n": args.lu_max_n,
                    "spreg_max_n": args.spreg_max_n,
                    "warmup": args.warmup,
                    "repeat": args.repeat,
                    "repeat_spreg": args.repeat_spreg,
                    "threads": threads,
                    "optimizer": OPTIMIZER,
                    "timed": (
                        "torchspreg: building the raster weights operator and "
                        "the estimator (setup), then the fit; spreg: the fit, "
                        "from a libpysal W built untimed"
                    ),
                    "memory": (
                        "peak of the fit process (macOS: physical footprint, "
                        "including MPS; Linux: VmHWM), data included"
                    ),
                },
                "equivalence": {
                    "rules": EQUIVALENCE_RULES,
                    "checks": {
                        "exact": "spreg LU vs lu",
                        "approximate": "cheb vs lu",
                        "none": f"n > {args.lu_max_n:,}: no lu reference",
                    },
                    "passed": not failed,
                    "failed": failed,
                },
                "speedup": speedups(results, baseline=SPREG, keys=("model", "n", "k")),
                "results": results,
            },
            args.output,
        )

    for p in grid:
        n, side, k = p["n"], p["side"], p["k"]
        for model in args.models:
            X, y, W = simulate_k(side, args.rho, model, k)
            if n > args.spreg_max_n:
                W = None
            print(
                f"\n{model.upper()}, {side}x{side} raster (n = {n:,}), k = {k} "
                f"[{' and '.join(p['sweeps'])} sweep]; times in s, cold and median "
                f"[IQR] of {args.repeat} ({args.repeat_spreg} for spreg) after "
                f"{args.warmup} warm-up; threads: {args.threads}"
            )
            print(HEADER)
            tags = {"model": model, **p}

            ref = None
            if n <= args.lu_max_n:
                ref = run(fit_torchspreg, model, "lu", "cpu", side, y, X, kw, *timing)
                ref.update(tags, method="lu", device="cpu", label="lu cpu")
                report(ref, ref, None)
                results.append(ref)
            for device in args.devices:
                r = run(fit_torchspreg, model, "cheb", device, side, y, X, kw, *timing)
                r.update(tags, method="cheb", device=device, label=f"cheb {device}")
                report(r, ref, "approximate")
                results.append(r)
            if n <= args.spreg_max_n:
                r = run(fit_spreg, model, W, y, X, args.warmup, args.repeat_spreg)
            else:
                r = {
                    "skipped": (
                        f"n > {args.spreg_max_n:,}: spreg's standard errors "
                        "invert I - rho W densely (8 n^2 bytes)"
                    ),
                    **dense_variance(n),
                }
            r.update(tags, method=SPREG, device="cpu", label=SPREG)
            report(r, ref, "exact")
            results.append(r)
            del X, y, W
        save(complete=False)

    # failed checks do not count towards the speedups
    checked = [
        r for r in results if not r.get("equivalence") or r["equivalence"]["passed"]
    ]
    s = speedups(checked, baseline=SPREG, keys=("model", "n", "k"))
    if s:
        print(f"\nspeedup over {SPREG} (ratio of median times)")
        for q in s["ratios"]:
            print(
                f"  {q['model']:6s} n = {q['n']:>10,} k = {q['k']:<3d} "
                f"{q['label']:10s} {q['ratio']:9.1f}x"
            )
        print(f"  geometric mean {s['geometric_mean']:.1f}x")
    path = save(complete=True)
    print(f"\nwrote {os.path.relpath(path)}")
    # below --lu-max-n every fit should run; a skip there is a failure
    # (spreg above --spreg-max-n is skipped by design)
    unexpected = [
        f"{r['model']} {r['label']} n = {r['n']:,} k = {r['k']}: {r['skipped']}"
        for r in results
        if "skipped" in r
        and r["n"] <= args.lu_max_n
        and not (r["method"] == SPREG and r["n"] > args.spreg_max_n)
    ]
    if unexpected:
        sys.exit("unexpected skips:\n  " + "\n  ".join(unexpected))
    exit_on_failures(results)


if __name__ == "__main__":
    main()
