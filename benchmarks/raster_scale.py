"""Raster-scale benchmark: ML spatial lag and error on a simulated n-cell grid.

Data-generating process, on a side x side raster with row-standardized rook
contiguity W (n = side^2):
    X = [1, x1, x2] with x1, x2 ~ N(0, 1), beta = (1, 2, -1), e ~ N(0, 1)
    lag:   y = (I - rho W)^{-1} (X beta + e)
    error: y = X beta + (I - rho W)^{-1} e
The data come from torchspreg.dgp (make_x, make_error, dgp_lag, dgp_sperror),
drawn from numpy.random.default_rng(seed), so spreg.dgp with the same
generator gives the same draws.

Each model is fitted with the matrix-free Chebyshev log-determinant
(method="cheb", the default) on each device. Each configuration runs in a
fresh process, which records its own times and peak memory. --spreg also
times spreg.ML_Lag / ML_Error (method="LU"), which inverts I - rho W in full
for the standard errors and is therefore only feasible for small n.

Measurement (see _common.py): each process times one cold fit, discards
--warmup fits, then times --repeat fits (--repeat-spreg for spreg); tables
show the median [IQR] of those, in seconds. Every math library uses --threads
threads; --threads 1 is the single-thread mode, written to a separate
"-1thread" file.

Equivalence: with --reference lu (the default, "auto", while n <= 10^5) the
exact sparse-LU fit ("lu", CPU) is the reference: "cheb"/"mc" must agree with
it within 0.25 standard errors, spreg LU exactly (spatial parameter within
1e-6, betas and log-likelihood within 1e-6 relative). A failed check marks the
fit, and the script exits non-zero after writing the JSON.

Results are written to
benchmarks/results/raster-<side>x<side>[-<t>thread]-<machine>.json.

Usage
-----
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
python benchmarks/raster_scale.py --side 100 --devices cpu mps --spreg
python benchmarks/raster_scale.py --side 100 --devices cpu --spreg --threads 1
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
    add_timing_args,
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
    print_speedups,
    run_isolated,
    set_torch_threads,
    speedups,
    threads_suffix,
    time_fit,
    timing_record,
    write_json,
)

# torch and torchspreg are imported inside the functions: every fit process
# re-imports this module, and the spreg fits should not load them

BETA = np.array([1.0, 2.0, -1.0])
# largest n for which --reference auto fits the exact "lu" reference
LU_AUTO_MAX_N = 10**5


def simulate(side: int, rho: float, model: str, seed: int = 0):
    from torchspreg import RasterWeights, dgp

    rng = np.random.default_rng(seed)
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    n = op.n
    x = dgp.make_x(rng, n, mu=(0, 0), varu=(1, 1), method="normal")
    u = dgp.make_error(rng, n)
    xb = dgp.make_xb(x, BETA)
    # "auto" is the Chebyshev resolvent, faster at n = 10^6 than spreg's
    # default power expansion ("power_exp", the Neumann series)
    if model == "lag":
        y = dgp.dgp_lag(u, xb, op, rho=rho, imethod="auto")
    else:
        y = dgp.dgp_sperror(u, xb, op, lam=rho, imethod="auto")
    X = np.column_stack([np.ones(n), x.numpy()])
    return X, y.numpy(), op.to_scipy()


def fit_torchspreg(model, method, device, side, y, X, kw, warmup, repeat):
    import torch

    from torchspreg import PrecisionWarning, RasterWeights, SpatialError, SpatialLag

    threads = set_torch_threads()
    cls = SpatialLag if model == "lag" else SpatialError
    dtype = torch.float32 if device_type(device) == "mps" else torch.float64
    mask = np.ones((side, side), dtype=bool)
    kw = {} if method == "lu" else kw

    def setup():
        op = RasterWeights(mask, "rook", device=device, dtype=dtype)
        return cls(op, method=method, **kw)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PrecisionWarning)
        t = time_fit(setup, lambda est: est.fit(y, X), device, warmup, repeat)
    fit = t["result"]
    se = np.asarray(fit.std_err)
    return {
        "dtype": str(dtype).removeprefix("torch."),
        **threads,
        **timing_record(t),
        "spatial": float(fit.spatial),
        "se_spatial": float(se[-1]),
        "betas": fit.betas[:-1, 0],
        "std_err": se[:-1],
        "logll": float(fit.logll),
        "logdet_error_bound": fit.logdet_error_bound,
        "cuda_peak_gib": cuda_peak_gib(device),
    }


def fit_spreg(model, W, y, X, warmup, repeat):
    import spreg
    from libpysal.graph import Graph

    w = Graph.from_sparse(W).transform("r").to_W()  # untimed
    cls = spreg.ML_Lag if model == "lag" else spreg.ML_Error

    def fit(_):
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            return cls(y, X[:, 1:], w, method="LU")

    t = time_fit(None, fit, "cpu", warmup, repeat)
    m = t["result"]
    se = np.asarray(m.std_err)
    return {
        "dtype": "float64",
        **timing_record(t),
        "spatial": float(np.squeeze(m.rho if model == "lag" else m.lam)),
        "se_spatial": float(se[-1]),
        "betas": m.betas[:-1, 0],
        "std_err": se[:-1],
        "logll": float(m.logll),
    }


HEADER = (
    f"  {'method':10s} {'dtype':8s} {'cold':>8s} {'median [IQR]':>18s}  "
    f"{'spatial':>8s} {'se':>8s}  {'check':5s} betas, memory"
)


def _report(r, ref=None, kind=None):
    """Check ``r`` against ``ref`` (``kind``: exact or approximate); print it."""
    if "skipped" in r:
        print(f"  {r['label']:10s} skipped: {r['skipped']}")
        return
    if ref is not None and r is not ref and "skipped" not in ref:
        r["equivalence"] = check_equivalence(r, ref, kind)
    else:
        r["equivalence"] = None
    bound = r.get("logdet_error_bound")
    tag = "  ref " if r is ref else fmt_check(r)
    print(
        f"  {r['label']:10s} {r['dtype']:8s} {r['cold_s']:7.3f}s "
        f"{fmt_time(r['stats'])}  {r['spatial']:8.5f} {r['se_spatial']:8.5f}  "
        f"{tag} {np.round(np.asarray(r['betas']), 4)}  {fmt_memory(r)}"
        + (f"  logdet bound {bound:.1e}" if bound is not None else "")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--side", type=int, default=1000)
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument(
        "--models", nargs="+", default=["lag", "error"], choices=["lag", "error"]
    )
    ap.add_argument("--method", default="cheb", choices=["cheb", "mc"])
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--probes", type=int, default=32)
    ap.add_argument("--order", type=int, default=120)
    ap.add_argument(
        "--reference",
        default="auto",
        choices=["auto", "lu", "none"],
        help=(
            "exact 'lu' fit on the CPU to check the others against "
            f"(auto: while n <= {LU_AUTO_MAX_N:,})"
        ),
    )
    add_timing_args(ap)
    ap.add_argument("--spreg", action="store_true", help="also time spreg (small n)")
    ap.add_argument("--output", default=None, help="JSON path")
    args = ap.parse_args()
    threads = pin_threads(args.threads)  # before any fit process starts
    timing = (args.warmup, args.repeat)

    n = args.side**2
    use_lu = args.reference == "lu" or (args.reference == "auto" and n <= LU_AUTO_MAX_N)
    kw = {"order": args.order, "probes": args.probes}
    results = []
    for model in args.models:
        X, y, W = simulate(args.side, args.rho, model)
        print(
            f"\n{model.upper()} model, {args.side}x{args.side} raster (n = {n:,}), "
            f"true rho = {args.rho}, beta = {BETA}; times in s, cold and median "
            f"[IQR] of {args.repeat} ({args.repeat_spreg} for spreg) after "
            f"{args.warmup} warm-up; threads: {args.threads}"
        )
        print(HEADER)
        ref = None
        if use_lu:
            ref = run_isolated(
                fit_torchspreg, model, "lu", "cpu", args.side, y, X, kw, *timing
            )
            ref.update(model=model, method="lu", device="cpu", label="lu cpu")
            _report(ref, ref)
            results.append(ref)
        for device in args.devices:
            r = run_isolated(
                fit_torchspreg, model, args.method, device, args.side, y, X, kw, *timing
            )
            r.update(
                model=model,
                method=args.method,
                device=device,
                label=f"{args.method} {device}",
            )
            _report(r, ref, "approximate")
            results.append(r)
        if args.spreg:
            r = run_isolated(fit_spreg, model, W, y, X, args.warmup, args.repeat_spreg)
            r.update(model=model, method="spreg LU", device="cpu", label="spreg LU")
            _report(r, ref, "exact")
            results.append(r)

    speedup = speedups(results)
    print_speedups(speedup)

    failed = equivalence_failures(results)
    name = f"raster-{args.side}x{args.side}{threads_suffix(args.threads)}"
    path = write_json(
        f"{name}-{machine_slug(args.devices)}",
        {
            "benchmark": "raster_scale",
            "command": command_line(),
            "environment": environment(args.devices),
            "design": {
                "side": args.side,
                "n": n,
                "weights": "rook contiguity, row-standardized",
                "rho": args.rho,
                "beta": BETA,
                "x": "x1, x2 ~ N(0, 1); e ~ N(0, 1); seed 0",
            },
            "settings": {
                "method": args.method,
                "logdet_kw": kw,
                "devices": args.devices,
                "reference": "lu" if use_lu else None,
                "warmup": args.warmup,
                "repeat": args.repeat,
                "repeat_spreg": args.repeat_spreg,
                "threads": threads,
                "optimizer": OPTIMIZER,
                "timed": (
                    "torchspreg: building the raster weights operator and the "
                    "estimator (setup), then the fit; spreg: the fit, from a "
                    "libpysal W built untimed"
                ),
            },
            "equivalence": {
                "rules": EQUIVALENCE_RULES,
                "checks": (
                    {"exact": "spreg LU vs lu", "approximate": f"{args.method} vs lu"}
                    if use_lu
                    else None
                ),
                "passed": not failed,
                "failed": failed,
            },
            "speedup": speedup,
            "results": results,
        },
        args.output,
    )
    print(f"\nwrote {os.path.relpath(path)}")
    exit_on_failures(results)


if __name__ == "__main__":
    main()
