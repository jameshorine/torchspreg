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

Results are written to benchmarks/results/raster-<side>x<side>-<machine>.json.

Usage
-----
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
python benchmarks/raster_scale.py --side 100 --devices cpu mps --spreg
"""

from __future__ import annotations

import argparse
import io
import os
import time
import warnings
from contextlib import redirect_stdout

import numpy as np
from _common import (
    command_line,
    cuda_peak_gib,
    device_type,
    environment,
    fmt_memory,
    machine_slug,
    run_isolated,
    sync,
    write_json,
)

# torch and torchspreg are imported inside the functions: every fit process
# re-imports this module, and the spreg fits should not load them

BETA = np.array([1.0, 2.0, -1.0])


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


def fit_torchspreg(model, method, device, side, y, X, kw, repeat):
    import torch

    from torchspreg import PrecisionWarning, RasterWeights, SpatialError, SpatialLag

    cls = SpatialLag if model == "lag" else SpatialError
    dtype = torch.float32 if device_type(device) == "mps" else torch.float64
    mask = np.ones((side, side), dtype=bool)
    times = []
    for _ in range(repeat):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PrecisionWarning)
            t0 = time.perf_counter()
            op = RasterWeights(mask, "rook", device=device, dtype=dtype)
            est = cls(op, method=method, **kw)
            sync(device)
            t1 = time.perf_counter()
            fit = est.fit(y, X)
            sync(device)
            t2 = time.perf_counter()
        times.append((t1 - t0, t2 - t1))
    se = np.asarray(fit.std_err)
    return {
        "dtype": str(dtype).removeprefix("torch."),
        "setup_s": times[0][0],
        "fit_s": times[0][1],
        "warm_total_s": min(s + f for s, f in times[1:]) if repeat > 1 else None,
        "spatial": float(fit.spatial),
        "se_spatial": float(se[-1]),
        "betas": fit.betas[:-1, 0],
        "std_err": se[:-1],
        "logll": float(fit.logll),
        "logdet_error_bound": fit.logdet_error_bound,
        "cuda_peak_gib": cuda_peak_gib(device),
    }


def fit_spreg(model, W, y, X):
    import spreg
    from libpysal.graph import Graph

    w = Graph.from_sparse(W).transform("r").to_W()
    cls = spreg.ML_Lag if model == "lag" else spreg.ML_Error
    t0 = time.perf_counter()
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m = cls(y, X[:, 1:], w, method="LU")
    t1 = time.perf_counter()
    se = np.asarray(m.std_err)
    return {
        "dtype": "float64",
        "setup_s": 0.0,
        "fit_s": t1 - t0,
        "warm_total_s": None,
        "spatial": float(np.squeeze(m.rho if model == "lag" else m.lam)),
        "se_spatial": float(se[-1]),
        "betas": m.betas[:-1, 0],
        "std_err": se[:-1],
        "logll": float(m.logll),
    }


def _report(r):
    if "skipped" in r:
        print(f"  {r['label']:10s} skipped: {r['skipped']}")
        return
    r["total_s"] = r["setup_s"] + r["fit_s"]
    warm = f"{r['warm_total_s']:6.2f}s" if r["warm_total_s"] is not None else "      -"
    bound = r.get("logdet_error_bound")
    print(
        f"  {r['label']:10s} {r['dtype']:8s} {r['total_s']:7.2f}s {warm}  "
        f"spatial = {r['spatial']:.5f} (se {r['se_spatial']:.5f})  "
        f"betas = {np.round(np.asarray(r['betas']), 4)}  memory {fmt_memory(r)}"
        + (f"  logdet bound {bound:.1e}" if bound is not None else "")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--side", type=int, default=1000)
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument("--models", nargs="+", default=["lag", "error"])
    ap.add_argument("--method", default="cheb", choices=["cheb", "mc"])
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--probes", type=int, default=32)
    ap.add_argument("--order", type=int, default=120)
    ap.add_argument("--repeat", type=int, default=2, help="fits per process")
    ap.add_argument("--spreg", action="store_true", help="also time spreg (small n)")
    ap.add_argument("--output", default=None, help="JSON path")
    args = ap.parse_args()

    kw = {"order": args.order, "probes": args.probes}
    results = []
    for model in args.models:
        X, y, W = simulate(args.side, args.rho, model)
        n = y.shape[0]
        print(
            f"\n{model.upper()} model, {args.side}x{args.side} raster (n = {n:,}), "
            f"true rho = {args.rho}, beta = {BETA}"
        )
        print(f"  {'method':10s} {'dtype':8s} {'first':>8s} {'warm':>7s}")
        for device in args.devices:
            r = run_isolated(
                fit_torchspreg,
                model,
                args.method,
                device,
                args.side,
                y,
                X,
                kw,
                args.repeat,
            )
            r.update(
                model=model,
                method=args.method,
                device=device,
                label=f"{args.method} {device}",
            )
            _report(r)
            results.append(r)
        if args.spreg:
            r = run_isolated(fit_spreg, model, W, y, X)
            r.update(model=model, method="spreg LU", device="cpu", label="spreg LU")
            _report(r)
            results.append(r)

    path = write_json(
        f"raster-{args.side}x{args.side}-{machine_slug(args.devices)}",
        {
            "benchmark": "raster_scale",
            "command": command_line(),
            "environment": environment(args.devices),
            "design": {
                "side": args.side,
                "n": args.side**2,
                "weights": "rook contiguity, row-standardized",
                "rho": args.rho,
                "beta": BETA,
                "x": "x1, x2 ~ N(0, 1); e ~ N(0, 1); seed 0",
            },
            "settings": {
                "method": args.method,
                "logdet_kw": kw,
                "devices": args.devices,
                "repeat": args.repeat,
            },
            "results": results,
        },
        args.output,
    )
    print(f"\nwrote {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
