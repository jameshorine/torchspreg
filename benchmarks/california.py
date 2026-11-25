"""California housing benchmark (Pace & Barry, 1997): ML spatial error and lag.

Data
    Pace, R. K. (1999). houses.zip [Data set]. StatLib Datasets Archive,
    Carnegie Mellon University. https://lib.stat.cmu.edu/datasets/houses.zip
    20,640 California census block groups from the 1990 U.S. Census: all of
    them except those that reported a zero for any of the variables.
Paper
    Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. Statistics
    & Probability Letters, 33(3), 291-297.
    https://doi.org/10.1016/S0167-7152(96)00140-X
Reference equation (Pace & Barry, 1997, eq. 8)
    ln(median value) = b1 + b2 income + b3 income^2 + b4 income^3
                       + b5 ln(median age) + b6 ln(total rooms / population)
                       + b7 ln(bedrooms / population)
                       + b8 ln(population / households) + b9 ln(households)
Spatial models
    error (the paper's model): y = X b + u,  u = lambda W u + e
    lag (not in the paper):    y = rho W y + X b + e,   with e ~ N(0, s2 I)
Weights
    Equal weights on each block group's 4 nearest neighbours in longitude /
    latitude, rows summing to one: exactly 4 per row, as the paper's sparsity
    (m n non-zeros, 0.019%) implies. Read literally, its equation (6) would
    also keep every block group tied at the 4th distance. Distances are
    compared exactly on the 0.01-degree grid; every tie at the 4th distance,
    between coincident or equidistant block groups, is broken by row order,
    which the paper does not specify (torchspreg.datasets.pace_barry_weights).

The script reproduces the OLS column of the paper's Table 1 exactly and stops
otherwise. It then fits both models with each method, each configuration in a
fresh process that records its times and peak memory, and compares the spatial
error estimates with the SAR column of Table 1.

Methods (see README.md): "lu" is the exact sparse-LU log-determinant (the
reference); "cheb" (Chebyshev) and "mc" (Monte Carlo) are matrix-free
approximations; "spreg LU" is spreg.ML_Error / ML_Lag with method="LU".

Results: benchmarks/results/california-<m>nn[-sym]-<machine>.json.

Usage
-----
python benchmarks/california.py --devices cpu mps --spreg --ties 12
python benchmarks/california.py --symmetrize --devices cpu mps --spreg
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import warnings
from contextlib import redirect_stdout

import numpy as np
import scipy.sparse as sp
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

from torchspreg.datasets import california_housing, pace_barry_weights

PAPER = {
    "citation": (
        "Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. "
        "Statistics & Probability Letters, 33(3), 291-297."
    ),
    "doi": "10.1016/S0167-7152(96)00140-X",
}
DATA = {
    "citation": (
        "Pace, R. K. (1999). houses.zip [Data set]. StatLib Datasets Archive, "
        "Carnegie Mellon University."
    ),
    "url": "https://lib.stat.cmu.edu/datasets/houses.zip",
}
EQUATION = (
    "ln(median value) = b1 + b2 income + b3 income^2 + b4 income^3 "
    "+ b5 ln(median age) + b6 ln(total rooms/population) "
    "+ b7 ln(bedrooms/population) + b8 ln(population/households) "
    "+ b9 ln(households)  [Pace & Barry 1997, eq. 8]"
)
WEIGHTS_DEFINITION = (
    "binary m-nearest-neighbour relation in longitude/latitude (squared "
    "distances compared exactly on the 0.01-degree grid; every tie at the m-th "
    "distance, between coincident or equidistant block groups, broken by row "
    "order, lowest row first), then row-standardized"
)
SYMMETRIZED = (
    "binary m-nearest-neighbour relation as above, symmetrized (i, j linked if "
    "either is among the other's m nearest), then row-standardized"
)


def check_ols(data) -> dict:
    """Reproduce the OLS column of Table 1 to its 4 decimals, or stop."""
    X, y = data.X, data.y[:, 0]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    s2 = e @ e / (X.shape[0] - X.shape[1])
    t = beta / np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    paper = data.table1
    ok = bool(
        np.allclose(beta, paper["ols_beta"], rtol=0, atol=5e-5)
        and np.allclose(t, paper["ols_t"], rtol=0, atol=5e-5)
    )
    print(f"OLS reproduces Pace & Barry (1997), Table 1 (9 b and t): {ok}")
    if not ok:
        for name, b, tt, pb, pt in zip(
            data.names, beta, t, paper["ols_beta"], paper["ols_t"], strict=True
        ):
            print(f"  {name:26s} {b:9.4f} ({pb:9.4f})  t {tt:9.4f} ({pt:9.4f})")
        sys.exit("data or model specification differ from the paper")
    return {"matches_paper": ok, "beta": beta, "t": t}


def symmetrized(A: sp.csr_array) -> sp.csr_array:
    """i and j are neighbours if either is among the other's nearest."""
    return sp.csr_array(((A + A.T) > 0).astype(float))


def _graph(A: sp.csr_array):
    from libpysal.graph import Graph

    return Graph.from_sparse(A).transform("r")


# ---------------------------------------------------------------------------
# fits (each configuration runs in a fresh process; see _common.run_isolated)
# ---------------------------------------------------------------------------
def fit_torchspreg(model, method, device, y, X, A, kw, repeat):
    import torch

    from torchspreg import PrecisionWarning, SpatialError, SpatialLag, as_operator

    cls = SpatialLag if model == "lag" else SpatialError
    dtype = torch.float32 if device_type(device) == "mps" else torch.float64
    g = _graph(A)
    times = []
    for _ in range(repeat):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PrecisionWarning)
            t0 = time.perf_counter()
            op = as_operator(g, device=device, dtype=dtype)
            if method == "cheb" and not op.symmetrizable:
                return {"skipped": "cheb needs W similar to a symmetric matrix"}
            est = cls(op, method=method, **({} if method == "lu" else kw))
            sync(device)
            t1 = time.perf_counter()
            fit = est.fit(y, X)
            sync(device)
            t2 = time.perf_counter()
        times.append((t1 - t0, t2 - t1))
    se = np.asarray(fit.std_err)
    tr = fit.traces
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
        "traces": {"t1": tr.t1, "t2": tr.t2, "t3": tr.t3, "t3_se": tr.t3_se},
        "traces_how": tr.how,
        "cuda_peak_gib": cuda_peak_gib(device),
    }


def fit_spreg(model, y, X, A):
    import spreg

    cls = spreg.ML_Lag if model == "lag" else spreg.ML_Error
    w = _graph(A).to_W()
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


HEADER = (
    f"  {'method':10s} {'dtype':7s} {'first':>7s} {'warm':>6s}  {'spatial':>8s} "
    f"{'se':>8s} {'logll':>9s}  {'|d sp|':>6s} {'|d b|':>6s}  memory"
)


def _report(r, ref):
    if "skipped" in r:
        print(f"  {r['label']:10s} skipped: {r['skipped']}")
        return
    r["total_s"] = r["setup_s"] + r["fit_s"]
    warm = f"{r['warm_total_s']:5.2f}s" if r["warm_total_s"] is not None else "     -"
    line = (
        f"  {r['label']:10s} {r['dtype']:7s} {r['total_s']:6.2f}s {warm}  "
        f"{r['spatial']:8.5f} {r['se_spatial']:8.5f} {r['logll']:9.2f}"
    )
    if r is not ref:
        r["d_spatial_in_se"] = abs(r["spatial"] - ref["spatial"]) / ref["se_spatial"]
        r["max_d_beta_in_se"] = float(
            np.max(np.abs(np.asarray(r["betas"]) - ref["betas"]) / ref["std_err"])
        )
        line += f"  {r['d_spatial_in_se']:6.4f} {r['max_d_beta_in_se']:6.4f}"
    else:
        line += f"  {'ref':>6s} {'':6s}"
    print(f"{line}  {fmt_memory(r)}")


def replication(data, ref: dict) -> dict:
    """The spatial error fit against the SAR column of Table 1."""
    b = np.asarray(ref["betas"])
    t = b / np.asarray(ref["std_err"])
    paper = data.table1
    out = {
        "lambda": ref["spatial"],
        "paper_alpha": data.alpha,
        "max_abs_d_beta": float(np.max(np.abs(b - paper["sar_beta"]))),
        "beta": b,
        "t": t,
        "paper_beta": paper["sar_beta"].to_numpy(),
        "paper_t": paper["sar_t"].to_numpy(),
    }
    print(
        f"\nvs Pace & Barry (1997), Table 1 (SAR): lambda {ref['spatial']:.4f} "
        f"(paper {data.alpha}); coefficients within "
        f"{out['max_abs_d_beta']:.4f} of the paper's"
    )
    return out


def tie_sensitivity(data, m, reps) -> dict:
    """Spatial error lambda when ties are broken in other orders.

    The paper does not say how it chose among block groups at equal distance.
    Tried: row order, reverse row order, ``reps`` random row orders, and
    ``reps`` random orders that keep block groups at the same location
    together. The spread over these orders is a lower bound on what the tie
    rule alone can do; only lambda is recorded.
    """
    from torchspreg import SpatialError, as_operator

    frame = data.frame
    n = len(frame)
    lon, lat = frame["longitude"], frame["latitude"]
    grid = np.rint(frame[["longitude", "latitude"]].to_numpy() * 100)
    _, loc = np.unique(grid, axis=0, return_inverse=True)
    loc = loc.ravel()
    orders = {"row order": np.arange(n), "reverse row order": -np.arange(n)}
    for s in range(reps):
        orders[f"random (seed {s})"] = np.random.default_rng(s).permutation(n)
    for s in range(reps):
        perm = np.random.default_rng(1000 + s).permutation(loc.max() + 1)
        orders[f"by location, random (seed {1000 + s})"] = perm[loc] * n + np.arange(n)
    lams = {}
    for label, key in orders.items():
        op = as_operator(pace_barry_weights(lon, lat, m, tie_order=key))
        lams[label] = float(SpatialError(op, method="lu").fit(data.y, data.X).spatial)
    v = np.array(list(lams.values()))
    print(
        f"ties broken in {len(v)} orders: lambda {v.min():.4f}-{v.max():.4f} "
        f"(paper {data.alpha})"
    )
    return {"lambda": lams, "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--k", type=int, default=4, help="nearest neighbours (m)")
    ap.add_argument(
        "--symmetrize",
        action="store_true",
        help="make the neighbour relation symmetric (needed by cheb)",
    )
    ap.add_argument("--models", nargs="+", default=["error", "lag"])
    ap.add_argument("--methods", nargs="+", default=["lu", "cheb", "mc"])
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--probes", type=int, default=32)
    ap.add_argument("--order", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=3, help="fits per process")
    ap.add_argument("--spreg", action="store_true", help="also run spreg (LU)")
    ap.add_argument("--ties", type=int, default=0, help="random tie orders to try")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--output", default=None, help="JSON path")
    args = ap.parse_args()

    data = california_housing(data_home=args.data_dir, m=args.k)
    ols = check_ols(data)
    A = data.w.transform("b").sparse
    definition = WEIGHTS_DEFINITION
    if args.symmetrize:
        A = symmetrized(A)
        definition = SYMMETRIZED
    A = sp.csr_array(A)
    card = np.diff(A.indptr)
    print(
        f"n = {A.shape[0]:,}, {data.X.shape[1]} regressors; W: {args.k} nearest "
        f"neighbours{', symmetrized' if args.symmetrize else ''} ({A.nnz:,} links, "
        f"{card.min()}-{card.max()} per row)"
    )
    kw = {"probes": args.probes}
    if args.order is not None:
        kw["order"] = args.order

    y, X = data.y, data.X
    results, repl = [], None
    for model in args.models:
        print(f"\n{model.upper()} model; differences in standard errors of lu")
        print(HEADER)
        ref = run_isolated(fit_torchspreg, model, "lu", "cpu", y, X, A, kw, args.repeat)
        ref.update(model=model, method="lu", device="cpu", label="lu cpu")
        _report(ref, ref)
        results.append(ref)
        for method in args.methods:
            if method == "lu":  # the CPU reference above
                continue
            for device in args.devices:
                r = run_isolated(
                    fit_torchspreg, model, method, device, y, X, A, kw, args.repeat
                )
                label = f"{method} {device}"
                r.update(model=model, method=method, device=device, label=label)
                _report(r, ref)
                results.append(r)
                if "skipped" in r:
                    break
        if args.spreg:
            r = run_isolated(fit_spreg, model, y, X, A)
            r.update(model=model, method="spreg LU", device="cpu", label="spreg LU")
            _report(r, ref)
            results.append(r)
        if model == "error" and not args.symmetrize and args.k == 4:
            repl = replication(data, ref)

    ties = None
    if args.ties and not args.symmetrize and args.k == 4:
        ties = tie_sensitivity(data, args.k, args.ties)

    name = f"california-{args.k}nn{'-sym' if args.symmetrize else ''}"
    path = write_json(
        f"{name}-{machine_slug(args.devices)}",
        {
            "benchmark": "california",
            "command": command_line(),
            "environment": environment(args.devices),
            "paper": PAPER,
            "data": {**DATA, "source_used": data.source, "n": int(A.shape[0])},
            "equation": EQUATION,
            "weights": {
                "definition": definition,
                "reference": (
                    "Pace & Barry (1997): equations 6-7, with exactly m neighbours "
                    "per row as section III's sparsity implies"
                ),
                "m": args.k,
                "symmetrized": args.symmetrize,
                "links": int(A.nnz),
                "neighbours_min": int(card.min()),
                "neighbours_max": int(card.max()),
            },
            "settings": {
                "models": args.models,
                "methods": args.methods,
                "devices": args.devices,
                "logdet_kw": kw,
                "repeat": args.repeat,
            },
            "ols_check": ols,
            "results": results,
            "replication_table1_sar": repl,
            "tie_sensitivity": ties,
        },
        args.output,
    )
    print(f"\nwrote {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
