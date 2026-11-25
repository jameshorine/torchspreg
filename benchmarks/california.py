"""California housing benchmark (Pace & Barry, 1997): ML spatial error and lag.

Data
    20,640 California census block groups from the 1990 U.S. Census, deposited
    in StatLib by R. Kelley Pace: https://lib.stat.cmu.edu/datasets/houses.zip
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
Weights (Pace & Barry, 1997, eqs. 6-7)
    Equal weights on each block group's 4 nearest neighbours in longitude /
    latitude, rows summing to one. Ties among block groups that share their
    coordinates are broken by row order, which the paper does not specify.

The script checks the data and the specification first: it reproduces the
OLS column of the paper's Table 1 exactly and stops otherwise. It then fits
both models with each method; every fit runs in a fresh process, which
records its own time and peak memory. The spatial error estimates are
compared with the SAR column of Table 1.

Methods (see README.md): "lu" is the exact sparse-LU log-determinant (the
reference); "cheb" (Chebyshev) and "mc" (Monte Carlo) are matrix-free
approximations; "spreg" is spreg.ML_Error / ML_Lag with method="LU".

Results are written to benchmarks/results/california-<m>nn[-sym]-<machine>.json.
The data (537 kB) are downloaded once, checked against a SHA-256 hash and
cached in the user cache directory (or --data-dir / $TORCHSPREG_DATA).

Usage
-----
python benchmarks/california.py --devices cpu mps --spreg --ties 12
python benchmarks/california.py --symmetrize --devices cpu mps --spreg
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import platformdirs
import scipy.sparse as sp
from _common import (
    command_line,
    environment,
    machine_slug,
    run_isolated,
    sync,
    write_json,
)
from libpysal.graph import Graph
from scipy.spatial import cKDTree

PAPER = {
    "citation": (
        "Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. "
        "Statistics & Probability Letters, 33(3), 291-297."
    ),
    "doi": "10.1016/S0167-7152(96)00140-X",
}
DATA = {
    "citation": (
        "Pace, R. K. (1999). houses.zip: 20,640 California census block groups, "
        "1990 U.S. Census [Data set]. StatLib Datasets Archive, Carnegie Mellon "
        "University. Submitted 9 November 1999."
    ),
    "url": "https://lib.stat.cmu.edu/datasets/houses.zip",
}
EQUATION = (
    "ln(median value) = b1 + b2 income + b3 income^2 + b4 income^3 "
    "+ b5 ln(median age) + b6 ln(total rooms/population) "
    "+ b7 ln(bedrooms/population) + b8 ln(population/households) "
    "+ b9 ln(households)  [Pace & Barry 1997, eq. 8]"
)
COLUMNS = [
    "value",
    "income",
    "age",
    "rooms",
    "bedrooms",
    "population",
    "households",
    "latitude",
    "longitude",
]
SOURCES = [
    # Pace's deposit: a text header (description, OLS table) and 9 columns in
    # the order of COLUMNS
    (
        DATA["url"],
        "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7",
        "houses.zip",
    ),
    # scikit-learn's copy of the same file (fetch_california_housing): the
    # same values, as CSV with the columns in a different order
    (
        "https://ndownloader.figshare.com/files/5976036",
        "aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681",
        "cal_housing.tgz",
    ),
]
NAMES = [
    "CONSTANT",
    "income",
    "income^2",
    "income^3",
    "ln(age)",
    "ln(rooms/population)",
    "ln(bedrooms/population)",
    "ln(population/households)",
    "ln(households)",
]
# Pace & Barry (1997), Table 1: (beta, t) for OLS and for the SAR (error) model
PAPER_OLS = [
    (11.4939, 275.7518),
    (0.4790, 45.7768),
    (-0.0166, -9.4841),
    (-0.0002, -1.9157),
    (0.1570, 33.6123),
    (-0.8582, -56.1280),
    (0.8043, 38.0685),
    (-0.4077, -20.8762),
    (0.0477, 13.0792),
]
PAPER_SAR = [
    (11.6637, 402.5925),
    (0.0349, 4.7104),
    (0.0100, 8.4280),
    (-0.0007, -12.2444),
    (-0.0421, -11.0942),
    (0.3098, 24.5768),
    (-0.1926, -11.8049),
    (-0.0342, -2.3582),
    (0.0034, 1.5569),
]
PAPER_ALPHA = 0.8536
WEIGHTS_DEFINITION = (
    "equal weights on the m nearest neighbours in longitude/latitude, rows sum "
    "to one; ties among coincident block groups broken by row order"
)
SYMMETRIZED = "; then symmetrized (i, j linked if either is a neighbour of the other)"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _cache_dir(data_dir: str | None) -> Path:
    if data_dir:
        return Path(data_dir)
    if env := os.environ.get("TORCHSPREG_DATA"):
        return Path(env)
    return Path(platformdirs.user_cache_dir("torchspreg"))


def _fetch(url: str, sha256: str, path: Path) -> Path:
    """Download ``url`` to ``path`` unless a copy with the right hash exists."""
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as e:
        e.close()
        raise OSError(f"{url}: HTTP {e.code}") from None
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise OSError(f"{url}: SHA-256 {digest} does not match {sha256}")
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def _parse(path: Path) -> np.ndarray:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            text = z.read("cadata.txt").decode("latin-1")
        rows = [ln.split() for ln in text.splitlines()]
        return np.array([r for r in rows if len(r) == 9 and r[0][0].isdigit()], float)
    with tarfile.open(path) as t:
        member = t.extractfile("CaliforniaHousing/cal_housing.data")
        csv = np.loadtxt(member, delimiter=",")
    # longitude, latitude, age, rooms, bedrooms, population, households,
    # income, value  ->  COLUMNS
    return csv[:, [8, 7, 2, 3, 4, 5, 6, 1, 0]]


def load_california(data_dir: str | None = None) -> tuple[pd.DataFrame, dict]:
    """The Pace & Barry (1997) data (20,640 x 9) and the source used."""
    cache = _cache_dir(data_dir)
    errors = []
    for url, sha256, name in SOURCES:
        try:
            values = _parse(_fetch(url, sha256, cache / name))
        except OSError as e:  # URLError is an OSError
            errors.append(f"{url}: {e}")
            continue
        if values.shape != (20640, 9):
            raise ValueError(f"{name}: unexpected shape {values.shape}")
        return pd.DataFrame(values, columns=COLUMNS), {"url": url, "sha256": sha256}
    raise OSError("could not download the data:\n  " + "\n  ".join(errors))


def design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """y and X (with constant) of Pace & Barry (1997), eq. 8."""
    inc = df["income"].to_numpy()
    pop = df["population"].to_numpy()
    y = np.log(df["value"].to_numpy())[:, None]
    X = np.column_stack(
        [
            np.ones(len(df)),
            inc,
            inc**2,
            inc**3,
            np.log(df["age"].to_numpy()),
            np.log(df["rooms"].to_numpy() / pop),
            np.log(df["bedrooms"].to_numpy() / pop),
            np.log(pop / df["households"].to_numpy()),
            np.log(df["households"].to_numpy()),
        ]
    )
    return y, X


def check_ols(y: np.ndarray, X: np.ndarray) -> dict:
    """Reproduce the OLS column of Table 1 to its 4 decimals, or stop."""
    beta, *_ = np.linalg.lstsq(X, y[:, 0], rcond=None)
    e = y[:, 0] - X @ beta
    s2 = e @ e / (X.shape[0] - X.shape[1])
    t = beta / np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    paper = np.array(PAPER_OLS)
    ok = bool(
        np.allclose(beta, paper[:, 0], atol=5e-5)
        and np.allclose(t, paper[:, 1], atol=5e-5)
    )
    print(f"OLS reproduces Pace & Barry (1997), Table 1 (9 b and t): {ok}")
    if not ok:
        for name, b, tt, (pb, pt) in zip(NAMES, beta, t, PAPER_OLS, strict=True):
            print(f"  {name:26s} {b:9.4f} ({pb:9.4f})  t {tt:9.4f} ({pt:9.4f})")
        sys.exit("data or model specification differ from the paper")
    return {"matches_paper": ok, "beta": beta, "t": t}


def adjacency(df: pd.DataFrame, m: int = 4, tie_key=None) -> sp.csr_array:
    """Binary m-nearest-neighbour adjacency of Pace & Barry (1997), eqs. 6-7.

    Distances are Euclidean in longitude/latitude, as in the paper. The
    coordinates lie on a 0.01-degree grid, so they are compared in grid units,
    where squared distances are exact integers. Every row gets exactly ``m``
    neighbours (the paper's D has m n non-zeros, 0.019%). Ties at the m-th
    distance are broken by ``tie_key`` (default: row order).
    """
    n = len(df)
    key = np.arange(n) if tie_key is None else np.asarray(tie_key)
    grid = np.rint(df[["longitude", "latitude"]].to_numpy() * 100).astype(np.int64)
    tree = cKDTree(grid)
    dist, _ = tree.query(grid, k=m + 1)  # column m: m-th nearest other point
    radius = dist[:, m] * (1 + 1e-9) + 1e-9
    cols = np.empty((n, m), dtype=np.int64)
    for i, js in enumerate(tree.query_ball_point(grid, r=radius)):
        js = np.asarray(js)
        js = js[js != i]
        d2 = ((grid[js] - grid[i]) ** 2).sum(axis=1)
        cols[i] = js[np.lexsort((key[js], d2))][:m]
    rows = np.repeat(np.arange(n), m)
    return sp.csr_array((np.ones(n * m), (rows, cols.ravel())), shape=(n, n))


def symmetrized(A: sp.csr_array) -> sp.csr_array:
    """i and j are neighbours if either is among the other's nearest."""
    return sp.csr_array(((A + A.T) > 0).astype(float))


def _graph(A: sp.csr_array) -> Graph:
    return Graph.from_sparse(A).transform("r")


# ---------------------------------------------------------------------------
# fits (each runs in a fresh process; see _common.run_isolated)
# ---------------------------------------------------------------------------
def fit_torchspreg(model, method, device, y, X, A, kw, repeat):
    import torch

    from torchspreg import PrecisionWarning, SpatialError, SpatialLag, as_operator

    cls = SpatialLag if model == "lag" else SpatialError
    dtype = torch.float32 if device == "mps" else torch.float64
    g = _graph(A)
    times = []
    for _ in range(repeat):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PrecisionWarning)
            t0 = time.perf_counter()
            op = as_operator(g, device=device, dtype=dtype)
            if method == "cheb" and not op.symmetrizable:
                return {"skipped": "cheb needs a symmetric neighbour relation"}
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
    f"{'se':>8s} {'logll':>9s}  {'|d sp|':>6s} {'|d b|':>6s}  {'memory':>7s}"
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
    if ref is not None and r is not ref:
        r["d_spatial_in_se"] = abs(r["spatial"] - ref["spatial"]) / ref["se_spatial"]
        r["max_d_beta_in_se"] = float(
            np.max(np.abs(np.asarray(r["betas"]) - ref["betas"]) / ref["std_err"])
        )
        line += f"  {r['d_spatial_in_se']:6.3f} {r['max_d_beta_in_se']:6.3f}"
    else:
        line += f"  {'ref':>6s} {'':6s}"
    print(line + f"  {r['peak_rss_gb']:5.2f}GB")


def replication(ref: dict) -> dict:
    """The spatial error fit against the SAR column of Table 1."""
    b = np.asarray(ref["betas"])
    t = b / np.asarray(ref["std_err"])
    paper = np.array(PAPER_SAR)
    out = {
        "lambda": ref["spatial"],
        "paper_alpha": PAPER_ALPHA,
        "max_abs_d_beta": float(np.max(np.abs(b - paper[:, 0]))),
        "beta": b,
        "t": t,
        "paper_beta": paper[:, 0],
        "paper_t": paper[:, 1],
    }
    print(
        f"\nvs Pace & Barry (1997), Table 1 (SAR): lambda {ref['spatial']:.4f} "
        f"(paper {PAPER_ALPHA}); coefficients within "
        f"{out['max_abs_d_beta']:.4f} of the paper's"
    )
    return out


def tie_sensitivity(df, y, X, m, reps) -> dict:
    """Spatial error lambda when ties are broken in other orders.

    The paper does not say how it chose among block groups at equal distance;
    this measures how much that choice alone moves the estimate.
    """
    from torchspreg import SpatialError, as_operator

    n = len(df)
    orders = {"row order": np.arange(n), "reverse row order": -np.arange(n)}
    orders |= {
        f"random (seed {s})": np.random.default_rng(s).permutation(n)
        for s in range(reps)
    }
    lams = {}
    for label, key in orders.items():
        op = as_operator(_graph(adjacency(df, m, tie_key=key)))
        lams[label] = float(SpatialError(op, method="lu").fit(y, X).spatial)
    v = np.array(list(lams.values()))
    print(
        f"ties broken in {len(v)} orders (row, reverse row, {reps} random): "
        f"lambda {v.min():.4f}-{v.max():.4f} (paper {PAPER_ALPHA})"
    )
    return {"lambda": lams, "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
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
    ap.add_argument("--ties", type=int, default=0, help="random tie-breaks to try")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--output", default=None, help="JSON path")
    args = ap.parse_args()

    df, source = load_california(args.data_dir)
    y, X = design(df)
    ols = check_ols(y, X)
    A = adjacency(df, args.k)
    weights_definition = WEIGHTS_DEFINITION
    if args.symmetrize:
        A = symmetrized(A)
        weights_definition += SYMMETRIZED
    card = np.diff(A.indptr)
    print(
        f"n = {len(df):,}, {X.shape[1]} regressors; W: {args.k} nearest neighbours"
        f"{', symmetrized' if args.symmetrize else ''} ({A.nnz:,} links, "
        f"{card.min()}-{card.max()} per row)"
    )
    kw = {"probes": args.probes}
    if args.order is not None:
        kw["order"] = args.order

    results, repl = [], None
    for model in args.models:
        print(f"\n{model.upper()} model; differences in standard errors of lu")
        print(HEADER)
        ref = run_isolated(fit_torchspreg, model, "lu", "cpu", y, X, A, kw, args.repeat)
        ref.update(model=model, method="lu", device="cpu", label="lu cpu")
        _report(ref, ref)
        results.append(ref)
        for method in args.methods:
            if method == "lu":  # CPU only, and already the reference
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
            repl = replication(ref)

    ties = None
    if args.ties and not args.symmetrize and args.k == 4:
        ties = tie_sensitivity(df, y, X, args.k, args.ties)

    name = f"california-{args.k}nn{'-sym' if args.symmetrize else ''}"
    path = write_json(
        f"{name}-{machine_slug(args.devices)}",
        {
            "benchmark": "california",
            "command": command_line(),
            "environment": environment(args.devices),
            "paper": PAPER,
            "data": {**DATA, "source_used": source, "n": len(df)},
            "equation": EQUATION,
            "weights": {
                "definition": weights_definition,
                "reference": "Pace & Barry (1997), eqs. 6-7",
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
