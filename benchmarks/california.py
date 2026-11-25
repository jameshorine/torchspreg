"""California housing benchmark (Pace & Barry, 1997): ML spatial lag and error.

The data are the 20,640 California block groups from the 1990 Census that Pace
& Barry (1997) used to show that sparse methods make spatial autoregressions of
this size feasible on a personal computer; their fit took 19 minutes.

* Model: ln(median house value) on a cubic in median income and five log ratios,
  as in the paper. Before fitting, the script reproduces the paper's OLS table
  (coefficients and t-statistics, 4 decimals).
* Weights: k nearest neighbours between block-group centroids in
  longitude/latitude, row-standardized. The coordinates are rounded to 0.01
  degrees, so 12,403 block groups share a centroid with another one; such
  groups are all linked to each other (``coplanar="clique"``). ``--symmetrize``
  makes the neighbour relation symmetric, which ``method="cheb"`` requires.
* Reference: torchspreg's ``method="lu"``, which uses the exact sparse-LU
  log-determinant (as spreg's ``method="LU"``). ``--spreg`` also runs spreg.

The data (537 kB) are downloaded once from StatLib, where Pace deposited them,
checked against a SHA-256 hash, and cached in the user cache directory (or in
``--data-dir`` / ``$TORCHSPREG_DATA``). scikit-learn's copy of the same data is
used if StatLib is unreachable.

Usage
-----
python benchmarks/california.py
python benchmarks/california.py --k 8 --symmetrize --devices cpu mps
python benchmarks/california.py --models lag --methods lu --spreg
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import resource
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
import torch
from libpysal.graph import Graph

from torchspreg import PrecisionWarning, SpatialError, SpatialLag, as_operator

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
        "https://lib.stat.cmu.edu/datasets/houses.zip",
        "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7",
        "houses.zip",
    ),
    # scikit-learn's mirror (fetch_california_housing): the same values, as CSV
    # with the columns in a different order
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
# Pace & Barry (1997) OLS estimates as published with the data: (beta, t)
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
MODELS = {"lag": SpatialLag, "error": SpatialError}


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


def load_california(data_dir: str | None = None) -> pd.DataFrame:
    """The Pace & Barry (1997) California block-group data (20,640 x 9)."""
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
        return pd.DataFrame(values, columns=COLUMNS)
    raise OSError("could not download the data:\n  " + "\n  ".join(errors))


def design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """y and X (with constant) of the Pace & Barry (1997) model."""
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


def check_ols(y: np.ndarray, X: np.ndarray) -> None:
    """Reproduce the published OLS table to its 4 decimals."""
    beta, *_ = np.linalg.lstsq(X, y[:, 0], rcond=None)
    e = y[:, 0] - X @ beta
    s2 = e @ e / (X.shape[0] - X.shape[1])
    t = beta / np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    paper = np.array(PAPER_OLS)
    ok = np.allclose(beta, paper[:, 0], atol=5e-5) and np.allclose(
        t, paper[:, 1], atol=5e-5
    )
    print(f"OLS reproduces Pace & Barry (1997), 9 coefficients and t: {ok}")
    if not ok:
        for name, b, tt, (pb, pt) in zip(NAMES, beta, t, PAPER_OLS, strict=True):
            print(f"  {name:26s} {b:9.4f} ({pb:9.4f})  t {tt:9.4f} ({pt:9.4f})")
        sys.exit("data or model specification differ from the paper")


def weights(df: pd.DataFrame, k: int, symmetrize: bool) -> Graph:
    lonlat = df[["longitude", "latitude"]].to_numpy()
    g = Graph.build_knn(lonlat, k=k, coplanar="clique")
    if symmetrize:
        A = g.sparse
        g = Graph.from_sparse(((A + A.T) > 0).astype(float))
    return g.transform("r")


# ---------------------------------------------------------------------------
# fits
# ---------------------------------------------------------------------------
def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if sys.platform == "darwin" else rss / 2**20


HEADER = (
    f"  {'method':11s} {'dtype':8s} {'setup':>7s} {'fit':>8s}  {'spatial':>8s} "
    f"{'se':>8s} {'logll':>10s}   {'|d sp|/se':>9s} {'max|d b|/se':>11s}"
)


def _fit(cls, g, method, device, y, X, kw):
    dtype = torch.float32 if device == "mps" else torch.float64
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PrecisionWarning)
        t0 = time.perf_counter()
        op = as_operator(g, device=device, dtype=dtype)
        if method == "cheb" and not op.symmetrizable:
            return None
        est = cls(op, method=method, **({} if method == "lu" else kw))
        _sync(device)
        t1 = time.perf_counter()
        fit = est.fit(y, X)
        _sync(device)
        t2 = time.perf_counter()
    se = fit.std_err
    return {
        "label": f"{method} {device}",
        "dtype": str(dtype).replace("torch.", ""),
        "setup": t1 - t0,
        "fit": t2 - t1,
        "spatial": fit.spatial,
        "se": se[-1],
        "b": fit.betas[:-1, 0],
        "b_se": se[:-1],
        "logll": fit.logll,
    }


def _spreg_fit(name, g, y, X):
    import spreg

    cls = spreg.ML_Lag if name == "lag" else spreg.ML_Error
    w = g.to_W()
    t0 = time.perf_counter()
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m = cls(y, X[:, 1:], w, method="LU")
    t1 = time.perf_counter()
    return {
        "label": "spreg LU",
        "dtype": "float64",
        "setup": 0.0,
        "fit": t1 - t0,
        "spatial": float(np.squeeze(m.rho if name == "lag" else m.lam)),
        "se": float(m.std_err[-1]),
        "b": m.betas[:-1, 0],
        "logll": float(m.logll),
    }


def _print(r, ref=None):
    line = (
        f"  {r['label']:11s} {r['dtype']:8s} {r['setup']:6.2f}s {r['fit']:7.2f}s  "
        f"{r['spatial']:8.5f} {r['se']:8.5f} {r['logll']:10.2f}"
    )
    if ref is not None:
        d_sp = abs(r["spatial"] - ref["spatial"]) / ref["se"]
        d_b = np.max(np.abs(r["b"] - ref["b"]) / ref["b_se"])
        line += f"   {d_sp:9.3f} {d_b:11.3f}"
    print(line)


def run_model(name, y, X, g, methods, devices, kw, spreg_compare):
    cls = MODELS[name]
    print(f"\n{name.upper()} model (ref = lu cpu: exact sparse-LU log-determinant)")
    print(HEADER)
    ref = _fit(cls, g, "lu", "cpu", y, X, kw)
    _print(ref)
    for method in methods:
        if method == "lu":  # CPU only, and already the reference
            continue
        for device in devices:
            r = _fit(cls, g, method, device, y, X, kw)
            if r is None:
                print(f"  {method:11s} skipped: needs --symmetrize")
                break
            _print(r, ref)
    if spreg_compare:
        _print(_spreg_fit(name, g, y, X), ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, default=4, help="nearest neighbours")
    ap.add_argument("--symmetrize", action="store_true")
    ap.add_argument("--models", nargs="+", default=["lag", "error"])
    ap.add_argument("--methods", nargs="+", default=["lu", "cheb", "mc"])
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--probes", type=int, default=32)
    ap.add_argument("--order", type=int, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--spreg", action="store_true", help="also run spreg (LU)")
    args = ap.parse_args()

    df = load_california(args.data_dir)
    y, X = design(df)
    check_ols(y, X)
    t0 = time.perf_counter()
    g = weights(df, args.k, args.symmetrize)
    card = g.cardinalities.to_numpy()
    print(
        f"n = {len(df):,}, k = {X.shape[1]} regressors; W: {args.k}-NN"
        f"{' (symmetrized)' if args.symmetrize else ''}, neighbours "
        f"{card.min()}-{card.max()} (median {int(np.median(card))}), "
        f"built in {time.perf_counter() - t0:.2f}s"
    )
    kw = {"probes": args.probes}
    if args.order is not None:
        kw["order"] = args.order
    for name in args.models:
        run_model(name, y, X, g, args.methods, args.devices, kw, args.spreg)
    print(f"\npeak resident memory: {_peak_rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
