"""Raster-scale benchmark: ML spatial lag / error on an n-cell grid.

Simulates y on a rook-contiguity raster, fits with the matrix-free Chebyshev
log-determinant, and reports estimates, standard errors and wall time per
device. Optionally times spreg's ML_Lag (method="lu") at the same n for
comparison; spreg forms a dense n x n inverse for the standard errors, so this
is only feasible for small n.

Usage
-----
python benchmarks/raster_scale.py --side 1000 --devices cpu mps
python benchmarks/raster_scale.py --side 100 --spreg
"""

from __future__ import annotations

import argparse
import io
import time
import warnings
from contextlib import redirect_stdout

import numpy as np
import torch

from torchspreg import (
    PrecisionWarning,
    RasterWeights,
    SpatialError,
    SpatialLag,
    resolvent,
)


def simulate(side: int, rho: float, model: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")
    n = op.n
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    beta = np.array([1.0, 2.0, -1.0])
    eps = torch.from_numpy(rng.standard_normal(n))
    xb = torch.from_numpy(X @ beta)
    lag = model == "lag"
    y = resolvent(op, rho, xb + eps) if lag else xb + resolvent(op, rho, eps)
    return X, y.numpy().reshape(-1, 1), np.r_[beta, rho]


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run(side, rho, model, devices, probes, order, spreg_compare):
    X, y, truth = simulate(side, rho, model)
    n = y.shape[0]
    print(f"\n{model.upper()} model, {side}x{side} raster (n = {n:,}), true = {truth}")
    cls = SpatialLag if model == "lag" else SpatialError
    for device in devices:
        dtype = torch.float32 if device == "mps" else torch.float64
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PrecisionWarning)
            t0 = time.perf_counter()
            op = RasterWeights(
                np.ones((side, side), dtype=bool), "rook", device=device, dtype=dtype
            )
            est = cls(op, method="cheb", order=order, probes=probes)
            sync(device)
            t1 = time.perf_counter()
            fit = est.fit(y, X)
            sync(device)
            t2 = time.perf_counter()
        print(
            f"  {device:4s} {str(dtype).replace('torch.', ''):8s} "
            f"setup {t1 - t0:6.2f}s  fit {t2 - t1:6.2f}s  "
            f"spatial = {fit.spatial:.5f} (se {fit.std_err[-1]:.5f})  "
            f"betas = {np.round(fit.betas[:-1, 0], 4)}  "
            f"logdet bound = {fit.logdet_error_bound:.1e}"
        )
    if spreg_compare:
        import spreg
        from libpysal.graph import Graph

        g = Graph.from_sparse(op.to_scipy()).transform("r")
        sp_cls = spreg.ML_Lag if model == "lag" else spreg.ML_Error
        t0 = time.perf_counter()
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            ref = sp_cls(y, X[:, 1:], g.to_W(), method="lu")
        t1 = time.perf_counter()
        sp_val = float(np.squeeze(ref.rho if model == "lag" else ref.lam))
        print(f"  spreg lu       total {t1 - t0:6.2f}s  spatial = {sp_val:.5f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--side", type=int, default=1000)
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument("--models", nargs="+", default=["lag", "error"])
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--probes", type=int, default=32)
    ap.add_argument("--order", type=int, default=120)
    ap.add_argument("--spreg", action="store_true", help="also time spreg (small n)")
    args = ap.parse_args()
    for model in args.models:
        run(
            args.side,
            args.rho,
            model,
            args.devices,
            args.probes,
            args.order,
            args.spreg,
        )


if __name__ == "__main__":
    main()
