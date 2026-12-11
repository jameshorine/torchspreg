"""Training time of a neural spatial lag model on CPU, MPS and CUDA.

The model and data are those of the spatial-ML tutorial
(docs/source/user-guide/tutorial-spatial-ml.md), on a side x side raster with
row-standardized queen contiguity W (n = side^2):

    x1, x2 = standardized (I - 0.8 W)^{-1} z,  z ~ N(0, I)    (make_x seed 10)
    f(x) = 0.5 + sin(2 x1) + 0.5 x2^2
    y = (I - 0.5 W)^{-1} (f(x) + e),  e ~ N(0, 0.25)          (make_error seed 11)

The data are simulated on the CPU in float64 (torchspreg.dgp) and moved to the
device. An MLP 2-32-32-1 (tanh) and rho = tanh(raw) are trained by Adam
(lr 0.01) on torchspreg.nn.SpatialLagNLL with the matrix-free Chebyshev
log-determinant (method="cheb", the only exact-enough option on a GPU).

Each configuration (side, device, dtype) runs in a fresh process and trains
for --epochs epochs, the tutorial's budget (1500). It records the setup time,
the total training time (every epoch), the time of the first --warmup epochs
(kernel loading, Chebyshev moments), the median time per epoch of the rest,
the final rho and
the peak physical memory of the process (on macOS this includes MPS memory)
and, on CUDA, the peak memory torch allocated on the GPU.

Results are written to benchmarks/results/spatial-ml-devices-<machine>.json.

Usage
-----
python benchmarks/spatial_ml_devices.py --sides 40 200 1000 --devices cpu mps
"""

from __future__ import annotations

import argparse
import statistics
from time import perf_counter

from _common import (
    command_line,
    cuda_peak_gib,
    environment,
    fmt_memory,
    machine_slug,
    pin_threads,
    run_isolated,
    set_torch_threads,
    sync,
    write_json,
)

DTYPES = {
    "cpu": ("float64", "float32"),
    "mps": ("float32",),
    "cuda": ("float64", "float32"),
}


def train(side: int, device: str, dtype: str, warmup: int, epochs: int) -> dict:
    import numpy as np
    import torch

    from torchspreg import RasterWeights, dgp
    from torchspreg.nn import SpatialLagNLL

    set_torch_threads()
    dt = getattr(torch, dtype)
    op = RasterWeights(np.ones((side, side), dtype=bool), contiguity="queen")
    n = op.n
    z = dgp.make_x(10, n, mu=[0, 0], varu=[1, 1], method="normal")
    s = dgp.dgp_errproc(z, op, lam=0.8)
    x = (s - s.mean(0)) / s.std(0)
    f = 0.5 + torch.sin(2 * x[:, 0]) + 0.5 * x[:, 1] ** 2
    y = dgp.dgp_lag(dgp.make_error(11, n, varu=0.25), f[:, None], op, rho=0.5)

    x, y = x.to(device, dt), y.to(device, dt)
    t0 = perf_counter()
    nll = SpatialLagNLL(op, method="cheb", device=device, dtype=dt)
    sync(device)
    setup = perf_counter() - t0
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    ).to(device, dt)
    raw = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([*net.parameters(), raw], lr=1e-2)

    def step():
        opt.zero_grad()
        loss = nll(y, net(x), torch.tanh(raw))
        loss.backward()
        opt.step()
        return loss

    sync(device)
    t_train = t0 = perf_counter()
    for _ in range(warmup):
        step()
    sync(device)
    first = perf_counter() - t0
    times = []
    for _ in range(epochs - warmup):
        t0 = perf_counter()
        step()
        sync(device)
        times.append(perf_counter() - t0)
    train_s = perf_counter() - t_train
    return {
        "side": side,
        "n": n,
        "device": device,
        "dtype": dtype,
        "setup_s": setup,
        "train_s": train_s,
        "total_s": setup + train_s,
        "warmup_s": first,
        "epoch_median_s": statistics.median(times),
        "epoch_times_s": times,
        "rho": float(torch.tanh(raw.detach())),
        "cuda_peak_gib": cuda_peak_gib(device),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--sides", type=int, nargs="+", default=[40, 200, 1000])
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1500, help="epochs in all")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    if args.epochs <= args.warmup:
        ap.error("--epochs must exceed --warmup")

    threads = pin_threads(args.threads)
    results = []
    for side in args.sides:
        for device in args.devices:
            for dtype in DTYPES[device]:
                r = run_isolated(train, side, device, dtype, args.warmup, args.epochs)
                r.setdefault("side", side)
                r.setdefault("device", device)
                r.setdefault("dtype", dtype)
                results.append(r)
                if "skipped" in r:
                    print(f"{side}x{side} {device} {dtype}: {r['skipped']}")
                    continue
                print(
                    f"{side}x{side} {device:>3} {dtype}: "
                    f"{1e3 * r['epoch_median_s']:.1f} ms/epoch, "
                    f"total {r['total_s']:.1f} s, setup {r['setup_s']:.2f} s, "
                    f"warm-up {r['warmup_s']:.2f} s, rho {r['rho']:.3f}, "
                    f"peak {fmt_memory(r)}"
                )
    path = write_json(
        f"spatial-ml-devices-{machine_slug(args.devices)}",
        {
            "benchmark": "spatial_ml_devices",
            "command": command_line(),
            "environment": environment(args.devices),
            "threads": threads,
            "design": {
                "weights": "queen contiguity, row-standardized",
                "f": "0.5 + sin(2 x1) + 0.5 x2^2",
                "rho": 0.5,
                "sigma2": 0.25,
                "model": "MLP 2-32-32-1 tanh + rho = tanh(raw), Adam lr 0.01",
                "logdet": "cheb",
                "epochs": args.epochs,
                "warmup_epochs": args.warmup,
                "timed_epochs": args.epochs - args.warmup,
            },
            "results": results,
        },
        args.output,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
