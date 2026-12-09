"""CUDA checks for the Colab validation notebook (#228).

Run from a torchspreg checkout with the environment's Python::

    python notebooks/colab_cuda_checks.py env --out results/env.json
    python notebooks/colab_cuda_checks.py precision --out results/precision.json
    python notebooks/colab_cuda_checks.py nn --out results/nn.json
    python notebooks/colab_cuda_checks.py memory --out results/memory.json

``--device`` defaults to ``cuda``.

Each command prints a Markdown table and writes JSON. Correctness and memory
only: no timing is recorded, because Colab GPUs and CPUs are shared (#126).
"""

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

RHO = 0.7
TOL_SE = 0.25  # design.md, Accuracy: approximate methods within 0.25 SE


def _dtypes(device: str) -> list[str]:
    return ["float32"] if torch.device(device).type == "mps" else ["float32", "float64"]


def _raster(side: int):
    from torchspreg import RasterWeights

    return RasterWeights(np.ones((side, side), dtype=bool), contiguity="rook")


def _data(side: int, model: str):
    from raster_scale import simulate

    X, y, W = simulate(side, RHO, model)
    return X[:, 1:], y, W


def _fit(model: str, y, x, w, **kw):
    import torchspreg

    cls = torchspreg.ML_Lag if model == "lag" else torchspreg.ML_Error
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PrecisionWarning (float32), spreg/scipy
        return cls(y, x, w, **kw)


def _table(rows: list[dict], cols: dict) -> str:
    """Markdown table; ``cols`` maps each header to a row formatter."""
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(r) for f in cols.values()) + " |" for r in rows]
    return "\n".join(lines)


def _gib(v) -> str:
    return "—" if v is None else f"{v:.2f}"


def _ok(r) -> str:
    return "pass" if r["ok"] else "FAIL"


def _write(out: str, payload: dict, cols: dict) -> None:
    """Save numeric rows plus the formatted table (printed and saved as ``table``)."""
    payload["table"] = _table(payload["rows"], cols)
    print("\n" + payload["table"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def cmd_env(args) -> None:
    from _common import environment

    env = environment([args.device])
    env["torch_cuda"] = torch.version.cuda
    env["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env["cuda_device"] = {
            "name": p.name,
            "memory_gib": p.total_memory / 2**30,
            "capability": f"{p.major}.{p.minor}",
        }
    try:
        env["nvidia_smi"] = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        env["nvidia_smi"] = None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(env, indent=2, default=str) + "\n")
    keys = (
        "gpu",
        "cuda_device",
        "nvidia_smi",
        "torch_cuda",
        "python",
        "cpu",
        "cpu_count",
        "memory_gib",
        "git_commit",
        "torchspreg_from_checkout",
    )
    print(
        json.dumps(
            {k: env.get(k) for k in keys} | {"torch": torch.__version__},
            indent=2,
            default=str,
        )
    )


def cmd_precision(args) -> None:
    """cheb and mc on the device, float32 and float64, against CPU float64."""
    rows = []
    for side in args.sides:
        for model in ("lag", "error"):
            x, y, W = _data(side, model)
            n = y.shape[0]
            if n <= 100_000:
                ref_label, ref = "lu, CPU float64", _fit(model, y, x, W, method="lu")
            else:
                ref_label = "cheb, CPU float64"
                ref = _fit(model, y, x, _raster(side), method="cheb", device="cpu")
            b_ref, se_ref = ref.betas.ravel(), ref.std_err.ravel()
            for method in ("cheb", "mc"):
                for dt in _dtypes(args.device):
                    r = _fit(
                        model,
                        y,
                        x,
                        _raster(side),
                        method=method,
                        device=args.device,
                        dtype=getattr(torch, dt),
                    )
                    d = float(np.max(np.abs(r.betas.ravel() - b_ref) / se_ref))
                    rows.append(
                        {
                            "n": n,
                            "model": model,
                            "method": method,
                            "dtype": dt,
                            "reference": ref_label,
                            "spatial": float(r.betas.ravel()[-1]),
                            "max_diff_se": d,
                            "ok": d <= TOL_SE,
                        }
                    )
                    print(rows[-1], flush=True)
    cols = {
        "n": lambda r: f"{r['n']:,}",
        "model": lambda r: r["model"],
        "method": lambda r: r["method"],
        "dtype": lambda r: r["dtype"],
        "reference": lambda r: r["reference"],
        "spatial": lambda r: f"{r['spatial']:.5f}",
        "max |diff| / SE": lambda r: f"{r['max_diff_se']:.3f}",
        "ok": _ok,
    }
    _write(args.out, {"device": args.device, "tol_se": TOL_SE, "rows": rows}, cols)


def cmd_nn(args) -> None:
    """Impacts and a torchspreg.nn training loop on the device."""
    from torchspreg.nn import SpatialLagNLL

    rows = []
    x, y, _ = _data(args.side, "lag")
    for dt in _dtypes(args.device):
        dtype = getattr(torch, dt)
        cpu = _fit(
            "lag",
            y,
            x,
            _raster(args.side),
            method="cheb",
            device="cpu",
            spat_impacts="simple",
        )
        dev = _fit(
            "lag",
            y,
            x,
            _raster(args.side),
            method="cheb",
            device=args.device,
            dtype=dtype,
            spat_impacts="simple",
        )
        a = np.asarray(cpu.sp_multipliers["simple"], dtype=float)
        b = np.asarray(dev.sp_multipliers["simple"], dtype=float)
        rel = float(np.max(np.abs(b - a) / np.abs(a)))
        tol = 1e-3 if dt == "float32" else 1e-6
        rows.append(
            {
                "check": "impacts",
                "dtype": dt,
                "max_rel_diff": rel,
                "tolerance": tol,
                "ok": rel <= tol,
            }
        )

        op = _raster(args.side).to(args.device, dtype)
        Y = torch.as_tensor(y, dtype=dtype, device=args.device)
        X = torch.as_tensor(
            np.column_stack([np.ones(len(x)), x]), dtype=dtype, device=args.device
        )
        nll = SpatialLagNLL(op, method="cheb", device=args.device, dtype=dtype)
        lin = torch.nn.Linear(X.shape[1], 1, bias=False).to(args.device, dtype)
        torch.nn.init.zeros_(lin.weight)
        r = torch.zeros((), dtype=dtype, device=args.device, requires_grad=True)
        opt = torch.optim.Adam([*lin.parameters(), r], lr=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(args.epochs):
                opt.zero_grad()
                loss = nll(Y, lin(X), torch.tanh(r))
                loss.backward()
                opt.step()
        rho_gd = float(torch.tanh(r).detach())
        rho_ml = float(np.ravel(dev.rho)[0])
        rows.append(
            {
                "check": "nn",
                "dtype": dt,
                "epochs": args.epochs,
                "rho_nn": rho_gd,
                "rho_ml": rho_ml,
                "tolerance": 1e-2,
                "ok": abs(rho_gd - rho_ml) <= 1e-2,
            }
        )
        print(rows[-2], rows[-1], sep="\n", flush=True)

    def label(r):
        if r["check"] == "impacts":
            return "impacts (simple) vs CPU float64"
        return f"nn: Adam, {r['epochs']} epochs, rho vs ML_Lag"

    def value(r):
        if r["check"] == "impacts":
            return f"max rel. diff {r['max_rel_diff']:.1e}"
        return f"{r['rho_nn']:.5f} vs {r['rho_ml']:.5f}"

    cols = {
        "check": label,
        "dtype": lambda r: r["dtype"],
        "value": value,
        "tolerance": lambda r: f"{r['tolerance']:.0e}",
        "ok": _ok,
    }
    _write(args.out, {"device": args.device, "side": args.side, "rows": rows}, cols)


def memory_fit(x, y, side, device, dtype):
    """One cheb lag fit in a fresh process (run by benchmarks/_common.run_isolated)."""
    from _common import cuda_peak_gib

    r = _fit(
        "lag",
        y,
        x,
        _raster(side),
        method="cheb",
        device=device,
        dtype=getattr(torch, dtype),
    )
    return {
        "spatial": float(r.betas.ravel()[-1]),
        "cuda_peak_gib": cuda_peak_gib(device),
    }


def cmd_memory(args) -> None:
    """Peak memory of one cheb lag fit per (n, dtype); memory, not timing."""
    from _common import run_isolated

    rows = []
    for side in args.sides:
        x, y, _ = _data(side, "lag")
        for dt in _dtypes(args.device):
            out = run_isolated(memory_fit, x, y, side, args.device, dt)
            gpu, host = out.get("cuda_peak_gib"), out.get("peak_memory_gib")
            rows.append(
                {
                    "n": int(y.shape[0]),
                    "dtype": dt,
                    "device_peak_gib": gpu,
                    "host_peak_gib": host or None,
                    "spatial": out.get("spatial"),
                    "note": out.get("skipped", ""),
                }
            )
            print(rows[-1], flush=True)
    cols = {
        "n": lambda r: f"{r['n']:,}",
        "dtype": lambda r: r["dtype"],
        "device peak (GiB)": lambda r: _gib(r["device_peak_gib"]),
        "host peak (GiB)": lambda r: _gib(r["host_peak_gib"]),
        "spatial": lambda r: "—" if r["spatial"] is None else f"{r['spatial']:.5f}",
        "note": lambda r: r["note"],
    }
    _write(args.out, {"device": args.device, "rows": rows}, cols)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("env", cmd_env),
        ("precision", cmd_precision),
        ("nn", cmd_nn),
        ("memory", cmd_memory),
    ):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--device", default="cuda")
        p.add_argument("--out", required=True)
    sub.choices["precision"].add_argument(
        "--sides", type=int, nargs="+", default=[100, 1000]
    )
    sub.choices["nn"].add_argument("--side", type=int, default=100)
    sub.choices["nn"].add_argument("--epochs", type=int, default=600)
    sub.choices["memory"].add_argument(
        "--sides", type=int, nargs="+", default=[1000, 3162]
    )
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
