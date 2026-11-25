"""Shared helpers for the benchmarks: isolation, environment record, JSON output.

Every fit runs in a fresh process (``run_isolated``), so its peak memory is its
own and a slow or memory-hungry fit cannot affect the next one. Results are
written to ``benchmarks/results/<name>.json`` together with a record of the
machine and package versions. The machine is identified by its CPU (and GPU)
model only, never by host or user name.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

try:
    import resource
except ImportError:  # Windows
    resource = None

REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO / "benchmarks" / "results"
# torchspreg itself is identified by the git commit: an editable install's
# version string is fixed when it is installed and goes stale
PACKAGES = ("torch", "numpy", "scipy", "pandas", "libpysal", "spreg")
# what can change a result: the package, the benchmark scripts, the build file
CODE_PATHS = (
    "torchspreg",
    "benchmarks",
    "pyproject.toml",
    ":(exclude)benchmarks/results",
    ":(exclude)*.md",
)


def peak_rss_gb() -> float | None:
    """Peak resident memory of the current process, in GiB."""
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if sys.platform == "darwin" else rss / 2**20


def sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _measured(fn, args, kwargs):
    out = fn(*args, **kwargs)
    out["peak_rss_gb"] = peak_rss_gb()
    return out


def run_isolated(fn, *args, **kwargs) -> dict:
    """Run ``fn(*args, **kwargs)`` in a fresh process; add its peak memory."""
    with mp.get_context("spawn").Pool(1) as pool:
        return pool.apply(_measured, (fn, args, kwargs))


def cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def gpu_name(devices) -> str | None:
    import torch

    if "cuda" in devices and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if "mps" in devices and torch.backends.mps.is_available():
        return "Apple GPU (MPS)"
    return None


def machine_slug(devices) -> str:
    """Short machine label for file names, e.g. ``apple-m2``."""
    name = cpu_name()
    gpu = gpu_name(devices)
    if gpu and "MPS" not in gpu:
        name += f" {gpu}"
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _memory_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        return None


def _git(*args) -> str | None:
    try:
        return subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(devices) -> dict:
    import torch

    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    status = _git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    return {
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name(devices),
        "memory_gb": _memory_gb(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_threads": torch.get_num_threads(),
        "packages": versions,
        "git_commit": _git("rev-parse", "HEAD"),
        # True if the package or benchmark code differs from that commit
        "code_modified": bool(status) if status is not None else None,
    }


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(name: str, payload: dict, output: str | None = None) -> Path:
    """Write ``payload`` (plus a timestamp) to ``results/<name>.json``."""
    path = Path(output) if output else RESULTS_DIR / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **payload,
    }
    path.write_text(json.dumps(payload, indent=2, default=_jsonable) + "\n")
    return path


def command_line(private=("--data-dir", "--output")) -> str:
    """The command that was run, without local paths (they name the user)."""
    script = Path(sys.argv[0]).resolve()
    try:
        script = script.relative_to(Path(__file__).resolve().parent.parent)
    except ValueError:
        script = Path(script.name)
    args, skip = [], False
    for a in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if a in private:
            skip = True
            continue
        if a.split("=", 1)[0] in private:
            continue
        args.append(a)
    return " ".join(["python", script.as_posix(), *args])
