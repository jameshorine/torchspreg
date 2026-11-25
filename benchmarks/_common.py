"""Shared helpers for the benchmarks: isolation, environment record, JSON output.

Each configuration (model, method, device) runs in a fresh process
(``run_isolated``), so its peak memory is its own and no earlier fit affects
it. Results are written to ``benchmarks/results/<name>.json`` with a record of
the machine and package versions. The machine is identified by its CPU and GPU
model only, never by host or user name; local paths are not recorded.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import multiprocessing as mp
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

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


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
class _RusageInfoV4(ctypes.Structure):
    """``struct rusage_info_v4`` from macOS <sys/resource.h>."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
            "ri_child_user_time",
            "ri_child_system_time",
            "ri_child_pkg_idle_wkups",
            "ri_child_interrupt_wkups",
            "ri_child_pageins",
            "ri_child_elapsed_abstime",
            "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
            "ri_cpu_time_qos_default",
            "ri_cpu_time_qos_maintenance",
            "ri_cpu_time_qos_background",
            "ri_cpu_time_qos_utility",
            "ri_cpu_time_qos_legacy",
            "ri_cpu_time_qos_user_initiated",
            "ri_cpu_time_qos_user_interactive",
            "ri_billed_system_time",
            "ri_serviced_system_time",
            "ri_logical_writes",
            "ri_lifetime_max_phys_footprint",
            "ri_instructions",
            "ri_cycles",
            "ri_billed_energy",
            "ri_serviced_energy",
            "ri_interval_max_phys_footprint",
            "ri_runnable_time",
        )
    ]


def peak_memory_gib() -> float | None:
    """Peak memory of the current process, in GiB (2**30 bytes).

    macOS: the lifetime peak physical footprint, which includes the memory the
    GPU driver allocates for MPS tensors (resident memory leaves it out).
    Linux: the peak resident memory of the current program image (VmHWM;
    ``ru_maxrss`` would include the parent's peak from before ``exec``).
    Elsewhere: None. CUDA device memory is recorded separately.
    """
    if sys.platform == "darwin":
        info = _RusageInfoV4()
        libproc = ctypes.CDLL(ctypes.util.find_library("proc"))
        if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) == 0:
            return info.ri_lifetime_max_phys_footprint / 2**30
        return None
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 2**20
    return None


def cuda_peak_gib(device) -> float | None:
    """Peak CUDA memory allocated by torch in this process, in GiB."""
    import torch

    d = torch.device(device)
    if d.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(d) / 2**30


def fmt_memory(r: dict) -> str:
    mem = r.get("peak_memory_gib")
    out = "-" if mem is None else f"{mem:.2f} GiB"
    if r.get("cuda_peak_gib") is not None:
        out += f" + {r['cuda_peak_gib']:.2f} GiB on the GPU"
    return out


# ---------------------------------------------------------------------------
# devices and isolation
# ---------------------------------------------------------------------------
def device_type(device: str) -> str:
    import torch

    return torch.device(device).type


def sync(device: str) -> None:
    import torch

    d = torch.device(device)
    if d.type == "cuda":
        torch.cuda.synchronize(d)
    elif d.type == "mps":
        torch.mps.synchronize()


def _measured(fn, args, kwargs):
    out = fn(*args, **kwargs)
    out["peak_memory_gib"] = peak_memory_gib()
    return out


def run_isolated(fn, *args, **kwargs) -> dict:
    """Run ``fn(*args, **kwargs)`` in a fresh process; add its peak memory.

    A process that dies, for example killed for running out of memory, gives
    a ``{"skipped": ...}`` result instead of hanging the benchmark.
    """
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        try:
            return ex.submit(_measured, fn, args, kwargs).result()
        except BrokenProcessPool:
            return {"skipped": "fit process died (out of memory?)"}


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------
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

    for device in devices:
        d = torch.device(device)
        if d.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(d)
        if d.type == "mps" and torch.backends.mps.is_available():
            return "Apple GPU (MPS)"
    return None


def machine_slug(devices) -> str:
    """Short machine label for file names, e.g. ``apple-m2``."""
    name = cpu_name()
    gpu = gpu_name(devices)
    if gpu and "MPS" not in gpu:
        name += f" {gpu}"
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _memory_gib() -> float | None:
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

    import torchspreg

    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    # the commit describes this checkout; it identifies the code only if the
    # torchspreg the fits import is this checkout's
    from_checkout = Path(torchspreg.__file__).resolve().parent == REPO / "torchspreg"
    status = _git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    modified = bool(status) if status is not None else None
    return {
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name(devices),
        "memory_gib": _memory_gib(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_threads": torch.get_num_threads(),
        "packages": versions,
        "git_commit": _git("rev-parse", "HEAD"),
        "torchspreg_from_checkout": from_checkout,
        # True if the package or benchmark code differs from that commit
        "code_modified": modified if from_checkout else None,
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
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
    """The command that was run, without local paths (they name the user).

    The scripts' parsers use ``allow_abbrev=False``, so the private options
    can only appear spelled out, as ``--opt value`` or ``--opt=value``.
    """
    script = Path(sys.argv[0]).resolve()
    try:
        script = script.relative_to(REPO)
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
