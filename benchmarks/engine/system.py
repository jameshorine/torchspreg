"""The system a fit ran on: hardware, versions, and the memory of processes."""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
import re
import subprocess
import sys
import time
from contextlib import suppress
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from .._common import _RusageInfoV4, environment, machine_slug

GIB = 2**30


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _libproc():
    return ctypes.CDLL(ctypes.util.find_library("proc"))


def _rusage(pid: int):
    info = _RusageInfoV4()
    if _libproc().proc_pid_rusage(pid, 4, ctypes.byref(info)) == 0:
        return info
    return None


def _status(pid: int, field: str) -> float | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    found = re.search(rf"^{field}:\s+(\d+) kB", text, re.MULTILINE)
    return int(found[1]) / 2**20 if found else None


def memory_gib(pid: int) -> float | None:
    """Memory a process holds now, in RAM or swapped out.

    macOS: its footprint, MPS included. Linux: resident and swapped pages.
    """
    if sys.platform == "darwin":
        info = _rusage(pid)
        return info.ri_phys_footprint / GIB if info else None
    if sys.platform.startswith("linux"):
        resident = _status(pid, "VmRSS")
        return resident and resident + (_status(pid, "VmSwap") or 0.0)
    return None


def reset_peak() -> None:
    """Start a new peak for :func:`peak_gib` in this process."""
    if sys.platform == "darwin":
        _libproc().proc_reset_footprint_interval(os.getpid())
    elif sys.platform.startswith("linux"):
        # not allowed in some containers: the peak is then the lifetime's
        with suppress(OSError):
            Path("/proc/self/clear_refs").write_text("5")


def peak_gib() -> float | None:
    """Peak memory of this process since :func:`reset_peak`."""
    if sys.platform == "darwin":
        info = _rusage(os.getpid())
        return info.ri_interval_max_phys_footprint / GIB if info else None
    if sys.platform.startswith("linux"):
        return _status(os.getpid(), "VmHWM")
    return None


@lru_cache(maxsize=1)
def _libc():
    return ctypes.CDLL(None)


class _SwapUsage(ctypes.Structure):
    """``struct xsw_usage`` from macOS <sys/sysctl.h>."""

    _fields_ = [
        ("total", ctypes.c_uint64),
        ("available", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
        ("page_size", ctypes.c_uint32),
        ("encrypted", ctypes.c_int32),
    ]


def _meminfo() -> dict[str, int]:
    """Linux: ``/proc/meminfo`` in kB; empty if it cannot be read."""
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return {}
    return {m[1]: int(m[2]) for m in re.finditer(r"(\w+):\s+(\d+) kB", text)}


def swap_gib() -> float | None:
    """Swap in use on the machine; microseconds, so a timed fit can be followed."""
    if sys.platform == "darwin":
        usage, size = _SwapUsage(), ctypes.c_size_t(ctypes.sizeof(_SwapUsage))
        into = ctypes.byref(usage), ctypes.byref(size)
        if _libc().sysctlbyname(b"vm.swapusage", *into, None, 0) == 0:
            return usage.used / GIB
    elif sys.platform.startswith("linux"):
        kb = _meminfo()
        if "SwapTotal" in kb:
            return (kb["SwapTotal"] - kb["SwapFree"]) / 2**20
    return None


def _run(*args) -> str | None:
    try:
        return subprocess.run(
            args, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def free_memory() -> dict:
    """Memory available to new processes and swap in use, in GiB."""
    out = {"available_gib": None, "swap_used_gib": swap_gib()}
    if sys.platform == "darwin":
        text = _run("vm_stat") or ""
        page = re.search(r"page size of (\d+)", text)
        pages = [
            int(m[1])
            for name in ("free", "inactive", "speculative")
            if (m := re.search(rf"Pages {name}:\s+(\d+)", text))
        ]
        if page and pages:
            out["available_gib"] = sum(pages) * int(page[1]) / GIB
    elif sys.platform.startswith("linux"):
        kb = _meminfo()
        if "MemAvailable" in kb:
            out["available_gib"] = kb["MemAvailable"] / 2**20
    return out


class FreeMemory:
    """:func:`free_memory`, read at most once a second."""

    def __init__(self):
        self._at, self._value = -1.0, {}

    def __call__(self) -> dict:
        if time.monotonic() - self._at > 1.0 or not self._value:
            self._at, self._value = time.monotonic(), free_memory()
        return self._value


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------
def _gpus() -> list[dict]:
    """Name, memory and driver of each GPU torch can use here."""
    import torch

    out = []
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        driver = _run(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
        )
        out.append(
            {
                "device": "cuda",
                "name": p.name,
                "memory_gib": p.total_memory / GIB,
                "driver": driver.splitlines()[0] if driver else None,
            }
        )
    if torch.backends.mps.is_available():
        out.append(
            {
                "device": "mps",
                "name": "Apple GPU (MPS)",
                # shared with the CPU; what Metal recommends using at most
                "memory_gib": torch.mps.recommended_max_memory() / GIB,
                "driver": "part of macOS",
            }
        )
    return out


def available_devices() -> dict[str, str | None]:
    """Each device and why this machine cannot use it (None: it can)."""
    import torch

    return {
        "cpu": None,
        "cuda": None if torch.cuda.is_available() else "no CUDA device here",
        "mps": None if torch.backends.mps.is_available() else "no MPS device here",
    }


def has_spreg() -> bool:
    """Whether spreg, which is optional, is installed."""
    try:
        return bool(metadata.version("spreg"))
    except metadata.PackageNotFoundError:
        return False


def code_fingerprint() -> str:
    """SHA-256 of the package's and the engine's source, tests left out.

    It names the code that runs, whether or not it is committed.
    """
    import torchspreg

    engine = Path(__file__).parent
    h = hashlib.sha256((engine.parent / "_common.py").read_bytes())
    for root in (Path(torchspreg.__file__).parent, engine):
        # names below the root: wherever it is, the same code is the same
        names = (p.relative_to(root).as_posix() for p in root.rglob("*.py"))
        for name in sorted(n for n in names if "tests" not in n.split("/")):
            h.update(name.encode())
            h.update((root / name).read_bytes())
    return h.hexdigest()[:16]


def system() -> dict:
    """Hardware, operating system and versions, for the record of a run."""
    devices = ["cuda", "mps"]  # name whichever is here, used or not
    return {
        **environment(devices),
        "machine": machine_slug(devices),
        "gpus": _gpus(),
        "code_fingerprint": code_fingerprint(),
        **free_memory(),
    }
