"""The process that simulates datasets and fits configurations to them.

It sends a message at every step, so the parent always knows which fit is
running and at what stage. If it dies, or is stopped at a cap, only that fit
is lost. It runs one fit at a time and leaves thread counts alone.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import signal
import sys
import threading
import traceback
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from .._common import _scrub, cuda_peak_gib
from .data import (
    Scenario,
    build_geometry,
    load_dataset,
    make_dataset,
    probe_seeds,
    save_dataset,
)
from .design import Config
from .system import GIB, memory_gib, peak_gib, reset_peak, swap_gib

SIMULATING = "simulating data"
LOADING = "loading data"
OUT_OF_MEMORY = "out of memory"
ENDING = 60  # seconds: one that holds much more than the machine's RAM ends slowly
STARTS = 3  # times to start a process that dies before it is ready


@dataclass(frozen=True)
class Job:
    """One dataset and the configurations to fit to it, in order."""

    scenario: Scenario
    base: int
    r: int
    configs: tuple[Config, ...]
    options: dict = field(default_factory=dict)  # more arguments for the fit
    path: Path | None = None  # read the dataset here; written if it is not there


# ---------------------------------------------------------------------------
# in the worker process
# ---------------------------------------------------------------------------
# how torch (CPU, CUDA, MPS), NumPy and SciPy say that memory ran out
NO_MEMORY = (
    "out of memory",
    "not enough memory",
    "unable to allocate",
    "can't allocate",
    "cannot allocate",
    "invalid buffer size",
)


def _private(text: str) -> str:
    """The text without the home directory, which names the user."""
    escaped = str(Path.home()).replace("\\", "\\\\")  # Windows, in a repr
    return _scrub(text.replace(escaped, "~"))


def failure(e: BaseException) -> dict:
    """The outcome and message of a fit that raised."""
    text = str(e).lower()
    memory = isinstance(e, MemoryError) or any(s in text for s in NO_MEMORY)
    frames = traceback.extract_tb(e.__traceback__)
    at = f" ({Path(frames[-1].filename).name}:{frames[-1].lineno})" if frames else ""
    first = _private((str(e).strip() or "no message").splitlines()[0])[:500]
    return {
        "outcome": OUT_OF_MEMORY if memory else "error",
        "message": f"{type(e).__name__}: {first}{at}",
    }


class _Geometries:
    """The last few rasters and weights; only one of them if they are large."""

    def __init__(self):
        self._kept = OrderedDict()

    def __call__(self, s: Scenario, base: int):
        key = (s.n, s.w, s.mask, base)
        if key not in self._kept:
            while self._kept and (s.n > 10**5 or len(self._kept) >= 6):
                self._kept.popitem(last=False)
            self._kept[key] = build_geometry(s.n, s.w, s.mask, base)
        self._kept.move_to_end(key)
        return self._kept[key]


def _start_measuring(device: str) -> float | None:
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    reset_peak()
    return memory_gib(os.getpid())


def _cuda_now(device: str) -> float | None:
    if device != "cuda":
        return None
    import torch

    return torch.cuda.memory_allocated() / GIB


def _end_with(parent) -> None:
    """End this process when its parent is gone, also in the middle of a fit.

    Otherwise the fit of a run that was killed goes on, and nothing caps it.
    """
    parent.join()
    os._exit(1)


def _serve(conn, fit) -> None:
    # Ctrl-C and a closed terminal reach this process too: the parent decides
    for name in ("SIGINT", "SIGHUP"):
        if hasattr(signal, name):  # Windows has no SIGHUP
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    if parent := mp.parent_process():
        threading.Thread(target=_end_with, args=(parent,), daemon=True).start()
    # seconds, so before the clock of the first dataset starts
    import torch  # noqa: F401

    import torchspreg  # noqa: F401

    conn.send(("ready", None))
    geometry = _Geometries()
    while True:
        try:
            job = conn.recv()
            _work(conn, job, geometry, fit)
            conn.send(("idle", None))
        except (EOFError, ConnectionError):
            return  # the parent is gone


def _work(conn, job: Job, geometry, fit) -> None:
    """Simulate the job's dataset and fit each configuration to it."""
    import torch

    def stage(name: str) -> None:
        conn.send(("stage", name))

    gc.collect()  # the last dataset, before simulating the next
    writing = False
    try:
        if job.path is not None and job.path.exists():
            stage(LOADING)
            data = load_dataset(job.path, job.scenario, job.base)
        else:
            shared = geometry(job.scenario, job.base)
            data = make_dataset(job.scenario, job.base, job.r, shared)
            if job.path is not None:
                writing = True
                save_dataset(data, job.path)
    except Exception as e:  # noqa: BLE001 - every failure is a result
        out = failure(e)
        if writing and isinstance(e, OSError):  # a full disk; no fit has failed
            out = {
                "outcome": "cannot run",
                "message": f"the data could not be written: {out['message']}",
            }
        conn.send(("no data", out))
        return
    facts = {
        "data_hash": data.hash,
        "var_xb": data.var_xb,
        "torch_threads": torch.get_num_threads(),
    }
    conn.send(("data", facts | data.geometry.record))
    seeds = probe_seeds(job.scenario, job.base, job.r)
    for i, config in enumerate(job.configs):
        start = _start_measuring(config.device)
        conn.send(("started", i))
        try:
            out = fit(config, data, seeds, stage, **job.options)
        except Exception as e:  # noqa: BLE001
            out = failure(e)
            out["cuda_peak_gib"] = cuda_peak_gib(config.device)
            out["cuda_last_gib"] = _cuda_now(config.device)
        conn.send(("done", {"start_gib": start, "peak_gib": peak_gib(), **out}))


# ---------------------------------------------------------------------------
# in the parent
# ---------------------------------------------------------------------------
class StartError(RuntimeError):
    """The fit process ended before it could take a dataset."""


class Worker:
    """A worker process and what it is doing."""

    any_ready = False  # whether a process of this program has been ready

    def __init__(self, fit):
        self.n_started = 0  # fits started in this process
        self.stopped = None  # (outcome, message) when a cap stopped it
        self.current = None  # position of the running fit in the job
        # others were ready: this one was killed, or short of memory, by chance
        if any(self._launch(fit) for _ in range(STARTS if Worker.any_ready else 1)):
            Worker.any_ready = True
            return
        code = self.process.exitcode
        why = f"the fit process did not start (exit code {code})"
        if code == 1 and not Worker.any_ready:
            why += '; a script that calls run() needs `if __name__ == "__main__":`'
        raise StartError(why)

    def _launch(self, fit) -> bool:
        """Start the process; False if it ends before it is ready."""
        ctx = mp.get_context("spawn")
        self.conn, theirs = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(theirs, fit), daemon=True)
        self.process.start()
        theirs.close()  # so that its death ends our reads
        self._begin(SIMULATING)
        try:
            ready = self._starts()
        except BaseException:  # Ctrl-C
            self.close()
            raise
        if not ready:
            self.process.join(10)  # its own exit code, not that of close()
            self.close()
        return ready

    def _starts(self) -> bool:
        """Wait until the process is ready, or has ended.

        On Windows the pipe has no end if the process dies before it opens it:
        a copy of its handle stays open here.
        """
        while not self.ready(0.1):
            if not self.process.is_alive() and not self.ready(0):
                return False
        return self.receive() is not None

    def _begin(self, stage: str) -> None:
        self.stage, self.since = stage, monotonic()
        self.last_gib = self.peak_gib = self.swap_peak_gib = None

    def send(self, job: Job) -> None:
        self.current = None
        written = job.path is not None and job.path.exists()
        self._begin(LOADING if written else SIMULATING)
        with suppress(OSError):  # already dead: the next read says so
            self.conn.send(job)

    def ready(self, seconds: float) -> bool:
        """Whether there is a message, or an end, to receive."""
        try:
            return self.conn.poll(seconds)
        except OSError:  # Windows: the process is gone
            return True

    def receive(self):
        """The next message, or None if the process died."""
        try:
            kind, value = self.conn.recv()
        except (EOFError, OSError):
            return None
        if kind == "stage":
            self.stage = value
        elif kind == "started":
            self.current = value
            self.n_started += 1
            self._begin("starting")
        return kind, value

    @property
    def elapsed(self) -> float:
        return monotonic() - self.since

    def check(
        self,
        memory_cap: float | None,
        time_cap: float | None,
        data_seconds: float | None = None,
    ) -> None:
        """Read the process's memory and the swap; stop it if it is over a cap.

        ``time_cap`` is on a fit, and ``data_seconds`` on simulating or loading
        the data before the first one.
        """
        if self.stopped:
            return
        now = memory_gib(self.process.pid)
        if now is not None:
            self.last_gib = now
            self.peak_gib = max(now, self.peak_gib or 0.0)
        swap = swap_gib()
        if swap is not None:
            self.swap_peak_gib = max(swap, self.swap_peak_gib or 0.0)
        if self.current is None:
            time_cap = data_seconds if data_seconds and not self.n_started else None
        if memory_cap and now is not None and now > memory_cap:
            self.stopped = ("memory cap", f"held {now:.2f} GiB; cap {memory_cap:g} GiB")
        elif time_cap and self.elapsed > time_cap:
            self.stopped = ("time cap", f"over {time_cap:g} s")
        if self.stopped:
            self.process.kill()

    def death(self) -> dict:
        """Why the process died, as the outcome of what it was doing."""
        self.process.join(ENDING)
        code = self.process.exitcode
        if self.stopped:
            outcome, message = self.stopped
        elif code is not None and code == -getattr(signal, "SIGKILL", 9):
            outcome = OUT_OF_MEMORY
            message = "killed by the system (SIGKILL), as it does when memory runs out"
        elif code is not None and code < 0:
            outcome, message = "crashed", f"signal {signal.Signals(-code).name}"
        else:
            outcome, message = "crashed", f"exit code {code}"
        return {
            "outcome": outcome,
            "message": message,
            "last_gib": self.last_gib,
            "peak_gib": self.peak_gib,
        }

    def close(self) -> None:
        self.process.kill()
        self.process.join(ENDING)
        self.conn.close()


def can_measure_memory() -> bool:
    return sys.platform == "darwin" or sys.platform.startswith("linux")
