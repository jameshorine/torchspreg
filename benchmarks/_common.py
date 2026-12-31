"""Shared helpers for the benchmarks: isolation, timing, statistics, checks, output.

Each configuration (model, method, device) runs in a fresh process
(``run_isolated``), so its peak memory is its own and no earlier fit affects
it. Within that process ``time_fit`` times one cold fit (the first in the
process), discards ``warmup`` fits and keeps ``repeats`` timed fits,
synchronizing the device before every timer start and stop. ``summarize``
gives the median, IQR and a bootstrap 95% CI of the median; every raw sample
is kept. ``pin_threads`` fixes the thread count of every math library before
the fit processes start. ``check_equivalence`` compares each fit with its
reference; a failure makes the script exit non-zero after writing its JSON.

Results are written to ``benchmarks/results/<name>.json`` with a record of
the machine, its BLAS/LAPACK builds, thread settings and package versions. The
machine is identified by its CPU and GPU model only, never by host or user
name; local paths are not recorded.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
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
from time import perf_counter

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
# simulated data
# ---------------------------------------------------------------------------
BETA = np.array([1.0, 2.0, -1.0])


def beta_for(k: int) -> np.ndarray:
    """(1, 2, -1, 2, -1, ...): the intercept, then k slopes."""
    return np.concatenate([[1.0], np.resize(BETA[1:], k)])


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
# threads
# ---------------------------------------------------------------------------
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def pin_threads(n: int | None = None) -> dict:
    """Fix the thread count of every math library in the fit processes.

    Sets the ``THREAD_VARS`` in ``os.environ`` (``n`` defaults to
    ``os.cpu_count()``). Call it before the first ``run_isolated``: the fit
    processes inherit the environment, and their libraries read it when they
    load; the calling process's own libraries, already loaded, keep theirs.
    ``n = 1`` is the single-thread mode: spreg's sparse code is mostly
    single-threaded. Returns the settings.
    """
    n = int(n if n is not None else (os.cpu_count() or 1))
    if n < 1:
        raise ValueError("threads must be at least 1")
    for var in THREAD_VARS:
        os.environ[var] = str(n)
    return {"threads": n, **{var: os.environ[var] for var in THREAD_VARS}}


def set_torch_threads() -> dict:
    """Give torch the thread count ``pin_threads`` set; call it in each fit."""
    import torch

    n = os.environ.get("OMP_NUM_THREADS")
    if n is not None:
        torch.set_num_threads(int(n))
    return {
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def thread_settings() -> dict:
    """The thread variables of this process's environment."""
    return {var: os.environ.get(var) for var in THREAD_VARS}


def threadpools() -> list | None:
    """The thread pools loaded in this process and their sizes (threadpoolctl)."""
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return None
    keep = ("user_api", "internal_api", "num_threads", "prefix", "version")
    return [{k: p.get(k) for k in keep} for p in threadpool_info()]


# ---------------------------------------------------------------------------
# devices and isolation
# ---------------------------------------------------------------------------
def device_type(device: str) -> str:
    import torch

    return torch.device(device).type


def sync(device: str) -> None:
    """Wait for the device's queued work (nothing to wait for without torch)."""
    if "torch" not in sys.modules:  # e.g. a spreg fit: do not load torch
        return
    import torch

    d = torch.device(device)
    if d.type == "cuda":
        torch.cuda.synchronize(d)
    elif d.type == "mps":
        torch.mps.synchronize()


def _measured(fn, args, kwargs):
    out = fn(*args, **kwargs)
    out["peak_memory_gib"] = peak_memory_gib()
    out["thread_env"] = thread_settings()
    out["threadpools"] = threadpools()
    return out


def run_isolated(fn, *args, **kwargs) -> dict:
    """Run ``fn(*args, **kwargs)`` in a fresh process; add its peak memory.

    Also records the process's thread variables and loaded thread pools. A
    process that dies, for example killed for running out of memory, gives a
    ``{"skipped": ...}`` result instead of hanging the benchmark.
    """
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        try:
            return ex.submit(_measured, fn, args, kwargs).result()
        except BrokenProcessPool:
            return {"skipped": "fit process died (out of memory?)"}


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------
class NotApplicable(Exception):  # noqa: N818 - a reason to skip, not an error
    """Raised by a ``time_fit`` setup that cannot run its configuration."""


def time_fit(setup, fit, device: str, warmup: int = 2, repeats: int = 30) -> dict:
    """Time ``fit(setup())``: one cold run, ``warmup`` discarded, ``repeats`` kept.

    ``setup()`` builds what the fit needs (for torchspreg, the weights
    operator and the estimator) and returns it, or is None; ``fit(state)``
    fits and returns the result. Both are timed. The cold run is the first in
    the process (imports excluded), so it carries one-off costs such as
    loading GPU kernels, which the warm-up runs then absorb. The device is
    synchronized before every timer start and stop; garbage is collected
    before each run, outside the timers, and the previous run's result is
    released first, so runs do not add up in memory.

    Returns the cold time, the raw samples of the kept runs (total, setup and
    fit), their ``summarize`` (``stats`` for the totals) and the last run's
    ``result``.
    """
    if warmup < 0 or repeats < 0:
        raise ValueError("warmup and repeats must be non-negative")
    setup_s, fit_s = [], []
    state = result = None
    for _ in range(1 + warmup + repeats):
        state = result = None
        gc.collect()
        sync(device)
        t0 = perf_counter()
        state = setup() if setup is not None else None
        sync(device)
        t1 = perf_counter()
        result = fit(state)
        sync(device)
        t2 = perf_counter()
        setup_s.append(t1 - t0)
        fit_s.append(t2 - t1)
    kept = slice(1 + warmup, None)
    total = [s + f for s, f in zip(setup_s, fit_s, strict=True)]
    return {
        "cold_s": total[0],
        "cold_setup_s": setup_s[0],
        "cold_fit_s": fit_s[0],
        "warmup": warmup,
        "repeats": repeats,
        "samples_s": total[kept],
        "fit_samples_s": fit_s[kept],
        "setup_samples_s": setup_s[kept],
        "stats": summarize(total[kept]),
        "fit_stats": summarize(fit_s[kept]),
        "setup_stats": summarize(setup_s[kept]),
        "result": result,
    }


def timing_record(t: dict) -> dict:
    """``time_fit``'s output without the fit result, for the JSON."""
    return {k: v for k, v in t.items() if k != "result"}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def summarize(samples) -> dict:
    """Median, quartiles, IQR, mean, range and a bootstrap 95% CI of the median.

    Quartiles use numpy's default (linear) interpolation. The CI is the
    percentile interval of ``BOOTSTRAP_RESAMPLES`` medians of resamples drawn
    with a fixed seed, so the same samples always give the same interval.
    """
    x = np.asarray(samples, dtype=float).ravel()
    keys = ("median", "q25", "q75", "iqr", "mean", "min", "max", "ci95_median")
    if x.size == 0:
        return {"n": 0, **dict.fromkeys(keys)}
    q25, med, q75 = np.percentile(x, [25, 50, 75])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, x.size, size=(BOOTSTRAP_RESAMPLES, x.size))
    lo, hi = np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])
    return {
        "n": int(x.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(x.mean()),
        "min": float(x.min()),
        "max": float(x.max()),
        "ci95_median": [float(lo), float(hi)],
    }


def geometric_mean(ratios) -> float | None:
    """Geometric mean of positive ratios (None if there are none)."""
    r = np.asarray([v for v in ratios if v is not None], dtype=float)
    if r.size == 0:
        return None
    if np.any(r <= 0) or not np.all(np.isfinite(r)):
        raise ValueError("ratios must be positive and finite")
    return float(np.exp(np.mean(np.log(r))))


def fmt_time(stats: dict | None) -> str:
    """``median [IQR]`` in seconds, 18 characters wide."""
    if not stats or stats.get("median") is None:
        return f"{'-':>8s} {'':9s}"
    return f"{stats['median']:7.3f}s [{stats['iqr']:7.3f}]"


def speedups(results, baseline: str = "spreg LU", keys=("model",)) -> dict | None:
    """Ratios of median times, baseline / torchspreg, and their geometric mean.

    Every result whose ``method`` is the baseline is paired with each
    torchspreg result that has the same ``keys`` (the model). Times are
    totals: for torchspreg, building the weights operator and the estimator
    plus the fit; for spreg, the fit (its weights object is built untimed).
    """
    ok = [r for r in results if "skipped" not in r and r.get("stats")]
    ratios = []
    for base in (r for r in ok if r["method"] == baseline):
        for r in ok:
            if r["method"] == baseline or any(r[k] != base[k] for k in keys):
                continue
            ratios.append(
                {
                    **{k: r[k] for k in keys},
                    "label": r["label"],
                    "baseline_median_s": base["stats"]["median"],
                    "median_s": r["stats"]["median"],
                    "ratio": base["stats"]["median"] / r["stats"]["median"],
                }
            )
    if not ratios:
        return None
    labels = sorted({r["label"] for r in ratios})
    return {
        "definition": (
            f"median time of {baseline} / median time of torchspreg (setup + "
            "fit), for the same model; geometric mean over the ratios"
        ),
        "baseline": baseline,
        "ratios": ratios,
        "geometric_mean": geometric_mean(r["ratio"] for r in ratios),
        "geometric_mean_by_label": {
            lab: geometric_mean(r["ratio"] for r in ratios if r["label"] == lab)
            for lab in labels
        },
    }


def print_speedups(s: dict | None) -> None:
    if s is None:
        return
    print(f"\nspeedup over {s['baseline']} (ratio of median times)")
    for r in s["ratios"]:
        print(f"  {r['model']:6s} {r['label']:10s} {r['ratio']:9.1f}x")
    print(f"  geometric mean {s['geometric_mean']:.1f}x")


# ---------------------------------------------------------------------------
# equivalence
# ---------------------------------------------------------------------------
EXACT_SPATIAL_ABS = 1e-6
EXACT_REL = 1e-6
APPROX_SE = 0.25
EQUIVALENCE_RULES = {
    "exact": (
        f"spatial parameter within {EXACT_SPATIAL_ABS:g} absolute; every beta "
        f"and the log-likelihood within {EXACT_REL:g} relative"
    ),
    "approximate": (
        f"spatial parameter and every beta within {APPROX_SE:g} of the "
        "reference's standard errors"
    ),
}
# both libraries maximize the concentrated likelihood with the same search
OPTIMIZER = {
    "torchspreg": (
        "scipy.optimize.minimize_scalar(method='bounded') (Brent), bounds "
        "(-1, 1), xatol = epsilon = 1e-7"
    ),
    "spreg": (
        "scipy.optimize.minimize_scalar(method='bounded') (Brent), bounds "
        "(-1, 1), xatol = epsilon = 1e-7 (method='LU')"
    ),
}


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = np.maximum(np.abs(b), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b) / scale))


def check_equivalence(result: dict, reference: dict, kind: str = "exact") -> dict:
    """Does ``result`` estimate what ``reference`` does? See ``passed``.

    ``"exact"`` (spreg LU against torchspreg ``"lu"``): the spatial parameter
    within 1e-6 absolute, every beta and the log-likelihood within 1e-6
    relative. ``"approximate"`` (``"cheb"``/``"mc"`` against ``"lu"``): the
    spatial parameter and every beta within 0.25 of the reference's standard
    errors. A NaN estimate fails.
    """
    sp, sp_ref = float(result["spatial"]), float(reference["spatial"])
    b = np.asarray(result["betas"], dtype=float).ravel()
    b_ref = np.asarray(reference["betas"], dtype=float).ravel()
    out = {"kind": kind, "reference": reference.get("label")}
    if b.shape != b_ref.shape:
        return {**out, "passed": False, "reason": "betas differ in length"}
    if kind == "exact":
        out |= {
            "tolerance": {
                "spatial_abs": EXACT_SPATIAL_ABS,
                "betas_rel": EXACT_REL,
                "logll_rel": EXACT_REL,
            },
            "d_spatial": abs(sp - sp_ref),
            "max_rel_d_beta": _rel(b, b_ref),
            "rel_d_logll": _rel(result["logll"], reference["logll"]),
        }
        out["passed"] = bool(
            out["d_spatial"] <= EXACT_SPATIAL_ABS
            and out["max_rel_d_beta"] <= EXACT_REL
            and out["rel_d_logll"] <= EXACT_REL
        )
    elif kind == "approximate":
        se = np.asarray(reference["std_err"], dtype=float).ravel()
        out |= {
            "tolerance": {"in_reference_se": APPROX_SE},
            "d_spatial_in_se": abs(sp - sp_ref) / float(reference["se_spatial"]),
            "max_d_beta_in_se": float(np.max(np.abs(b - b_ref) / se)),
        }
        out["passed"] = bool(
            out["d_spatial_in_se"] <= APPROX_SE and out["max_d_beta_in_se"] <= APPROX_SE
        )
    else:
        raise ValueError(f"kind must be 'exact' or 'approximate', not {kind!r}")
    return out


def fmt_check(r: dict) -> str:
    eq = r.get("equivalence")
    if eq is None:
        return "  -  "
    return " ok  " if eq["passed"] else "FAIL "


def equivalence_failures(results) -> list[str]:
    """``model label`` (and n, k when present) of each failed equivalence check."""
    return [
        " ".join(
            str(x)
            for x in (
                r.get("model", ""),
                r.get("label", ""),
                f"n = {r['n']:,}" if "n" in r else "",
                f"k = {r['k']}" if "k" in r else "",
            )
            if x
        )
        for r in results
        if r.get("equivalence") and not r["equivalence"]["passed"]
    ]


def exit_on_failures(results) -> None:
    """Exit non-zero, after the JSON is written, if a check failed."""
    failed = equivalence_failures(results)
    if failed:
        sys.exit("equivalence check failed: " + ", ".join(failed))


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


# keys of numpy/scipy show_config(mode="dicts") that hold paths, not the build
_PATH_KEYS = ("directory", "path")


def _build_config(show_config) -> dict | None:
    """BLAS/LAPACK, compilers and SIMD of a numpy/scipy build, without paths."""
    try:
        cfg = show_config(mode="dicts")
    except Exception:  # noqa: BLE001 - older versions, unusual builds
        return None

    def strip(x):
        if isinstance(x, dict):
            return {
                k: strip(v)
                for k, v in x.items()
                if not any(p in k.lower() for p in _PATH_KEYS)
            }
        return x

    keep = ("Build Dependencies", "Compilers", "SIMD Extensions")
    return {k: strip(cfg[k]) for k in keep if k in cfg}


def _scrub(x):
    """Replace the home directory in strings (it names the user)."""
    home = str(Path.home())
    if isinstance(x, dict):
        return {k: _scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_scrub(v) for v in x]
    if isinstance(x, str) and home in x:
        return x.replace(home, "~")
    return x


def environment(devices) -> dict:
    import scipy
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
    torch_threads = set_torch_threads()
    mac = platform.mac_ver()[0]
    return _scrub(
        {
            "cpu": cpu_name(),
            "cpu_count": os.cpu_count(),
            "gpu": gpu_name(devices),
            "memory_gib": _memory_gib(),
            "platform": platform.platform(),
            "macos": mac or None,
            "python": platform.python_version(),
            "python_compiler": platform.python_compiler(),
            "threads": {**thread_settings(), **torch_threads},
            "torch_threads": torch_threads["torch_threads"],
            "packages": versions,
            "blas": {
                "numpy": _build_config(np.show_config),
                "scipy": _build_config(scipy.show_config),
            },
            "torch_build": {
                "cuda": torch.version.cuda,
                "cudnn": (
                    torch.backends.cudnn.version()
                    if torch.backends.cudnn.is_available()
                    else None
                ),
                "mps_available": torch.backends.mps.is_available(),
                "parallel_info": torch.__config__.parallel_info(),
                "config": torch.__config__.show(),
            },
            "git_commit": _git("rev-parse", "HEAD"),
            "torchspreg_from_checkout": from_checkout,
            # True if the package or benchmark code differs from that commit
            "code_modified": modified if from_checkout else None,
        }
    )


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


def add_timing_args(ap, spreg: bool = True) -> None:
    """The shared ``--warmup``, ``--repeat``, ``--repeat-spreg``, ``--threads``."""
    ap.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="untimed fits after the cold one, per process (default 2)",
    )
    ap.add_argument(
        "--repeat",
        type=int,
        default=30,
        help="timed fits per torchspreg configuration (default 30)",
    )
    if spreg:
        ap.add_argument(
            "--repeat-spreg",
            type=int,
            default=15,
            help="timed fits per spreg configuration (default 15)",
        )
    ap.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count(),
        help=(
            "threads for every math library (default: all CPUs, "
            f"{os.cpu_count()}); 1 is the single-thread mode, written to "
            "a separate '-1thread' result file"
        ),
    )


def threads_suffix(threads: int) -> str:
    """File-name suffix for a run that does not use every CPU."""
    return "" if threads == os.cpu_count() else f"-{threads}thread"
