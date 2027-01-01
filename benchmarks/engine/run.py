"""Run a design: simulate its datasets, fit them, and record every fit."""

from __future__ import annotations

import math
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import NamedTuple

import numpy as np

from .._common import RESULTS_DIR
from .data import Scenario, dataset_bytes, remove_dataset
from .design import CAPS, Design, DesignError, Point, load_design
from .fit import fit as fit_one
from .fit import timed_fit
from .store import Store, StoreError, dataset_key, load, note_beta
from .system import GIB, FreeMemory, available_devices, has_spreg, system
from .worker import OUT_OF_MEMORY, Job, Worker, can_measure_memory

POLL = 0.1  # seconds between two readings of a worker's memory
SAFETY = 0.9  # share of the machine's memory a fit may hold if the design has no cap
FULL = (OUT_OF_MEMORY, "memory cap")
DISK = 0.9  # share of the free disk space that one dataset may take
STOPS = (*FULL, "time cap", "error", "crashed")  # reach mode goes no further
REPORT = 10.0  # seconds between two progress lines
TIMES = {
    "inference": "not benchmark timings: fits share a process, without warm-up",
    "timing": "one cold fit, warm-up fits, then timed fits, in new processes",
    "reach": "not benchmark timings: one fit per process, without warm-up",
}


# ---------------------------------------------------------------------------
# memory, before anything runs
# ---------------------------------------------------------------------------
def data_gib(n: int, k: int) -> float:
    """What simulating a dataset holds at least: the regressors twice.

    A fit holds them at least once.
    """
    return 2 * 8 * n * (k + 1) / GIB


# ---------------------------------------------------------------------------
# units of work
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """One dataset and the points to fit to it, reference first."""

    order: int  # position in the shuffled order of the whole design
    r: int
    points: tuple[Point, ...]

    def job(self, **more) -> Job:
        p = self.points[0]
        seed = dict(p.fixed)["seed"]
        r = self.r if dict(p.fixed)["mode"] == "inference" else 0
        return Job(p.scenario, seed, r, tuple(p.config for p in self.points), **more)


def make_units(design: Design, done=frozenset()) -> list[Unit]:
    """The work left: a unit per dataset (inference) or per process.

    The order is shuffled, for the whole design before finished fits are taken
    out, so a resumed run keeps the order of the first. Reach mode goes up in k
    and n instead (``Design.in_order``).
    """
    if design.mode == "reach":
        points = [p for p in design.in_order if not p.reason]
        units = [Unit(i, 0, (p,)) for i, p in enumerate(points)]
        return [u for u in units if (u.points[0].id, 0) not in done]
    rng = np.random.default_rng(design.order_seed)
    datasets: dict[tuple, list[Point]] = {}
    for p in design.runnable:
        for r in range(p.runs):
            own = p.id if design.mode == "timing" else None
            datasets.setdefault((p.scenario, r, own), []).append(p)
    groups = [(r, points) for (_, r, _), points in datasets.items()]
    units = []
    for order, i in enumerate(rng.permutation(len(groups))):
        r, points = groups[i]
        points = [points[j] for j in rng.permutation(len(points))]
        points.sort(key=lambda p: p.role == "measured")  # stable: references first
        left = tuple(p for p in points if (p.id, r) not in done)
        if left:
            units.append(Unit(order, r, left))
    return units


# ---------------------------------------------------------------------------
# running units
# ---------------------------------------------------------------------------
def _facts(data: dict) -> dict:
    """What a process reports about its dataset, as the records name it."""
    facts = {**data, "n_cells": data["n"]}
    del facts["n"]  # the row's n is the nominal one
    return facts


class _Runner:
    """Runs units one after another and hands every outcome to ``record``."""

    def __init__(self, record, check_data, caps: dict, fit):
        self.record, self.check_data, self.fit = record, check_data, fit
        self.facts = {}  # of the datasets that another process simulated
        self.caps = caps["memory_gib"], caps["fit_seconds"]
        self.data_cap = caps["memory_gib"]  # of simulating the data
        self.data_seconds = None  # the same, and of loading them
        self.free = FreeMemory()
        self.worker = None

    def run(self, units: Iterable[Unit]) -> None:
        try:
            for unit in units:
                left = unit.points
                while left:
                    left = self._run(replace(unit, points=left))
        finally:
            self._stop()

    def _job(self, unit: Unit) -> Job:
        return unit.job()

    def _state(self) -> dict:
        """What is free now, for the record of a fit."""
        return self.free()

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def _run(self, unit: Unit) -> tuple[Point, ...]:
        """Run a unit until its end or that of the process; return what is left.

        A fit that runs out of memory in a process that has fitted before is
        left too: only a new process shows what the fit itself needs.
        """
        if self.worker is None:
            self.worker = Worker(self.fit)
        w, points = self.worker, unit.points
        facts = self.facts.get(points[0].scenario, {})
        free, at = self._state(), 0  # at: the first point not settled

        def keep(some, out: dict) -> None:
            for p in some:
                self.record(
                    p,
                    unit,
                    {
                        **facts,
                        **free,
                        "elapsed_s": w.elapsed,
                        "swap_peak_gib": w.swap_peak_gib,
                        "first_in_process": w.n_started <= 1,
                        **({} if "beta" in out else {"stage": w.stage}),
                        **out,
                    },
                )

        w.send(self._job(unit))
        while True:
            w.check(*self.caps, self.data_seconds)
            if not w.ready(POLL):
                continue
            kind, value = w.receive() or ("died", w.death())
            if kind == "data":
                self.check_data(unit, value["data_hash"])
                facts = _facts(value)
            elif kind == "started":
                free = self._state()
            elif kind == "idle":
                return points[at:]
            if kind not in ("done", "no data", "died"):
                continue
            # the outcome of a fit or, if none was running, of the data
            running = w.current is not None
            used = w.n_started > running  # it has fitted before
            if used and (value["outcome"] in FULL or (kind == "died" and not running)):
                self._stop()
                return points[at:]
            end = at + 1 if running else len(points)
            keep(points[at:end], value)
            at, w.current = end, None
            if kind == "died":
                self._stop()
                return points[at:]


class _IsolatedRunner(_Runner):
    """Runs each unit, one configuration, in a process of its own (timing).

    Another process simulates each dataset and writes it to a temporary
    directory, so that simulating is not in the memory of a fit.
    """

    def skip(self, unit: Unit) -> dict | None:
        """The outcome of a unit that is not worth running."""

    def run(self, units: Iterable[Unit]) -> None:
        units = list(units)
        left = Counter(u.points[0].scenario for u in units)
        self.paths, failed = {}, {}
        with TemporaryDirectory(prefix="benchmark-engine-") as tmp:
            self.folder = Path(tmp)
            for unit in units:
                s = unit.points[0].scenario
                out = self.skip(unit)
                if out is None and s not in self.paths:
                    self.paths[s] = self.folder / str(len(self.paths))
                    failed[s] = self._simulate(unit)
                out = out or failed[s]
                if out:
                    self.record(unit.points[0], unit, {**self._state(), **out})
                else:
                    super().run([unit])  # stops the process at its end
                left[s] -= 1
                if not left[s] and s in self.paths:
                    remove_dataset(self.paths[s])

    def _job(self, unit: Unit) -> Job:
        p = unit.points[0]
        options = {} if p.fits is None else {"warmup": p.warmup, "fits": p.fits}
        return unit.job(options=options, path=self.paths[p.scenario])

    def _simulate(self, unit: Unit) -> dict | None:
        """Write the unit's dataset; the outcome if that fails."""

        def note(data: dict) -> None:
            self.check_data(unit, data["data_hash"])
            facts = _facts(data)
            del facts["torch_threads"]  # a fit's own process reports its own
            self.facts[unit.points[0].scenario] = facts

        job = replace(self._job(unit), configs=())
        need = dataset_bytes(job.scenario) / GIB
        free = shutil.disk_usage(job.path.parent).free / GIB
        if need > DISK * free:
            message = f"the data need {need:.1f} GiB of disk; {free:.1f} GiB are free"
            return {"outcome": "cannot run", "message": message}
        out = run_alone(job, self.fit, self.data_cap, note, self.data_seconds)
        if out["outcome"] == "ok":
            return None
        remove_dataset(job.path)
        return out


class Failure(NamedTuple):
    """A fit that a configuration failed in reach mode."""

    n: int
    k: int
    outcome: str
    id: str

    def ends(self, s: Scenario) -> bool:
        """Whether a fit to these data needs at least as much, and more n or k."""
        if self.k == s.k:
            return self.n < s.n
        return self.k < s.k and self.n <= s.n


def _series(p: Point) -> list[tuple]:
    """What reach mode follows over n and k: configurations on one kind of data."""
    data = {**p.scenario.settings, "n": None, "k": None}
    return [(name, *data.values()) for name in p.series]


def _add_failure(failed: dict, p: Point, outcome: str) -> None:
    f = Failure(p.scenario.n, p.scenario.k, outcome, p.id)
    for s in _series(p):
        failed.setdefault(s, []).append(f)


def _ended_by(p: Point, failed: dict) -> Failure | None:
    """The failure that ended the last of a point's series, if they all ended."""
    last = []
    for s in _series(p):
        ends = [f for f in failed.get(s, ()) if f.ends(p.scenario)]
        if not ends:
            return None
        last.append(min(ends, key=lambda f: (f.n, -f.k)))  # its first, nearest in k
    return max(last, key=lambda f: f.n)


def _not_tried(p: Point, failed: dict) -> dict | None:
    """The outcome of a point that a failure ended; None if it is to be tried."""
    f = _ended_by(p, failed)
    if f is None:
        return None
    k = "" if f.k == p.scenario.k else f", k = {f.k}"
    message = f"{f.outcome} at n = {f.n:,}{k}"
    return {"outcome": "not tried", "message": message, "stopped_by": f.id}


def _outdated(recorded: tuple, now: dict | None) -> bool:
    """Whether a recorded ``not tried`` names another failure than it would now."""
    message, id_ = recorded
    if now is None or message != now["message"]:
        return True
    return id_ is not None and id_ != now["stopped_by"]  # None: of v0.3.0


def _data_caps(cap, seconds, safe) -> tuple[float | None, float | None]:
    """The memory and the seconds that simulating the data may take in reach mode.

    ``cap`` and ``seconds`` are those of a fit, ``safe`` is 90% of the machine's
    memory. Below it a cap is on fits only, so that simulating the data never
    decides what a fit can reach. Above it, or without a cap, simulating may go
    on in swap, so it has the limits of a fit.
    """
    if cap is not None and safe is not None and cap <= safe:
        return safe, None
    return (None if safe is None else cap), seconds


class _ReachRunner(_IsolatedRunner):
    """Goes up in k and n, and leaves a configuration where it failed before.

    A fit needs more memory and time with more n and with more k. So a failure
    ends larger n at its k, and its n and above at every larger k.
    """

    def __init__(self, record, check_data, caps, fit, data_caps, failed):
        super().__init__(self._note, check_data, caps, fit)
        self._keep = record
        self.data_cap, self.data_seconds = data_caps
        self.failed = failed  # series -> its failures

    def _state(self) -> dict:
        free = shutil.disk_usage(self.folder).free / GIB
        return {**super()._state(), "disk_free_gib": free}

    def _note(self, p: Point, unit: Unit, result: dict) -> None:
        if self.worker is not None and result.get("peak_gib"):
            # Linux: the peak that a process reads of itself leaves out swap
            peak = max(result["peak_gib"], self.worker.peak_gib or 0.0)
            result = {**result, "peak_gib": peak}
        self._keep(p, unit, result)
        if result["outcome"] in STOPS:
            _add_failure(self.failed, p, result["outcome"])

    def skip(self, unit: Unit) -> dict | None:
        return _not_tried(unit.points[0], self.failed)


def run_alone(job: Job, fit, memory_cap=None, on_data=None, data_seconds=None) -> dict:
    """Run a job of at most one fit in a new process; return its outcome.

    ``on_data`` gets what the process reports about its dataset.
    """
    w, out = Worker(fit), {"outcome": "ok"}
    try:
        w.send(job)
        while True:
            w.check(memory_cap, None, data_seconds)
            if not w.ready(POLL):
                continue
            kind, value = w.receive() or ("died", w.death())
            if kind == "data" and on_data:
                on_data(value)
            elif kind == "done":
                out = value
            elif kind == "idle":
                return out
            elif kind in ("no data", "died"):
                more = {"elapsed_s": w.elapsed, "swap_peak_gib": w.swap_peak_gib}
                return {**value, "stage": w.stage, **more}
    finally:
        w.close()


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
_say = partial(print, flush=True)  # at once, also into a file


class CheckFailed(RuntimeError):  # noqa: N818 - says what happened
    """A timed exact method does not reproduce its reference."""


def default_store(name: str) -> Path:
    return RESULTS_DIR / "engine" / (re.sub(r"[^\w.-]+", "-", name).strip("-.") or "x")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _blocked(design: Design, cap: float, data_cap: float) -> dict[str, str]:
    """Why each point that cannot run here cannot, by its ID.

    ``cap`` is the memory a fit may hold and ``data_cap`` that of simulating.
    """
    missing = available_devices()
    no_spreg = None if has_spreg() else "spreg is not installed"
    out = {}
    for p in design.points:
        need = data_gib(p.scenario.n, p.scenario.k)
        reason = p.reason or missing[p.config.device]
        if p.config.library == "spreg":
            reason = reason or no_spreg
        if not reason and need > data_cap:
            reason = f"simulating the data needs {need:.1f} GiB; cap {data_cap:.1f} GiB"
        if not reason and need / 2 > cap:
            reason = f"the data alone need {need / 2:.1f} GiB; cap {cap:.1f} GiB"
        if reason:
            out[p.id] = reason
    return out


def run(
    source,
    /,
    out=None,
    *,
    retry_failed: bool = False,
    allow_mixed: bool = False,
    auto: bool = False,
    fit=None,
    progress=_say,
    **overrides,
) -> Path:
    """Run a design; return the directory of its records.

    ``source`` is a design file, or the same settings as a dict, and
    ``overrides`` replace its settings, as in ``load_design``; or it is what
    ``load_design`` returned. Fits already recorded in ``out`` are not repeated:
    running again resumes, and a larger ``replications`` adds to what is there.

    Fits run one at a time, in a process of their own so that a crash loses
    one fit. The engine sets no thread counts: torch and the BLAS libraries
    decide, or the environment does (``OMP_NUM_THREADS``, ...).

    A failure is recorded and the run goes on; ``retry_failed`` repeats
    recorded failures. A run is refused if the machine, code or package
    versions differ from the recorded ones, unless ``allow_mixed``.

    Timing mode times every configuration in new processes, in shuffled order.
    At the end, an exact method that does not reproduce its reference raises
    :class:`CheckFailed`; everything is recorded before.

    Reach mode fits every configuration once per k and n, each in a new process,
    from the smallest k and n up. After a failure, larger n at that k are ``not
    tried``, and that n and above at every larger k.

    ``auto`` measures the memory of each configuration at small n first and
    leaves out the points that cannot fit on this machine, with the reason.
    """
    if not isinstance(source, Design):
        design = load_design(source, **overrides)
    elif overrides:
        raise DesignError("a loaded design takes no overrides: load it with them")
    else:
        design = source
    if auto and design.mode == "reach":
        raise DesignError("reach mode finds what fits by trying; leave out auto")
    if not can_measure_memory():
        if design.mode == "reach":
            raise DesignError("reach mode runs on macOS and Linux only")
        if design.limits["memory_gib"]:
            raise DesignError("memory_gib cannot be enforced on this system")
    here = system()
    store = Store(Path(out) if out else default_store(design.name))
    try:
        differs = store.check_same(here, design.mode)
        if differs and not allow_mixed:
            raise StoreError(
                f"{store.path} was recorded under other conditions; use another "
                f"directory, or allow mixed records. " + "; ".join(differs)
            )
        for p in design.points:
            note_beta(store.betas, p.scenario.record, store.path)
        for name, content in design.files.items():
            (store.path / name).write_bytes(content)
        _run(
            design,
            store,
            here,
            done=store.done(retry_failed),
            differs=differs,
            fit=fit or (timed_fit if design.mode == "timing" else fit_one),
            auto=auto,
            progress=progress,
        )
        if design.mode == "timing":
            _check(store.path, progress)
    finally:
        store.close()
    return store.path


def _run(design, store, here, *, done, differs, fit, auto, progress) -> None:
    ram = here["memory_gib"] or math.inf
    caps = {name: design.limits[name] for name in CAPS}
    safe = SAFETY * ram if math.isfinite(ram) and can_measure_memory() else None
    if design.mode == "reach":  # there a missing cap means none
        data_caps = _data_caps(caps["memory_gib"], caps["fit_seconds"], safe)
    else:
        caps["memory_gib"] = caps["memory_gib"] or safe
        data_caps = caps["memory_gib"], None
    blocked = _blocked(design, caps["memory_gib"] or math.inf, data_caps[0] or math.inf)
    if design.mode == "reach":
        failed = {}  # series -> its recorded failures
        settled = {id_: store.outcomes[id_, r] for id_, r in done if r == 0}
        for p in design.points:
            if settled.get(p.id) in STOPS:
                _add_failure(failed, p, settled[p.id])
        # after a retry a failure can be a fit: what it had ended is tried now, or
        # recorded again with the failure that ends it now
        done = done - {
            (p.id, 0)
            for p in design.points
            if settled.get(p.id) == "not tried"
            and _outdated(store.reasons[p.id, 0], _not_tried(p, failed))
        }
    large = {}  # what auto leaves out; its reason is measured, so it varies
    if auto:
        left = [
            p for u in _without(make_units(design, done), blocked) for p in u.points
        ]
        gpu = {g["device"]: g["memory_gib"] for g in here["gpus"]}.get("cuda")
        large = too_large(left, caps["memory_gib"], gpu, progress)
        blocked |= large
    units = _without(make_units(design, done), blocked)
    total = sum(len(u.points) for u in units)
    run_id, counts = uuid.uuid4().hex[:8], Counter()
    store.add_run(
        {
            "run": run_id,
            "event": "start",
            "at_utc": _now(),
            "design_name": design.name,
            "design_hash": design.hash,
            "mode": design.mode,
            "seed": design.seed,
            "order_seed": design.order_seed,
            "overrides": design.overrides,
            "limits": design.limits,
            "caps": caps,
            "data_caps": dict(zip(CAPS, data_caps, strict=True)),
            "times": TIMES[design.mode],
            "auto": auto,
            "fits_planned": total,
            "differs": differs,
            "torchspreg": _version(),
            **here,
        }
    )
    last = monotonic()

    def record(p: Point, unit: Unit | None, result: dict) -> None:
        nonlocal last
        r = unit.r if unit else None
        row = {
            "id": p.id,
            "r": r,
            "run": run_id,
            "run_order": unit.order if unit else None,
            "machine": here["machine"],
            "label": p.label,
            "series": p.series,
            "role": p.role,
            **p.scenario.record,
            **asdict(p.config),
            **dict(p.fixed),
            **result,
        }
        again = result["outcome"] == "cannot run" == store.outcomes.get((p.id, r))
        if unit is None or not again:  # still no room on the disk: recorded once
            store.add_fit(row)
        if unit is None:
            return
        counts[result["outcome"]] += 1
        if result["outcome"] not in ("ok", "not tried"):
            where = f"{p.label}, {p.scenario.w}, n = {p.scenario.n:,}, r = {unit.r}"
            why = result.get("message") or "an estimate or standard error"
            progress(f"{result['outcome']}: {where}: {why}")
        if monotonic() - last > REPORT:
            last = monotonic()
            progress(f"{sum(counts.values()):,} of {total:,} fits")

    def check_data(unit: Unit, digest: str) -> None:
        p = unit.points[0]
        key = dataset_key({**p.scenario.settings, **dict(p.fixed), "r": unit.r})
        if store.hashes.get(key, digest) != digest and not differs:
            raise StoreError(
                f"replication {unit.r} of {p.scenario.key} is not the dataset "
                "recorded before; use another directory"
            )

    for p in design.points:
        if p.id not in blocked:
            continue
        before, _ = store.reasons.get((p.id, None), (None, None))
        same = p.id in large and (before or "").startswith("predicted")
        if before != blocked[p.id] and not same:
            record(p, None, {"outcome": "cannot run", "message": blocked[p.id]})
    if design.mode == "reach":
        runner = _ReachRunner(record, check_data, caps, fit, data_caps, failed)
    else:
        runner = _IsolatedRunner if design.mode == "timing" else _Runner
        runner = runner(record, check_data, caps, fit)
    status = "failed"
    progress(f"{total:,} fits to run, {len(done):,} recorded before; {store.path}")
    try:
        runner.run(units)
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        store.add_run(
            {
                "run": run_id,
                "event": "end",
                "at_utc": _now(),
                "status": status,
                "outcomes": dict(counts),
            }
        )
        listed = ", ".join(f"{c:,} {o}" for o, c in counts.most_common())
        nothing = "no fit ended" if total else "nothing to run"
        with suppress(OSError):  # Ctrl-C also ends a tee that reads this
            progress(f"{status}: {listed or nothing}")


def _check(path: Path, progress) -> None:
    """Report the timed fits that are not close enough to their reference."""
    table = load(path)
    for outcome in ("flagged", "failed"):
        for row in table[table["check"] == outcome].to_dict("records"):
            progress(f"check {outcome}: {row['label']}, {row['w']}, n = {row['n']:,}")
    failed = table[table["check"] == "failed"]
    if len(failed):
        raise CheckFailed(
            f"{len(failed)} processes with an exact method outside 1e-6 of the "
            f"reference or not finite: {', '.join(sorted(set(failed['label'])))}"
        )


def _without(units: list[Unit], blocked) -> list[Unit]:
    """The units without the points that cannot run."""
    kept = (
        Unit(u.order, u.r, tuple(p for p in u.points if p.id not in blocked))
        for u in units
    )
    return [u for u in kept if u.points]


PROBES = (10**4, 10**5)  # sizes at which auto measures the memory of a fit
MARGIN = 4  # auto leaves a point out if it is predicted to need this many caps


def too_large(points, cap, gpu_cap, progress) -> dict[str, str]:
    """Why points above the probe sizes cannot fit in memory, by their ID.

    A straight line through the peaks at the two probe sizes predicts the
    memory of a fit. It can be too high: work in blocks of a fixed size stops
    growing (about 3 times too high for GM_Error_Hom with kNN weights). So a
    point is left out only if the line is ``MARGIN`` times over the cap; the
    cap itself stops the others.
    """
    series, out = {}, {}
    for p in points:
        if p.scenario.n > PROBES[1]:
            # the true coefficients do not change what a fit holds
            data = replace(p.scenario, n=1000, beta_set=None, beta_true=None)
            series.setdefault((data, p.config), {})[p.id] = p
    for i, some in enumerate(series.values(), 1):
        p = next(iter(some.values()))
        progress(
            f"measuring memory {i} of {len(series)}: {p.label}, k = {p.scenario.k}"
        )
        fits = [_probe(p, n, cap) for n in PROBES]
        for name, limit, where in (
            ("peak_gib", cap, ""),
            ("cuda_peak_gib", gpu_cap, " on the GPU"),
        ):
            low, high = (f.get(name) if f["outcome"] == "ok" else None for f in fits)
            if not limit or low is None or high is None:
                continue
            per_cell = max(high - low, 0.0) / (PROBES[1] - PROBES[0])
            for id_, p in some.items():
                need = high + per_cell * (p.scenario.n - PROBES[1])
                if need > MARGIN * limit:
                    out[id_] = (
                        f"predicted to need about {need:.1f} GiB{where}; "
                        f"cap {limit:.1f} GiB"
                    )
    return out


def _probe(p: Point, n: int, cap) -> dict:
    """Fit a point's configuration once at another n, in a new process."""
    job = Unit(0, 0, (replace(p, scenario=replace(p.scenario, n=n)),)).job()
    with TemporaryDirectory(prefix="benchmark-engine-") as tmp:
        job = replace(job, path=Path(tmp) / "data")
        out = run_alone(replace(job, configs=()), fit_one, cap)
        return run_alone(job, fit_one, cap) if out["outcome"] == "ok" else out


def _version() -> str:
    import torchspreg

    return getattr(torchspreg, "__version__", None)  # none if not installed
