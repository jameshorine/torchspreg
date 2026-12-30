"""Run a design: simulate its datasets, fit them, and record every fit."""

from __future__ import annotations

import json
import math
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .._common import RESULTS_DIR, _jsonable
from .design import CAPS, Design, DesignError, Point, load_design
from .fit import fit as fit_one
from .fit import timed_fit
from .store import Store, StoreError, dataset_key, load
from .system import GIB, FreeMemory, available_devices, has_spreg, system
from .worker import OUT_OF_MEMORY, Job, Worker, can_measure_memory

POLL = 0.1  # seconds between two readings of a worker's memory
SAFETY = 0.9  # share of the machine's memory a fit may hold if the design has no cap
FULL = (OUT_OF_MEMORY, "memory cap")
REPORT = 10.0  # seconds between two progress lines
TIMES = {
    "inference": "not benchmark timings: fits share a process, without warm-up",
    "timing": "one cold fit, warm-up fits, then timed fits, in new processes",
}


# ---------------------------------------------------------------------------
# memory, before anything runs
# ---------------------------------------------------------------------------
def data_gib(n: int, k: int) -> float:
    """What simulating a dataset holds at least: the regressors twice."""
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
        r = self.r if p.fits is None else 0  # timing: always the first dataset
        return Job(p.scenario, seed, r, tuple(p.config for p in self.points), **more)


def make_units(design: Design, done=frozenset()) -> list[Unit]:
    """The work left in shuffled order: a unit per dataset, or per timed process.

    The order is drawn for the whole design before finished fits are taken
    out, so a resumed run keeps the order of the first.
    """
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
class _Runner:
    """Runs units one after another and hands every outcome to ``record``."""

    def __init__(self, record, check_data, caps: dict, fit):
        self.record, self.check_data, self.fit = record, check_data, fit
        self.caps = caps["memory_gib"], caps["fit_seconds"]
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
        facts, free, at = {}, self.free(), 0  # at: the first point not settled

        def keep(some, out: dict) -> None:
            for p in some:
                self.record(
                    p,
                    unit,
                    {
                        **facts,
                        **free,
                        "elapsed_s": w.elapsed,
                        "first_in_process": w.n_started <= 1,
                        **({} if "beta" in out else {"stage": w.stage}),
                        **out,
                    },
                )

        w.send(self._job(unit))
        while True:
            w.check(*self.caps)
            if not w.ready(POLL):
                continue
            kind, value = w.receive() or ("died", w.death())
            if kind == "data":
                self.check_data(unit, value["data_hash"])
                facts = {**value, "n_cells": value["n"]}
                del facts["n"]  # the row's n is the nominal one
            elif kind == "started":
                free = self.free()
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


class _TimingRunner(_Runner):
    """Runs each unit, one configuration, in a process of its own.

    Another process simulates each dataset and writes it to a temporary
    directory, so that simulating is not in the memory of a fit.
    """

    def run(self, units: Iterable[Unit]) -> None:
        units = list(units)
        left = Counter(u.points[0].scenario for u in units)
        self.paths, failed = {}, {}
        with TemporaryDirectory(prefix="benchmark-engine-") as tmp:
            for unit in units:
                s = unit.points[0].scenario
                if s not in self.paths:
                    self.paths[s] = Path(tmp) / str(len(self.paths))
                    failed[s] = self._simulate(unit)
                if failed[s]:
                    self.record(unit.points[0], unit, {**self.free(), **failed[s]})
                else:
                    super().run([unit])  # stops the process at its end
                left[s] -= 1
                if not left[s]:
                    shutil.rmtree(self.paths[s], ignore_errors=True)

    def _job(self, unit: Unit) -> Job:
        p = unit.points[0]
        options = {"warmup": p.warmup, "fits": p.fits}
        return unit.job(options=options, path=self.paths[p.scenario])

    def _simulate(self, unit: Unit) -> dict | None:
        """Write the unit's dataset; the outcome if that fails."""
        w = Worker(self.fit)
        try:
            w.send(replace(self._job(unit), configs=()))
            while True:
                w.check(self.caps[0], None)
                if not w.ready(POLL):
                    continue
                kind, value = w.receive() or ("died", w.death())
                if kind == "data":
                    self.check_data(unit, value["data_hash"])
                elif kind == "idle":
                    return None
                elif kind in ("no data", "died"):
                    return {**value, "stage": w.stage, "elapsed_s": w.elapsed}
        finally:
            w.close()


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
class CheckFailed(RuntimeError):  # noqa: N818 - says what happened
    """A timed exact method does not reproduce its reference."""


def default_store(name: str) -> Path:
    return RESULTS_DIR / "engine" / (re.sub(r"[^\w.-]+", "-", name).strip("-.") or "x")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _copy_design(store: Store, source, design: Design) -> None:
    if isinstance(source, dict):
        text = json.dumps(source, indent=2, default=_jsonable).encode()
        path = store.path / f"design-{design.hash[:12]}.json"
    else:
        text = Path(source).read_bytes()
        path = store.path / f"design-{design.hash[:12]}.toml"
    path.write_bytes(text)


def _blocked(design: Design, cap: float) -> dict[str, str]:
    """Why each point that cannot run here cannot, by its ID."""
    missing = available_devices()
    no_spreg = None if has_spreg() else "spreg is not installed"
    out = {}
    for p in design.points:
        need = data_gib(p.scenario.n, p.scenario.k)
        reason = p.reason or missing[p.config.device]
        if p.config.library == "spreg":
            reason = reason or no_spreg
        if not reason and need > cap:
            reason = f"the data alone need {need:.1f} GiB; cap {cap:.1f} GiB"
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
    fit=None,
    progress=print,
    **overrides,
) -> Path:
    """Run an inference or timing design; return the directory of its records.

    ``source`` is a design file (or the same settings as a dict) and
    ``overrides`` replace its settings, as in ``load_design``. Fits already
    recorded in ``out`` are not repeated: running again resumes, and a larger
    ``replications`` adds to what is there.

    Fits run one at a time, in a process of their own so that a crash loses
    one fit. The engine sets no thread counts: torch and the BLAS libraries
    decide, or the environment does (``OMP_NUM_THREADS``, ...).

    A failure is recorded and the run goes on; ``retry_failed`` repeats
    recorded failures. A run is refused if the machine, code or package
    versions differ from the recorded ones, unless ``allow_mixed``.

    Timing mode times every configuration in new processes, in shuffled order.
    At the end, an exact method that does not reproduce its reference raises
    :class:`CheckFailed`; everything is recorded before.
    """
    design = load_design(source, **overrides)
    if design.mode == "reach":
        raise DesignError(f"{design.mode} mode is not built yet; only its plan is")
    if design.limits["memory_gib"] and not can_measure_memory():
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
        _copy_design(store, source, design)
        _run(
            design,
            store,
            here,
            done=store.done(retry_failed),
            differs=differs,
            fit=fit or (fit_one if design.mode == "inference" else timed_fit),
            progress=progress,
        )
        if design.mode == "timing":
            _check(store.path, progress)
    finally:
        store.close()
    return store.path


def _run(design, store, here, *, done, differs, fit, progress) -> None:
    ram = here["memory_gib"] or math.inf
    caps = {name: design.limits[name] for name in CAPS}
    if caps["memory_gib"] is None and math.isfinite(ram) and can_measure_memory():
        caps["memory_gib"] = SAFETY * ram
    blocked = _blocked(design, caps["memory_gib"] or math.inf)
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
            "times": TIMES[design.mode],
            "fits_planned": total,
            "differs": differs,
            "torchspreg": _version(),
            **here,
        }
    )
    last = monotonic()

    def record(p: Point, unit: Unit | None, result: dict) -> None:
        nonlocal last
        store.add_fit(
            {
                "id": p.id,
                "r": unit.r if unit else None,
                "run": run_id,
                "run_order": unit.order if unit else None,
                "machine": here["machine"],
                "label": p.label,
                "role": p.role,
                **asdict(p.scenario),
                **asdict(p.config),
                **dict(p.fixed),
                **result,
            }
        )
        if unit is None:
            return
        counts[result["outcome"]] += 1
        if result["outcome"] != "ok":
            where = f"{p.label}, {p.scenario.w}, n = {p.scenario.n:,}, r = {unit.r}"
            why = result.get("message") or "an estimate or standard error"
            progress(f"{result['outcome']}: {where}: {why}")
        if monotonic() - last > REPORT:
            last = monotonic()
            progress(f"{sum(counts.values()):,} of {total:,} fits")

    def check_data(unit: Unit, digest: str) -> None:
        p = unit.points[0]
        key = dataset_key({**asdict(p.scenario), **dict(p.fixed), "r": unit.r})
        if store.hashes.get(key, digest) != digest and not differs:
            raise StoreError(
                f"replication {unit.r} of {p.scenario.key} is not the dataset "
                "recorded before; use another directory"
            )

    for p in design.points:
        if p.id in blocked and store.outcomes.get((p.id, None)) is None:
            end = {"outcome": "cannot run", "message": blocked[p.id]}
            record(p, None, end)
    runner = _TimingRunner if design.mode == "timing" else _Runner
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
        progress(f"{status}: {listed or 'nothing to run'}")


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
            f"reference: {', '.join(sorted(set(failed['label'])))}"
        )


def _without(units: list[Unit], blocked) -> list[Unit]:
    """The units without the points that cannot run."""
    kept = (
        Unit(u.order, u.r, tuple(p for p in u.points if p.id not in blocked))
        for u in units
    )
    return [u for u in kept if u.points]


def _version() -> str:
    import torchspreg

    return getattr(torchspreg, "__version__", None)  # none if not installed
