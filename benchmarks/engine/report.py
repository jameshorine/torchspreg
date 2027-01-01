"""What is recorded of a design, and its results, as text."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .design import Design, _table
from .run import default_store
from .store import _lines, _lock, accuracy, load, note_beta, reach, timings


def _state(path: Path) -> str:
    """How the last run in a directory ended, or that it is running."""
    with (path / ".lock").open("a") as f:
        if not _lock(f):
            return "running"
    last = None
    for last in _lines(path / "runs.jsonl"):  # noqa: B007 - the last one is used
        pass
    if last is None:
        return "not started"
    return last["status"] if last["event"] == "end" else "stopped without an end"


def status(design: Design, out=None) -> str:
    """How many runs of each configuration and n are recorded, by outcome."""
    path = Path(out) if out else default_store(design.name)
    if not (path / "runs.jsonl").exists():
        return f"nothing recorded in {path}"
    outcomes, betas = {}, {}
    for row in _lines(path / "fits.jsonl"):
        outcomes[row["id"], row["r"]] = row["outcome"]
        note_beta(betas, row, path)
    for p in design.points:
        note_beta(betas, p.scenario.record, path)
    sizes = sorted({p.scenario.n for p in design.points})
    done, planned, counts = Counter(), Counter(), Counter()
    for p in design.runnable:
        cell = p.label, p.scenario.n
        planned[cell] += p.runs
        found = [outcomes.get((p.id, r)) for r in range(p.runs)]
        # the next run tries again what the disk had no room for
        done[cell] += sum(o not in (None, "cannot run") for o in found)
        if outcomes.get((p.id, None)) and not any(found):  # cannot run here
            found = [outcomes[p.id, None]] * p.runs
            done[cell] += p.runs
        counts.update(o for o in found if o)
    rows = [["recorded of planned, n =", *(f"{n:,}" for n in sizes)]]
    for label in dict.fromkeys(label for label, _ in planned):
        cells = [(label, n) for n in sizes]
        rows.append(
            [
                label,
                *(f"{done[c]:,}/{planned[c]:,}" if planned[c] else "" for c in cells),
            ]
        )
    listed = ", ".join(f"{c:,} {o}" for o, c in counts.most_common())
    return "\n".join(
        [
            f"{design.name}: {_state(path)}; {done.total():,} of {planned.total():,} "
            f"runs recorded in {path}",
            *([listed] if listed else []),
            "",
            *_table(rows),
        ]
    )


def _shown(name: str, value) -> str:
    if value is None or value != value:  # NaN
        return "none" if name == "cap_gib" else ""
    if name in ("n", "largest_n", "failed_n"):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{value:.3g}"
    return str(value)


DATA = ("label", "w", "mask", "x", "beta_set", "n", "k", "rho")
# shown only if they differ between the rows
IF_MIXED = ("w", "mask", "x", "beta_set", "rho", "seed", "store")
CAPS_IF_MIXED = ("memory_gib", "fit_seconds")
COLUMNS = {
    "inference": (
        *(*DATA, "seed", *CAPS_IF_MIXED, "fits", "failed", "bias", "sd"),
        *("mean_se", "coverage", "delta_median", "delta_max", "store"),
    ),
    "timing": (
        *(*DATA, "seed", *CAPS_IF_MIXED, "warmup", "fits", "processes", "failed"),
        *("median_s", "least_s", "most_s", "low_s", "high_s"),
        *("cold_s", "peak_gib", "check", "store"),
    ),
    "reach": (
        *("label", "w", "mask", "x", "beta_set", "k", "rho", "seed"),
        *("cap_gib", "fit_seconds"),
        *("largest_n", "finite", "peak_gib"),
        *("failed_n", "outcome", "stage", "message"),
    ),
}
TABLES = {"inference": accuracy, "timing": timings, "reach": reach}


def summary(*paths) -> str:
    """The results in one or more directories: a table per mode and machine."""
    fits = load(*paths)
    if fits.empty:
        return "no fits recorded"
    out = []
    for (mode, machine), part in fits.groupby(["mode", "machine"], sort=False):
        table = TABLES[mode](part)
        out += [f"{mode} mode, {machine}", ""]
        if table.empty:
            out += ["no fit ended well", ""]
            continue
        names = [c for c in COLUMNS[mode] if c in table]
        names = [  # one value everywhere: not worth a column
            c
            for c in names
            if c not in (*IF_MIXED, *CAPS_IF_MIXED)
            or table[c].nunique(dropna=False) > 1
        ]
        if mode == "reach" and not table["finite"].eq(False).any():
            names.remove("finite")
        by = [c for c in ("w", "mask", "x", "beta_set", "rho", "k", "n") if c in table]
        table = table.sort_values([*by, "label"])
        rows = [names]
        for row in table.to_dict("records"):
            rows.append([_shown(c, row[c]) for c in names])
        out += [*_table(rows), ""]
    return "\n".join(out[:-1])
