"""Records: a directory with one line per run and one line per fit.

==================  =====================================================
``runs.jsonl``      two lines per run: the system and settings when it
                    starts, the outcome counts when it ends
``fits.jsonl``      one line per fit, written as soon as the fit ends
``design-*.toml``   each design that was run, named by its hash; ``.json`` if
                    it was given as a dict
``beta-*.toml``     its ``beta_file``, if it has one, named by the same hash
==================  =====================================================

:func:`load` reads one or more of them into a table with one row per fit.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .._common import (
    APPROX_SE,
    EXACT_REL,
    EXACT_SPATIAL_ABS,
    _jsonable,
    beta_for,
)
from .design import CONFIG_DEFAULTS, ESTIMATORS, ML, ORDER

Z = 1.959963984540054  # 97.5% point of the standard normal
FITTED = ("ok", "not finite")  # outcomes that --retry-failed does not repeat
# what must not change within one store: (name in the run record, in words)
SAME = (
    ("machine", "machine"),
    ("code_fingerprint", "code of torchspreg or the engine"),
    ("python", "Python version"),
    ("packages", "package versions"),
)
# columns that load() copies from the run's record to its fits; ram_gib is its
# memory_gib, a name that a fit's record uses for its cap
FROM_RUN = (
    "design_name",
    "design_hash",
    "torchspreg",
    "git_commit",
    "code_modified",
    "cpu",
    "cpu_count",
    "ram_gib",
    "gpu",
    "platform",
)
# what only some outcomes record; load() always has these columns
SOMETIMES = (
    *("beta", "se_beta", "spatial", "se_spatial", "logll", "message", "stage"),
    *("beta_set", "var_xb", "stopped_by", "disk_free_gib", "swap_peak_gib"),
    *("weights_s", "fit_s", "cold_s", "samples_s", "peak_gib", "cuda_peak_gib"),
    *("memory_gib", "fit_seconds", "warmup", "fits"),
)
SCENARIO = ("model", "n", "k", "rho", "w", "mask", "x", "beta_set")


class StoreError(RuntimeError):
    """Records that this run must not be added to."""


def note_beta(
    known: dict, row: dict, where, advice="give the new set another name or directory"
) -> None:
    """Note a row's true coefficients; a set must mean the same ones everywhere."""
    if not row.get("beta_set"):
        return
    name = row["beta_set"], row["k"]
    if known.setdefault(name, list(row["beta_true"])) != list(row["beta_true"]):
        raise StoreError(
            f"[beta.{name[0]}] has other values for k = {name[1]} in {where}; {advice}"
        )


def _lines(path: Path) -> Iterator[dict]:
    """The complete lines of a file; a line cut off by a crash is left out."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n"):
                yield json.loads(line)


def _drop_partial_line(path: Path) -> None:
    if not path.exists():
        return
    with path.open("rb+") as f:
        data = f.read()
        f.truncate(data.rfind(b"\n") + 1)


def _lock(f) -> bool:
    """Lock an open file until it is closed or the process ends."""
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt

        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


class Store:
    """The records of a design, open for one run at a time."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._guard = (self.path / ".lock").open("w")
        if not _lock(self._guard):
            self._guard.close()
            raise StoreError(f"another run is writing to {self.path}")
        for name in ("runs.jsonl", "fits.jsonl"):
            _drop_partial_line(self.path / name)
        self.runs = [
            r for r in _lines(self.path / "runs.jsonl") if r["event"] == "start"
        ]
        self.outcomes = {}  # (point ID, replication) -> its last outcome
        self.reasons = {}  # the same, if it was not run -> message and stopped_by
        self.hashes = {}  # dataset -> its hash
        self.betas = {}  # (set of true coefficients, k) -> its vector
        for row in _lines(self.path / "fits.jsonl"):
            self._note(row)
        self._fits = (self.path / "fits.jsonl").open("a", encoding="utf-8")

    def _note(self, row: dict) -> None:
        key = row["id"], row["r"]
        self.outcomes[key] = row["outcome"]
        if row["outcome"] in ("not tried", "cannot run"):
            self.reasons[key] = row.get("message"), row.get("stopped_by")
        if row.get("data_hash"):
            self.hashes[dataset_key(row)] = row["data_hash"]
        note_beta(self.betas, row, self.path)

    def check_same(self, system: dict, mode: str) -> list[str]:
        """What differs between this run and the ones already recorded."""
        if not self.runs:
            return []
        out = {}  # a dict: each difference once, in order
        for old in self.runs:  # a mixed store differs from some of its runs
            if old["mode"] != mode:
                raise StoreError(
                    f"{self.path} holds records of {old['mode']} mode, not {mode}"
                )
            for name, words in SAME:
                was, now = old[name], system[name]
                if was == now:
                    continue
                if isinstance(now, dict):
                    changed = [k for k in now if now[k] != was.get(k)]
                    was = {k: was.get(k) for k in changed}
                    now = {k: now[k] for k in changed}
                out[f"{words}: {was} before, {now} now"] = None
        return list(out)

    def done(self, retry_failed: bool) -> set[tuple[str, int]]:
        """What a run leaves alone. What could not run (a full disk) is no result."""
        return {
            key
            for key, outcome in self.outcomes.items()
            if outcome in FITTED or not (retry_failed or outcome == "cannot run")
        }

    def add_run(self, record: dict) -> None:
        with (self.path / "runs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=_jsonable) + "\n")

    def add_fit(self, row: dict) -> None:
        self._fits.write(json.dumps(row, default=_jsonable) + "\n")
        self._fits.flush()
        self._note(row)

    def close(self) -> None:
        self._fits.close()
        self._guard.close()


def dataset_key(row: dict) -> tuple:
    """Names the dataset of a fit. In timing mode ``r`` counts processes, which
    all fit the first one."""
    r = row["r"] if row["mode"] == "inference" else 0
    # .get: records of v0.3.0 have no beta_set
    return (*(row.get(name) for name in SCENARIO), row["seed"], r)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _read_rows(path: Path) -> list[dict]:
    """The last record of every fit, with its run's columns."""
    path = Path(path)
    if not (path / "fits.jsonl").exists():
        raise FileNotFoundError(f"no fits recorded in {path}")
    runs = {
        r["run"]: {k: r.get("memory_gib" if k == "ram_gib" else k) for k in FROM_RUN}
        for r in _lines(path / "runs.jsonl")
        if r["event"] == "start"
    }
    last = {}
    for row in _lines(path / "fits.jsonl"):
        last[row["id"], row["r"]] = row
    fitted = {id_ for id_, r in last if r is not None}
    # a design that grew can turn a reference into a measured point as well
    roles = {row["id"]: row["role"] for row in last.values()}
    return [
        {
            **row,
            **runs.get(row["run"], {}),
            "role": roles[row["id"]],
            "store": str(path),
        }
        for (id_, r), row in last.items()
        if r is not None or id_ not in fitted  # a raised limit let it run
    ]


def _is_reference(row: dict) -> bool:
    if row["outcome"] != "ok":
        return False
    if row["estimator"] in ML:
        usual = "sparse" if row["w"] == "knn" else "raster"
        return (row["library"], row["method"], row["dtype"], row["w_repr"]) == (
            "torchspreg",
            "lu",
            "float64",
            usual,
        )
    return row["library"] == "spreg"


def _trust(row: dict) -> tuple:
    """Ranks references that differ only in the traces of their standard errors.

    Dense traces are exact; then come the settings the engine's own references
    use, then more probes. Never the order in the file, which is shuffled.
    """
    probes, batch = row.get("trace_probes"), row.get("trace_probe_batch")
    usual = tuple(CONFIG_DEFAULTS[k] for k in ("trace_probes", "trace_probe_batch"))
    dense = row.get("vm_traces") == "dense"
    return dense, (probes, batch) == usual, probes or 0, batch or 0, row["id"]


def _find_references(rows: list[dict]) -> dict[tuple, dict]:
    """``{(dataset, estimator): row}``, the most trusted one of each."""
    out = {}
    for row in sorted(filter(_is_reference, rows), key=_trust):
        out[dataset_key(row), row["estimator"]] = row
    return out


def _deltas(row: dict, refs: dict) -> dict:
    """Distances to the reference, in the reference's standard errors."""
    none = {"reference": None, "delta_spatial": None, "delta_beta": None}
    if row["outcome"] != "ok":
        return none
    data = dataset_key(row)
    ref = refs.get((data, row["estimator"]))
    if ref is None or ref["id"] == row["id"] or ref["data_hash"] != row["data_hash"]:
        return none
    if _is_reference(row):  # the same fit with the other kind of traces
        return none
    se = ref
    if row["estimator"] == "GM_Error":  # its lambda has no standard error
        se = refs.get((data, "GM_Error_Hom"))
        if se is not None and se["data_hash"] != row["data_hash"]:
            se = None
    spatial = None
    if se is not None:
        spatial = abs(row["spatial"] - ref["spatial"]) / se["se_spatial"]
    beta = np.abs(np.subtract(row["beta"], ref["beta"])) / ref["se_beta"]
    return {
        "reference": ref["id"],
        "delta_spatial": spatial,
        "delta_beta": beta.tolist(),
    }


def _check(row: dict, refs: dict, deltas: dict) -> str | None:
    """Whether a timed fit reproduces its reference; None without one.

    An exact method in float64 must be within 1e-6: the spatial parameter
    absolute, the log-likelihood relative, and a beta relative to the larger of
    itself and its standard error, since it can be 0; else it ``failed``.
    Any other fit is ``flagged`` beyond 0.25 standard errors. So is a fit that
    is not finite, with or without a reference.
    """
    if row["mode"] != "timing":
        return None
    approximate = row["method"] in ORDER or row["dtype"] != "float64"
    if row["outcome"] == "not finite":
        return "flagged" if approximate else "failed"
    if deltas["reference"] is None:
        return None
    if approximate:
        if max(deltas["delta_beta"]) > APPROX_SE:
            return "flagged"
        if deltas["delta_spatial"] is None:  # no standard error to measure it in
            return None
        return "ok" if deltas["delta_spatial"] <= APPROX_SE else "flagged"
    ref = refs[dataset_key(row), row["estimator"]]

    def relative(name, least=0.0):
        a, b = np.asarray(row[name], float), np.asarray(ref[name], float)
        size = np.maximum(np.abs(b), least)
        return np.max(np.abs(a - b) / np.maximum(size, np.finfo(float).tiny))

    ok = abs(row["spatial"] - ref["spatial"]) <= EXACT_SPATIAL_ABS
    ok &= relative("beta", ref["se_beta"]) <= EXACT_REL
    if row["logll"] is not None and ref["logll"] is not None:
        ok &= relative("logll") <= EXACT_REL
    return "ok" if ok else "failed"


def _interval(estimate, se) -> tuple:
    if estimate is None or se is None:
        return None, None
    half = Z * np.asarray(se)
    return (np.asarray(estimate) - half).tolist(), (estimate + half).tolist()


def load(*paths):
    """One row per fit of the given stores, as a pandas DataFrame.

    Added to what was recorded: 95% intervals ``estimate +/- 1.96 se`` and the
    distances ``delta_*`` to the reference fitted to the same dataset, in its
    standard errors. They are computed here, so references fitted later also
    serve earlier fits. Columns of coefficients hold lists, the constant
    first; :func:`coefficients` gives them one row each. The true values are
    ``beta_true`` and ``rho``, the spatial parameter of either model.
    """
    import pandas as pd

    out, betas = [], {}
    for path in paths:
        rows = _read_rows(path)
        for row in rows:
            note_beta(betas, row, path, "read the directories one by one")
        refs = _find_references(rows)
        for row in rows:
            low, high = _interval(row.get("beta"), row.get("se_beta"))
            slow, shigh = _interval(row.get("spatial"), row.get("se_spatial"))
            deltas = _deltas(row, refs)
            out.append(
                {
                    **dict.fromkeys(SOMETIMES),
                    **row,
                    # records of v0.3.0 do not have them
                    "beta_true": row.get("beta_true") or beta_for(row["k"]).tolist(),
                    "beta_low": low,
                    "beta_high": high,
                    "spatial_low": slow,
                    "spatial_high": shigh,
                    **deltas,
                    "delta_beta_max": max(deltas["delta_beta"] or [np.nan]),
                    "check": _check(row, refs, deltas),
                    "median_s": np.median(row.get("samples_s") or [np.nan]),
                }
            )
    table = pd.DataFrame(out)
    if table.empty:  # stopped before its first fit
        return table
    table["r"] = table["r"].astype("Int64")  # missing if the point cannot run
    numbers = ("spatial", "se_spatial", "spatial_low", "spatial_high")
    times = ("weights_s", "fit_s", "cold_s")
    for name in (*numbers, "delta_spatial", *times, "peak_gib"):
        table[name] = table[name].astype(float)  # None -> NaN
    return table


def coefficients(table):
    """One row per coefficient of each fit in a :func:`load` table."""
    import pandas as pd

    keep = [
        c
        for c in (
            *("store", "id", "r", "seed", "label"),
            *("library", "estimator", "method"),
            *SCENARIO,
        )
        if c in table
    ]
    out = []
    for row in table[table["outcome"] == "ok"].to_dict("records"):
        base = {c: row[c] for c in keep}
        spatial = "rho" if ESTIMATORS[row["estimator"]] == "lag" else "lambda"
        names = ["constant", *(f"x{j}" for j in range(1, row["k"] + 1)), spatial]
        deltas = row["delta_beta"]  # an array if the table was saved as Parquet
        columns = {
            "true": [*row["beta_true"], row["rho"]],
            "estimate": [*row["beta"], row["spatial"]],
            "se": [*row["se_beta"], row["se_spatial"]],
            "low": [*row["beta_low"], row["spatial_low"]],
            "high": [*row["beta_high"], row["spatial_high"]],
            "delta": [
                *(deltas if np.ndim(deltas) else [np.nan] * (row["k"] + 1)),
                row["delta_spatial"],
            ],
        }
        for j, name in enumerate(names):
            out.append(
                {**base, "parameter": name, **{c: v[j] for c, v in columns.items()}}
            )
    return pd.DataFrame(out)


# what names a configuration in the tables below
CONFIG = ("label", "library", "estimator", "method", "device", "dtype", "w_repr")


# what names a point there: two stores or machines are never pooled
POINT = ["machine", "store", "id"]
SETTINGS = ("seed", "memory_gib", "fit_seconds")


def accuracy(table):
    """One row per inference point of a :func:`load` table: its spatial parameter.

    ``bias``, ``sd`` and ``coverage`` (of the 95% interval) are over the
    replications that were fitted; ``failed`` counts the others. ``delta_*``
    is the distance to the reference in its standard errors.
    """
    import pandas as pd

    out = []
    tried = table[table["r"].notna() & (table["mode"] == "inference")]
    for _, rows in tried.groupby(POINT, sort=False):
        first, ok = rows.iloc[0], rows[rows["outcome"] == "ok"]
        covered = ok["spatial_low"].le(ok["rho"]) & ok["spatial_high"].ge(ok["rho"])
        has_se = ok["se_spatial"].notna().any()  # GM_Error has none
        out.append(
            {
                **{c: first.get(c) for c in (*POINT, *CONFIG, *SCENARIO, *SETTINGS)},
                "fits": len(ok),
                "failed": len(rows) - len(ok),
                "bias": (ok["spatial"] - ok["rho"]).mean(),
                "sd": ok["spatial"].std(),
                "mean_se": ok["se_spatial"].mean(),
                "coverage": covered.mean() if has_se else np.nan,
                "delta_median": ok["delta_spatial"].dropna().median(),
                "delta_max": ok["delta_spatial"].max(),
            }
        )
    return pd.DataFrame(out)


def reach(table):
    """One row per machine, caps, configuration and data but n: how far it got.

    ``largest_n`` is the largest n that was fitted, and ``finite`` is False if that
    fit has an estimate or standard error that is not. ``failed_n`` is the first one
    above it that failed, with its ``outcome``, ``stage`` and ``message``. If none
    failed, it is the first that was ``not tried``, with the failure at a smaller
    k in ``message``, or else the first that ``cannot run``. ``label`` is the
    configuration as the design writes it. A stop at the cap (``memory cap``) is
    not a failure of the hardware (``out of memory``). Without a cap ``cap_gib``
    is missing. ``peak_gib`` is that of the largest fit and ``failed_gib`` that of
    the failure.
    """
    import pandas as pd

    data = [c for c in SCENARIO if c != "n" and c in table]
    by = ["machine", "memory_gib", "fit_seconds", "label", *data, "seed"]
    out = []
    table = table[table["mode"] == "reach"]
    if table.empty:
        return pd.DataFrame()
    table = table.assign(label=table["series"]).explode("label")
    for key, rows in table.groupby(by, sort=False, dropna=False):
        ok = rows[rows["outcome"].isin(FITTED)].sort_values("n")
        best = ok.iloc[-1] if len(ok) else None
        largest = 0 if best is None else best["n"]
        bad = rows[~rows["outcome"].isin(FITTED)]
        bad = bad[bad["n"] > largest].sort_values("n")
        # failures come first, then what one at a smaller k left out: a rule at a
        # small n says nothing about what fits
        rank = bad["outcome"].map({"not tried": 1, "cannot run": 2}).fillna(0)
        bad = bad[rank == rank.min()]
        bad = None if bad.empty else bad.iloc[0]
        first, named = rows.iloc[0], dict(zip(by, key, strict=True))
        named["cap_gib"] = named.pop("memory_gib")

        def of(row, name):
            return None if row is None else row.get(name)

        out.append(
            {
                **named,
                "ram_gib": first.get("ram_gib"),
                "gpu": first.get("gpu"),
                "largest_n": of(best, "n"),
                "finite": None if best is None else best["outcome"] == "ok",
                "fit_s": of(best, "fit_s"),
                "peak_gib": of(best, "peak_gib"),
                "cuda_peak_gib": of(best, "cuda_peak_gib"),
                "failed_n": of(bad, "n"),
                "outcome": of(bad, "outcome"),
                "stage": of(bad, "stage"),
                "message": of(bad, "message"),
                "failed_gib": of(bad, "peak_gib"),
            }
        )
    out = pd.DataFrame(out)
    for name in ("largest_n", "failed_n"):
        if name in out:
            out[name] = out[name].astype("Int64")  # missing: none
    return out


RESAMPLES = 10_000


def _two_stage(samples: list[list[float]]) -> tuple[float, float]:
    """95% bootstrap interval of the median of process medians.

    It resamples processes, then fits within each: fits of one process are not
    independent. One process says nothing about the variation between
    processes, so it has no interval.
    """
    if len(samples) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    medians = np.empty((RESAMPLES, len(samples)))
    picked = rng.integers(0, len(samples), medians.shape)
    for i, x in enumerate(samples):  # RESAMPLES draws of each process's median
        draws = rng.integers(0, len(x), (RESAMPLES, len(samples), len(x)))
        chosen = np.median(np.asarray(x)[draws], axis=2)
        medians = np.where(picked == i, chosen, medians)
    low, high = np.percentile(np.median(medians, axis=1), [2.5, 97.5])
    return float(low), float(high)


def timings(table):
    """One row per timed point of a :func:`load` table, in seconds.

    ``median_s`` is the median of the process medians, ``least_s`` and
    ``most_s`` their range, ``low_s`` and ``high_s`` a 95% interval from a
    two-stage bootstrap: missing with one process, and too narrow with two to
    four (it covers about 60% with two). ``processes`` ended well, ``failed`` did
    not. ``warmup`` and ``fits`` are per process.
    """
    import pandas as pd

    out = []
    tried = table[table["r"].notna() & (table["mode"] == "timing")]
    tried = tried[tried["role"] != "reference"]
    for _, every in tried.groupby(POINT, sort=False):
        first, rows = every.iloc[0], every[every["median_s"].notna()]
        medians = rows["median_s"]
        low, high = _two_stage(list(rows["samples_s"]))
        checks = set(rows["check"].dropna())
        worst = [c for c in ("failed", "flagged", "ok") if c in checks]
        out.append(
            {
                **{c: first.get(c) for c in (*POINT, *CONFIG, *SCENARIO, *SETTINGS)},
                "warmup": first["warmup"],
                "fits": first["fits"],
                "processes": len(rows),
                "failed": len(every) - len(rows),
                "median_s": medians.median(),
                "least_s": medians.min(),
                "most_s": medians.max(),
                "low_s": low,
                "high_s": high,
                "cold_s": rows["cold_s"].dropna().median(),
                "peak_gib": rows["peak_gib"].max(),
                "check": worst[0] if worst else None,
            }
        )
    return pd.DataFrame(out)
