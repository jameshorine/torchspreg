"""Design files: what to simulate and what to fit, checked before anything runs.

A design file (TOML) crosses the lists in its ``[[data]]`` blocks with the
lists in its ``[[config]]`` blocks::

    name = "example"
    mode = "inference"               # inference, timing or reach
    seed = 0                         # base seed of the data and probes
    order_seed = 0                   # seed of the run order

    [per_n]                          # one value, or one per n
    replications = { 1000 = 200, 10_000 = 50 }
    reference_first = 20             # reference on the first 20 replications

    [[data]]
    n = [1000, 10_000]
    k = [2, 8]
    w = ["rook", "knn"]
    rho = 0.7

    [[config]]
    estimator = ["ML_Lag", "ML_Error"]
    method = "cheb"
    order = [60, 120]

    [[config]]
    estimator = "ML_Lag"
    library = "spreg"
    method = "lu"
    first = 20                       # the first 20 replications; or one per n

``[beta.<name>]`` tables, in the design or in its ``beta_file``, hold named sets
of true coefficients, one vector per k; ``beta = "<name>"`` in a ``[[data]]``
block uses one.

:func:`load_design` returns the :class:`Design`: one :class:`Point` for every
data setting and configuration, with its ID, its number of fits and, if it
cannot run, the reason. Rules:

* The estimator sets the model of the data, so no block names a model.
* Settings a configuration does not use are dropped (``lu`` crossed with two
  orders is one configuration), and equal points are merged.
* A point that cannot run is kept with its reason. A block none of whose
  points can ever run, an unknown setting and a bad value are errors.
* Reach mode needs ``memory_gib`` in ``[limits]``: a cap, or ``"none"`` together
  with ``fit_seconds``.
* References are points of their own, added where they are missing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from itertools import product
from pathlib import Path

import numpy as np

from .data import MASKS, REGRESSORS, WEIGHTS, Scenario

MODES = ("inference", "timing", "reach")
SIZES = tuple(10**p for p in range(3, 9))  # nominal n: decades only

# estimator -> model of its data. SpatialLag and SpatialError are the core
# classes that ML_Lag and ML_Error wrap.
ESTIMATORS = {
    "ML_Lag": "lag",
    "ML_Error": "error",
    "SpatialLag": "lag",
    "SpatialError": "error",
    "GM_Lag": "lag",
    "GM_Error": "error",
    "GM_Error_Hom": "error",
}
ML = ("ML_Lag", "ML_Error", "SpatialLag", "SpatialError")
CORE = ("SpatialLag", "SpatialError")  # torchspreg only
EXACT = ("lu", "ord", "full")
METHODS = (*EXACT, "cheb", "mc")
ORDER = {"cheb": 120, "mc": 100}  # the package's defaults
DENSE_TRACES_MAX_N = 5000  # vm_traces="auto" is dense up to here

DATA_DEFAULTS = {"w": "rook", "mask": "holes", "x": "smooth", "beta": None}
CONFIG_DEFAULTS = {
    "library": "torchspreg",
    "method": None,  # required by the ML estimators
    "order": None,  # ORDER[method]
    "probes": 32,
    "vm_traces": "auto",
    "trace_probes": 32,
    "trace_probe_batch": 16,
    "w_repr": "auto",  # raster for rook and queen, sparse for kNN
    "device": "cpu",
    "dtype": "auto",  # float64, or float32 on MPS
}
CHOICES = {
    "w": WEIGHTS,
    "mask": MASKS,
    "x": REGRESSORS,
    "estimator": tuple(ESTIMATORS),
    "library": ("torchspreg", "spreg"),
    "method": METHODS,
    "vm_traces": ("auto", "dense", "stochastic"),
    "w_repr": ("auto", "raster", "sparse"),
    "device": ("cpu", "cuda", "mps"),
    "dtype": ("auto", "float64", "float32"),
    "reference_traces": ("auto", "dense", "stochastic"),
}
TRACES = ("vm_traces", "trace_probes", "trace_probe_batch")

# Largest nominal n per mode (None: no limit). GM and GMM have none in either
# library: spreg's reach 10^8 too. In reach mode the memory and time caps decide.
LIMITS = {
    "inference": {
        "lu": 10**6,
        "ord": 10**4,
        "full": 10**4,
        "spreg_ml": 10**4,
        "dense_traces": 10**4,
        "reference": None,
    },
    "timing": {
        "lu": 10**5,
        "ord": 10**4,
        "full": 10**4,
        "spreg_ml": 10**4,
        "dense_traces": 10**4,
        "reference": None,
    },
    "reach": dict.fromkeys(
        ("lu", "ord", "full", "spreg_ml", "dense_traces", "reference")
    ),
}
CAPS = ("memory_gib", "fit_seconds")  # of one fit process; None: no cap
NO_CAP = "none"  # memory_gib in reach mode: no cap; fit_seconds is then required


def _by_size(up_to_1e6, at_1e7, at_1e8) -> dict[int, int]:
    return dict.fromkeys(SIZES[:4], up_to_1e6) | {10**7: at_1e7, 10**8: at_1e8}


# Settings with one value per n, by mode; None: must be given for every n
PER_N = {
    "inference": {
        "replications": None,
        "reference_first": dict.fromkeys(SIZES, 0),
        "reference_traces": dict.fromkeys(SIZES, "auto"),
        "ord_first": dict.fromkeys(SIZES, 20),  # the default first of ord
    },
    "timing": {
        "processes": _by_size(5, 1, 1),
        "fits": _by_size(6, 10, 5),  # timed fits per process
        "spreg_fits": _by_size(3, 5, 5),
        "warmup": dict.fromkeys(SIZES, 2),
        "reference_traces": dict.fromkeys(SIZES, "auto"),
    },
    "reach": {},
}


class DesignError(ValueError):
    """A design file that cannot be run as written."""


# ---------------------------------------------------------------------------
# configurations and points
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """One way to fit a dataset. None marks a setting the fit does not use."""

    estimator: str
    library: str
    method: str | None = None
    order: int | None = None
    probes: int | None = None
    vm_traces: str | None = None
    trace_probes: int | None = None
    trace_probe_batch: int | None = None
    w_repr: str | None = None
    device: str = "cpu"
    dtype: str = "float64"

    @property
    def settings(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class Point:
    """One configuration on one data setting.

    ``series`` names the configurations as the design writes them. ``auto`` can
    stand for different settings at different n, and two written ones can be the
    same fit at one n, so a point can belong to several. Reach mode follows them.

    ``runs`` counts replications (inference) or fresh processes (timing,
    reach); each run has a cold fit, ``warmup`` fits and ``fits`` timed ones
    in timing mode, and one fit otherwise. ``reason`` says why a point cannot
    run.
    """

    scenario: Scenario
    config: Config
    role: str  # "measured", "reference" or "both"
    runs: int
    fixed: tuple[tuple[str, object], ...]  # other settings that name the point
    reason: str | None = None
    series: tuple[str, ...] = ()
    warmup: int | None = None
    fits: int | None = None

    @cached_property
    def id(self) -> str:
        """Names the point in the records: every setting but ``runs``.

        So raising the replications or processes only adds runs.
        """
        text = json.dumps(
            {
                "scenario": json.loads(self.scenario.key),
                "config": self.config.settings,
                **dict(self.fixed),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    @property
    def label(self) -> str:
        """Short name of the configuration; leaves out automatic choices."""
        return _label(self.config, self.scenario.n, self.scenario.w)

    @property
    def n_fits(self) -> int:
        """Fits to run, cold and warm-up ones included; 0 if it cannot run."""
        if self.reason:
            return 0
        if self.fits is None:
            return self.runs
        return self.runs * (1 + self.warmup + self.fits)


@dataclass(frozen=True)
class Design:
    """A checked design; make one with :func:`load_design`."""

    name: str
    mode: str
    seed: int
    order_seed: int
    limits: dict
    points: tuple[Point, ...]
    hash: str  # SHA-256 of the design file, and of its beta_file
    overrides: dict
    notes: tuple[str, ...] = ()
    files: dict[str, bytes] = field(default_factory=dict)  # both, for the records

    @property
    def runnable(self) -> tuple[Point, ...]:
        return tuple(p for p in self.points if not p.reason)

    @property
    def in_order(self) -> tuple[Point, ...]:
        """The points as reach mode runs them: up in k, then in n.

        After that one dataset after another, each with its configurations as the
        design lists them. The other modes shuffle their work.
        """
        if self.mode != "reach":
            return self.points
        # a dataset has the place of its last point, as in v0.3.0
        places = {p.scenario: i for i, p in enumerate(self.points)}

        def place(p):
            return p.scenario.k, p.scenario.n, places[p.scenario]

        return tuple(sorted(self.points, key=place))

    @property
    def n_fits(self) -> int:
        return sum(p.n_fits for p in self.points)

    @property
    def n_datasets(self) -> int:
        """Datasets to simulate: replications in inference mode, else one each."""
        most = {}
        for p in self.runnable:
            runs = p.runs if self.mode == "inference" else 1
            most[p.scenario] = max(runs, most.get(p.scenario, 0))
        return sum(most.values())


# ---------------------------------------------------------------------------
# reading and checking values
# ---------------------------------------------------------------------------
def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _integer(name: str, value, least: int) -> int:
    ok = isinstance(value, int) or (_is_number(value) and math.isfinite(value))
    if not ok or isinstance(value, bool) or value % 1 or value < least:
        raise DesignError(f"{name} must be an integer >= {least}, not {value!r}")
    return int(value)


def _value(name: str, value):
    """One value of a data, configuration or per-n setting, checked."""
    if name in CHOICES:
        if value not in CHOICES[name]:
            allowed = ", ".join(CHOICES[name])
            raise DesignError(f"{name} must be one of {allowed}; not {value!r}")
        return value
    if name == "n":
        n = _integer("n", value, 1)
        if n not in SIZES:
            raise DesignError(f"n must be a power of ten from 10^3 to 10^8, not {n:,}")
        return n
    if name == "rho":
        if not _is_number(value) or not -1.0 < value < 1.0:
            raise DesignError(f"rho must be a number inside (-1, 1), not {value!r}")
        return float(value) + 0.0
    if name == "beta":
        if not isinstance(value, str) or not value:
            raise DesignError(f"beta must name a [beta.<name>] table, not {value!r}")
        return value
    return _integer(name, value, _LEAST.get(name, 1))


FIRST = "first"  # [[config]]: fit only the first replications; not crossed

_LEAST = dict.fromkeys(
    ("seed", "order_seed", "reference_first", "ord_first", "warmup"), 0
) | {"order": 3}  # the package's own minimum


def _reject_unknown(where: str, given, allowed, hints=None) -> None:
    for name in given:
        if name not in allowed:
            hint = (hints or {}).get(name, f"known: {', '.join(allowed)}")
            raise DesignError(f"{where}: unknown setting {name!r}; {hint}")


def _cross(where: str, block: dict, defaults: dict, required) -> list[dict]:
    """Every combination of a block's lists, as complete settings."""
    if not isinstance(block, dict):
        raise DesignError(f"{where} must be a table, not {block!r}")
    hints = (
        {"model": "the estimator sets the model"}
        if "n" in required
        else {"seed": "the engine seeds the probes from the design's seed"}
    )
    others = () if "n" in required else (FIRST,)
    _reject_unknown(where, block, (*required, *defaults, *others), hints)
    for name in required:
        if name not in block:
            raise DesignError(f"{where}: {name} is missing")
    levels = {}
    for name, value in block.items():
        if name in others:
            continue
        values = value if isinstance(value, list) else [value]
        if not values:
            raise DesignError(f"{where}: {name} is an empty list")
        try:
            levels[name] = list(dict.fromkeys(_value(name, v) for v in values))
        except DesignError as e:
            raise DesignError(f"{where}: {e}") from None
    return [
        {**defaults, **dict(zip(levels, combo, strict=True))}
        for combo in product(*levels.values())
    ]


def _table_per_n(name: str, value, sizes, where: str = "[per_n] ") -> dict[int, object]:
    """A setting given as one value, or as a table of one per n."""
    if not isinstance(value, dict):
        return dict.fromkeys(sizes, _value(name, value))
    table = {}
    for key, v in value.items():
        try:
            n = int(key)
        except ValueError:
            raise DesignError(f"{where}{name}: {key!r} is not an n") from None
        if n not in sizes:
            raise DesignError(f"{where}{name}: no data block has n = {n:,}")
        if n in table:
            raise DesignError(f"{where}{name} gives n = {n:,} twice")
        table[n] = _value(name, v)
    return table


def _firsts(mode: str, blocks: list[dict], sizes) -> list[dict[int, int]]:
    """``{n: replications}`` of each configuration block's ``first``."""
    out = []
    for i, block in enumerate(blocks, 1):
        if FIRST not in block:
            out.append({})
            continue
        if mode != "inference":
            raise DesignError(f"[[config]] {i}: first belongs to inference mode")
        try:
            out.append(_table_per_n(FIRST, block[FIRST], sizes, ""))
        except DesignError as e:
            raise DesignError(f"[[config]] {i}: {e}") from None
    return out


def _per_n(mode: str, given: dict, sizes, keep) -> dict[str, dict]:
    """Each per-n setting as ``{n: value}``, for the sizes to keep."""
    known = PER_N[mode]
    elsewhere = {name: f"it belongs to {m} mode" for m in MODES for name in PER_N[m]}
    _reject_unknown(f"[per_n] in {mode} mode", given, known, elsewhere)
    out = {}
    for name, default in known.items():
        table = _table_per_n(name, given.get(name, {}), sizes)
        missing = [n for n in keep if n not in table]
        if default is None and missing:
            listed = ", ".join(f"{n:,}" for n in missing)
            raise DesignError(f"[per_n] {name} is missing for n = {listed}")
        out[name] = {n: table[n] if n in table else default[n] for n in keep}
    return out


def _limits(mode: str, given: dict) -> dict:
    """The largest nominal n per method, and the caps of a fit process."""
    known = LIMITS[mode] | dict.fromkeys(CAPS)
    _reject_unknown("[limits]", given, known)
    out = dict(known)
    for name, value in given.items():
        if name == "memory_gib" and value == NO_CAP:
            if mode != "reach":
                raise DesignError(f"[limits] memory_gib = {NO_CAP!r} is for reach mode")
        elif name in CAPS:
            if not _is_number(value) or not 0 < value <= 1e9:
                more = ""
                if (mode, name) == ("reach", "memory_gib"):
                    more = f", or {NO_CAP!r}"
                raise DesignError(
                    f"[limits] {name} must be positive{more}, not {value!r}"
                )
            out[name] = float(value)  # 8 and 8.0 are one cap
        else:
            out[name] = _integer(f"[limits] {name}", value, 0)
    if mode == "reach" and out["memory_gib"] is None:
        if "memory_gib" not in given:
            raise DesignError(
                "[limits] memory_gib is missing: reach mode needs a cap, "
                f"or {NO_CAP!r} and fit_seconds"
            )
        if out["fit_seconds"] is None:
            raise DesignError(
                f"[limits] memory_gib = {NO_CAP!r} needs fit_seconds: "
                "nothing else would stop a fit that goes on in swap"
            )
    return out


# ---------------------------------------------------------------------------
# true coefficients
# ---------------------------------------------------------------------------
def _beta_sets(tables) -> dict[str, dict[int, tuple]]:
    """``{name: {k: vector}}`` of ``[beta.<name>]`` tables, checked."""
    if not isinstance(tables, dict):
        raise DesignError("[beta] must hold tables, as in [beta.<name>]")
    out = {}
    for name, table in tables.items():
        if not name or not isinstance(table, dict):
            raise DesignError(
                f"[beta] {name!r} must be a named set of vectors, one per k, as in "
                "[beta.<name>]"
            )
        out[name] = {}
        for key, vector in table.items():
            where = f"[beta.{name}] {key}"
            try:
                k = int(key)
            except ValueError:
                k = 0
            if k < 1:
                raise DesignError(f"{where}: {key!r} is not a k")
            if k in out[name]:
                raise DesignError(f"{where}: k = {k} is given twice")
            if not isinstance(vector, list) or len(vector) != k + 1:
                raise DesignError(
                    f"{where} must be a list of {k + 1} numbers, the constant first"
                )
            # an integer can be too large for a float
            if not all(_is_number(v) and abs(v) <= sys.float_info.max for v in vector):
                raise DesignError(f"{where}: every value must be a finite number")
            out[name][k] = tuple(float(v) for v in vector)
    return out


def _read_betas(raw: dict, folder: Path) -> tuple[dict, bytes | None]:
    """The sets of a design and its ``beta_file``, and the content of the file."""
    sets = _beta_sets(raw.get("beta", {}))
    if "beta_file" not in raw:
        return sets, None
    name = raw["beta_file"]
    if not isinstance(name, str) or not name:
        raise DesignError(f"beta_file must be a path, not {name!r}")
    path = (folder / name).absolute()
    try:
        content = path.read_bytes()
    except OSError as e:
        raise DesignError(f"beta_file {name}: {e.strerror}: {path}") from None
    table = _parse(content, name)
    _reject_unknown(f"beta_file {name}", table, ("beta",))
    try:
        more = _beta_sets(table.get("beta", {}))
    except DesignError as e:
        raise DesignError(f"beta_file {name}: {e}") from None
    if twice := sorted(sets.keys() & more.keys()):
        raise DesignError(f"[beta.{twice[0]}] is in the design and in its beta_file")
    return sets | more, content


def _check_betas(data: list[list[dict]], sets: dict) -> None:
    """Every set that a block uses exists and has a vector for its every k."""
    for i, block in enumerate(data, 1):
        for name, k in sorted({(d["beta"], d["k"]) for d in block if d["beta"]}):
            if name not in sets:
                known = ", ".join(sets) or "none"
                raise DesignError(
                    f"[[data]] {i}: there is no [beta.{name}]; known: {known}"
                )
            if k not in sets[name]:
                raise DesignError(f"[[data]] {i}: [beta.{name}] has no k = {k}")


# ---------------------------------------------------------------------------
# configurations on data
# ---------------------------------------------------------------------------
def _auto(device: str, n: int, w: str) -> dict:
    """What ``auto`` stands for."""
    return {
        "dtype": "float32" if device == "mps" else "float64",
        "w_repr": "sparse" if w == "knn" else "raster",
        "vm_traces": "dense" if n <= DENSE_TRACES_MAX_N else "stochastic",
    }


def _label(c: Config, n: int, w: str, raw: dict | None = None) -> str:
    """Short name of a configuration; with ``raw``, the same name at every n."""
    parts = [c.estimator] + ([c.method] if c.method else [])
    if c.library == "spreg":
        return " ".join(["spreg", *parts])
    if c.order:
        parts.append(f"{c.order}x{c.probes}")
    parts += [c.device, c.dtype]
    usual = CONFIG_DEFAULTS | _auto(c.device, n, w)
    given = asdict(c)
    if raw and c.vm_traces:  # as written: what auto stands for depends on n
        usual["vm_traces"] = "auto"
        given |= {name: raw[name] for name in TRACES}
        if raw["vm_traces"] == "dense":
            given |= dict.fromkeys(TRACES[1:])
    for name in ("w_repr", *TRACES):
        value = given[name]
        if value is not None and value != usual[name]:
            parts.append(f"{name}={value}")
    return " ".join(parts)


def _resolve(raw: dict, n: int, w: str) -> Config:
    """The settings a fit really uses, with every ``auto`` filled in."""
    est, ml = raw["estimator"], raw["estimator"] in ML
    if raw["library"] == "spreg":  # float64 on the CPU, its own W
        return Config(est, "spreg", raw["method"] if ml else None)
    auto = _auto(raw["device"], n, w)
    dtype, w_repr, traces = (
        auto[name] if raw[name] == "auto" else raw[name]
        for name in ("dtype", "w_repr", "vm_traces")
    )
    c = Config(est, "torchspreg", w_repr=w_repr, device=raw["device"], dtype=dtype)
    if not ml:
        return c
    method = raw["method"]
    c = replace(c, method=method, vm_traces=traces)
    if method in ORDER:
        c = replace(c, order=raw["order"] or ORDER[method], probes=raw["probes"])
    if traces == "stochastic":
        c = replace(
            c,
            trace_probes=raw["trace_probes"],
            trace_probe_batch=raw["trace_probe_batch"],
        )
    return c


def _never(c: Config, w: str) -> str | None:
    """Why no size of this data can be fitted this way, if so."""
    if c.library == "spreg":
        if c.estimator in CORE:
            return f"spreg has no {c.estimator}"
        if c.method in ORDER:
            return f"spreg has no {c.method} method"
        return None
    if c.w_repr == "raster" and w == "knn":
        return "kNN weights have no raster form"
    if c.method == "cheb" and w == "knn":
        return "cheb needs weights with a real spectrum; kNN weights are not symmetric"
    if c.method in EXACT and c.device != "cpu":
        return f"{c.method} computes its log-determinant on the CPU"
    if c.device == "mps" and c.dtype == "float64":
        return "MPS has no float64"
    return None


def _too_many(k: int, n: int) -> str | None:
    """GM_Lag's instruments are the widest matrix: 2 k + 1 columns."""
    if 2 * k + 1 >= 0.9 * n:  # the actual n can be a little below the nominal
        return "k is too large for n (2 k + 1 must stay below 0.9 n)"
    return None


def _over_limit(c: Config, n: int, limits: dict, reference: bool) -> str | None:
    names = []
    if c.library == "spreg" and c.method:
        names.append("spreg_ml")  # dense standard errors, whatever the method
    elif c.method in EXACT:
        names.append(c.method)
    if c.vm_traces == "dense":
        names.append("dense_traces")
    if reference:
        names.append("reference")
    for name in names:
        if limits[name] is not None and n > limits[name]:
            return f"over the {name} limit (n <= {limits[name]:,})"
    return None


def _references(c: Config, traces: str) -> list[dict]:
    """Settings of the fits that ``c`` is compared with.

    ML: ``lu`` in float64 on the CPU. GM and GMM: the same spreg class. The
    lambda of ``GM_Error`` has no standard error, so its difference is
    measured in ``GM_Error_Hom``'s, from spreg on the same data.
    """
    if c.estimator in ML:
        return [
            {"estimator": c.estimator, "method": "lu", "vm_traces": traces},
        ]
    classes = [c.estimator]
    if c.estimator == "GM_Error":
        classes.append("GM_Error_Hom")
    return [{"estimator": e, "library": "spreg"} for e in classes]


# ---------------------------------------------------------------------------
# designs
# ---------------------------------------------------------------------------
def _overridden(raw: dict, overrides: dict) -> tuple[dict, list | None]:
    """The design with its overrides applied, and the sizes to keep."""
    raw = {**raw, "per_n": {**raw["per_n"]}, "limits": {**raw["limits"]}}
    keep = None
    for name, value in overrides.items():
        if name == "n":
            values = value if isinstance(value, list) else [value]
            keep = [_value("n", v) for v in values]
            if not keep:
                raise DesignError("n is an empty list")
        elif name in ("name", "seed", "order_seed"):
            raw[name] = value
        elif name in PER_N[raw["mode"]]:
            raw["per_n"][name] = value
        elif name in LIMITS[raw["mode"]] or name in CAPS:
            raw["limits"][name] = value
        else:
            known = ("n", "name", "seed", "order_seed", *PER_N[raw["mode"]])
            known += (*LIMITS[raw["mode"]], *CAPS)
            raise DesignError(
                f"cannot override {name!r} in {raw['mode']} mode; "
                f"known: {', '.join(known)}"
            )
    return raw, keep


def _plain(x):
    """Settings from Python as a TOML file would give them."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    if isinstance(x, (np.ndarray, np.generic)):
        x = x.tolist()
    return [_plain(v) for v in x] if isinstance(x, (list, tuple, range)) else x


def _parse(text: bytes, name: str) -> dict:
    try:
        return tomllib.loads(text.decode())
    except ValueError as e:  # bad TOML, encoding or number
        raise DesignError(f"{name} is not valid TOML: {e}") from None


def _read(source) -> tuple[dict, str, str, bytes]:
    """A design's settings, their hash, and the copy to keep: suffix and content."""
    if isinstance(source, dict):
        raw = _plain(source)
        kept = dict(raw)
        if isinstance(raw.get("beta_file"), str):
            # the folder is not kept: it changes nothing and can name the user
            kept["beta_file"] = Path(raw["beta_file"]).name
        text = json.dumps(kept, sort_keys=True, default=str).encode()
        copy = json.dumps(kept, indent=2, default=str).encode()
        return raw, hashlib.sha256(text).hexdigest(), ".json", copy
    text = Path(source).read_bytes()
    raw = _parse(text, Path(source).name)
    return raw, hashlib.sha256(text).hexdigest(), ".toml", text


def load_design(source, /, **overrides) -> Design:
    """Read, check and expand a design file (or the same settings as a dict).

    ``overrides`` replace settings of the file: ``seed``, ``order_seed``,
    ``name``, any ``[per_n]`` or ``[limits]`` setting by its name, and ``n``,
    which keeps only those sizes. They are recorded in ``Design.overrides``.
    A ``beta_file`` is found from the design file's directory (for a dict, from
    the current one), and its content is part of the design's hash.
    """
    (raw, digest, suffix, copy), overrides = _read(source), _plain(overrides)
    top = ("name", "mode", "seed", "order_seed", "per_n", "limits", "data", "config")
    top += ("beta", "beta_file")
    _reject_unknown("design", raw, top)
    if raw.get("mode") not in MODES:
        raise DesignError(f"mode must be one of {', '.join(MODES)}")
    raw = {"seed": 0, "order_seed": 0, "per_n": {}, "limits": {}, **raw}
    for name in ("per_n", "limits"):
        if not isinstance(raw[name], dict):
            raise DesignError(f"[{name}] must be a table")
    for name in ("data", "config"):
        if not isinstance(raw.get(name), list) or not raw[name]:
            raise DesignError(f"the design has no [[{name}]] block")
    raw, keep = _overridden(raw, overrides)
    if not isinstance(raw.get("name"), str) or not raw["name"]:
        given = raw.get("name")
        raise DesignError(f"name must be a non-empty string, not {given!r}")
    folder = Path() if isinstance(source, dict) else Path(source).parent
    sets, beta_file = _read_betas(raw, folder)
    if beta_file is not None:
        digest = hashlib.sha256(f"{digest} ".encode() + beta_file).hexdigest()
    files = {f"design-{digest[:12]}{suffix}": copy}
    if beta_file is not None:
        files[f"beta-{digest[:12]}.toml"] = beta_file
    mode = raw["mode"]
    seed, order_seed = (_value(s, raw[s]) for s in ("seed", "order_seed"))

    data = [
        _cross(f"[[data]] {i}", b, DATA_DEFAULTS, ("n", "k", "rho"))
        for i, b in enumerate(raw["data"], 1)
    ]
    configs = [
        _cross(f"[[config]] {i}", b, CONFIG_DEFAULTS, ("estimator",))
        for i, b in enumerate(raw["config"], 1)
    ]
    for i, block in enumerate(configs, 1):
        for c in block:
            if c["estimator"] in ML and c["method"] is None:
                raise DesignError(f"[[config]] {i}: {c['estimator']} needs a method")
    sizes = sorted({d["n"] for block in data for d in block})
    if absent := [n for n in keep or () if n not in sizes]:
        raise DesignError(f"cannot keep n = {absent[0]:,}: no data block has it")
    keep = sizes if keep is None else keep
    _check_blocks(data, configs)
    _check_betas(data, sets)
    used = {d["beta"] for block in data for d in block}
    idle = [
        f"no data block uses [beta.{s}]" for s in raw.get("beta", {}) if s not in used
    ]
    if sets:  # a forgotten line would show only in the records
        idle += [
            f"[[data]] {i} names no set, so it has the default coefficients"
            for i, block in enumerate(data, 1)
            if block[0]["beta"] is None
        ]

    per_n = _per_n(mode, raw["per_n"], sizes, keep)
    build = _Builder(mode, seed, per_n, _limits(mode, raw["limits"]), sets)
    firsts = _firsts(mode, raw["config"], sizes)
    for i, dblock in enumerate(data, 1):
        for cblock, first in zip(configs, firsts, strict=True):
            for d, c in product(dblock, cblock):
                if d["n"] in keep:
                    build.measured(d, c, f"[[data]] {i}", first.get(d["n"]))
    build.add_references()
    return Design(
        name=raw["name"],
        mode=mode,
        seed=seed,
        order_seed=order_seed,
        limits=build.limits,
        points=tuple(build.points.values()),
        hash=digest,
        overrides=overrides,
        notes=(*_unused(raw["config"], configs, sizes), *idle),
        files=files,
    )


class _Builder:
    """Collects the points of a design, merging equal ones."""

    def __init__(self, mode, seed, per_n, limits, sets):
        self.mode, self.seed, self.per_n, self.limits = mode, seed, per_n, limits
        self.sets = sets  # of true coefficients: name -> k -> vector
        self.points: dict[tuple, Point] = {}

    def _point(self, scenario, raw, role, first=None) -> Point:
        n, mode = scenario.n, self.mode
        config = _resolve(raw, n, scenario.w)
        reason = (
            _never(config, scenario.w)
            or _too_many(scenario.k, n)
            or _over_limit(config, n, self.limits, role == "reference")
        )
        fixed, extra, runs = {"mode": mode, "seed": self.seed}, {}, 1
        fixed |= {c: self.limits[c] for c in CAPS if self.limits[c] is not None}
        if mode == "inference":
            runs = self.per_n["replications"][n]
            if role == "reference":
                runs = min(runs, self.per_n["reference_first"][n])
            elif first is not None:
                runs = min(runs, first)
            elif config.method == "ord":
                runs = min(runs, self.per_n["ord_first"][n])
                if not runs:
                    reason = reason or "ord_first is 0 at this n"
        elif mode == "timing":
            extra = {"warmup": 0, "fits": 0}  # a reference: one untimed fit
            if role == "measured":
                runs = self.per_n["processes"][n]
                fits = "spreg_fits" if config.library == "spreg" else "fits"
                extra = {
                    "warmup": self.per_n["warmup"][n],
                    "fits": self.per_n[fits][n],
                }
            fixed |= extra
        return Point(
            scenario=scenario,
            config=config,
            role=role,
            runs=runs,
            fixed=tuple(fixed.items()),
            reason=reason,
            series=(_label(config, n, scenario.w, raw),),
            **extra,
        )

    def measured(self, d: dict, raw: dict, where: str, first: int | None) -> None:
        name = d["beta"]
        d = {s: v for s, v in d.items() if s != "beta"} | {
            "beta_set": name,
            "beta_true": self.sets[name][d["k"]] if name else None,
        }
        try:
            scenario = Scenario(model=ESTIMATORS[raw["estimator"]], **d)
        except ValueError as e:
            raise DesignError(f"{where}: {e}") from None
        p = self._point(scenario, raw, "measured", first)
        old = self.points.setdefault((p.scenario, p.config), p)
        # the same fit in two blocks: the one with more replications holds, and
        # whether it can run with it
        most = max(old, p, key=lambda q: q.runs)
        series = old.series
        if p.series[0] not in series:
            series += p.series
        self.points[p.scenario, p.config] = replace(most, series=series)

    def add_references(self) -> None:
        """Add the reference of every point that has one and can run."""
        if self.mode == "reach":
            return
        for p in list(self.points.values()):
            n = p.scenario.n
            if p.reason or (
                self.mode == "inference" and not self.per_n["reference_first"][n]
            ):
                continue
            raws = [
                CONFIG_DEFAULTS | r
                for r in _references(p.config, self.per_n["reference_traces"][n])
            ]
            refs = [self._point(p.scenario, r, "reference") for r in raws]
            if p.config == refs[0].config:
                continue  # the reference itself
            for ref in refs:
                key = (ref.scenario, ref.config)
                old = self.points.setdefault(key, ref)
                if old.role == "measured":
                    # a reference over its limit adds no replications
                    runs = max(old.runs, 0 if ref.reason else ref.runs)
                    self.points[key] = replace(old, role="both", runs=runs)


def _check_blocks(data: list[list[dict]], configs: list[list[dict]]) -> None:
    """A block that can never run with any other block is a mistake."""
    why = {}  # (data block, configuration block) -> its reasons; None: can run
    for (i, dblock), (j, cblock) in product(enumerate(data, 1), enumerate(configs, 1)):
        pairs = {(d["n"], d["w"]) for d in dblock}
        why[i, j] = {_never(_resolve(c, *p), p[1]) for p in pairs for c in cblock}
    for axis, kind in enumerate(("data", "config")):
        for i in sorted({key[axis] for key in why}):
            reasons = set().union(*(v for key, v in why.items() if key[axis] == i))
            if None not in reasons:
                listed = "; ".join(sorted(reasons))
                raise DesignError(f"[[{kind}]] {i} can never run: {listed}")


def _unused(blocks: list[dict], crossed: list[list[dict]], sizes):
    """A note for each written setting that no fit of its block uses."""
    for i, (block, raws) in enumerate(zip(blocks, crossed, strict=True), 1):
        used = {
            name
            for raw, n in product(raws, sizes)
            for name in _resolve(raw, n, "rook").settings
            if raw["library"] != "spreg" or name not in ("device", "dtype")
        }
        for name in block:
            if name not in used and name != FIRST:
                yield f"[[config]] {i}: no fit uses {name}"


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------
def _table(rows: list[list[str]], left: int = 1) -> list[str]:
    widths = [max(map(len, col)) for col in zip(*rows, strict=True)]
    return [
        "  ".join(
            cell.ljust(w) if j < left else cell.rjust(w)
            for j, (cell, w) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in rows
    ]


def format_plan(design: Design, points: bool = False) -> str:
    """The plan as text: fits per configuration and n, then what cannot run.

    ``points`` adds one line per point, with its ID; in reach mode in the order
    of the run.
    """
    d = design
    sizes = sorted({p.scenario.n for p in d.points})
    skipped = [p for p in d.points if p.reason]
    lines = [
        f"{d.name}: {d.mode} mode, seed {d.seed}, order seed {d.order_seed}, "
        f"design {d.hash[:12]}",
        f"{len(d.runnable):,} points to run, {d.n_fits:,} fits, "
        f"{d.n_datasets:,} datasets; {len(skipped):,} points cannot run",
    ]
    if d.overrides:
        lines.append(f"overrides: {json.dumps(d.overrides, default=str)}")
    lines += [f"note: {note}" for note in d.notes]

    cells, names = {}, {}  # names: a dict keeps the order
    for p in d.points:
        row = p.label + (" (reference)" if p.role == "reference" else "")
        names[row] = None
        cells[row, p.scenario.n] = cells.get((row, p.scenario.n), 0) + p.n_fits
    rows = [["fits at n =", *(f"{n:,}" for n in sizes)]]
    for row in names:
        fits = [cells.get((row, n)) for n in sizes]
        shown = ["" if f is None else f"{f:,}" if f else "-" for f in fits]
        rows.append([row, *shown])
    lines += ["", *_table(rows), "(-: cannot run; blank: not in the design)"]

    if skipped:
        why = Counter((p.reason, p.label) for p in skipped)
        rows = [["cannot run", "configuration", "points"]]
        rows += [
            [reason, label, f"{c:,}"] for (reason, label), c in sorted(why.items())
        ]
        lines += ["", *_table(rows, left=2)]
    if points:
        rows = [["id", "data", "configuration", "role", "runs", "fits", "reason"]]
        for p in d.in_order:
            s = p.scenario
            data = f"{s.model} n={s.n:,} k={s.k} rho={s.rho:g} {s.w} {s.mask} {s.x}"
            data += f" beta={s.beta_set}" if s.beta_set else ""
            row = [p.id, data, p.label, p.role, f"{p.runs:,}", f"{p.n_fits:,}"]
            rows.append([*row, p.reason or ""])
        lines += ["", *_table(rows, left=4)]
    return "\n".join(lines)
