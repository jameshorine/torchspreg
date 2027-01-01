"""Data of a design point: mask, weights, regressors, errors and y.

A :class:`Scenario` names one data-generating setting. Its raster and weights
(:func:`build_geometry`) are fixed; every replication draws new regressors and
errors on them (:func:`make_dataset`), in float64 on the CPU.

Seeds are numpy ``SeedSequence`` streams keyed by what they draw, never sums of
a base seed and a replication number:

===========  ==============================================  ==================
Stream       Key                                             Shared by
===========  ==============================================  ==================
holes        base seed                                       every n and W
speckle      base seed, n                                    every W at that n
kNN jitter   base seed, n, W type                            the kNN weights
data         base seed, scenario, replication                every configuration
probes       base seed, scenario, replication                every configuration
===========  ==============================================  ==================

The scenario in these keys has no set of true coefficients, so two sets share
their regressors, errors and probes. Replication r of a scenario is the same
dataset whatever the number of replications, and whatever else the design
contains.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .._common import beta_for

MODELS = ("lag", "error")
WEIGHTS = ("rook", "queen", "knn")
MASKS = ("holes", "full")
REGRESSORS = ("smooth", "iid")

NODATA = 0.19  # target share of nodata cells under the "holes" mask
SPECKLE = 0.02  # share of cells removed one by one, on top of the holes
N_HOLES = 15
HOLE_RADII = (0.02, 0.10)  # fractions of the side, before the common scaling
SMOOTH_A = 0.9  # x = (I - a W)^-1 u
KNN_K = 6
KNN_JITTER = 0.25  # cells; breaks the distance ties of a regular grid
KNN_RHO_MAX = 0.999  # beyond it the kNN solve stops at its 20,000-term cap
X_BLOCK = 8  # smooth regressors solved together; bounds the memory of the solve

# SeedSequence spawn keys: one number per kind of draw
_HOLES, _SPECKLE, _JITTER, _DATA, _PROBES = range(5)


@dataclass(frozen=True)
class Scenario:
    """One data-generating setting; ``n`` is nominal (see :func:`raster_side`).

    ``rho`` is the spatial parameter of the model: rho (lag) or lambda (error).
    ``beta_set`` names a set of true coefficients and ``beta_true`` is its vector
    for this k, the constant first. Without them they are ``beta_for(k)``.
    """

    model: str
    n: int
    k: int
    rho: float
    w: str = "rook"
    mask: str = "holes"
    x: str = "smooth"
    beta_set: str | None = None
    beta_true: tuple[float, ...] | None = None

    def __post_init__(self):
        for name, allowed in (
            ("model", MODELS),
            ("w", WEIGHTS),
            ("mask", MASKS),
            ("x", REGRESSORS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"{name} must be one of {allowed}, not {getattr(self, name)!r}"
                )
        for name, least in (("n", 100), ("k", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or value != int(value) or value < least:
                raise ValueError(f"{name} must be an integer >= {least}, not {value!r}")
            object.__setattr__(self, name, int(value))
        # + 0.0 turns -0.0 into 0.0: equal scenarios need equal keys
        object.__setattr__(self, "rho", float(self.rho) + 0.0)
        if not -1.0 < self.rho < 1.0:
            raise ValueError(f"rho must be inside (-1, 1), not {self.rho}")
        if self.w == "knn" and abs(self.rho) > KNN_RHO_MAX:
            raise ValueError(
                f"rho must be within +/-{KNN_RHO_MAX} for kNN weights, not "
                f"{self.rho}: y could not be simulated accurately"
            )
        if (self.beta_set is None) != (self.beta_true is None):
            raise ValueError("beta_set and beta_true belong together")
        if self.beta_true is not None:
            values = tuple(float(v) + 0.0 for v in self.beta_true)
            if len(values) != self.k + 1 or not all(map(math.isfinite, values)):
                raise ValueError(f"beta_true must be {self.k + 1} finite numbers")
            object.__setattr__(self, "beta_true", values)

    @property
    def settings(self) -> dict:
        """What names the scenario: a set of coefficients by its name only."""
        out = asdict(self)
        del out["beta_true"]
        if self.beta_set is None:  # as before there were sets: stored IDs stay
            del out["beta_set"]
        return out

    @property
    def key(self) -> str:
        """Canonical text of the settings; names the scenario."""
        return json.dumps(self.settings, sort_keys=True, separators=(",", ":"))

    @property
    def seed_key(self) -> str:
        """The key that seeds the data: the same under every set."""
        return replace(self, beta_set=None, beta_true=None).key

    @property
    def beta(self) -> np.ndarray:
        """True coefficients, the constant first."""
        return beta_for(self.k) if self.beta_true is None else np.array(self.beta_true)

    @property
    def record(self) -> dict:
        """What a fit's record says about the scenario."""
        return {**asdict(self), "beta_true": self.beta.tolist()}


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------
def _words(text: str) -> tuple[int, ...]:
    """A text key as four 32-bit integers, the same on every platform."""
    digest = hashlib.sha256(text.encode()).digest()[:16]
    return tuple(int(v) for v in np.frombuffer(digest, dtype="<u4"))


def _stream(base: int, *key: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(base, spawn_key=key)


def data_rng(scenario: Scenario, base: int, r: int) -> np.random.Generator:
    """Generator of replication ``r``'s regressors and errors."""
    return np.random.default_rng(_stream(base, _DATA, *_words(scenario.seed_key), r))


def probe_seeds(scenario: Scenario, base: int, r: int) -> dict[str, int]:
    """Seeds of replication ``r``'s log-determinant and trace probes.

    Every configuration of a replication uses the same two seeds, so
    configurations differ only by their settings. They change with ``r``: the
    weights are fixed, so one seed for all replications would repeat the same
    approximation error in each of them.
    """
    state = _stream(base, _PROBES, *_words(scenario.seed_key), r).generate_state(2)
    # 31 bits: a valid seed for every torch and numpy generator
    return {"logdet": int(state[0] >> 1), "trace": int(state[1] >> 1)}


# ---------------------------------------------------------------------------
# mask
# ---------------------------------------------------------------------------
def raster_side(n: int, mask: str) -> int:
    """Side of the square raster with about ``n`` valid cells."""
    valid = 1.0 if mask == "full" else 1.0 - NODATA
    return round(math.sqrt(n / valid))


@lru_cache(maxsize=8)
def _holes(base: int) -> tuple[np.ndarray, np.ndarray]:
    """Centres and radii of the holes on the unit square, for every n.

    The radii are scaled together so that the holes cover the share of the
    square that, with the speckle, leaves ``NODATA`` of the cells empty.
    """
    rng = np.random.default_rng(_stream(base, _HOLES))
    centres = rng.random((N_HOLES, 2))
    radii = rng.uniform(*HOLE_RADII, N_HOLES)
    share = 1.0 - (1.0 - NODATA) / (1.0 - SPECKLE)
    # a point is covered once the scale reaches its smallest distance / radius,
    # so the scale that covers `share` of the square is a quantile
    at = (np.arange(1000) + 0.5) / 1000
    need = np.full((1000, 1000), np.inf)
    for (cy, cx), radius in zip(centres, radii, strict=True):
        d2 = (at[:, None] - cy) ** 2 + (at[None, :] - cx) ** 2
        np.minimum(need, d2 / radius**2, out=need)
    scale = math.sqrt(np.quantile(need, share))
    return centres, radii * scale


def make_mask(n: int, mask: str, base: int) -> np.ndarray:
    """Valid cells (True) of the raster for a nominal ``n``.

    ``"holes"``: the same circular holes at every n, seen at a finer resolution
    as n grows, plus ``SPECKLE`` of single empty cells. ``"full"``: every cell.
    """
    side = raster_side(n, mask)
    valid = np.ones((side, side), dtype=bool)
    if mask == "full":
        return valid
    at = (np.arange(side) + 0.5) / side
    for (cy, cx), radius in zip(*_holes(base), strict=True):
        # only the hole's bounding box, so a large raster stays cheap
        rows = slice(*np.searchsorted(at, (cy - radius, cy + radius)))
        cols = slice(*np.searchsorted(at, (cx - radius, cx + radius)))
        d2 = (at[rows, None] - cy) ** 2 + (at[None, cols] - cx) ** 2
        valid[rows, cols] &= d2 > radius**2
    rng = np.random.default_rng(_stream(base, _SPECKLE, n))
    for row in valid:  # row by row: no side x side array of floats
        row &= rng.random(side) >= SPECKLE
    return valid


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Geometry:
    """Raster and row-standardized weights shared by a scenario's replications.

    ``op`` is a CPU float64 weights operator: ``RasterWeights`` for rook and
    queen, ``SparseWeights`` for kNN. Cells are in row order (C order).
    """

    n_nominal: int
    w: str
    mask_type: str
    base: int
    mask: np.ndarray
    op: object

    @property
    def n(self) -> int:
        return self.op.n

    @property
    def record(self) -> dict:
        """What a fit's record says about the raster and weights."""
        return {
            "n": self.n,
            "side": self.mask.shape[0],
            "nodata_share": 1.0 - self.n / self.mask.size,
            "n_isolates": int(self.op.n_isolates),
        }

    def graph(self):
        """The same weights as a libpysal ``Graph`` (spreg takes ``.to_W()``)."""
        from libpysal.graph import Graph

        return Graph.from_sparse(self.op.to_scipy()).transform("r")


def build_geometry(n: int, w: str, mask: str, base: int) -> Geometry:
    """Mask and weights for a nominal ``n``; the same call gives the same ones.

    Every W type uses the same raster. kNN joins each valid cell to the
    ``KNN_K`` nearest others after moving each centre by a seeded uniform
    offset of up to ``KNN_JITTER`` cells; its weights are not symmetric.
    Cells without a neighbour are kept: their row of W is empty.
    """
    from torchspreg import RasterWeights, SparseWeights

    valid = make_mask(n, mask, base)
    if w == "knn":
        from libpysal.graph import Graph

        rng = np.random.default_rng(_stream(base, _JITTER, n, *_words(w)))
        centres = np.argwhere(valid) + 0.5
        centres += rng.uniform(-KNN_JITTER, KNN_JITTER, centres.shape)
        graph = Graph.build_knn(centres, k=KNN_K).transform("r")
        op = SparseWeights(sp.csr_array(graph.sparse))
    else:
        op = RasterWeights(valid, contiguity=w)
    return Geometry(n, w, mask, base, valid, op)


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Dataset:
    """One simulated dataset: ``X`` holds the constant and ``k`` regressors."""

    scenario: Scenario
    geometry: Geometry
    y: np.ndarray  # (n, 1)
    X: np.ndarray  # (n, k + 1)
    hash: str
    var_xb: float  # variance of X beta over the cells

    @property
    def beta(self) -> np.ndarray:
        """True coefficients, the constant first."""
        return self.scenario.beta


def _hash(geometry: Geometry, y: np.ndarray, X: np.ndarray) -> str:
    """SHA-256 of the weights' type, the mask, y and X (kNN: the links too).

    It identifies a dataset between processes on one machine. Another CPU or
    math library can round the simulation differently and change it.
    """
    parts = [np.packbits(geometry.mask), y, X]
    if geometry.w == "knn":
        parts.append(geometry.op.to_scipy().indices.astype("<i8"))
    h = hashlib.sha256(f"{geometry.w} {geometry.mask.shape}".encode())
    for a in parts:
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).data)
    return h.hexdigest()


def simulate(
    scenario: Scenario, geometry: Geometry, rng: np.random.Generator
) -> Dataset:
    r"""Draw one dataset with ``rng``: the regressors column by column, then e.

    Lag: :math:`y = (I - \rho W)^{-1}(X\beta + e)`. Error:
    :math:`y = X\beta + (I - \lambda W)^{-1} e`. :math:`e \sim N(0, 1)`.
    Smooth regressors are :math:`(I - 0.9 W)^{-1} u`, :math:`u \sim N(0, 1)`,
    standardized. With a full rook raster, iid regressors, k = 2 and
    ``default_rng(seed)`` the data are ``raster_scale.simulate``'s.
    """
    import torch

    from torchspreg import dgp, resolvent

    asked = (scenario.n, scenario.w, scenario.mask)
    if asked != (geometry.n_nominal, geometry.w, geometry.mask_type):
        raise ValueError("the geometry was built for another n, W or mask")
    op, k = geometry.op, scenario.k
    x = dgp.make_x(rng, op.n, mu=(0,) * k, varu=(1,) * k, method="normal")
    e = dgp.make_error(rng, op.n)
    if scenario.x == "smooth":
        for j in range(0, k, X_BLOCK):
            # numpy's mean and std are single-threaded: the same bits on any count
            a = resolvent(op, SMOOTH_A, x[:, j : j + X_BLOCK]).numpy()
            x[:, j : j + X_BLOCK] = torch.from_numpy((a - a.mean(0)) / a.std(0))
    xb = dgp.make_xb(x, scenario.beta)
    var_xb = float(np.var(xb.numpy()))
    if scenario.model == "lag":
        y = dgp.dgp_lag(e, xb, op, rho=scenario.rho, imethod="auto")
    else:
        y = dgp.dgp_sperror(e, xb, op, lam=scenario.rho, imethod="auto")
    y, X = y.numpy(), np.column_stack([np.ones(op.n), x.numpy()])
    return Dataset(scenario, geometry, y, X, _hash(geometry, y, X), var_xb)


def make_dataset(
    scenario: Scenario, base: int, r: int, geometry: Geometry | None = None
) -> Dataset:
    """Replication ``r`` (0, 1, ...) of a scenario.

    Pass the scenario's ``geometry`` to reuse it over replications.
    """
    if geometry is None:
        geometry = build_geometry(scenario.n, scenario.w, scenario.mask, base)
    elif geometry.base != base:
        raise ValueError("the geometry was built from another base seed")
    return simulate(scenario, geometry, data_rng(scenario, base, r))


def _part(path: Path) -> Path:
    """Where a dataset is while it is being written."""
    return path.with_name(path.name + ".part")


def remove_dataset(path: Path) -> None:
    """Remove a dataset, or what a process that was stopped wrote of it."""
    for written in (path, _part(path)):
        shutil.rmtree(written, ignore_errors=True)


def dataset_bytes(s: Scenario) -> int:
    """What :func:`save_dataset` writes: X, y, the mask and the kNN weights."""
    links = 12 * KNN_K + 4 if s.w == "knn" else 0  # a value and an index each
    return raster_side(s.n, s.mask) ** 2 + s.n * (8 * (s.k + 2) + links)


def save_dataset(data: Dataset, path: Path) -> None:
    """Write a dataset for other processes to read; complete once named."""
    g = data.geometry
    part = _part(path)
    part.mkdir(parents=True)
    arrays = {"y": data.y, "X": data.X, "mask": g.mask}
    if g.w == "knn":
        W = g.op.to_scipy()
        arrays |= {"data": W.data, "indices": W.indices, "indptr": W.indptr}
    for name, a in arrays.items():
        np.save(part / f"{name}.npy", a)
    (part / "hash").write_text(data.hash)
    (part / "var_xb").write_text(repr(data.var_xb))
    part.rename(path)


def load_dataset(path: Path, scenario: Scenario, base: int) -> Dataset:
    """Read what :func:`save_dataset` wrote for this scenario and base seed."""
    from torchspreg import RasterWeights, SparseWeights

    def read(name):
        return np.load(path / f"{name}.npy")

    mask = read("mask")
    if scenario.w == "knn":
        shape = (int(mask.sum()),) * 2
        W = sp.csr_array((read("data"), read("indices"), read("indptr")), shape=shape)
        op = SparseWeights(W)
    else:
        op = RasterWeights(mask, contiguity=scenario.w)
    g = Geometry(scenario.n, scenario.w, scenario.mask, base, mask, op)
    digest = (path / "hash").read_text()
    var_xb = float((path / "var_xb").read_text())
    return Dataset(scenario, g, read("y"), read("X"), digest, var_xb)
