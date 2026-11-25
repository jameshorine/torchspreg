"""Example data.

:func:`california_housing` loads the California housing data (Pace, 1999;
StatLib), 20,640 census block groups, with the regression of Pace & Barry
(1997), equation (8), and their nearest-neighbour weights, ready to fit.
The data are downloaded once, checked against a SHA-256 hash and cached:
in ``data_home`` if given, else in ``$TORCHSPREG_DATA``, else in a
``torchspreg`` folder of the PySAL data directory that libpysal uses for its
own downloaded examples.

References
----------
Pace, R. K. (1999). *houses.zip* [Data set]. StatLib Datasets Archive, Carnegie
Mellon University.
https://lib.stat.cmu.edu/datasets/houses.zip

Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics &
Probability Letters*, 33(3), 291-297.
https://doi.org/10.1016/S0167-7152(96)00140-X
"""

from __future__ import annotations

import hashlib
import http.client
import operator
import os
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

__all__ = ["CaliforniaHousing", "california_housing", "pace_barry_weights"]

COLUMNS = (
    "value",
    "income",
    "age",
    "rooms",
    "bedrooms",
    "population",
    "households",
    "latitude",
    "longitude",
)
# (url, sha256, file name). The first is Pace's deposit. The second is the
# archive behind scikit-learn's fetch_california_housing: the same values in
# the same row order, as CSV with the columns in another order.
SOURCES = (
    (
        "https://lib.stat.cmu.edu/datasets/houses.zip",
        "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7",
        "houses.zip",
    ),
    (
        "https://ndownloader.figshare.com/files/5976036",
        "aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681",
        "cal_housing.tgz",
    ),
)
NAMES = (
    "CONSTANT",
    "income",
    "income^2",
    "income^3",
    "ln(age)",
    "ln(rooms/population)",
    "ln(bedrooms/population)",
    "ln(population/households)",
    "ln(households)",
)
# Pace & Barry (1997), Table 1, one row per regressor: OLS beta and t, then
# spatial error (SAR) beta and t
_TABLE1 = (
    (11.4939, 275.7518, 11.6637, 402.5925),
    (0.4790, 45.7768, 0.0349, 4.7104),
    (-0.0166, -9.4841, 0.0100, 8.4280),
    (-0.0002, -1.9157, -0.0007, -12.2444),
    (0.1570, 33.6123, -0.0421, -11.0942),
    (-0.8582, -56.1280, 0.3098, 24.5768),
    (0.8043, 38.0685, -0.1926, -11.8049),
    (-0.4077, -20.8762, -0.0342, -2.3582),
    (0.0477, 13.0792, 0.0034, 1.5569),
)
PAPER_ALPHA = 0.8536


@dataclass(frozen=True)
class CaliforniaHousing:
    """The California housing data of Pace & Barry (1997), ready to fit.

    Attributes
    ----------
    frame : pandas.DataFrame, shape (20640, 9)
        The data as deposited, one row per block group: ``value`` (median
        house value), ``income`` (median income), ``age`` (median housing
        age), ``rooms`` and ``bedrooms`` (totals), ``population``,
        ``households``, and the ``latitude`` and ``longitude`` of its
        centroid. All California block groups of the 1990 Census except those
        that reported a zero for any of these variables.
    y : numpy.ndarray, shape (20640, 1)
        ln(median house value).
    X : numpy.ndarray, shape (20640, 9)
        The regressors of the paper's equation (8), with a constant first.
    names : tuple of str
        Names of the columns of ``X``.
    w : libpysal.graph.Graph
        Equal weights on each block group's 4 nearest neighbours, rows summing
        to one (the paper's equations 6 and 7, with exactly 4 neighbours per
        row; see :func:`pace_barry_weights`).
    table1 : pandas.DataFrame, shape (9, 4)
        The paper's Table 1, indexed by ``names``: ``ols_beta``, ``ols_t``,
        ``sar_beta`` and ``sar_t`` (OLS and spatial error coefficients and t
        statistics).
    alpha : float
        The paper's estimate of the spatial error parameter, 0.8536.
    source : dict
        URL and SHA-256 of the file the data were read from.
    """

    frame: pd.DataFrame
    y: np.ndarray
    X: np.ndarray
    names: tuple
    w: object
    table1: pd.DataFrame
    source: dict
    alpha: float = PAPER_ALPHA


def _data_home(data_home) -> Path:
    if data_home is not None:
        return Path(data_home).expanduser()
    if env := os.environ.get("TORCHSPREG_DATA"):
        return Path(env).expanduser()
    try:
        from libpysal.examples.base import get_data_home
    except ImportError:  # pragma: no cover - libpysal moved it
        from platformdirs import user_data_dir

        return Path(user_data_dir("pysal", "pysal")) / "torchspreg"
    return Path(get_data_home()) / "torchspreg"


def _cached(path: Path, sha256: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256


def _fetch(url: str, sha256: str, path: Path) -> Path:
    """Download ``url`` to ``path`` unless a copy with the right hash exists."""
    if _cached(path, sha256):
        return path
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as e:
        e.close()
        raise OSError(f"{url}: HTTP {e.code}") from None
    except http.client.HTTPException as e:  # e.g. a download cut off
        raise OSError(f"{url}: {e!r}") from None
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise OSError(f"{url}: SHA-256 {digest} does not match {sha256}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def _parse(path: Path) -> np.ndarray:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            text = z.read("cadata.txt").decode("latin-1")
        rows = [line.split() for line in text.splitlines()]
        return np.array([r for r in rows if len(r) == 9 and r[0][0].isdigit()], float)
    with tarfile.open(path) as t:
        member = t.extractfile("CaliforniaHousing/cal_housing.data")
        csv = np.loadtxt(member, delimiter=",")
    # longitude, latitude, age, rooms, bedrooms, population, households,
    # income, value  ->  COLUMNS
    return csv[:, [8, 7, 2, 3, 4, 5, 6, 1, 0]]


def _load_frame(data_home=None, sources=SOURCES) -> tuple[pd.DataFrame, dict]:
    home = _data_home(data_home)
    # a verified cached copy first, so that a cached fallback needs no network
    sources = sorted(sources, key=lambda s: not _cached(home / s[2], s[1]))
    errors = []
    for url, sha256, name in sources:
        try:
            values = _parse(_fetch(url, sha256, home / name))
        except OSError as e:  # URLError is an OSError
            errors.append(f"{url}: {e}")
            continue
        frame = pd.DataFrame(values, columns=list(COLUMNS))
        return frame, {"url": url, "sha256": sha256}
    raise OSError("could not download the data:\n  " + "\n  ".join(errors))


def _design(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    inc = frame["income"].to_numpy()
    pop = frame["population"].to_numpy()
    hh = frame["households"].to_numpy()
    y = np.log(frame["value"].to_numpy())[:, None]
    X = np.column_stack(
        [
            np.ones(len(frame)),
            inc,
            inc**2,
            inc**3,
            np.log(frame["age"].to_numpy()),
            np.log(frame["rooms"].to_numpy() / pop),
            np.log(frame["bedrooms"].to_numpy() / pop),
            np.log(pop / hh),
            np.log(hh),
        ]
    )
    return y, X


def pace_barry_weights(longitude, latitude, m=4, *, grid=0.01, tie_order=None):
    """Nearest-neighbour weights of Pace & Barry (1997), equations 6 and 7.

    Each observation gives equal weight, ``1 / m``, to its ``m`` nearest other
    observations by Euclidean distance in longitude and latitude, so rows sum
    to one. Every row has exactly ``m`` neighbours, as the paper's sparsity
    (``m n`` non-zeros, section III) implies; read literally, its equation 6
    would also keep every observation tied at the ``m``-th distance.

    Parameters
    ----------
    longitude, latitude : array_like, shape (n,)
        Coordinates in degrees.
    m : int
        Number of neighbours (the paper uses 4).
    grid : float or None
        Spacing of the grid the coordinates lie on (0.01 degree for the
        California data). Distances are then compared in grid units, where
        equal distances are exactly equal. Coordinates off the grid raise a
        ``ValueError``. ``None`` compares the coordinates as given.
    tie_order : array_like, shape (n,), optional
        Among observations at the same distance, whether at the same location
        or not, those with the smaller ``tie_order`` come first, then those
        earlier in row order. Defaults to row order. The paper does not say
        how it broke ties.

    Returns
    -------
    libpysal.graph.Graph
        Row-standardized weights with exactly ``m`` neighbours per row.
    """
    from libpysal.graph import Graph

    m = operator.index(m)  # an integer: rejects 4.0
    lon = np.asarray(longitude, dtype=float)
    lat = np.asarray(latitude, dtype=float)
    if lon.shape != lat.shape or lon.ndim != 1:
        raise ValueError("longitude and latitude must be 1-D arrays of equal length")
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("longitude and latitude must be finite")
    n = lon.size
    if not 1 <= m < n:
        raise ValueError(f"m must be between 1 and n - 1 = {n - 1}, got {m}")
    key = np.arange(n) if tie_order is None else np.asarray(tie_order)
    if key.shape != (n,):
        raise ValueError("tie_order must have one entry per observation")
    xy = np.column_stack([lon, lat])
    if grid is not None:
        if not grid > 0:
            raise ValueError(f"grid must be positive, got {grid}")
        xy = xy / grid
        if not np.allclose(xy, np.rint(xy), rtol=0, atol=1e-6):
            raise ValueError(f"coordinates are not on a {grid} grid; pass grid=None")
        xy = np.rint(xy)
    tree = cKDTree(xy)
    dist, _ = tree.query(xy, k=m + 1)  # column m: the m-th nearest other point
    # every point within the m-th distance (with slack for rounding) is a
    # candidate; the exact squared distances then decide
    radius = dist[:, m] * (1 + 1e-9) + 1e-9
    cols = np.empty((n, m), dtype=np.int64)
    for i, js in enumerate(tree.query_ball_point(xy, r=radius)):
        js = np.asarray(js)
        js = js[js != i]
        d2 = ((xy[js] - xy[i]) ** 2).sum(axis=1)
        cols[i] = js[np.lexsort((js, key[js], d2))][:m]  # distance, key, row
    A = sp.csr_array(
        (np.ones(n * m), (np.repeat(np.arange(n), m), cols.ravel())), shape=(n, n)
    )
    return Graph.from_sparse(A).transform("r")


def california_housing(data_home=None, m=4) -> CaliforniaHousing:
    """Load the California housing data of Pace & Barry (1997).

    The 20,640 California census block groups of the 1990 U.S. Census that
    Pace & Barry (1997) used for their spatial error model (all block groups
    except those that reported a zero for any variable), with the regression
    of their equation (8)::

        ln(median value) = b1 + b2 income + b3 income^2 + b4 income^3
                           + b5 ln(median age) + b6 ln(total rooms / population)
                           + b7 ln(bedrooms / population)
                           + b8 ln(population / households) + b9 ln(households)

    and their nearest-neighbour weights (:func:`pace_barry_weights`).

    Parameters
    ----------
    data_home : str or path-like, optional
        Folder for the downloaded file (537 kB). Defaults to
        ``$TORCHSPREG_DATA`` or a ``torchspreg`` folder in the PySAL data
        directory.
    m : int
        Number of nearest neighbours in the weights (the paper uses 4).

    Returns
    -------
    CaliforniaHousing

    Notes
    -----
    The file is Pace's deposit in the StatLib archive (Pace, 1999). If StatLib
    cannot be reached, the archive behind scikit-learn's
    ``fetch_california_housing``, which holds the same values, is used. Either
    is checked against a SHA-256 hash.

    Examples
    --------
    >>> from torchspreg.datasets import california_housing
    >>> data = california_housing()  # doctest: +SKIP
    >>> data.X.shape  # doctest: +SKIP
    (20640, 9)
    """
    frame, source = _load_frame(data_home)
    if frame.shape != (20640, 9):
        raise ValueError(f"unexpected data shape {frame.shape}")
    y, X = _design(frame)
    w = pace_barry_weights(frame["longitude"], frame["latitude"], m)
    table1 = pd.DataFrame(
        _TABLE1, index=list(NAMES), columns=["ols_beta", "ols_t", "sar_beta", "sar_t"]
    )
    return CaliforniaHousing(frame, y, X, NAMES, w, table1, source)
