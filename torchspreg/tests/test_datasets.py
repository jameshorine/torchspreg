"""Example data: parsing, download checks and the Pace & Barry weights."""

import hashlib
import io
import os
import tarfile
import zipfile

import numpy as np
import pytest

from torchspreg import datasets

# three rows of the real file, in the column order of datasets.COLUMNS
ROWS = np.array(
    [
        [452600, 8.3252, 41, 880, 129, 322, 126, 37.88, -122.23],
        [358500, 8.3014, 21, 7099, 1106, 2401, 1138, 37.86, -122.22],
        [352100, 7.2574, 52, 1467, 190, 496, 177, 37.85, -122.24],
    ]
)


def _statlib_zip(path):
    header = (
        "S&P Letters Data\nheader text\n\n"
        "\t\tBols\ttols\nINTERCEPT\t\t11.4939\t275.7518\n"
    )
    body = "\n".join("  " + "  ".join(f"{v:.16e}" for v in r) for r in ROWS)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("cadata.txt", (header + body + "\n").encode("latin-1"))


def _mirror_tgz(path):
    # longitude, latitude, age, rooms, bedrooms, population, households,
    # income, value
    csv = ROWS[:, [8, 7, 2, 3, 4, 5, 6, 1, 0]]
    data = "\n".join(",".join(f"{v:.6f}" for v in r) for r in csv).encode()
    with tarfile.open(path, "w:gz") as t:
        info = tarfile.TarInfo("CaliforniaHousing/cal_housing.data")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))


def test_both_formats_parse_to_the_same_values(tmp_path):
    _statlib_zip(tmp_path / "houses.zip")
    _mirror_tgz(tmp_path / "cal_housing.tgz")
    np.testing.assert_allclose(datasets._parse(tmp_path / "houses.zip"), ROWS)
    np.testing.assert_allclose(datasets._parse(tmp_path / "cal_housing.tgz"), ROWS)


def test_bad_hash_is_rejected_and_next_source_used(tmp_path):
    src = tmp_path / "src" / "houses.zip"
    src.parent.mkdir()
    _statlib_zip(src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    home = tmp_path / "home"
    sources = (
        (src.as_uri(), "0" * 64, "houses.zip"),  # wrong hash
        (src.as_uri(), sha, "copy.zip"),
    )
    frame, source = datasets._load_frame(home, sources=sources)
    assert source == {"url": src.as_uri(), "sha256": sha}
    assert list(frame.columns) == list(datasets.COLUMNS)
    np.testing.assert_allclose(frame.to_numpy(), ROWS)
    assert not (home / "houses.zip").exists()  # nothing cached from a bad source
    assert (home / "copy.zip").exists()
    # a second call reads the cache, even with the source gone
    src.unlink()
    np.testing.assert_allclose(
        datasets._load_frame(home, sources=sources[1:])[0].to_numpy(), ROWS
    )


def test_cut_off_download_falls_back(tmp_path, monkeypatch):
    import http.client
    import urllib.request

    src = tmp_path / "src" / "houses.zip"
    src.parent.mkdir()
    _statlib_zip(src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    real_urlopen = urllib.request.urlopen

    class CutOff:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"partial")

    def urlopen(url, timeout=60):
        if url.startswith("https://cut.example"):
            return CutOff()
        return real_urlopen(url, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    sources = (
        ("https://cut.example/houses.zip", sha, "houses.zip"),
        (src.as_uri(), sha, "copy.zip"),
    )
    frame, source = datasets._load_frame(tmp_path / "home", sources=sources)
    assert source["url"] == src.as_uri()
    np.testing.assert_allclose(frame.to_numpy(), ROWS)


def test_all_sources_failing_reports_each(tmp_path):
    missing = (tmp_path / "nope.zip").as_uri()
    with pytest.raises(OSError, match="could not download"):
        datasets._load_frame(tmp_path, sources=((missing, "0" * 64, "a.zip"),))


def test_design_matches_equation_8():
    import pandas as pd

    frame = pd.DataFrame(ROWS, columns=list(datasets.COLUMNS))
    y, X = datasets._design(frame)
    value, inc, age, rooms, beds, pop, hh = ROWS[0, :7]
    np.testing.assert_allclose(y[0, 0], np.log(value))
    np.testing.assert_allclose(
        X[0],
        [
            1,
            inc,
            inc**2,
            inc**3,
            np.log(age),
            np.log(rooms / pop),
            np.log(beds / pop),
            np.log(pop / hh),
            np.log(hh),
        ],
    )


def test_weights_exactly_m_neighbours_and_ties_by_order():
    # points 1 and 2 share their coordinates
    lon = np.array([0.00, 0.01, 0.01, 0.03, 0.10])
    lat = np.zeros(5)
    W = datasets.pace_barry_weights(lon, lat, m=2).sparse.toarray()
    np.testing.assert_allclose(W.sum(axis=1), 1)
    assert (np.count_nonzero(W, axis=1) == 2).all()
    assert not np.diag(W).any()
    assert set(np.flatnonzero(W[1])) == {0, 2}  # the coincident point is nearest
    # point 4: point 3 at 7 grid units, then points 1 and 2 tied at 9
    assert set(np.flatnonzero(W[4])) == {1, 3}
    W2 = datasets.pace_barry_weights(lon, lat, m=2, tie_order=[0, 2, 1, 3, 4])
    assert set(np.flatnonzero(W2.sparse.toarray()[4])) == {2, 3}


def test_weights_grid_makes_decimal_ties_exact():
    # from 0.1, the point at 0.3 is nearer than the one at -0.1 in floating
    # point (0.19999999999999998 < 0.2), but both are 20 grid units away
    lon = np.array([0.1, -0.1, 0.3])
    lat = np.zeros(3)
    on_grid = datasets.pace_barry_weights(lon, lat, m=1).sparse.toarray()
    as_given = datasets.pace_barry_weights(lon, lat, m=1, grid=None).sparse.toarray()
    assert on_grid[0, 1] == 1  # a tie, broken by row order
    assert as_given[0, 2] == 1  # the smaller floating-point distance


def test_weights_validation():
    with pytest.raises(ValueError, match="m must be"):
        datasets.pace_barry_weights([0, 1], [0, 0], m=2)
    with pytest.raises(TypeError):
        datasets.pace_barry_weights([0, 1, 2], [0, 0, 0], m=1.0)
    with pytest.raises(ValueError, match="finite"):
        datasets.pace_barry_weights([0, np.nan, 2], [0, 0, 0], m=1)
    with pytest.raises(ValueError, match="grid must be positive"):
        datasets.pace_barry_weights([0, 1, 2], [0, 0, 0], m=1, grid=0)
    with pytest.raises(ValueError, match="not on a 0.01 grid"):
        datasets.pace_barry_weights([0, 0.013, 0.02], [0, 0, 0], m=1)
    with pytest.raises(ValueError, match="equal length"):
        datasets.pace_barry_weights([0, 1, 2], [0, 0])
    with pytest.raises(ValueError, match="tie_order"):
        datasets.pace_barry_weights([0, 1, 2], [0, 0, 0], m=1, tie_order=[0, 1])


@pytest.mark.skipif(
    not os.environ.get("TORCHSPREG_NETWORK"),
    reason="downloads 537 kB; set TORCHSPREG_NETWORK=1 to run",
)
def test_california_housing_reproduces_table_1_ols():
    data = datasets.california_housing()
    assert data.X.shape == (20640, 9) and data.w.n == 20640
    assert data.w.sparse.nnz == 4 * 20640
    beta, *_ = np.linalg.lstsq(data.X, data.y[:, 0], rcond=None)
    np.testing.assert_allclose(beta, data.table1["ols_beta"], atol=5e-5)


def test_data_home_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHSPREG_DATA", str(tmp_path / "env"))
    assert datasets._data_home(tmp_path / "arg") == tmp_path / "arg"
    assert datasets._data_home(None) == tmp_path / "env"
    monkeypatch.delenv("TORCHSPREG_DATA")
    monkeypatch.setattr(
        "libpysal.examples.base.get_data_home", lambda: str(tmp_path / "pysal")
    )
    assert datasets._data_home(None) == tmp_path / "pysal" / "torchspreg"


def test_cached_fallback_needs_no_network(tmp_path, monkeypatch):
    import urllib.request

    src = tmp_path / "src" / "houses.zip"
    src.parent.mkdir()
    _statlib_zip(src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    home = tmp_path / "home"
    home.mkdir()
    (home / "copy.zip").write_bytes(src.read_bytes())

    def urlopen(*args, **kwargs):
        raise AssertionError("no download expected")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    sources = (
        ("https://unreachable.example/houses.zip", "0" * 64, "houses.zip"),
        ("https://unreachable.example/copy.zip", sha, "copy.zip"),
    )
    frame, source = datasets._load_frame(home, sources=sources)
    assert source["sha256"] == sha
    np.testing.assert_allclose(frame.to_numpy(), ROWS)


def test_california_housing_assembles_the_bundle(monkeypatch):
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 20640
    frame = pd.DataFrame(
        {
            "value": rng.uniform(1e4, 5e5, n),
            "income": rng.uniform(0.5, 15, n),
            "age": rng.integers(1, 52, n).astype(float),
            "rooms": rng.integers(100, 5000, n).astype(float),
            "bedrooms": rng.integers(20, 1000, n).astype(float),
            "population": rng.integers(50, 5000, n).astype(float),
            "households": rng.integers(20, 1500, n).astype(float),
            "latitude": rng.integers(3250, 4200, n) / 100,
            "longitude": rng.integers(-12430, -11430, n) / 100,
        }
    )[list(datasets.COLUMNS)]
    source = {"url": "file:///x", "sha256": "0" * 64}
    monkeypatch.setattr(datasets, "_load_frame", lambda data_home: (frame, source))
    data = datasets.california_housing()
    assert data.X.shape == (n, 9) and data.y.shape == (n, 1)
    assert data.names == datasets.NAMES and data.source == source
    assert data.w.n == n and data.w.sparse.nnz == 4 * n
    assert list(data.table1.columns) == ["ols_beta", "ols_t", "sar_beta", "sar_t"]
    assert data.alpha == 0.8536
