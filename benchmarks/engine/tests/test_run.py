"""Runs, records and resuming (#273): n = 1,000, a few replications."""

import hashlib
import json
import mmap
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from filelock import FileLock

from .. import design as designs
from .. import fit as fits
from .. import run as engine
from .. import store as records
from .. import system, worker
from ..__main__ import main
from ..data import Scenario, build_geometry, make_dataset, probe_seeds
from ..design import DesignError, load_design
from ..fit import fit, timed_fit
from ..report import status, summary
from ..run import run
from ..store import Store, StoreError, accuracy, coefficients, load
from ..worker import Worker, failure

needs_spreg = pytest.mark.skipif(not system.has_spreg(), reason="needs spreg")
needs_memory = pytest.mark.skipif(
    not engine.can_measure_memory(), reason="process memory is not read here"
)


def design(configs=None, w="rook", reps=2, k=2, **per_n):
    return {
        "name": "test",
        "mode": "inference",
        "per_n": {"replications": reps, **per_n},
        "data": [{"n": 1000, "k": k, "w": w, "rho": 0.5}],
        "config": configs or [{"estimator": "GM_Lag"}],
    }


GM = [{"estimator": "GM_Lag"}, {"estimator": "GM_Error"}]
ALL = [
    {"estimator": ["ML_Lag", "ML_Error"], "method": ["cheb", "mc", "ord", "full"]},
    {"estimator": ["SpatialLag", "SpatialError"], "method": "lu"},
    {
        "estimator": ["ML_Lag", "ML_Error"],
        "method": "mc",
        "vm_traces": "stochastic",
    },
    {"estimator": ["GM_Lag", "GM_Error", "GM_Error_Hom"]},
    {"estimator": ["ML_Lag"], "method": "lu", "library": "spreg"},
]


# relative; parallel sums round differently from run to run, another dataset or
# other probes change an estimate by 1e-3 and more
SAME = 1e-7


def expect_spreg(table):
    """spreg 1.9 uses scipy.sparse.csr, removed in SciPy 2.0: a recorded error."""
    bad = table[(table["library"] == "spreg") & (table["outcome"] == "error")]
    if len(bad) and int(metadata.version("scipy").split(".")[0]) >= 2:
        pytest.xfail(bad["message"].iloc[0])


def quiet(*_):
    pass


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- fits that misbehave (run in the workers) ---------------------------------
def crash_on_gm_error(config, data, seeds, stage):
    stage("fitting")
    if config.estimator == "GM_Error" and config.library == "torchspreg":
        os._exit(3)
    return fit(config, data, seeds, stage)


def killed_on_gm_error(config, data, seeds, stage):
    if config.estimator == "GM_Error" and config.library == "torchspreg":
        os.kill(os.getpid(), signal.SIGKILL)
    return fit(config, data, seeds, stage)


def raise_on_gm_error(config, data, seeds, stage):
    stage("standard errors")
    if config.estimator == "GM_Error" and config.library == "torchspreg":
        raise ValueError("no luck\nsecond line")
    return fit(config, data, seeds, stage)


def no_memory(*_):
    raise MemoryError


def sleeps(_config, _data, _seeds, stage):
    stage("fitting")
    time.sleep(60)


def holds_memory(_config, _data, _seeds, stage):
    stage("fitting")
    kept = [np.ones(2**24) for _ in range(12)]  # 1.5 GiB
    time.sleep(60)
    return kept


# -- estimates ------------------------------------------------------------
@pytest.fixture(scope="module")
def full(tmp_path_factory, worker_id):
    """Every estimator; then replication 0 alone, in another order.

    The test processes share one run.
    """
    if not system.has_spreg():
        pytest.skip("needs spreg")
    base = tmp_path_factory.getbasetemp()
    base = (base if worker_id == "master" else base.parent) / "engine-full"
    d = design(ALL, w=["rook", "knn"], reference_first=2)
    with FileLock(str(base) + ".lock"):
        run(d, base / "all", progress=quiet)  # does nothing the second time
        run(d, base / "one", progress=quiet, replications=1, order_seed=1)
    return [load(base / name).set_index(["id", "r"]) for name in ("all", "one")]


def test_every_fit_is_recorded(full):
    planned = load_design(design(ALL, w=["rook", "knn"], reference_first=2))
    table = full[0]
    expect_spreg(table)
    fits = table[table["outcome"] != "cannot run"]
    assert (fits["outcome"] == "ok").all()
    assert len(fits) == planned.n_fits
    assert len(table) - len(fits) == sum(p.reason is not None for p in planned.points)


def test_order_and_replications_do_not_change_the_estimates(full):
    many, one = (t[t["outcome"] == "ok"] for t in full)
    assert set(one.index.get_level_values("r")) == {0}
    many = many.loc[one.index]
    assert (one["run_order"] != many["run_order"]).any()
    assert (one["data_hash"] == many["data_hash"]).all()
    for name in ("beta", "se_beta"):
        np.testing.assert_allclose(
            np.vstack(one[name]), np.vstack(many[name]), rtol=SAME
        )
    for name in ("spatial", "se_spatial"):
        np.testing.assert_allclose(one[name], many[name], rtol=SAME)


def test_configurations_share_their_datasets(full):
    ok = full[0][full[0]["outcome"] == "ok"].reset_index()
    assert (ok.groupby(["model", "w", "r"])["data_hash"].nunique() == 1).all()
    assert ok.groupby(["model", "w"])["data_hash"].nunique().eq(2).all()


def test_exact_methods_match_the_reference(full):
    ok = full[0][full[0]["outcome"] == "ok"]
    exact = ok[ok["method"].isin(["ord", "full"]) | (ok["library"] == "spreg")]
    exact = exact[exact["method"].notna()]
    gm = ok[ok["method"].isna() & (ok["library"] == "torchspreg")]
    for part in (exact, gm):
        assert len(part)
        assert part["delta_spatial"].max() < 1e-5
        assert part["delta_beta_max"].max() < 1e-5
    approx = ok[ok["method"].isin(["cheb", "mc"])]
    assert approx["delta_spatial"].between(1e-9, 0.5).all()


def test_gm_error_uses_the_hom_standard_error(full):
    expect_spreg(full[0])
    ok = full[0][full[0]["outcome"] == "ok"].reset_index()
    rows = ok[(ok["w"] == "rook") & (ok["r"] == 0) & (ok["model"] == "error")]
    by = {(x["library"], x["estimator"]): x for _, x in rows.iterrows()}
    mine, ref = by["torchspreg", "GM_Error"], by["spreg", "GM_Error"]
    hom = by["spreg", "GM_Error_Hom"]
    assert np.isnan(ref["se_spatial"])
    assert np.isnan(mine["spatial_low"])
    assert mine["reference"] == ref["id"]
    expected = abs(mine["spatial"] - ref["spatial"]) / hom["se_spatial"]
    assert mine["delta_spatial"] == expected


def test_intervals_and_truth(full):
    expect_spreg(full[0])
    row = full[0][full[0]["estimator"] == "GM_Error_Hom"].iloc[0]
    half = 1.959963984540054 * row["se_spatial"]
    assert row["spatial_low"] == pytest.approx(row["spatial"] - half)
    assert row["spatial_high"] == pytest.approx(row["spatial"] + half)
    assert row["beta_true"] == [1.0, 2.0, -1.0]
    half = 1.959963984540054 * np.array(row["se_beta"])
    np.testing.assert_allclose(row["beta_high"], np.array(row["beta"]) + half)


def test_coefficients_one_row_each(full):
    table = full[0].reset_index()
    long = coefficients(table)
    ok = table[table["outcome"] == "ok"]
    assert len(long) == 4 * len(ok)
    lag = long[(long["id"] == ok.iloc[0]["id"]) & (long["r"] == ok.iloc[0]["r"])]
    assert list(lag["parameter"])[:3] == ["constant", "x1", "x2"]
    assert set(long["parameter"]) == {"constant", "x1", "x2", "rho", "lambda"}
    spatial = long[long["parameter"].isin(["rho", "lambda"])]
    assert (spatial["true"] == 0.5).all()
    # from Parquet, lists come back as arrays
    lists = ("beta", "se_beta", "beta_true", "beta_low", "beta_high", "delta_beta")
    saved = {name: [np.asarray(v) for v in table[name]] for name in lists}
    assert long["delta"].notna().any()
    assert coefficients(table.assign(**saved)).equals(long)


def test_a_fit_equals_a_direct_fit(full):
    """What is recorded is the estimator's own answer to the same data."""
    from torchspreg import ML_Lag, RasterWeights

    s = Scenario("lag", n=1000, k=2, rho=0.5)
    data = make_dataset(s, 0, 1, build_geometry(1000, "rook", "holes", 0))
    seeds = probe_seeds(s, 0, 1)
    w = RasterWeights(data.geometry.mask, contiguity="rook")
    m = ML_Lag(data.y, data.X[:, 1:], w=w, method="mc", seed=seeds["logdet"])
    t = full[0].reset_index()
    row = t[
        (t["label"] == "ML_Lag mc 100x32 cpu float64")
        & (t["w"] == "rook")
        & (t["r"] == 1)
    ].iloc[0]
    assert row["data_hash"] == data.hash
    np.testing.assert_allclose(
        [*row["beta"], row["spatial"]], m.betas.ravel(), rtol=SAME
    )
    np.testing.assert_allclose(
        [*row["se_beta"], row["se_spatial"]], np.ravel(m.std_err), rtol=SAME
    )


# -- records ----------------------------------------------------------------
def test_records_say_what_ran_and_where(tmp_path):
    d = design(GM)
    path = run(d, tmp_path / "s", progress=quiet, seed=5)
    start, end = lines(path / "runs.jsonl")
    assert (start["event"], end["event"], end["status"]) == ("start", "end", "complete")
    assert start["overrides"] == {"seed": 5}
    assert start["design_hash"] == load_design(d).hash
    for name in (
        "torchspreg",
        "git_commit",
        "code_modified",
        "code_fingerprint",
        "cpu",
        "cpu_count",
        "memory_gib",
        "gpus",
        "platform",
        "packages",
        "threads",
    ):
        assert name in start
    assert end["outcomes"] == {"ok": len(lines(path / "fits.jsonl"))}
    assert len(list(path.glob("design-*.json"))) == 1
    row = load(path).iloc[0]
    assert row["machine"] == start["machine"]
    assert row["git_commit"] == start["git_commit"]
    assert row["n"] == 1000
    assert row["n_cells"] != 1000
    assert sorted(load(path)["run_order"].unique()) == list(range(4))
    assert min(row["elapsed_s"], row["fit_s"]) > 0
    if engine.can_measure_memory():
        assert row["peak_gib"] > 0.05
        assert row["available_gib"] > 0
        assert row["swap_peak_gib"] >= 0


@needs_spreg
def test_more_replications_add_to_the_records(tmp_path):
    path = run(design(reps=1), tmp_path / "s", progress=quiet)
    first = (path / "fits.jsonl").read_text()
    assert len(load(path)) == 1
    assert load(path)["delta_spatial"].isna().all()
    run(design(reps=3, reference_first=2), path, progress=quiet)
    assert (path / "fits.jsonl").read_text().startswith(first)
    table = load(path)
    mine = table[table["library"] == "torchspreg"].sort_values("r")
    assert list(mine["r"]) == [0, 1, 2]
    # the reference fitted later also serves replication 0
    assert list(mine["delta_spatial"].isna()) == [False, False, True]
    before = (path / "fits.jsonl").read_text()
    run(design(reps=3, reference_first=2), path, progress=quiet)
    assert (path / "fits.jsonl").read_text() == before


def test_more_replications_add_nothing_to_a_configuration_with_first(tmp_path):
    def d(reps, first=2):
        return design([*GM[:1], GM[1] | {"first": first}], reps=reps)

    path = run(d(3), tmp_path / "s", progress=quiet)
    first = (path / "fits.jsonl").read_text()
    run(d(5), path, progress=quiet)
    assert (path / "fits.jsonl").read_text().startswith(first)
    table = load(path)
    r = {name: sorted(rows["r"]) for name, rows in table.groupby("estimator")}
    assert r == {"GM_Lag": [0, 1, 2, 3, 4], "GM_Error": [0, 1]}
    assert len(lines(path / "fits.jsonl")) == 7  # none of them twice
    # what it leaves out is neither missing nor a failure
    text = status(load_design(d(5)), path)
    assert "7 of 7 runs recorded" in text
    assert "2/2" in text
    found = accuracy(table).set_index("estimator")
    assert dict(found["fits"]) == {"GM_Lag": 5, "GM_Error": 2}
    assert set(found["failed"]) == {0}
    run(d(5, first=3), path, progress=quiet)
    assert [(x["estimator"], x["r"]) for x in lines(path / "fits.jsonl")[7:]] == [
        ("GM_Error", 2)
    ]


def test_a_cut_off_line_is_dropped_and_refitted(tmp_path):
    path = run(design(reps=2), tmp_path / "s", progress=quiet)
    file = path / "fits.jsonl"
    whole = file.read_bytes()
    file.write_bytes(whole[:-40])
    assert len(load(path)) == 1
    run(design(reps=2), path, progress=quiet)
    assert len(lines(file)) == 2
    assert len(load(path)) == 2


def test_other_conditions_are_refused(tmp_path, monkeypatch):
    path = run(design(reps=1), tmp_path / "s", progress=quiet)
    real = engine.system

    def changed(**new):
        monkeypatch.setattr(engine, "system", lambda: {**real(), **new})

    packages = real()["packages"]
    for new in (
        {"machine": "other"},
        {"code_fingerprint": "0" * 16},
        {"python": "3.0"},
        {"packages": {**packages, "scipy": "0.1"}},
    ):
        changed(**new)
        with pytest.raises(StoreError, match="other conditions"):
            run(design(reps=2), path, progress=quiet)
    assert len(lines(path / "fits.jsonl")) == 1
    run(design(reps=2), path, progress=quiet, allow_mixed=True)
    assert len(load(path)) == 2
    assert "scipy" in lines(path / "runs.jsonl")[-2]["differs"][0]


def test_the_code_is_named_wherever_it_is(tmp_path, monkeypatch):
    """Also below a folder named tests; the tests themselves do not count."""
    import torchspreg

    names = ("torchspreg/__init__.py", "torchspreg/tests/test_a.py")
    names += ("benchmarks/_common.py", "benchmarks/engine/system.py")

    def named(folder, changed=None):
        files = {name: tmp_path / folder / name for name in names}
        for name, file in files.items():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("x = 2" if name == changed else "x = 1")
        monkeypatch.setattr(torchspreg, "__file__", str(files[names[0]]))
        monkeypatch.setattr(system, "__file__", str(files[names[3]]))
        return system.code_fingerprint()

    same = named("plain")
    assert named("tests/copy") == same
    for name in names:
        assert (named("tests/copy", changed=name) == same) == ("/tests/" in name)


@needs_spreg
def test_a_mixed_store_resumes_only_as_mixed(tmp_path, monkeypatch):
    """Another CPU may round the data differently: its hashes are its own."""
    path = run(design(reps=2), tmp_path / "s", progress=quiet)
    rows = lines(path / "fits.jsonl")
    for row in rows:
        row["data_hash"] = "0" * 64
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (path / "fits.jsonl").write_text(text)
    here = {**engine.system(), "machine": "other"}
    monkeypatch.setattr(engine, "system", lambda: here)
    d = design(reps=2, reference_first=2)
    run({**d, "per_n": {**d["per_n"], "replications": 1}}, path, allow_mixed=True)
    with pytest.raises(StoreError, match="other conditions"):
        run(d, path, progress=quiet)
    run(d, path, progress=quiet, allow_mixed=True)
    table = load(path)
    assert len(table) == 4
    # a fit is never compared with a reference on other data
    assert table["delta_spatial"].isna().all()


@needs_spreg
def test_changed_data_are_refused(tmp_path):
    path = run(design(reps=1), tmp_path / "s", progress=quiet)
    row = json.loads((path / "fits.jsonl").read_text())
    row["data_hash"] = "0" * 64
    (path / "fits.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(StoreError, match="not the dataset"):
        run(design(GM[:1], reps=1, reference_first=1), path, progress=quiet)
    assert lines(path / "runs.jsonl")[-1]["status"] == "failed"


def test_one_run_at_a_time(tmp_path):
    first = Store(tmp_path / "s")
    with pytest.raises(StoreError, match="another run"):
        Store(tmp_path / "s")
    first.close()
    Store(tmp_path / "s").close()


def test_stores_load_together(tmp_path):
    a = run(design(reps=1), tmp_path / "a", progress=quiet)
    b = run(design(reps=1), tmp_path / "b", progress=quiet, seed=1)
    table = load(a, b)
    assert list(table["store"]) == [str(a), str(b)]
    assert table["data_hash"].nunique() == 2
    long = coefficients(table)
    assert not long.duplicated(["store", "id", "r", "parameter"]).any()
    assert set(long["seed"]) == {0, 1}


def test_a_cap_is_not_the_memory_of_the_machine(tmp_path):
    if not engine.can_measure_memory():
        pytest.skip("no memory cap here")
    for cap in (4, 8):
        path = run(design(reps=1), tmp_path / "s", progress=quiet, memory_gib=cap)
    table = load(path)
    assert set(table["memory_gib"]) == {4.0, 8.0}
    assert set(table["ram_gib"]) == {engine.system()["memory_gib"]}


@needs_spreg
def test_a_point_has_one_role(tmp_path):
    path = run(design(reps=3, reference_first=1), tmp_path / "s", progress=quiet)
    more = [{"estimator": "GM_Lag", "library": ["torchspreg", "spreg"]}]
    run(design(more, reps=3, reference_first=1), path, progress=quiet)
    table = load(path)
    assert set(table.loc[table["library"] == "spreg", "role"]) == {"both"}


def test_the_most_exact_reference_wins():
    base = {
        **{"model": "lag", "n": 10**4, "k": 2, "rho": 0.5, "w": "rook"},
        **{
            "mask": "holes",
            "x": "smooth",
            "seed": 0,
            "r": 0,
            "outcome": "ok",
            "mode": "inference",
        },
        **{"estimator": "ML_Lag", "library": "torchspreg", "method": "lu"},
        **{"dtype": "float64", "w_repr": "raster"},
    }
    rows = [
        {**base, "id": i, "vm_traces": t, "trace_probes": p, "trace_probe_batch": b}
        for i, t, p, b in (
            ("few", "stochastic", 1, 16),
            ("usual", "stochastic", 32, 16),
            ("many", "stochastic", 64, 16),
            ("dense", "dense", None, None),
        )
    ]
    for order in (rows, rows[::-1]):
        for left, best in ((4, "dense"), (3, "usual")):
            some = [x for x in order if left == 4 or x["id"] != "dense"]
            (found,) = records._find_references(some).values()
            assert found["id"] == best


# -- order and memory ---------------------------------------------------------
def test_order_is_seeded_and_references_come_first():
    d = load_design(design(ALL, w=["rook", "knn"], reps=5, reference_first=2))
    units = engine.make_units(d)
    assert [u.order for u in units] == list(range(len(units)))
    again = engine.make_units(d)
    assert units == again
    other = engine.make_units(
        load_design(
            design(ALL, w=["rook", "knn"], reps=5, reference_first=2), order_seed=1
        )
    )
    assert [u.points for u in units] != [u.points for u in other]
    assert {(p.id, u.r) for u in units for p in u.points} == {
        (p.id, r) for p in d.runnable for r in range(p.runs)
    }
    for u in units:
        roles = [p.role != "measured" for p in u.points]
        assert roles == sorted(roles, reverse=True)
    # taking finished fits out leaves the order of the rest
    done = {(p.id, u.r) for u in units[:4] for p in u.points}
    left = engine.make_units(d, done)
    assert left == units[4:]


def test_the_order_of_the_shipped_designs():
    """A store is resumed in the order it was started in; reach goes up in k since
    v0.3.1, the others are as in v0.3.0."""
    for name, pinned in SHIPPED_ORDER.items():
        units = engine.make_units(load_design(DESIGNS / f"{name}.toml"))
        text = json.dumps([(u.order, u.r, [p.id for p in u.points]) for u in units])
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == pinned


DESIGNS = Path(engine.__file__).parent / "designs"
SHIPPED_ORDER = {
    "smoke": "dccd2921ef46de64",
    "scaling": "5e6288ef9da0be08",
    "reach": "1cf3164a6a209def",
}


# -- failures -----------------------------------------------------------------
def test_a_crash_loses_only_its_fit(tmp_path):
    d = design(GM)
    path = run(d, tmp_path / "s", fit=crash_on_gm_error, progress=quiet)
    table = load(path)
    bad = table[table["outcome"] != "ok"]
    assert len(table) == load_design(d).n_fits
    assert list(bad["outcome"]) == ["crashed"] * 2
    assert set(bad["label"]) == {"GM_Error cpu float64"}
    assert set(bad["message"]) == {"exit code 3"}
    assert set(bad["stage"]) == {"fitting"}
    # recorded failures stay unless asked for
    run(d, path, progress=quiet)
    assert (load(path)["outcome"] == "crashed").sum() == 2
    run(d, path, progress=quiet, retry_failed=True)
    assert (load(path)["outcome"] == "ok").all()
    assert len(load(path)) == len(table)


def test_an_exception_is_recorded(tmp_path):
    path = run(
        design(GM, reps=1), tmp_path / "s", fit=raise_on_gm_error, progress=quiet
    )
    table = load(path).set_index("label")
    row = table.loc["GM_Error cpu float64"]
    assert row["outcome"] == "error"
    assert row["message"].startswith("ValueError: no luck (test_run.py:")
    assert row["stage"] == "standard errors"
    assert table.loc["GM_Lag cpu float64", "outcome"] == "ok"


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGKILL")
def test_killed_by_the_system_is_out_of_memory(tmp_path):
    path = run(
        design(GM, reps=1),
        tmp_path / "s",
        fit=killed_on_gm_error,
        progress=quiet,
    )
    table = load(path)
    bad = table[table["outcome"] != "ok"]
    assert list(bad["outcome"]) == ["out of memory"]
    assert "SIGKILL" in bad["message"].iloc[0]
    # it was repeated in a new process before it was recorded
    assert bad["first_in_process"].all()


def test_memory_error_is_out_of_memory(tmp_path):
    path = run(design(reps=1), tmp_path / "s", fit=no_memory, progress=quiet)
    assert list(load(path)["outcome"]) == ["out of memory"]


def test_time_cap(tmp_path):
    d = {**design(reps=1), "limits": {"fit_seconds": 0.5}}
    path = run(d, tmp_path / "s", fit=sleeps, progress=quiet)
    row = load(path).iloc[0]
    assert (row["outcome"], row["stage"]) == ("time cap", "fitting")
    assert 0.5 <= row["elapsed_s"] < 10


@needs_memory
def test_memory_cap(tmp_path):
    d = {**design(reps=1), "limits": {"memory_gib": 1.0}}
    path = run(d, tmp_path / "s", fit=holds_memory, progress=quiet)
    row = load(path).iloc[0]
    assert (row["outcome"], row["stage"]) == ("memory cap", "fitting")
    assert row["peak_gib"] > 1.0
    assert "cap 1 GiB" in row["message"]


@needs_memory
def test_a_cap_below_the_data_ends(tmp_path):
    """A new process over the cap before any fit is recorded, not repeated."""
    d = {**design(GM, reps=1), "limits": {"memory_gib": 0.02}}
    table = load(run(d, tmp_path / "s", progress=quiet))
    assert list(table["outcome"]) == ["memory cap"] * 2
    assert set(table["stage"]) == {"simulating data"}


class Scripted:
    """A process that sends the given messages and dies; then a new one."""

    def __init__(self, scripts):
        self.scripts, self.made = scripts, 0

    def __call__(self, _fit):
        w = Worker.__new__(Worker)
        messages = list(self.scripts[self.made])
        self.made += 1
        w.n_started, w.current, w.stopped = 0, None, None
        w._begin("simulating data")
        w.send = w.check = quiet
        w.ready = lambda _: True
        w.death = lambda: {"outcome": "memory cap", "message": "m"}
        w.close = lambda: None
        w.conn = SimpleNamespace(recv=lambda: messages.pop(0) if messages else end())
        return w


def end():
    raise EOFError


DATA = ("data", {"data_hash": "h", "n": 900})
OK = ("done", {"outcome": "ok", "beta": [1.0]})
MORE = ("done", {"outcome": "out of memory", "message": "m"})


@pytest.mark.parametrize(
    ("scripts", "outcomes"),
    [
        # nothing ran yet: the data are too much, for every fit
        ([[]], ["memory cap"] * 2),
        ([[DATA]], ["memory cap"] * 2),
        # died in the first fit: recorded, the other one goes on
        ([[DATA, ("started", 0)], [DATA, ("started", 0), OK]], ["memory cap", "ok"]),
        # died in the second: repeated in a new process, then recorded
        (
            [[DATA, ("started", 0), OK, ("started", 1)], [DATA, ("started", 0)]],
            ["ok", "memory cap"],
        ),
        (
            [
                [DATA, ("started", 0), OK, ("started", 1), MORE],
                [DATA, ("started", 0), OK, ("idle", None)],
            ],
            ["ok", "ok"],
        ),
        # died between two fits: the second goes to a new process
        ([[DATA, ("started", 0), OK], [DATA, ("started", 0), OK]], ["ok", "ok"]),
    ],
)
def test_what_a_full_process_loses(monkeypatch, scripts, outcomes):
    make = Scripted(scripts)
    units = engine.make_units(load_design(design(GM, reps=1)))[:1]
    p = units[0].points[0]
    unit = engine.Unit(0, 0, (p, p))
    got = []
    caps = {"memory_gib": None, "fit_seconds": None}
    monkeypatch.setattr(engine, "Worker", make)
    runner = engine._Runner(lambda *a: got.append(a[2]["outcome"]), quiet, caps, None)
    runner.run([unit])
    assert got == outcomes
    assert make.made == len(scripts)


def test_data_too_large_are_not_simulated(tmp_path):
    d = design(reps=1)
    d["data"][0]["n"] = 10**8
    d["limits"] = {"memory_gib": 1.0}
    if not engine.can_measure_memory():
        pytest.skip("no memory cap here")
    row = load(run(d, tmp_path / "s", progress=quiet)).iloc[0]
    assert row["outcome"] == "cannot run"
    assert "simulating the data needs" in row["message"]


def test_a_missing_device_cannot_run(tmp_path, monkeypatch):
    absent = {"cpu": None, "cuda": "no CUDA device here", "mps": None}
    monkeypatch.setattr(engine, "available_devices", lambda: absent)
    d = design([{"estimator": "GM_Lag", "device": ["cpu", "cuda"]}], reps=1)
    for _ in range(2):  # once per point, also when resumed
        path = run(d, tmp_path / "s", progress=quiet)
    rows = {r["device"]: r for r in lines(path / "fits.jsonl")}
    assert len(lines(path / "fits.jsonl")) == 2
    assert rows["cpu"]["outcome"] == "ok"
    assert rows["cuda"]["message"] == "no CUDA device here"


def test_without_spreg_its_fits_cannot_run(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "has_spreg", lambda: False)
    table = load(run(design(reps=1, reference_first=1), tmp_path, progress=quiet))
    by = table.set_index("library")
    assert by.loc["torchspreg", "outcome"] == "ok"
    assert by.loc["spreg", "outcome"] == "cannot run"
    assert by.loc["spreg", "message"] == "spreg is not installed"


def test_a_raised_limit_replaces_cannot_run(tmp_path):
    d = design([{"estimator": "ML_Lag", "method": "ord"}], reps=1)
    path = run({**d, "limits": {"ord": 100}}, tmp_path / "s", progress=quiet)
    assert list(load(path)["outcome"]) == ["cannot run"]
    run(d, path, progress=quiet)
    assert list(load(path)["outcome"]) == ["ok"]


def test_a_changed_reason_is_recorded_again(tmp_path):
    d = design([{"estimator": "ML_Lag", "method": "ord"}], reps=1)
    for limit in (100, 200, 200):
        path = run({**d, "limits": {"ord": limit}}, tmp_path / "s", progress=quiet)
    said = [row["message"] for row in lines(path / "fits.jsonl")]
    assert said == [f"over the ord limit (n <= {limit})" for limit in (100, 200)]


def test_ctrl_c_ends_the_run_and_it_resumes(tmp_path):
    seen = []

    def stop(text):
        seen.append(text)
        if text.startswith("error"):
            raise KeyboardInterrupt
        if text.startswith("interrupted"):  # Ctrl-C also ended the tee that reads this
            raise BrokenPipeError

    d = design(GM, reps=2)
    with pytest.raises(KeyboardInterrupt):
        run(d, tmp_path / "s", fit=raise_on_gm_error, progress=stop)
    assert lines(tmp_path / "s" / "runs.jsonl")[-1]["status"] == "interrupted"
    table = load(run(d, tmp_path / "s", progress=quiet, retry_failed=True))
    assert (table["outcome"] == "ok").all()
    assert len(table) == 4


WAITING = """
import time
from pathlib import Path

from benchmarks.engine import __main__ as command
from benchmarks.engine import run as engine

here = Path(__file__).parent


def waits(*_, **__):
    (here / "fitting").touch()
    time.sleep(300)


if __name__ == "__main__":
    engine.timed_fit = waits
    command._stop_as_ctrl_c_does()
    command.main(["run", str(here / "d.toml"), "--out", str(here / "s")])
"""


@pytest.mark.skipif(sys.platform == "win32", reason="no such signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGKILL"])
def test_a_run_that_is_killed_stops_its_fit(tmp_path, name):
    """Else the fit goes on without a cap, beside that of the next run."""
    (tmp_path / "script.py").write_text(WAITING)
    (tmp_path / "d.toml").write_text(
        'name = "t"\nmode = "timing"\n[[data]]\nn = 1000\nk = 2\nrho = 0.5\n'
        '[[config]]\nestimator = "GM_Lag"\n'
    )
    (tmp_path / "data").mkdir()
    root = str(engine.Path(engine.__file__).parents[2])
    env = {**os.environ, "PYTHONPATH": root, "TMPDIR": str(tmp_path / "data")}
    ran = subprocess.Popen(
        [sys.executable, str(tmp_path / "script.py")],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        end = time.monotonic() + 120
        while not (tmp_path / "fitting").exists():
            assert ran.poll() is None, ran.stderr.read()
            assert time.monotonic() < end
            time.sleep(0.05)
        # a closed terminal signals the fit's process as well
        send = os.killpg if name == "SIGHUP" else os.kill
        send(ran.pid, getattr(signal, name))
        # the fit's process holds stderr open: this waits for its end too
        said = ran.communicate(timeout=60)[1]
    finally:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(ran.pid, signal.SIGKILL)
    left = list((tmp_path / "data").glob("benchmark-engine-*"))
    last = lines(tmp_path / "s" / "runs.jsonl")[-1]
    if name == "SIGKILL":
        assert len(left) == 1  # nobody could remove them
        assert last["event"] == "start"
    else:
        assert not left
        assert last["status"] == "interrupted"
        assert "the same command resumes the run" in said


@pytest.mark.parametrize("timed", [False, True])
def test_a_library_is_imported_before_the_clock_starts(monkeypatch, timed):
    """Else the first fit of spreg in a process takes longer by its import."""
    seen, library = [], fits._library
    monkeypatch.setattr(
        fits, "_library", lambda c: seen.append("library") or library(c)
    )
    monkeypatch.setattr(fits, "perf_counter", lambda: seen.append("clock") or 0.0)
    p = load_design(design(reps=1)).points[0]
    what = p.config, make_dataset(p.scenario, 0, 0), probe_seeds(p.scenario, 0, 0)
    if timed:
        timed_fit(*what, seen.append, warmup=0, fits=1)
    else:
        fit(*what, seen.append)
    assert seen[0] == "library"
    assert len(seen) > 2


def test_a_process_has_its_libraries_before_it_is_ready():
    """Importing them takes seconds, which are not those of the first dataset."""
    code = (
        "import sys\n"
        "from benchmarks.engine import worker\n"
        "class Conn:\n"
        "    def send(self, message):\n"
        "        print(message[0], {'torch', 'torchspreg'} <= sys.modules.keys())\n"
        "    def recv(self):\n"
        "        raise EOFError\n"
        "worker._serve(Conn(), None)\n"
    )
    root = str(engine.Path(engine.__file__).parents[2])
    env = {**os.environ, "PYTHONPATH": root}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert done.stdout.split() == ["ready", "True"], done.stderr


def test_a_process_that_dies_at_once_is_noticed():
    """Also if its end of the pipe stays open, as on Windows."""
    w = Worker.__new__(Worker)
    w.process = SimpleNamespace(is_alive=lambda: False)
    w.conn = SimpleNamespace(poll=lambda _: False)
    assert not w._starts()


def test_a_script_without_a_main_guard_is_told_so(tmp_path):
    """Its workers would run the script again; no fit is blamed for it."""
    script = tmp_path / "script.py"
    script.write_text(
        "from benchmarks.engine.run import run\n"
        f"run({design(reps=1)!r}, {str(tmp_path / 's')!r})\n"
    )
    root = str(engine.Path(engine.__file__).parents[2])
    env = {**os.environ, "PYTHONPATH": root}
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert done.returncode
    assert "the fit process did not start" in done.stderr
    assert "a script that calls run() needs" in done.stderr
    assert not (tmp_path / "s" / "fits.jsonl").read_text()
    assert load(tmp_path / "s").empty


@pytest.mark.parametrize(
    "text",
    [
        "CUDA out of memory. Tried to allocate 2.00 GiB",
        "Invalid buffer size: 32.00 GiB",
        "DefaultCPUAllocator: not enough memory: you tried to allocate 8 bytes.",
        "DefaultCPUAllocator: can't allocate memory: you tried to allocate 8 bytes",
    ],
)
def test_memory_errors_are_recognized(text):
    assert failure(RuntimeError(text))["outcome"] == "out of memory"
    assert failure(RuntimeError("singular matrix"))["outcome"] == "error"


@pytest.mark.parametrize("home", ["/Users/jane", r"C:\Users\jane"])
def test_messages_do_not_name_the_user(monkeypatch, home):
    monkeypatch.setattr(worker.Path, "home", lambda: home)
    for e in (
        FileNotFoundError(2, "No such file", home + "/data"),
        ValueError("a" * 490 + home + "/data"),  # cut inside the path
    ):
        assert "Users" not in failure(e)["message"]


def test_a_process_keeps_apart_what_it_reuses():
    kept = worker._Geometries()
    a = kept(Scenario("lag", 1000, 2, 0.5, mask="holes"), 0)
    assert kept(Scenario("error", 1000, 8, 0.1, mask="holes"), 0) is a
    for other in (
        (Scenario("lag", 1000, 2, 0.5, mask="full"), 0),
        (Scenario("lag", 1000, 2, 0.5, w="queen"), 0),
        (Scenario("lag", 1000, 2, 0.5), 1),
    ):
        assert kept(*other) is not a


@needs_memory
def test_the_peak_restarts():
    system.reset_peak()
    with mmap.mmap(-1, 2**28) as big:  # 0.25 GiB, given back at once
        big.write(b"1" * 2**28)
        high = system.peak_gib()
    system.reset_peak()
    assert system.peak_gib() < high - 0.2


def test_a_worker_keeps_its_highest_memory(monkeypatch):
    w = Worker.__new__(Worker)
    w.stopped = w.current = None
    w.process = SimpleNamespace(pid=0, kill=lambda: None)
    w._begin("fitting")
    for now in (1.0, 3.0, 2.0):
        monkeypatch.setattr(worker, "memory_gib", lambda _, now=now: now)
        w.check(None, None)
    assert (w.peak_gib, w.last_gib) == (3.0, 2.0)
    assert w.stopped is None
    w.check(1.5, None)
    assert w.stopped[0] == "memory cap"


def test_a_worker_keeps_the_most_swap_of_each_fit(monkeypatch):
    w = Worker.__new__(Worker)
    w.stopped = w.current = None
    w.process = SimpleNamespace(pid=0, kill=lambda: None)
    monkeypatch.setattr(worker, "memory_gib", lambda _: 1.0)
    w._begin("fitting")
    for now in (1.0, 3.0, None, 2.0):
        monkeypatch.setattr(worker, "swap_gib", lambda now=now: now)
        w.check(None, None)
    assert w.swap_peak_gib == 3.0
    w._begin("fitting")  # the next one starts its own
    w.check(None, None)
    assert w.swap_peak_gib == 2.0


@needs_memory
def test_swap_is_read_as_the_system_shows_it():
    now = system.swap_gib()
    assert now is not None
    assert now >= 0
    if sys.platform == "darwin":
        shown = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
        ).stdout
        used = float(shown.split("used = ")[1].split("M")[0]) / 1024
        assert now == pytest.approx(used, abs=0.5)
    assert system.free_memory()["swap_used_gib"] == pytest.approx(now, abs=0.5)


@needs_memory
def test_without_a_cap_the_machine_sets_one(tmp_path):
    path = run(design(reps=1), tmp_path / "s", progress=quiet)
    start = lines(path / "runs.jsonl")[0]
    assert start["limits"]["memory_gib"] is None
    assert start["caps"]["memory_gib"] == pytest.approx(0.9 * start["memory_gib"])


def test_a_store_holds_one_mode(tmp_path):
    path = run(design(reps=1), tmp_path / "s", progress=quiet)
    store = Store(path)
    with pytest.raises(StoreError, match="records of inference mode, not timing"):
        store.check_same(engine.system(), "timing")
    store.close()


# -- interfaces ---------------------------------------------------------------
def test_the_environment_keeps_its_threads(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # torch caps it at the cores
    path = run(design(reps=2), tmp_path / "s", progress=quiet)
    assert set(load(path)["torch_threads"]) == {1}


def test_command_line(tmp_path, capsys):
    file = tmp_path / "d.toml"
    file.write_text(
        'name = "cli"\nmode = "inference"\n[per_n]\nreplications = 5\n'
        "[[data]]\nn = [1000, 10_000]\nk = 2\nrho = 0.5\n"
        '[[config]]\nestimator = "GM_Lag"\n'
    )
    out = tmp_path / "s"
    args = ["run", str(file), "--out", str(out), "--n", "1000"]
    main([*args, "--set", "replications=1"])
    assert "complete: 1 ok" in capsys.readouterr().out
    assert next(out.glob("design-*.toml")).read_bytes() == file.read_bytes()
    with pytest.raises(SystemExit, match="error: replications must be"):
        main([*args, "--set", "replications=0"])


def test_a_design_is_read_once(tmp_path, monkeypatch, capsys):
    """It can come from a pipe, which is empty the second time."""
    file, path = tmp_path / "d.toml", tmp_path / "s"
    file.write_text(
        'name = "cli"\nmode = "inference"\n[per_n]\nreplications = 1\n'
        '[[data]]\nn = 1000\nk = 2\nrho = 0.5\n[[config]]\nestimator = "GM_Lag"\n'
    )
    real, seen = designs._read, []
    monkeypatch.setattr(designs, "_read", lambda s: seen.append(s) or real(s))
    main(["run", str(file), "--out", str(path)])
    assert "complete: 1 ok" in capsys.readouterr().out
    assert len(seen) == 1
    # a loaded design runs as it is
    run(load_design(file, replications=2), path, progress=quiet)
    assert len(lines(path / "fits.jsonl")) == 2
    with pytest.raises(DesignError, match="takes no overrides"):
        run(load_design(file), path, replications=2)


def test_a_design_from_python_is_kept_as_it_was_read(tmp_path):
    """Also with keys and ranges of NumPy: the copy is the same design."""
    d = design([{"estimator": "GM_Lag"}], reps=1)
    d["data"][0]["beta"] = "a"
    d["beta"] = {"a": {k: range(k + 1) for k in np.array([2, 8])}}
    path = run(d, tmp_path / "s", progress=quiet)
    (copy,) = path.glob("design-*.json")
    assert load_design(json.loads(copy.read_text())).hash == load_design(d).hash


# -- sets of true coefficients ------------------------------------------------
USUAL, SMALL = [1.0, 2.0, -1.0], [1.0, 0.5, -0.25]


def with_sets(names=("usual", "small"), small=SMALL, **more):
    d = design([{"estimator": ["GM_Lag", "ML_Lag"], "method": "mc"}], **more)
    d["data"][0]["beta"] = list(names)
    return {**d, "beta": {"usual": {"2": USUAL}, "small": {"2": small}}}


def test_records_name_the_true_coefficients(tmp_path):
    path = run(design(reps=1), tmp_path / "s", progress=quiet)
    (usual,) = lines(path / "fits.jsonl")
    assert (usual["beta_set"], usual["beta_true"]) == (None, USUAL)
    # a store can hold data with and without a set
    run(with_sets(reps=1, reference_first=1), path, progress=quiet)
    table = load(path)
    for name, beta in (("usual", USUAL), ("small", SMALL)):
        rows = table[table["beta_set"] == name]
        assert set(map(tuple, rows["beta_true"])) == {tuple(beta)}
        assert rows["var_xb"].nunique() == rows["data_hash"].nunique() == 1
        ml = rows[rows["label"].str.startswith("ML_Lag mc")].iloc[0]
        # the reference of its own set
        refs = table[table["id"] == ml["reference"]]
        assert set(refs["beta_set"]) == {name}
        found = coefficients(rows[rows["estimator"] == "GM_Lag"])
        assert found["true"].tolist()[:3] == beta
        assert set(found["beta_set"]) == {name}
    same = table[(table["beta_set"] == "usual") & (table["outcome"] == "ok")].iloc[0]
    assert (same["data_hash"], same["var_xb"]) == (usual["data_hash"], usual["var_xb"])
    assert "small" in summary(path)


def test_a_set_cannot_change_within_a_store(tmp_path):
    path = run(with_sets(reps=1), tmp_path / "s", progress=quiet)
    changed = with_sets(small=[1.0, 0.5, -0.5], reps=1)
    for allow in (False, True):
        with pytest.raises(StoreError, match=r"\[beta.small\] has other values"):
            run(changed, path, progress=quiet, allow_mixed=allow)
    with pytest.raises(StoreError, match="other values"):
        status(load_design(changed), path)
    other = run(changed, tmp_path / "other", progress=quiet)
    with pytest.raises(StoreError, match="read the directories one by one"):
        load(path, other)
    assert "2 of 2" in status(load_design(with_sets(("small",), reps=1)), path)


def test_the_beta_file_is_kept_with_the_records(tmp_path):
    (tmp_path / "b.toml").write_text("[beta.a]\n2 = [1, 2, -1]\n")
    file = tmp_path / "d.toml"
    file.write_text(
        'name = "t"\nmode = "inference"\nbeta_file = "b.toml"\n'
        "[per_n]\nreplications = 1\n[[data]]\nn = 1000\nk = 2\nrho = 0.5\n"
        'beta = "a"\n[[config]]\nestimator = "GM_Lag"\n'
    )
    path = run(file, tmp_path / "s", progress=quiet)
    (kept,) = path.glob("beta-*.toml")
    assert kept.read_bytes() == (tmp_path / "b.toml").read_bytes()
    (copy,) = path.glob("design-*.toml")
    assert copy.stem.removeprefix("design-") == kept.stem.removeprefix("beta-")


def test_records_of_v030_are_read(tmp_path):
    """They lack the fields that came later."""
    path = run(design(reps=2, reference_first=1), tmp_path / "s", progress=quiet)
    now = load(path)
    rows = lines(path / "fits.jsonl")
    later = ("beta_set", "var_xb", "disk_free_gib", "swap_peak_gib")
    for row in rows:
        for name in ("beta_true", *later):
            row.pop(name, None)
    (path / "fits.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    old = load(path)
    assert set(later) <= set(old)
    assert old["beta_true"].tolist() == now["beta_true"].tolist()
    assert old["delta_spatial"].dropna().tolist() == (
        now["delta_spatial"].dropna().tolist()
    )
    assert len(coefficients(old)) == len(coefficients(now))
    assert len(accuracy(old.drop(columns="beta_set"))) == len(accuracy(now))
    assert summary(path)
    assert "3 of 3" in status(load_design(design(reps=2, reference_first=1)), path)
    before = (path / "fits.jsonl").read_text()
    run(design(reps=2, reference_first=1), path, progress=quiet)
    assert (path / "fits.jsonl").read_text() == before


def test_default_store_is_a_plain_directory():
    path = engine.default_store("../a b/c")
    assert path.parent == records.Path(engine.RESULTS_DIR) / "engine"
    assert path.name == "a-b-c"
