"""Timing and reach modes, auto, status and summary (#273): n = 1,000."""

import json
import os
from contextlib import nullcontext
from itertools import groupby
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from .. import run as engine
from .. import store as records
from .. import system
from ..__main__ import main
from ..design import DesignError, load_design
from ..fit import fit, timed_fit
from ..report import status, summary
from ..run import CheckFailed, run
from ..store import Store, _two_stage, accuracy, load, reach, timings
from ..worker import StartError, Worker
from .test_run import (
    DATA,
    OK,
    Scripted,
    design,
    holds_memory,
    lines,
    needs_memory,
    needs_spreg,
    quiet,
    sleeps,
)

LAG = [{"estimator": "ML_Lag", "method": ["cheb", "full"]}]


def timing(configs=LAG, processes=1, fits=2, **per_n):
    per_n = {"processes": processes, "fits": fits, "warmup": 1, **per_n}
    return {**design(configs), "mode": "timing", "per_n": per_n}


def reaching(configs, n=(1000, 10_000, 100_000), data=None, **limits):
    d = {**design(configs), "mode": "reach", "per_n": {}}
    d["data"][0] |= {"n": list(n), **(data or {})}
    return {**d, "limits": {"memory_gib": 8, **limits}}


# -- fits run in the workers --------------------------------------------------
def off(config, data, seeds, stage, **options):
    """Every method but the reference a little wrong."""
    out = timed_fit(config, data, seeds, stage, **options)
    if config.method != "lu":
        out["spatial"] += 1e-3
    return out


def far_off(config, data, seeds, stage, **options):
    out = timed_fit(config, data, seeds, stage, **options)
    if config.method == "cheb":
        out["spatial"] += 1.0
    return out


def gm_error_fails(config, data, seeds, stage):
    stage("standard errors")
    if config.estimator == "GM_Error":
        raise MemoryError("no more")
    return fit(config, data, seeds, stage)


def hom_holds_memory(config, data, seeds, stage):
    if config.estimator == "GM_Error_Hom":
        return holds_memory(config, data, seeds, stage)
    return gm_error_fails(config, data, seeds, stage)


def fails_from_10_000(config, data, seeds, stage):
    """Runs out of memory there with set ``a`` or none; no larger k is tried."""
    s = data.scenario
    if s.n >= 10_000 and s.beta_set in (None, "a"):
        assert s.k == 2, "should not be tried"
        raise MemoryError
    return fit(config, data, seeds, stage)


def lag_is_not_finite(config, data, seeds, stage):
    out = fit(config, data, seeds, stage)
    return {**out, "outcome": "not finite"} if config.estimator == "GM_Lag" else out


class DiesAsItStarts:
    """A fit whose first process works; then ``deaths`` die before they are ready."""

    def __init__(self, folder, deaths):
        self.folder, self.deaths = folder, deaths

    def __call__(self, *args, **options):
        return timed_fit(*args, **options)

    def __setstate__(self, state):  # read by each process as it starts
        self.__dict__ = state
        number = len(list(self.folder.iterdir()))
        (self.folder / str(number)).touch()
        if 1 <= number <= self.deaths:
            os._exit(3)


def crashes(*_):
    os._exit(7)


def dies_on_every_fit(*_):
    raise AssertionError("no fit should run")


# -- timing -------------------------------------------------------------------
@pytest.fixture(scope="module")
def timed(tmp_path_factory):
    path = tmp_path_factory.mktemp("timing") / "s"
    return run(timing(processes=2, fits=3), path, progress=quiet)


def test_every_process_is_new_and_fits_the_same_data(timed):
    table = load(timed)
    assert (table["outcome"] == "ok").all()
    assert table["first_in_process"].all()
    assert table["data_hash"].nunique() == 1
    # two processes per timed point and one fit of the reference
    processes = table.groupby("method")["r"].nunique().to_dict()
    assert processes == {"cheb": 2, "full": 2, "lu": 1}


def test_a_timed_fit_knows_its_true_coefficients(tmp_path):
    """The data reach the fit's process through the disk."""
    d = timing([{"estimator": "GM_Lag"}])
    d["data"][0]["beta"] = "a"
    d["beta"] = {"a": {"2": [1, 0.5, -0.25]}}
    table = load(run(d, tmp_path / "s", progress=quiet))
    assert set(map(tuple, table["beta_true"])) == {(1, 0.5, -0.25)}
    (var_xb,) = table["var_xb"].dropna().unique()
    assert 0.1 < var_xb < 1  # about 0.5^2 + 0.25^2


def test_samples_are_what_the_design_asks(timed):
    for _, row in load(timed).iterrows():
        n = 3 if row["role"] == "measured" else 0
        assert len(row["samples_s"]) == n
        assert row["cold_s"] == pytest.approx(row["cold_setup_s"] + row["cold_fit_s"])
        parts = np.add(row["setup_samples_s"], row["fit_samples_s"])
        np.testing.assert_allclose(row["samples_s"], parts)


def test_timed_fits_are_checked(timed):
    table = load(timed).set_index("method")
    assert set(table.loc[["cheb", "full"], "check"]) == {"ok"}
    assert pd.isna(table.loc["lu", "check"])


def test_timings_one_row_per_point(timed):
    table, fits = timings(load(timed)), load(timed)
    assert set(table["method"]) == {"cheb", "full"}
    for _, row in table.iterrows():
        medians = fits.loc[fits["id"] == row["id"], "median_s"]
        assert (row["processes"], row["failed"], row["fits"]) == (2, 0, 3)
        assert row["median_s"] == pytest.approx(medians.median())
        assert (row["least_s"], row["most_s"]) == (medians.min(), medians.max())
        assert row["low_s"] <= row["median_s"] <= row["high_s"]


def test_timings_of_records_without_sets(timed):
    table = load(timed)
    old = timings(table.drop(columns="beta_set"))
    assert old["median_s"].tolist() == timings(table)["median_s"].tolist()


def test_a_process_that_dies_as_it_starts_is_started_again(tmp_path, monkeypatch):
    """Killed for lack of memory, say: that is no failure of the fit."""
    monkeypatch.setattr(Worker, "any_ready", False)
    lu = [{"estimator": "ML_Lag", "method": "lu"}]
    for deaths in (2, 3):
        starts = tmp_path / str(deaths)
        starts.mkdir()
        fit = DiesAsItStarts(starts, deaths)
        if deaths == 2:
            path = run(timing(lu), tmp_path / "s", fit=fit, progress=quiet)
            assert list(load(path)["outcome"]) == ["ok"]
        else:
            with pytest.raises(StartError, match=r"did not start \(exit code 3\)$"):
                run(timing(lu, processes=2), path, fit=fit, progress=quiet)
        assert len(list(starts.iterdir())) == 4  # the one of the data, then three
    assert lines(path / "runs.jsonl")[-1]["status"] == "failed"
    assert len(load(path)) == 1


def test_more_processes_add_to_the_records(tmp_path):
    lu = [{"estimator": "ML_Lag", "method": "lu"}]
    path = run(timing(lu), tmp_path / "s", progress=quiet)
    first = (path / "fits.jsonl").read_text()
    run(timing(lu, processes=2), path, progress=quiet)
    assert (path / "fits.jsonl").read_text().startswith(first)
    assert sorted(load(path)["r"]) == [0, 1]


def test_a_wrong_exact_method_fails_the_run(tmp_path):
    with pytest.raises(CheckFailed, match="ML_Lag full"):
        run(timing(), tmp_path / "s", fit=off, progress=quiet)
    table = load(tmp_path / "s").set_index("method")
    assert table.loc["full", "check"] == "failed"
    assert table.loc["cheb", "check"] == "ok"  # approximate: 0.25 SE
    assert lines(tmp_path / "s" / "runs.jsonl")[-1]["status"] == "complete"


def test_a_far_approximation_is_flagged(tmp_path):
    seen = []
    cheb = [{"estimator": "ML_Lag", "method": "cheb"}]
    path = run(timing(cheb), tmp_path / "s", fit=far_off, progress=seen.append)
    assert load(path).set_index("method").loc["cheb", "check"] == "flagged"
    assert any(text.startswith("check flagged: ML_Lag cheb") for text in seen)


def not_finite(config, data, seeds, stage, **options):
    out = timed_fit(config, data, seeds, stage, **options)
    if config.method != "lu":
        out["outcome"], out["se_spatial"] = "not finite", float("nan")
    return out


def test_a_result_that_is_not_finite_fails_the_check(tmp_path):
    with pytest.raises(CheckFailed, match="or not finite: ML_Lag full"):
        run(timing(), tmp_path / "s", fit=not_finite, progress=quiet)
    table = load(tmp_path / "s").set_index("method")
    assert table.loc["cheb", "check"] == "flagged"


def test_lambda_without_a_standard_error_is_not_called_ok():
    row = {"mode": "timing", "outcome": "ok", "method": None, "dtype": "float32"}
    for beta, spatial, check in (
        ([0.1], None, None),
        ([0.3], None, "flagged"),
        ([0.1], 0.3, "flagged"),
        ([0.1], 0.1, "ok"),
    ):
        deltas = {"reference": "x", "delta_beta": beta, "delta_spatial": spatial}
        assert records._check(row, {}, deltas) == check


def test_an_estimate_near_zero_is_checked_in_its_standard_error():
    """A true coefficient can be 0; its estimate is then noise."""
    ref = {
        **record(1000, "ok", mode="timing"),
        **{"estimator": "ML_Lag", "method": "lu", "dtype": "float64", "r": 0},
        **{"beta": [1.0, 1e-5], "se_beta": [0.04, 0.04], "spatial": 0.5, "logll": -9.0},
    }
    refs = {(records.dataset_key(ref), "ML_Lag"): ref}
    deltas = {"reference": "x", "delta_beta": [0.0], "delta_spatial": 0.0}
    for beta, check in (
        ([1.0, 1e-5 + 1e-9], "ok"),  # 1e-4 of the estimate, 2.5e-8 of its error
        ([1.0, 1e-5 + 1e-7], "failed"),  # 2.5e-6 of its error
        ([1.0 + 2e-6, 1e-5], "failed"),  # a larger one: of itself
    ):
        row = {**ref, "method": "full", "beta": beta}
        assert records._check(row, refs, deltas) == check


def fails_in_new_processes(config, data, seeds, stage, **options):
    """``full`` always fails; the others never do."""
    if config.method == "full":
        raise ValueError("no")
    return timed_fit(config, data, seeds, stage, **options)


def test_failed_processes_are_in_the_table(tmp_path):
    path = tmp_path / "s"
    run(timing(processes=2), path, fit=fails_in_new_processes, progress=quiet)
    table = timings(load(path)).set_index("method")
    assert list(table.loc["full", ["processes", "failed"]]) == [0, 2]
    assert np.isnan(table.loc["full", "median_s"])
    assert list(table.loc["cheb", ["processes", "failed"]]) == [2, 0]
    assert "ML_Lag full" in summary(path)


def test_tables_do_not_pool_stores_machines_or_modes(tmp_path, timed):
    paths = [tmp_path / name / "same" for name in "ab"]
    for path in paths:
        run(design(reps=2), path, progress=quiet)
    table = load(*paths, timed)
    assert list(accuracy(table)["fits"]) == [2, 2]
    assert len(timings(table)) == 2
    assert reach(table).empty
    two = pd.concat([table, table.assign(machine="other")])
    assert len(timings(two)) == 4


@needs_spreg
def test_spreg_is_timed_without_its_weights(tmp_path):
    gm = [{"estimator": "GM_Lag", "library": ["spreg", "torchspreg"]}]
    path = run(timing(gm, spreg_fits=1), tmp_path / "s", progress=quiet)
    table = load(path).set_index("library")
    spreg, ours = table.loc["spreg"], table.loc["torchspreg"]
    assert spreg["setup_samples_s"] == pytest.approx([0], abs=1e-3)
    assert ours["setup_samples_s"][0] > 0
    # built once, before the clock of the samples, and timed on its own
    assert spreg["weights_s"] > 1e-3
    assert spreg["samples_s"] == pytest.approx(spreg["fit_samples_s"], abs=1e-3)
    assert spreg["cold_setup_s"] == pytest.approx(0, abs=1e-3)
    assert pd.isna(ours["weights_s"])  # in its samples
    samples = table["samples_s"].map(len).to_dict()
    assert samples == {"spreg": 1, "torchspreg": 2}
    assert table.loc["torchspreg", "check"] == "ok"


def test_the_interval_is_between_processes():
    assert np.isnan(_two_stage([[1.0, 2.0]])).all()
    assert _two_stage([[2.0] * 4] * 5) == (2.0, 2.0)
    # processes that differ, each with equal fits: only the processes matter
    low, high = _two_stage([[float(i)] * 6 for i in range(1, 6)])
    assert (low, high) == (1.0, 5.0)


# -- reach --------------------------------------------------------------------
GMM = [{"estimator": ["GM_Lag", "GM_Error"]}]


def test_reach_goes_up_in_n():
    units = engine.make_units(load_design(reaching(GMM)))
    sizes = [u.points[0].scenario.n for u in units]
    assert sizes == sorted(sizes)
    assert {len(u.points) for u in units} == {1}
    done = {(units[0].points[0].id, 0)}
    assert engine.make_units(load_design(reaching(GMM)), done) == units[1:]


@needs_memory
def test_a_failure_ends_only_its_configuration(tmp_path):
    d = reaching(GMM, n=(1000, 10_000))
    path = run(d, tmp_path / "s", fit=gm_error_fails, progress=quiet)
    table = load(path).set_index(["estimator", "n"])
    assert table.loc[("GM_Lag", 10_000), "outcome"] == "ok"
    assert table.loc[("GM_Error", 1000), "outcome"] == "out of memory"
    last = table.loc[("GM_Error", 10_000)]
    assert last["outcome"] == "not tried"
    assert last["message"] == "out of memory at n = 1,000"
    assert table["first_in_process"].dropna().all()
    by = reach(load(path)).set_index("label")
    good, bad = by.loc["GM_Lag cpu float64"], by.loc["GM_Error cpu float64"]
    assert good["largest_n"] == 10_000
    assert pd.isna(good["failed_n"])
    assert pd.isna(bad["largest_n"])
    assert (bad["failed_n"], bad["stage"]) == (1000, "standard errors")
    # resuming tries nothing again; retrying does
    before = (path / "fits.jsonl").read_text()
    run(d, path, fit=dies_on_every_fit, progress=quiet)
    assert (path / "fits.jsonl").read_text() == before
    run(d, path, progress=quiet, retry_failed=True)
    assert set(load(path)["outcome"]) == {"ok"}


@needs_memory
def test_a_failure_recorded_before_still_ends_it(tmp_path):
    """A larger n added later is not tried after a recorded failure."""
    d = reaching(GMM[:1], n=(1000,))
    path = run(d, tmp_path / "s", fit=gm_error_fails, progress=quiet)
    run(reaching(GMM, n=(1000, 10_000)), path, fit=gm_error_fails, progress=quiet)
    table = load(path).set_index(["estimator", "n"])
    assert table.loc[("GM_Error", 10_000), "outcome"] == "not tried"


def test_reach_goes_up_in_k_first():
    d = load_design(reaching(GMM, data={"k": [8, 2], "w": ["rook", "knn"]}))
    units = engine.make_units(d)
    order = [(u.points[0].scenario.k, u.points[0].scenario.n) for u in units]
    assert order == sorted(order)
    assert [u.order for u in units] == list(range(len(units)))
    # one dataset on the disk at a time
    datasets = [s for s, _ in groupby(u.points[0].scenario for u in units)]
    assert len(datasets) == len(set(datasets))
    assert [u.points[0].id for u in units] == [p.id for p in d.in_order]


@needs_memory
def test_a_failure_ends_larger_k_too(tmp_path):
    """From its n up, without simulating or fitting anything."""
    d = reaching([{"estimator": "GM_Error"}], data={"k": [2, 8]})
    path = run(d, tmp_path / "s", fit=fails_from_10_000, progress=quiet)
    table = load(path).set_index(["k", "n"])
    assert table["outcome"].to_dict() == {
        (2, 1000): "ok",
        (2, 10_000): "out of memory",
        (2, 100_000): "not tried",
        (8, 1000): "ok",
        (8, 10_000): "not tried",
        (8, 100_000): "not tried",
    }
    assert table.loc[(2, 100_000), "message"] == "out of memory at n = 10,000"
    for n in (10_000, 100_000):
        row = table.loc[(8, n)]
        assert row["message"] == "out of memory at n = 10,000, k = 2"
        assert row["stopped_by"] == table.loc[(2, 10_000), "id"]
        assert pd.isna(row["data_hash"])
    assert table["run_order"].is_monotonic_increasing
    by = reach(load(path)).set_index("k")
    assert dict(by["largest_n"]) == {2: 1000, 8: 1000}
    assert dict(by["failed_n"]) == {2: 10_000, 8: 10_000}
    assert dict(by["outcome"]) == {2: "out of memory", 8: "not tried"}
    assert "out of memory at n = 10,000, k = 2" in summary(path)
    # a resumed run tries nothing again, nor does a design with a larger k
    before = (path / "fits.jsonl").read_text()
    run(d, path, fit=dies_on_every_fit, progress=quiet)
    assert (path / "fits.jsonl").read_text() == before
    d["data"][0]["k"] = [2, 8, 32]
    run(d, path, fit=dies_on_every_fit, progress=quiet, n=10_000)
    new = lines(path / "fits.jsonl")[6:]
    assert [(x["k"], x["outcome"]) for x in new] == [(32, "not tried")]


@needs_memory
def test_sets_of_coefficients_end_on_their_own(tmp_path):
    data = {"k": [2, 8], "beta": ["a", "b"]}
    d = reaching([{"estimator": "GM_Lag"}], n=(10_000,), data=data)
    d["beta"] = {name: {"2": [1] * 3, "8": [1] * 9} for name in "ab"}
    path = run(d, tmp_path / "s", fit=fails_from_10_000, progress=quiet)
    found = load(path).set_index(["beta_set", "k"])["outcome"].to_dict()
    assert found == {
        ("a", 2): "out of memory",
        ("b", 2): "ok",
        ("a", 8): "not tried",
        ("b", 8): "ok",
    }
    by = reach(load(path)).set_index(["beta_set", "k"])
    assert by["largest_n"].dropna().to_dict() == {("b", 2): 10_000, ("b", 8): 10_000}
    assert by["outcome"].dropna().to_dict() == {
        ("a", 2): "out of memory",
        ("a", 8): "not tried",
    }
    header, *rest = summary(path).splitlines()[2:]
    assert header.split()[1] == "beta_set"
    assert [row.split()[3] for row in rest] == ["a", "a", "b", "b"]


@needs_memory
@pytest.mark.parametrize(
    ("fails", "outcome"), [(crashes, "crashed"), (holds_memory, "memory cap")]
)
def test_every_failure_ends_larger_n_and_k(tmp_path, fails, outcome):
    gm = [{"estimator": "GM_Lag"}]
    d = reaching(gm, n=(1000, 10_000), data={"k": [2, 8]}, memory_gib=1)
    path = run(d, tmp_path / "s", fit=fails, progress=quiet)
    found = [(x["k"], x["n"], x["outcome"]) for x in lines(path / "fits.jsonl")]
    assert found[0] == (2, 1000, outcome)
    assert [o for *_, o in found[1:]] == ["not tried"] * 3


def ended(design, *failures):
    """``{(k, n, traces): (k, n) of the failure that ends it}`` of a design."""
    points = {
        (p.scenario.k, p.scenario.n, p.config.vm_traces): p for p in design.points
    }
    failed = {}
    for key in failures:
        engine._add_failure(failed, points[key], "error")
    found = {key: engine._ended_by(p, failed) for key, p in points.items()}
    return {key: (f.k, f.n) for key, f in found.items() if f}


def test_what_a_failure_ends():
    """auto is dense at n = 1,000, where the two are one fit, and then stochastic."""
    cheb = {"estimator": "ML_Lag", "method": "cheb", "vm_traces": ["auto", "dense"]}
    d = load_design(reaching([cheb], n=(1000, 10_000), data={"k": [2, 8, 32]}))
    both, dense, auto = (1000, "dense"), (10_000, "dense"), (10_000, "stochastic")
    assert ended(d) == {}
    # a fit of both ends everything after it
    after = {(k, *c) for k in (2, 8, 32) for c in (both, dense, auto)} - {(2, *both)}
    assert ended(d, (2, *both)) == dict.fromkeys(after, (2, 1000))
    # one of them, where they differ: the other goes on, and so does their common fit
    assert ended(d, (2, *dense)) == {
        (8, *dense): (2, 10_000),
        (32, *dense): (2, 10_000),
    }
    # a smaller n at a larger k: the first failure is named, and the nearest
    found = ended(d, (2, *auto), (8, *both))
    assert found == {
        (8, *dense): (8, 1000),
        (8, *auto): (8, 1000),
        (32, *both): (8, 1000),
        (32, *dense): (8, 1000),
        (32, *auto): (8, 1000),
    }
    # a failure at a larger k says nothing about a smaller one
    assert ended(d, (32, *both)) == {(32, *dense): (32, 1000), (32, *auto): (32, 1000)}


@needs_memory
def test_what_cannot_run_is_not_called_not_tried(tmp_path):
    lu = [{"estimator": "ML_Lag", "method": "lu"}]
    d = reaching(lu, n=(1000, 10_000), data={"k": [2, 8]}, lu=1000)
    path = run(d, tmp_path / "s", fit=raises, progress=quiet)
    found = load(path).set_index(["k", "n"])["outcome"].to_dict()
    assert found == {
        (2, 1000): "error",
        (2, 10_000): "cannot run",
        (8, 1000): "not tried",
        (8, 10_000): "cannot run",
    }


@needs_memory
def test_the_cap_is_not_a_failure_of_the_hardware(tmp_path):
    configs = [{"estimator": ["GM_Error", "GM_Error_Hom"]}]
    d = reaching(configs, n=(1000,), memory_gib=1)
    path = run(d, tmp_path / "s", fit=hom_holds_memory, progress=quiet)
    by = reach(load(path)).set_index("label")
    assert by.loc["GM_Error cpu float64", "outcome"] == "out of memory"
    row = by.loc["GM_Error_Hom cpu float64"]
    assert (row["outcome"], row["cap_gib"]) == ("memory cap", 1.0)
    assert row["failed_gib"] > 1.0
    assert row["ram_gib"] == engine.system()["memory_gib"]


@needs_memory
def test_machines_and_caps_have_their_own_rows(tmp_path):
    a = run(reaching(GMM, n=(1000,)), tmp_path / "a", progress=quiet)
    b = tmp_path / "b"
    b.mkdir()
    for name in ("runs.jsonl", "fits.jsonl"):
        rows = [{**row, "machine": "other"} for row in lines(a / name)]
        (b / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    run(reaching(GMM, n=(1000,), memory_gib=9), a, progress=quiet)
    table = reach(load(a, b))
    assert len(table) == 6
    assert not table.duplicated(["machine", "cap_gib", "label"]).any()


@needs_memory
def test_data_over_the_cap_cannot_run(tmp_path):
    d = reaching(GMM[:1], n=(10**8,), memory_gib=1)
    path = run(d, tmp_path / "s", fit=dies_on_every_fit, progress=quiet)
    assert set(load(path)["outcome"]) == {"cannot run"}
    row = reach(load(path)).iloc[0]
    assert (row["failed_n"], row["outcome"]) == (10**8, "cannot run")


@needs_memory
@pytest.mark.parametrize("mode", ["timing", "reach"])
def test_data_that_do_not_fit_on_the_disk(tmp_path, monkeypatch, mode):
    d = timing() if mode == "timing" else reaching(GMM, n=(1000,))
    fits = len(load_design(d).points)
    with monkeypatch.context() as full:
        full.setattr(engine, "DISK", 0.0)
        for _ in range(3):
            path = run(d, tmp_path / "s", progress=quiet)
    assert len(lines(path / "fits.jsonl")) == fits  # once, however often it runs
    table = load(path)
    assert set(table["outcome"]) == {"cannot run"}
    assert table["message"].str.contains("of disk").all()
    text = status(load_design(d), path)
    assert f"0 of {fits} runs recorded" in text
    assert f"{fits} cannot run" in text
    # once there is room, the same command tries them
    run(d, path, progress=quiet)
    assert set(load(path)["outcome"]) == {"ok"}
    assert f"{fits} of {fits} runs recorded" in status(load_design(d), path)


def test_one_dataset_is_on_the_disk_at_a_time(tmp_path, monkeypatch):
    def written(job, *_):
        job.path.mkdir()
        return {"outcome": "ok"}

    there = []
    monkeypatch.setattr(engine, "run_alone", written)
    monkeypatch.setattr(engine, "TemporaryDirectory", lambda **_: nullcontext(tmp_path))
    monkeypatch.setattr(
        engine._Runner, "run", lambda *_: there.append(len(list(tmp_path.iterdir())))
    )
    d = reaching(GMM, n=(1000, 10_000), data={"k": [2, 8]})
    units = engine.make_units(load_design(d))
    caps = {"memory_gib": 8, "fit_seconds": None}
    engine._ReachRunner(quiet, quiet, caps, None, (None, None), {}).run(units)
    assert there == [1] * len(units)
    assert not list(tmp_path.iterdir())


@needs_memory
def test_data_that_cannot_be_written_are_no_failure(tmp_path, monkeypatch):
    """A full disk, say: the configuration itself may still fit."""
    file = tmp_path / "file"
    file.touch()
    monkeypatch.setattr(engine, "TemporaryDirectory", lambda **_: nullcontext(file))
    path = run(reaching(GMM, n=(1000,)), tmp_path / "s", progress=quiet)
    table = load(path)
    assert set(table["outcome"]) == {"cannot run"}
    assert table["message"].str.startswith("the data could not be written").all()


def test_nothing_is_left_of_data_that_failed(tmp_path, monkeypatch):
    def stopped(job, *_):
        (job.path.with_name(job.path.name + ".part")).mkdir()
        return {"outcome": "time cap", "message": "m"}

    monkeypatch.setattr(engine, "run_alone", stopped)
    monkeypatch.setattr(engine, "TemporaryDirectory", lambda **_: nullcontext(tmp_path))
    got, left = [], []

    def record(_p, _unit, out):
        got.append(out["outcome"])
        left.extend(tmp_path.iterdir())

    units = engine.make_units(load_design(reaching(GMM, n=(1000,))))
    caps = {"memory_gib": 8, "fit_seconds": None}
    engine._ReachRunner(record, quiet, caps, None, (None, None), {}).run(units)
    assert got == ["time cap"] * 2
    assert left == []


# -- reach above the machine's memory -----------------------------------------
@pytest.mark.parametrize(
    ("cap", "seconds", "data"),
    [
        (8, 60, (14.4, None)),  # on fits only: the data may take the machine's
        (14.4, 60, (14.4, None)),
        (200, 60, (200, 60)),
        (200, None, (200, None)),
        (None, 60, (None, 60)),
    ],
)
def test_the_caps_on_simulating_data(cap, seconds, data):
    assert engine._data_caps(cap, seconds, 14.4) == data
    assert engine._data_caps(cap, seconds, None) == (None, seconds)  # unknown memory


@needs_memory
def test_reach_without_a_memory_cap(tmp_path):
    d = reaching(GMM[:1], n=(1000,), memory_gib="none", fit_seconds=600)
    path = run(d, tmp_path / "s", progress=quiet)
    rows = lines(path / "fits.jsonl")
    assert {row["outcome"] for row in rows} == {"ok"}
    assert all("memory_gib" not in row and row["fit_seconds"] == 600 for row in rows)
    assert all(row["peak_gib"] > 0 and row["disk_free_gib"] > 0 for row in rows)
    start = lines(path / "runs.jsonl")[0]
    none = {"memory_gib": None, "fit_seconds": 600}
    assert start["caps"] == start["data_caps"] == none
    table = reach(load(path))
    assert table["cap_gib"].isna().all()
    header, *rest = summary(path).splitlines()[2:]
    at = header.split().index("cap_gib") + 2  # a label has three words
    assert {row.split()[at] for row in rest} == {"none"}


@needs_memory
def test_a_cap_above_the_machines_memory_is_also_on_the_data(tmp_path):
    ram = engine.system()["memory_gib"]
    d = reaching(GMM[:1], n=(1000,), memory_gib=2 * ram, fit_seconds=600)
    path = run(d, tmp_path / "s", progress=quiet)
    run(d, path, progress=quiet, memory_gib=ram / 2)
    above, _, below, _ = lines(path / "runs.jsonl")
    assert above["data_caps"] == {"memory_gib": 2 * ram, "fit_seconds": 600}
    assert below["data_caps"] == {"memory_gib": 0.9 * ram, "fit_seconds": None}
    assert set(load(path)["outcome"]) == {"ok"}


@needs_memory
def test_simulating_can_run_out_of_time(tmp_path, monkeypatch):
    """Only where it may go on in swap."""
    monkeypatch.setattr(engine, "POLL", 0.001)
    limits = {"memory_gib": "none", "fit_seconds": 0.005}
    data = {"k": [2, 8], "w": "knn"}
    d = reaching([{"estimator": "GM_Lag"}], n=(10_000,), data=data, **limits)
    path = run(d, tmp_path / "s", progress=quiet)
    first, second = lines(path / "fits.jsonl")
    assert (first["outcome"], first["stage"]) == ("time cap", "simulating data")
    assert first["message"] == "over 0.005 s"
    assert second["message"] == "time cap at n = 10,000, k = 2"
    # below the machine's memory the limit is on the fit alone
    run(d, path, fit=sleeps, progress=quiet, memory_gib=1)
    (first, _) = lines(path / "fits.jsonl")[2:]
    assert (first["outcome"], first["stage"]) == ("time cap", "fitting")


def test_the_caps_on_the_data_reach_both_processes(monkeypatch):
    """The one that simulates them, and the fit's own while it loads them."""
    seen = []
    make = Scripted([[DATA, ("started", 0), OK, ("idle", None)]])

    def worker(fit):
        w = make(fit)
        w.check = lambda *caps: seen.append(caps)
        return w

    def simulated(_job, _fit, memory_gib, _on_data, seconds):
        seen.append((memory_gib, seconds))
        return {"outcome": "ok"}

    monkeypatch.setattr(engine, "Worker", worker)
    monkeypatch.setattr(engine, "run_alone", simulated)
    units = engine.make_units(load_design(reaching(GMM, n=(1000,))))[:1]
    caps = {"memory_gib": None, "fit_seconds": 5}
    engine._ReachRunner(quiet, quiet, caps, None, (3, 4), {}).run(units)
    assert seen[0] == (3, 4)
    assert set(seen[1:]) == {(None, 5, 4)}


@needs_memory
def test_a_fit_stopped_before_it_has_its_data_names_them(tmp_path):
    """Another process had simulated them."""
    d = reaching([{"estimator": "GM_Lag"}], n=(1000,), memory_gib=0.05)
    path = run(d, tmp_path / "s", progress=quiet)
    run(d, path, progress=quiet, memory_gib=8)
    stopped, good = lines(path / "fits.jsonl")
    assert (stopped["outcome"], stopped["stage"]) == ("memory cap", "loading data")
    assert good["outcome"] == "ok"
    for name in ("data_hash", "var_xb", "n_cells", "side"):
        assert stopped[name] == good[name]
    assert "torch_threads" not in stopped  # it had not said


def test_the_peak_of_a_reach_fit_counts_swap():
    """Linux: what a process reads of its own peak leaves it out."""
    got = []
    caps = {"memory_gib": 8, "fit_seconds": None}
    make = (lambda *a: got.append(a[2]["peak_gib"])), quiet, caps, None, (None, None)
    runner = engine._ReachRunner(*make, {})
    unit = engine.make_units(load_design(reaching(GMM, n=(1000,))))[0]
    for polled, own in ((3.0, 2.0), (1.0, 2.0), (None, 2.0)):
        runner.worker = SimpleNamespace(peak_gib=polled)
        runner._note(unit.points[0], unit, {"outcome": "ok", "peak_gib": own})
    assert got == [3.0, 2.0, 2.0]


def test_reach_needs_to_read_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "can_measure_memory", lambda: False)
    for limits in ({"memory_gib": 8}, {"memory_gib": "none", "fit_seconds": 60}):
        with pytest.raises(DesignError, match="macOS and Linux only"):
            run(reaching(GMM, **limits), tmp_path / "s")
    assert not (tmp_path / "s").exists()


def record(n, outcome, **more):
    """A row of a load() table in reach mode."""
    row = {
        **{"mode": "reach", "machine": "m", "store": "s", "series": ["A"], "seed": 0},
        **{"model": "lag", "k": 2, "rho": 0.5, "w": "rook", "mask": "full", "x": "iid"},
        **{"memory_gib": 8.0, "fit_seconds": np.nan, "stage": None, "message": None},
    }
    return {**row, "n": n, "outcome": outcome, **more}


@pytest.mark.parametrize(
    ("outcomes", "largest", "failed"),
    [
        (["ok", "memory cap", "not tried"], 1000, (10_000, "memory cap")),
        # a rule at a small n, or an estimate that is not finite, hides nothing
        (["cannot run", "out of memory", "not tried"], None, (10_000, "out of memory")),
        (["not finite", "error", "not tried"], 1000, (10_000, "error")),
        (["ok", "ok", "cannot run"], 10_000, (100_000, "cannot run")),
        (["cannot run", "ok", "ok"], 100_000, None),
        # nothing failed at this k, but something did at a smaller one
        (["not tried", "not tried", "not tried"], None, (1000, "not tried")),
        (["ok", "not tried", "not tried"], 1000, (10_000, "not tried")),
        (["cannot run", "not tried", "not tried"], None, (10_000, "not tried")),
        (["ok", "not tried", "cannot run"], 1000, (10_000, "not tried")),
    ],
)
def test_the_first_failure_that_counts(outcomes, largest, failed):
    sizes = (1000, 10_000, 100_000)
    rows = [record(n, o) for n, o in zip(sizes, outcomes, strict=True)]
    (row,) = reach(pd.DataFrame(rows)).to_dict("records")
    assert (None if pd.isna(row["largest_n"]) else row["largest_n"]) == largest
    if failed is None:
        assert pd.isna(row["failed_n"])
    else:
        assert (row["failed_n"], row["outcome"]) == failed


@needs_memory
def test_a_largest_fit_that_is_not_finite_is_marked(tmp_path):
    gm = [{"estimator": ["GM_Lag", "GM_Error"]}]
    path = run(
        reaching(gm, n=(1000,)), tmp_path / "s", fit=lag_is_not_finite, progress=quiet
    )
    by = reach(load(path)).set_index("label")
    assert by["largest_n"].tolist() == [1000, 1000]
    assert by["finite"].to_dict() == {
        "GM_Lag cpu float64": False,
        "GM_Error cpu float64": True,
    }
    lag = next(x for x in summary(path).splitlines() if x.startswith("GM_Lag"))
    assert "False" in lag


def test_time_caps_and_seeds_have_their_own_rows():
    rows = [record(1000, "time cap", fit_seconds=1.0), record(1000, "out of memory")]
    rows.append(record(1000, "ok", seed=1))
    table = reach(pd.DataFrame(rows))
    assert list(table["outcome"].fillna("")) == ["time cap", "out of memory", ""]


def series_of(vm_traces, n=(1000, 10_000)):
    cheb = {"estimator": "ML_Lag", "method": "cheb", "vm_traces": vm_traces}
    return reaching([cheb], n=n)


def test_a_configuration_keeps_its_name_over_n():
    """auto is dense at n = 1,000 and stochastic at 10,000."""
    for traces in ("auto", "dense", "stochastic"):
        d = load_design(series_of(traces))
        (name,) = {name for p in d.points for name in p.series}
        assert ("vm_traces" in name) == (traces != "auto")
    d = load_design(series_of(["auto", "dense", "stochastic"]))
    assert [len(p.series) for p in d.points] == [2, 1, 2, 1]


def dense_fails(config, data, seeds, stage):
    if config.vm_traces == "dense":
        raise ValueError("no")
    return fit(config, data, seeds, stage)


@needs_memory
def test_traces_that_change_with_n_do_not_mix_series(tmp_path):
    d = series_of(["dense", "stochastic"])
    path = run(d, tmp_path / "s", fit=dense_fails, progress=quiet)
    by = load(path).set_index(["vm_traces", "n"])["outcome"]
    assert by["dense", 1000] == "error"
    assert by["dense", 10_000] == "not tried"
    assert by["stochastic", 1000] == by["stochastic", 10_000] == "ok"
    table = reach(load(path)).set_index("label")
    assert len(table) == 2
    (good,) = [i for i in table.index if "stochastic" in i]
    assert table.loc[good, "largest_n"] == 10_000


@needs_memory
def test_a_retried_failure_frees_the_larger_n(tmp_path):
    d = reaching(GMM[:1], n=(1000, 10_000))
    path = run(d, tmp_path / "s", fit=raises, progress=quiet)
    assert set(load(path)["outcome"]) == {"error", "not tried"}
    run(d, path, progress=quiet, n=1000, retry_failed=True)
    run(d, path, progress=quiet)
    assert set(load(path)["outcome"]) == {"ok"}


@needs_memory
def test_a_retried_failure_frees_the_larger_k(tmp_path):
    def d(*k):
        return reaching(GMM[:1], n=(1000,), data={"k": list(k)})

    path = run(d(2, 8), tmp_path / "s", fit=raises, progress=quiet)
    assert set(load(path)["outcome"]) == {"error", "not tried"}
    run(d(2), path, progress=quiet, retry_failed=True)
    run(d(2, 8), path, progress=quiet)
    table = load(path)
    assert set(table["outcome"]) == {"ok"}
    assert table["stopped_by"].isna().all()


def test_when_a_recorded_reason_is_outdated():
    now = {"outcome": "not tried", "message": "error at n = 1,000", "stopped_by": "a"}
    assert not engine._outdated(("error at n = 1,000", "a"), now)
    assert not engine._outdated(("error at n = 1,000", None), now)  # of v0.3.0
    assert engine._outdated(("time cap at n = 1,000", "a"), now)  # fails otherwise now
    assert engine._outdated(("error at n = 1,000", "b"), now)
    assert engine._outdated(("error at n = 1,000", "a"), None)  # a fit now


@needs_memory
def test_not_tried_names_a_failure_that_still_is_one(tmp_path):
    def d(*k):
        gm = [{"estimator": "GM_Lag"}]
        return reaching(gm, n=(1000, 10_000), data={"k": list(k)})

    path = run(d(2, 8), tmp_path / "s", fit=raises, progress=quiet)
    table = load(path).set_index(["k", "n"])
    assert set(table["message"][1:]) == {
        "error at n = 1,000",
        "error at n = 1,000, k = 2",
    }
    # only k = 2 again: that fit is good now, and a later one fails
    run(d(2), path, fit=fails_from_10_000, progress=quiet, retry_failed=True)
    run(d(2, 8), path, fit=fails_from_10_000, progress=quiet)
    table = load(path).set_index(["k", "n"])
    row = table.loc[(8, 10_000)]
    assert (row["outcome"], row["message"]) == (
        "not tried",
        "out of memory at n = 10,000, k = 2",
    )
    assert row["stopped_by"] == table.loc[(2, 10_000), "id"]
    assert table.loc[(8, 1000), "outcome"] == "ok"
    before = (path / "fits.jsonl").read_text()
    run(d(2, 8), path, fit=dies_on_every_fit, progress=quiet)
    assert (path / "fits.jsonl").read_text() == before


# -- auto ---------------------------------------------------------------------
def measured(peaks, outcome="ok"):
    return lambda _p, n, _cap: {"outcome": outcome, **peaks[n]}


def test_auto_leaves_out_what_cannot_fit(monkeypatch):
    d = design(GMM[:1], reps=1)
    d["data"][0]["n"] = [10_000, 10**6, 10**7]
    points = load_design(d).points
    # 0.9 GiB for 90,000 more cells: 1 + 9 GiB at 10^6, about 100 at 10^7
    grows = {10**4: {"peak_gib": 0.1}, 10**5: {"peak_gib": 1.0}}
    monkeypatch.setattr(engine, "_probe", measured(grows))
    # the line can be too high: 100 GiB is left out at 4 times the cap, not below
    assert engine.too_large(points, 26.0, None, quiet) == {}
    out = engine.too_large(points, 24.0, None, quiet)
    assert out == {
        p.id: "predicted to need about 100.0 GiB; cap 24.0 GiB"
        for p in points
        if p.scenario.n == 10**7
    }
    assert engine.too_large(points, None, None, quiet) == {}
    monkeypatch.setattr(engine, "_probe", measured(grows, "error"))
    assert engine.too_large(points, 0.1, None, quiet) == {}  # unknown: try it
    gpu = {n: {"peak_gib": 0.1, "cuda_peak_gib": n / 10**5} for n in grows}
    monkeypatch.setattr(engine, "_probe", measured(gpu))
    out = engine.too_large(points, 50.0, 2.0, quiet)
    assert len(out) == 4
    assert all("GiB on the GPU; cap 2.0 GiB" in text for text in out.values())


def test_auto_measures_once_for_all_sets(monkeypatch):
    calls = []
    monkeypatch.setattr(
        engine, "_probe", lambda _p, n, _cap: calls.append(n) or {"outcome": "error"}
    )
    d = design(GMM[:1])
    d["data"][0] |= {"n": 10**6, "beta": ["a", "b"]}
    d["beta"] = {"a": {"2": [1, 2, 3]}, "b": {"2": [1, 2, 4]}}
    points = load_design(d).points
    assert len(points) == 4
    engine.too_large(points, 8.0, None, quiet)
    assert sorted(calls) == [10**4, 10**4, 10**5, 10**5]  # GM_Lag and GM_Error


@needs_memory
def test_auto_records_the_reason(tmp_path, monkeypatch):
    grows = {10**4: {"peak_gib": 1.0}, 10**5: {"peak_gib": 10.0}}
    monkeypatch.setattr(engine, "_probe", measured(grows))
    d = design(reps=2)
    d["data"][0]["n"] = [1000, 10**7]
    path = run(d, tmp_path / "s", progress=quiet, auto=True)
    table = load(path).set_index("n")
    assert set(table.loc[1000, "outcome"]) == {"ok"}
    assert table.loc[10**7, "outcome"] == "cannot run"
    assert table.loc[10**7, "message"].startswith("predicted to need about 1000.0")
    assert lines(path / "runs.jsonl")[0]["auto"]
    # a resumed run measures again, never quite the same: no new reason
    grows[10**5]["peak_gib"] = 10.1
    run(d, path, progress=quiet, auto=True)
    assert len(lines(path / "fits.jsonl")) == len(table)


@needs_memory
def test_auto_replaces_a_reason_that_no_longer_holds(tmp_path, monkeypatch):
    grows = {10**4: {"peak_gib": 1.0}, 10**5: {"peak_gib": 10.0}}
    monkeypatch.setattr(engine, "_probe", measured(grows))
    d = design([{"estimator": "ML_Lag", "method": "lu"}], reps=1)
    d |= {"limits": {"memory_gib": 8}}  # far below what is predicted, on any machine
    d["data"][0]["n"] = 10**7
    path = run(d, tmp_path / "s", progress=quiet)
    for peak in (10.0, 10.1):
        grows[10**5]["peak_gib"] = peak
        run(d, path, progress=quiet, auto=True, lu=10**7)
    said = [row["message"].split()[0] for row in lines(path / "fits.jsonl")]
    assert said == ["over", "predicted"]


@needs_memory
def test_a_probe_measures_one_fit():
    p = load_design(timing()).points[0]
    out = engine._probe(p, 1000, None)
    assert out["outcome"] == "ok"
    assert out["peak_gib"] > 0.05


def test_reach_has_no_auto(tmp_path):
    with pytest.raises(DesignError, match="leave out auto"):
        run(reaching(GMM), tmp_path / "s", auto=True)
    assert not (tmp_path / "s").exists()


# -- status and summary -------------------------------------------------------
def test_status_counts_what_is_recorded(tmp_path):
    d, path = design(reps=3), tmp_path / "s"
    assert status(load_design(d), path).startswith("nothing recorded")
    assert not path.exists()
    run(d, path, progress=quiet, replications=2)
    text = status(load_design(d), path)
    assert text.startswith("test: complete; 2 of 3 runs recorded")
    assert "2 ok" in text
    assert "2/3" in text
    store = Store(path)
    assert "test: running;" in status(load_design(d), path)
    store.close()
    ends = (path / "runs.jsonl").read_text().splitlines(keepends=True)
    (path / "runs.jsonl").write_text(ends[0])
    assert "stopped without an end" in status(load_design(d), path)


def test_status_counts_points_that_cannot_run(tmp_path, monkeypatch):
    absent = {"cpu": None, "cuda": "no CUDA device here", "mps": None}
    monkeypatch.setattr(engine, "available_devices", lambda: absent)
    d = design([{"estimator": "GM_Lag", "device": ["cpu", "cuda"]}], reps=2)
    path = run(d, tmp_path / "s", progress=quiet)
    text = status(load_design(d), path)
    assert "4 of 4 runs recorded" in text
    assert "2 ok, 2 cannot run" in text


@needs_memory
def test_summary_of_each_mode(tmp_path, timed):
    a = run(design(reps=3), tmp_path / "a", progress=quiet)
    b = run(reaching(GMM, n=(1000,)), tmp_path / "b", progress=quiet)
    text = summary(a, b, timed)
    for mode in ("inference", "timing", "reach"):
        assert f"{mode} mode, {system.system()['machine']}" in text
    assert "finite" not in text
    row = next(x for x in text.splitlines() if x.startswith("GM_Lag") and " 3 " in x)
    fits = load(a)
    assert f"{(fits['spatial'] - 0.5).mean():.3g}" in row
    assert f"{fits['spatial'].std():.3g}" in row
    inside = fits["spatial_low"].le(0.5) & fits["spatial_high"].ge(0.5)
    assert f"{inside.mean():.3g}" in row


def test_summary_without_a_good_fit(tmp_path):
    for d, name in ((timing(), "a"), (design(reps=1), "b")):
        path = run(d, tmp_path / name, fit=raises, progress=quiet)
        assert "mode" in summary(path)


def raises(*_, **__):
    raise ValueError("no")


def written(tmp_path, mode="timing", config='estimator = "ML_Lag"\nmethod = "cheb"'):
    """A small design as a file."""
    file = tmp_path / "d.toml"
    file.write_text(
        f'name = "cli"\nmode = "{mode}"\n[[data]]\nn = 1000\nk = 2\nrho = 0.5\n'
        f"[[config]]\n{config}\n"
    )
    return str(file)


def test_timing_settings_on_the_command_line(tmp_path, capsys):
    """Plan, run and status count with them, and the run records them."""
    file, out = written(tmp_path), str(tmp_path / "s")
    sets = [x for s in ("processes=1", "fits=3", "warmup=0") for x in ("--set", s)]
    main(["plan", file, *sets])
    # one cold fit and three timed ones, and one fit of the reference
    assert "2 points to run, 5 fits" in capsys.readouterr().out
    main(["run", file, "--out", out, *sets])
    (start, _) = lines(tmp_path / "s" / "runs.jsonl")
    assert start["overrides"] == {"processes": 1, "fits": 3, "warmup": 0}
    timed = load(out).set_index("role").loc["measured"]
    assert (timed["fits"], timed["warmup"], len(timed["samples_s"])) == (3, 0, 3)
    capsys.readouterr()
    main(["status", file, "--out", out, *sets])
    assert "2 of 2 runs recorded" in capsys.readouterr().out
    main(["status", file, "--out", out])  # another design: 5 processes, 6 fits
    assert "1 of 6 runs recorded" in capsys.readouterr().out


@pytest.mark.parametrize("setting", ["fit=3", "out=x", "auto=true", "first=2"])
def test_only_settings_of_the_design_can_be_set(tmp_path, setting):
    """The arguments of ``run`` are not, on any command."""
    file, out = written(tmp_path), tmp_path / "s"
    name = setting.partition("=")[0]
    for command in (["plan"], ["run", "--out", str(out)], ["status"]):
        with pytest.raises(SystemExit, match=f"error: cannot override '{name}'"):
            main([*command, file, "--set", setting])
    assert not out.exists()


def test_commands(tmp_path, capsys):
    file = tmp_path / "d.toml"
    file.write_text(
        'name = "cli"\nmode = "inference"\n[per_n]\nreplications = 1\n'
        '[[data]]\nn = 1000\nk = 2\nrho = 0.5\n[[config]]\nestimator = "GM_Lag"\n'
    )
    out = str(tmp_path / "s")
    main(["run", str(file), "--out", out])
    capsys.readouterr()
    main(["status", str(file), "--out", out])
    assert "1 of 1 runs recorded" in capsys.readouterr().out
    main(["summary", out])
    assert "inference mode" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="error: no fits recorded"):
        main(["summary", str(tmp_path / "none")])
