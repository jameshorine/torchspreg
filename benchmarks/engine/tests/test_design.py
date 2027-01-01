"""Design files of the benchmark engine (#273): nothing here simulates or fits
more than the package checks at n = 1,000 need."""

import hashlib
import inspect
import json
import subprocess
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

import torchspreg
from torchspreg import logdet, solve

from .. import design as dz
from ..__main__ import main
from ..data import WEIGHTS, build_geometry
from ..design import DesignError, format_plan, load_design
from ..store import SOMETIMES

DESIGNS = Path(dz.__file__).parent / "designs"
DATA = {"n": [1000, 10_000], "k": 2, "rho": 0.7}
CHEB = {"estimator": "ML_Lag", "method": "cheb"}
MC = {"estimator": "ML_Lag", "method": "mc"}


def make(mode="inference", data=DATA, config=CHEB, limits=None, **per_n):
    if mode == "inference":
        per_n = {"replications": 100, **per_n}
    return {
        "name": "test",
        "mode": mode,
        "per_n": per_n,
        "limits": limits or ({"memory_gib": 8} if mode == "reach" else {}),
        "data": data if isinstance(data, list) else [data],
        "config": config if isinstance(config, list) else [config],
    }


def load(*args, **kwargs):
    return load_design(make(*args, **kwargs))


def reasons(design):
    return {
        (p.scenario.n, p.scenario.w, p.config.method, p.config.device): p.reason
        for p in design.points
        if p.role != "reference"
    }


# -- crosses ---------------------------------------------------------------
def test_lists_are_crossed_and_the_estimator_sets_the_model():
    d = load(
        data=DATA | {"k": [2, 8], "w": ["rook", "queen"], "rho": [0.3, 0.7]},
        config={"estimator": ["ML_Lag", "GM_Error"], "method": "mc"},
    )
    assert len(d.points) == 2 * 2 * 2 * 2 * 2
    assert {(p.config.estimator, p.scenario.model) for p in d.points} == {
        ("ML_Lag", "lag"),
        ("GM_Error", "error"),
    }
    assert d.n_fits == 32 * 100
    assert d.n_datasets == 32 * 100  # lag and error data are separate


def test_unused_settings_are_dropped_and_equal_points_merged():
    config = CHEB | {"method": ["lu", "cheb"], "order": [60, 120]}
    d = load(data=DATA | {"n": 1000}, config=config)
    assert Counter(p.config.method for p in d.points) == {"cheb": 2, "lu": 1}
    lu = next(p.config for p in d.points if p.config.method == "lu")
    assert lu.settings == {
        "estimator": "ML_Lag",
        "library": "torchspreg",
        "method": "lu",
        "vm_traces": "dense",
        "w_repr": "raster",
        "device": "cpu",
        "dtype": "float64",
    }
    # spreg uses neither device nor W form; two overlapping blocks are one
    spreg = {"estimator": "GM_Lag", "library": "spreg", "device": ["cpu", "mps"]}
    assert len(load(config=spreg).points) == 2
    assert len(load(data=[DATA, DATA]).points) == 2


def test_auto_settings():
    config = CHEB | {"method": "mc", "device": ["cpu", "mps"]}
    d = load(data=DATA | {"w": ["rook", "knn"]}, config=config)
    for p in d.points:
        c, big = p.config, p.scenario.n > dz.DENSE_TRACES_MAX_N
        assert c.dtype == {"cpu": "float64", "mps": "float32"}[c.device]
        assert c.w_repr == {"rook": "raster", "knn": "sparse"}[p.scenario.w]
        assert c.vm_traces == ("stochastic" if big else "dense")
        assert (c.trace_probes, c.trace_probe_batch) == (
            (32, 16) if big else (None, None)
        )
        assert (c.order, c.probes) == (100, 32)


# -- what cannot run -------------------------------------------------------
def test_points_that_cannot_run_are_kept_with_their_reason():
    d = load(
        data=DATA | {"w": ["rook", "knn"]},
        config=[
            CHEB | {"method": list(dz.METHODS), "device": ["cpu", "mps"]},
            CHEB | {"dtype": "float64", "device": ["cpu", "cuda", "mps"]},
            CHEB | {"method": "mc", "w_repr": "raster"},
        ],
    )
    why = reasons(d)
    assert "real spectrum" in why[1000, "knn", "cheb", "cpu"]
    assert "on the CPU" in why[1000, "rook", "lu", "mps"]
    assert why[1000, "rook", "cheb", "cuda"] is None
    assert Counter(p.reason for p in d.points)["MPS has no float64"] == 2
    assert Counter(p.reason for p in d.points)["kNN weights have no raster form"] == 2
    assert all(p.n_fits == 0 for p in d.points if p.reason)


@pytest.mark.parametrize("w", WEIGHTS)
def test_the_rules_are_the_packages(w):
    """``_never`` refuses a method on a W exactly when torchspreg does."""
    op = build_geometry(1000, w, "holes", 0).op
    for method in dz.METHODS:
        raw = dz.CONFIG_DEFAULTS | CHEB | {"method": method}
        try:
            torchspreg.SpatialLag(op, method=method)
            refused = False
        except ValueError:
            refused = True
        assert (dz._never(dz._resolve(raw, 1000, w), w) is not None) == refused


def test_the_defaults_are_the_packages():
    for method, cls in (("cheb", logdet.ChebLogDet), ("mc", logdet.TaylorLogDet)):
        params = inspect.signature(cls.__init__).parameters
        assert params["order"].default == dz.ORDER[method]
        assert params["probes"].default == dz.CONFIG_DEFAULTS["probes"]
    params = inspect.signature(solve.info_traces).parameters
    assert params["probes"].default == dz.CONFIG_DEFAULTS["trace_probes"]
    assert params["probe_batch"].default == dz.CONFIG_DEFAULTS["trace_probe_batch"]
    assert dz.DENSE_TRACES_MAX_N == solve._DENSE_TRACE_MAX_N
    assert all(hasattr(torchspreg, e) for e in dz.ESTIMATORS)


@pytest.mark.parametrize(
    ("mode", "largest"),
    [
        ("inference", {"lu": 10**6, "ord": 10**4, "full": 10**4, "cheb": 10**8}),
        ("timing", {"lu": 10**5, "ord": 10**4, "full": 10**4, "cheb": 10**8}),
        ("reach", dict.fromkeys(["lu", "ord", "full", "cheb"], 10**8)),
    ],
)
def test_size_limits(mode, largest):
    grid = {"n": list(dz.SIZES), "k": [2, 8, 32, 128], "rho": 0.7}
    d = load(mode, data=grid, config=CHEB | {"method": list(largest)})
    for method, n in largest.items():
        ran = [p for p in d.runnable if p.config.method == method]
        assert max(p.scenario.n for p in ran) == n
        skipped = [p for p in d.points if p.config.method == method and p.reason]
        assert len(skipped) == 4 * sum(size > n for size in dz.SIZES)
        assert all(f"over the {method} limit" in p.reason for p in skipped)


def test_limits_can_be_changed_and_spreg_ml_has_its_own():
    config = {"estimator": "ML_Lag", "library": ["torchspreg", "spreg"], "method": "lu"}
    grid = DATA | {"n": [10_000, 100_000, 10**6]}
    why = {
        (p.config.library, p.scenario.n): p.reason
        for p in load("timing", data=grid, config=config).points
    }
    assert why["spreg", 100_000] == "over the spreg_ml limit (n <= 10,000)"
    assert why["spreg", 10**6] == why["spreg", 100_000]
    assert why["torchspreg", 100_000] is None
    raised = load("timing", data=grid, config=config, limits={"spreg_ml": 100_000})
    assert not any(p.reason for p in raised.points if p.scenario.n <= 100_000)


ML_LAG = {"estimator": "ML_Lag", "library": "torchspreg", "method": "lu"}


@pytest.mark.parametrize(
    ("config", "w", "reason"),
    [
        *[
            ({"method": m, "device": d}, "rook", f"{m} computes")
            for m in dz.EXACT
            for d in ("cuda", "mps")
        ],
        ({"method": "cheb"}, "knn", "real spectrum"),
        ({"method": "mc", "w_repr": "raster"}, "knn", "no raster form"),
        ({"method": "mc", "device": "mps", "dtype": "float64"}, "rook", "MPS has"),
        ({"estimator": "GM_Lag", "device": "mps", "dtype": "float64"}, "rook", "MPS"),
        ({"library": "spreg", "method": "cheb"}, "rook", "spreg has no cheb"),
        ({"library": "spreg", "method": "mc"}, "rook", "spreg has no mc"),
        ({"library": "spreg", "estimator": "SpatialLag"}, "rook", "no SpatialLag"),
        ({"library": "spreg", "estimator": "SpatialError"}, "rook", "no SpatialError"),
        ({"method": "mc", "device": "cuda"}, "knn", None),
        ({"method": "cheb", "device": "mps"}, "queen", None),
        ({"estimator": "GM_Error_Hom", "device": "mps"}, "knn", None),
        ({"library": "spreg", "method": "full"}, "knn", None),
    ],
)
def test_each_rule(config, w, reason):
    raw = dz.CONFIG_DEFAULTS | ML_LAG | config
    got = dz._never(dz._resolve(raw, 1000, w), w)
    assert (got is None) if reason is None else (reason in got)


def test_the_models_of_the_estimators():
    lag = {"ML_Lag", "SpatialLag", "GM_Lag"}
    assert {e for e, model in dz.ESTIMATORS.items() if model == "lag"} == lag


@pytest.mark.parametrize("mode", ["inference", "timing"])
@pytest.mark.parametrize(
    ("config", "limit"),
    [
        ({"library": "spreg", "method": "lu"}, "spreg_ml"),
        ({"method": "cheb", "vm_traces": "dense"}, "dense_traces"),
    ],
)
def test_the_limits_of_dense_matrices(mode, config, limit):
    grid = DATA | {"n": [10_000, 100_000]}
    d = load(mode, data=grid, config=ML_LAG | config)
    why = {p.scenario.n: p.reason for p in d.points if p.role == "measured"}
    assert why == {10_000: None, 100_000: f"over the {limit} limit (n <= 10,000)"}


def test_k_must_be_well_below_n():
    """At k >= n a fit would be perfect, and meaningless."""
    d = load(data=DATA | {"k": [128, 449, 450, 1200]})
    small = {p.scenario.k: p.reason for p in d.points if p.scenario.n == 1000}
    assert small[128] is None
    assert small[449] is None
    assert "k is too large" in small[450]
    assert "k is too large" in small[1200]
    assert not any(p.reason for p in d.points if p.scenario.n == 10_000)


def test_datasets_are_counted_once():
    d = load("timing", config=[CHEB, CHEB | {"method": "mc"}])
    assert d.n_datasets == 2
    knn = load(data=DATA | {"w": ["rook", "knn"]})  # cheb skips kNN
    assert knn.n_datasets == 2 * 100


def test_dense_traces_are_limited():
    grid = DATA | {"n": [10_000, 100_000]}
    d = load(data=grid, config=CHEB | {"vm_traces": "dense"})
    assert [p.reason for p in d.points] == [
        None,
        "over the dense_traces limit (n <= 10,000)",
    ]


# -- replications and references -------------------------------------------
def test_ord_runs_on_the_first_replications_only():
    config = CHEB | {"method": ["cheb", "ord"]}
    runs = {
        (p.config.method, p.scenario.n): (p.runs, p.reason)
        for p in load(config=config, ord_first={"10_000": 0}).points
    }
    assert runs["cheb", 1000] == (100, None)
    assert runs["ord", 1000] == (20, None)
    assert runs["ord", 10_000] == (0, "ord_first is 0 at this n")
    spreg = {"estimator": "ML_Lag", "library": "spreg", "method": "ord"}
    assert {p.runs for p in load(config=spreg).points} == {20}
    few = load(config=config, replications=5)
    assert {p.runs for p in few.points} == {5}


SPREG = {"estimator": ["ML_Lag", "ML_Error"], "library": "spreg", "method": "lu"}


def runs_of(design, role="measured"):
    """``{(library or method, n): replications}`` of a design's points."""
    return {
        (p.config.method if p.config.library == "torchspreg" else "spreg", n): p.runs
        for p in design.points
        if p.role == role
        for n in (p.scenario.n,)
    }


def test_first_limits_one_configuration():
    config = [CHEB, SPREG | {"first": 20}]
    d = load(config=config, data=DATA | {"w": ["rook", "queen"]}, replications=200)
    runs = {("cheb", 1000): 200, ("cheb", 10_000): 200}
    assert runs_of(d) == runs | {("spreg", 1000): 20, ("spreg", 10_000): 20}
    # 20 fits per scenario: two models of the data, two W, two sizes
    assert sum(p.n_fits for p in d.points if p.config.library == "spreg") == 8 * 20
    assert d.n_datasets == 4 * 200 + 4 * 20  # only spreg fits error data
    row = next(x for x in format_plan(d).splitlines() if x.startswith("spreg ML_Lag"))
    assert row.split()[-2:] == ["40", "40"]  # two W
    assert d.notes == ()  # it is not a setting that no fit uses


@pytest.mark.parametrize(
    ("first", "small", "large"),
    [
        (500, 100, 100),  # no more than the replications
        ({"1000": 20, "10_000": 5}, 20, 5),
        ({"1000": 20}, 20, 100),  # a size left out: all of them
    ],
)
def test_first_takes_one_value_or_one_per_n(first, small, large):
    d = load(config=SPREG | {"first": first})
    assert runs_of(d) == {("spreg", 1000): small, ("spreg", 10_000): large}
    only = load_design(make(config=SPREG | {"first": first}), n=1000)
    assert runs_of(only) == {("spreg", 1000): small}


def test_ord_first_is_the_default_first_of_ord():
    exact = CHEB | {"method": ["lu", "ord"]}
    d = load(config=[exact | {"first": 50}], ord_first=7)
    assert set(runs_of(d).values()) == {50}
    d = load(config=[exact | {"first": {"1000": 50}}], ord_first=7)
    assert runs_of(d) == {
        ("lu", 1000): 50,
        ("ord", 1000): 50,
        ("lu", 10_000): 100,
        ("ord", 10_000): 7,
    }


def test_equal_points_take_the_larger_first():
    """Whatever the order of the blocks, and with the reason of the one kept."""
    exact = CHEB | {"method": "ord"}
    for blocks, per_n, runs in (
        ([exact | {"first": 3}, exact | {"first": 30}], {}, 30),
        ([exact | {"first": 3}, exact], {}, 20),
        ([exact | {"first": 3}, exact], {"ord_first": 0}, 3),
        ([CHEB | {"first": 3}, CHEB], {}, 100),
    ):
        for config in (blocks, blocks[::-1]):
            d = load(config=config, **per_n)
            assert {(p.runs, p.reason) for p in d.points} == {(runs, None)}
            assert len(d.points) == 2


def test_references_follow_reference_first():
    """A configuration that is also the reference runs on the larger of the two."""
    blocks = [CHEB | {"first": 5}, CHEB | {"method": "lu", "first": 2}]
    d = load(config=blocks, reference_first=10)
    assert runs_of(d) == {("cheb", 1000): 5, ("cheb", 10_000): 5}
    assert runs_of(d, "both") == {("lu", 1000): 10, ("lu", 10_000): 10}
    # a reference over its limit asks for no replications
    d = load(config=blocks, reference_first=10, limits={"reference": 1000})
    assert runs_of(d, "both") == {("lu", 1000): 10, ("lu", 10_000): 2}


@pytest.mark.parametrize(
    ("first", "match"),
    [
        (0, r"\[\[config\]\] 1: first must be an integer >= 1, not 0"),
        (1.5, "first must be an integer"),
        (True, "first must be an integer"),
        ([20, 50], "first must be an integer"),
        ({"1000": 0}, "first must be an integer"),
        ({"100_000": 5}, r"\[\[config\]\] 1: first: no data block has n = 100,000"),
        ({"many": 5}, "'many' is not an n"),
        ({"1000": 5, "1_000": 5}, "first gives n = 1,000 twice"),
    ],
)
def test_a_bad_first_is_an_error(first, match):
    with pytest.raises(DesignError, match=match):
        load(config=CHEB | {"first": first})


@pytest.mark.parametrize("mode", ["timing", "reach"])
def test_first_belongs_to_inference_mode(mode):
    with pytest.raises(DesignError, match="1: first belongs to inference mode"):
        load(mode, config=CHEB | {"first": 2})


def test_references_are_points_of_their_own():
    config = [
        CHEB | {"method": ["cheb", "mc"]},
        {"estimator": ["GM_Lag", "GM_Error", "GM_Error_Hom"]},
    ]
    assert not [p for p in load(config=config).points if p.role != "measured"]
    d = load(config=config, reference_first={"1000": 30})
    refs = [p for p in d.points if p.role == "reference"]
    assert {(p.config.library, p.config.estimator, p.config.method) for p in refs} == {
        ("torchspreg", "ML_Lag", "lu"),
        ("spreg", "GM_Lag", None),
        ("spreg", "GM_Error", None),
        ("spreg", "GM_Error_Hom", None),
    }
    assert {(p.scenario.n, p.runs) for p in refs} == {(1000, 30)}


def test_gm_error_brings_the_reference_with_a_standard_error():
    d = load(config={"estimator": "GM_Error"}, reference_first=10)
    refs = {p.config.estimator for p in d.points if p.role == "reference"}
    assert refs == {"GM_Error", "GM_Error_Hom"}


@pytest.mark.parametrize("estimator", dz.ML)
def test_the_reference_of_ml_is_its_own_lu(estimator):
    configs = [
        {"estimator": estimator, "method": "lu", "dtype": "float32"},
        {"estimator": estimator, "method": "mc", "device": "cuda"},
    ]
    d = load(config=configs, data=DATA | {"n": 1000}, reference_first=500)
    (ref,) = (p for p in d.points if p.role == "reference")
    assert ref.config.settings == {
        "estimator": estimator,
        "library": "torchspreg",
        "method": "lu",
        "vm_traces": "dense",
        "w_repr": "raster",
        "device": "cpu",
        "dtype": "float64",
    }
    assert ref.runs == 100  # no more than the replications


def test_points_that_cannot_run_bring_no_reference():
    d = load(data=DATA | {"n": 1000, "w": ["rook", "knn"]}, reference_first=5)
    assert {p.scenario.w for p in d.points if p.role == "reference"} == {"rook"}


def test_a_measured_reference_is_fitted_once():
    config = CHEB | {"method": ["cheb", "lu"]}
    d = load(config=config, reference_first=10)
    roles = {(p.config.method, p.scenario.n): (p.role, p.runs) for p in d.points}
    assert roles == {
        ("cheb", 1000): ("measured", 100),
        ("cheb", 10_000): ("measured", 100),
        ("lu", 1000): ("both", 100),
        ("lu", 10_000): ("both", 100),
    }
    # a reference needs none itself
    alone = {"estimator": "GM_Error", "library": "spreg"}
    assert len(load(config=alone, reference_first=10).points) == 2


def test_reference_traces():
    d = load(reference_first=5, reference_traces={"10_000": "dense"})
    refs = {p.scenario.n: p.config for p in d.points if p.role == "reference"}
    assert refs[10_000].vm_traces == "dense"
    assert refs[10_000].trace_probes is None


# -- timing and reach ------------------------------------------------------
def test_timing_protocol():
    """Protocol #2: 5 x 6 fits to 10^6 (5 x 3 for spreg), one process above."""
    grid = DATA | {"n": list(dz.SIZES)}
    config = [CHEB, {"estimator": "ML_Lag", "library": "spreg", "method": "lu"}]
    d = load("timing", data=grid, config=config)
    plan = {
        (p.config.library, p.scenario.n): (p.runs, p.warmup, p.fits)
        for p in d.runnable
        if p.role == "measured"
    }
    assert [plan["torchspreg", n] for n in dz.SIZES] == [
        *[(5, 2, 6)] * 4,
        (1, 2, 10),
        (1, 2, 5),
    ]
    assert plan["spreg", 10_000] == (5, 2, 3)
    p = next(p for p in d.points if p.role == "measured")
    assert p.n_fits == 5 * (1 + 2 + 6)
    refs = [p for p in d.runnable if p.role == "reference"]
    assert {(p.scenario.n, p.n_fits) for p in refs} == {
        (10**3, 1),
        (10**4, 1),
        (10**5, 1),
    }


@pytest.mark.parametrize("mode", ["inference", "timing"])
def test_gm_has_no_size_limit_in_either_library(mode):
    """spreg's GM and GMM classes reach 10^8, as fits and as references."""
    grid = DATA | {"n": list(dz.SIZES)}
    gm = ["GM_Lag", "GM_Error", "GM_Error_Hom"]
    first = {"reference_first": 1} if mode == "inference" else {}
    for library in ("torchspreg", "spreg"):
        config = {"estimator": gm, "library": library}
        d = load(mode, data=grid, config=config, **first)
        assert not any(p.reason for p in d.points)
        spreg = {
            (p.config.estimator, p.scenario.n)
            for p in d.points
            if p.config.library == "spreg"
        }
        assert spreg == {(e, n) for e in gm for n in dz.SIZES}


def test_the_reference_limit_can_be_set():
    grid = DATA | {"n": [10**5, 10**6]}
    config = {"estimator": "GM_Lag"}
    d = load("timing", data=grid, config=config, limits={"reference": 10**5})
    why = {p.scenario.n: p.reason for p in d.points if p.role == "reference"}
    assert why == {10**5: None, 10**6: "over the reference limit (n <= 100,000)"}


def test_reach_needs_a_memory_cap():
    d = load("reach")
    assert d.limits["memory_gib"] == 8.0
    assert {p.n_fits for p in d.points} == {1}
    raw = make("reach")
    raw["limits"] = {}
    with pytest.raises(DesignError, match="memory_gib is missing"):
        load_design(raw)


def test_reach_can_go_without_a_memory_cap():
    d = load("reach", limits={"memory_gib": "none", "fit_seconds": 60})
    assert d.limits["memory_gib"] is None
    assert dict(d.points[0].fixed) == {"mode": "reach", "seed": 0, "fit_seconds": 60.0}
    capped = load("reach", limits={"memory_gib": 8, "fit_seconds": 60})
    assert not ids(d) & ids(capped)
    same = load_design(make("reach", limits={"fit_seconds": 60}), memory_gib="none")
    assert ids(same) == ids(d)
    assert same.overrides == {"memory_gib": "none"}
    with pytest.raises(DesignError, match="'none' needs fit_seconds"):
        load("reach", limits={"memory_gib": "none"})
    for value in ("None", "no", False, 0):
        with pytest.raises(DesignError, match="must be positive, or 'none', not"):
            load("reach", limits={"memory_gib": value, "fit_seconds": 60})
    with pytest.raises(DesignError, match="fit_seconds must be positive"):
        load("reach", limits={"memory_gib": 8, "fit_seconds": "none"})
    for mode in ("inference", "timing"):
        with pytest.raises(DesignError, match="'none' is for reach mode"):
            load(mode, limits={"memory_gib": "none", "fit_seconds": 60})


def test_the_plan_of_reach_mode_is_in_the_order_of_the_run():
    """Up in k, then in n, then one dataset after another."""
    data = [
        DATA | {"n": [10_000, 1000], "k": [8, 2], "w": ["rook", "queen"]},
        DATA | {"k": 2, "w": "knn"},
    ]
    config = [
        {"estimator": "ML_Lag", "method": "mc", "vm_traces": ["auto", "stochastic"]},
        {"estimator": ["GM_Lag", "GM_Error"]},
    ]
    d = load("reach", data=data, config=config)
    order = [(p.scenario.k, p.scenario.n) for p in d.in_order]
    assert order == sorted(order)
    assert sorted(ids(d)) == sorted(p.id for p in d.in_order)
    # one dataset after another, never the same one again
    datasets = [p.scenario for p in d.in_order]
    changes = [a != b for a, b in pairwise(datasets)]
    assert sum(changes) + 1 == len(set(datasets))
    first = [(p.scenario.w, p.config.estimator) for p in d.in_order[:12]]
    each = ("ML_Lag", "ML_Lag", "GM_Lag", "GM_Error")
    assert first == [(w, e) for w in ("rook", "queen", "knn") for e in each]
    lines = format_plan(d, points=True).splitlines()
    shown = [x.split()[0] for x in lines if x.split() and x.split()[0] in ids(d)]
    assert shown == [p.id for p in d.in_order]
    # the other modes list their points as before
    other = load(data=data, config=config)
    assert other.in_order == other.points


# -- IDs -------------------------------------------------------------------
def ids(design):
    return {p.id for p in design.points}


def test_ids_change_with_every_setting_but_the_number_of_runs():
    base = ids(load(replications=10))
    assert len(base) == 2
    assert ids(load(replications=500)) == base
    assert ids(load_design(make(), order_seed=9, name="other")) == base
    for other in (
        load_design(make(), seed=1),
        load(data=DATA | {"rho": 0.3}),
        load(data=DATA | {"x": "iid"}),
        load(config=CHEB | {"order": 60}),
        load(config=CHEB | {"probes": 64}),
        load(config=CHEB | {"w_repr": "sparse"}),
        load(config=CHEB | {"dtype": "float32"}),
        load("timing"),
        load(limits={"memory_gib": 8}),
        load(limits={"fit_seconds": 60}),
    ):
        assert not base & ids(other)
    timing = ids(load("timing"))
    assert ids(load("timing", processes=9)) == timing
    for change in ({"fits": 7}, {"warmup": 0}):
        changed = load("timing", **change)
        assert not {p.id for p in changed.points if p.fits} & timing
    caps = [{"memory_gib": 8}, {"memory_gib": 8.0}, {"memory_gib": 9}]
    a, b, c = (ids(load("reach", limits=x)) for x in caps)
    assert a == b
    assert not a & c


def test_ids_are_pinned():
    """Stored records are found by their ID: do not change it."""
    d = load(data=DATA | {"n": 1000})
    assert [p.id for p in d.points] == [PINNED]


PINNED = "5651d5007ebd3867"


def test_ids_of_the_shipped_designs_are_those_of_v030():
    for name, (count, pinned) in SHIPPED.items():
        found = sorted(p.id for p in load_design(DESIGNS / f"{name}.toml").points)
        text = json.dumps(found).encode()
        assert (len(found), hashlib.sha256(text).hexdigest()[:16]) == (count, pinned)


SHIPPED = {
    "smoke": (84, "b1fe4c37441f4afa"),
    "scaling": (94, "4ca5c0cbfd1fbabe"),
    "reach": (120, "9180c0bbd83d73ae"),
}


# -- sets of true coefficients ---------------------------------------------
SETS = {
    "scaled": {"2": [1, 2, -1], "8": [1.0, *[1.0, -0.5] * 4]},
    "small": {"2": [1, 0.5, -0.25]},
}


def with_sets(sets=SETS, mode="inference", **data):
    return {**make(mode, data=DATA | {"n": 1000} | data), "beta": sets}


def test_sets_are_crossed_like_any_other_list():
    plain = load(data=DATA | {"n": 1000})
    d = load_design(with_sets(beta=["scaled", "small"]))
    assert [p.scenario.beta_set for p in d.points] == ["scaled", "small"]
    assert [p.scenario.beta_true for p in d.points] == [(1, 2, -1), (1, 0.5, -0.25)]
    assert d.n_fits == 2 * plain.n_fits
    assert d.n_datasets == 2 * plain.n_datasets
    assert len(ids(d) | ids(plain)) == 3
    assert "beta=scaled" in format_plan(d, points=True)
    both = load_design(with_sets(beta="scaled", k=[2, 8]))
    assert [len(p.scenario.beta_true) for p in both.points] == [3, 9]


def test_a_set_that_no_block_uses_is_noted():
    assert load_design(with_sets(beta="scaled")).notes == (
        "no data block uses [beta.small]",
    )
    unused = load_design(with_sets())
    assert ids(unused) == ids(load(data=DATA | {"n": 1000}))


def test_a_block_that_names_no_set_is_noted(tmp_path):
    """A forgotten line would otherwise show only in the records."""
    d = with_sets({"scaled": SETS["scaled"]}, beta="scaled")
    assert not load_design(d).notes
    d["data"].append(DATA | {"n": 1000, "k": 8})
    note = "[[data]] 2 names no set, so it has the default coefficients"
    assert load_design(d).notes == (note,)
    file = _write(tmp_path, "[beta.a]\n2 = [1, 2, 3]\n")
    file.write_text(file.read_text().replace('beta = "a"\n', ""))
    assert load_design(file).notes == (note.replace("2 names", "1 names"),)


@pytest.mark.parametrize(
    ("sets", "data", "match"),
    [
        (SETS, {"beta": "large"}, r"1: there is no \[beta.large\]; known: scaled"),
        (SETS, {"beta": "small", "k": [2, 8]}, r"\[beta.small\] has no k = 8"),
        (SETS, {"beta": []}, "empty list"),
        (SETS, {"beta": 2}, "beta must name"),
        (SETS, {"beta": ""}, "beta must name"),
        ({"a": {"2": [1, 2]}}, {"beta": "a"}, r"\[beta.a\] 2 must be a list of 3"),
        ({"a": {"2": 1}}, {"beta": "a"}, "list of 3 numbers"),
        ({"a": {"2": [1, 2, float("nan")]}}, {"beta": "a"}, "finite number"),
        ({"a": {"2": [1, 2, float("inf")]}}, {"beta": "a"}, "finite number"),
        ({"a": {"2": [1, 2, 10**309]}}, {"beta": "a"}, "finite number"),
        ({"a": {"2": [1, 2, True]}}, {"beta": "a"}, "finite number"),
        ({"a": {"2": [1, 2, "3"]}}, {"beta": "a"}, "finite number"),
        ({"a": {"two": [1, 2, 3]}}, {"beta": "a"}, "'two' is not a k"),
        ({"a": {"0": [1]}}, {"beta": "a"}, "'0' is not a k"),
        ({"a": {"2": [1, 2, 3], "02": [1, 2, 3]}}, {"beta": "a"}, "given twice"),
        ({"2": [1, 2, 3]}, {}, r"named set of vectors.*\[beta.<name>\]"),
        ([1, 2, 3], {}, "must hold tables"),
    ],
)
def test_bad_sets_are_errors(sets, data, match):
    with pytest.raises(DesignError, match=match):
        load_design(with_sets(sets, **data))


def _write(folder, beta, own=""):
    folder.mkdir(exist_ok=True)
    (folder / "b.toml").write_text(beta)
    file = folder / "d.toml"
    file.write_text(
        'name = "t"\nmode = "inference"\nbeta_file = "b.toml"\n'
        "[per_n]\nreplications = 1\n" + own + "[[data]]\nn = 1000\nk = 2\n"
        'rho = 0.5\nbeta = "a"\n[[config]]\nestimator = "GM_Lag"\n'
    )
    return file


def test_a_beta_file_is_read_beside_the_design(tmp_path):
    a = load_design(_write(tmp_path / "x", "[beta.a]\n2 = [1, 2, 3]\n"))
    assert a.points[0].scenario.beta_true == (1, 2, 3)
    b = load_design(_write(tmp_path / "y", "[beta.a]\n2 = [1, 2, 4]\n"))
    assert a.hash != b.hash  # the designs are equal, their files are not


def test_a_design_from_python_does_not_keep_the_folder(tmp_path, monkeypatch):
    """Where its beta_file is changes nothing, and can name the user."""
    for name in "xy":
        _write(tmp_path / name, "[beta.a]\n2 = [1, 2, 3]\n")
    monkeypatch.chdir(tmp_path / "x")
    d = make(data=DATA | {"beta": "a"})
    files = ("b.toml", tmp_path / "x" / "b.toml", str(tmp_path / "y" / "b.toml"))
    found = [load_design({**d, "beta_file": file}) for file in files]
    assert len({x.hash for x in found}) == 1
    for x in found:
        assert x.points[0].scenario.beta_true == (1, 2, 3)
        (copy,) = (c for name, c in x.files.items() if name.startswith("design-"))
        assert json.loads(copy)["beta_file"] == "b.toml"


@pytest.mark.parametrize(
    ("beta", "own", "match"),
    [
        ("[beta.a]\n2 = [1, 2]\n", "", r"beta_file b.toml: \[beta.a\] 2 must"),
        ("[beta]\n2 = [1, 2, 3]\n", "", "named set of vectors"),
        ("[other]\n", "", "unknown setting 'other'"),
        ("[beta.a", "", "b.toml is not valid TOML"),
        (
            "[beta.a]\n2 = [1, 2, 3]\n",
            "[beta.a]\n2 = [1, 2, 3]\n",
            "in the design and in its beta_file",
        ),
    ],
)
def test_bad_beta_files_are_errors(tmp_path, beta, own, match):
    with pytest.raises(DesignError, match=match):
        load_design(_write(tmp_path, beta, own))


def test_a_missing_beta_file_is_an_error(tmp_path):
    file = _write(tmp_path, "")
    (tmp_path / "b.toml").unlink()
    with pytest.raises(DesignError, match="beta_file b.toml: No such file") as e:
        load_design(file)
    assert str(tmp_path / "b.toml") in str(e.value)  # where it was looked for


# -- errors ----------------------------------------------------------------
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"data": DATA | {"kk": 2}}, r"\[\[data\]\] 1: unknown setting 'kk'"),
        ({"data": DATA | {"model": "lag"}}, "the estimator sets the model"),
        ({"data": DATA | {"first": 20}}, "1: unknown setting 'first'"),
        ({"data": DATA | {"n": 5000}}, "power of ten"),
        ({"data": DATA | {"n": "1000"}}, "integer"),
        ({"data": DATA | {"k": 0}}, "k must"),
        ({"data": DATA | {"k": [2, True]}}, "k must"),
        ({"data": DATA | {"k": []}}, "empty list"),
        ({"data": DATA | {"rho": 1}}, "rho must"),
        ({"data": DATA | {"rho": [[0.5]]}}, "rho must"),
        ({"data": DATA | {"w": "bishop"}}, "w must be one of"),
        ({"data": DATA | {"w": "knn", "rho": 0.9999}, "config": MC}, "kNN"),
        ({"data": {"n": 1000, "k": 2}}, "rho is missing"),
        ({"config": {"estimator": "GMM_Lag"}}, "estimator must"),
        ({"config": {"estimator": "ML_Lag"}}, "needs a method"),
        ({"config": CHEB | {"seed": 3}}, "design's seed"),
        ({"config": CHEB | {"order": float("nan")}}, "order must"),
        ({"config": CHEB | {"order": 2}}, "order must be an integer >= 3"),
        ({"data": DATA | {"rho": -1.0}}, "rho must"),
        ({"per_n": {"replications": {"1000": 5, "1_000": 6, "10000": 1}}}, "twice"),
        ({"limits": {"memory_gib": 10**400}}, "memory_gib must"),
        ({"name": 2026}, "name must be a non-empty string, not 2026"),
        ({"config": CHEB | {"method": "LU"}}, "method must"),
        ({"per_n": {"replications": {"1000": 5}}}, "missing for n = 10,000"),
        ({"per_n": {}}, "replications is missing"),
        ({"per_n": {"replications": {"100000": 5}}}, "no data block has n = 100,000"),
        ({"per_n": {"replications": {"many": 5}}}, "not an n"),
        ({"per_n": {"replications": 0}}, "replications must"),
        ({"per_n": {"replications": 5, "warmup": 1}}, "belongs to timing mode"),
        ({"limits": {"cheb": 10}}, "unknown setting 'cheb'"),
        ({"limits": {"fit_seconds": -1}}, "fit_seconds must"),
        ({"mode": "speed"}, "mode must"),
        ({"name": ""}, "name must"),
        ({"seed": -1}, "seed must"),
        ({"data": []}, "no .*data"),
        ({"extra": 1}, "unknown setting 'extra'"),
    ],
)  # fmt: skip
def test_mistakes_are_errors(change, match):
    raw = make() | {
        k: [v] if k in ("data", "config") and v else v for k, v in change.items()
    }
    with pytest.raises(DesignError, match=match):
        load_design(raw)


@pytest.mark.parametrize(
    ("data", "config", "match"),
    [
        (DATA | {"w": "knn"}, CHEB, r"data\]\] 1 .*real spectrum"),
        ([DATA, DATA | {"w": "knn"}], CHEB, r"data\]\] 2"),
        (DATA, [CHEB, CHEB | {"method": "lu", "device": "cuda"}], r"config\]\] 2"),
        (DATA, CHEB | {"library": "spreg"}, "spreg has no cheb"),
        (
            DATA,
            {"estimator": "SpatialLag", "library": "spreg", "method": "lu"},
            "spreg has no SpatialLag",
        ),
    ],
)
def test_blocks_that_can_never_run_are_errors(data, config, match):
    with pytest.raises(DesignError, match=match):
        load(data=data, config=config)


# -- overrides, plan, command line -----------------------------------------
def test_overrides():
    raw = make(replications={"1000": 100, "10_000": 50})
    d = load_design(raw, n=1000, replications={1000: 7}, seed=3, lu=10)
    assert {(p.scenario.n, p.runs) for p in d.points} == {(1000, 7)}
    assert (d.seed, d.limits["lu"]) == (3, 10)
    assert d.overrides["replications"] == {"1000": 7}  # as in a file
    assert d.hash == load_design(raw).hash  # the file's, not the overrides'
    assert load_design(raw, order_seed=4).order_seed == 4
    same = load_design(raw, n=np.array([1000]), replications={np.int64(1000): 7})
    assert ids(same) == ids(load_design(raw, n=1000))
    assert "overrides" in format_plan(same)
    with pytest.raises(DesignError, match="empty list"):
        load_design(raw, n=[])
    with pytest.raises(DesignError, match="cannot override 'source'"):
        load_design(raw, source=1)
    with pytest.raises(DesignError, match="cannot override 'k'"):
        load_design(raw, k=8)
    with pytest.raises(DesignError, match="no data block has it"):
        load_design(raw, n=10**6)
    assert raw == make(replications={"1000": 100, "10_000": 50})


@pytest.mark.parametrize("mode", ["inference", "timing"])
def test_every_per_n_setting_can_be_set(mode, capsys, tmp_path):
    """On the command line, with one value for every n."""
    config = [CHEB, {"estimator": "ML_Lag", "library": "spreg", "method": "lu"}]
    raw = make(mode, config=config)
    table = dict.fromkeys(("1000", "10_000"), 9)
    path = tmp_path / "d.toml"
    for name in dz.PER_N[mode]:
        value = "dense" if name == "reference_traces" else 3
        given = dict(raw["per_n"])
        if value == 3:  # it replaces a table too
            given[name] = table
        path.write_text(_toml(raw | {"per_n": given}))
        main(["plan", str(path), "--points", "--set", f"{name}={value}"])
        text = capsys.readouterr().out
        assert json.dumps({name: value}) in text  # the overrides
        set_ = load_design(raw | {"per_n": raw["per_n"] | {name: value}})
        assert text.splitlines()[1] == format_plan(set_).splitlines()[1]
        for p in set_.points:
            assert p.id in text


def _toml(raw):
    """A design from ``make`` as a file."""

    def value(v):
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + "}"
        return json.dumps(v)  # numbers, strings and lists are written alike

    out = [f"{k} = {value(raw[k])}" for k in ("name", "mode")]
    for name in ("per_n", "limits"):
        out += [f"[{name}]", *(f"{k} = {value(v)}" for k, v in raw[name].items())]
    for name in ("data", "config"):
        for block in raw[name]:
            out += [f"[[{name}]]", *(f"{k} = {value(v)}" for k, v in block.items())]
    return "\n".join(out)


def test_the_plan_counts_the_overrides_of_timing_mode(capsys, tmp_path):
    path = tmp_path / "d.toml"
    spreg = {"estimator": "ML_Lag", "library": "spreg", "method": "lu"}
    path.write_text(_toml(make("timing", config=[CHEB, spreg])))
    main(["plan", str(path), "--set", "processes=1", "--set", "fits=3"])
    text = capsys.readouterr().out
    # per n: cheb 1 + 2 + 3, spreg 1 + 2 + 3 (its own setting), the reference 1
    assert "6 points to run, 26 fits" in text
    main(["plan", str(path), "--set", "processes=1", "--set", "fits=4"])
    assert "6 points to run, 28 fits" in capsys.readouterr().out


def test_the_order_of_the_blocks_does_not_matter():
    data = [DATA, DATA | {"w": ["queen", "knn"]}]
    config = [
        CHEB | {"vm_traces": "dense"},
        CHEB,
        CHEB | {"method": "mc", "trace_probes": [16, 32]},
        CHEB | {"method": ["lu", "ord"]},
        {"estimator": "GM_Error", "library": ["torchspreg", "spreg"]},
        CHEB | {"method": ["cheb", "ord"], "first": 30},
    ]

    def rows(data, config):
        points = load(data=data, config=config, reference_first=3).points
        return {(p.id, p.label, p.role, p.runs, p.reason) for p in points}

    assert rows(data, config) == rows(data[::-1], config[::-1])


def test_labels_name_what_is_fitted():
    config = [
        CHEB | {"trace_probes": [16, 32], "trace_probe_batch": 8, "order": 60},
        {"estimator": "ML_Error", "method": "lu", "vm_traces": "stochastic"},
        CHEB | {"device": "mps", "w_repr": ["raster", "sparse"]},
        {"estimator": "ML_Lag", "library": "spreg", "method": "ord"},
        {"estimator": "GM_Lag", "dtype": "float32"},
    ]
    labels = {n: set() for n in (1000, 10_000)}
    for p in load(config=config).points:
        labels[p.scenario.n].add(p.label)
    everywhere = {
        "ML_Lag cheb 120x32 mps float32",
        "ML_Lag cheb 120x32 mps float32 w_repr=sparse",
        "spreg ML_Lag ord",
        "GM_Lag cpu float32",
    }
    assert labels[1000] == everywhere | {
        "ML_Lag cheb 60x32 cpu float64",
        "ML_Error lu cpu float64 vm_traces=stochastic",
    }
    assert labels[10_000] == everywhere | {
        "ML_Lag cheb 60x32 cpu float64 trace_probes=16 trace_probe_batch=8",
        "ML_Lag cheb 60x32 cpu float64 trace_probe_batch=8",
        "ML_Error lu cpu float64",
    }


def test_unused_settings_are_noted():
    config = {"estimator": "GM_Lag", "order": 60, "device": "cpu"}
    assert load(config=config).notes == ("[[config]] 1: no fit uses order",)
    spreg = {"estimator": "GM_Lag", "library": "spreg", "device": "cuda"}
    assert load(config=spreg).notes == ("[[config]] 1: no fit uses device",)


def test_plan_counts_match_the_design():
    d = load_design(DESIGNS / "smoke.toml")
    lines = format_plan(d).splitlines()
    start = lines.index("") + 2
    end = next(i for i, ln in enumerate(lines) if ln.startswith("(-: cannot run"))
    rows = [ln.split() for ln in lines[start:end]]
    counts = [int(v) for row in rows for v in row[-2:] if v != "-"]
    assert sum(counts) == d.n_fits
    assert f"{d.n_fits:,} fits" in lines[1]
    everything = format_plan(d, points=True)
    assert all(p.id in everything for p in d.points)


def test_command_line(capsys):
    path = str(DESIGNS / "smoke.toml")
    main(["plan", path, "--n", "1000", "--set", "replications=2"])
    out = capsys.readouterr().out
    assert "10,000" not in out
    assert json.dumps({"replications": 2, "n": [1000]}) in out
    with pytest.raises(SystemExit, match="error: cannot override 'x'"):
        main(["plan", path, "--set", "x=iid"])
    with pytest.raises(SystemExit, match="error: .*missing.toml"):
        main(["plan", "missing.toml"])


def test_invalid_toml_is_a_design_error(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("mode = ")
    with pytest.raises(DesignError, match="bad.toml is not valid TOML"):
        load_design(path)


def test_the_hash_is_the_files(tmp_path):
    text = (DESIGNS / "smoke.toml").read_bytes()
    assert load_design(DESIGNS / "smoke.toml").hash == hashlib.sha256(text).hexdigest()
    (tmp_path / "copy.toml").write_bytes(text + b"\n")
    copy = load_design(tmp_path / "copy.toml")
    assert copy.hash != hashlib.sha256(text).hexdigest()


def test_plan_runs_nothing():
    """A 10^8 design is planned without loading torch, let alone fitting."""
    code = (
        "import sys; from benchmarks.engine.design import load_design, format_plan\n"
        "c = {'estimator': 'ML_Lag', 'method': 'cheb'}\n"
        "format_plan(load_design({'name': 'big', 'mode': 'timing', 'config': [c],"
        " 'data': [{'n': 10**8, 'k': 128, 'rho': 0.7}]}))\n"
        "assert 'torch' not in sys.modules and 'spreg' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=DESIGNS.parents[2])


def test_the_readme_names_every_setting():
    """And every field that only some records have: the new ones are among them."""
    text = (DESIGNS.parent / "README.md").read_text(encoding="utf-8")
    names = {"name", "mode", "seed", "order_seed", "beta_file", "n", "k", "rho"}
    names |= {"estimator", "first", "beta_true", *dz.DATA_DEFAULTS, *dz.CONFIG_DEFAULTS}
    for mode in dz.MODES:
        names |= {*dz.PER_N[mode], *dz.LIMITS[mode]}
    names |= {*dz.CAPS, *SOMETIMES}
    assert not [name for name in sorted(names) if f"`{name}`" not in text]
