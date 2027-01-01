"""One configuration fitted to one dataset."""

from __future__ import annotations

import io
import math
import warnings
from contextlib import contextmanager, redirect_stdout
from functools import partial
from time import perf_counter

import numpy as np

from .._common import cuda_peak_gib, sync, time_fit
from .data import Dataset, Geometry
from .design import ML, ORDER, Config


def _no_stage(name: str) -> None:
    pass


def _library(config: Config):
    """The library of a configuration. Its first import takes time."""
    if config.library == "spreg":
        import spreg as library
    else:
        import torchspreg as library
    return library


def make_weights(config: Config, geometry: Geometry):
    """The weights a configuration fits with; not part of its fit time."""
    if config.library == "spreg":
        return geometry.graph().to_W()
    import torch

    from torchspreg import RasterWeights, SparseWeights

    where = {"device": config.device, "dtype": getattr(torch, config.dtype)}
    if config.w_repr == "raster":
        return RasterWeights(geometry.mask, contiguity=geometry.w, **where)
    return SparseWeights(geometry.op.to_scipy(), **where)


def options(config: Config, seeds: dict[str, int]) -> dict:
    """Keyword options of an ML fit; the probe seeds are the replication's."""
    if config.library == "spreg":
        return {"method": config.method} if config.method else {}
    if config.method is None:
        return {}
    kw = {"method": config.method, "vm_traces": config.vm_traces}
    if config.method in ORDER:
        kw |= {"order": config.order, "probes": config.probes, "seed": seeds["logdet"]}
    if config.vm_traces == "stochastic":
        kw |= {
            "trace_probes": config.trace_probes,
            "trace_probe_batch": config.trace_probe_batch,
            "trace_seed": seeds["trace"],
        }
    return kw


@contextmanager
def _traces_as_stage(stage):
    """Report when an ML fit reaches the traces of its standard errors."""
    from torchspreg import models

    original = models.info_traces

    def traced(*args, **kwargs):
        stage("standard errors")
        return original(*args, **kwargs)

    models.info_traces = traced
    try:
        yield
    finally:
        models.info_traces = original


def _estimate(config: Config, data: Dataset, w, kw: dict):
    cls = getattr(_library(config), config.estimator)
    if config.estimator in ML and config.estimator.startswith("Spatial"):
        return cls(w, **kw).fit(data.y, data.X)
    # the facades and spreg add the constant themselves
    return cls(data.y, data.X[:, 1:], w=w, **kw)


def _floats(a) -> list[float]:
    return [float(v) for v in np.ravel(a)]


@contextmanager
def _quiet():
    """Keep the prints of spreg out and collect the warnings of both libraries."""
    with (
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(io.StringIO()),
    ):
        warnings.simplefilter("always")
        yield caught


def _record(m, config: Config, caught) -> dict:
    """The estimates of a fitted model, as plain values."""
    betas, se = _floats(m.betas), _floats(m.std_err)
    core = getattr(m, "torch_fit", m)  # what a facade wraps
    traces = getattr(core, "traces", None)
    values = [*betas, *se]
    return {
        "outcome": "ok" if all(map(math.isfinite, values)) else "not finite",
        "beta": betas[:-1],
        "se_beta": se[: len(betas) - 1],
        "spatial": betas[-1],
        "se_spatial": se[-1] if len(se) == len(betas) else None,
        "logll": _maybe(getattr(m, "logll", None)),
        "sig2": _maybe(getattr(m, "sig2", None)),
        "nfev": getattr(core, "nfev", None),
        "logdet_error_bound": _maybe(getattr(core, "logdet_error_bound", None)),
        "traces": getattr(traces, "how", None),
        "cuda_peak_gib": cuda_peak_gib(config.device),
        "warnings": sorted({str(w.message).split("\n")[0][:200] for w in caught}),
    }


def fit(config: Config, data: Dataset, seeds: dict[str, int], stage=_no_stage) -> dict:
    """Fit once and return the estimates, as plain values.

    ``stage`` is called with the name of each step as it starts. The betas
    start with the constant; ``se_spatial`` is None for ``GM_Error``, which
    has no standard error for lambda. ``outcome`` is ``"not finite"`` if an
    estimate or a standard error is NaN or infinite.
    """
    _library(config)  # imported before the clock starts
    stage("building W")
    t0 = perf_counter()
    w = make_weights(config, data.geometry)
    kw = options(config, seeds)
    sync(config.device)
    stage("fitting")
    t1 = perf_counter()
    with _quiet() as caught, _traces_as_stage(stage):
        m = _estimate(config, data, w, kw)
    sync(config.device)
    t2 = perf_counter()
    return {**_record(m, config, caught), "weights_s": t1 - t0, "fit_s": t2 - t1}


def timed_fit(
    config: Config,
    data: Dataset,
    seeds: dict[str, int],
    stage=_no_stage,
    *,
    warmup: int,
    fits: int,
) -> dict:
    """Time one cold fit, ``warmup`` discarded ones and ``fits`` kept ones.

    A sample is what a user waits for. torchspreg: building the weights
    operator (setup), then the fit. spreg: the fit; its weights object is
    built before, once, and its time is ``weights_s``, in no sample. Every raw
    sample is returned. The estimates are those of the last fit.
    """
    _library(config)  # imported before the clock starts
    kw, w, apart = options(config, seeds), None, {}
    setup = partial(make_weights, config, data.geometry)
    if config.library == "spreg":
        stage("building W")
        t0 = perf_counter()
        setup, w = None, setup()
        apart = {"weights_s": perf_counter() - t0}
    cold = True

    def one(built):
        nonlocal cold
        if not cold:  # nothing but the fit is timed
            return _estimate(config, data, w or built, kw)
        with _traces_as_stage(stage):
            m = _estimate(config, data, w or built, kw)
        cold = False
        stage("repeating the fit")
        return m

    stage("fitting")
    with _quiet() as caught:
        t = time_fit(setup, one, config.device, warmup, fits)
    keep = ("cold_s", "cold_setup_s", "cold_fit_s")
    keep += ("samples_s", "setup_samples_s", "fit_samples_s")
    out = _record(t["result"], config, caught)
    return {**out, **apart, **{k: t[k] for k in keep}}


def _maybe(value) -> float | None:
    return None if value is None else float(np.squeeze(value))
