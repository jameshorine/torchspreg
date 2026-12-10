"""Products with ``W`` and ``W'``, and the exact traces of a weights operator.

asv passes the parameters to every method; the benchmarks read them from
``self`` (set in ``setup``) instead, hence the ``*_`` signatures.
"""

from __future__ import annotations

from ._fixtures import (
    DEVICES,
    KINDS,
    SIDES,
    TIMEOUT,
    dense,
    host_memory_only,
    operator,
    reset_trace_cache,
    sync,
)


@host_memory_only
class Products:
    """``W @ X`` (``matmat``) and ``W' @ X`` (``rmatmat``) for ``X`` of shape
    ``(n, cols)``: one column as in a spatial lag, 16 as in a probe batch."""

    params = (KINDS, DEVICES, SIDES, [1, 16])
    param_names = ["operator", "device", "side", "cols"]
    timeout = TIMEOUT

    def setup(self, kind, device, side, cols):
        self.device = device
        self.op = operator(kind, device, side)
        self.X = dense(device, self.op.n, cols)
        sync(device)

    def time_matmat(self, *_):
        self.op.matmat(self.X)
        sync(self.device)

    def time_rmatmat(self, *_):
        self.op.rmatmat(self.X)
        sync(self.device)

    def peakmem_matmat(self, *_):
        self.op.matmat(self.X)
        sync(self.device)

    def peakmem_rmatmat(self, *_):
        self.op.rmatmat(self.X)
        sync(self.device)


class ExactTraces:
    """``tr(W'W)`` and ``diag(W'W)``, recomputed from the stored weights (sparse)
    or the neighbour counts (raster) at every call. They are computed on the
    CPU in float64 on any device, so they are timed on the CPU only (#241)."""

    params = (KINDS, ["cpu"], SIDES)
    param_names = ["operator", "device", "side"]
    timeout = TIMEOUT
    # setup runs once per sample: one call per sample keeps the cache cold
    number = 1

    def setup(self, kind, device, side):
        self.device = device
        self.op = operator(kind, device, side)
        reset_trace_cache(self.op)
        sync(device)

    def time_trace_wtw(self, *_):
        self.op.trace_wtw  # noqa: B018 -- the property access is the benchmark

    def time_diag_wtw(self, *_):
        self.op.diag_wtw  # noqa: B018
        sync(self.device)

    def peakmem_trace_wtw(self, *_):
        self.op.trace_wtw  # noqa: B018

    def peakmem_diag_wtw(self, *_):
        self.op.diag_wtw  # noqa: B018
        sync(self.device)
