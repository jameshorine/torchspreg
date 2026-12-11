"""Solves with ``I - rho W`` (and ``I - rho W'``) and the ML information traces."""

from __future__ import annotations

from ._fixtures import (
    DEVICES,
    KINDS,
    RHO,
    SIDES,
    TIMEOUT,
    dense,
    host_memory_only,
    logdet,
    operator,
    require_device,
    require_lu,
    sync,
)


@host_memory_only
class Resolvent:
    """``resolvent(op, 0.7, b, method, transpose)`` for one right-hand side.

    ``"cheb"`` and ``"neumann"`` are matrix-free series on the device.
    """

    params = (KINDS, ["cheb", "neumann"], [False, True], DEVICES, SIDES)
    param_names = ["operator", "method", "transpose", "device", "side"]
    timeout = TIMEOUT

    def setup(self, kind, method, transpose, device, side):
        require_device(device)
        if method == "direct":
            require_lu(device, side)
        self.method, self.transpose, self.device = method, transpose, device
        self.op = operator(kind, device, side)
        self.b = dense(device, self.op.n, 1).reshape(-1)
        sync(device)

    def _solve(self):
        from torchspreg import resolvent

        resolvent(self.op, RHO, self.b, method=self.method, transpose=self.transpose)
        sync(self.device)

    def time_resolvent(self, *_):
        self._solve()

    def peakmem_resolvent(self, *_):
        self._solve()


class ResolventDirect(Resolvent):
    """``resolvent(..., method="direct")``: a sparse LU on the CPU, timed up to
    n ~ 10^5."""

    params = (KINDS, ["direct"], [False, True], ["cpu"], SIDES)


@host_memory_only
class InfoTraces:
    """``info_traces(op, 0.7, logdet, how="stochastic")`` with a ``"cheb"``
    log-determinant: ``tr(M)`` and ``tr(M^2)`` from its derivatives,
    ``tr(M'M)`` from 32 Hutchinson probes and matrix-free solves."""

    params = (KINDS, DEVICES, SIDES)
    param_names = ["operator", "device", "side"]
    timeout = TIMEOUT

    def setup(self, kind, device, side):
        self.device = device
        self.op = operator(kind, device, side)
        self.ld = logdet(kind, "cheb", device, side)
        sync(device)

    def _traces(self):
        from torchspreg import info_traces

        info_traces(self.op, RHO, logdet=self.ld, how="stochastic")
        sync(self.device)

    def time_info_traces(self, *_):
        self._traces()

    def peakmem_info_traces(self, *_):
        self._traces()
