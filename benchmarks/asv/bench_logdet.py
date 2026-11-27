"""Log-determinant ``log|I - rho W|``: setup, and one evaluation at rho = 0.7.

``"cheb"`` and ``"mc"`` do their work in the setup (Hutchinson estimates of
the series moments, with products on the device); an evaluation is then a
short series on the CPU. ``"lu"`` has no setup to speak of and factorizes
``I - rho W`` on the CPU at every evaluation, so it is timed on the CPU only
and up to n ~ 10^5.
"""

from __future__ import annotations

from ._fixtures import (
    DEVICES,
    KINDS,
    RHO,
    SIDES,
    TIMEOUT,
    logdet,
    operator,
    require_device,
    require_lu,
    sync,
)

METHODS = ["cheb", "mc", "lu"]


def _check(method, device, side):
    require_device(device)
    if method == "lu":
        require_lu(device, side)


class LogDetSetup:
    """``make_logdet(op, method)``."""

    params = (KINDS, METHODS, DEVICES, SIDES)
    param_names = ["operator", "method", "device", "side"]
    timeout = TIMEOUT

    def setup(self, kind, method, device, side):
        _check(method, device, side)
        self.method, self.device = method, device
        self.op = operator(kind, device, side)
        sync(device)

    def time_setup(self, *_):
        from torchspreg import make_logdet

        make_logdet(self.op, self.method)
        sync(self.device)

    def peakmem_setup(self, *_):
        from torchspreg import make_logdet

        make_logdet(self.op, self.method)
        sync(self.device)


class LogDetEval:
    """``logdet.value(0.7)`` after the setup."""

    params = (KINDS, METHODS, DEVICES, SIDES)
    param_names = ["operator", "method", "device", "side"]
    timeout = TIMEOUT

    def setup(self, kind, method, device, side):
        _check(method, device, side)
        self.device = device
        self.ld = logdet(kind, method, device, side)
        sync(device)

    def time_eval(self, *_):
        self.ld.value(RHO)
        sync(self.device)

    def peakmem_eval(self, *_):
        self.ld.value(RHO)
        sync(self.device)
