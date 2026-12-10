"""Check fitted models against their docstrings' ``Attributes`` sections
(#250, #251); used by the autouse fixture in ``conftest.py``."""

import inspect

import numpy as np

import torchspreg
from torchspreg._attrdoc import documented, is_conditional

# Public classes that are not models: weights operators, log-determinants and
# the torch-native fit records (#254 documents those).
NOT_MODELS = {
    "A1Operator",
    "A2Operator",
    "ChebLogDet",
    "DenseLogDet",
    "EigLogDet",
    "KernelWeights",
    "LULogDet",
    "LogDet",
    "MLFit",
    "NSLXFit",
    "NSLXWeights",
    "OLSFit",
    "PanelOperator",
    "ProbitFit",
    "RasterWeights",
    "SparseWeights",
    "TSLSFit",
    "TaylorLogDet",
    "Traces",
    "WeightsOperator",
}


def model_classes() -> list[type]:
    """The public model classes of torchspreg."""
    out = []
    for name in torchspreg.__all__:
        obj = getattr(torchspreg, name)
        if (
            inspect.isclass(obj)
            and name not in NOT_MODELS
            and not issubclass(obj, Warning)
        ):
            out.append(obj)
    return out


def public_attributes(obj) -> set[str]:
    """Public, non-callable attributes (properties included) of ``obj``."""
    out = set()
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except Exception:  # noqa: BLE001 - a property that cannot be computed
            continue
        if not callable(value) or isinstance(value, np.ndarray):
            out.add(name)
    return out


def _own_property(cls, name) -> bool:
    """A property defined with a docstring on ``cls`` itself: the API page
    documents it, so listing it under Attributes would repeat it."""
    prop = cls.__dict__.get(name)
    return isinstance(prop, property) and bool(prop.__doc__)


def assert_attributes_documented(obj, cls=None) -> None:
    """Every public attribute of ``obj`` is in its class's ``Attributes``
    section (or is a documented property of the class), and every listed
    attribute is set unless it has a condition."""
    cls = cls or type(obj)
    doc = documented(cls)
    real = public_attributes(obj)
    missing = sorted(n for n in real - set(doc) if not _own_property(cls, n))
    stale = sorted(
        n
        for n, text in doc.items()
        if n not in real and not n.startswith("_") and not is_conditional(text)
    )
    assert not missing, (
        f"{cls.__name__}: attributes missing from the docstring: {missing}"
    )
    assert not stale, (
        f"{cls.__name__}: documented attributes not set (add a condition): {stale}"
    )


def wrap_init(cls):
    """``cls.__init__`` that checks the finished instance (not subclasses,
    which run their own check)."""
    init = cls.__init__

    def __init__(self, *args, **kwargs):  # noqa: N807
        init(self, *args, **kwargs)
        if type(self) is cls:
            assert_attributes_documented(self)

    return __init__
