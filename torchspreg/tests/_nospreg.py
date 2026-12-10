"""Stand-in for spreg when it is not installed (#82).

spreg is the reference the tests compare against, but torchspreg runs without
it. Without spreg, :func:`install` puts a stub package on ``sys.meta_path`` so
the test modules still import: ``import spreg``, ``import spreg.x as m`` and
``from spreg.x import name`` all succeed, and the first real use of a spreg
name (a call or an attribute) skips the test that makes it, or the module when
it happens at import. Every test that does not touch spreg still runs.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import importlib.machinery
import inspect
import sys
import types

import pytest

REASON = 'needs spreg, the reference implementation: pip install "torchspreg[spreg]"'


def _skip():
    pytest.skip(REASON, allow_module_level=True)


# dunders whose use means the test needs spreg: __mro_entries__ (subclassing),
# __version__. Others raise AttributeError, as pytest probes some (__wrapped__)
# while collecting.
_SKIP_DUNDERS = {"__mro_entries__", "__version__"}


def _is_dunder(attr: str) -> bool:
    return attr.startswith("__") and attr.endswith("__")


class _Missing:
    """A spreg name; using it skips."""

    def __init__(self, name: str) -> None:
        self._name = name
        self.__name__ = self.__qualname__ = name.rsplit(".", 1)[-1]
        # cls.__new__(cls) finds object.__new__ on the type; shadow it
        self.__dict__["__new__"] = lambda *args, **kwargs: _skip()

    def __repr__(self) -> str:
        return f"<{self._name}: spreg not installed>"

    def __call__(self, *args, **kwargs):
        _skip()

    def __getattr__(self, attr: str):
        if _is_dunder(attr) and attr not in _SKIP_DUNDERS:
            raise AttributeError(attr)
        _skip()


class _StubModule(types.ModuleType):
    """A spreg module: its names are :class:`_Missing`; calling it skips."""

    def __call__(self, *args, **kwargs):
        _skip()

    def __getattr__(self, attr: str):
        if attr in _SKIP_DUNDERS:
            _skip()
        if _is_dunder(attr):
            raise AttributeError(attr)
        return _Missing(f"{self.__name__}.{attr}")


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "spreg" or fullname.startswith("spreg."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = _StubModule(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        pass


def getsource(obj) -> str:
    """``inspect.getsource`` of a spreg object; skips without spreg."""
    if isinstance(obj, _Missing):
        _skip()
    return inspect.getsource(obj)


@contextlib.contextmanager
def stub_removed():
    """Take the stub away, so importing spreg fails as it does for users."""
    finders = [f for f in sys.meta_path if isinstance(f, _Finder)]
    stubs = {k: v for k, v in sys.modules.items() if isinstance(v, _StubModule)}
    for f in finders:
        sys.meta_path.remove(f)
    for k in stubs:
        del sys.modules[k]
    try:
        yield
    finally:
        sys.meta_path[:0] = finders
        sys.modules.update(stubs)


def have_spreg() -> bool:
    """Whether the real spreg is importable."""
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        return False
    try:
        import spreg  # noqa: F401
    except ImportError:
        return False
    return True


def install() -> bool:
    """Install the stub if spreg is missing; return whether spreg is real."""
    if have_spreg():
        return True
    sys.meta_path.insert(0, _Finder())
    return False
