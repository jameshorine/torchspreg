"""Style of the printed summary report (#82).

``"torchspreg"`` (the default) builds ``model.summary`` with torchspreg's own
code (:mod:`torchspreg._output`) and needs no spreg. ``"spreg"`` has spreg's
``spreg.output.output`` build it, and needs spreg (``pip install
"torchspreg[spreg]"``); it reproduces spreg's report on the installed spreg and
numpy, its defects included (the Chow block of regimes models is left out on
numpy >= 2.5, #255).
"""

from __future__ import annotations

import contextlib
import importlib
import io

__all__ = ["SUMMARY_STYLES", "get_summary_style", "set_summary_style"]

SUMMARY_STYLES = ("torchspreg", "spreg")

_style = "torchspreg"


def _spreg_output():
    """spreg's ``output`` function, or ImportError naming the extra."""
    try:
        # spreg's namespace binds "output" to the function; take the module
        return importlib.import_module("spreg.output")
    except ImportError as err:
        raise ImportError(
            'summary_style="spreg" needs spreg: pip install "torchspreg[spreg]"'
        ) from err


def spreg_output(**kwargs) -> None:
    """Build the summary with ``spreg.output.output``.

    spreg's stray ``print`` of the class name (#117) is swallowed.
    """
    out = _spreg_output().output
    with contextlib.redirect_stdout(io.StringIO()):
        out(**kwargs)


def get_summary_style() -> str:
    """Return the current summary style, ``"torchspreg"`` or ``"spreg"``."""
    return _style


def set_summary_style(style: str) -> _StyleContext:
    """Choose the layout of ``model.summary`` for the models fitted next.

    Call it to change the style for the session, or use it as a context
    manager to change it only for the fits inside the block. The style is
    applied when a model is fitted, so a fitted model keeps its summary.

    Parameters
    ----------
    style : {"torchspreg", "spreg"}
        ``"torchspreg"`` (default): torchspreg's summary report, built
        without spreg. ``"spreg"``: spreg's report, built by
        ``spreg.output.output``; needs ``pip install "torchspreg[spreg]"``.
        Models with spreg's legacy layout (``SUR``, ``ThreeSLS``,
        ``SURerrorML``, ``SURerrorGM``, ``SURlagIV``, ``GM_KKP``,
        ``Panel_FE_Lag``, ``Panel_FE_Error``) print torchspreg's copy of it
        in either style.

    Returns
    -------
    context manager
        On exit, restores the style that was set before the call.

    Raises
    ------
    ValueError
        If ``style`` is not one of :data:`SUMMARY_STYLES`.
    ImportError
        If ``style="spreg"`` and spreg is not installed.

    Examples
    --------
    >>> import torchspreg
    >>> torchspreg.get_summary_style()
    'torchspreg'
    >>> with torchspreg.set_summary_style("torchspreg"):
    ...     torchspreg.get_summary_style()
    'torchspreg'
    """
    global _style
    if style not in SUMMARY_STYLES:
        raise ValueError(
            f"summary style must be one of {SUMMARY_STYLES}, got {style!r}"
        )
    if style == "spreg":
        _spreg_output()
    prev, _style = _style, style
    return _StyleContext(prev)


class _StyleContext:
    """Restores the previous summary style on exit."""

    def __init__(self, prev: str) -> None:
        self._prev = prev

    def __enter__(self) -> _StyleContext:
        return self

    def __exit__(self, *exc) -> None:
        global _style
        _style = self._prev
