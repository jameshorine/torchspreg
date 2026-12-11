"""Shared ``Attributes`` entries for the model docstrings (#250).

Most model attributes (``n``, ``betas``, ``u``, ``name_x``, ...) mean the same
in every model, as in spreg. Their descriptions live once, in
:data:`torchspreg._attrglossary.GLOSSARY`; :func:`attributes` appends them to a
class docstring's numpydoc ``Attributes`` section. Entries written in the
docstring itself win, so model-specific wording stays next to the code.

An attribute that a fit does not always set carries a condition, a sentence
starting with "Only" or "Not set" (see :data:`CONDITIONS`). The test suite
checks every fit against its class docstring: each public attribute must be
listed, and each listed attribute must be set unless it has a condition.
"""

from __future__ import annotations

import inspect
import re
import textwrap

from ._attrglossary import GLOSSARY, OVERRIDES

__all__ = ["CONDITIONS", "attributes", "documented", "is_conditional"]

_SPLIT = "the regimes are fitted separately (``regime_err_sep`` or ``regime_lag_sep``)"

CONDITIONS = {
    "sep": f"Not set when {_SPLIT}; see ``multi``.",
    "multi": f"Only when {_SPLIT}.",
    "regimes": "Only with ``regimes``.",
    "nonspat_diag": "Only with ``nonspat_diag=True``.",
    "spat_diag": "Only with ``spat_diag=True``.",
    "moran": "Only with ``spat_diag=True`` and ``moran=True``.",
    "white": "Only with ``nonspat_diag=True`` and ``white_test=True``.",
    "slx_lm": "Only with ``spat_diag=True`` and without ``slx_lags``.",
    "cfh": (
        "Only with ``spat_diag=True``, ``slx_lags=1``, ``slx_vars='All'`` "
        "and no other endogenous variables."
    ),
    "impacts": "Only when ``spat_impacts`` is not None.",
    "slx": "Only with ``slx_lags > 0``.",
    "add_wy": "Only with ``add_wy=True``.",
    "dispatch": "Only for the estimators that set it (this class dispatches).",
    "warning": "Only when the fit issues a warning.",
    "options": "Only for some combinations of options, as in spreg.",
    "ihess": "Only when the optimizer returns an inverse Hessian.",
    "bigyend": "Only with ``bigyend``.",
    "bigq": "Only with ``bigq``.",
    "chow": (
        "Only when the summary prints the Chow block; as in spreg, the block is "
        "left out for some ``cols2regi`` and ``constant_regi`` combinations."
    ),
}

_HEADER = re.compile(r"^(\S[^\n]*)\n(-{3,})$", re.M)
_CONDITIONAL = re.compile(r"\b(Only|Not set)\b")
_ORDER = ("Methods", "See Also", "Notes", "References", "Examples")
_WIDTH = 79


def _sections(doc: str) -> list[tuple[str, int, int]]:
    """``(title, start, end)`` of each numpydoc section; start is the title."""
    heads = [(m.group(1).strip(), m.start()) for m in _HEADER.finditer(doc)]
    ends = [s for _, s in heads[1:]] + [len(doc)] * bool(heads)
    return [(t, s, e) for (t, s), e in zip(heads, ends, strict=True)]


def _entries(body: str) -> list[tuple[list[str], str]]:
    """``(names, text)`` of each entry in a section body (after the rule)."""
    out: list[tuple[list[str], str]] = []
    for line in body.splitlines():
        if line and not line[0].isspace():
            names = [n.strip() for n in line.split(":")[0].split(",")]
            out.append((names, line + "\n"))
        elif out:
            out[-1] = (out[-1][0], out[-1][1] + line + "\n")
    return out


def documented(cls) -> dict[str, str]:
    """Names listed in the ``Attributes`` section of ``cls`` and their text."""
    doc = inspect.cleandoc(cls.__doc__ or "")
    for title, start, end in _sections(doc):
        if title == "Attributes":
            body = doc[start:end].split("\n", 2)[-1]  # drop title and rule
            return {n: text for names, text in _entries(body) for n in names}
    return {}


def is_conditional(text: str) -> bool:
    """Whether an entry's text says the attribute is not always set."""
    return bool(_CONDITIONAL.search(" ".join(text.split())))


def _entry(name: str, cond: str | None, owner: str) -> str:
    override = OVERRIDES.get(name)
    try:
        if override and owner in override[0]:
            typ, desc = override[1]
        else:
            typ, desc = GLOSSARY[name]
    except KeyError:
        msg = f"no shared description for attribute {name!r}; add it to GLOSSARY"
        raise KeyError(msg) from None
    if cond:
        desc = f"{desc} {CONDITIONS.get(cond, cond)}"
    body = textwrap.fill(desc, _WIDTH, initial_indent="    ", subsequent_indent="    ")
    return f"{name} : {typ}\n{body}\n"


def attributes(names: str = "", /, **conditional: str):
    """Class decorator: complete the ``Attributes`` section of the docstring.

    Parameters
    ----------
    names : str
        Whitespace-separated attributes the fit always sets.
    **conditional : str
        Condition key (of :data:`CONDITIONS`) mapped to whitespace-separated
        attributes set only under that condition.

    Names already listed in the docstring keep their entry; listing one of
    them under a condition is an error (state the condition in the entry).
    """
    plain = names.split()
    cond = {n: key for key, group in conditional.items() for n in group.split()}
    for key in conditional:
        if key not in CONDITIONS and not is_conditional(key):
            raise ValueError(f"unknown condition {key!r}")
    dup = set(plain) & set(cond)
    if dup or len(plain) != len(set(plain)):
        raise ValueError(f"attributes listed twice: {sorted(dup) or plain}")

    def decorate(cls):
        doc = inspect.cleandoc(cls.__doc__ or "") + "\n"
        have = documented(cls)
        clash = sorted(set(cond) & set(have))
        if clash:
            msg = f"{cls.__name__}: state the condition in the entry of {clash}"
            raise ValueError(msg)
        new = "".join(
            _entry(n, cond.get(n), cls.__name__)
            for n in [*plain, *cond]
            if n not in have
        )
        if not new:
            return cls
        sections = _sections(doc)
        attr = [s for s in sections if s[0] == "Attributes"]
        if attr:
            _, _, end = attr[0]
            head, tail = doc[:end].rstrip("\n") + "\n", doc[end:]
            doc = head + new + ("\n" + tail if tail else "")
        else:
            later = [s for s in sections if s[0] in _ORDER]
            block = "Attributes\n----------\n" + new
            if later:
                at = later[0][1]
                doc = doc[:at] + block + "\n" + doc[at:]
            else:
                doc = doc + "\n" + block
        cls.__doc__ = doc
        return cls

    return decorate
