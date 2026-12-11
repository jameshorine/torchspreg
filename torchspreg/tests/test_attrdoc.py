"""Docstring ``Attributes`` sections: the shared entries and their check (#250,
#251). The check itself runs on every model built in the suite (conftest)."""

import collections
import inspect

import pytest
from _attrcheck import assert_attributes_documented, model_classes

from torchspreg._attrdoc import (
    CONDITIONS,
    _entries,
    _sections,
    attributes,
    documented,
    is_conditional,
)
from torchspreg._attrglossary import GLOSSARY, OVERRIDES

MODELS = model_classes()


@pytest.mark.parametrize("cls", MODELS, ids=lambda c: c.__name__)
def test_one_attributes_section_without_repeats(cls):
    doc = inspect.cleandoc(cls.__doc__ or "")
    sections = [s for s in _sections(doc) if s[0] == "Attributes"]
    assert len(sections) == 1, f"{cls.__name__}: {len(sections)} Attributes sections"
    _, start, end = sections[0]
    names = [n for ns, _ in _entries(doc[start:end].split("\n", 2)[-1]) for n in ns]
    repeated = [n for n, c in collections.Counter(names).items() if c > 1]
    assert not repeated, f"{cls.__name__}: listed twice: {repeated}"


def test_every_shared_entry_is_used():
    used = set().union(*(documented(c) for c in MODELS))
    assert not sorted(set(GLOSSARY) - used)
    for name, (classes, _) in OVERRIDES.items():
        assert name in GLOSSARY
        assert set(classes) <= {c.__name__ for c in MODELS}


def test_conditions_are_marked():
    for text in CONDITIONS.values():
        assert is_conditional(text)
    assert is_conditional("x : float\n    Only with\n    ``spat_diag=True``.")
    assert is_conditional("x : float\n    Not\n    set when split.")
    assert not is_conditional("x : float\n    Residual variance.")


def _toy(doc):
    return type("Toy", (), {"__doc__": doc})


def test_attributes_appends_to_existing_section():
    cls = attributes("u n", spat_diag="lm_error")(
        _toy(
            """Toy.

            Attributes
            ----------
            betas : ndarray
                Written here.

            Examples
            --------
            >>> 1
            1
            """
        )
    )
    doc = documented(cls)
    assert list(doc) == ["betas", "u", "n", "lm_error"]
    assert doc["betas"].endswith("Written here.\n")
    assert doc["u"].startswith(f"u : {GLOSSARY['u'][0]}\n")
    assert is_conditional(doc["lm_error"]) and not is_conditional(doc["n"])
    assert cls.__doc__.index("lm_error") < cls.__doc__.index("Examples")


@pytest.mark.parametrize(
    ("doc", "before"),
    [
        (
            "Toy.\n\nParameters\n----------\na : int\n    A.\n\nNotes\n-----\nN.",
            "Notes",
        ),
        ("Toy.\n\nParameters\n----------\na : int\n    A.\n", None),
        (None, None),
    ],
)
def test_attributes_adds_a_section(doc, before):
    cls = attributes("n")(_toy(doc))
    assert list(documented(cls)) == ["n"]
    if before:
        assert cls.__doc__.index("Attributes") < cls.__doc__.index(before)


def test_attributes_uses_overrides_and_keeps_complete_docs():
    cls = type("ML_Error", (), {"__doc__": "Toy."})
    attributes("k")(cls)
    assert OVERRIDES["k"][1][1] in documented(cls)["k"]
    done = _toy("Toy.\n\nAttributes\n----------\nn : int\n    N.\n")
    assert attributes("n")(done).__doc__ == done.__doc__


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (("n n",), {}, "listed twice"),
        (("n",), {"spat_diag": "n"}, "listed twice"),
        ((), {"no_such_condition": "n"}, "unknown condition"),
    ],
)
def test_attributes_rejects_bad_lists(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        attributes(*args, **kwargs)


def test_attributes_rejects_unknown_names_and_hidden_conditions():
    with pytest.raises(KeyError, match="GLOSSARY"):
        attributes("not_an_attribute")(_toy("Toy."))
    written = _toy("Toy.\n\nAttributes\n----------\nn : int\n    N.\n")
    with pytest.raises(ValueError, match="state the condition"):
        attributes(spat_diag="n")(written)


class _Fit:
    """Toy fit.

    Attributes
    ----------
    n : int
        Observations.
    lm_error : tuple
        LM test. Only with ``spat_diag=True``.
    _trace : list
        Private, not checked.
    """

    def __init__(self, **attrs):
        self.__dict__.update(attrs)

    def method(self):  # callables are not attributes
        return self


def test_check_passes_and_allows_conditional_absence():
    assert_attributes_documented(_Fit(n=3))
    assert_attributes_documented(_Fit(n=3, lm_error=(1.0, 0.5)))


def test_check_fails_on_undocumented_attribute():
    with pytest.raises(AssertionError, match=r"missing from the docstring: \['u'\]"):
        assert_attributes_documented(_Fit(n=3, u=0))


def test_check_fails_on_documented_attribute_never_set():
    with pytest.raises(AssertionError, match=r"not set .*\['n'\]"):
        assert_attributes_documented(_Fit())


class _WithProperty(_Fit):
    """Toy fit.

    Attributes
    ----------
    n : int
        Observations.
    """

    @property
    def vm(self):
        """Documented on the API page as a property."""
        return 1


def test_check_accepts_documented_properties():
    assert_attributes_documented(_WithProperty(n=3))


# -- fit records behind ``torch_fit`` (#254) ----------------------------------
_FITS = [
    "models.MLFit",
    "ols.OLSFit",
    "regimes.RegimeOLSFit",
    "twosls.TSLSFit",
    "twosls_regimes.RegimeTSLSFit",
    "probit.ProbitFit",
    "nslx.NSLXFit",
    "error_sp.GMFit",
    "panel.PanelFit",
    "panel_gm.KKPFit",
]


@pytest.mark.parametrize("path", _FITS)
def test_fit_record_fields_documented(path):
    import dataclasses
    import importlib

    module, name = path.split(".")
    cls = getattr(importlib.import_module(f"torchspreg.{module}"), name)
    fields = {f.name for f in dataclasses.fields(cls)}
    missing = sorted(fields - set(documented(cls)))
    assert not missing, f"{name}: fields missing from the docstring: {missing}"
