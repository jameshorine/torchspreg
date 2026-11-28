"""Sphinx configuration for torchspreg (modelled on pysal/spml)."""

import contextlib
import os
import sys

sys.path.insert(0, os.path.abspath("../.."))

import torchspreg  # noqa: E402

project = "torchspreg"
author = "James Horine"
copyright = "2026, James Horine"  # noqa: A001
release = getattr(torchspreg, "__version__", "dev")
version = release.split("+")[0]

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
    "myst_nb",
]
with contextlib.suppress(ImportError):
    import sphinx_immaterial  # noqa: F401

    extensions.append("sphinx_immaterial")

autosummary_generate = True
autodoc_typehints = "none"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
bibtex_bibfiles = ["_static/references.bib"]
bibtex_reference_style = "author_year"

nb_execution_mode = "cache"
nb_execution_timeout = 600
nb_execution_raise_on_error = True
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]

# numpydoc "shape (n, k)" types make napoleon emit ambiguous references to the
# ``n`` attributes of several classes; they are not meant as links.
suppress_warnings = ["ref.python"]

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints", "jupyter_execute"]
source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "libpysal": ("https://pysal.org/libpysal/stable/", None),
    "spreg": ("https://pysal.org/spreg/", None),
}

if "sphinx_immaterial" in extensions:
    html_theme = "sphinx_immaterial"
    html_theme_options = {
        # DOCS_DIR is set by build_docs.yml: "dev" or the tag (e.g. "v0.1.0")
        "site_url": "https://jameshorine.github.io/torchspreg/"
        f"{os.environ.get('DOCS_DIR', 'dev')}/",
        "repo_url": "https://github.com/jameshorine/torchspreg",
        "repo_name": "torchspreg",
        "edit_uri": "blob/main/docs/source",
        "features": [
            "navigation.tabs",
            "navigation.sections",
            "navigation.top",
            "navigation.footer",
            "toc.follow",
            "toc.sticky",
            "search.highlight",
        ],
        "palette": [
            {
                "media": "(prefers-color-scheme: light)",
                "scheme": "default",
                "toggle": {"icon": "material/weather-night", "name": "Dark mode"},
            },
            {
                "media": "(prefers-color-scheme: dark)",
                "scheme": "slate",
                "toggle": {"icon": "material/weather-sunny", "name": "Light mode"},
            },
        ],
    }
else:  # pragma: no cover - fallback for minimal environments
    html_theme = "alabaster"
html_static_path = ["_static"]
html_title = f"torchspreg {version}"

# linkcheck: known false positives
linkcheck_anchors_ignore_for_url = [r"https://docs\.pytorch\.org/.*"]  # JS anchors
linkcheck_ignore = [r"https://doi\.org/10\.1080/.*"]  # tandfonline returns 403 to bots
linkcheck_timeout = 60  # lib.stat.cmu.edu is slow at times


def _public_bases(app, name, obj, options, bases):  # noqa: ARG001
    """Show public bases only: expand private ones, drop spreg mixins."""

    def expand(cls):
        if cls.__name__.startswith("_"):
            return [b for p in cls.__bases__ for b in expand(p)]
        if cls.__module__.split(".")[0] == "spreg":
            return []
        return [cls]

    public = [b for c in bases for b in expand(c) if b is not object]
    bases[:] = public or [object]


def setup(app):
    app.connect("autodoc-process-bases", _public_bases)
