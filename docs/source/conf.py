"""Sphinx configuration for torchspreg (modelled on pysal/spml)."""

import contextlib
import os
import re
import sys
from pathlib import Path

import yaml
from sphinx.errors import ConfigError, ExtensionError

sys.path.insert(0, os.path.abspath("../.."))

import torchspreg  # noqa: E402

HERE = Path(__file__).resolve().parent

# notebook kernels inherit this, so docs pages can ``import figstyle`` (#190)
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(HERE), os.environ.get("PYTHONPATH")])
)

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
bibtex_reference_style = "author_year"

nb_execution_mode = "cache"
nb_execution_timeout = 600
nb_execution_raise_on_error = True
nb_execution_show_tb = "CI" in os.environ  # tracebacks in CI logs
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
html_css_files = ["outputs.css"]  # model summaries fit without scrolling (#199)
# copied as is to the site root: redirects for moved pages (#155)
html_extra_path = ["_extra"]
html_title = f"torchspreg {version}"

# linkcheck: known false positives
linkcheck_anchors_ignore_for_url = [r"https://docs\.pytorch\.org/.*"]  # JS anchors
# Publishers that return 403 to bots (Taylor & Francis, Chicago, Oxford, Wiley,
# SIAM, SAGE, CRC, JSTOR); these DOIs were checked against Crossref (#114).
linkcheck_ignore = [
    r"https://doi\.org/10\.(1080|1086|1093|1111|1137|1177|1201|2307)/.*"
]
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


def _bib_files():
    """One BibTeX file per entry, ``_static/bib/<key>.bib``; keys must be unique."""
    files = sorted((HERE / "_static" / "bib").glob("*.bib"))
    seen = {}
    for path in files:
        keys = re.findall(r"(?m)^@\w+\{([^,\s]+),", path.read_text())
        if keys != [path.stem]:
            raise ConfigError(f"{path.name} must hold one entry, keyed {path.stem!r}")
        if path.stem.lower() in seen:
            raise ConfigError(f"duplicate BibTeX key in {seen[path.stem.lower()]}")
        seen[path.stem.lower()] = path.name
    return [path.relative_to(HERE).as_posix() for path in files]


bibtex_bibfiles = _bib_files()

# The API index and the user-guide index are generated from the pages, so a
# new page needs no edit to a shared file: each api/*.rst starts with an
# ``:order:`` field, each guide page has ``guide:`` front matter, and each
# tutorial has ``tutorial:`` front matter (listed in tutorials.md).
API_MARKER = re.compile(r"(?m)^\.\. api-pages:.*(\n   .*)*")
GUIDE_MARKER = re.compile(r"(?m)^% guide-pages:.*(\n%.*)*")
TUTORIAL_MARKER = re.compile(r"(?m)^% tutorial-pages:.*(\n%.*)*")


def _api_index():
    pages = []
    for path in (HERE / "api").glob("*.rst"):
        m = re.match(r":order: (\d+)\n", path.read_text())
        if not m:
            raise ExtensionError(f"api/{path.name} must start with ':order: <n>'")
        pages.append((int(m.group(1)), path.stem))
    entries = "".join(f"   api/{stem}\n" for _, stem in sorted(pages))
    return f".. toctree::\n   :maxdepth: 1\n\n{entries}"


def _front_matter(path, key, fields):
    """Return the ``key:`` block of a page's front matter, or None."""
    text = path.read_text()
    if not text.startswith("---\n"):
        return None
    meta = yaml.safe_load(text.split("---\n", 2)[1]).get(key)
    if meta is None:
        return None
    missing = [f for f in fields if f not in meta]
    if missing:
        msg = f"{path.relative_to(HERE)}: {key}.{missing[0]} missing"
        raise ExtensionError(msg)
    return meta


def _guide_index():
    pages = []
    for path in (HERE / "user-guide").glob("*.md"):
        meta = _front_matter(path, "guide", ("order", "group", "summary"))
        if meta is not None:  # tutorials and quickstart sit under "Get started"
            pages.append((meta["order"], path.stem, meta["group"], meta["summary"]))
    pages.sort()
    groups = {}
    for order, _, group, _ in pages:
        groups.setdefault(group, order)  # a group sits at its first page's order
    out = ["```{toctree}", ":hidden:", ""]
    for group in sorted(groups, key=groups.get):
        out += [p[1] for p in pages if p[2] == group]
    out += ["```"]
    for group in sorted(groups, key=groups.get):
        out += ["", f"## {group}", "", "| Page | Covers |", "|---|---|"]
        out += [f"| {{doc}}`{p[1]}` | {p[3]} |" for p in pages if p[2] == group]
    return "\n".join(out) + "\n"


def _tutorial_index():
    pages = []
    for path in (HERE / "user-guide").glob("*.md"):
        meta = _front_matter(path, "tutorial", ("order", "summary"))
        if meta is not None:
            pages.append((meta["order"], f"user-guide/{path.stem}", meta["summary"]))
    pages.sort()
    out = ["```{toctree}", ":hidden:", "", *(p[1] for p in pages), "```", ""]
    out += ["| Tutorial | Question |", "|---|---|"]
    out += [f"| {{doc}}`{p[1]}` | {p[2]} |" for p in pages]
    return "\n".join(out) + "\n"


def _fill_indexes(app, docname, source):  # noqa: ARG001
    if docname == "api":
        source[0] = API_MARKER.sub(lambda _: _api_index(), source[0])
    elif docname == "user-guide/index":
        source[0] = GUIDE_MARKER.sub(lambda _: _guide_index(), source[0])
    elif docname == "tutorials":
        source[0] = TUTORIAL_MARKER.sub(lambda _: _tutorial_index(), source[0])


def _always_reread_indexes(app, env, added, changed, removed):  # noqa: ARG001
    return ["api", "user-guide/index", "tutorials"]


def setup(app):
    app.connect("autodoc-process-bases", _public_bases)
    app.connect("source-read", _fill_indexes)
    app.connect("env-get-outdated", _always_reread_indexes)
