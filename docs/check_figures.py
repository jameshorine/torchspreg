"""Fail the docs build on a missing or broken figure (#195).

Usage: python docs/check_figures.py [docs/build/html]

Two checks on the built site:

1. Each page shows exactly the number of figures listed in ``EXPECTED``
   (``<img>`` inside the page's article; a multi-panel figure counts once).
   Pages not listed must show none. A figure added or removed on purpose
   means updating ``EXPECTED`` in the same PR.
2. Every ``<img src>`` on every page resolves to a non-empty file in the
   build. External images (http, https) and inline data are not fetched.

A plotting cell that raises already fails the build
(``nb_execution_raise_on_error`` in ``conf.py``). Standard library only.
"""

from __future__ import annotations

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

#: figures per page, by path in the built site
EXPECTED = {
    "benchmarks/design.html": 1,
    "benchmarks/results.html": 3,
    "user-guide/california.html": 1,
    "user-guide/differentiable.html": 1,
    "user-guide/durbin.html": 1,
    "user-guide/gmm.html": 2,
    "user-guide/mess.html": 1,
    "user-guide/ols.html": 2,
    "user-guide/panels.html": 1,
    "user-guide/quickstart.html": 1,
    "user-guide/raster.html": 1,
    "user-guide/regimes.html": 1,
    "user-guide/results.html": 1,
    "user-guide/simulation.html": 2,
    "user-guide/spatial-did.html": 2,
    "user-guide/spsearch.html": 1,
    "user-guide/sur.html": 2,
    "user-guide/sur_error.html": 1,
    "user-guide/sur_lag.html": 1,
    "user-guide/tutorial-panels.html": 1,
    "user-guide/tutorial-raster.html": 2,
    "user-guide/tutorial-regimes.html": 2,
    "user-guide/tutorial-spatial-ml.html": 12,
    "user-guide/tutorial.html": 1,
}


class _Images(HTMLParser):
    """Collect ``<img src>`` values, noting which sit inside ``<article>``."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.srcs: list[tuple[str, bool]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.depth += 1
        elif tag == "img":
            self.srcs.append((dict(attrs).get("src") or "", self.depth > 0))

    def handle_endtag(self, tag):
        if tag == "article" and self.depth:
            self.depth -= 1


def _local(src: str) -> bool:
    return urlsplit(src).scheme not in ("http", "https", "data")


def check(root: Path) -> list[str]:
    """Return one message per problem found in the built site at ``root``."""
    problems = []
    seen = set()
    for page in sorted(root.rglob("*.html")):
        rel = page.relative_to(root).as_posix()
        parser = _Images()
        parser.feed(page.read_text(encoding="utf-8"))
        figures = sum(inside for _, inside in parser.srcs)
        want = EXPECTED.get(rel, 0)
        seen.add(rel)
        if figures != want:
            problems.append(f"{rel}: {figures} figures, expected {want}")
        for src, _ in parser.srcs:
            if not src:
                problems.append(f"{rel}: <img> without src")
            elif _local(src):
                target = (page.parent / unquote(urlsplit(src).path)).resolve()
                if not target.is_file() or target.stat().st_size == 0:
                    problems.append(f"{rel}: missing or empty image {src}")
    problems += [f"{rel}: page not built" for rel in EXPECTED if rel not in seen]
    return problems


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else "docs/build/html")
    if not root.is_dir():
        print(f"no built site at {root}")
        return 1
    problems = check(root)
    for p in problems:
        print(p)
    n, pages = sum(EXPECTED.values()), len(EXPECTED)
    print(f"figure check: {len(problems)} problems; {n} figures on {pages} pages")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
