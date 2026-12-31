# Contributing to torchspreg

Contributions are welcome! torchspreg follows the conventions of the
[PySAL](https://pysal.org) federation and the
[PySAL code of conduct](https://github.com/pysal/governance/blob/main/conduct/code_of_conduct.rst).

## Development environment

```bash
git clone https://github.com/jameshorine/torchspreg.git
cd torchspreg
conda env create -f environment.yml      # or: pip install -e ".[dev]"
conda activate torchspreg
pip install -e . --no-deps
pre-commit install
```

## Workflow

1. Open an issue describing the bug or enhancement.
2. Work on a branch off `dev`, named after the issue, and open a pull request
   into `dev` that references it.
3. Every pull request must:
   - pass `pytest torchspreg` (CI runs Linux, macOS and Windows, oldest to
     development dependency versions);
   - pass `pre-commit run --all-files` (ruff lint and format);
   - add or update tests for new behaviour;
   - add or update numpydoc docstrings for public functions and classes.
4. Do not merge your own pull request; a maintainer reviews and merges it.
5. End the PR title with its issue numbers, e.g. `Docs: glossary (#186)` (checked
   on PRs into `dev` and `work`).

### Branches

| Branch | Role | Gate |
|---|---|---|
| `feat/N-slug`, `fix/N-slug`, `docs/N-slug`, `ci/N-slug`, `chore/N-slug` | Work on issue N; deleted by hand after merge | Test suite locally |
| `work` | Collects small PRs, cut from `dev`; one larger PR takes them into `dev` | PR title and workflow checks only; run the test suite and pre-commit locally |
| `dev` | Integration | PR, branch up to date, required checks: ruff-clean code, the test suite on 6 CI jobs, the docs build |
| `main` | Releases; promoted from `dev` by a merge commit (never squash) | Same checks; merge commits only |
| `gh-pages` | Built docs | Written by the docs workflow |

The full CI (test matrix and docs build) runs for PRs into `dev` and `main`, not
into `work`. After `work` is merged into `dev`, merge `dev` back into `work`.

### Docs site

| URL | Shows | Updates |
|---|---|---|
| `/` | redirects to `/stable/` | — |
| `/stable/` | the latest release | when a `vX.Y.Z` tag is pushed |
| `/vX.Y.Z/` | that release, frozen | when that tag is pushed |
| `/dev/` | the `dev` branch | about 6 minutes after a merge into `dev` |

Pull requests build the docs as a check but publish nothing (#163).
A deploy replaces its folders, so a removed page disappears; a moved page with
known inbound links gets a redirect file in `docs/source/_extra/` (#155).

### Figures

Every docs figure uses [`docs/source/figstyle.py`](docs/source/figstyle.py) (#190):

```python
import figstyle

figstyle.use()  # fonts, colours, 2x output
figstyle.choropleth(gdf, "HR90", label="Homicides per 100,000")
```

| Helper | For |
|---|---|
| `choropleth` | a magnitude, in classes on the blue scale (polygons or points) |
| `diverging_map` | signed values (residuals), blue ↔ gray ↔ red |
| `category_map` | up to 3 named categories |
| `facet_categories` | more than 3 categories: one small map each |
| `raster` | a grid (`signed=True` for values around zero); `colorbar_for` shares one bar |
| `coefficients` | estimates with 95% intervals, up to 3 models |

Label categories by name, never by code. Figures need no network at build time.

The docs check fails on a missing or broken figure (#195): a plotting cell that
raises fails the build, and [`docs/check_figures.py`](docs/check_figures.py)
compares each page's figure count with its `EXPECTED` list and checks that every
image resolves. Adding or removing a figure means updating `EXPECTED` in the same
PR. Run it locally after `make -C docs html`:
`python docs/check_figures.py docs/build/html`.

### Tables

pandas tables pick up the theme's table style from `_static/outputs.css` (#209). `figstyle.use()` sets 4 significant digits and thousands separators, so new tables need no `.round()`.

- Show p-values with `figstyle.with_p(df, "p")`: floating-point zeros read `< 1e-16`, not `0`.
- Label rows and columns by name, not by code (`robust LM lag`, not `rlm_lag`; no 0..n row index).
- Regression reports (`print(model.summary)`) stay as fixed-width text.

### Jargon

Link each term's first use on a page to the glossary (`docs/source/glossary.md`, #186): {term}`raster`, or {term}`spatial lag <spatial lag model>` when the wording differs. Readers arrive at any page, so every page links its own first uses. Add new terms to the glossary. Where a term carries the argument, also define it in place (one line or the equation).

Hotfix: `fix/N-slug` from `main`, PR into `main`, tag, then merge `main` back
into `dev`. GitHub does not delete merged branches automatically, because
that would delete `dev` when it is promoted (#150). Scale and performance claims are proved by `benchmarks/` on
dedicated hardware, not by CI.

## Testing notes

- Results are validated against `spreg`. New estimators should include a test
  that compares with spreg (or another reference implementation) on a
  `libpysal.examples` dataset.
- The suite also runs without spreg (CI `314-min`). There a stub
  (`torchspreg/tests/_nospreg.py`) stands in for spreg: the modules import,
  and a test skips at its first use of a spreg name. Tests that do not touch
  spreg still run, so do not import spreg inside fixtures shared by tests
  that do not need it.
- Every model built in a test is checked against its class docstring (#250,
  #251): each public attribute must be in the numpydoc `Attributes` section,
  and each listed attribute must be set unless its text says when it is not
  ("Only with ...", "Not set when ..."). Write model-specific entries in the
  docstring; for attributes that mean the same everywhere, add the name to
  the class's `@attributes(...)` decorator, which takes the text from
  `torchspreg/_attrglossary.py` (add new names there) and the condition from
  `CONDITIONS` in `torchspreg/_attrdoc.py`.
- Tests run with `-W error`. A warning from torchspreg is a failure; a known
  upstream warning goes in the `_FILTERS` list in `torchspreg/tests/conftest.py`
  with a comment.
- CI runs the test suite: correctness across operating systems and
  dependency sets, at small n. Budget: the "run tests" step stays under 5
  minutes on Linux `314-latest`; each job's log ends with its 20 slowest
  tests (`--durations=20`). A test over 20 s there gets a smaller n or fewer
  parameters, moves to `benchmarks/` if it is a scale check, or says in its
  docstring why it cannot.
- Remote `libpysal.examples` data (NCOVR, chicagoSDOH) comes from
  `_utils.example_path`: downloaded locally if needed, fetched by CI's "fetch
  example data" step, where missing data fails instead of skipping.
- Scale checks (n = 10^6 and up: no n x n object, memory bounds, recovery)
  are benchmarks in `benchmarks/scale` (`pytest benchmarks/scale`), never
  tests. Run them on dedicated hardware (protocol #2) before a release and
  when operators, log-determinant methods or solvers change; post the results
  on the release issue. GitHub CI never runs them.
- The benchmark engine has unit tests at n ≤ 10⁴
  (`pytest benchmarks/engine/tests`); CI runs them. They check the engine's
  code and are not benchmarks.
- Accelerator tests are marked `mps` or `cuda` and skip without the hardware.
  GitHub-hosted runners have no usable MPS or CUDA device, so run
  `pytest -m "mps or cuda"` locally before submitting device-specific changes.

### Tolerances

CI compares with spreg on Accelerate (macOS), MKL (Linux, Windows) and
OpenBLAS, which round differently. Comparisons with spreg use the constants
in `torchspreg/tests/_parity.py`, not literals (internal identities, float32
devices, stochastic estimators and published values keep their own, with a
reason):

| Result | Tolerance | Constant |
|---|---|---|
| Closed form (OLS, 2SLS, exact traces) | rtol 1e-8 | `CLOSED_RTOL`, `CLOSED`, `closed=True` |
| Iterative (bounded search, Brent, L-BFGS-B, GM moments) | rtol 1e-5 (a coefficient near 0: 1e-5 standard errors); rho, lambda 1e-5 absolute | `ITER_RTOL`, `ITER`, `ITER_PARAM` |
| Flat directions (error models with SLX lags, GM RE variance components) | rtol 1e-4 | `FLAT_RTOL` |
| Per-observation vectors from iterative fits | atol 1e-5 x max \|reference\| | `ITER_VEC` |
| Other attributes of iterative fits | arrays as per-observation vectors; (statistic, p) tests with p as the statistic | `FALLBACK_TOL` |
| Log-likelihood at an iterative optimum | rtol 1e-7 | `LOGLL` |
| Tiny p-values | compare the statistic, not p | `assert_p_close`, `P_ATOL` for spreg's `1 - cdf` |
| spreg exceptions on near-singular matrices | never asserted (platform dependent) | |

A wider tolerance needs a measured reason in a comment next to it; never widen
one to hide a real difference.

## Adding an estimator

A spreg-compatible estimator is a subclass of `torchspreg._facade.SpregFacade`
that writes only its fit; `torchspreg/ml_lag.py` is the reference example.

1. Use the spreg class name and `title`, and accept spreg's arguments plus
   `device`, `dtype` and any torch-only options. spreg's summary branches on
   the class name (`OLS` gets t statistics and R-squared, other models z
   statistics and a pseudo R-squared).
2. Call `self._check_data(y, x, yend, q, name_y=..., ...)` for spreg's input
   checks and names, then `self._set_weights(w, name_w, device=..., dtype=...)`
   for a `WeightsOperator` (never densified).
3. Fit on the torch core. Return n-length arrays to NumPy float64 once; keep
   nothing `n x n`.
4. Store the results with `self._set_fit(fit, op, betas=..., u=..., ...)`
   (this also sets `torch_fit`, `device` and `dtype`), append the
   model-specific names and call `self._set_output(names, var_types)`.
5. Build `other_top` from the base helpers (`_ml_top`, `_spatial_pr2`,
   `_impacts`, ...) and finish with `self._summarize(vm=vm, latex=latex)`.
6. Test parity with `assert_spreg_parity` from `torchspreg/tests/_parity.py`:
   it compares every public attribute, the summary text and the `output`
   table with the spreg class on `libpysal.examples` data.

spreg is optional (#82): it is the `[spreg]` extra, and the `tests` extra
includes it. torchspreg runs spreg only for `set_summary_style("spreg")`
(`torchspreg/_style.py`, imported lazily); otherwise import spreg only in
`torchspreg/tests` and `benchmarks/`. The facades use torchspreg's own
counterparts of spreg's helpers: input checks and names in
`torchspreg/_user.py`, the summary report (spreg's layout, character for
character) in `torchspreg/_output.py`. Every test compares each summary with
the text spreg's own `output` builds for the same model (the
`_spreg_exact_report` fixture in `conftest.py`). A spreg helper your estimator
replaces goes in your module's own `_REIMPLEMENTED` dict with how torchspreg
does it; `_spreg_compat.REIMPLEMENTED` merges them and fails on a duplicate
key.

### Files a new estimator adds

Parallel PRs into `dev` should touch only their own files. Do not edit shared
lists: `_spreg_compat.py`, `test_facade.py`, `docs/source/api.rst` and
`docs/source/user-guide/index.md` and `docs/source/tutorials.md` are filled automatically.

| Add | Where |
|---|---|
| module with `_REIMPLEMENTED` | `torchspreg/<module>.py` |
| exports | `torchspreg/__init__.py`, one name per line (`ruff check --fix` sorts) |
| tests | `torchspreg/tests/test_<module>.py` |
| API page, starting with `:order: <n>` | `docs/source/api/<family>.rst` |
| guide page with `guide:` front matter (`group`, `order`, `summary`) | `docs/source/user-guide/<page>.md` |
| tutorial with `tutorial:` front matter (`order`, `summary`) | `docs/source/user-guide/tutorial-<topic>.md` |
| one file per citation | `docs/source/_static/bib/<key>.bib` |

`order` sets the position in the generated index; pick a free number between
the neighbours. A guide page joins an existing `group` or starts a new one.
`__init__.py` merges with `merge=union` (`.gitattributes`), so exports added
next to each other by two PRs both survive a local merge.

## Dependency policy

torchspreg follows [SPEC 0](https://scientific-python.org/specs/spec-0000/)
for minimum supported versions of Python and core dependencies. The floors are
pinned in `ci/313-oldest.yaml`.

## Releases

Releases are cut by tagging `vX.Y.Z` on `main` by hand, after `dev` is
promoted and CI on `main` is green. The `release.yml` workflow
builds the distributions, checks that `CITATION.cff` has the tag's version and
date, waits for the owner to approve the `pypi` environment (Review deployments
on the run, #108), publishes to PyPI through trusted publishing, and creates a GitHub
release with generated notes (or attaches the files to a release already
published from GitHub's Releases page, #183). A conda-forge recipe
(staged-recipes) will follow the first PyPI release.

Merge every release-prep PR (`CITATION.cff` version and date) into `dev`
before opening the promotion PR (#184).

After tagging, merge `main` into `dev` (a PR from a branch off `dev`), so
`dev`'s version counts from the new tag.
