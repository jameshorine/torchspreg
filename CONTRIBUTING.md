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
2. Work on a branch off `main`. Open a pull request against `main`.
3. Every pull request must:
   - pass `pytest torchspreg` (CI runs Linux, macOS and Windows, oldest to
     development dependency versions);
   - pass `pre-commit run --all-files` (ruff lint and format);
   - add or update tests for new behaviour;
   - add or update numpydoc docstrings for public functions and classes.
4. Do not merge your own pull request; a maintainer reviews and merges it.

## Testing notes

- Results are validated against `spreg`. New estimators should include a test
  that compares with spreg (or another reference implementation) on a
  `libpysal.examples` dataset.
- Tests run with `-W error`. A warning from torchspreg is a failure; a known
  upstream warning goes in the `_FILTERS` list in `torchspreg/tests/conftest.py`
  with a comment.
- CI runs the fast suite only: correctness across operating systems and
  dependency sets. Performance and scale claims are proved by the benchmarks
  (`benchmarks/`, protocol in #2) on dedicated hardware, never by CI.
- Scale tests (for example n = 10^6) are marked `slow` and skipped by default.
  Run them with `pytest --runslow` (or `-m slow`) on a development machine:
  a new estimator's own slow tests before its PR, and the whole set before a
  release (results on the release issue). GitHub CI never runs them.
- Accelerator tests are marked `mps` or `cuda` and skip without the hardware.
  GitHub-hosted runners have no usable MPS or CUDA device, so run
  `pytest -m "mps or cuda"` locally before submitting device-specific changes.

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

A new spreg helper the facade calls goes in `REUSED` in
`torchspreg/_spreg_compat.py` with the parameters torchspreg passes, so that
`test_facade.py::test_spreg_helper_drift` catches a change in spreg. CI runs it
against the latest spreg release and spreg `main`. A helper reimplemented
instead (because spreg's version needs a libpysal `W` or densifies) goes in
your module's own `_REIMPLEMENTED` dict with the reason;
`_spreg_compat.REIMPLEMENTED` merges them and fails on a duplicate key.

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

Releases are cut by tagging `vX.Y.Z` on `main`. The `release.yml` workflow
builds the distributions, creates a GitHub release with generated notes, and
publishes to PyPI through trusted publishing. A conda-forge recipe
(staged-recipes) will follow the first PyPI release.
