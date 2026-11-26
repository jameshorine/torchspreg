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
  upstream warning goes in the `filterwarnings` list in `pyproject.toml` with a
  comment.
- Accelerator tests are marked `mps` or `cuda` and skip without the hardware.
  GitHub-hosted runners have no usable MPS or CUDA device, so run
  `pytest -m "mps or cuda"` locally before submitting device-specific changes.

## Dependency policy

torchspreg follows [SPEC 0](https://scientific-python.org/specs/spec-0000/)
for minimum supported versions of Python and core dependencies. The floors are
pinned in `ci/313-oldest.yaml`.

## Releases

Releases are cut by tagging `vX.Y.Z` on `main`. The `release.yml` workflow
builds the distributions, creates a GitHub release with generated notes, and
publishes to PyPI through trusted publishing. A conda-forge recipe
(staged-recipes) will follow the first PyPI release.
