"""Scale benchmarks: run with ``pytest benchmarks/scale`` on dedicated hardware.

Shares the test suite's helpers (``_utils``, ``_parity``), markers, warning
filters and fixtures.
"""

import importlib.util
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parents[2] / "torchspreg" / "tests"
sys.path.insert(0, str(TESTS))

_spec = importlib.util.spec_from_file_location("_suite_conftest", TESTS / "conftest.py")
_suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_suite)

pytest_configure = _suite.pytest_configure
quiet_precision = _suite.quiet_precision
