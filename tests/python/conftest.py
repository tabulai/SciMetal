import os
import pathlib
import sys

import pytest

# Run against the source tree unless explicitly testing an installed package/wheel.
if not os.environ.get("SCIMETAL_TEST_INSTALLED"):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

import scimetal  # noqa: E402

# These tests reach the native code with small arrays; by default SciMetal
# would hand those to SciPy.
scimetal.set_small_inputs("native")


@pytest.fixture
def single_sums(monkeypatch):
    """Under 'auto' the linear filters compute in single precision whenever they may, not only where that is faster."""
    monkeypatch.setenv("SCIMETAL_SUMS", "single")
