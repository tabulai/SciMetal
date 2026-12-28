"""SciPy's own filter tests, run against the native routes (the oracle).

The oracle (tests/oracle/scimetal_oracle.py) runs in a subprocess under both
configurations, so the ordinary test suite fails if SciPy's suite stops passing
in strict mode, if the native routes stop being exercised, or if the GPU route
starts failing tests other than the ones float32 arithmetic is known to fail.
"""
import os
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
FILTER_FUNCTIONS = (
    "convolve", "convolve1d", "correlate", "correlate1d", "gaussian_filter", "gaussian_filter1d",
    "gaussian_gradient_magnitude", "gaussian_laplace", "laplace", "maximum_filter", "maximum_filter1d",
    "median_filter", "minimum_filter", "minimum_filter1d", "percentile_filter", "prewitt", "rank_filter",
    "sobel", "uniform_filter", "uniform_filter1d",
)
MORPHOLOGY_FUNCTIONS = (
    "black_tophat", "grey_closing", "grey_dilation", "grey_erosion", "grey_opening",
    "morphological_gradient", "morphological_laplace", "white_tophat",
)
FUNCTIONS = FILTER_FUNCTIONS


def run_oracle_module(module, *args, **settings):
    """Run one of SciPy's ndimage test modules with the native routes patched in.

    Returns pytest's exit code, its output and {function: (native calls, calls handed to SciPy)}.
    """
    env = dict(os.environ, **settings)
    parts = [str(ROOT / "tests/oracle")]
    if not os.environ.get("SCIMETAL_TEST_INSTALLED"):
        parts.insert(0, str(ROOT / "python"))
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "scimetal_oracle", "-p", "no:cacheprovider", "--pyargs",
         module, "-q", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    output = result.stdout + result.stderr
    counters = {name: (int(native), int(declined)) for name, native, declined in
                re.findall(r"^ndimage\.(\w+): (\d+) native, (\d+) fell through to SciPy$", output, re.M)}
    return result.returncode, output, counters


def run_oracle(*args, **settings):
    return run_oracle_module("scipy.ndimage.tests.test_filters", *args, **settings)


def summary(output):
    return "\n".join(output.splitlines()[-40:])


@pytest.fixture(scope="module")
def native_filters():
    """Nothing to check where no native filter can run (see test_ndimage_filters)."""
    import numpy as np

    import scimetal
    import scimetal.ndimage as mn

    with scimetal.precision("strict"), scimetal.device("cpu"):
        mn.correlate1d(np.zeros(4), [1.0])
        if scimetal.last_route().engine != "cpu":
            pytest.skip(f"no native ndimage filters: {scimetal.last_route().reason}")


def test_scipys_filter_tests_pass_on_the_native_routes_in_strict_mode(native_filters):
    code, output, counters = run_oracle(SCIMETAL_ORACLE_PRECISION="strict", SCIMETAL_ORACLE_DEVICE="auto")
    assert code == 0 and re.search(r"\b\d+ passed", output), summary(output)
    # The suite really ran native code: every function has native calls, including integer/bool dtypes.
    assert (set(FILTER_FUNCTIONS) | set(MORPHOLOGY_FUNCTIONS)) <= counters.keys(), summary(output)
    for name in FILTER_FUNCTIONS:
        assert counters[name][0] > 0, f"{name} never ran natively:\n{summary(output)}"
    assert counters["correlate1d"][0] >= 1000, summary(output)
    assert counters["convolve1d"][0] >= 800, summary(output)
    assert counters["correlate"][0] >= 700, summary(output)
    assert counters["convolve"][0] >= 650, summary(output)
    assert counters["uniform_filter"][0] >= 150, summary(output)
    assert counters["prewitt"][0] >= 50, summary(output)
    assert counters["sobel"][0] >= 50, summary(output)
    assert counters["median_filter"][0] >= 200, summary(output)
    assert counters["rank_filter"][0] >= 150, summary(output)
    assert counters["percentile_filter"][0] >= 100, summary(output)
    assert counters["minimum_filter"][0] >= 100, summary(output)
    assert counters["maximum_filter"][0] >= 100, summary(output)


# What float32 arithmetic cannot pass. test_filter_axes* compare two float64
# results that differ only in the order of the passes to 6e-8 relative (four
# times the square root of the float64 epsilon); the gaussian_laplace tests
# compare sums of second-derivative filters of data up to 900 to 1.5e-6
# absolute. Float32 is good for about 1e-7 of the data scale per operation.
# Separately, forced-GPU multi-pass integer filters compute intermediates in
# float32 and quantize once on output, whereas SciPy's composite references
# quantize each intermediate derivative/correlation pass into uint32/uint64/int32.
FLOAT32_ACCURACY = re.compile(r"test_filter_axes(_kwargs)?\[numpy-axes\d+-(gaussian|uniform)_filter\]"
                              r"|test_derivative_filter_axes\[numpy-gaussian_(gradient_magnitude|laplace)\]"
                              r"|test_gaussian_laplace0[12]\[numpy-float(32|64)\]")
INT_INTERMEDIATE_QUANTIZATION = re.compile(
    r"test_(prewitt|sobel)0[123]\[numpy-uint(32|64)\]"
    r"|test_gaussian_(laplace|gradient_magnitude)0[12]\[numpy-int32\]"
)
# SciPy's generic_laplace adds the integer outputs of its derivative
# callbacks. The fused GPU gaussian_laplace rounds to an integer only after
# summing the two float32 derivatives.
INT_GENERIC_LAPLACE = re.compile(r"test_generic_laplace01\[numpy-u?int(8|16|32|64)\]")


def test_gpu_route_fails_only_scipy_tests_that_need_more_than_float32(native_filters, tmp_path):
    import scimetal._native as _native

    if not _native.has_metal():
        pytest.skip("no GPU engine in CPU-only build")
    report = tmp_path / "ndimage-gpu.xml"
    code, output, counters = run_oracle(f"--junitxml={report}", SCIMETAL_ORACLE_PRECISION="fast",
                                        SCIMETAL_ORACLE_DEVICE="gpu")
    assert code in (0, 1), summary(output)  # 1: some tests failed; anything else is a broken run
    assert (set(FILTER_FUNCTIONS) | set(MORPHOLOGY_FUNCTIONS)) <= counters.keys(), summary(output)
    for name in FILTER_FUNCTIONS:
        assert counters[name][0] > 0, f"{name} never ran natively in GPU mode:\n{summary(output)}"
    # Pytest can repeat the traceback in its terminal summary on CI. JUnit keeps
    # each assertion with its test even when the terminal format or order changes.
    suite = ET.parse(report)
    assert suite.find(".//error") is None, summary(output)
    failures = suite.findall(".//testcase[failure]")
    assert bool(failures) == (code == 1), summary(output)
    for case in failures:
        name = case.attrib["name"]
        details = case.findtext("failure") or ""
        differences = re.findall(r"Max absolute difference among violations: (\S+)", details)
        assert len(differences) == 1, f"{name}: expected one numerical difference\n{details}"
        d = float(differences[0])
        if INT_GENERIC_LAPLACE.fullmatch(name):
            assert d <= 1, f"{name}: unexpected int derivative sum difference {d}\n{summary(output)}"
        elif INT_INTERMEDIATE_QUANTIZATION.fullmatch(name):
            assert d <= 20, f"{name}: unexpected int quantization diff {d}\n{summary(output)}"
        else:
            assert FLOAT32_ACCURACY.fullmatch(name), f"unexpected GPU oracle failure: {name}\n{details}"
            assert d < 1e-3, f"{name}: unexpected float32 accuracy diff {d}\n{summary(output)}"


def test_scipys_morphology_tests_pass_on_the_native_routes_in_strict_mode(native_filters):
    code, output, counters = run_oracle_module(
        "scipy.ndimage.tests.test_morphology",
        SCIMETAL_ORACLE_PRECISION="strict",
        SCIMETAL_ORACLE_DEVICE="auto",
    )
    assert code == 0 and re.search(r"\b\d+ passed", output), summary(output)
    for name in MORPHOLOGY_FUNCTIONS:
        assert counters[name][0] >= 150, f"{name} had too few native calls:\n{summary(output)}"


def test_scipys_morphology_tests_pass_on_the_gpu_route(native_filters):
    import scimetal._native as _native

    if not _native.has_metal():
        pytest.skip("no GPU engine in CPU-only build")
    code, output, counters = run_oracle_module(
        "scipy.ndimage.tests.test_morphology",
        SCIMETAL_ORACLE_PRECISION="fast",
        SCIMETAL_ORACLE_DEVICE="gpu",
    )
    assert code == 0 and re.search(r"\b\d+ passed", output), summary(output)
    for name in MORPHOLOGY_FUNCTIONS:
        assert counters[name][0] >= 150, f"{name} had too few native GPU calls:\n{summary(output)}"
