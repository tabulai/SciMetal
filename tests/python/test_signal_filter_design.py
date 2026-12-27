"""Compare the native signal filters, guarded reductions, and dispatch with SciPy."""
from fractions import Fraction
import warnings

import numpy as np
import pytest
from scipy import signal as scipy_signal

import scimetal
from scimetal import _native, signal


@pytest.mark.parametrize("mode", ["interp", "constant", "nearest", "mirror", "wrap"])
@pytest.mark.parametrize("window,deriv", [(7, 0), (12, 2)])
def test_savgol_native_cpu_modes_axes_and_derivatives(mode, window, deriv):
    data = np.random.default_rng(17).normal(size=(3, 133, 5)).astype("f")[:, ::-1]
    options = dict(deriv=deriv, delta=.5, axis=1, mode=mode, cval=-3)
    with scimetal.precision("fast"), scimetal.device("cpu"):
        actual = signal.savgol_filter(data, window, 3, **options)
    expected = scipy_signal.savgol_filter(data, window, 3, **options)
    assert scimetal.last_route().engine == "cpu"
    assert scimetal.last_route().function == "signal.savgol_filter"
    if mode != "interp":
        np.testing.assert_array_equal(actual, expected, strict=True)
        return
    half = window // 2
    np.testing.assert_array_equal(actual[:, half:-half], expected[:, half:-half], strict=True)
    # SciPy fits the edges in the dtype of the data; the double-precision fit
    # is the reference for both.
    exact = scipy_signal.savgol_filter(data.astype("d"), window, 3, **options)
    assert np.abs(actual - exact).max() <= np.abs(expected - exact).max()
    np.testing.assert_allclose(actual, exact, rtol=3e-7, atol=3e-7 * np.abs(exact).max(), strict=False)


def test_savgol_metal_edges_and_default_axis():
    if not _native.has_metal():
        pytest.skip("requires Metal")
    data = np.random.default_rng(90).normal(size=(4, 8192)).astype("f")
    expected = scipy_signal.savgol_filter(data, 31, 3)
    with scimetal.precision("fast"), scimetal.device("gpu"):
        actual = signal.savgol_filter(data, 31, 3)
    assert scimetal.last_route().engine == "gpu"
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=3e-6)
    exact = scipy_signal.savgol_filter(data.astype("d"), 31, 3)
    for edge in (slice(None, 15), slice(-15, None)):
        np.testing.assert_allclose(actual[:, edge], exact[:, edge], rtol=3e-7, atol=1e-7)


def test_savgol_nonfinite_edges_match_scipy():
    data = np.random.default_rng(91).normal(size=(3, 400))
    data[1, 3] = np.nan
    outcomes = []
    for function in (signal.savgol_filter, scipy_signal.savgol_filter):
        try:
            outcomes.append(function(data, 31, 3))
        except ValueError as error:
            outcomes.append(str(error))
    if isinstance(outcomes[1], str):
        assert outcomes[0] == outcomes[1]
    else:
        np.testing.assert_allclose(*outcomes, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("data", [list(range(100)), np.arange(100, dtype="d")])
def test_savgol_delegation_and_validation(data):
    with scimetal.precision("strict"):
        actual = signal.savgol_filter(data, 5, 3)
    assert scimetal.last_route().engine == "scipy"
    np.testing.assert_array_equal(actual, scipy_signal.savgol_filter(data, 5, 3), strict=True)
    with pytest.raises(ValueError):
        signal.savgol_filter(data, 3, 5)


@pytest.mark.parametrize("grid", [np.linspace(0, 24000, 8192, dtype="f")[::-2], 4096])
@pytest.mark.parametrize("whole", [False, True])
def test_sos_frequency_grid_and_native_response(grid, whole):
    sections = np.tile(np.array([1., .2, .12, 1, -.3, .1], dtype="f"), (8, 1))
    expected_w, expected = scipy_signal.freqz_sos(sections, grid, whole, 48000)
    with scimetal.precision("fast"), scimetal.device("gpu"):
        w, actual = signal.freqz_sos(sections, grid, whole, 48000)
    assert scimetal.last_route().function == "signal.freqz_sos"
    assert scimetal.last_route().engine == ("gpu" if _native.has_metal() and expected.dtype == np.complex64 else "scipy")
    np.testing.assert_array_equal(w, expected_w, strict=True)
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1.5e-5, atol=3e-6)


@pytest.mark.parametrize("sections", [
    [[1, 0, 0, 1, -1.9999, .99991]],  # near-pole denominator at DC
    [[1, -2, 1, 1, 0, 0], [1e9, 0, 0, 1, 0, 0]],  # amplified cancellation near a numerator zero
    [[2**-55, 0, 0, 1, 0, 0]] * 3 + [[2**55, 0, 0, 1, 0, 0]] * 3,
])
def test_sos_falls_back_at_exceptional_frequencies(sections):
    sections = np.asarray(sections, dtype="f")
    grid = np.linspace(0, .1, 512, dtype="f")
    with scimetal.precision("fast"), scimetal.device("gpu"):
        w, actual = signal.freqz_sos(sections, grid)
    assert scimetal.last_route().engine == "scipy"
    expected_w, expected = scipy_signal.freqz_sos(sections, grid)
    np.testing.assert_array_equal(w, expected_w, strict=True)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_sos_strict_dtype_device_and_invalid_coefficients():
    sections = scipy_signal.butter(5, .15, output="sos")
    grid = np.linspace(0, np.pi, 1024, dtype="f")
    for dtype, precision, device in (("d", "fast", "gpu"), ("f", "strict", "auto"), ("f", "fast", "cpu")):
        data = sections.astype(dtype)
        with scimetal.precision(precision), scimetal.device(device):
            actual = signal.freqz_sos(data, grid)
        assert scimetal.last_route().engine == "scipy"
        expected = scipy_signal.freqz_sos(data, grid)
        for got, ref in zip(actual, expected):
            np.testing.assert_array_equal(got, ref, strict=True)
    sections[:, 3] = 1.5
    with pytest.raises(ValueError, match="sos"):
        signal.freqz_sos(sections.astype("f"), grid)


def test_conditioned_cascade_delegates_even_when_each_section_is_finite():
    sections = np.tile(np.array([.0011902575, 0, 0, 1, -1.9542527, .99400902], dtype="f"), (128, 1))
    grid = np.linspace(.1995, .2005, 16384, dtype="f")
    with scimetal.precision("fast"), scimetal.device("gpu"):
        w, h = signal.freqz_sos(sections, grid)
    assert scimetal.last_route().engine == "scipy"
    wr, hr = scipy_signal.freqz_sos(sections, grid)
    np.testing.assert_array_equal(w, wr, strict=True)
    np.testing.assert_array_equal(h, hr, strict=True)


def test_unusual_real_scalar_types_follow_scipy():
    data = np.arange(20480, dtype="f")
    for delta in (Fraction(1, 3), 10**100):
        actual = signal.savgol_filter(data, 7, 2, delta=delta)
        assert scimetal.last_route().engine == "scipy"
        np.testing.assert_array_equal(actual, scipy_signal.savgol_filter(data, 7, 2, delta=delta))
    sections = np.array([[1, .2, .1, 1, -.3, .1]], dtype="f")
    grid = np.linspace(0, 16, 8192, dtype="f")
    scale = Fraction(100, 3)
    actual = signal.freqz_sos(sections, grid, fs=scale)
    assert scimetal.last_route().engine == "scipy"
    expected = scipy_signal.freqz_sos(sections, grid, fs=scale)
    for got, ref in zip(actual, expected):
        np.testing.assert_array_equal(got, ref, strict=True)


def test_ill_conditioned_savgol_edge_warning_count():
    data = np.arange(20480, dtype="f")
    def run(function):
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            output = function(data, 32, 20)
        return output, [(w.category, str(w.message)) for w in emitted]
    with scimetal.precision("fast"), scimetal.device("cpu"):
        actual, actual_warnings = run(signal.savgol_filter)
    expected, expected_warnings = run(scipy_signal.savgol_filter)
    assert actual_warnings == expected_warnings
    np.testing.assert_array_equal(actual, expected, strict=True)
