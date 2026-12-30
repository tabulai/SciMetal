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


@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("mode", ["interp", "constant", "nearest", "mirror", "wrap"])
def test_savgol_lines_keep_scipys_bits(mode, dtype):
    # Contiguous lines below the size from which AUTO uses single precision.
    data = np.random.default_rng(23).normal(size=(3, 9001)).astype(dtype)
    for window, order, deriv in ((1, 0, 0), (2, 1, 1), (5, 2, 0), (16, 3, 0), (21, 3, 1), (31, 3, 0), (64, 4, 2), (101, 5, 0)):
        options = dict(deriv=deriv, delta=.5, mode=mode, cval=.1)
        actual = signal.savgol_filter(data, window, order, **options)
        route = scimetal.last_route()
        assert (route.engine, route.compute_dtype) == ("cpu", "float64")
        expected = scipy_signal.savgol_filter(data, window, order, **options)
        assert actual.dtype == expected.dtype
        half = window // 2 if mode == "interp" else 0
        inner = slice(half, data.shape[1] - half)
        np.testing.assert_array_equal(actual[:, inner], expected[:, inner], strict=True)
        exact = scipy_signal.savgol_filter(data.astype("d"), window, order, **options)
        np.testing.assert_allclose(actual, exact, rtol=0, atol=2e-7 * np.abs(exact).max(), strict=False)


@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("mode", ["interp", "constant", "nearest", "mirror", "wrap"])
def test_strict_savgol_equals_scipy(mode, dtype):
    # Fitted ends included, along every axis.
    data = np.random.default_rng(25).normal(size=(5, 420, 6)).astype(dtype)
    data[2, 200, 3] = np.inf
    for trace, axis in ((data, 1), (data, -2), (data.transpose(0, 2, 1).copy(), -1), (data[:, :, :1], 1), (data[0, :, 0], 0)):
        for window, order, deriv in ((1, 0, 0), (4, 2, 1), (31, 3, 0), (64, 5, 2)):
            options = dict(deriv=deriv, delta=.3, axis=axis, mode=mode, cval=-.7)
            with scimetal.precision("strict"):
                actual = signal.savgol_filter(trace, window, order, **options)
            assert scimetal.last_route().engine == ("scipy" if window == 1 else "cpu")
            np.testing.assert_array_equal(actual, scipy_signal.savgol_filter(trace, window, order, **options), strict=True)


def test_strict_savgol_uses_installed_double_precision_edge_fit(monkeypatch, request):
    from scimetal.signal import _filter_design

    # Emulate the float32 edge rounding of older SciPy even on a newer build.
    shapes = []

    def double_fit(x, *args, **kwargs):
        shapes.append(x.shape)
        return scipy_signal.savgol_filter(x.astype(np.float64), *args, **kwargs).astype(x.dtype)

    monkeypatch.setattr(_filter_design, "_scipy_savgol", double_fit)
    check = _filter_design._savgol_edges_reproduce_scipy
    check.cache_clear()
    request.addfinalizer(check.cache_clear)
    data = np.random.default_rng(42).standard_normal((129, 513)).astype(np.float32)
    expected = scipy_signal.savgol_filter(data.astype(np.float64), 31, 3).astype(np.float32)
    with scimetal.precision("strict"), scimetal.device("cpu"):
        actual = signal.savgol_filter(data, 31, 3)
    assert scimetal.last_route().engine == "cpu"
    assert not check()
    assert shapes[-1] == (129, 62)  # Only the two windows went to SciPy.
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("window", [15, 31, 51])
@pytest.mark.parametrize("deriv", [0, 1])
def test_fast_savgol_preserves_rounding_across_blocks(window, deriv):
    # These lines exceed the streaming threshold and start at different
    # alignments. A circular shift swaps bulk and boundary computations.
    x = np.random.default_rng(31).standard_normal((768, 4097), dtype=np.float32)
    options = dict(window_length=window, polyorder=3, deriv=deriv, mode="wrap")
    with scimetal.device("auto"), scimetal.precision("fast"):
        y = signal.savgol_filter(x, **options)
        route = scimetal.last_route()
        assert (route.engine, route.compute_dtype) == ("cpu", "float32")
        shifted = signal.savgol_filter(np.roll(x, 37, axis=1), **options)
    np.testing.assert_array_equal(shifted.view(np.uint32), np.roll(y.view(np.uint32), 37, axis=1))
    expected = scipy_signal.savgol_filter(x[::64], **options)
    np.testing.assert_allclose(y[::64], expected, rtol=0, atol=5e-7 * np.abs(expected).max(), strict=True)


def test_savgol_single_precision_and_its_guards():
    # Large enough for single precision, which takes signals it filters
    # accurately and leaves the others to double precision.
    length = (100 << 20) // 32
    time = np.arange(length) / length
    noise = np.random.default_rng(24).normal(size=length)
    spoiled = noise.astype("f")
    spoiled[1000] = np.nan
    for data, deriv, dtype in ((noise.astype("f"), 0, "float32"), (noise, 0, "float32"), (noise.astype("f"), 1, "float32"),
                               (np.sin(9 * time).astype("f"), 1, "float64"), (noise.astype("f"), 2, "float64"),
                               (noise * 1e-30, 0, "float64"), (np.zeros(length), 0, "float64"), (spoiled, 0, "float64")):
        actual = signal.savgol_filter(data, 63, 3, deriv=deriv, mode="mirror")
        route = scimetal.last_route()
        assert (route.engine, route.compute_dtype) == ("cpu", dtype)
        expected = scipy_signal.savgol_filter(data, 63, 3, deriv=deriv, mode="mirror")
        if dtype == "float64":
            np.testing.assert_array_equal(actual, expected, strict=True)
        else:
            np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-7 * np.abs(expected).max(), strict=True)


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


@pytest.mark.parametrize("precision", ["fast", "refined"])
@pytest.mark.parametrize("deriv", [0, 1])
def test_savgol_ill_conditioned_fit_uses_scipy_edges(precision, deriv):
    data = np.ones(1024)
    expected = scipy_signal.savgol_filter(data, 17, 16, deriv=deriv)
    with scimetal.precision(precision), scimetal.device("cpu"):
        result = signal.savgol_filter(data, 17, 16, deriv=deriv)
    np.testing.assert_array_equal(result, expected, strict=True)


def test_savgol_large_windows_skip_quadratic_setup(monkeypatch):
    from scimetal.signal import _filter_design

    eye = np.eye

    def bounded_eye(n, *args, **kwargs):
        assert n <= _filter_design._MAX_EDGE_WINDOW, "attempted to fit a dense window-sized identity"
        return eye(n, *args, **kwargs)

    monkeypatch.setattr(np, "eye", bounded_eye)
    assert _filter_design._savgol_edge_weights(65537, 2, 0, 1.0, "d") is None
    data = np.arange(4096, dtype=np.float64)
    with scimetal.precision("fast"), scimetal.device("cpu"):
        result = signal.savgol_filter(data, 513, 2)
    np.testing.assert_array_equal(result, scipy_signal.savgol_filter(data, 513, 2), strict=True)


@pytest.mark.parametrize("data", [list(range(100)), np.arange(100, dtype="d")])
def test_savgol_delegation_and_validation(data):
    with scimetal.precision("strict"):
        actual = signal.savgol_filter(data, 5, 3)
    # Lists go to SciPy; arrays are filtered natively to the same bits.
    assert scimetal.last_route().engine == ("cpu" if isinstance(data, np.ndarray) else "scipy")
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
    for dtype, precision, device, engine in (("d", "fast", "gpu", "scipy"), ("d", "strict", "auto", "cpu"),
                                             ("d", "fast", "auto", "cpu"), ("f", "strict", "auto", "cpu"),
                                             ("f", "fast", "cpu", "cpu"), ("f", "fast", "auto", "cpu")):
        data = sections.astype(dtype)
        with scimetal.precision(precision), scimetal.device(device):
            actual = signal.freqz_sos(data, grid)
        assert scimetal.last_route().engine == engine
        expected = scipy_signal.freqz_sos(data, grid)
        for got, ref in zip(actual, expected):
            np.testing.assert_array_equal(got, ref, strict=True)
    sections[:, 3] = 1.5
    with pytest.raises(ValueError, match="sos"):
        signal.freqz_sos(sections.astype("f"), grid)


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_sos_cpu_sweep_reproduces_scipy(dtype):
    # Bit for bit, over grids of every kind and cascades from tame to resonant.
    random = np.random.default_rng(5)
    for case in range(40):
        count = int(random.integers(1, 12))
        poles = random.uniform(.2, .999, count) * np.exp(1j * random.uniform(0, np.pi, count))
        sections = np.column_stack([random.normal(size=(count, 3)), np.ones(count), -2 * poles.real, abs(poles)**2])
        sections = sections.astype(dtype)
        points = int(random.integers(1, 3000))
        grid = [points, random.uniform(0, 3, points).astype("f"), np.linspace(0, 3, points)][case % 3]
        options = dict(worN=grid, whole=bool(case % 2), fs=[2 * np.pi, 48000, 1.5][case // 3 % 3])
        with scimetal.precision(["strict", "fast"][case // 2 % 2]):
            actual = signal.freqz_sos(sections, **options)
        assert scimetal.last_route().engine == "cpu"
        expected = scipy_signal.freqz_sos(sections, **options)
        for got, ref in zip(actual, expected):
            np.testing.assert_array_equal(got, ref, strict=True)
            assert got.tobytes() == ref.tobytes()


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
