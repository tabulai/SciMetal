"""The tiled GPU kernels of the rectangular min/max filters and grey morphology
(src/ndimage/minmax_tiles.cpp) against scipy.ndimage and against their definition.

Integers of every width stay integers, so results are SciPy's exactly; 64-bit
arrays qualify when their values fit 32 bits. Floats are filtered in float32:
an extremum is an input value, so float32 results are SciPy's and float64
results are SciPy's for the array rounded to float32. The differences of the
composites round once or twice more.
"""
import numpy as np
import pytest
import scipy.ndimage as sn

import scimetal
import scimetal.ndimage as mn
from scimetal import _native

MODES = ["reflect", "nearest", "mirror", "wrap", "constant"]
FILTERS = ["minimum_filter", "maximum_filter", "grey_erosion", "grey_dilation", "grey_opening", "grey_closing"]
COMPOSITES = ["morphological_gradient", "morphological_laplace", "white_tophat", "black_tophat"]


@pytest.fixture(autouse=True)
def gpu():
    if not _native.has_metal():
        pytest.skip("requires Metal GPU build")
    with scimetal.device("gpu"), scimetal.precision("fast"):
        yield


def draw(rng, big=False):
    """A shape, a window that fits it and origins; sometimes with interleaved channels."""
    ndim = int(rng.choice([1, 2, 2, 2, 3]))
    top = {1: 900, 2: 150, 3: 28}[ndim]
    shape = [int(v) for v in rng.integers(1, top, ndim)]
    size = [int(rng.integers(1, min(n, rng.choice([4, 17, 90])) + 1)) for n in shape]
    if ndim > 1 and rng.random() < 0.4:
        shape[-1], size[-1] = int(rng.choice([2, 3, 4])), 1
    origin = [int(rng.integers(-(s // 2), (s - 1) // 2 + 1)) if rng.random() < 0.4 else 0 for s in size]
    return tuple(shape), tuple(size), tuple(origin)


@pytest.mark.parametrize("dtype", ["?", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8"])
def test_integers_equal_scipy(dtype):
    rng = np.random.default_rng(np.dtype(dtype).num)
    for case in range(60):
        shape, size, origin = draw(rng)
        if dtype == "?":
            a = rng.random(shape) < 0.5
        else:
            info = np.iinfo(dtype)
            low, high = max(info.min, -(2**31)), min(info.max, 2**31 - 1)
            a = rng.integers(low, high, shape, dtype=np.int64, endpoint=True).astype(dtype)
            a[rng.random(shape) < 0.05] = high
        name = str(rng.choice(FILTERS if dtype == "?" else FILTERS + COMPOSITES))
        options = dict(size=size, origin=origin, mode=MODES[case % 5], cval=1)
        got = getattr(mn, name)(a, **options)
        assert scimetal.last_route().engine in ("gpu", "cpu"), (name, shape, options)
        expected = getattr(sn, name)(a, **options)
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected, err_msg=f"{name} {shape} {options}")


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_floats_match_scipy(dtype):
    rng = np.random.default_rng(7)
    for case in range(120):
        shape, size, origin = draw(rng)
        a = rng.standard_normal(shape).astype(np.float32).astype(dtype)
        if case % 4 == 0:
            a[rng.random(shape) < 0.05] = np.inf
        options = dict(size=size, origin=origin, mode=MODES[case % 5], cval=0.25)
        name = str(rng.choice(FILTERS))
        np.testing.assert_array_equal(getattr(mn, name)(a, **options), getattr(sn, name)(a, **options),
                                      err_msg=f"{name} {shape} {options}")
        if case % 4:
            name = str(rng.choice(COMPOSITES))
            np.testing.assert_allclose(getattr(mn, name)(a, **options), getattr(sn, name)(a, **options), rtol=0,
                                       atol=4 * np.finfo(np.float32).eps * max(np.abs(a).max(), 0.25),
                                       err_msg=f"{name} {shape} {options}")


def fold(a, size, axis, mode, cval, maximum):
    """The definition: from the window's first element on, a later one replaces it when strictly better."""
    before = size // 2
    a = np.moveaxis(a, axis, -1)
    pad = {"reflect": "symmetric", "nearest": "edge", "mirror": "reflect", "wrap": "wrap", "constant": "constant"}[mode]
    extra = {"constant_values": cval} if mode == "constant" else {}
    wide = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(before, size - 1 - before)], mode=pad, **extra)
    windows = np.lib.stride_tricks.sliding_window_view(wide, size, axis=-1)
    kept = windows[..., 0].copy()
    for k in range(1, size):
        better = windows[..., k] > kept if maximum else windows[..., k] < kept
        kept = np.where(better, windows[..., k], kept)
    return np.moveaxis(kept, -1, axis)


@pytest.mark.parametrize("name, maximum", [("minimum_filter", False), ("maximum_filter", True)])
def test_nans_and_signed_zeros_follow_the_window_order(name, maximum):
    rng = np.random.default_rng(11)
    for case in range(80):
        shape = tuple(int(v) for v in rng.integers(20, 130, 2))
        size = tuple(int(v) for v in rng.integers(1, 18, 2))
        a = np.round(rng.standard_normal(shape) * 2).astype(np.float32) / 2
        a[rng.random(shape) < 0.2] = -0.0
        a[rng.random(shape) < rng.choice([0.0, 0.01, 0.3, 1.0])] = np.nan
        mode, cval = MODES[case % 5], float(rng.choice([-0.0, 0.5, np.nan]))
        expected = fold(fold(a, size[0], 0, mode, cval, maximum), size[1], 1, mode, cval, maximum)
        got = getattr(mn, name)(a, size=size, mode=mode, cval=cval)
        np.testing.assert_array_equal(got, expected, err_msg=f"{shape} {size} {mode} {cval}")
        numbers = ~np.isnan(expected)
        np.testing.assert_array_equal(np.signbit(got)[numbers], np.signbit(expected)[numbers])


# Windows whose opening runs in one dispatch, and arrays for them: images, one
# axis, interleaved channels, a stack of slices, a line.
SMALL = [((90, 131), (3, 3)), ((90, 131), (5, 5)), ((90, 131), (7, 1)), ((90, 131), (1, 11)), ((90, 131), (3, 7)),
         ((61, 70, 3), (3, 3, 1)), ((5, 60, 71), (1, 5, 3)), ((4001,), (7,)), ((4001,), (31,))]


@pytest.mark.parametrize("dtype", ["f4", "f8", "u1", "i2", "i4", "u8"])
@pytest.mark.parametrize("shape, size", SMALL)
def test_small_openings(shape, size, dtype):
    rng = np.random.default_rng(5)
    for case in range(15):
        a = rng.random(shape) * 200
        a = a.astype(np.float32).astype(dtype) if dtype[0] == "f" else (a - 100 * (dtype[0] == "i")).astype(dtype)
        origin = [int(rng.integers(-(k // 2), (k - 1) // 2 + 1)) if case > 9 else 0 for k in size]
        options = dict(size=size, mode=MODES[case % 5], cval=17, origin=origin)
        for name in ("grey_opening", "grey_closing", "white_tophat", "black_tophat"):
            got, expected = getattr(mn, name)(a, **options), getattr(sn, name)(a, **options)
            # A difference of two float32 numbers rounds once.
            atol = 100 * np.finfo(np.float32).eps if dtype[0] == "f" and name.endswith("tophat") else 0
            np.testing.assert_allclose(got, expected, rtol=0, atol=atol, err_msg=f"{name} {options}")


def opening(a, size, mode, cval):
    for maximum in (False, True):
        for axis, k in enumerate(size):
            a = fold(a, k, axis, mode, cval, maximum)
    return a


@pytest.mark.parametrize("shape", [(140, 170), (760, 700)])  # The larger one is filtered while it loads.
@pytest.mark.parametrize("size", [(3, 3), (5, 5), (1, 5), (15, 15)])
def test_openings_meet_nans_anywhere(shape, size):
    rng = np.random.default_rng(6)
    for case in range(12):
        a = np.round(rng.standard_normal(shape) * 2) / 2
        a[rng.random(shape) < 0.2] = -0.0
        rows = [slice(0, 1), slice(shape[0] // 2, None), slice(-1, None), slice(None), slice(0, 0)][case % 5]
        a[rows] = np.where(rng.random(a[rows].shape) < 0.02, rng.choice([np.nan, np.inf, -np.inf], a[rows].shape), a[rows])
        mode, cval = MODES[(case * 2) % 5], float(rng.choice([-0.0, 0.5, np.nan]))
        expected = opening(a, size, mode, cval)
        got = mn.grey_opening(a, size=size, mode=mode, cval=cval)
        np.testing.assert_array_equal(got, expected, err_msg=f"{case} {mode} {cval}")
        numbers = ~np.isnan(expected)
        np.testing.assert_array_equal(np.signbit(got)[numbers], np.signbit(expected)[numbers])


@pytest.mark.parametrize("dtype", ["f4", "f8", "u1", "i1", "u2", "i4", "i8"])
def test_tall_windows(dtype):
    """Windows of many rows share the extrema of blocks of rows; the largest go back to the general kernels."""
    rng = np.random.default_rng(8)
    for case in range(40):
        rows = int(rng.choice([25, 33, 37, 48, 49, 63, 64, 65, 100, 127, 128, 200, 383, 512, 639, 640, 641, 700]))
        size = (rows, int(rng.choice([1, 1, 2, 9, 40, 101])))
        shape = (int(rng.integers(rows, 1500)), int(rng.integers(size[1], 260)))
        a = rng.random(shape) * 200
        a = a.astype(np.float32).astype(dtype) if dtype[0] == "f" else (a - 100 * (dtype[0] == "i")).astype(dtype)
        origin = [int(rng.integers(-(k // 2), (k - 1) // 2 + 1)) if case % 3 == 0 else 0 for k in size]
        options = dict(size=size, mode=MODES[case % 5], cval=60, origin=origin)
        name = str(rng.choice(FILTERS))
        np.testing.assert_array_equal(getattr(mn, name)(a, **options), getattr(sn, name)(a, **options),
                                      err_msg=f"{name} {shape} {options}")


@pytest.mark.parametrize("dtype", ["f4", "u1", "i2"])
def test_every_window_height(dtype):
    """Each number of rows from 1 to 40, alone and with columns, for one extremum and for both."""
    rng = np.random.default_rng(9)
    a = rng.random((97, 111)) * 200
    a = a.astype(np.float32) if dtype[0] == "f" else (a - 100 * (dtype[0] == "i")).astype(dtype)
    for rows in range(1, 41):
        for columns in (1, 2, 8, 23):
            options = dict(size=(rows, columns), mode=MODES[(rows + columns) % 5], cval=60)
            for name in ("minimum_filter", "maximum_filter", "grey_closing", "morphological_gradient"):
                np.testing.assert_allclose(getattr(mn, name)(a, **options), getattr(sn, name)(a, **options), rtol=0,
                                           atol=0 if dtype[0] != "f" or "gradient" not in name else 2.5e-5,
                                           err_msg=f"{name} {options}")


@pytest.mark.parametrize("name, mode", [("minimum_filter", mode) for mode in MODES] + [("grey_opening", "reflect")])
def test_images_filtered_while_they_load(name, mode):
    a = np.random.default_rng(3).random((2600, 2500), np.float32).astype(np.float64)
    options = dict(size=(9, 4), mode=mode, cval=0.5)
    np.testing.assert_array_equal(getattr(mn, name)(a, **options), getattr(sn, name)(a, **options))


@pytest.mark.parametrize("mode", ["mirror", "constant"])
def test_lines_filtered_while_they_load(mode):
    a = np.random.default_rng(4).random(6_500_001, np.float32).astype(np.float64)
    options = dict(size=21, mode=mode, cval=0.5)
    np.testing.assert_array_equal(mn.maximum_filter1d(a, **options), sn.maximum_filter1d(a, **options))


@pytest.mark.parametrize("dtype, value", [("i8", 2**31), ("i8", -(2**31) - 1), ("u8", 2**32), ("u8", 2**63)])
def test_wider_integers_leave_the_gpu(dtype, value):
    a = np.arange(300 * 200).reshape(300, 200).astype(dtype)
    a[150, 100] = value
    with scimetal.device("auto"):
        np.testing.assert_array_equal(mn.maximum_filter(a, 5), sn.maximum_filter(a, 5))
        np.testing.assert_array_equal(mn.minimum_filter(a, 5), sn.minimum_filter(a, 5))


def test_routing_threshold():
    """Under 'auto' one switch from the CPU to the GPU as arrays grow, late for narrow types; strict never leaves the CPU."""
    sides = (256, 512, 1024, 2048, 4096)
    calls = {"both axes": lambda a: mn.minimum_filter(a, 31), "opening": lambda a: mn.grey_opening(a, 31)}
    with scimetal.device("auto"):
        for label, call in calls.items():
            for dtype in (np.float64, np.uint8):
                engines = []
                for side in sides:
                    call(np.ones((side, side), dtype))
                    engines.append(scimetal.last_route().engine)
                switch = engines.index("gpu") if dtype is np.float64 else len(sides)
                assert switch and engines == ["cpu"] * switch + ["gpu"] * (len(sides) - switch), (label, dtype, engines)
        with scimetal.precision("strict"):
            calls["both axes"](np.ones((2048, 2048), np.float32))
            assert scimetal.last_route().engine == "cpu"
