"""NaNs, infinities and zeros of both signs in the order filters."""
import time

import numpy as np
import pytest
import scipy.ndimage as scipy_ndimage

import scimetal
from scimetal import _native, ndimage

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
CORNER = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)

# Large arrays follow the rule of the GPU's kernels, on either engine; without a GPU all calls follow SciPy.
gpu_rule = pytest.mark.skipif(not _native.has_metal(), reason="there is no GPU that could take the call")


def special(shape, dtype, seed, nans=1e-3):
    random = np.random.default_rng(seed)
    x = np.round(random.standard_normal(shape) * 2).astype(dtype)
    zeros = random.random(shape) < .4
    x[zeros] = np.where(random.random(int(zeros.sum())) < .5, -0.0, 0.0)
    if nans:
        x[random.random(shape) < nans] = np.nan
        x[random.random(shape) < nans] = np.inf
    return x


def assert_same_bits(actual, expected):
    """Equal values, NaNs in the same places, and the same signs of zero."""
    np.testing.assert_array_equal(actual, expected, strict=True)
    numbers = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(actual)[numbers], np.signbit(expected)[numbers])


@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap", "constant"])
@pytest.mark.parametrize("policy", ["strict", "fast"])
def test_strict_and_small_calls_follow_scipy(policy, mode, dtype):
    x = special((100, 90), dtype, 3, nans=3e-3)
    calls = [(name, dict(size=size)) for name in ("minimum_filter", "maximum_filter", "median_filter", "grey_opening", "grey_closing",
                                                  "morphological_gradient", "white_tophat", "black_tophat") for size in (3, 5)]
    calls += [("minimum_filter", dict(footprint=CROSS)), ("maximum_filter", dict(footprint=CORNER)), ("grey_erosion", dict(footprint=CROSS)),
              ("rank_filter", dict(rank=2, footprint=CORNER)), ("percentile_filter", dict(percentile=30, size=3)),
              ("minimum_filter1d", dict(size=9, axis=0)), ("maximum_filter1d", dict(size=9, axis=1))]
    for name, options in calls:
        with scimetal.precision(policy), np.errstate(invalid="ignore"):
            actual = getattr(ndimage, name)(x, mode=mode, **options)
            expected = getattr(scipy_ndimage, name)(x, mode=mode, **options)
        assert_same_bits(actual, expected)


def windows(x, sizes):
    padded = np.pad(x, [(size // 2, size // 2) for size in sizes], mode="symmetric")
    return np.lib.stride_tricks.sliding_window_view(padded, sizes)


@gpu_rule
@pytest.mark.parametrize("dtype", ["f", "d"])
def test_nans_rank_above_every_number_on_large_arrays(dtype):
    x = special((500, 610), dtype, 4)
    for size, rank in ((3, 4), (3, 7), (5, 12)):
        ordered = np.sort(windows(x, (size, size)).reshape(*x.shape, -1), axis=-1)
        for _ in range(3):  # the same whether the GPU has a kernel for it already or not
            actual = ndimage.rank_filter(x, rank, size=size)
            np.testing.assert_array_equal(actual, ordered[..., rank], strict=True)
            time.sleep(.1)


@gpu_rule
@pytest.mark.parametrize("dtype", ["f", "d"])
def test_large_minimum_starts_with_the_first_sample_of_a_window(dtype):
    # Along each axis a window that begins with a NaN gives NaN; NaNs elsewhere are passed over.
    x = special((1500, 1610), dtype, 5, nans=1e-4)
    expected = x
    for sizes in ((5, 1), (1, 5)):
        view = windows(expected, sizes).reshape(*x.shape, -1)
        expected = np.where(np.isnan(view[..., 0]), np.nan, np.nanmin(view, axis=-1)).astype(dtype)
    np.testing.assert_array_equal(ndimage.minimum_filter(x, 5), expected, strict=True)


def test_windows_longer_than_a_line_follow_scipy():
    x = special((400_000, 7), "f", 6, nans=1e-5)
    for name in ("minimum_filter", "maximum_filter"):
        actual = getattr(ndimage, name)(x, size=(3, 19))
        np.testing.assert_array_equal(actual, getattr(scipy_ndimage, name)(x, size=(3, 19)), strict=True)


@gpu_rule
@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("size", [(91, 1), (1, 251)])
def test_long_windows_along_one_axis(size, dtype):
    # These have an algorithm of their own. Strictly, zeros have SciPy's signs; in large calls NaNs come last.
    x = special((400, 500), dtype, 8, nans=0)
    with scimetal.precision("strict"):
        assert_same_bits(ndimage.median_filter(x, size), scipy_ndimage.median_filter(x, size))
    if size[0] > 1:
        x[np.random.default_rng(9).random(x.shape) < .05] = np.nan
        ordered = np.sort(windows(x, size).reshape(*x.shape, -1), axis=-1)
        for rank in (45, 80, 89):
            np.testing.assert_array_equal(ndimage.rank_filter(x, rank, size=size), ordered[..., rank], strict=True)


@pytest.mark.parametrize("shape", [(100_000, 3), (200_000, 2), (300, 300, 3)])
def test_footprints_on_narrow_arrays_keep_their_digits(shape):
    x = np.random.default_rng(10).standard_normal(shape)
    footprint = CROSS if len(shape) == 2 else np.stack([CROSS] * 2, axis=-1)
    heights = np.random.default_rng(11).standard_normal(footprint.shape)
    for name, options in (("minimum_filter", {}), ("morphological_gradient", {}), ("grey_erosion", dict(structure=heights))):
        actual = getattr(ndimage, name)(x, footprint=footprint, **options)
        np.testing.assert_array_equal(actual, getattr(scipy_ndimage, name)(x, footprint=footprint, **options), strict=True)


def test_first_and_later_calls_give_the_same_bits():
    # The GPU gets such a footprint once its kernel is compiled; until then others answer.
    random = np.random.default_rng()
    x = special((1700, 1800), "f", 7, nans=0)
    footprint = random.random((5, 5)) < .8
    footprint[0, 0] = footprint[-1, -1] = True
    for call in (lambda: ndimage.rank_filter(x, 7, footprint=footprint), lambda: ndimage.median_filter(x, 5),
                 lambda: ndimage.maximum_filter(x, footprint=footprint)):
        first = call()
        for _ in range(4):
            time.sleep(.1)
            assert_same_bits(call(), first)


@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap", "constant"])
def test_sliding_extremes_follow_scipy_past_nans(mode, dtype):
    # While a NaN is in SciPy's queue, a sample as good as the head drops better ones behind it.
    random = np.random.default_rng(11)
    for shape, axis in (((40_000,), 0), ((60, 900), 1), ((900, 60), 0), ((40, 50, 60), 1)):
        length = shape[axis]
        for nans in (0, 1, 40, length):
            x = special(shape, dtype, int(random.integers(1 << 30)), nans=0)
            x.flat[random.integers(0, x.size, nans)] = np.nan
            for size in (2, 9, 33, 70, min(length, 700)):
                origin = int(random.integers(-(size // 2), (size - 1) // 2 + 1))
                name = str(random.choice(["minimum_filter1d", "maximum_filter1d"]))
                options = dict(size=size, axis=axis, mode=mode, cval=.5, origin=origin)
                with scimetal.precision("strict"):
                    actual = getattr(ndimage, name)(x, **options)
                assert_same_bits(actual, getattr(scipy_ndimage, name)(x, **options))


@gpu_rule
@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("size", [9, 40, 75])
def test_large_closing_starts_with_the_first_sample_of_a_window(size, dtype):
    x = np.random.default_rng(12).standard_normal((1700, 1710)).astype(dtype)
    x.flat[np.random.default_rng(13).integers(0, x.size, 300)] = np.nan

    def follow(y, extreme, neutral, before):
        for axis in (0, 1):
            nan, n = np.isnan(y), y.shape[axis]
            first = np.arange(n) - before
            y = extreme(np.where(nan, neutral, y), size, axis, origin=before - size // 2)
            y[np.take(nan, np.where(first < 0, -1 - first, first), axis)] = np.nan
        return y

    dilated = follow(x, scipy_ndimage.maximum_filter1d, -np.inf, size // 2 - (size % 2 == 0))
    expected = follow(dilated, scipy_ndimage.minimum_filter1d, np.inf, size // 2)
    actual = ndimage.grey_closing(x, size)  # in single precision or in the array's own
    np.testing.assert_array_equal(actual.astype("f"), expected.astype("f"), strict=True)


@gpu_rule
@pytest.mark.parametrize("dtype", ["f", "d"])
@pytest.mark.parametrize("shape", [(60_000, 2), (50_000, 3), (30_000, 5), (15_000, 12), (300, 310, 3), (400, 300, 2)])
def test_nans_rank_above_every_number_on_narrow_arrays(shape, dtype):
    x = np.random.default_rng(14).standard_normal(shape).astype(dtype)
    for nans in (1, 500):
        x.flat[np.random.default_rng(nans).integers(0, x.size, nans)] = np.nan
        for size in ((3, 3), (5, 5)) if len(shape) == 2 else ((3, 3, 1), (5, 5, 1), (3, 3, 3)):
            taps = int(np.prod(size))
            ordered = np.partition(windows(x.astype("f"), size).reshape(*x.shape, -1), taps // 2, axis=-1)[..., taps // 2]
            for _ in range(3):  # before and after the GPU has got a kernel for it
                np.testing.assert_array_equal(ndimage.median_filter(x, size).astype("f"), ordered, strict=True)
                time.sleep(.05)


@pytest.mark.parametrize("fill", [np.nan, np.inf, -np.inf])
def test_fill_values_that_are_no_numbers(fill):
    random = np.random.default_rng(15)
    for shape in ((300, 200), (1100, 1000)):
        for dtype in "fd":
            x = random.standard_normal(shape).astype(dtype)
            for size in (3, 8):
                with np.errstate(invalid="ignore"):
                    actual, expected = (module.uniform_filter(x, size, mode="constant", cval=fill) for module in (ndimage, scipy_ndimage))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6, strict=True)
    line = random.standard_normal(3000)
    for size in (3, 8, 25):
        for name, options in (("median_filter", {}), ("rank_filter", dict(rank=1)), ("percentile_filter", dict(percentile=80))):
            with scimetal.precision("strict"):
                actual = getattr(ndimage, name)(line, size=size, mode="constant", cval=fill, **options)
            assert_same_bits(actual, getattr(scipy_ndimage, name)(line, size=size, mode="constant", cval=fill, **options))


def test_subnormal_numbers_are_the_same_in_every_call():
    x = (np.random.default_rng(16).standard_normal((210, 220)) * 1e-39).astype("f")
    for name, options in (("median_filter", dict(size=3)), ("rank_filter", dict(rank=3, size=5)), ("minimum_filter", dict(footprint=CORNER))):
        expected = getattr(scipy_ndimage, name)(x, **options)
        for _ in range(3):
            assert_same_bits(getattr(ndimage, name)(x, **options), expected)
            time.sleep(.05)
