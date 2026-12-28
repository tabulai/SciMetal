"""NaNs, infinities and zeros of both signs in the order filters."""
import time

import numpy as np
import pytest
import scipy.ndimage as scipy_ndimage

import scimetal
from scimetal import _native, ndimage

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
CORNER = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool)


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


@pytest.mark.parametrize("dtype", ["f", "d"])
def test_nans_rank_above_every_number_on_large_arrays(dtype):
    x = special((500, 610), dtype, 4)
    for size, rank in ((3, 4), (3, 7), (5, 12)):
        ordered = np.sort(windows(x, (size, size)).reshape(*x.shape, -1), axis=-1)
        for _ in range(3):  # the same whether the GPU has a kernel for it already or not
            actual = ndimage.rank_filter(x, rank, size=size)
            np.testing.assert_array_equal(actual, ordered[..., rank], strict=True)
            time.sleep(.1)


@pytest.mark.skipif(not _native.has_metal(), reason="the rule for large arrays is that of the GPU's kernels")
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
