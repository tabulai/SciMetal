"""Images whose last axis holds colours, and stacks of images: the GPU kernels join such axes to others."""
import time

import numpy as np
import pytest
import scipy.ndimage as scipy_ndimage

import scimetal
from scimetal import _native, ndimage

pytestmark = pytest.mark.skipif(not _native.has_metal(), reason="needs the GPU engine")
MODES = ["reflect", "nearest", "mirror", "wrap", "constant"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("window", [(3, 3), (5, 4), (1, 7), (9, 9)])
@pytest.mark.parametrize("channels", [1, 2, 3, 4, 16, 17])
def test_colours_are_filtered_like_images_of_their_own(channels, window, mode):
    random = np.random.default_rng(1)
    x = random.standard_normal((70, 83, channels), dtype="f")
    weights = random.standard_normal(window)
    with scimetal.device("gpu"):
        actual = ndimage.correlate(x, weights[..., None], mode=mode, cval=1.5)
        assert scimetal.last_route().engine == "gpu"
        for c in range(channels):
            plane = ndimage.correlate(x[..., c].copy(), weights, mode=mode, cval=1.5)
            np.testing.assert_array_equal(actual[..., c], plane, strict=True)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape,window", [((2, 3, 60, 71), (1, 1, 4, 5)), ((3, 60, 71, 3), (1, 5, 4, 1)), ((3, 60, 71, 3), (2, 5, 4, 1)),
                                          ((60, 3, 71), (5, 1, 4)), ((5, 60, 3), (1, 5, 1)), ((40, 3, 3), (3, 2, 1))])
def test_joined_axes_against_scipy(shape, window, mode):
    random = np.random.default_rng(2)
    x, weights = random.standard_normal(shape, dtype="f"), random.standard_normal(window)
    for sparse in (False, True):
        if sparse:
            weights[tuple(size // 2 for size in window)] = 0
        for origin in (0, [-(size // 2) for size in window]):
            with scimetal.device("gpu"):
                actual = ndimage.correlate(x, weights, mode=mode, cval=-2, origin=origin)
            expected = scipy_ndimage.correlate(x, weights, mode=mode, cval=-2, origin=origin)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-6 * np.abs(expected).max(), strict=True)


@pytest.mark.parametrize("dtype", ["f", "d", "u1"])
def test_large_colour_image(dtype):
    # Large enough to be filtered while it is still being loaded.
    random = np.random.default_rng(3)
    x = (random.random((1200, 1100, 3)) * 200).astype(dtype)
    weights = random.random((7, 5, 1))
    weights /= weights.sum()
    actual, expected = (module.convolve(x, weights, output="f") for module in (ndimage, scipy_ndimage))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4, strict=True)


@pytest.mark.parametrize("dtype", ["f", "d", "u1"])
@pytest.mark.parametrize("shape", [(310, 300, 3), (300, 310, 2), (260, 270, 4), (90_000, 3), (120_000, 2)])
def test_medians_against_scipy_in_first_and_later_calls(shape, dtype):
    x = (np.random.default_rng(4).random(shape) * 250).astype(dtype)
    for size in ((3, 3), (5, 5)) if len(shape) == 2 else ((3, 3, 1), (5, 5, 1), (3, 3, 3)):
        expected = scipy_ndimage.median_filter(x.astype("f") if dtype == "d" else x, size)
        for _ in range(3):  # before and after the GPU has got a kernel for it
            actual = ndimage.median_filter(x, size)
            np.testing.assert_array_equal(actual.astype(expected.dtype), expected, strict=True)
            time.sleep(.05)


@pytest.mark.parametrize("dtype", ["d", "i4", "u4"])
def test_dense_windows_keep_the_digits_of_wide_types(dtype):
    x = (np.random.default_rng(5).random((500, 600, 3)) * 2e9).astype(dtype)
    weights = np.random.default_rng(6).random((3, 3, 1))
    actual, expected = (module.correlate(x, weights, output="d") for module in (ndimage, scipy_ndimage))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, strict=True)
