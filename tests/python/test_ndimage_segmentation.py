"""Exact image segmentation, including GPU dispatch edges and SciPy delegation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import ndimage as reference

import scimetal
from scimetal import _native, ndimage


def assert_labels(mask, **kwargs):
    actual, n = ndimage.label(mask, **kwargs)
    expected, expected_n = reference.label(mask, **kwargs)
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert n == expected_n


@pytest.mark.parametrize("policy", ["fast", "strict"])
def test_exact_segmentations(policy):
    rng = np.random.default_rng(731)
    bridge = np.zeros((37, 79), dtype=bool)
    bridge[:, ::3] = bridge[-1, :] = True
    # Exercise nonuniform last tiles and more than 256 blocks of label ranks.
    masks = [bridge, rng.random((259, 269)) < .36, np.ones((11, 37), bool),
             np.zeros((1, 1), bool), np.ones((3, 32767), bool)]
    engine = "gpu" if _native.has_metal() else "scipy"
    with scimetal.precision(policy), scimetal.device("gpu"):
        for mask in masks:
            assert_labels(mask)
            assert scimetal.last_route().engine == engine
            got = ndimage.distance_transform_edt(mask)
            np.testing.assert_array_equal(got, reference.distance_transform_edt(mask), strict=True)
            assert scimetal.last_route().engine == engine


def assert_cpu_engines_match(mask):
    with scimetal.device("cpu"):
        assert_labels(mask)
        assert scimetal.last_route().engine == "cpu"
        got = ndimage.distance_transform_edt(mask)
        assert scimetal.last_route().engine == "cpu"
    assert got.tobytes() == reference.distance_transform_edt(mask).tobytes()


def test_cpu_engines_on_random_masks():
    rng = np.random.default_rng(20261227)
    for _ in range(400):
        shape = rng.integers(1, 150, 2)
        if rng.random() < .3:
            shape[rng.integers(2)] = rng.integers(1, 4)
        density = rng.choice([.05, .35, .5, .6, .9, .99, .999, 1.])
        assert_cpu_engines_match(rng.random(shape) < density)


# Rows are packed in words of 64 pixels, and from 2^14 pixels on several lanes share the strips of rows.
@pytest.mark.parametrize("shape", [(1030, 517), (2049, 64), (65, 2111), (700, 129), (16, 5000), (5000, 3)])
def test_cpu_engines_across_strips_and_words(shape):
    rng = np.random.default_rng(shape[0])
    y, x = np.ogrid[:shape[0], :shape[1]]
    comb = np.broadcast_to(x % 3 != 0, shape).copy()
    comb[-1] = True  # joins all its teeth in the last row
    serpentine = np.broadcast_to(y % 2 == 0, shape).copy()
    serpentine[1::4, -1] = serpentine[3::4, 0] = True
    lone_zero = np.ones(shape, bool)
    lone_zero[shape[0] // 3, shape[1] // 5] = False
    masks = [comb, serpentine, lone_zero, np.ones(shape, bool), np.zeros(shape, bool), (x + y) % 2 == 0,
             (x // 40 + y // 40) % 2 == 0, np.hypot(x - shape[1] / 2, y - shape[0] / 2) % 90 < 60]
    masks += [rng.random(shape) < density for density in (.35, .6, .9, .995, .9999)]
    for mask in masks:
        assert_cpu_engines_match(mask)


@pytest.mark.parametrize("shape", [(32767, 2), (2, 32767), (32767, 40), (40, 32767)])
def test_distances_along_the_longest_axes(shape):
    for zero in ((0, 0), (shape[0] - 1, shape[1] - 1), None):
        mask = np.ones(shape, bool)
        if zero:
            mask[zero] = False
        got = ndimage.distance_transform_edt(mask)
        assert scimetal.last_route().engine == "cpu"
        assert got.tobytes() == reference.distance_transform_edt(mask).tobytes()


# With few rows, the lanes share blocks of columns instead of strips.
@pytest.mark.parametrize("shape", [(1, 70001), (3, 70000), (16, 40000), (100, 33000), (70001, 1), (40000, 5)])
def test_labels_of_masks_with_few_rows_or_columns(shape):
    rng = np.random.default_rng(shape[1])
    y, x = np.ogrid[:shape[0], :shape[1]]
    masks = [rng.random(shape) < density for density in (.35, .6, .9, .999)]
    masks += [np.ones(shape, bool), (x + y) % 2 == 0, np.broadcast_to(y % 2 == 0, shape).copy(),
              (x % 7 != 0) | (y == shape[0] - 1)]
    for mask in masks:
        with scimetal.device("cpu"):
            assert_labels(mask)
            assert scimetal.last_route().engine == "cpu"


def test_long_narrow_masks_are_labeled_on_the_gpu():
    assert_labels(np.random.default_rng(3).random((1 << 19, 4)) < .6)
    assert scimetal.last_route().engine == ("gpu" if _native.has_metal() else "cpu")


def test_nonzero_byte_masks():
    raw = np.tile(np.arange(256, dtype=np.uint8), (31, 1))
    raw[::5] = 0
    raw[0, 0] = 255
    for mask in (raw, raw.view(bool)):
        assert_labels(mask, structure=reference.generate_binary_structure(2, 1), output=np.int32)
        assert scimetal.last_route().engine == "cpu"
        np.testing.assert_array_equal(ndimage.distance_transform_edt(mask), reference.distance_transform_edt(mask))
        assert scimetal.last_route().engine == "cpu"


def test_distance_transform_strides_unit_sampling_and_outputs():
    mask = np.random.default_rng(13).random((41, 37)) < .8
    for image in (np.asfortranarray(mask), mask[::-1, ::2]):
        expected = reference.distance_transform_edt(image)
        out = np.empty_like(expected)
        assert ndimage.distance_transform_edt(image, sampling=(1, 1), distances=out) is None
        np.testing.assert_array_equal(out, expected)
        assert scimetal.last_route().engine == "cpu"
    out = np.empty(mask.shape, dtype=np.int32)
    count = ndimage.label(mask, output=out)
    expected, expected_count = reference.label(mask)
    np.testing.assert_array_equal(out, expected)
    assert count == expected_count


def test_scipy_options_and_error_semantics():
    mask = np.eye(5, dtype=bool)
    labels = np.empty(mask.shape, dtype=np.int64, order="F")
    count = ndimage.label(mask, structure=np.ones((3, 3)), output=labels)
    expected = np.empty_like(labels)
    assert count == reference.label(mask, structure=np.ones((3, 3)), output=expected)
    np.testing.assert_array_equal(labels, expected)
    assert scimetal.last_route().engine == "scipy"
    for flags in ({"sampling": [2, 3]}, {"return_indices": True},
                  {"return_indices": True, "return_distances": False}):
        actual = ndimage.distance_transform_edt(mask, **flags)
        expected = reference.distance_transform_edt(mask, **flags)
        if isinstance(expected, tuple):
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b, strict=True)
        else:
            np.testing.assert_array_equal(actual, expected, strict=True)
        assert scimetal.last_route().engine == "scipy"
    with pytest.raises(RuntimeError, match="return_distances must be True"):
        ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True,
                                      distances=np.zeros(mask.shape))
    with pytest.raises(ValueError, match="output shape"):
        ndimage.label(mask, output=np.empty(3))


@pytest.mark.parametrize("array", [np.ones((3, 5), dtype=np.int16), np.empty((0, 7), bool),
                                   np.ones((3, 4, 5), bool)])
def test_other_inputs_use_scipy(array):
    assert_labels(array)
    assert scimetal.last_route().engine == "scipy"
    np.testing.assert_array_equal(ndimage.distance_transform_edt(array),
                                  reference.distance_transform_edt(array), strict=True)
    assert scimetal.last_route().engine == "scipy"


def test_cpu_policy_and_older_library(monkeypatch):
    mask = np.eye(33, dtype=bool)
    with scimetal.device("cpu"):
        assert_labels(mask)
        assert scimetal.last_route().engine == "cpu"
    monkeypatch.setattr(ndimage._segmentation, "library", lambda: object())
    assert_labels(mask)
    assert scimetal.last_route().engine == "scipy"
    assert "without native" in scimetal.last_route().reason


def test_concurrent_calls_keep_separate_outputs():
    masks = [np.random.default_rng(i).random((275, 283)) < .65 for i in range(6)]
    def compute(mask):
        return ndimage.distance_transform_edt(mask), ndimage.label(mask)
    with ThreadPoolExecutor(max_workers=3) as workers:
        outputs = list(workers.map(compute, masks))
    for mask, (distance, (labels, n)) in zip(masks, outputs):
        expected, count = reference.label(mask)
        np.testing.assert_array_equal(labels, expected)
        assert n == count
        np.testing.assert_array_equal(distance, reference.distance_transform_edt(mask))
