"""scimetal.asarray and scimetal.batch_map, and the work-based hand-off of small inputs."""
import numpy as np
import pytest
import scipy.ndimage

import scimetal
import scimetal.ndimage as ndimage
from scimetal import _native


@pytest.mark.parametrize("dtype", ["f4", "f8", "u1", "i2", "?", "c8"])
def test_asarray_copies_once_and_equals_its_source(dtype):
    x = (np.arange(3000).reshape(50, 60) % 7).astype(dtype)
    y = scimetal.asarray(x)
    assert type(y) is np.ndarray and y.dtype == x.dtype and y.shape == x.shape
    assert not np.shares_memory(x, y) and y.flags.writeable
    np.testing.assert_array_equal(x, y)


def test_asarray_result_filters_like_its_source():
    x = np.random.default_rng(0).random((700, 500), "f4")
    y = scimetal.asarray(x)
    np.testing.assert_array_equal(ndimage.median_filter(x, 3), ndimage.median_filter(y, 3))
    y[:] = 0        # still an ordinary array: the next call sees the change
    assert not ndimage.median_filter(y, 3).any()


@pytest.mark.parametrize("workers", [1, 3])
def test_batch_map_keeps_order_policy_and_errors(workers):
    images = [np.random.default_rng(i).random((300, 300)) for i in range(11)]
    with scimetal.precision("strict"):
        got = list(scimetal.batch_map(lambda x: (ndimage.gaussian_filter(x, 2), scimetal.get_precision()), images, workers))
    assert len(got) == len(images) and {policy for _, policy in got} == {"strict"}
    for image, (result, _) in zip(images, got):
        np.testing.assert_array_equal(result, scipy.ndimage.gaussian_filter(image, 2))
    assert list(scimetal.batch_map(abs, [], workers)) == []
    with pytest.raises(RuntimeError, match="boundary mode"):
        list(scimetal.batch_map(lambda x: ndimage.gaussian_filter(x, 2, mode="bogus"), images, workers))


def test_batch_map_freezes_defaults_at_creation(monkeypatch):
    from scimetal import _config

    monkeypatch.setattr(_config, "_default_precision", "strict")
    monkeypatch.setattr(_config, "_default_device", "cpu")

    def policy(_):
        return scimetal.get_precision(), scimetal.get_device()

    batch = scimetal.batch_map(policy, range(6), workers=1)
    scimetal.set_precision("fast")
    scimetal.set_device("auto")
    assert next(batch) == ("strict", "cpu")
    scimetal.set_precision("refined")
    scimetal.set_device("gpu")
    assert list(batch) == [("strict", "cpu")] * 5
    assert policy(None) == ("refined", "gpu")


def test_batch_map_stops_when_the_caller_does():
    seen = []
    for _ in scimetal.batch_map(seen.append, range(1000), workers=2):
        break
    assert len(seen) <= 8


@pytest.mark.parametrize("shape", [(20, 20), (60, 70), (120, 120), (24, 25, 26), (5000,)])
def test_small_inputs_equal_scipy_whichever_side_runs_them(shape):
    x = np.random.default_rng(1).standard_normal(shape)
    weights = np.random.default_rng(2).standard_normal((3,) * len(shape))
    footprint = np.ones((3,) * len(shape), bool)
    footprint.flat[0] = False
    calls = [("gaussian_filter", 1.5), ("gaussian_filter", [1.0] * len(shape)), ("uniform_filter", 5), ("sobel",),
             ("laplace",), ("gaussian_laplace", 1.2), ("correlate", weights), ("convolve", weights), ("minimum_filter", 5),
             ("maximum_filter", None, footprint), ("grey_closing", 3), ("white_tophat", 3), ("morphological_gradient", 3),
             ("grey_erosion", None, footprint), ("grey_dilation", None, None, weights)]
    with scimetal.device("cpu"):
        for name, *args in calls:
            np.testing.assert_array_equal(getattr(ndimage, name)(x, *args), getattr(scipy.ndimage, name)(x, *args), err_msg=name)
        np.testing.assert_array_equal(ndimage.median_filter(x, 3), scipy.ndimage.median_filter(x, 3))


def test_size_warning_is_raised_once_for_small_inputs():
    x = np.random.default_rng(1).standard_normal((40, 40))
    with pytest.warns(UserWarning, match="ignoring size") as caught:
        ndimage.minimum_filter(x, size=3, footprint=np.eye(3, dtype=bool))
    assert len([w for w in caught if "ignoring size" in str(w.message)]) == 1


def test_large_inputs_can_still_be_resized():
    x = np.ones((1500, 1500), "f4")
    for _ in range(3):
        ndimage.median_filter(x, 3)
    x.resize((3000, 1500))
    assert not x[1500:].any()


def test_repeated_arrays_are_read_in_place_and_stay_ordinary(monkeypatch):
    from scimetal import _adopt, _native
    if not _native.has_metal():
        pytest.skip("needs Metal")
    monkeypatch.setattr(_adopt, "ENABLED", True)
    import time
    x = np.random.default_rng(3).random((1500, 1500), "f4")
    want = ndimage.median_filter(x.copy(), 3)
    for _ in range(3):
        np.testing.assert_array_equal(ndimage.median_filter(x, 3), want)
        time.sleep(0.02)
    assert _adopt._seen[id(x)].handles
    x[100:200] = 7          # written in place: the next call must see it
    np.testing.assert_array_equal(ndimage.median_filter(x, 3), ndimage.median_filter(x.copy(), 3))
    np.testing.assert_array_equal(ndimage.median_filter(x[5:], 3), ndimage.median_filter(x[5:].copy(), 3))
    key = id(x)
    del x
    assert key not in _adopt._seen


def test_route_options_are_private_to_a_call():
    first = _native.route_options()
    before = first.execution
    first.execution = _native.SM_EXECUTION_CPU if before != _native.SM_EXECUTION_CPU else _native.SM_EXECUTION_GPU
    assert _native.route_options().execution == before
