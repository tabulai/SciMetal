"""The CPU engines for rank filters and morphology against SciPy, on random windows and data."""
import threading

import numpy as np
import pytest
import scipy.ndimage as sp_nd

import scimetal
import scimetal.ndimage as sm_nd

MODES = ("reflect", "constant", "nearest", "mirror", "wrap")
DTYPES = ("f8", "f4", "u1", "i1", "u2", "i2", "u4", "i4", "i8", "?")


def _data(rng, shape, dtype, special=None):
    if dtype == "?":
        return rng.random(shape) < 0.5
    if np.dtype(dtype).kind in "iu":
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)
    x = np.round(rng.standard_normal(shape), int(rng.integers(0, 4))).astype(dtype)
    if special == "nan":
        x[rng.random(shape) < rng.choice([0.002, 0.2])] = np.nan
    elif special == "nan border":
        x[: shape[0] // 2] = np.nan
    elif special == "masked":  # leaves zeros of both signs
        x[..., : shape[-1] // 2] *= 0
    return x


def _shape(rng):
    ndim = int(rng.integers(2, 4))
    return tuple(int(n) for n in rng.integers(1, {2: 90, 3: 22}[ndim], ndim))


def _same(name, x, *args, **kwargs):
    with scimetal.device("cpu"), scimetal.precision("strict"):
        actual = getattr(sm_nd, name)(x, *args, **kwargs)
        assert scimetal.last_route().engine == "cpu"
    expected = getattr(sp_nd, name)(x, *args, **kwargs)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected, err_msg=f"{name} {x.dtype} {x.shape} {args} {kwargs}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_rank_filters_of_any_window(dtype):
    rng = np.random.default_rng(DTYPES.index(dtype))
    for _ in range(25):
        x = _data(rng, _shape(rng), dtype, rng.choice(["nan", "nan border", "masked", ""]))
        footprint = rng.random(rng.integers(1, {2: 9, 3: 5}[x.ndim], x.ndim)) < rng.choice([0.5, 1])
        footprint.flat[0] = True
        _same("rank_filter", x, int(rng.integers(footprint.sum())), footprint=footprint, mode=str(rng.choice(MODES)),
              cval=float(rng.integers(3)))


@pytest.mark.parametrize("dtype", ["f8", "f4", "u1", "i2", "i4"])
@pytest.mark.parametrize("shape,size", [((30000,), 301), ((5, 5000), (1, 333)), ((3000, 7), (401, 1))])
def test_rank_filters_of_long_line_windows(dtype, shape, size):
    rng = np.random.default_rng(1)
    x = _data(rng, shape, dtype)
    if x.dtype.kind == "f":
        x += 0  # signals with a -0.0 go to SciPy
    for mode in MODES:
        _same("percentile_filter", x, float(rng.choice([1, 40, 50, 99])), size=size, mode=mode)


@pytest.mark.parametrize("special", ["", "nan", "nan border", "masked"])
@pytest.mark.parametrize("dtype", ["f8", "f4"])
def test_separable_min_max_of_special_values(dtype, special):
    rng = np.random.default_rng(2)
    for _ in range(25):
        x = _data(rng, _shape(rng), dtype, special)
        axis = int(rng.integers(x.ndim))
        size = int(rng.integers(2, 2 * x.shape[axis] + 2))
        _same(str(rng.choice(["minimum_filter1d", "maximum_filter1d"])), x, size, axis=axis, mode=str(rng.choice(MODES)),
              cval=float(rng.choice([0, -1.5, np.nan])), origin=int(rng.integers(-(size // 2), (size - 1) // 2 + 1)))


@pytest.mark.parametrize("dtype", ["f8", "f4", "u1", "i2"])
@pytest.mark.parametrize("name", ["grey_opening", "grey_closing", "morphological_gradient", "morphological_laplace",
                                  "white_tophat", "black_tophat"])
def test_composites_in_one_sweep(name, dtype):
    rng = np.random.default_rng(3)
    y, x = np.ogrid[-3:4, -3:4]
    disk = x * x + y * y <= 9
    for shape in ((61, 200), (3, 40), (64, 64)):
        image = _data(rng, shape, dtype)
        if dtype == "i2":
            image //= 8  # SciPy subtracts in the input's type
        for mode in MODES:
            _same(name, image, size=(5, 4), mode=mode)
            _same(name, image, footprint=disk, mode=mode)


def test_short_calls_from_many_threads():
    rng = np.random.default_rng(4)
    images = [_data(rng, (256, 300), dtype) for dtype in ("f8", "f4", "u1", "i2")]
    expected = [(sp_nd.median_filter(x, 3), sp_nd.minimum_filter(x, 7)) for x in images]
    failures = []

    def work():
        with scimetal.device("cpu"):
            for _ in range(40):
                for x, (median, minimum) in zip(images, expected):
                    if not (np.array_equal(sm_nd.median_filter(x, 3), median)
                            and np.array_equal(sm_nd.minimum_filter(x, 7), minimum)):
                        failures.append(x.dtype)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures


def test_fast_median_of_many_nans_agrees_where_there_are_none():
    x = np.random.default_rng(5).standard_normal((1200, 1200)).astype("f4")
    x[np.random.default_rng(6).random(x.shape) < 0.01] = np.nan
    with scimetal.device("auto"), scimetal.precision("fast"):
        actual = sm_nd.median_filter(x, 5)
    clean = sp_nd.maximum_filter(np.isnan(x), 5) == 0
    assert 0.5 < clean.mean() < 0.9
    np.testing.assert_array_equal(actual[clean], sp_nd.median_filter(x, 5)[clean])
