"""The CPU engines of the linear filters against SciPy, byte for byte, on arrays that keep many lanes busy.

The engines split an array by its shape: runs of rows, tiles of columns, strips
that wait for each other. They choose kernels by window, dtype and the size of
the result. These tests go through shapes that reach every way of splitting, and
through values that make the float32 kernels fall back to SciPy's exact
operations. Small arrays are test_ndimage_filters.py's.
"""
import threading

import numpy as np
import pytest
import scipy.ndimage as sn

import scimetal
import scimetal.ndimage as mn

with scimetal.precision("strict"), scimetal.device("cpu"):
    mn.correlate1d(np.zeros(4), [1.0])
    if scimetal.last_route().engine != "cpu":
        pytest.skip(f"no native ndimage filters: {scimetal.last_route().reason}", allow_module_level=True)

MODES = ("reflect", "constant", "nearest", "mirror", "wrap")
# One long row; few long rows; many short ones; images; stacks of each kind.
SHAPES = ((70000,), (1, 70000), (5, 30000), (16, 9000), (40, 9000), (100, 6000), (9000, 40), (700, 900), (3, 300, 300),
          (30, 120, 130), (48, 100, 120), (300, 20, 90), (12, 11, 13, 70))
DTYPES = ("f8", "f4", "u1", "i2", "u4", "i8", "?")
FILTERS = ("gaussian_filter", "gaussian_filter1d", "uniform_filter", "uniform_filter1d", "correlate1d", "convolve1d",
           "sobel", "prewitt", "laplace", "gaussian_laplace", "gaussian_gradient_magnitude", "correlate", "convolve")


def values(rng, shape, dtype, special=False):
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.random(shape) < 0.5
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        return rng.integers(limits.min, limits.max, shape, dtype=dtype, endpoint=True)
    a = (rng.standard_normal(shape) * 10.0 ** rng.integers(-3, 5)).astype(dtype)
    if special:
        chosen = rng.random(shape)
        for value, low in ((np.nan, 0.0), (np.inf, 0.0002), (-np.inf, 0.0004), (-0.0, 0.0006), (np.finfo(dtype).tiny / 8, 0.05)):
            a[(chosen >= low) & (chosen < low + (0.0002 if low < 0.0006 else 0.03))] = value
    return a


def window(rng, size):
    """Weights that are symmetric, antisymmetric or neither: each kind has kernels of its own."""
    w = rng.standard_normal(size)
    return (w, w + w[::-1], w - w[::-1])[rng.integers(3)]


def arguments(rng, name, shape):
    """Random arguments of a filter: positional ones and keywords."""
    ndim = len(shape)
    axis = int(rng.integers(-ndim, ndim))
    one = {"mode": str(rng.choice(MODES)), "cval": float(rng.choice([0.0, 1.5, -3.25]))}
    each = dict(one, mode=[str(rng.choice(MODES)) for _ in shape])
    sigma = float(rng.choice([0.6, 1.0, 2.0, 3.0]))
    size = int(rng.integers(2, 30))
    origin = int(rng.integers(-(size // 2), (size - 1) // 2 + 1))
    if name == "gaussian_filter":
        return (sigma,), dict(each, order=int(rng.integers(0, 3)))
    if name == "gaussian_filter1d":
        return (sigma,), dict(one, axis=axis)
    if name == "uniform_filter":
        return ([int(v) for v in rng.integers(1, 12, ndim)],), each
    if name == "uniform_filter1d":
        return (size,), dict(one, axis=axis, origin=origin)
    if name in ("correlate1d", "convolve1d"):
        return (window(rng, size),), dict(one, axis=axis, origin=origin)
    if name in ("sobel", "prewitt"):
        return (), dict(each, axis=axis)
    if name in ("correlate", "convolve"):
        weights = rng.standard_normal([int(min(v, n)) for v, n in zip(rng.integers(1, (40, 7, 4, 3)[ndim - 1], ndim), shape)])
        weights[rng.random(weights.shape) < 0.1] = 0.0
        return (weights,), one
    return () if name == "laplace" else (min(sigma, 2.0),), each


def assert_same_bits(name, a, args, kwargs):
    with np.errstate(all="ignore"):
        want = getattr(sn, name)(a, *args, **kwargs)
        with scimetal.precision("strict"), scimetal.device("cpu"):
            got = getattr(mn, name)(a, *args, **kwargs)
    assert scimetal.last_route().engine == "cpu"
    assert got.dtype == want.dtype and got.shape == want.shape
    if got.tobytes() != want.tobytes():
        different = np.argwhere(np.asarray(got != want))
        pytest.fail(f"{name}{args!r} {kwargs!r} on {a.dtype} {a.shape}: {len(different)} values differ, first at "
                    f"{different[:1].tolist()}")


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_every_way_to_split_matches_scipy(name, shape):
    rng = np.random.default_rng([FILTERS.index(name), SHAPES.index(shape)])
    # Always float64 and float32, and the integers in turn.
    for dtype in ("f8", "f4", DTYPES[2 + (FILTERS.index(name) + SHAPES.index(shape)) % 5]):
        args, kwargs = arguments(rng, name, shape)
        assert_same_bits(name, values(rng, shape, dtype), args, kwargs)


@pytest.mark.parametrize("name", FILTERS)
def test_special_values_match_scipy(name):
    rng = np.random.default_rng(FILTERS.index(name))
    for shape in ((400, 700), (24, 90, 110)):
        for dtype in ("f8", "f4"):
            args, kwargs = arguments(rng, name, shape)
            assert_same_bits(name, values(rng, shape, dtype, special=True), args, kwargs)


@pytest.mark.parametrize("dtype", [np.uint8, np.int8])
def test_byte_dense_truncation_boundaries(dtype):
    # Odd row count and a partial vector at the right edge. Include integer
    # sums that wrap on store and a coefficient one ulp below an integer.
    rng = np.random.default_rng(350)
    limits = np.iinfo(dtype)
    a = rng.integers(limits.min, limits.max + 1, (257, 1053), dtype=dtype)
    weights = rng.integers(-10, 11, (5, 5)).astype(np.float64)
    for kernel in (np.ones((5, 5)), np.eye(5), weights, np.ones((5, 5)) / 25):
        assert_same_bits("correlate", a, (kernel,), dict(mode="reflect"))
        assert_same_bits("convolve", a, (kernel,), dict(mode="constant", cval=-0.25, origin=(1, -1)))
    # Keep the norm small enough to take the bounded float32 path. Some
    # values round across an integer and must be recomputed in double.
    weights.fill(0.)
    weights[2, 2:4] = [np.nextafter(1., 0.), -1.]
    assert_same_bits("correlate", a, (weights,), dict(mode="wrap"))


@pytest.mark.parametrize("dtype", ["f8", "f4"])
def test_vertical_asymmetric_fir_partial_tiles(dtype):
    # Exercise a final unpaired row and column tails shorter and longer than a vector block.
    rng = np.random.default_rng(172)
    weights = rng.standard_normal(9)
    for width in (4099, 4107):
        a = values(rng, (67, width), dtype)
        assert_same_bits("convolve1d", a, (weights,), dict(axis=0, mode="constant", cval=-1.25, origin=2))
        assert_same_bits("correlate1d", a, (weights,), dict(axis=0, mode="wrap", origin=-1))


@pytest.mark.parametrize("dtype", ["f8", "f4", "u1", "i4"])
@pytest.mark.parametrize("shape", [(1300, 1100), (260, 5000), (70, 200, 300)], ids=lambda s: "x".join(map(str, s)))
def test_uniform_strips_match_scipy(dtype, shape):
    rng = np.random.default_rng([SHAPES.index((40, 9000)), len(shape)])
    a = values(rng, shape, dtype)
    for i, size in enumerate((2, 3, 9, 17, 48, 65)):
        origin = (0, -(size // 2), (size - 1) // 2)[i % 3]
        mode = MODES[i % len(MODES)]
        assert_same_bits("uniform_filter", a, (size,), {"mode": mode, "cval": 7.25, "origin": origin})
        for axis in range(a.ndim):
            assert_same_bits("uniform_filter1d", a, (size,), {"axis": axis, "mode": mode, "cval": -1.0, "origin": origin})


# Long symmetric windows on float32 use fewer operations than SciPy where a bound proves that the rounded
# result does not depend on them. These inputs sit on rounding boundaries, or outside what the bound covers.
def hard_values(rng, kind, shape):
    a = rng.standard_normal(shape).astype(np.float32)
    if kind == "ties":
        a = rng.integers(-(1 << 24), 1 << 24, shape).astype(np.float32) * np.float32(2.0 ** int(rng.integers(-140, 90)))
    elif kind == "small integers":
        a = rng.integers(0, 4, shape).astype(np.float32)
    elif kind == "mostly zero":
        a[rng.random(shape) < 0.95] = 0.0
        a[rng.random(shape) < 0.3] *= -1
    elif kind == "zeros":
        a = np.where(rng.random(shape) < 0.5, np.float32(-0.0), np.float32(0.0))
    elif kind == "all scales":
        a *= np.exp2(rng.integers(-149, 127, shape)).astype(np.float32)
    elif kind == "subnormal":
        a *= np.float32(1e-42)
    elif kind == "near overflow":
        a *= np.float32(3e38)
    elif kind == "not finite":
        a.reshape(-1)[rng.integers(0, a.size, 40)] = rng.choice(np.array([np.nan, np.inf, -np.inf], np.float32), 40)
    elif kind == "steps":
        a = np.kron(rng.random((shape[0] // 16 + 1, shape[1] // 16 + 1)), np.ones((16, 16)))[:shape[0], :shape[1]].astype(np.float32)
    return a


def long_window(rng):
    half = int(rng.integers(10, 40))
    kind = rng.integers(3)
    if kind == 0:
        w = rng.standard_normal(half + 1)
    elif kind == 1:  # powers of two: exact sums and ties
        w = np.exp2(rng.integers(-30, 1, half + 1).astype(float))
    else:
        w = rng.standard_normal(half + 1) * np.exp2(rng.integers(-300, 100))
    full = np.concatenate([w[::-1], w[1:]])
    if rng.random() < 0.5:
        full[:half] *= -1
        full[half] = 0
    return full


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["normal", "ties", "small integers", "mostly zero", "zeros", "all scales", "subnormal",
                                  "near overflow", "not finite", "steps"])
def test_float32_rounding_matches_scipy(kind):
    rng = np.random.default_rng(len(kind))
    for i in range(18):
        shape = (int(rng.integers(1, 200)), int(rng.integers(8, 700)))
        a = hard_values(rng, kind, shape)
        kwargs = {"mode": MODES[i % 5], "cval": float(rng.choice([0.0, -0.0, 1.5, np.nan, np.inf, 1e39, 1e-46]))}
        if i % 3 == 0:
            assert_same_bits("gaussian_filter", a, (float(rng.uniform(2.5, 9)),), dict(kwargs, order=i % 2))
        elif i % 3 == 1:
            assert_same_bits("correlate1d", a, (long_window(rng),), dict(kwargs, axis=i % 2))
        else:
            assert_same_bits("gaussian_laplace", a, (float(rng.uniform(2.5, 6)),), kwargs)


def test_concurrent_calls_match_scipy():
    """Calls from several threads: lanes keep workspaces for themselves, and calls share a few."""
    rng = np.random.default_rng(5)
    work = []
    for i, name in enumerate(FILTERS):
        shape = ((500, 640), (40, 90, 100), (2, 60000))[i % 3]
        a = values(rng, shape, ("f8", "f4", "u1")[i % 3])
        args, kwargs = arguments(rng, name, shape)
        work.append((name, a, args, kwargs, getattr(sn, name)(a, *args, **kwargs).tobytes()))
    wrong = []

    def run(first):
        with scimetal.precision("strict"), scimetal.device("cpu"):
            for i in range(3 * len(work)):
                name, a, args, kwargs, want = work[(first + i) % len(work)]
                if getattr(mn, name)(a, *args, **kwargs).tobytes() != want:
                    wrong.append(name)

    threads = [threading.Thread(target=run, args=(2 * i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong
