"""scimetal.fft._exact: SciPy's transforms on many threads, bit for bit what one worker computes."""
import collections
import platform

import numpy as np
import pytest
import scipy.fft

import scimetal
import scimetal.fft as mfft
from scimetal import _native
from scimetal.fft import _exact, _native_fft
from scimetal.fft._native_fft import C2R, FORWARD, INVERSE, R2C

pytestmark = pytest.mark.skipif(not _exact.KNOWN or _exact.thread_limit() < 2,
                                reason="SciPy's threads are unknown or few")
requires_neon = pytest.mark.skipif(platform.machine().lower() not in {"arm64", "aarch64"},
                                   reason="the native power-of-two FFT kernels require AArch64")


def same(result, reference):
    return result.dtype == reference.dtype and result.shape == reference.shape and result.tobytes() == reference.tobytes()


def random(rng, shape, dtype):
    dtype = np.dtype(dtype)
    if dtype.kind == "i":
        return rng.integers(-1000, 1000, shape).astype(dtype)
    real = np.float32 if dtype.char in "fF" else np.float64
    x = rng.standard_normal(shape, dtype=real)
    return (x + 1j * rng.standard_normal(shape, dtype=real)).astype(dtype) if dtype.kind == "c" else x


def test_the_number_of_threads_matters():
    # What all of this is about: rows left over from the SIMD groups differ.
    x = random(np.random.default_rng(0), (213, 1000), np.complex128)
    one = scipy.fft.fft(x, workers=1)
    count = _exact.workers(x, FORWARD, x.shape, [1], 16)
    assert same(scipy.fft.fft(x, workers=count), one)
    assert any(not same(scipy.fft.fft(x, workers=n), one) for n in range(2, _exact.thread_limit() + 1))


@requires_neon
@pytest.mark.parametrize("n", [1024, 2048, 4096, 65536])
def test_native_complex_rows_in_place(n):
    # Four-step FFTs reuse the input rows for both the twiddled and final passes.
    x = random(np.random.default_rng(4), (4, n), np.complex128)
    expected = np.empty_like(x)
    for twiddle in ([0, n] if n < 65536 else [0]):
        actual = x.copy()
        assert _native_fft.exact_c2c_pow2_c128(x, expected, len(x), n, True, twiddle)
        assert _native_fft.exact_c2c_pow2_c128(actual, actual, len(x), n, True, twiddle)
        assert same(actual, expected)


@requires_neon
def test_native_real_fft_in_place_intermediate_rows():
    # This length uses 2048- and 1024-point in-place transforms on scratch rows.
    n = 1 << 22
    x = random(np.random.default_rng(5), n, np.float64)
    expected = scipy.fft.rfft(x, norm="forward", workers=1)
    actual = np.empty_like(expected)
    assert _native_fft.exact_r2c_1d_pow2(x, actual, n, 1.0 / n)
    assert same(actual, expected)


@pytest.mark.parametrize("shape,kind,function", [
    ((64, 4096), FORWARD, "fft"), ((512, 512), FORWARD, "fft2"), ((512, 512), INVERSE, "ifft2"),
    ((512, 512), R2C, "rfft2"), ((512, 257), C2R, "irfft2"), ((64, 64, 64), FORWARD, "fftn"),
    ((64, 64, 64), INVERSE, "ifftn"), ((64, 64, 64), R2C, "rfftn"), ((64, 64, 33), C2R, "irfftn"),
    ((1 << 18,), FORWARD, "fft"), ((3 << 17,), INVERSE, "ifft"), ((1 << 19,), R2C, "rfft"), ((250001,), R2C, "rfft"),
    ((200, 1000), R2C, "rfft"), ((200, 501), C2R, "irfft")])
def test_strict_double_transforms_use_threads(shape, kind, function):
    x = random(np.random.default_rng(1), shape, np.float64 if kind == R2C else np.complex128)
    reference = getattr(scipy.fft, function)(x, workers=1)
    with scimetal.precision("strict"):
        result = getattr(mfft, function)(x)
        route = scimetal.last_route()
    assert route.engine == "scipy" and "strict" in route.reason
    if len(shape) > 1 or kind != R2C or shape[0] % 2 == 0:
        assert "SciPy with workers=" in route.reason or "pass by pass" in route.reason, route.reason
    assert same(result, reference)


def test_random_strict_calls():
    rng = np.random.default_rng(2)
    smooth = np.array([2**a * 3**b * 5**c * 7**d for a in range(11) for b in range(3) for c in range(3) for d in range(2)])
    smooth = smooth[smooth <= 2048]
    how = collections.Counter()
    while sum(how.values()) < 150:
        ndim = int(rng.integers(1, 5))
        shape = (int(rng.integers(1 << 16, 1 << 19)),) if ndim == 1 else tuple(
            int(n) if rng.random() < 0.7 else int(rng.integers(2, 500)) for n in rng.choice(smooth, ndim))
        if not 1 << 16 <= np.prod(shape) <= 1 << 19:
            continue
        function = str(rng.choice(["fft", "ifft", "rfft", "irfft"] + ["fftn", "ifftn", "rfftn", "irfftn"] * (ndim > 1)))
        dtype = str(rng.choice(["f8", "i4", "f4"] if function[0] == "r" else ["f8", "c16", "c16", "f4", "c8"]))
        x = random(rng, shape, dtype)
        layout = rng.integers(5)
        if layout == 0:
            x = np.asfortranarray(x)
        elif layout == 1:
            x = x[::-1]
        options = {"norm": [None, "backward", "ortho", "forward"][rng.integers(4)]}
        if function[-1] == "n":
            options["axes"] = tuple(int(a) for a in rng.permutation(ndim)[:rng.integers(1, ndim + 1)])
            if rng.random() < 0.25:
                options["s"] = tuple(max(2, shape[a] + int(rng.integers(-3, 4))) for a in options["axes"])
        else:
            options["axis"] = int(rng.integers(-ndim, ndim))
            if rng.random() < 0.25:
                options["n"] = max(2, shape[options["axis"]] + int(rng.integers(-3, 4)))
        reference = getattr(scipy.fft, function)(x, workers=1, **options)
        with scimetal.precision("strict"), scimetal.device("cpu"):
            result = getattr(mfft, function)(x, **options)
            reason = scimetal.last_route().reason
        how["workers" if "workers=" in reason else "passes" if "pass by pass" in reason else "plain"] += 1
        assert same(result, reference), (function, shape, dtype, options, reason)
    assert how["workers"] > 50 and how["passes"], how


def test_passes_one_at_a_time():
    # _exact.by_passes on awkward little shapes, with any number of threads.
    names = {FORWARD: "fftn", INVERSE: "ifftn", R2C: "rfftn", C2R: "irfftn"}
    rng, done = np.random.default_rng(3), collections.Counter()
    while sum(done.values()) < 300:
        ndim = int(rng.integers(2, 5))
        shape = tuple(max(1, int(n)) for n in np.exp(rng.uniform(0, np.log(20000) / ndim * 1.5, ndim)))
        kind = [FORWARD, INVERSE, R2C, C2R][rng.integers(4)]
        axes = [int(a) for a in rng.permutation(ndim)[:rng.integers(1, ndim + 1)]]
        if kind == C2R:
            axes = [a for a in axes if a != ndim - 1] + [ndim - 1]
        x = random(rng, shape, np.float64 if kind == R2C else np.complex128)
        full = list(shape)
        if kind == C2R:
            full[-1] = 2 * (shape[-1] - 1) + int(rng.integers(2))
        if x.size < 4 or full[-1] < 1:
            continue
        if rng.random() < 0.1:
            x.flat[int(rng.integers(x.size))] = [np.nan, np.inf, 1e308, 5e-324, -0.0][rng.integers(5)]
        if not _exact.by_passes_applies(x, kind, full, axes):
            continue
        code = int(rng.integers(3))
        norm = ["backward", "ortho", "forward"][code if kind in (FORWARD, R2C) else 2 - code]
        options = {"s": [full[a] for a in axes]} if kind == C2R else {}
        reference = getattr(scipy.fft, names[kind])(x, axes=axes, norm=norm, workers=1, **options)
        before = x.tobytes()
        result = _exact.by_passes(x, kind, full, axes, code, int(rng.choice([2, 3, 4, 7, 8, 16])))
        assert same(result, reference), (names[kind], shape, full, axes, norm)
        assert x.tobytes() == before
        done[kind] += 1
    assert len(done) == 4


def test_shares_and_splits():
    assert _exact._shares(10, 4) == [3, 3, 2, 2] and _exact._shares(3, 8) == [1, 1, 1]
    for n in (1 << 17, 1 << 20, 3 << 18, 1000000):
        rows, columns = _exact._split(n)
        assert rows * columns == n and 0.25 < rows / columns < 4
    assert _exact._split(131101) == []  # prime
    assert _exact._common([64, 96], 2, 16) == 16 and _exact._common([64, 65], 2, 16) == 1
    assert _native.performance_cores() >= _exact.thread_limit() >= 2
