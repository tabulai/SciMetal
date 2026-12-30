"""The fused FFT convolution engines (src/signal/fused_conv.hpp) and the CPU filter for one real axis.

Random shapes, dtypes, modes and functions against SciPy in double precision.
Run as a script, the module checks random calls with one engine forced:
``SCIMETAL_FUSED_CONV=cpu python test_signal_fused.py 200``.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import scipy.signal as ss

if __name__ == "__main__" and not os.environ.get("SCIMETAL_TEST_INSTALLED"):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

import scimetal
import scimetal.signal as ms

if __name__ != "__main__":
    import pytest

    @pytest.fixture(scope="module", autouse=True)
    def metal():
        with scimetal.device("gpu"), scimetal.precision("fast"):
            ms.fftconvolve(np.ones(64, np.float32), np.ones(17, np.float32))
            if scimetal.last_route().engine != "gpu":
                pytest.skip(f"no GPU engine: {scimetal.last_route().reason}")


def draw_length(rng, top):
    if rng.random() < 0.3:
        return int(rng.integers(1, 10))
    if rng.random() < 0.4:  # around powers of two, where the block lengths change
        return max(1, int(2 ** rng.integers(1, int(np.log2(top)) + 1)) + int(rng.integers(-2, 3)))
    return int(np.exp(rng.uniform(0, np.log(top))))


def draw_array(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def draw_call(rng):
    """A function's name, two inputs and its keywords."""
    ndim = 1 if rng.random() < 0.5 else 2
    top = 20000 if ndim == 1 else 160
    shape1, shape2 = (tuple(draw_length(rng, top) for _ in range(ndim)) for _ in range(2))
    mode = str(rng.choice(["full", "same", "valid"]))
    if mode == "valid":  # one input must be at least as long along every axis
        large, small = tuple(map(max, shape1, shape2)), tuple(map(min, shape1, shape2))
        shape1, shape2 = (large, small) if rng.random() < 0.6 else (small, large)
    dtype = str(rng.choice(["f4", "f8", "c8", "c16"]))
    name = str(rng.choice(["fftconvolve", "oaconvolve", "convolve", "correlate"]))
    keywords = {"mode": mode}
    if name in ("convolve", "correlate"):
        keywords["method"] = str(rng.choice(["fft", "auto"]))
    return name, draw_array(rng, shape1, dtype), draw_array(rng, shape2, dtype), keywords


def reference(name, in1, in2, keywords):
    wide = np.complex128 if in1.dtype.kind == "c" else np.float64
    return getattr(ss, name)(in1.astype(wide), in2.astype(wide), **keywords)


def check(name, in1, in2, keywords):
    ours = getattr(ms, name)(in1, in2, **keywords)
    route = scimetal.last_route()
    ref = reference(name, in1, in2, keywords)
    call = f"{name} {in1.shape} {in2.shape} {in1.dtype} {keywords} on {route.engine} in {route.compute_dtype}"
    assert ours.shape == ref.shape and ours.dtype == in1.dtype, call
    double = in1.dtype.char in "dD" and route.compute_dtype in ("float64", "complex128", "as given")
    error = np.abs(ours - ref).max() / (np.linalg.norm(in1) * np.linalg.norm(in2))
    assert error <= (2e-14 if double else 8e-7), f"{call}: {error:.1e}"
    return route


def random_calls(seed, cases):
    rng = np.random.default_rng(seed)
    engines = set()
    for _ in range(cases):
        engines.add(check(*draw_call(rng)).engine)
    return engines


def script(cases):
    warnings.simplefilter("ignore")
    scimetal.set_small_inputs("native")
    engines = random_calls(1, cases)
    assert os.environ["SCIMETAL_FUSED_CONV"] in engines, engines
    if os.environ["SCIMETAL_FUSED_CONV"] == "cpu":
        # Complete float32 overlap-save blocks, unaligned starts and a partial tail.
        rng = np.random.default_rng(63)
        x = rng.standard_normal((1 << 20) + 7, dtype=np.float32)
        with scimetal.device("auto"), scimetal.precision("fast"):
            for mode, taps in (("full", 63), ("same", 64), ("valid", 65)):
                w = rng.standard_normal(taps, dtype=np.float32)
                actual = ms.correlate(x, w, mode=mode, method="fft")
                # Fast FFT convolution uses the Metal build's planner even
                # when it selects a CPU kernel. Other builds defer to SciPy.
                if not scimetal._native.has_metal():
                    np.testing.assert_array_equal(actual, ss.correlate(x, w, mode=mode, method="fft"))
                    continue
                assert scimetal.last_route().engine == "cpu", scimetal.last_route()
                expected = ss.correlate(x.astype(np.float64), w.astype(np.float64), mode=mode, method="direct")
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-5)
            # An interior NaN must disqualify the FFT shortcut for method="auto".
            x[x.size // 2] = np.nan
            actual = ms.correlate(x, w)
            expected = ss.correlate(x, w, method="direct")
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))


if __name__ == "__main__":
    script(int(sys.argv[1]))
    sys.exit()


@pytest.mark.filterwarnings("ignore::scimetal.PrecisionWarning")
@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_random_calls(device):
    with scimetal.device(device), scimetal.precision("fast"):
        engines = random_calls(2, 150)
    assert ("cpu" if device == "auto" else "gpu") in engines


@pytest.mark.parametrize("engine", ["cpu", "gpu"])
def test_random_calls_forced(engine):
    env = {**os.environ, "SCIMETAL_FUSED_CONV": engine}
    done = subprocess.run([sys.executable, __file__, "150"], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("device", ["auto", "gpu"])
@pytest.mark.parametrize("dtype", ["f4", "f8", "c8", "c16"])
@pytest.mark.parametrize("shape1,shape2", [
    ((2, 5000), (2, 5000)), ((5000, 2), (4500, 2)), ((3, 4200), (4200, 3)),  # no block length fits one engine
    ((40, 6000), (30, 1900)), ((9, 8000), (8, 8100)), ((9, 4090), (8, 4100)),  # rows of 8192 points
    ((6000, 40), (1900, 30)), ((8000, 9), (8100, 8)), ((4090, 9), (4100, 8)),  # columns of 8192 and 16384
    ((4100, 300), (4000, 30)), ((9000, 9), (8200, 8)),
    ((300000,), (5000,)), ((70000,), (60000,)), ((600, 500), (31, 40)), ((5000, 40), (3, 20)),
])
def test_long_axes(shape1, shape2, dtype, device):
    rng = np.random.default_rng(3)
    with warnings.catch_warnings(), scimetal.precision("fast"), scimetal.device(device):
        warnings.simplefilter("ignore", scimetal.PrecisionWarning)
        for name, mode in (("fftconvolve", "full"), ("correlate", "same")):
            keywords = {"mode": mode, **({"method": "fft"} if name == "correlate" else {})}
            check(name, draw_array(rng, shape1, dtype), draw_array(rng, shape2, dtype), keywords)


@pytest.fixture
def default_small_inputs():
    scimetal.set_small_inputs("scipy")
    yield
    scimetal.set_small_inputs("native")  # as in conftest.py


def test_small_doubles_keep_their_precision(default_small_inputs):
    """Calls below the GPU crossover stay in double precision, on whichever route."""
    rng = np.random.default_rng(4)
    with scimetal.precision("fast"):
        for shape1, shape2 in (((300,), (40,)), ((9000,), (9000,)), ((40, 50), (30, 7)), ((2, 5400), (2, 5400)), ((5400, 2), (5400, 2))):
            in1, in2 = draw_array(rng, shape1, "f8"), draw_array(rng, shape2, "f8")
            ours, ref = ms.fftconvolve(in1, in2), ss.fftconvolve(in1, in2)
            assert np.abs(ours - ref).max() <= 1e-14 * np.linalg.norm(in1) * np.linalg.norm(in2)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::scimetal.PrecisionWarning")
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", ["f4", "f8", "c8"])
def test_nonfinite_values_spread(dtype, value):
    """Also those that no value of the result depends on: SciPy transforms them too."""
    rng = np.random.default_rng(5)
    for n1, n2, at in ((10, 1514, 3), (10, 1514, 1500), (200, 40000, 5), (40000, 200, 39999), (3000, 2000, 700)):
        for which in (0, 1):
            arrays = [draw_array(rng, (n1,), dtype), draw_array(rng, (n2,), dtype)]
            arrays[which][at % arrays[which].size] = value
            for name, keywords in (("fftconvolve", {}), ("oaconvolve", {}), ("correlate", {"method": "fft"})):
                ours = getattr(ms, name)(*arrays, mode="same", **keywords)
                ref = getattr(ss, name)(*arrays, mode="same", **keywords)
                assert np.isfinite(ours).any() == np.isfinite(ref).any(), (name, n1, n2, at, which, scimetal.last_route())


@pytest.mark.parametrize("policy", ["fast", "strict"])
@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_direct_filter(dtype, policy):
    """One real axis: every length of the blocks and their edges, with values that must not spread."""
    rng = np.random.default_rng(6)
    with scimetal.precision(policy), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for case in range(250):
            n1, n2 = int(rng.integers(1, 90)), int(rng.integers(1, 40))
            in1, in2 = draw_array(rng, (n1,), dtype), draw_array(rng, (n2,), dtype)
            if case % 3 == 0:
                in1[rng.integers(n1)] = rng.choice([np.nan, np.inf, -np.inf, -0.0])
            if case % 5 == 0:
                in1[:] = -0.0
            for mode in ("full", "same") if n1 < n2 else ("full", "same", "valid"):
                for name in ("convolve", "correlate"):
                    ours = getattr(ms, name)(in1, in2, mode=mode, method="direct")
                    ref = getattr(ss, name)(in1, in2, mode=mode, method="direct")
                    assert ours.dtype == ref.dtype
                    np.testing.assert_array_equal(np.isnan(ours), np.isnan(ref))
                    finite = np.isfinite(ref)
                    np.testing.assert_array_equal(ours[~finite], ref[~finite])
                    bound = 2 * n2 * np.finfo(dtype).eps * np.abs(in2).max() * np.max(np.abs(in1), initial=0, where=np.isfinite(in1))
                    assert np.abs(ours[finite] - ref[finite]).max(initial=0) <= bound


def test_method_prediction_is_remembered_per_policy():
    in1, in2 = np.ones(5000), np.ones(400)
    for _ in range(2):
        assert ms.choose_conv_method(in1, in2) == ss.choose_conv_method(in1, in2)
        assert scimetal.last_route().function == "signal.choose_conv_method"
    with scimetal.precision("strict"):
        ms.choose_conv_method(in1, in2)
        assert scimetal.last_route().policy == "strict"


@pytest.mark.parametrize("policy", ["fast", "strict"])
def test_nothing_convolved_with_huge_numbers_is_nothing(policy):
    # In single precision the numbers would be infinite, and their products with zero NaN.
    with scimetal.precision(policy):
        for shape, window in (((300, 310), (9, 8)), ((900, 1000), (40, 30)), ((200_000,), (300,))):
            zeros, huge = np.zeros(shape), np.full(window, 1e300)
            for name in ("fftconvolve", "oaconvolve", "convolve", "correlate"):
                np.testing.assert_array_equal(getattr(ms, name)(zeros, huge), getattr(ss, name)(zeros, huge) * 0, strict=True)
