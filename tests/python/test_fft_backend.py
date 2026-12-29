"""scimetal.fft as a scipy.fft backend: plain scipy.fft calls run natively."""
import numpy as np
import pytest
import scipy.fft
import scipy.signal
from scipy._lib.uarray import BackendNotImplementedError

import scimetal
import scimetal.fft as mfft
from scimetal import _native
from scimetal._dispatch import counters

TOLERANCE = 5e-6
NAMES = ["fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "fftn", "ifftn", "rfft2", "irfft2", "rfftn", "irfftn"]


@pytest.fixture
def registered():
    if not _native.has_metal():
        pytest.skip("requires Metal GPU build")
    assert not mfft.registered()
    mfft.register()
    try:
        with scimetal.device("gpu"), scimetal.precision("fast"):
            yield
    finally:
        mfft.unregister()
        assert not mfft.registered()


def arrays(seed=0):
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((48, 1000))
    return real + 1j * rng.standard_normal((48, 1000)), real


def error(result, reference):
    return float(np.linalg.norm(result - reference) / np.linalg.norm(reference))


def tallies():
    return {name: tuple(counters[f"fft.{name}"]) for name in NAMES}


@pytest.mark.parametrize("backend", [False, True])
@pytest.mark.parametrize("shape,axes", [((256, 256), None), ((512, 256), None), (None, (1,)), ((512,), (0,))])
def test_single_use_fft_arguments_reach_scipy(backend, shape, axes):
    x = np.ones((256, 256), dtype=np.complex128)
    expected = scipy.fft.fftn(x, s=shape, axes=axes)
    options = dict(s=iter(shape) if shape else None, axes=iter(axes) if axes else None)
    with scimetal.precision("strict"), scipy.fft.set_backend(mfft.backend):
        result = (scipy.fft if backend else mfft).fftn(x, **options)
    np.testing.assert_array_equal(result, expected, strict=True)
    assert not np.shares_memory(result, x)


@pytest.mark.parametrize("backend", [False, True])
@pytest.mark.parametrize("options", [dict(n=-1), dict(n=(257,)), dict(axis=(1,)), dict(axis=None)])
def test_1d_validation_before_strict_fft_passes(backend, options):
    # These row counts make the exact engine split the transform into passes.
    x = np.ones((257, 257), dtype=np.complex128)
    with pytest.raises((TypeError, ValueError)) as error:
        scipy.fft.fft(x, **options)
    with scimetal.precision("strict"), scipy.fft.set_backend(mfft.backend):
        with pytest.raises(type(error.value)):
            (scipy.fft if backend else mfft).fft(x, **options)


def test_strict_fft_normalization_preserves_numpy_error_mode():
    x = np.full((257, 257), 5e-324, dtype=np.complex128)
    with scimetal.precision("strict"), np.errstate(under="raise"):
        expected = scipy.fft.fft(x, norm="ortho")
        actual = mfft.fft(x, norm="ortho")
        assert np.geterr()["under"] == "raise"
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_registered_backend_runs_scipy_fft_natively(registered):
    x, r = arrays()
    for name in NAMES:
        argument = r if name.startswith("r") else x
        mfft.unregister()
        exact = getattr(scipy.fft, name)(argument)
        mfft.register()
        before = tallies()
        result = getattr(scipy.fft, name)(argument)
        route = scimetal.last_route()
        assert route.function == f"fft.{name}" and route.engine == "gpu", str(route)
        after = tallies()
        assert after[name] == (before[name][0] + 1, before[name][1])
        assert {key: value for key, value in after.items() if key != name} == \
               {key: value for key, value in before.items() if key != name}
        assert result.dtype == exact.dtype and result.shape == exact.shape
        assert error(result, exact) < 2 * TOLERANCE
        assert result.tobytes() != exact.tobytes()   # single precision on the GPU, not SciPy's arithmetic


def test_arguments_reach_the_native_route(registered):
    x, r = arrays(1)
    cases = [("fft", (x, 512), {"norm": "ortho"}), ("fft", (x,), {"axis": 0}), ("ifft", (x, None, -1, "forward"), {}),
             ("rfft", (r,), {"n": 2048, "overwrite_x": True}), ("irfft", (x, 1999), {}),
             ("fft2", (x,), {"s": (48, 1024)}), ("fftn", (x,), {"axes": (1,), "workers": 1}),
             ("irfftn", (x,), {"s": (48, 1998)}), ("rfft2", (r,), {"norm": "forward"}), ("fft", (), {"x": x})]
    for name, args, kwargs in cases:
        mfft.unregister()
        exact = getattr(scipy.fft, name)(*args, **kwargs)
        mfft.register()
        result = getattr(scipy.fft, name)(*args, **kwargs)
        assert scimetal.last_route().engine == "gpu", (name, kwargs, str(scimetal.last_route()))
        assert result.dtype == exact.dtype and result.shape == exact.shape and error(result, exact) < 2 * TOLERANCE


def test_declined_calls_continue_to_scipy(registered):
    x, r = arrays(2)
    cases = [("fft", (np.tile(x, (1, 4))[:4, :3001].copy(),), {}),       # no plan for 3001 points
             ("fft", ([1.0, 2.0, 3.0],), {}),                             # not an array
             ("rfft", (r,), {"axis": 0}),                                 # real transform off the last axis
             ("fft2", (x,), {"s": (50, 1000)}),                           # resizing off the last axis
             ("fft", (x[:17, :64].copy(),), {"axis": 0})]                 # 17 points off the last axis
    for name, args, kwargs in cases:
        mfft.unregister()
        exact = getattr(scipy.fft, name)(*args, **kwargs)
        mfft.register()
        before = tallies()
        result = getattr(scipy.fft, name)(*args, **kwargs)
        route = scimetal.last_route()
        assert route.function == f"fft.{name}" and route.engine == "scipy", str(route)
        assert tallies()[name] == (before[name][0], before[name][1] + 1)
        if "workers=" in route.reason:
            np.testing.assert_allclose(result, exact, rtol=0, atol=1e-13 * np.abs(exact).max())
        else:
            assert result.tobytes() == exact.tobytes()
    # Policies decline through the backend exactly as through scimetal.fft.
    with scimetal.device("auto"):
        scipy.fft.fft(x[:2, :64].copy())
        assert scimetal.last_route().engine == "scipy" and "crossover" in scimetal.last_route().reason
    batch = np.tile(x, (4, 1))   # 192 000 points: enough for SciPy's threads to pay
    with scimetal.precision("strict"):
        mfft.unregister()
        exact_batch = scipy.fft.fft(batch)
        mfft.register()
        result = scipy.fft.fft(batch)
        route = scimetal.last_route()
        assert route.engine == "scipy" and "strict" in route.reason
        assert result.tobytes() == exact_batch.tobytes()
    with scimetal.device("cpu"):
        result = scipy.fft.fft(batch)
        route = scimetal.last_route()
        assert route.engine == "scipy" and "cpu" in route.reason
        cores = _native.performance_cores()
        if cores > 1:
            assert f"workers={cores}" in route.reason
            assert result.tobytes() == scipy.fft.fft(batch, workers=cores).tobytes()
        scipy.fft.fft(batch, workers=2)
        assert "workers=" not in scimetal.last_route().reason
        scipy.fft.fft(x)             # too little data to thread: as the caller made it
        assert "workers=" not in scimetal.last_route().reason


@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_large_integer_fft_preserves_low_bits(registered, device):
    # Adjacent integers around 2^24 collapse to the same float32, erasing
    # the entire Nyquist component when the GPU operates on the narrowed input.
    x = np.full(1 << 17, 1 << 24, dtype=np.int64)
    x[::2] += 1
    with scipy.fft.set_backend("scipy", only=True):
        expected = scipy.fft.rfft(x)
    assert expected[-1] == x.size // 2
    with scimetal.device(device):
        for transform in (mfft.rfft, scipy.fft.rfft):
            got = transform(x)
            route = scimetal.last_route()
            assert route.engine == "scipy" and "2^24" in route.reason
            np.testing.assert_array_equal(got, expected, strict=True)


def test_errors_and_other_functions_are_scipys(registered):
    x, r = arrays(3)
    with pytest.raises(ValueError, match="invalid number of data points"):
        scipy.fft.fft(x, 0)
    with pytest.raises(TypeError, match="real sequence"):
        scipy.fft.rfft(x)
    with pytest.raises(NotImplementedError):
        scipy.fft.fft(x, plan=object())
    with pytest.raises(TypeError):
        scipy.fft.fft(x, 8, -1, None, False, None, None)   # too many positional arguments
    # Functions without a native route are untouched.
    mfft.unregister()
    expected = (scipy.fft.dct(r), scipy.fft.hfft(x), scipy.fft.ihfft(r), scipy.fft.fftshift(r))
    mfft.register()
    before = tallies()
    for result, exact in zip((scipy.fft.dct(r), scipy.fft.hfft(x), scipy.fft.ihfft(r), scipy.fft.fftshift(r)), expected):
        assert result.tobytes() == exact.tobytes()
    assert tallies() == before
    assert scipy.fft.next_fast_len(1000) == 1000


def test_unregister_restores_scipys_backend():
    if not _native.has_metal():
        pytest.skip("requires Metal GPU build")
    x, r = arrays(4)
    with scimetal.device("gpu"):
        exact = {name: getattr(scipy.fft, name)(r if name.startswith("r") else x) for name in NAMES}
        mfft.register()
        mfft.register()   # idempotent
        assert mfft.registered()
        assert scipy.fft.fft(x).tobytes() != exact["fft"].tobytes()
        mfft.unregister()
        assert not mfft.registered()
        before = tallies()
        for name in NAMES:
            assert getattr(scipy.fft, name)(r if name.startswith("r") else x).tobytes() == exact[name].tobytes()
        assert tallies() == before
        mfft.unregister()  # harmless twice
        mfft.register()
        assert error(scipy.fft.fft(x), exact["fft"]) < TOLERANCE and scimetal.last_route().engine == "gpu"
        mfft.unregister()
        assert scipy.fft.fft(x).tobytes() == exact["fft"].tobytes()


def test_backend_object_with_scipys_context_manager():
    if not _native.has_metal():
        pytest.skip("requires Metal GPU build")
    x, r = arrays(5)
    exact = scipy.fft.fft(x)
    exact_inner = scipy.fft.fft(x[:17], axis=0)
    assert not mfft.registered()
    with scimetal.device("gpu"):
        with scipy.fft.set_backend(mfft.backend):
            result = scipy.fft.fft(x)
            assert scimetal.last_route().engine == "gpu"
            assert result.tobytes() != exact.tobytes() and error(result, exact) < TOLERANCE
            # A declined call falls back to SciPy unless the caller asked for this backend only.
            assert scipy.fft.fft(x[:17], axis=0).tobytes() == exact_inner.tobytes()
            assert scimetal.last_route().engine == "scipy"
            with scipy.fft.skip_backend(mfft.backend):
                assert scipy.fft.fft(x).tobytes() == exact.tobytes()
        with scipy.fft.set_backend(mfft.backend, only=True):
            assert error(scipy.fft.fft(x), exact) < TOLERANCE
            with pytest.raises(BackendNotImplementedError):
                scipy.fft.fft(x[:, :3], axis=0, n=3001)
        assert scipy.fft.fft(x).tobytes() == exact.tobytes()


def test_scipy_signal_uses_the_backend(registered):
    # fftconvolve calls scipy.fft.rfftn / irfftn internally.
    rng = np.random.default_rng(6)
    a, b = rng.standard_normal(1 << 19), rng.standard_normal(4097)
    mfft.unregister()
    exact = scipy.signal.fftconvolve(a, b)
    mfft.register()
    before = tallies()
    result = scipy.signal.fftconvolve(a, b)
    after = tallies()
    assert after["rfftn"][0] == before["rfftn"][0] + 2 and after["irfftn"][0] == before["irfftn"][0] + 1
    assert result.dtype == exact.dtype and error(result, exact) < 3 * TOLERANCE
