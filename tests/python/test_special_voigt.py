import pickle

import numpy as np
import pytest
from scipy import special

import scimetal
from scimetal import _native
from scimetal.special import voigt_profile


def assert_engine(expected):
    route = scimetal.last_route()
    assert route.function == "special.voigt_profile"
    assert route.engine == expected, route


def test_namespace_and_ufunc_options():
    assert scimetal.special.erf is special.erf
    assert scimetal.accelerated()["special"] == ["voigt_profile"]
    assert pickle.loads(pickle.dumps(voigt_profile)) is voigt_profile
    assert voigt_profile.types == special.voigt_profile.types
    assert voigt_profile.nin == 3 and voigt_profile.nout == 1
    args = (np.arange(12, dtype="f"), 1., 0.5)
    mask = np.arange(12) % 2 == 0
    actual, reference = (np.full(12, -1., dtype="f") for _ in range(2))
    assert voigt_profile(*args, out=actual, where=mask) is actual
    special.voigt_profile(*args, out=reference, where=mask)
    np.testing.assert_array_equal(actual, reference)
    assert_engine("scipy")
    assert voigt_profile(*args, actual) is actual
    with pytest.raises(ValueError):
        voigt_profile.reduce(actual)


def test_scalar_and_fallbacks():
    result = voigt_profile(np.float32(.2), 1., .5)
    assert type(result) is np.float32
    np.testing.assert_allclose(result, special.voigt_profile(np.float32(.2), 1., .5), rtol=5e-5)
    with scimetal.precision("strict"):
        xs = np.linspace(-8, 8, 91, dtype="f")
        np.testing.assert_array_equal(voigt_profile(xs, 1., .1), special.voigt_profile(xs, 1., .1))
        assert_engine("cpu")
    with scimetal.device("cpu"):
        np.testing.assert_array_equal(voigt_profile(xs, 0., 1.), special.voigt_profile(xs, 0., 1.))
        assert_engine("cpu")
    with scimetal.device("gpu"):
        np.testing.assert_array_equal(voigt_profile(np.array([1., 2.]), 1., .5),
                                      special.voigt_profile(np.array([1., 2.]), 1., .5))
        assert_engine("scipy")
    for args in [
        (np.array([1., 2.]), 1., .5), (xs, -1., .2),
        (np.array([0., np.nan, np.inf], dtype="f"), 1., .5),
        (np.nextafter(np.float32(0), np.float32(1)), 0., 0.),
        (np.array([14], dtype="f"), 1., 0.),
    ]:
        np.testing.assert_array_equal(voigt_profile(*args), special.voigt_profile(*args))
        assert_engine("cpu")
    a = np.asfortranarray(np.arange(24, dtype="f").reshape(4, 6))
    out = voigt_profile(a, 1., .2)
    assert out.flags.f_contiguous
    np.testing.assert_array_equal(out, special.voigt_profile(a, 1., .2))
    np.testing.assert_equal(voigt_profile(np.empty((0, 3), dtype="f"), 1., 1.).shape, (0, 3))


def test_broadcast_and_bounds():
    # All three operands require different nontrivial broadcast indexing.
    x = np.linspace(-12, 12, 133, dtype="f")[None, :, None]
    sigma = np.array([0, 1e-3, 1, 20], dtype="f")[:, None, None]
    gamma = np.geomspace(1e-8, 1e3, 29, dtype="f")[None, None, :]
    # A line of one width goes to the CPU engine; widths that vary along it to Metal.
    for a, b, c, engine in [(x, sigma, gamma, "gpu" if _native.has_metal() else "cpu"),
                            (x[..., 0].ravel()[::-1], 1., np.float32(.5), "cpu")]:
        actual = voigt_profile(a, b, c)
        expected = special.voigt_profile(a, b, c)
        assert_engine(engine)
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, atol=0, rtol=5e-5)
    x = np.array([0., 1.], dtype="f")
    for sigma, gamma in [(0., 0.), (0., 1.), (1., 0.)]:
        np.testing.assert_allclose(voigt_profile(x, sigma, gamma), special.voigt_profile(x, sigma, gamma),
                                   atol=0, rtol=5e-5)


@pytest.mark.parametrize("sigma,gamma", [(1., .5), (1., 0.), (0., 1.), (2., 1e-3), (1e-3, 2.), (.3, 40.), (7., 1e-7)])
def test_lines_on_the_cpu(sigma, gamma):
    random = np.random.default_rng(3)
    width = sigma + gamma
    for x in (np.linspace(-12, 12, 20001) * width, random.normal(size=5000) * width, random.uniform(-1e4, 1e4, 5000) * width,
              np.geomspace(1e-30, 1e7, 5000), np.array([0., -0., 1.])):
        x = x.astype("f")
        actual = voigt_profile(x, sigma, gamma)
        assert_engine("cpu")
        expected = special.voigt_profile(x, sigma, gamma)
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-45)


def test_lines_of_a_broadcast_grid():
    x = np.linspace(-9, 9, 700, dtype="f")
    sigma, gamma = np.geomspace(.1, 3, 6, dtype="f")[:, None, None], np.geomspace(.01, 3, 5, dtype="f")[:, None]
    actual = voigt_profile(x, sigma, gamma)
    assert_engine("cpu")
    np.testing.assert_allclose(actual, special.voigt_profile(x, sigma, gamma), rtol=1e-6, strict=True)


def test_reference_kernel_on_every_core():
    # float64, strict and CPU calls run SciPy's own scalar function: same bytes, whatever the values.
    random = np.random.default_rng(8)
    shapes = [((20000,), (), ()), ((7, 1, 501), (3, 1), (7, 1, 1)), ((40, 90), (40, 90), (1, 90)),
              ((1, 5000), (3, 1), (3, 5000)), ((6000, 1), (6000, 1), (1,)), ((), (1,), (9, 1))]
    for dtype in ("f", "d"):
        for shape in shapes:
            x, sigma, gamma = (np.asarray(random.normal(size=s) * 10. ** random.uniform(-6, 6, s), dtype=dtype) for s in shape)
            sigma, gamma = np.abs(sigma), np.where(random.random(gamma.shape) < .2, 0, gamma).astype(dtype)
            if x.size > 9:
                x.flat[random.integers(0, x.size, 6)] = [np.nan, -np.nan, np.inf, -np.inf, -0., 0.]
            for precision, device in (("strict", "auto"), ("fast", "cpu"), ("refined", "cpu")):
                with scimetal.precision(precision), scimetal.device(device):
                    actual = voigt_profile(x, sigma, gamma)
                assert_engine("cpu")
                expected = special.voigt_profile(x, sigma, gamma)
                assert (type(actual), actual.dtype, actual.shape) == (type(expected), expected.dtype, expected.shape)
                assert actual.tobytes() == expected.tobytes()
    mixed = voigt_profile(np.linspace(-3, 3, 99, dtype="f"), np.float64(.7), 2)
    assert_engine("cpu")
    np.testing.assert_array_equal(mixed, special.voigt_profile(np.linspace(-3, 3, 99, dtype="f"), np.float64(.7), 2), strict=True)


def test_protocol_errors_and_small_input_policy():
    class Intercept(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            return ufunc, method

    assert voigt_profile(np.ones(4).view(Intercept), 1., 1.) == (special.voigt_profile, "__call__")
    with np.errstate(all="raise"):
        xs = np.ones(4, dtype="f")
        np.testing.assert_array_equal(voigt_profile(xs, 1., .1), special.voigt_profile(xs, 1., .1))
        assert_engine("scipy")
    default = scimetal._config.small_to_scipy()
    try:
        scimetal.set_small_inputs("scipy")
        voigt_profile(np.ones(256, dtype="f"), 1., .5)
        assert_engine("scipy")
    finally:
        scimetal.set_small_inputs("scipy" if default else "native")
