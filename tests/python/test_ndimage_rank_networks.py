"""The compiled selection networks behind GPU rank filters and footprint extremes.

The networks replace general kernels that stay in place for whatever they do
not cover. Both must give the same bits: a process with the networks (which
waits for their compilation) is compared with one without, and with SciPy.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.ndimage as sp_nd

import scimetal._native

pytestmark = pytest.mark.skipif(not scimetal._native.has_metal(), reason="needs the Metal build")

DISC = np.hypot(*np.ogrid[-2:3, -2:3]) <= 2
RAGGED = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], bool)
FILTERS = [  # few enough to compile in seconds
    ("median_filter", (), {"size": 3}), ("median_filter", (), {"size": 5}), ("percentile_filter", (25,), {"size": 5}),
    ("rank_filter", (-3,), {"size": 3}), ("median_filter", (), {"footprint": RAGGED}),
    ("maximum_filter", (), {"footprint": DISC}), ("grey_erosion", (), {"footprint": DISC}),
]
VOLUME_FILTERS = [("median_filter", (), {"size": 3}), ("rank_filter", (4,), {"size": (2, 3, 2)})]
SHAPES = [(1, 40), (40, 1), (2, 4), (3, 5), (17, 4), (64, 64), (33, 90), (71, 38)]
VOLUME_SHAPES = [(2, 2, 4), (1, 9, 8), (7, 12, 9), (16, 5, 21)]


def cases():
    rng = np.random.default_rng(20261227)
    for i in range(150):
        volume = i % 5 == 4
        filters, shapes = (VOLUME_FILTERS, VOLUME_SHAPES) if volume else (FILTERS, SHAPES)
        name, args, kwargs = filters[rng.integers(len(filters))]
        shape = shapes[rng.integers(len(shapes))]
        dtype = np.dtype(str(rng.choice(["f4", "f4", "f8", "u1", "i2"] if not volume else ["f4", "f8"])))
        kind = "plain"
        if dtype.kind == "f":
            x = rng.standard_normal(shape)
            kind = str(rng.choice(["plain", "ties", "zeros", "blank", "special"]))
            if kind == "ties":
                x = np.round(2 * x) + 0.0
            elif kind == "zeros":  # of both signs
                x = np.round(x / 2)
            elif kind == "blank":
                x[:] = 0
            elif kind == "special":
                x.flat[rng.integers(x.size, size=2)] = rng.choice([np.nan, np.inf, -np.inf], 2)
            x = x.astype("f4").astype(dtype)  # float64 results are those of the float32 values
        else:
            info = np.iinfo(dtype)
            x = rng.integers(info.min, info.max, shape, dtype, endpoint=True)
        kwargs = dict(kwargs, mode=str(rng.choice(["reflect", "nearest", "mirror", "wrap", "constant"])),
                      cval=float(rng.integers(0, 9)))
        window = kwargs["footprint"].shape if "footprint" in kwargs else np.broadcast_to(kwargs["size"], len(shape))
        if rng.random() < 0.4:
            kwargs["origin"] = tuple(int(rng.integers(-(n // 2), (n - 1) // 2 + 1)) for n in window)
        yield name, args, kwargs, x, kind


def run(networks, path):
    """The results, and how many calls networks served, in a process of its own, where the setting still takes effect."""
    code = ("import sys, warnings; sys.path[:0] = [sys.argv[1]]; warnings.simplefilter('ignore')\n"
            "import numpy as np, scimetal, scimetal.ndimage as nd, test_ndimage_rank_networks as t\n"
            "scimetal.set_small_inputs('native'); scimetal.set_device('gpu'); scimetal.set_precision('fast')\n"
            "np.savez(sys.argv[2], *[getattr(nd, name)(x, *args, **kwargs) for name, args, kwargs, x, _ in t.cases()])")
    env = dict(os.environ, SCIMETAL_RANK_NETWORKS=str(networks), SCIMETAL_GPU_TRACE="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.dirname(os.path.dirname(scimetal.__file__)), env.get("PYTHONPATH")]))
    process = subprocess.run([sys.executable, "-c", code, os.path.dirname(__file__), str(path)], env=env,
                             stderr=subprocess.PIPE, text=True)
    assert process.returncode == 0, process.stderr[-2000:]
    with np.load(path) as saved:
        return [saved[f"arr_{i}"] for i in range(len(saved.files))], process.stderr.count("T done ")


def test_networks_match_the_general_kernels_and_scipy(tmp_path):
    (general, none), (networks, served) = run(0, tmp_path / "general.npz"), run(2, tmp_path / "networks.npz")
    assert none == 0 and served > 60
    for (name, args, kwargs, x, kind), a, b in zip(cases(), general, networks, strict=True):
        about = f"{name}{args} {x.dtype}{x.shape} {kind} {kwargs}"
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), about
        if kind != "special":
            np.testing.assert_array_equal(b, getattr(sp_nd, name)(x, *args, **kwargs), err_msg=about)


def test_calls_agree_while_a_network_is_being_compiled():
    # A footprint of its own, so that no other test has compiled it already.
    footprint = np.random.default_rng(5).random((4, 6)) < 0.8
    x = np.random.default_rng(6).standard_normal((300, 310)).astype(np.float32)
    expected = sp_nd.median_filter(x, footprint=footprint)
    with scimetal.device("gpu"), scimetal.precision("fast"):
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            np.testing.assert_array_equal(scimetal.ndimage.median_filter(x, footprint=footprint), expected)
