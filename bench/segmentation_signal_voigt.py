"""Measure the public segmentation, signal-filter and Voigt functions against SciPy."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage, signal, special

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "probes")]

import scimetal
from candidate_bench import environment, measure


def workloads():
    rng = np.random.default_rng(20261201)
    mask = rng.random((2048, 2048), dtype=np.float32) < .35
    yield ndimage, "distance_transform_edt", "2048² random mask, 35% foreground", (mask,), {}
    yield ndimage, "label", "2048² random mask, 35% foreground", (mask,), {}
    mask = np.zeros_like(mask)
    mask[256:-256, 256:-256] = True
    yield ndimage, "distance_transform_edt", "2048² mask with a solid square", (mask,), {}

    x = np.linspace(-10, 10, 1 << 20, dtype=np.float32)
    yield special, "voigt_profile", "1,048,576 positions, fixed widths", (x, np.float32(1), np.float32(.5)), {}
    traces = rng.standard_normal((64, 65536), dtype=np.float32)
    yield signal, "savgol_filter", "64 × 65,536 samples, 31-point cubic", (traces, 31, 3), {}

    # A cascade of peaking equalizers with alternating 2 dB boosts and cuts.
    center = np.linspace(.15, 2.8, 24)
    gain = 10 ** (np.where(np.arange(24) % 2 == 0, 2., -2.) / 40)
    alpha = np.sin(center) / (2 * np.linspace(.8, 2.5, 24))
    linear = -2 * np.cos(center)
    rows = np.column_stack((1 + alpha*gain, linear, 1 - alpha*gain,
                            1 + alpha/gain, linear, 1 - alpha/gain))
    sos = (rows / rows[:, 3:4]).astype(np.float32)
    grid = np.linspace(0, np.pi, 65536, endpoint=False, dtype=np.float32)
    yield signal, "freqz_sos", "24 sections × 65,536 frequencies", (sos,), {"worN": grid}


def validate(name, actual, expected):
    if name == "label":
        np.testing.assert_equal(actual[1], expected[1])
        actual, expected = actual[0], expected[0]
    if name == "freqz_sos":
        np.testing.assert_array_equal(actual[0], expected[0], strict=True)
        actual, expected = actual[1], expected[1]
    if name in ("label", "distance_transform_edt"):
        np.testing.assert_array_equal(actual, expected, strict=True)
    else:
        np.testing.assert_allclose(actual, expected, rtol=5e-5,
                                   atol=0 if name == "voigt_profile" else 2e-6, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", type=Path, help="save the samples and actual routes")
    args = parser.parse_args()
    report = {"environment": environment(), "workloads": []}
    for module, name, description, positional, kwargs in workloads():
        family = module.__name__.split(".")[-1]
        reference = partial(getattr(module, name), *positional, **kwargs)
        implementation = partial(getattr(getattr(scimetal, family), name), *positional, **kwargs)
        validate(name, implementation(), reference())
        route = scimetal.last_route()
        if route is None or route.function != f"{family}.{name}":
            raise RuntimeError(f"missing public route for {family}.{name}")
        stats = measure(reference, implementation, args.repeats, implementation="scimetal")
        report["workloads"].append({"function": route.function, "input": description,
                                    "engine": route.engine, "compute_dtype": route.compute_dtype, **stats})
        print(f"{route.function:32} {description:39} {route.engine:5} "
              f"{stats['scipy_ms']:8.3f} ms → {stats['scimetal_ms']:7.3f} ms ({stats['speedup']:.1f}×)")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
