"""Exact 2-D, unit-spacing Euclidean distances from a boolean image to its zeros.

Build with ./build.sh. Run with the checkout's .venv/bin/python. Use --check-only
for correctness checks, or --repeats N to change the number of benchmark pairs.
"""
import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


class DistanceTransform:
    def __init__(self):
        self.lib = ctypes.CDLL(str(HERE / "build/libedt.dylib"))
        self.lib.edt_init.argtypes = [ctypes.c_char_p]
        self.lib.edt_init.restype = ctypes.c_char_p
        self.lib.edt_distances.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        self.lib.edt_distances.restype = ctypes.c_char_p
        error = self.lib.edt_init(bytes(HERE / "build/edt.metallib"))
        if error:
            raise RuntimeError(error.decode())

    def __call__(self, mask):
        mask = np.asarray(mask)
        if mask.ndim != 2 or mask.dtype != np.bool_:
            raise ValueError("this prototype expects a two-dimensional boolean mask")
        if max(mask.shape) > 32767:
            raise ValueError("this prototype supports axes up to 32767 elements")
        mask = np.ascontiguousarray(mask)
        output = np.empty(mask.shape, dtype=np.float64)
        if output.size:
            error = self.lib.edt_distances(mask.ctypes.data, output.ctypes.data, *mask.shape)
            if error:
                raise RuntimeError(error.decode())
        return output


def check(transform):
    rng = np.random.default_rng(12345)
    # A mix of short and long distances exercises both GPU paths.
    cases = []
    for shape in ((0, 0), (0, 13), (5, 0), (1, 1), (1, 67), (73, 1),
                  (3, 5), (6, 7), (19, 71), (69, 49), (128, 129)):
        for p in (0, 0.1, 0.5, 0.97, 1):
            cases.append(rng.random(shape) < p)
    for shape in ((87, 87), (2, 32767), (32767, 2)):
        mask = np.ones(shape, dtype=bool)
        mask[0, 0] = False
        cases.append(mask)
        cases.append(np.ones(shape, dtype=bool))
    # Equal-distance sites, narrow diagonals, and non-contiguous storage.
    tie = np.ones((29, 33), dtype=bool)
    tie[3, 3] = tie[3, -4] = tie[-4, 3] = tie[-4, -4] = False
    cases += [tie, tie[:, ::-2], np.asfortranarray(tie), ~np.eye(83, 95, dtype=bool)]
    # Exhaust all 2-by-2 masks; include exact ties and corner-only sites.
    for bits in range(16):
        cases.append(((bits >> np.arange(4)) & 1).astype(bool).reshape(2, 2))
    for mask in cases:
        output = transform(mask)
        assert output.dtype == np.float64
        np.testing.assert_array_equal(output, ndimage.distance_transform_edt(mask))
    for bad in (np.zeros((1, 1), dtype=np.int16), np.ones(3, dtype=bool),
                np.ones((1, 32768), dtype=bool)):
        try:
            transform(bad)
        except ValueError:
            continue
        raise AssertionError("unhandled input outside the probe scope")
    return len(cases)


def workloads():
    for side in (128, 512, 2048):
        rng = np.random.default_rng(20261201)
        yield f"random_35pct_{side}", rng.random((side, side), dtype=np.float32) < 0.35
    # A segmentation-like object forces the envelope even far from a border.
    for side in (512, 2048):
        mask = np.zeros((side, side), dtype=bool)
        mask[side // 8:-side // 8, side // 8:-side // 8] = True
        yield f"solid_square_{side}", mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    transform = DistanceTransform()
    n = check(transform)
    result = {"probe": "ndimage.distance_transform_edt", "validation": {"exact_cases": n}}
    if not args.check_only:
        from candidate_bench import environment, measure
        result["environment"] = environment()
        result["benchmarks"] = {}
        for name, mask in workloads():
            reference = lambda: ndimage.distance_transform_edt(mask)
            prototype = lambda: transform(mask)
            np.testing.assert_array_equal(prototype(), reference())
            timing = measure(reference, prototype, repeats=args.repeats)
            result["benchmarks"][name] = {"shape": mask.shape, **timing}
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
