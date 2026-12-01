#!/usr/bin/env python3
"""Four-connected int32 labels on 2-D C-contiguous NumPy bool masks."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


class MetalLabel:
    def __init__(self):
        self.lib = ct.CDLL(str(HERE / "build/liblabel.dylib"))
        self.lib.label_error.restype = ct.c_char_p
        self.lib.label_init.argtypes = [ct.c_char_p]
        self.lib.label_run.argtypes = [
            ct.c_void_p, ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.POINTER(ct.c_uint32),
        ]
        self.check(self.lib.label_init(bytes(HERE / "build/kernels.metallib")))

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.label_error().decode())

    def __call__(self, mask):
        if not (isinstance(mask, np.ndarray) and mask.ndim == 2 and
                mask.dtype == np.bool_ and mask.flags.c_contiguous):
            raise ValueError("expected a 2-D C-contiguous bool mask")
        if mask.size > np.iinfo(np.int32).max:
            raise ValueError("probe supports at most INT32_MAX pixels")
        result = np.empty(mask.shape, dtype=np.int32)
        count = ct.c_uint32()
        if mask.size:
            self.check(self.lib.label_run(mask.ctypes.data, *mask.shape,
                                          result.ctypes.data, ct.byref(count)))
        return result, count.value


def masks():
    for shape in [(0, 0), (0, 31), (15, 0), (1, 1), (1, 32769),
                  (32769, 1), (16, 16), (31, 34), (261, 259)]:
        yield f"zero {shape}", np.zeros(shape, dtype=bool)
        yield f"one {shape}", np.ones(shape, dtype=bool)
    # Every possible 3x3 mask appears in a separate 4x4 cell.
    values = np.arange(512)[:, None, None]
    bits = 1 << np.arange(9).reshape(3, 3)
    cells = np.zeros((512, 4, 4), dtype=bool)
    cells[:, :3, :3] = values & bits != 0
    atlas = cells.reshape(16, 32, 4, 4).transpose(0, 2, 1, 3).reshape(64, 128)
    yield "all 512 three-by-three masks", atlas
    # Offset the cells so the same cases straddle the 16x16 tile boundaries.
    yield "offset atlas", np.pad(atlas, ((2, 0), (2, 0)))
    r, c = np.ogrid[:259, :517]
    yield "checkerboard", (r+c)%2 == 0
    snake = np.zeros((257, 513), dtype=bool)
    snake[::2] = True
    snake[1::4, -1] = True
    snake[3::4, 0] = True
    yield "single winding component", snake
    comb = np.zeros_like(snake)
    comb[:, ::3] = True
    comb[-1, :] = True
    yield "vertical stripes joined at bottom", comb
    rng = np.random.default_rng(42)
    for shape in [(3, 703), (17, 15), (16, 17), (31, 33), (257, 259), (129, 1031)]:
        for density in (.02, .35, .593, .9):
            yield f"random {shape} {density}", rng.random(shape, dtype=np.float32) < density


def check_case(label, name, mask):
    actual, count = label(mask)
    expected, expected_count = ndimage.label(mask)
    np.testing.assert_equal(actual.dtype, expected.dtype)
    if count != expected_count:
        raise AssertionError(f"{name}: got {count} components, expected {expected_count}")
    np.testing.assert_array_equal(actual, expected, err_msg=name)
    return count


def image_cases():
    for side in (64, 512, 2048):
        rng = np.random.default_rng(20261201)
        yield f"random35_{side}", rng.random((side, side), dtype=np.float32) < .35
    r, c = np.ogrid[:2048, :2048]
    yield "disk_lattice_2048", (r % 96 - 48)**2 + (c % 96 - 48)**2 <= 34**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    label = MetalLabel()
    checks = 0
    for name, mask in masks():
        check_case(label, name, mask)
        checks += 1
    print(f"Validated {checks} masks against scipy.ndimage.label.")
    if args.check_only:
        return
    from candidate_bench import environment, measure
    timings = {}
    for name, mask in image_cases():
        count = check_case(label, name, mask)
        timings[name] = {"shape": mask.shape, "components": count,
                         **measure(lambda: ndimage.label(mask), lambda: label(mask), repeats=args.repeats)}
    print("RESULT " + json.dumps({"probe": "ndimage.label", "environment": environment(),
                                  "validation": {"exact_cases": checks}, "benchmarks": timings}))


if __name__ == "__main__":
    main()
