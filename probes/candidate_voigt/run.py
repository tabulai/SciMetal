"""Build with ./build.sh, then use ../../.venv/bin/python run.py [--check-only]."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np
from scipy import special

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


class VoigtProbe:
    def __init__(self):
        self.lib = ctypes.CDLL(str(HERE / "build/voigt.dylib"))
        self.lib.voigt_init.argtypes = [ctypes.c_char_p]
        self.lib.voigt_run.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 2
        if self.lib.voigt_init(bytes(HERE / "build/kernels.metallib")):
            raise RuntimeError("could not initialize the Metal Voigt probe")

    def evaluate(self, x, sigma, gamma):
        """Return (output, route). Finite physical float32 calls can use Metal."""
        inputs = (x, sigma, gamma)
        operands = [a if np.isscalar(a) else np.asarray(a) for a in inputs]
        if np.result_type(*operands) == np.float32:
            arrays = [np.asarray(a, dtype=np.float32) for a in inputs]
            shape = np.broadcast_shapes(*(a.shape for a in arrays))
            size = int(np.prod(shape, dtype=np.intp))
            if size <= np.iinfo(np.uint32).max:
                out = np.empty(shape, dtype=np.float32)
                if not size:
                    return out, "empty"
                packed = [np.ascontiguousarray(a if a.size == 1 else np.broadcast_to(a, shape))
                          for a in arrays]
                mask = sum(1 << i for i, a in enumerate(packed) if a.size != 1)
                status = self.lib.voigt_run(*(a.ctypes.data for a in packed), out.ctypes.data,
                                            size, mask)
                if status == 0:
                    return (out[()] if not shape else out), "gpu"
                if status < 0:
                    raise RuntimeError("GPU dispatch failed")
        return special.voigt_profile(*inputs), "scipy"


def compare(probe, args, expected_route):
    ref = special.voigt_profile(*args)
    actual, route = probe.evaluate(*args)
    assert route == expected_route, (route, expected_route)
    assert np.shape(ref) == np.shape(actual) and ref.dtype == actual.dtype
    if route != "gpu":
        np.testing.assert_array_equal(actual, ref)
        return None
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(ref))
    assert np.all(actual >= 0)
    finite = np.isfinite(ref)
    ref64 = np.asarray(ref)[finite].astype(np.float64)
    out64 = np.asarray(actual)[finite].astype(np.float64)
    absolute = np.abs(out64 - ref64)
    tiny = float(np.finfo(np.float32).tiny)
    scaled = absolute / np.maximum(ref64, tiny)
    if np.any(absolute > 5e-5 * ref64):
        bad = int(np.argmax(scaled))
        raise AssertionError(f"worst tolerance violation: GPU {out64[bad]}, SciPy {ref64[bad]}")
    normal = ref64 >= tiny
    return {"elements": int(np.size(ref)), "max_abs": float(absolute.max(initial=0)),
            "max_rel_normal": float(scaled[normal].max(initial=0))}


def validate(probe):
    f32 = np.float32
    reports = {}

    def check(name, *args, route="gpu"):
        reports[name] = compare(probe, args, route)

    # Sweep through the regional boundaries and both wings for narrow Lorentzians.
    u = np.unique(np.r_[np.linspace(-12, 12, 337), -1e7, 1e7, -.1, .1, 0, 7])
    y = np.unique(np.r_[np.geomspace(1e-8, 1e7, 110), .0999999, .1, .1000001, 7])
    check("dimensionless_grid", (np.sqrt(2)*u[:, None]).astype(f32),
          f32(1), (np.sqrt(2)*y).astype(f32))
    check("near_real_axis", (np.sqrt(2)*1e6*u[np.abs(u)<13]).astype(f32)[:,None],
          f32(1e6), np.geomspace(1e-8, .1, 23).astype(f32))
    # Sample the switches at y=0.1 and |z|=7 closely, including narrow lines
    # whose real component can lose digits to cancellation.
    seam_y = np.r_[.1 + np.linspace(-1e-6, 1e-6, 21),
                   7 + np.linspace(-1e-5, 1e-5, 21),
                   10.0 ** np.arange(-16., -1., .25)][:, None]
    seam_x = np.linspace(-7.01, 7.01, 4097)
    sigma = np.clip(1e-8 / seam_y, 1., 1e7).astype(f32)
    gamma = np.maximum(f32(1e-8), (np.sqrt(2) * seam_y * sigma).astype(f32))
    check("region_switches", (np.sqrt(2) * seam_x * sigma).astype(f32), sigma, gamma)
    rng = np.random.default_rng(20261201)
    logvalues = lambda: np.exp(rng.uniform(np.log(1e-8), np.log(1e8), 90_000)).astype(f32)
    check("independent_log_scales", logvalues()*rng.choice([-1,1],90000).astype(f32),
          logvalues(), logvalues())
    x = np.array([0, 1e-8, .1, 1, 5, 9, 12, 100, 1e8], dtype=f32)
    widths = np.array([0, 1e-8, .125, 1, 1e8], dtype=f32)
    check("zero_sigma", x[:, None], f32(0), widths)
    check("zero_gamma", x[::-1, None], widths, f32(-0.0))
    check("subnormal_gaussian_tail", f32(14), f32(1), f32(0), route="scipy")
    subnormal = np.nextafter(f32(0),f32(1))
    check("subnormal_position_two_zero_widths", subnormal, f32(0), f32(0), route="scipy")
    check("subnormal_width", f32(1), subnormal, f32(.5), route="scipy")
    check("scalar", f32(0), f32(1), f32(1))
    check("empty", np.empty((2,0), dtype=f32), f32(1), f32(1), route="empty")
    check("negative_width", x, f32(-1), f32(.5), route="scipy")
    check("extreme_width", x, f32(1e-16), f32(.5), route="scipy")
    check("nonfinite", np.array([0,np.inf,np.nan],dtype=f32), f32(1), f32(.1), route="scipy")
    check("list_input", [0.,1.,2.], 1., .5, route="scipy")
    check("double", x.astype(np.float64), .5, 1., route="scipy")
    return reports


def benchmarks(probe, repeats):
    from candidate_bench import measure
    f32 = np.float32
    results = {}

    def time_case(name, *args):
        accuracy = compare(probe, args, "gpu")
        timing = measure(lambda: special.voigt_profile(*args),
                         lambda: probe.evaluate(*args)[0], repeats)
        results[name] = dict(timing, accuracy=accuracy)

    for count in [1024, 65536, 1048576]:
        x = np.linspace(-10, 10, count, dtype=f32)
        time_case(f"fixed_{count}", x, f32(1), f32(.5))
    x = np.linspace(-10,10,1024,dtype=f32)
    widths = np.geomspace(.001,3,1024,dtype=f32)[:,None]
    time_case("width_grid_1024x1024", x, f32(1), widths)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    probe = VoigtProbe()
    result = {"probe": "special.voigt_profile", "validation": validate(probe)}
    if not args.check_only:
        from candidate_bench import environment
        result.update(environment=environment(), benchmarks=benchmarks(probe, args.repeats))
    print("RESULT " + json.dumps(result))
