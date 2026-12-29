"""ctypes prototypes and calls for the native FFT (include/sm_fft.h)."""
from __future__ import annotations

import ctypes
import functools
import threading

import numpy as np

from .. import _native

SM_FFT_ABI_VERSION = 1
FORWARD, INVERSE, R2C, C2R = 1, 2, 3, 4
NORMS = {None: 0, "backward": 0, "ortho": 1, "forward": 2}


class Options(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("kind", ctypes.c_uint32), ("norm", ctypes.c_uint32),
                ("axis_count", ctypes.c_uint32), ("axes", ctypes.c_uint32 * _native.SM_MAX_NDIM),
                ("host_threads", ctypes.c_uint32), ("n", ctypes.c_uint64),
                ("asked_threads", ctypes.c_uint32), ("reserved32", ctypes.c_uint32),
                ("reserved", ctypes.c_uint64)]


class PlanInfo(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("status", ctypes.c_uint32), ("engine", ctypes.c_uint32),
                ("passes", ctypes.c_uint32), ("reserved", ctypes.c_uint32),
                ("device_bytes", ctypes.c_uint64), ("description", ctypes.c_char * 256)]


_lock = threading.Lock()
_lib = None
_auto_min_points = None


def library() -> ctypes.CDLL:
    """The native library with the FFT prototypes declared."""
    global _lib
    if _lib is None:
        with _lock:
            if _lib is None:
                lib = _native.library()
                if not hasattr(lib, "sm_fft_transform"):
                    raise _native.NotAccelerated("the native library was built without the fft family")
                lib.sm_fft_transform.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(_native.Array), ctypes.POINTER(Options),
                    ctypes.POINTER(_native.RouteOptions), ctypes.POINTER(_native.ArrayResult),
                    ctypes.POINTER(_native.RouteInfo)]
                lib.sm_fft_plan.argtypes = [
                    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(Options), ctypes.POINTER(_native.RouteOptions), ctypes.c_uint32,
                    ctypes.POINTER(PlanInfo)]
                lib.sm_fft_auto_min_points.argtypes = []
                lib.sm_fft_auto_min_points.restype = ctypes.c_uint64
                if hasattr(lib, "sm_fft_exact_alloc"):
                    lib.sm_fft_exact_alloc.argtypes = [
                        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(_native.ArrayResult)]
                if hasattr(lib, "sm_fft_exact_transpose_c128"):
                    lib.sm_fft_exact_transpose_c128.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
                if hasattr(lib, "sm_fft_exact_transpose_scale_c128"):
                    lib.sm_fft_exact_transpose_scale_c128.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
                if hasattr(lib, "sm_fft_exact_twiddle_transpose_c128"):
                    lib.sm_fft_exact_twiddle_transpose_c128.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
                if hasattr(lib, "sm_fft_exact_twiddle_rows_c128"):
                    lib.sm_fft_exact_twiddle_rows_c128.argtypes = [
                        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
                if hasattr(lib, "sm_fft_exact_twiddle_c128_inplace"):
                    lib.sm_fft_exact_twiddle_c128_inplace.argtypes = [
                        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
                if hasattr(lib, "sm_fft_exact_c2c_pow2_c128"):
                    lib.sm_fft_exact_c2c_pow2_c128.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                        ctypes.c_int32, ctypes.c_uint64, ctypes.c_double]
                if hasattr(lib, "sm_fft_exact_c2c_1d_fused"):
                    lib.sm_fft_exact_c2c_1d_fused.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_uint64, ctypes.c_int32, ctypes.c_double]
                if hasattr(lib, "sm_fft_exact_r2c_4096_c128"):
                    lib.sm_fft_exact_r2c_4096_c128.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double]
                if hasattr(lib, "sm_fft_exact_r2c_1d_pow2"):
                    lib.sm_fft_exact_r2c_1d_pow2.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double]
                if hasattr(lib, "sm_fft_exact_scale_f64"):
                    lib.sm_fft_exact_scale_f64.argtypes = [
                        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double]
                _lib = lib
    return _lib


def auto_min_points() -> int:
    """Inputs with fewer points never reach the GPU under the 'auto' device policy."""
    global _auto_min_points
    if _auto_min_points is None:
        _auto_min_points = int(library().sm_fft_auto_min_points())
    return _auto_min_points


@functools.lru_cache(maxsize=256)
def _cached_options(kind: int, norm: int, axes: tuple[int, ...], n: int, threads: int, asked_threads: int) -> Options:
    result = Options(struct_size=ctypes.sizeof(Options), abi_version=SM_FFT_ABI_VERSION, kind=kind,
                     norm=norm, axis_count=len(axes), host_threads=threads, n=n, asked_threads=asked_threads)
    for index, axis in enumerate(axes):
        result.axes[index] = axis
    return result


def options(kind: int, norm: int, axes, n: int = 0, host_threads: int = 1, asked_threads: int = 0) -> Options:
    threads = max(1, min(int(host_threads), (1 << 32) - 1))
    return _cached_options(int(kind), int(norm), tuple(int(a) for a in axes), int(n), threads, int(asked_threads))


def transform(x: np.ndarray, fft_options: Options, function: str) -> np.ndarray:
    """Runs one native transform; raises NotAccelerated when the core declines it."""
    lib = library()
    descriptor, held = _native.as_native(x)
    route = _native.route_options()
    info = _native.new_route_info()
    result = _native.ArrayResult()
    _native.check(lib.sm_fft_transform(_native.context(), ctypes.byref(descriptor), ctypes.byref(fft_options),
                                       ctypes.byref(route), ctypes.byref(result), ctypes.byref(info)))
    del held
    out = _native.to_numpy(result)
    _native.record_route(function, info, input_dtype=x.dtype)
    return out


def plan(dtype, shape, fft_options: Options, prepare: bool = False) -> PlanInfo:
    """How the core would run a transform of an array of this dtype and shape."""
    lib = library()
    code = _native.native_dtype(dtype)
    if code is None or not 1 <= len(shape) <= _native.SM_MAX_NDIM:
        raise _native.NotAccelerated(f"no native path for dtype {np.dtype(dtype)} with {len(shape)} dimensions")
    if any(d < 0 or d >= (1 << 64) for d in shape):
        raise _native.NotAccelerated(f"shape {tuple(shape)} exceeds uint64 extent bounds")
    extents = (ctypes.c_uint64 * len(shape))(*shape)
    route = _native.route_options()
    info = PlanInfo(struct_size=ctypes.sizeof(PlanInfo), abi_version=SM_FFT_ABI_VERSION)
    _native.check(lib.sm_fft_plan(_native.context(), code, len(shape), extents, ctypes.byref(fft_options),
                                  ctypes.byref(route), int(prepare), ctypes.byref(info)))
    return info


def exact_alloc(shape, dtype) -> np.ndarray:
    """Allocate a pooled native buffer (Metal-backed when available) as a writeable NumPy array."""
    try:
        lib = library()
        code = _native.native_dtype(dtype)
        if code is None or not hasattr(lib, "sm_fft_exact_alloc") or not 1 <= len(shape) <= _native.SM_MAX_NDIM:
            return np.empty(shape, dtype)
        extents = (ctypes.c_uint64 * len(shape))(*shape)
        result = _native.ArrayResult()
        status = lib.sm_fft_exact_alloc(_native.context(), code, len(shape), extents, ctypes.byref(result))
        if status != _native.SM_OK:
            return np.empty(shape, dtype)
        return _native.to_numpy(result)
    except Exception:
        return np.empty(shape, dtype)


def exact_transpose_c128(src: np.ndarray, dst: np.ndarray, batch: int, rows: int, cols: int,
                         exp_shift: int = 0) -> bool:
    """Bit-exact GPU/NEON tiled transpose of (batch, rows, cols) complex128, with optional 2^exp_shift scale."""
    try:
        lib = library()
        src_ptr = src.__array_interface__["data"][0]
        dst_ptr = dst.__array_interface__["data"][0]
        if hasattr(lib, "sm_fft_exact_transpose_scale_c128"):
            status = lib.sm_fft_exact_transpose_scale_c128(
                _native.context(), src_ptr, dst_ptr, batch, rows, cols, int(exp_shift))
            return status == _native.SM_OK
        if exp_shift != 0 or not hasattr(lib, "sm_fft_exact_transpose_c128"):
            return False
        status = lib.sm_fft_exact_transpose_c128(_native.context(), src_ptr, dst_ptr, batch, rows, cols)
        return status == _native.SM_OK
    except Exception:
        return False


def exact_twiddle_transpose_c128(src: np.ndarray, dst: np.ndarray, m1: int, m2: int, forward: bool) -> bool:
    """Bit-exact fused ducc0 2-level twiddle multiply + tiled transpose (m2, m1) -> (m1, m2)."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_twiddle_transpose_c128"):
            return False
        src_ptr = src.__array_interface__["data"][0]
        dst_ptr = dst.__array_interface__["data"][0]
        status = lib.sm_fft_exact_twiddle_transpose_c128(src_ptr, dst_ptr, m1, m2, 1 if forward else 0)
        return status == _native.SM_OK
    except Exception:
        return False


def exact_twiddle_rows_c128(data: np.ndarray, row_begin: int, row_end: int, m1: int, m2: int, forward: bool) -> bool:
    """In-place bit-exact ducc0 2-level twiddle multiply on rows [row_begin, row_end) of (m2, m1) complex128."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_twiddle_rows_c128"):
            return False
        ptr = data.__array_interface__["data"][0]
        status = lib.sm_fft_exact_twiddle_rows_c128(ptr, row_begin, row_end, m1, m2, 1 if forward else 0)
        return status == _native.SM_OK
    except Exception:
        return False


def exact_twiddle_c128_inplace(data: np.ndarray, m1: int, m2: int, forward: bool) -> bool:
    """Multi-core in-place bit-exact ducc0 2-level twiddle multiply on (m2, m1) complex128."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_twiddle_c128_inplace"):
            return False
        ptr = data.__array_interface__["data"][0]
        status = lib.sm_fft_exact_twiddle_c128_inplace(ptr, m1, m2, 1 if forward else 0)
        return status == _native.SM_OK
    except Exception:
        return False


def exact_c2c_pow2_c128(src: np.ndarray, dst: np.ndarray, rows: int, n: int, forward: bool,
                        twiddle_m2: int = 0, scale: float = 1.0) -> bool:
    """Bit-exact depth-first L1D NEON complex128 1-D FFT along rows (n in {1024, 2048, 4096})."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_c2c_pow2_c128"):
            return False
        src_ptr = src.__array_interface__["data"][0]
        dst_ptr = dst.__array_interface__["data"][0]
        status = lib.sm_fft_exact_c2c_pow2_c128(
            src_ptr, dst_ptr, rows, n, 1 if forward else 0, int(twiddle_m2), float(scale))
        return status == _native.SM_OK
    except Exception:
        return False


def exact_c2c_1d_fused(src: np.ndarray, dst: np.ndarray, n: int, forward: bool, scale: float = 1.0) -> bool:
    """Bit-exact fused 2-pass 1-D complex128 FFT (n in {2^20, 10^6}, zero separate transposes)."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_c2c_1d_fused"):
            return False
        src_ptr = src.__array_interface__["data"][0]
        dst_ptr = dst.__array_interface__["data"][0]
        return lib.sm_fft_exact_c2c_1d_fused(_native.context(), src_ptr, dst_ptr, n, 1 if forward else 0, float(scale)) == _native.SM_OK
    except Exception:
        return False


def exact_r2c_4096_c128(src: np.ndarray, dst: np.ndarray, rows: int, scale: float = 1.0) -> bool:
    """Bit-exact 2-row NEON radf4 float64 r2c along rows of length 4096."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_r2c_4096_c128"):
            return False
        src_ptr = src.__array_interface__["data"][0]
        dst_ptr = dst.__array_interface__["data"][0]
        return lib.sm_fft_exact_r2c_4096_c128(src_ptr, dst_ptr, rows, float(scale)) == _native.SM_OK
    except Exception:
        return False


def exact_r2c_1d_pow2(src: np.ndarray, dst: np.ndarray, n: int, scale: float = 1.0) -> bool:
    """Bit-exact multi-core 1-D float64 r2c for verified power-of-two lengths (2^22)."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_r2c_1d_pow2"):
            return False
        src_ptr = src.__array_interface__["data"][0]
        dst_ptr = dst.__array_interface__["data"][0]
        return lib.sm_fft_exact_r2c_1d_pow2(_native.context(), src_ptr, dst_ptr, n, float(scale)) == _native.SM_OK
    except Exception:
        return False


def exact_scale_f64(values: np.ndarray, factor: float) -> bool:
    """IEEE-754 bit-exact multi-core NEON scaling of a C-contiguous float64 buffer in place."""
    try:
        lib = library()
        if not hasattr(lib, "sm_fft_exact_scale_f64"):
            return False
        ptr = values.__array_interface__["data"][0]
        return lib.sm_fft_exact_scale_f64(ptr, values.size, float(factor)) == _native.SM_OK
    except Exception:
        return False
