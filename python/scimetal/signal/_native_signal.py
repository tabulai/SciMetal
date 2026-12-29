"""ctypes prototypes and calls for the signal family (include/sm_signal.h)."""
from __future__ import annotations

import ctypes
import threading

import numpy as np

from .. import _native

SM_SIGNAL_ABI_VERSION = 1

FULL, SAME, VALID = 0, 1, 2
METHOD_AUTO, METHOD_DIRECT, METHOD_FFT = 0, 1, 2
BOUNDARY_FILL, BOUNDARY_WRAP, BOUNDARY_SYMM = 0, 1, 2
CENTER_ND, CENTER_2D_CORR = 0, 1

SIGNAL_ROUTE_FFT = 1
SIGNAL_ROUTE_NONFINITE = 2

MODES = {"full": FULL, "same": SAME, "valid": VALID}
METHODS = {"auto": METHOD_AUTO, "direct": METHOD_DIRECT, "fft": METHOD_FFT}
BOUNDARIES = {
    "fill": BOUNDARY_FILL,
    "pad": BOUNDARY_FILL,
    "wrap": BOUNDARY_WRAP,
    "circular": BOUNDARY_WRAP,
    "symm": BOUNDARY_SYMM,
    "symmetric": BOUNDARY_SYMM,
}


class ConvOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("method", ctypes.c_uint32),
        ("correlate", ctypes.c_uint32),
        ("boundary", ctypes.c_uint32),
        ("center", ctypes.c_uint32),
        ("host_threads", ctypes.c_uint32),
        ("fillvalue_real", ctypes.c_double),
        ("fillvalue_imag", ctypes.c_double),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class FftConvOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("correlate", ctypes.c_uint32),
        ("overlap_add", ctypes.c_uint32),
        ("axis_count", ctypes.c_uint32),
        ("axes", ctypes.c_uint32 * _native.SM_MAX_NDIM),
        ("host_threads", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class SosGrid(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32), ("points", ctypes.c_uint64),
                ("values", ctypes.c_void_p), ("step", ctypes.c_double), ("sample_rate", ctypes.c_double),
                ("reserved", ctypes.c_uint64 * 2)]


class SavgolPlan(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32), ("window", ctypes.c_uint64),
                ("weights", ctypes.c_void_p), ("left", ctypes.c_void_p), ("right", ctypes.c_void_p),
                ("mode", ctypes.c_uint32), ("reserved0", ctypes.c_uint32), ("cval", ctypes.c_double),
                ("reserved", ctypes.c_uint64 * 2)]


_lock = threading.Lock()
_declared = False


def library() -> ctypes.CDLL:
    """The native library with the signal prototypes declared."""
    global _declared
    lib = _native.library()
    if not _declared:
        with _lock:
            if not _declared:
                if not hasattr(lib, "sm_signal_convolve"):
                    raise _native.NotAccelerated("the native library was built without the signal family")
                lib.sm_signal_convolve.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_native.Array),
                    ctypes.POINTER(_native.Array),
                    ctypes.POINTER(ConvOptions),
                    ctypes.POINTER(_native.RouteOptions),
                    ctypes.POINTER(_native.ArrayResult),
                    ctypes.POINTER(_native.RouteInfo),
                ]
                if hasattr(lib, "sm_signal_convolve_scipy_fir"):
                    lib.sm_signal_convolve_scipy_fir.argtypes = lib.sm_signal_convolve.argtypes
                lib.sm_signal_fftconvolve.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_native.Array),
                    ctypes.POINTER(_native.Array),
                    ctypes.POINTER(FftConvOptions),
                    ctypes.POINTER(_native.RouteOptions),
                    ctypes.POINTER(_native.ArrayResult),
                    ctypes.POINTER(_native.RouteInfo),
                ]
                lib.sm_signal_choose_conv_method.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.POINTER(_native.RouteOptions),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                if hasattr(lib, "sm_signal_freqz_sos"):
                    lib.sm_signal_freqz_sos.argtypes = [
                        ctypes.c_void_p, ctypes.POINTER(_native.Array), ctypes.POINTER(_native.Array),
                        ctypes.POINTER(_native.RouteOptions), ctypes.POINTER(_native.ArrayResult),
                        ctypes.POINTER(_native.RouteInfo),
                    ]
                if hasattr(lib, "sm_signal_sos_sweep"):
                    lib.sm_signal_sos_sweep.argtypes = [
                        ctypes.c_void_p, ctypes.POINTER(_native.Array), ctypes.POINTER(SosGrid),
                        ctypes.POINTER(_native.RouteOptions), ctypes.POINTER(_native.ArrayResult),
                        ctypes.POINTER(_native.ArrayResult), ctypes.POINTER(_native.RouteInfo),
                    ]
                if hasattr(lib, "sm_signal_savgol_filter"):
                    lib.sm_signal_savgol_filter.argtypes = [
                        ctypes.c_void_p, ctypes.POINTER(_native.Array), ctypes.POINTER(SavgolPlan),
                        ctypes.POINTER(_native.RouteOptions), ctypes.POINTER(_native.ArrayResult),
                        ctypes.POINTER(_native.RouteInfo),
                    ]
                _declared = True
    return lib


def _clamp_threads(host_threads: int) -> int:
    return max(1, min(int(host_threads), (1 << 32) - 1))


def convolve(function: str, in1: np.ndarray, in2: np.ndarray, mode: int, method: int,
             correlate: bool, boundary: int, center: int,
             fill_real: float = 0.0, fill_imag: float = 0.0, host_threads: int = 1,
             return_route_flags: bool = False, *,
             scipy_fir: bool = False) -> np.ndarray | tuple[np.ndarray, int]:
    lib = library()
    entry = lib.sm_signal_convolve
    if scipy_fir:
        entry = getattr(lib, "sm_signal_convolve_scipy_fir", None)
        if entry is None:
            raise _native.NotAccelerated("strict SciPy FIR requires native support")
    d1, h1 = _native.as_native(in1)
    d2, h2 = _native.as_native(in2)
    opts = ConvOptions(
        struct_size=ctypes.sizeof(ConvOptions),
        abi_version=SM_SIGNAL_ABI_VERSION,
        mode=mode,
        method=method,
        correlate=1 if correlate else 0,
        boundary=boundary,
        center=center,
        host_threads=_clamp_threads(host_threads),
        fillvalue_real=fill_real,
        fillvalue_imag=fill_imag,
    )
    route = _native.route_options()
    info = _native.new_route_info()
    result = _native.ArrayResult()
    try:
        _native.check(entry(
            _native.context(), ctypes.byref(d1), ctypes.byref(d2), ctypes.byref(opts),
            ctypes.byref(route), ctypes.byref(result), ctypes.byref(info)))
    except (ValueError, MemoryError) as refusal:
        raise _native.NotAccelerated(f"the native signal route refused the call: {refusal}") from None
    del h1, h2
    out = _native.to_numpy(result)
    promoted = np.result_type(in1.dtype, in2.dtype)
    _native.record_route(function, info, input_dtype=promoted)
    if return_route_flags:
        return out, int(info.reserved[0])
    return out


def fftconvolve(function: str, in1: np.ndarray, in2: np.ndarray, mode: int,
                correlate: bool, overlap_add: bool, axes, host_threads: int = 1) -> np.ndarray:
    lib = library()
    d1, h1 = _native.as_native(in1)
    d2, h2 = _native.as_native(in2)
    opts = FftConvOptions(
        struct_size=ctypes.sizeof(FftConvOptions),
        abi_version=SM_SIGNAL_ABI_VERSION,
        mode=mode,
        correlate=1 if correlate else 0,
        overlap_add=1 if overlap_add else 0,
        axis_count=0 if axes is None else len(axes),
        host_threads=_clamp_threads(host_threads),
    )
    if axes is not None:
        for i, ax in enumerate(axes):
            opts.axes[i] = ax
    route = _native.route_options()
    info = _native.new_route_info()
    result = _native.ArrayResult()
    try:
        _native.check(lib.sm_signal_fftconvolve(
            _native.context(), ctypes.byref(d1), ctypes.byref(d2), ctypes.byref(opts),
            ctypes.byref(route), ctypes.byref(result), ctypes.byref(info)))
    except (ValueError, MemoryError) as refusal:
        raise _native.NotAccelerated(f"the native signal fft route refused the call: {refusal}") from None
    del h1, h2
    out = _native.to_numpy(result)
    promoted = np.result_type(in1.dtype, in2.dtype)
    _native.record_route(function, info, input_dtype=promoted)
    return out


def choose_conv_method(dtype1, shape1, dtype2, shape2, mode: int, host_threads: int = 1) -> int:
    lib = library()
    c1 = _native.native_dtype(dtype1)
    c2 = _native.native_dtype(dtype2)
    if c1 is None or c2 is None or len(shape1) != len(shape2) or not 1 <= len(shape1) <= _native.SM_MAX_NDIM:
        raise _native.NotAccelerated("unsupported dtype or rank for native choose_conv_method")
    if any(d < 0 or d >= (1 << 64) for d in shape1) or any(d < 0 or d >= (1 << 64) for d in shape2):
        raise _native.NotAccelerated("shape exceeds uint64 extent bounds")
    s1_arr = (ctypes.c_uint64 * len(shape1))(*shape1)
    s2_arr = (ctypes.c_uint64 * len(shape2))(*shape2)
    route = _native.route_options()
    out_method = ctypes.c_uint32()
    try:
        _native.check(lib.sm_signal_choose_conv_method(
            _native.context(), c1, len(shape1), s1_arr, c2, len(shape2), s2_arr,
            mode, _clamp_threads(host_threads), ctypes.byref(route), ctypes.byref(out_method)))
    except (ValueError, MemoryError) as refusal:
        raise _native.NotAccelerated(f"native choose_conv_method refused: {refusal}") from None
    return int(out_method.value)


def freqz_sos(sos: np.ndarray, phase: np.ndarray) -> np.ndarray:
    lib = library()
    entry = getattr(lib, "sm_signal_freqz_sos", None)
    if entry is None:
        raise _native.NotAccelerated("the native library lacks the SOS response kernel")
    sections, held_sections = _native.as_native(sos)
    points, held_points = _native.as_native(phase)
    opts = _native.route_options()
    result = _native.ArrayResult()
    info = _native.new_route_info()
    try:
        _native.check(entry(_native.context(), ctypes.byref(sections), ctypes.byref(points),
                            ctypes.byref(opts), ctypes.byref(result), ctypes.byref(info)))
    except (ValueError, MemoryError) as refusal:
        raise _native.NotAccelerated(f"the native SOS response refused the call: {refusal}") from None
    del held_sections, held_points
    response = _native.to_numpy(result)
    _native.record_route("signal.freqz_sos", info)
    return response


def savgol_filter(x: np.ndarray, axis: int, weights: np.ndarray, edges: tuple | None, mode: int,
                  cval: float) -> np.ndarray:
    """Filter along ``axis``, which only axes of extent 1 follow. ``edges`` holds the two maps of fitted ends."""
    entry = getattr(library(), "sm_signal_savgol_filter", None)
    if entry is None:
        raise _native.NotAccelerated("the native library lacks the Savitzky-Golay filter")
    source, held = _native.as_native(x if axis == x.ndim - 1 else x.reshape(x.shape[:axis + 1]))
    left, right = edges or (None, None)
    plan = SavgolPlan(struct_size=ctypes.sizeof(SavgolPlan), abi_version=SM_SIGNAL_ABI_VERSION, window=weights.size,
                      weights=weights.ctypes.data, left=left.ctypes.data if edges else None,
                      right=right.ctypes.data if edges else None, mode=mode, cval=cval)
    opts, info, result = _native.route_options(), _native.new_route_info(), _native.ArrayResult()
    try:
        _native.check(entry(_native.context(), ctypes.byref(source), ctypes.byref(plan), ctypes.byref(opts),
                            ctypes.byref(result), ctypes.byref(info)))
    except (ValueError, MemoryError) as refusal:
        raise _native.NotAccelerated(f"the native Savitzky-Golay filter refused the call: {refusal}") from None
    del held
    out = _native.to_numpy(result)
    _native.record_route("signal.savgol_filter", info, input_dtype=x.dtype)
    return out if axis == x.ndim - 1 else out.reshape(x.shape)


def sos_sweep(sos: np.ndarray, points: int, values: np.ndarray | None, step: float, sample_rate: float, *,
              execution: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and response of a cascade; ``values`` is a contiguous grid of the dtype of ``sos`` or None."""
    entry = getattr(library(), "sm_signal_sos_sweep", None)
    if entry is None:
        raise _native.NotAccelerated("the native library lacks the SOS sweep")
    sections, held = _native.as_native(sos)
    grid = SosGrid(struct_size=ctypes.sizeof(SosGrid), abi_version=SM_SIGNAL_ABI_VERSION, points=points,
                   values=None if values is None else values.ctypes.data, step=step, sample_rate=sample_rate)
    opts = _native.route_options()
    if execution is not None:
        opts.execution = execution
    w, h, info = _native.ArrayResult(), _native.ArrayResult(), _native.new_route_info()
    try:
        _native.check(entry(_native.context(), ctypes.byref(sections), ctypes.byref(grid), ctypes.byref(opts),
                            ctypes.byref(w), ctypes.byref(h), ctypes.byref(info)))
    except (ValueError, MemoryError) as refusal:
        raise _native.NotAccelerated(f"the native SOS sweep refused the call: {refusal}") from None
    del held
    frequencies, response = _native.to_numpy(w), _native.to_numpy(h)
    _native.record_route("signal.freqz_sos", info)
    return frequencies, response
