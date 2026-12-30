"""Savitzky–Golay filtering and frequency response of cascaded biquads."""
from __future__ import annotations

import ctypes
import functools
import math
import threading

import numpy as np
from scipy.linalg import lapack as _scipy_lapack, lstsq as _scipy_lstsq
from scipy.signal import freqz, freqz_sos as _scipy_freqz_sos, savgol_coeffs, savgol_filter as _scipy_savgol

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated
from ..ndimage import _filters as _nd
from ..ndimage import _native_ndimage as _nn
from . import _native_signal

_SAVGOL_MODES = {"nearest": _nn.NEAREST, "wrap": _nn.WRAP, "mirror": _nn.MIRROR, "constant": _nn.CONSTANT}


def _ordinary_real(value):
    if isinstance(value, (int, np.integer)):
        return abs(int(value)) <= 2**53
    return isinstance(value, (float, np.float16, np.float32, np.float64)) and math.isfinite(value)


@functools.lru_cache(maxsize=128, typed=True)
def _savgol_weights(window_length, polyorder, deriv, delta):
    """The filter's weights in correlation order."""
    weights = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)[::-1].copy()
    weights.setflags(write=False)
    return weights


# Each pair of double-precision edge maps occupies at most 512 KiB.
# Bound both the identity fit's temporary storage and the cache (16 MiB).
_MAX_EDGE_WINDOW = 256


@functools.lru_cache(maxsize=32, typed=True)
def _savgol_edge_weights(window_length, polyorder, deriv, delta, dtype):
    """What SciPy's edge fits do to a window, as two (window // 2, window) matrices.

    The fitted values are linear in the samples, so fitting the unit vectors
    once gives the weights of every later fit. Use SciPy's own fit on the
    signal for wide windows and poorly conditioned polynomial bases.
    """
    if window_length > _MAX_EDGE_WINDOW:
        return None
    # Column normalization cancels the x scale. Use [0, 1] so high powers
    # cannot overflow before we test the singular values.
    basis = np.vander(np.linspace(0, 1, window_length), polyorder + 1)
    basis = basis / np.sqrt((basis * basis).sum(axis=0))
    singular = np.linalg.svd(basis, compute_uv=False)
    # A full-rank basis can still lose most of the digits in the individual
    # unit-vector fits. Keep at least half the digits of double precision,
    # and stay clear of SciPy's rank cutoff in the input precision.
    rcond = max(np.sqrt(np.finfo(np.float64).eps), 8 * window_length * np.finfo(dtype).eps)
    if not singular[-1] > rcond * singular[0]:
        return None
    fitted = _scipy_savgol(np.eye(window_length), window_length, polyorder, deriv=deriv, delta=delta,
                           axis=0, mode="interp")
    half = window_length // 2
    return fitted[:half].copy(), fitted[-half:].copy()


@functools.lru_cache(maxsize=64, typed=True)
def _savgol_strict_edge_plan(window_length, polyorder, deriv, delta, dtype_char):
    """Cached scaled Vandermonde basis matching SciPy's _fit_edge / _pu.polyfit bit-for-bit."""
    if window_length > _MAX_EDGE_WINDOW:
        return None
    dtype = np.dtype(dtype_char)
    order = polyorder + 1
    x = np.arange(0, window_length, dtype=dtype)
    powers = np.flip(np.arange(order, dtype=dtype))
    with np.errstate(all="ignore"):
        lhs = x[:, None] ** powers[None, :]
        scale = np.sqrt(np.sum(lhs * lhs, axis=0))
        if not (np.isfinite(scale).all() and np.all(scale > 0)):
            return None
        lhs /= scale
        if not np.isfinite(lhs).all():
            return None
    rcond = window_length * np.finfo(dtype).eps
    # Check conditioning once: rank-deficient bases emit RankWarning via SciPy.
    _, _, rank, _ = _scipy_lstsq(lhs, np.zeros((window_length, 1), dtype=dtype), cond=rcond, check_finite=False)
    if rank != order:
        return None
    half = window_length // 2
    il = np.arange(0, half, dtype=dtype)[:, None]
    ir = np.arange(window_length - half, window_length, dtype=dtype)[:, None]
    scale_row = scale.copy()
    deriv_scales = None
    if deriv > 0:
        cur = order
        factors = []
        for _ in range(deriv):
            factors.append(np.arange(cur - 1, 0, -1, dtype=dtype)[:, None])
            cur -= 1
        deriv_scales = tuple(factors)
    inv_delta = delta ** deriv
    lhs_f = np.asfortranarray(lhs)
    lhs_f.setflags(write=False)
    scale_row.setflags(write=False)
    il.setflags(write=False)
    ir.setflags(write=False)
    gelsd = _scipy_lapack.sgelsd if dtype_char == "f" else _scipy_lapack.dgelsd
    gelsd_lwork = _scipy_lapack.sgelsd_lwork if dtype_char == "f" else _scipy_lapack.dgelsd_lwork
    return lhs_f, scale_row, rcond, il, ir, deriv_scales, inv_delta, gelsd, gelsd_lwork


@functools.lru_cache(maxsize=128)
def _gelsd_work(dtype_char, m, n, nrhs):
    lwork_fn = _scipy_lapack.sgelsd_lwork if dtype_char == "f" else _scipy_lapack.dgelsd_lwork
    lwork, iwork, info = lwork_fn(m, n, nrhs)
    if info != 0:
        return None
    return max(1, int(lwork)), max(1, int(iwork))


def _fit_savgol_edges_strict(x, out, axis, window_length, polyorder, deriv, delta):
    """Reproduce SciPy's _fit_edges_polyfit bit-for-bit using cached direct LAPACK gelsd."""
    plan = _savgol_strict_edge_plan(window_length, polyorder, deriv, delta, x.dtype.char)
    if plan is None:
        return False
    lhs_f, scale, rcond, il, ir, deriv_scales, inv_delta, gelsd, _ = plan
    half = window_length // 2
    order = polyorder + 1
    if x.ndim == 2 and axis == 1:
        left_in = x[:, :window_length]
        right_in = x[:, -window_length:]
        if not (np.isfinite(left_in).all() and np.isfinite(right_in).all()):
            return False
        nrhs = x.shape[0]
        work = _gelsd_work(x.dtype.char, window_length, order, nrhs)
        if work is None:
            return False
        lwork, iwork = work
        b = np.empty((window_length, nrhs), dtype=x.dtype, order="F")
        for src, coords, edge in ((left_in, il, slice(None, half)), (right_in, ir, slice(-half, None))):
            b[...] = src.T
            sol, _, rank, info = gelsd(lhs_f, b, lwork, iwork, cond=rcond, overwrite_a=False, overwrite_b=True)
            if info != 0 or rank != order:
                return False
            coeffs = (sol[:order].T / scale).T
            if deriv_scales is not None:
                for f in deriv_scales:
                    coeffs = coeffs[:-1] * f
            vals = np.zeros((half, nrhs), dtype=coeffs.dtype)
            for j in range(coeffs.shape[0]):
                vals = vals * coords + coeffs[j]
            if deriv > 0:
                vals = vals / inv_delta
            out[:, edge] = vals.T
        return True
    sel = [slice(None)] * x.ndim
    sel[axis] = slice(None, window_length)
    left_in = x[tuple(sel)]
    sel[axis] = slice(-window_length, None)
    right_in = x[tuple(sel)]
    if not (np.isfinite(left_in).all() and np.isfinite(right_in).all()):
        return False
    swapped = axis != 0
    left_mat = (np.swapaxes(left_in, axis, 0) if swapped else left_in).reshape(window_length, -1)
    right_mat = (np.swapaxes(right_in, axis, 0) if swapped else right_in).reshape(window_length, -1)
    nrhs = left_mat.shape[1]
    work = _gelsd_work(x.dtype.char, window_length, order, nrhs)
    if work is None:
        return False
    lwork, iwork = work
    out_shp = list(out.shape)
    if swapped:
        out_shp[0], out_shp[axis] = out_shp[axis], out_shp[0]
    out_shp[0] = half
    b = np.empty((window_length, nrhs), dtype=x.dtype, order="F")
    for mat, coords, edge in ((left_mat, il, slice(None, half)), (right_mat, ir, slice(-half, None))):
        b[...] = mat
        sol, _, rank, info = gelsd(lhs_f, b, lwork, iwork, cond=rcond, overwrite_a=False, overwrite_b=True)
        if info != 0 or rank != order:
            return False
        coeffs = (sol[:order].T / scale).T
        if deriv_scales is not None:
            for f in deriv_scales:
                coeffs = coeffs[:-1] * f
        vals = np.zeros((half, nrhs), dtype=coeffs.dtype)
        for j in range(coeffs.shape[0]):
            vals = vals * coords + coeffs[j]
        if deriv > 0:
            vals = vals / inv_delta
        vals = vals.reshape(out_shp)
        if swapped:
            vals = np.swapaxes(vals, 0, axis)
        sel[axis] = edge
        out[tuple(sel)] = vals
    return True


@functools.cache
def _savgol_edges_reproduce_scipy():
    """Check the installed SciPy edge fit before using the cached LAPACK path."""
    # SciPy 1.15 fits float32 samples with np.polyfit in double precision.
    # Newer builds can fit in the input dtype. Check both ends and a derivative
    # once, then use SciPy's own fits if the rounding differs.
    rng = np.random.default_rng(42)
    for dtype, window, deriv in ((np.float32, 31, 0), (np.float64, 12, 2)):
        x = rng.standard_normal((7, 2 * window)).astype(dtype)
        out = np.empty_like(x)
        if not _fit_savgol_edges_strict(x, out, 1, window, 3, deriv, .3):
            return False
        expected = _scipy_savgol(x, window, 3, deriv=deriv, delta=.3, axis=1, mode="interp")
        half = window // 2
        for edge in (slice(None, half), slice(-half, None)):
            if out[:, edge].tobytes() != expected[:, edge].tobytes():
                return False
    return True


def _fit_savgol_edges(x, out, axis, edges):
    """Write both fitted edges into ``out``.

    False, with ``out`` incomplete, if a value is not finite or SciPy's fit in
    the precision of ``x`` could overflow on the way to it.
    """
    half, window = edges[0].shape
    lines = axis == x.ndim - 1
    limit = 2.0**100 if x.dtype == np.float32 else 2.0**1000
    if not lines:
        x, out = np.moveaxis(x, axis, -2), np.moveaxis(out, axis, -2)
    for weights, taken, put in ((edges[0], slice(None, window), slice(None, half)),
                                (edges[1], slice(-window, None), slice(-half, None))):
        samples = x[..., taken] if lines else x[..., taken, :]
        with np.errstate(all="ignore"):
            values = np.matmul(samples, weights.T) if lines else np.matmul(weights, samples)
        if not (np.abs(samples).max() <= limit and np.isfinite(values).all()):
            return False
        out[(..., put) if lines else (..., put, slice(None))] = values
    return True


@accelerated("signal.savgol_filter")
def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1,
                  mode="interp", cval=0.0):
    if type(x) is not np.ndarray or x.dtype not in (np.float32, np.float64):
        raise NotAccelerated("native Savitzky–Golay filtering takes a float32 or float64 NumPy array")
    _native.decline_small(x.size, 256)
    if (not all(isinstance(i, (int, np.integer)) for i in (window_length, polyorder, deriv, axis))
            or not -x.ndim <= axis < x.ndim or not 0 <= deriv <= polyorder < window_length
            or type(mode) is not str or mode not in ("mirror", "constant", "nearest", "interp", "wrap")
            or not _ordinary_real(delta) or not _ordinary_real(cval)):
        raise NotAccelerated("unsupported Savitzky–Golay parameters")
    if delta == 0:
        raise NotAccelerated("exceptional sample spacing uses SciPy")
    if _config.get_precision() == "strict" and (_config.get_device() == "gpu" or window_length == 1):
        raise NotAccelerated("strict results come from the CPU engine, or for a window of one sample from SciPy")
    # For short traces, fitting both edges accounts for most of the work.
    if mode == "interp" and x.shape[axis] < 4 * int(window_length):
        raise NotAccelerated("trace is short relative to the interpolation window")
    window_length, polyorder, deriv, axis = int(window_length), int(polyorder), int(deriv), int(axis) % x.ndim
    weights = _savgol_weights(window_length, polyorder, deriv, delta)
    half = window_length // 2
    interpolation = mode == "interp"
    if interpolation:
        mode, cval = "constant", 0.0
    interpolation = interpolation and half > 0
    # Strict results need the rounding of the installed SciPy's edge fit.
    strict = _config.get_precision() == "strict"
    edges = (_savgol_edge_weights(window_length, polyorder, deriv, delta, x.dtype.char)
             if interpolation and not strict else None)
    out = None
    if _config.get_device() != "gpu" and math.prod(x.shape[axis + 1:]) == 1:
        try:
            out = _native_signal.savgol_filter(x, axis, weights, edges, _SAVGOL_MODES[mode], float(cval))
            interpolation = interpolation and edges is None
        except NotAccelerated:
            pass
    if out is None:
        fir = _nd._correlate_pass(x.ndim, weights, axis, mode, cval, -1 if window_length % 2 == 0 else 0)
        x = _nd._input(x)
        out = _nd._run("signal.savgol_filter", x, [fir], None)
        interpolation = interpolation and not (edges is not None and _fit_savgol_edges(x, out, axis, edges))
    if interpolation:
        if not (strict and _savgol_edges_reproduce_scipy()
                and _fit_savgol_edges_strict(x, out, axis, window_length, polyorder, deriv, delta)):
            # Joining the two windows preserves both polynomial fits (and their
            # warnings) using the public SciPy API without filtering the full trace.
            selection = [slice(None)] * x.ndim
            selection[axis] = slice(None, window_length)
            left = x[tuple(selection)]
            selection[axis] = slice(-window_length, None)
            ends = np.concatenate((left, x[tuple(selection)]), axis=axis)
            fitted = _scipy_savgol(ends, window_length, polyorder, deriv=deriv,
                                   delta=delta, axis=axis, mode="interp")
            for edge in (slice(None, half), slice(-half, None)):
                selection[axis] = edge
                out[tuple(selection)] = fitted[tuple(selection)]
    return out


# Evaluating this pure delay yields exp(-1j * radians) for the exact frequency
# grid constructed by the installed SciPy. A length-three denominator selects
# the polynomial branch of freqz even for an integer worN.
_DELAY = np.array([0, 1], dtype=np.float32)
_UNIT_DENOMINATOR = np.array([1, 0, 0], dtype=np.float32)

_DEFAULT_ERRSTATE = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
_UINT32_MAX = (1 << 32) - 1
_F32_DTYPE = np.dtype(np.float32)
_F64_DTYPE = np.dtype(np.float64)


_SOS_CACHED_LIB = None
_SOS_SWEEP_FN = None
_SOS_ARRAY_SIZE = ctypes.sizeof(_native.Array)
_SOS_GRID_SIZE = ctypes.sizeof(_native_signal.SosGrid)
_SOS_OPTS_SIZE = ctypes.sizeof(_native.RouteOptions)
_SOS_INFO_SIZE = ctypes.sizeof(_native.RouteInfo)
_SOS_F32_CODE = _native.native_dtype(_F32_DTYPE)
_SOS_F64_CODE = _native.native_dtype(_F64_DTYPE)


class _SosScratch(threading.local):
    def __init__(self):
        self.arr = _native.Array(struct_size=_SOS_ARRAY_SIZE, abi_version=_native.SM_ARRAY_ABI_VERSION, ndim=2)
        self.grid = _native_signal.SosGrid(struct_size=_SOS_GRID_SIZE, abi_version=_native_signal.SM_SIGNAL_ABI_VERSION)
        self.opts = _native.RouteOptions(struct_size=_SOS_OPTS_SIZE, abi_version=_native.SM_ARRAY_ABI_VERSION)
        self.info = _native.RouteInfo(struct_size=_SOS_INFO_SIZE, abi_version=_native.SM_ARRAY_ABI_VERSION)
        self.w = _native.ArrayResult()
        self.h = _native.ArrayResult()
        self.arr_ref = ctypes.byref(self.arr)
        self.grid_ref = ctypes.byref(self.grid)
        self.opts_ref = ctypes.byref(self.opts)
        self.w_ref = ctypes.byref(self.w)
        self.h_ref = ctypes.byref(self.h)
        self.info_ref = ctypes.byref(self.info)


_sos_scratch = _SosScratch()


def _sos_sweep_fast(sos, points, values, step, fs, execution=None):
    global _SOS_CACHED_LIB, _SOS_SWEEP_FN
    lib = _native_signal.library()
    if lib is not _SOS_CACHED_LIB:
        _SOS_CACHED_LIB = lib
        _SOS_SWEEP_FN = getattr(lib, "sm_signal_sos_sweep", None)
    entry = _SOS_SWEEP_FN
    if entry is None:
        raise NotAccelerated("the native library lacks the SOS sweep")
    sc = _sos_scratch
    flags = sos.flags
    if flags.c_contiguous and flags.aligned:
        arr = sc.arr
        arr.data = sos.ctypes.data
        arr.dtype = _SOS_F32_CODE if sos.dtype == _F32_DTYPE else _SOS_F64_CODE
        arr.shape[0] = sos.shape[0]
        arr.shape[1] = 6
        arr_ref = sc.arr_ref
        held = sos
    else:
        arr, held = _native.as_native(sos)
        arr_ref = ctypes.byref(arr)
    grid = sc.grid
    grid.points = points
    grid.values = None if values is None else values.ctypes.data
    grid.step = step
    grid.sample_rate = fs
    opts = sc.opts
    opts.execution = _native._EXECUTIONS[_config.get_device()] if execution is None else execution
    opts.precision = _native._PRECISIONS[_config.get_precision()]
    info = sc.info
    info.engine = 0
    info.compute_dtype = 0
    info.reserved[0] = 0
    info.reserved[1] = 0
    w, h = sc.w, sc.h
    w.buffer = None
    h.buffer = None
    status = entry(_native.context(), arr_ref, sc.grid_ref, sc.opts_ref, sc.w_ref, sc.h_ref, sc.info_ref)
    if status != _native.SM_OK:
        try:
            _native.check(status)
        except (ValueError, MemoryError) as refusal:
            raise NotAccelerated(f"the native SOS sweep refused the call: {refusal}") from None
    del held
    frequencies, response = _native.to_numpy(w), _native.to_numpy(h)
    _native.record_route("signal.freqz_sos", info)
    return frequencies, response


def _native_sweep(sos, worN, whole, fs, execution=None):
    """The response by the native sweep, which builds SciPy's frequency grid itself."""
    if type(worN) is np.ndarray:
        if worN.dtype == sos.dtype and worN.flags.c_contiguous and worN.flags.aligned:
            values = worN
        else:
            with np.errstate(over="ignore"):    # an infinite frequency makes the sweep decline
                values = np.require(worN, dtype=sos.dtype, requirements=("C", "A"))
        return _sos_sweep_fast(sos, values.size, values, 0.0, fs, execution=execution)
    step = (2 * math.pi if whole else math.pi) / int(worN)
    return _sos_sweep_fast(sos, int(worN), None, step, fs, execution=execution)


@functools.cache
def _sweep_reproduces_scipy(dtype: str) -> bool:
    """Whether the native sweep returns the bits of the installed SciPy, NumPy, and C library.

    The sweep repeats NumPy's sequence of rounded operations. Another build of
    any of the three could fuse or order them differently, which changes some
    of the bits of almost every response, so a sample settles it.
    """
    rng = np.random.default_rng(1181)
    radius, angle = rng.uniform(0.3, 0.999, 5), rng.uniform(0, np.pi, 5)
    sections = rng.standard_normal((5, 6))
    sections[:, 3:] = np.column_stack((np.ones(5), -2 * radius * np.cos(angle), radius**2))
    sections[0, 2] = sections[0, 5] = 0.0
    sections = sections.astype(dtype)
    try:
        for worN, whole, fs in ((770, False, 2 * np.pi), (1021, True, 48000.0),
                                (rng.uniform(-9, 9, 1500).astype(dtype), False, 3.7)):
            native = _native_sweep(sections, worN, whole, fs, _native.SM_EXECUTION_CPU)
            for ours, reference in zip(native, _scipy_freqz_sos(sections, worN, whole, fs)):
                if ours.dtype != reference.dtype or ours.tobytes() != reference.tobytes():
                    return False
    except NotAccelerated:
        return False
    return True


@accelerated("signal.freqz_sos")
def freqz_sos(sos, worN=512, whole=False, fs=2*np.pi):
    if (type(sos) is not np.ndarray or (sos.dtype != _F32_DTYPE and sos.dtype != _F64_DTYPE) or sos.ndim != 2 or
            sos.shape[1] != 6 or not 1 <= sos.shape[0] <= 128):
        raise NotAccelerated("the native response accepts 1–128 real float32 or float64 biquads")
    if type(whole) not in (bool, np.bool_) or not _ordinary_real(fs):
        raise NotAccelerated("unsupported frequency grid options")
    tw = type(worN)
    if tw is np.ndarray:
        if worN.ndim != 1 or not (worN.dtype == _F32_DTYPE or worN.dtype == _F64_DTYPE or worN.dtype.kind in "iu"):
            raise NotAccelerated("the native response requires an integer or one-dimensional real frequency grid")
        frequencies = worN.size
    else:
        if worN is None:
            worN = 512
        elif tw in (list, tuple):
            try:
                worN = np.asarray(worN, dtype=sos.dtype)
            except (TypeError, ValueError, OverflowError):
                raise NotAccelerated("SciPy converts or refuses this frequency grid") from None
        if isinstance(worN, (int, np.integer)) and not isinstance(worN, (bool, np.bool_)):
            frequencies = int(worN)
        elif (type(worN) is np.ndarray and worN.ndim == 1 and
              (worN.dtype in (_F32_DTYPE, _F64_DTYPE) or worN.dtype.kind in "iu")):
            frequencies = worN.size
        else:
            raise NotAccelerated("the native response requires an integer or one-dimensional real frequency grid")
    if not 0 < frequencies <= _UINT32_MAX:
        raise NotAccelerated("empty or oversized frequency grid")
    if fs <= 0 or np.geterr() != _DEFAULT_ERRSTATE:
        raise NotAccelerated("exceptional frequency scale or floating-point settings use SciPy")
    fs, device = float(fs), _config.get_device()
    exact = _sweep_reproduces_scipy(sos.dtype.char)
    if device != "gpu" and exact:
        return _native_sweep(sos, worN, whole, fs)
    if (sos.dtype != np.float32 or device == "cpu" or _config.get_precision() == "strict" or
            not _native.has_metal()):
        raise NotAccelerated("the Metal response takes float32 sections in fast or refined precision")
    if not np.all(sos[:, 3] == 1) or not np.isfinite(sos).all():
        raise NotAccelerated("SOS denominator normalization and finite coefficients are required")
    if type(worN) is np.ndarray and not np.isfinite(worN).all():
        raise NotAccelerated("nonfinite frequencies use SciPy")
    if exact:
        return _native_sweep(sos, worN, whole, fs)
    if device == "auto":
        _native.decline_small(frequencies * sos.shape[0], 1 << 15)
    w, phase = freqz(_DELAY, _UNIT_DENOMINATOR, worN=worN, whole=whole, fs=fs)
    if phase.dtype != np.complex64:
        raise NotAccelerated("this SciPy frequency grid needs double-precision evaluation")
    return w, _native_signal.freqz_sos(sos, phase)
