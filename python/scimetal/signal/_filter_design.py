"""Savitzky–Golay filtering and frequency response of cascaded biquads."""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy.signal import freqz, freqz_sos as _scipy_freqz_sos, savgol_coeffs, savgol_filter as _scipy_savgol

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated
from ..ndimage import _filters as _nd
from . import _native_signal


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
    # Strict results take the ends from SciPy's own fit, whose rounding no matrix repeats.
    edges = (_savgol_edge_weights(window_length, polyorder, deriv, delta, x.dtype.char)
             if interpolation and _config.get_precision() != "strict" else None)
    fir = _nd._correlate_pass(x.ndim, weights, axis, mode, cval, -1 if window_length % 2 == 0 else 0)
    out = None
    if _config.get_device() != "gpu" and math.prod(x.shape[axis + 1:]) == 1:
        try:
            out = _native_signal.savgol_filter(x, axis, weights, edges, fir[2], fir[6])
            interpolation = interpolation and edges is None
        except NotAccelerated:
            pass
    if out is None:
        x = _nd._input(x)
        out = _nd._run("signal.savgol_filter", x, [fir], None)
        interpolation = interpolation and not (edges is not None and _fit_savgol_edges(x, out, axis, edges))
    if interpolation:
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


def _native_sweep(sos, worN, whole, fs, execution=None):
    """The response by the native sweep, which builds SciPy's frequency grid itself."""
    if type(worN) is np.ndarray:
        with np.errstate(over="ignore"):    # an infinite frequency makes the sweep decline
            values = np.ascontiguousarray(worN, dtype=sos.dtype)
        return _native_signal.sos_sweep(sos, values.size, values, 0.0, fs, execution=execution)
    step = (2 * math.pi if whole else math.pi) / int(worN)
    return _native_signal.sos_sweep(sos, int(worN), None, step, fs, execution=execution)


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
    if (type(sos) is not np.ndarray or sos.dtype not in (np.float32, np.float64) or sos.ndim != 2 or
            sos.shape[1] != 6 or not 1 <= sos.shape[0] <= 128):
        raise NotAccelerated("the native response accepts 1–128 real float32 or float64 biquads")
    if type(whole) not in (bool, np.bool_) or not _ordinary_real(fs):
        raise NotAccelerated("unsupported frequency grid options")
    if worN is None:
        worN = 512
    elif type(worN) in (list, tuple):
        try:
            worN = np.asarray(worN, dtype=sos.dtype)
        except (TypeError, ValueError, OverflowError):
            raise NotAccelerated("SciPy converts or refuses this frequency grid") from None
    if isinstance(worN, (int, np.integer)) and not isinstance(worN, (bool, np.bool_)):
        frequencies = int(worN)
    elif (type(worN) is np.ndarray and worN.ndim == 1 and
          (worN.dtype in (np.float32, np.float64) or worN.dtype.kind in "iu")):
        frequencies = worN.size
    else:
        raise NotAccelerated("the native response requires an integer or one-dimensional real frequency grid")
    if not 0 < frequencies <= np.iinfo(np.uint32).max:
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
