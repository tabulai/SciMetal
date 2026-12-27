"""Savitzky–Golay filtering and frequency response of cascaded biquads."""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy.signal import freqz, savgol_coeffs, savgol_filter as _scipy_savgol

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated
from ..ndimage import _filters as _nd
from . import _native_signal


def _ordinary_real(value):
    if isinstance(value, (int, np.integer)):
        return abs(int(value)) <= 2**53
    return isinstance(value, (float, np.float16, np.float32, np.float64)) and math.isfinite(value)


@functools.lru_cache(maxsize=128)
def _savgol_weights(window_length, polyorder, deriv, delta):
    weights = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)
    weights.setflags(write=False)
    return weights


@functools.lru_cache(maxsize=128)
def _savgol_edge_weights(window_length, polyorder, deriv, delta, dtype):
    """What SciPy's edge fits do to a window, as two (window // 2, window) matrices.

    The fitted values are linear in the samples, so fitting the unit vectors
    once gives the weights of every later fit. None where SciPy's fit finds the
    polynomial basis rank deficient in ``dtype``: it then warns on every call.
    """
    basis = np.vander(np.arange(window_length, dtype=dtype), polyorder + 1)
    basis = basis / np.sqrt((basis * basis).sum(axis=0))
    singular = np.linalg.svd(basis, compute_uv=False)
    if not singular[-1] > 8 * window_length * np.finfo(dtype).eps * singular[0]:
        return None
    fitted = _scipy_savgol(np.eye(window_length), window_length, polyorder, deriv=deriv, delta=delta,
                           axis=0, mode="interp")
    half = window_length // 2
    return fitted[:half].copy(), fitted[-half:].copy()


def _fit_savgol_edges(x, out, axis, edges):
    """Write both fitted edges into ``out``; False, with ``out`` incomplete, if a value is not finite."""
    window = edges[0].shape[1]
    x, out = np.moveaxis(x, axis, -1), np.moveaxis(out, axis, -1)
    for weights, taken, put in ((edges[0], slice(None, window), slice(None, len(edges[0]))),
                                (edges[1], slice(-window, None), slice(-len(edges[1]), None))):
        with np.errstate(all="ignore"):
            values = np.matmul(x[..., taken], weights.T)
        if not np.isfinite(values).all():
            return False
        out[..., put] = values
    return True


@accelerated("signal.savgol_filter")
def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1,
                  mode="interp", cval=0.0):
    if _config.get_precision() == "strict":
        raise NotAccelerated("strict Savitzky–Golay filtering uses SciPy's accumulation and edge fits")
    if type(x) is not np.ndarray or x.dtype not in (np.float32, np.float64):
        raise NotAccelerated("native Savitzky–Golay filtering takes a float32 or float64 NumPy array")
    x = _nd._input(x)
    if (not all(isinstance(i, (int, np.integer)) for i in (window_length, polyorder, deriv, axis))
            or not -x.ndim <= axis < x.ndim or not 0 <= deriv <= polyorder < window_length
            or type(mode) is not str or mode not in ("mirror", "constant", "nearest", "interp", "wrap")
            or not _ordinary_real(delta) or not _ordinary_real(cval)):
        raise NotAccelerated("unsupported Savitzky–Golay parameters")
    if delta == 0:
        raise NotAccelerated("exceptional sample spacing uses SciPy")
    # For short traces, fitting both edges accounts for most of the work.
    if mode == "interp" and x.shape[axis] < 4 * int(window_length):
        raise NotAccelerated("trace is short relative to the interpolation window")
    window_length, polyorder, deriv, delta = int(window_length), int(polyorder), int(deriv), float(delta)
    coeffs = _savgol_weights(window_length, polyorder, deriv, delta)
    interpolation = mode == "interp"
    fir = _nd._correlate_pass(x.ndim, coeffs[::-1], axis, "constant" if interpolation else mode,
                              0.0 if interpolation else cval, -1 if window_length % 2 == 0 else 0)
    out = _nd._run("signal.savgol_filter", x, [fir], None)
    half = window_length // 2
    if interpolation and half:
        edges = _savgol_edge_weights(window_length, polyorder, deriv, delta, x.dtype.char)
        if edges is not None and _fit_savgol_edges(x, out, axis, edges):
            return out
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


@accelerated("signal.freqz_sos")
def freqz_sos(sos, worN=512, whole=False, fs=2*np.pi):
    if _config.get_precision() == "strict" or _config.get_device() == "cpu" or not _native.has_metal():
        raise NotAccelerated("the SOS response kernel requires Metal and fast or refined precision")
    if (type(sos) is not np.ndarray or sos.dtype != np.float32 or sos.ndim != 2 or
            sos.shape[1] != 6 or not 1 <= sos.shape[0] <= 128):
        raise NotAccelerated("the Metal response accepts 1–128 real float32 biquads")
    if type(whole) not in (bool, np.bool_) or not _ordinary_real(fs):
        raise NotAccelerated("unsupported frequency grid options")
    if isinstance(worN, (int, np.integer)) and not isinstance(worN, (bool, np.bool_)):
        frequencies = int(worN)
    elif type(worN) is np.ndarray and worN.ndim == 1 and worN.dtype in (np.float32, np.float64):
        frequencies = worN.size
    else:
        raise NotAccelerated("the Metal response requires an integer or one-dimensional real frequency grid")
    if not 0 < frequencies <= np.iinfo(np.uint32).max:
        raise NotAccelerated("empty or oversized frequency grid")
    if _config.get_device() == "auto":
        _native.decline_small(frequencies * sos.shape[0], 1 << 15)
    if (fs <= 0 or
            np.geterr() != {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}):
        raise NotAccelerated("exceptional frequency scale or floating-point settings use SciPy")
    if not np.all(sos[:, 3] == 1) or not np.isfinite(sos).all():
        raise NotAccelerated("SOS denominator normalization and finite coefficients are required")
    if type(worN) is np.ndarray and not np.isfinite(worN).all():
        raise NotAccelerated("nonfinite frequencies use SciPy")
    w, phase = freqz(_DELAY, _UNIT_DENOMINATOR, worN=worN, whole=whole, fs=fs)
    if phase.dtype != np.complex64:
        raise NotAccelerated("this SciPy frequency grid needs double-precision evaluation")
    return w, _native_signal.freqz_sos(sos, phase)
