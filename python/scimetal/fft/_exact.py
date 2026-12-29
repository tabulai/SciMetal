"""SciPy's transforms on several threads, bit for bit what one thread computes.

SciPy 1.18's FFT core transforms an array one axis after the other. In each
such pass every thread gets an equal, contiguous share of the rows, transforms
them in SIMD groups and what is left over one by one, and only that last choice
affects the rounding (in the last place). So the number of threads does not
show in the result when every share but the last consists of whole groups.

``workers`` finds a number with that property for all passes of a call.
``by_passes`` is for calls that have none, or only a small one, such as every
2-D real transform of a power-of-two size, whose half spectrum has an odd
number of columns: it makes SciPy's passes one at a time, each on all threads
but for a few rows.

Other versions of SciPy may divide the work in other ways. ``KNOWN`` is False
there, and a call has to be left as the caller made it.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import scipy
import scipy.fft

from .. import _config, _native
from . import _native_fft
from ._native_fft import C2R, FORWARD, R2C

try:
    from scipy.fft._duccfft import pyduccfft as _core
except ImportError:
    _core = None

KNOWN = _core is not None and scipy.__version__.split(".")[:2] == ["1", "18"]
# Rows in a SIMD group, by dtype after SciPy's promotion.
_GROUP = {"f": 4, "F": 4, "d": 2, "D": 2}
# From this length a complex 1-D transform is made as a 2-D one, in two passes.
_SPLIT_MIN_POINTS = 1 << 17


def workers(x, kind, shape, axes, limit):
    """The largest worker count up to ``limit`` that leaves every bit of the result as it is.

    ``shape`` is that of the full transform: the real array's for a real one.
    """
    group = _GROUP.get(np.result_type(x.dtype, np.float32 if x.dtype.kind in "fc" else np.float64).char)
    if not KNOWN or group is None:
        return 1
    return _common(_rows(x, kind, shape, axes), group, min(limit, thread_limit()))


def _common(rows, group, limit):
    for count in range(limit, 1, -1):
        if all(share % group == 0 for r in rows for share in _shares(r, count)[:-1]):
            return count
    return 1


def _shares(rows, count):
    """The number of rows each of ``count`` threads gets."""
    count = min(rows, count)
    share, longer = divmod(rows, count)
    return [share + 1] * longer + [share] * (count - longer)


def _rows(x, kind, shape, axes):
    """The number of rows in each pass."""
    if x.dtype.kind != "c" and kind != C2R:
        kind = R2C  # a complex transform of real input is one too, completed by symmetry
    shape = list(shape)
    if x.ndim == 1:
        # Threads share out the whole SIMD vectors inside one transform, except
        # in a long complex one, whose passes are divided like any others.
        return _split(shape[0]) if kind not in (R2C, C2R) and shape[0] >= _SPLIT_MIN_POINTS else []
    if kind in (R2C, C2R):
        shape[axes[-1]] = shape[axes[-1]] // 2 + 1  # what the complex passes see
    points = math.prod(shape)
    return [points // shape[axis] for axis in axes]


def _split(n):
    """The rows and columns of the 2-D transform that stands for a long one of ``n`` points."""
    factors, divisor = [], 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            factors.append(divisor)
            n //= divisor
        divisor += 1
    parts = [1, 1]
    for factor in sorted(factors + [n], reverse=True):
        parts[parts[0] > parts[1]] *= factor
    return parts if min(parts) >= 16 else []


@functools.cache
def thread_limit():
    """The most threads SciPy starts, up to one per performance core; 1 if it does not share rows as above.

    Its pool can be smaller than asked for (OMP_NUM_THREADS), so this is read
    off a probe with equal rows: the last row of an odd share, transformed on
    its own, comes out different. 213 rows tell all counts up to 64 apart.
    """
    rows, cores = 213, _native.performance_cores()
    row = np.random.default_rng(0).standard_normal(1024).view(np.complex128)
    result = _core.c2c(np.tile(row, (rows, 1)), (1,), True, 0, None, cores)
    alone = np.flatnonzero((result != result[0]).any(axis=1)).tolist()
    for count in range(cores, 1, -1):
        shares = _shares(rows, count)
        if alone == [end - 1 for end, share in zip(itertools.accumulate(shares), shares) if share % 2]:
            return count
    return 1


def by_passes_applies(x, kind, shape, axes):
    """Whether ``by_passes`` makes this transform as SciPy does: in the same order, from the same numbers."""
    if not KNOWN or x.ndim < 2 or not (x.flags.c_contiguous and x.flags.aligned and x.dtype.isnative):
        return False
    if kind == R2C:
        return x.dtype.char == "d" and tuple(shape) == x.shape
    if x.dtype.char != "D" or 1 in x.shape:
        return False
    if kind == C2R:
        last = x.ndim - 1
        return axes[-1] == last and x.shape == (*shape[:-1], shape[-1] // 2 + 1)
    return tuple(shape) == x.shape


def _should_transpose(shape, axis):
    """Whether GPU uint4 transpose + contiguous axis=-1 beats strided DTLB thrashing."""
    if axis == len(shape) - 1:
        return False
    if _config.get_device() == "cpu" or not _native.has_metal():
        return False
    batch = math.prod(shape[:axis])
    rows = shape[axis]
    cols = math.prod(shape[axis + 1:])
    # Require batch == 1 or even cols so duccfft's 2-row SIMD pairing is bit-identical.
    if batch > 65535 or (batch > 1 and cols % 2 != 0):
        return False
    return rows >= 1024 and cols >= 512 and batch * rows * cols >= (1 << 20)


def wants_transpose(x, kind, shape, axes):
    """Whether any pass in ``by_passes`` benefits from bit-exact GPU transpose."""
    if _config.get_device() == "cpu" or not _native.has_metal():
        return False
    if kind in (R2C, C2R):
        half = list(shape)
        half[axes[-1]] = half[axes[-1]] // 2 + 1
        return any(_should_transpose(half, axis) for axis in axes[:-1])
    return any(_should_transpose(shape, axis) for axis in axes)


def _alloc(shape, dtype, use_pool):
    if use_pool and math.prod(shape) >= (1 << 18):
        return _native_fft.exact_alloc(shape, dtype)
    return np.empty(shape, dtype)


def by_passes(x, kind, shape, axes, norm, limit):
    """SciPy's n-D transform, pass by pass. ``norm`` is SciPy's code (0 none, 1 ortho, 2 full)."""
    x = np.asarray(x)
    forward = kind in (FORWARD, R2C)
    limit = min(limit, thread_limit())
    size = math.prod(shape[axis] for axis in axes)
    scale = {0: None, 1: 1.0 / math.sqrt(size), 2: 1.0 / size}[norm]
    last, half = axes[-1], list(shape)
    half[last] = half[last] // 2 + 1
    use_pool = _config.get_device() != "cpu" and _native.has_metal()

    def complex_pass(source, target, axis):
        if _should_transpose(source.shape, axis):
            batch = math.prod(source.shape[:axis])
            rows = source.shape[axis]
            cols = math.prod(source.shape[axis + 1:])
            tshape = (cols, rows) if batch == 1 else (batch, cols, rows)
            tmp = _alloc(tshape, np.complex128, True)
            if _native_fft.exact_transpose_c128(source, tmp, batch, rows, cols):
                t_axis = len(tshape) - 1
                _pass(lambda a, b, count: _core.c2c(a, (t_axis,), forward, 0, b, count), tmp, tmp, t_axis, limit)
                if _native_fft.exact_transpose_c128(tmp, target, batch, cols, rows):
                    return
                target[...] = np.swapaxes(tmp.reshape(batch, cols, rows), 1, 2).reshape(target.shape)
                return
        _pass(lambda a, b, count: _core.c2c(a, (axis,), forward, 0, b, count), source, target, axis, limit)

    if kind == R2C:
        result = _alloc(half, np.complex128, use_pool)
        _pass(lambda a, b, count: _core.r2c(a, (last,), forward, 0, b, count), x, result, last, limit)
        _scale(result, scale)
        for axis in axes[:-1]:
            complex_pass(result, result, axis)
    elif kind == C2R:
        spectrum, work = x, _alloc(half, np.complex128, use_pool) if len(axes) > 1 else None
        for axis in axes[:-1]:
            complex_pass(spectrum, work, axis)
            spectrum = work
        result = _alloc(shape, np.float64, use_pool)
        _pass(lambda a, b, count: _core.c2r(a, (last,), shape[last], forward, 0, b, count), spectrum, result, last, limit)
        _scale(result, scale)
    else:
        # SciPy starts with the axis along which the array is contiguous.
        order, contiguous = list(axes), x.ndim - 1
        if contiguous in order:
            at = order.index(contiguous)
            order[0], order[at] = order[at], order[0]
        result = _alloc(shape, np.complex128, use_pool)
        for position, axis in enumerate(order):
            complex_pass(result if position else x, result, axis)
            if position == 0:
                _scale(result, scale)
    return result


def _pass(run, source, target, axis, limit):
    """One pass along ``axis``: whole groups for every thread, then the few rows left over."""
    along = max((a for a in range(source.ndim) if a != axis), key=lambda a: source.shape[a])
    lines = source.size // (source.shape[axis] * source.shape[along])
    step = 2 * limit // math.gcd(lines, 2 * limit)
    whole = source.shape[along] // step * step
    for part in (slice(0, whole), slice(whole, None)):
        part = (slice(None),) * along + (part,)
        rows = source[part].size // source.shape[axis]
        if rows:
            run(source[part], target[part], _common([rows], 2, limit))


def _scale(values, factor):
    if factor is not None:
        view = values.view(np.float64)
        if view.flags.c_contiguous and view.size >= 65536 and _native_fft.exact_scale_f64(view, factor):
            return
        # SciPy normalizes inside its FFT kernel, outside NumPy's errstate.
        with np.errstate(all="ignore"):
            np.multiply(view, factor, out=view)
