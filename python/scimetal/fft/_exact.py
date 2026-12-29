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

import atexit
from concurrent.futures import ThreadPoolExecutor
import functools
import itertools
import math
import os
import threading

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


_STEAL_LOCK = threading.Lock()
_STEAL_POOL: ThreadPoolExecutor | None = None
_STEAL_WORKERS = os.cpu_count() or 1


def _reset_steal_pool():
    global _STEAL_POOL
    _STEAL_POOL = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_steal_pool)


def _shutdown_steal_pool():
    global _STEAL_POOL
    pool = _STEAL_POOL
    _STEAL_POOL = None
    if pool is not None:
        pool.shutdown(wait=False)


atexit.register(_shutdown_steal_pool)


def _steal_pool() -> ThreadPoolExecutor:
    global _STEAL_POOL
    pool = _STEAL_POOL
    if pool is None:
        with _STEAL_LOCK:
            pool = _STEAL_POOL
            if pool is None:
                pool = ThreadPoolExecutor(max_workers=_STEAL_WORKERS, thread_name_prefix="sm-fft-exact")
                _STEAL_POOL = pool
    return pool


def _steal_rows_2d(run_slice, source_2d, target_2d, chunk_rows):
    """Dynamic work-stealing across all physical cores (P + E) in even-row chunks, bit-exact to workers=1."""
    nrows = source_2d.shape[0]
    next_row = [0]
    lock = threading.Lock()

    def worker(_):
        while True:
            with lock:
                r0 = next_row[0]
                if r0 >= nrows:
                    return
                r1 = min(r0 + chunk_rows, nrows)
                next_row[0] = r1
            run_slice(source_2d[r0:r1], target_2d[r0:r1], r0, r1)

    list(_steal_pool().map(worker, range(_STEAL_WORKERS)))


def _use_steal(rows, cols, inplace=False):
    if _STEAL_WORKERS <= _native.performance_cores() or rows < 64:
        return False
    # Python ThreadPoolExecutor beats ducc0's 16-core pool on very long rows (e.g. 1024x65536)
    # or large in-place 2D passes; on out-of-place 4096^2 / r2c, ducc0's zero-GIL C++ pool wins.
    return (cols >= 16384 and rows * cols >= (4 << 20)) or (inplace and rows * cols >= (8 << 20))


_EXACT_POW2_LENS = (1024, 2048, 4096, 65536)


def _use_exact_pow2(rows, cols):
    if cols == 65536:
        return rows >= 1
    return cols in _EXACT_POW2_LENS and rows >= 64 and rows * cols >= (1 << 20)


def _contiguous_c2c(source, target, forward, limit, scale=None):
    """Bit-exact last-axis c2c on a C-contiguous complex128 array; returns True if ``scale`` was fused."""
    rows = source.size // source.shape[-1]
    cols = source.shape[-1]
    if _use_exact_pow2(rows, cols):
        even = rows if cols == 65536 else (rows & ~1)
        s2 = source.reshape(rows, cols)
        t2 = target.reshape(rows, cols)
        sc = 1.0 if scale is None else float(scale)
        if _native_fft.exact_c2c_pow2_c128(s2, t2, even, cols, forward, 0, sc):
            if rows != even:
                _core.c2c(s2[even:], (1,), forward, 0, t2[even:], 1)
                if scale is not None:
                    _scale(t2[even:], scale)
            return scale is not None
    inplace = (source is target) or (source.__array_interface__["data"][0] == target.__array_interface__["data"][0])
    if _use_steal(rows, cols, inplace=inplace):
        s2 = source.reshape(rows, cols)
        t2 = target.reshape(rows, cols)
        even = rows & ~1
        chunk = max(2, min(64, (262144 // max(cols, 1)) & ~1))
        _steal_rows_2d(lambda a, b, _r0, _r1: _core.c2c(a, (1,), forward, 0, b, 1), s2[:even], t2[:even], chunk)
        if rows != even:
            _core.c2c(s2[even:], (1,), forward, 0, t2[even:], 1)
        return False
    axis = source.ndim - 1
    _pass(lambda a, b, count: _core.c2c(a, (axis,), forward, 0, b, count), source, target, axis, limit)
    return False


def _contiguous_r2c(source, target, forward, limit):
    rows = source.size // source.shape[-1]
    cols = source.shape[-1]
    if forward and cols == 4096 and rows >= 64 and rows * cols >= (1 << 20):
        # Match ducc0's 2-row SIMD pairing on even rows and 1-row on trailing odd row.
        even = rows & ~1
        s2 = source.reshape(rows, cols)
        t2 = target.reshape(rows, target.shape[-1])
        if _native_fft.exact_r2c_4096_c128(s2, t2, even, 1.0):
            if rows != even:
                _core.r2c(s2[even:], (1,), forward, 0, t2[even:], 1)
            return
    if _use_steal(rows, cols, inplace=False) and rows % 2 == 0:
        s2 = source.reshape(rows, cols)
        t2 = target.reshape(rows, target.shape[-1])
        chunk = max(2, min(64, (262144 // max(cols, 1)) & ~1))
        _steal_rows_2d(lambda a, b, _r0, _r1: _core.r2c(a, (1,), forward, 0, b, 1), s2, t2, chunk)
        return
    axis = source.ndim - 1
    _pass(lambda a, b, count: _core.r2c(a, (axis,), forward, 0, b, count), source, target, axis, limit)


def _exp_shift_of(scale):
    """Exact integer k <= 0 if scale == 2^k and -1074 <= k <= 0, else None."""
    if scale is None or scale == 1.0:
        return 0
    if not (scale > 0.0 and math.isfinite(scale)):
        return None
    mant, exp = math.frexp(scale)
    if mant == 0.5 and -1074 <= exp - 1 <= 0:
        return exp - 1
    return None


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
    """Whether any pass in ``by_passes`` benefits from bit-exact GPU transpose or all-core stealing."""
    if kind in (R2C, C2R):
        half = list(shape)
        half[axes[-1]] = half[axes[-1]] // 2 + 1
        if _config.get_device() != "cpu" and _native.has_metal():
            if any(_should_transpose(half, axis) for axis in axes[:-1]):
                return True
        if kind == R2C:
            rows, cols = math.prod(shape[:-1]), shape[-1]
            if (cols == 4096 and rows >= 64 and rows * cols >= (1 << 20)) or _use_steal(rows, cols):
                return True
        return False
    if _config.get_device() != "cpu" and _native.has_metal():
        if any(_should_transpose(shape, axis) for axis in axes):
            return True
    if len(axes) == 1 and axes[0] == x.ndim - 1:
        rows = math.prod(shape[:-1])
        cols = shape[-1]
        if _use_exact_pow2(rows, cols) or _use_steal(rows, cols):
            return True
    return False


def by_1d_r2c_pooled_applies(x, kind, shape):
    """Whether 1-D float64 rfft benefits from native exact r2c or pooled output allocation."""
    if not KNOWN or x.ndim != 1 or kind != R2C:
        return False
    if not (x.flags.c_contiguous and x.flags.aligned and x.dtype.isnative and x.dtype.char == "d"):
        return False
    if shape[0] != x.shape[0]:
        return False
    if shape[0] == (1 << 22):
        return True
    if _config.get_device() == "cpu" or not _native.has_metal():
        return False
    return shape[0] >= (1 << 19)


def by_1d_r2c_pooled(x, n, norm, threads):
    """Bit-exact 1-D float64 rfft into a pooled native output buffer."""
    use_pool = _config.get_device() != "cpu" and _native.has_metal()
    out = _alloc((n // 2 + 1,), np.complex128, use_pool)
    if n == (1 << 22):
        scale = {0: 1.0, 1: 1.0 / math.sqrt(n), 2: 1.0 / n}[norm]
        if _native_fft.exact_r2c_1d_pow2(x, out, n, scale):
            return out
    return _core.r2c(x, (0,), True, norm, out, threads)


def by_1d_4step_applies(x, kind, shape):
    """Whether 1-D complex128 fft/ifft can run bit-exact via native 65536 or 4-step ducc0 twiddles."""
    if not KNOWN or x.ndim != 1 or kind not in (FORWARD, 2):  # FORWARD=1, INVERSE=2
        return False
    if not (x.flags.c_contiguous and x.flags.aligned and x.dtype.isnative and x.dtype.char == "D"):
        return False
    n = shape[0]
    if n != x.shape[0]:
        return False
    if n == 65536:
        return True
    if n == 1_000_000:
        return True
    if n < (1 << 19) or (n & (n - 1)) != 0:
        return False
    parts = _split(n)
    return len(parts) == 2 and min(parts) >= 16


def by_1d_4step(x, kind, n, norm, limit):
    """Bit-exact 1-D complex128 fft/ifft matching scipy.fft(..., workers=1) byte for byte."""
    x = np.asarray(x)
    forward = kind == FORWARD
    use_pool = _config.get_device() != "cpu" and _native.has_metal()
    scale = {0: None, 1: 1.0 / math.sqrt(n), 2: 1.0 / n}[norm]
    if n == 65536:
        out = _alloc((n,), np.complex128, use_pool)
        sc = 1.0 if scale is None else float(scale)
        if _native_fft.exact_c2c_pow2_c128(x, out, 1, 65536, forward, 0, sc):
            return out
        return _core.c2c(x, (0,), forward, norm, None, 1)
    if n in (1 << 20, 1_000_000):
        out = _alloc((n,), np.complex128, use_pool)
        sc = 1.0 if scale is None else float(scale)
        if _native_fft.exact_c2c_1d_fused(x, out, n, forward, sc):
            return out
        return _core.c2c(x, (0,), forward, norm, None, _common(_split(n), 2, min(limit, thread_limit())))

    limit = min(limit, thread_limit())
    m1, m2 = sorted(_split(n))  # m1 <= m2, both even >= 16
    exp_shift = _exp_shift_of(scale)

    # Step 1: transpose (m1, m2) -> tmp (m2, m1)
    tmp = _alloc((m2, m1), np.complex128, use_pool)
    if not _native_fft.exact_transpose_c128(x, tmp, 1, m1, m2):
        tmp[...] = np.ascontiguousarray(x.reshape(m1, m2).T)

    # Steps 2 & 3: contiguous c2c along axis 1 (length m1) + bit-exact ducc0 2-level twiddle + transpose -> res (m1, m2).
    # Fast path: depth-first L1D NEON c2c with fused in-register ducc0 2-level twiddle (zero extra DRAM pass!)
    # followed by GPU uint4 (or 8x8 stnp CPU) transpose tmp -> res.
    res = _alloc((m1, m2), np.complex128, use_pool)
    is_pow2 = (n & (n - 1)) == 0
    if is_pow2 and _use_exact_pow2(m2, m1) and m2 % 2 == 0 and _native_fft.exact_c2c_pow2_c128(tmp, tmp, m2, m1, forward, m2, 1.0):
        if not _native_fft.exact_transpose_c128(tmp, res, 1, m2, m1):
            res[...] = np.ascontiguousarray(tmp.T)
    elif is_pow2 and use_pool and m2 >= 64 and m2 % 2 == 0:
        _contiguous_c2c(tmp, tmp, forward, limit)
        if not _native_fft.exact_twiddle_c128_inplace(tmp, m1, m2, forward):
            return _core.c2c(x, (0,), forward, norm, None, _common(_split(n), 2, limit))
        if not _native_fft.exact_transpose_c128(tmp, res, 1, m2, m1):
            res[...] = np.ascontiguousarray(tmp.T)
    else:
        _contiguous_c2c(tmp, tmp, forward, limit)
        if not _native_fft.exact_twiddle_transpose_c128(tmp, res, m1, m2, forward):
            return _core.c2c(x, (0,), forward, norm, None, _common(_split(n), 2, limit))

    # Step 4: contiguous c2c along axis 1 (length m2), fusing non-pow2 scale directly into Stage 3 registers if needed.
    fuse_shift = exp_shift if (exp_shift is not None and exp_shift < 0) else 0
    step4_scale = scale if (scale is not None and fuse_shift == 0) else None
    scaled_in_step4 = _contiguous_c2c(res, res, forward, limit, scale=step4_scale)

    # Step 5: reuse tmp as out! Transpose (m1, m2) -> tmp (m2, m1) reshaped to (n,), fusing exact 2^k scaling.
    out = tmp.reshape(n)
    if not _native_fft.exact_transpose_c128(res, out, 1, m1, m2, fuse_shift):
        out.reshape(m2, m1)[...] = res.T
        fuse_shift = 0
    if scale is not None and fuse_shift == 0 and not scaled_in_step4:
        _scale(out, scale)
    return out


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

    def complex_pass(source, target, axis, fuse_exp_shift=0, fuse_scale=None):
        if _should_transpose(source.shape, axis):
            batch = math.prod(source.shape[:axis])
            rows = source.shape[axis]
            cols = math.prod(source.shape[axis + 1:])
            tshape = (cols, rows) if batch == 1 else (batch, cols, rows)
            tmp = _alloc(tshape, np.complex128, True)
            if _native_fft.exact_transpose_c128(source, tmp, batch, rows, cols, fuse_exp_shift):
                t_axis = len(tshape) - 1
                if batch == 1:
                    _contiguous_c2c(tmp, tmp, forward, limit)
                else:
                    _pass(lambda a, b, count: _core.c2c(a, (t_axis,), forward, 0, b, count), tmp, tmp, t_axis, limit)
                if _native_fft.exact_transpose_c128(tmp, target, batch, cols, rows):
                    return False
                target[...] = np.swapaxes(tmp.reshape(batch, cols, rows), 1, 2).reshape(target.shape)
                return False
        if fuse_exp_shift:
            _scale(source, math.ldexp(1.0, fuse_exp_shift))
        if axis == source.ndim - 1:
            return _contiguous_c2c(source, target, forward, limit, scale=fuse_scale)
        _pass(lambda a, b, count: _core.c2c(a, (axis,), forward, 0, b, count), source, target, axis, limit)
        return False

    if kind == R2C:
        result = _alloc(half, np.complex128, use_pool)
        if last == x.ndim - 1:
            _contiguous_r2c(x, result, forward, limit)
        else:
            _pass(lambda a, b, count: _core.r2c(a, (last,), forward, 0, b, count), x, result, last, limit)
        exp_shift = _exp_shift_of(scale)
        fused = (exp_shift is not None and exp_shift < 0 and len(axes) > 1
                 and _should_transpose(result.shape, axes[0]))
        if not fused:
            _scale(result, scale)
        for idx, axis in enumerate(axes[:-1]):
            complex_pass(result, result, axis, exp_shift if (fused and idx == 0) else 0)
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
        exp_shift = _exp_shift_of(scale)
        fuse_after_first = (exp_shift is not None and exp_shift < 0 and len(order) > 1
                            and _should_transpose(result.shape, order[1]))
        for position, axis in enumerate(order):
            pass_scale = scale if (position == 0 and not fuse_after_first) else None
            did_scale = complex_pass(result if position else x, result, axis,
                                     exp_shift if (fuse_after_first and position == 1) else 0,
                                     fuse_scale=pass_scale)
            if position == 0 and not fuse_after_first and not did_scale:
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
