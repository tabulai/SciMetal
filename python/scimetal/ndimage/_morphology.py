"""Native routes for scipy.ndimage's min/max, rank/median, and grayscale morphology filters.

Covers 15 functions:
- ``minimum_filter1d``, ``maximum_filter1d``, ``minimum_filter``, ``maximum_filter``
- ``rank_filter``, ``median_filter``, ``percentile_filter``
- ``grey_erosion``, ``grey_dilation``, ``grey_opening``, ``grey_closing``,
  ``morphological_gradient``, ``morphological_laplace``, ``white_tophat``,
  ``black_tophat``

The CPU engines work in the array's own dtype, many pixels to an instruction, and
return what SciPy 1.18.1 returns on arm64 in every precision mode. Separable
rectangular operations, and those made of two dense filters, take a single sweep
over the array when the output dtype matches the input dtype. Rank filters run
selection networks planned for their window; for long windows along one axis they
keep the samples of a line sorted instead.

In ``fast`` / ``refined`` modes the GPU takes the calls it wins: separable
operations on large float64 arrays, fused into a single Metal command buffer,
2-D 3x3, 5x5 and 7x7 medians of large float arrays (tiled register-only
sorting/Forgetful-Selection networks), and large float arrays with a structuring
element. It has kernels for the other footprints and ranks too, which run when it
is chosen with ``set_device("gpu")``.
"""
from __future__ import annotations

import numbers
import warnings

import numpy as np

from .. import _native
from .._config import get_device, get_precision
from .._dispatch import NotAccelerated, Route, accelerated, last_route, record
from . import _native_ndimage as _nd
from ._filters import (
    _BREAK_EVEN_ELEMENTS,
    _MINMAX_NS,
    _WINDOW_OVERHEAD_US,
    _axis,
    _axes,
    _cval,
    _decline,
    _index,
    _input,
    _largest,
    _mode,
    _output,
    _run,
    _sequence,
)

__all__ = [
    "black_tophat",
    "grey_closing",
    "grey_dilation",
    "grey_erosion",
    "grey_opening",
    "maximum_filter",
    "maximum_filter1d",
    "median_filter",
    "minimum_filter",
    "minimum_filter1d",
    "morphological_gradient",
    "morphological_laplace",
    "percentile_filter",
    "rank_filter",
    "white_tophat",
]


def _extrema_cost(footprint, structure=None, passes=1) -> dict:
    """SciPy's cost of `passes` erosions or dilations, for ``_input``."""
    window = footprint if structure is None else structure
    if window is None:
        return {"axis_ns": passes * _MINMAX_NS}
    if type(window) is not np.ndarray:
        return {}
    taps = np.count_nonzero(footprint) if type(footprint) is np.ndarray else window.size
    if structure is None and taps == window.size:
        return {"axis_ns": passes * _MINMAX_NS}     # a full box is separable
    return {"window_ns": passes * 1.7 * taps, "overhead_us": _WINDOW_OVERHEAD_US, "shortest_line": 4096}


def _rank_cost(size, footprint, ndim: int) -> dict:
    if type(footprint) is np.ndarray:
        taps = np.count_nonzero(footprint)
    else:
        taps = _largest(size) ** ndim if footprint is None else 0
    return {"window_ns": 10.0 * taps, "overhead_us": _WINDOW_OVERHEAD_US, "shortest_line": 4096}


# The longest window of the CPU engine that keeps a line's samples sorted (rank_sliding.cpp).
_LONGEST_SLIDING_RANK = 1 << 16


def _arrays(input, output, shortest_line=96 * 96, **cost):
    """The checked input, the output array or None for a new one, and the output dtype."""
    array = _input(input, shortest_line=shortest_line, **cost)
    target, out_dtype = _output(output, array)
    if out_dtype != array.dtype:  # not for the engines that work in the array's own type
        _native.decline_small(array.size, _BREAK_EVEN_ELEMENTS)
    return array, target, out_dtype


def _minmax_pass(ndim: int, kind: int, size, axis, mode, cval, origin) -> tuple:
    axis = _axis(axis, ndim)
    size = _index(size, "size")
    origin = _index(origin, "origin")
    if size < 1:
        _decline("incorrect filter size")
    if size // 2 + origin < 0 or size // 2 + origin >= size:
        _decline("invalid origin")
    if size > _nd.SM_NDIMAGE_MAX_WINDOW:
        _decline("a longer window than the native filter takes")
    return (kind, axis, _mode(mode), origin, size, None, _cval(cval))


def _expand_footprint(ndim_image: int, axes: tuple, footprint: np.ndarray) -> np.ndarray:
    num_axes = len(axes)
    if num_axes < ndim_image:
        if footprint.ndim != num_axes:
            _decline("footprint.ndim must match len(axes)")
        missing = tuple(ax for ax in range(ndim_image) if ax not in axes)
        footprint = np.expand_dims(footprint, missing)
    return footprint


def _expand_origin(ndim_image: int, axes: tuple, origin) -> list[int]:
    num_axes = len(axes)
    origins = [_index(o, "origin") for o in _sequence(origin, num_axes)]
    if num_axes < ndim_image:
        out = [0] * ndim_image
        for o, ax in zip(origins, axes):
            out[ax] = o
        return out
    return origins


def _check_dense_padding(dtype, mode, cval):
    # Dense kernels cast padding before comparing it. Out-of-range conversions
    # are undefined in C and SciPy's compiled kernels can disagree with each other.
    if mode == _nd.CONSTANT and dtype.kind in "iub":
        limits = np.iinfo(np.uint8 if dtype.kind == "b" else dtype)
        if not limits.min - 1 < cval < limits.max + 1:
            _decline("constant cval outside the integer input type")


def _prepare_minmax_spec(array, size, footprint, structure, mode, cval, origin, axes, *,
                         is_max: bool, is_dilation: bool = False):
    """Validate and classify a min/max or erosion/dilation call.

    Returns ``(separable, spec, warn_size_ignored)`` where:
    - if ``separable`` is True: ``spec`` is a list of 1-D passes;
    - if ``separable`` is False: ``spec`` is ``(fshape, origins, footprint_u8, ss_f64_or_None, mode_code, cval_f)``.
    """
    ndim = array.ndim
    warn_ignored = (size is not None) and (footprint is not None)
    axes_t = _axes(axes, ndim, allow_negative_scalar=False)
    num_axes = len(axes_t)

    fp_arr = None
    st_arr = None
    if structure is not None:
        try:
            st_raw = np.asarray(structure)
            if st_raw.dtype.kind == "c":
                _decline("complex structure")
            st_arr = np.asarray(st_raw, dtype=np.float64)
        except NotAccelerated:
            raise
        except Exception:
            _decline("structure is not convertible to float64")
        if is_dilation:
            st_arr = st_arr[(slice(None, None, -1),) * st_arr.ndim]
    if footprint is not None:
        try:
            fp_arr = np.asarray(footprint, dtype=bool)
        except Exception:
            _decline("footprint is not convertible to bool")
        if is_dilation:
            fp_arr = fp_arr[(slice(None, None, -1),) * fp_arr.ndim]

    if is_dilation:
        orig_seq = [_index(o, "origin") for o in _sequence(origin, num_axes)]
        flipped = []
        for ii in range(num_axes):
            if fp_arr is not None:
                if ii >= fp_arr.ndim:
                    _decline("footprint rank mismatch")
                sz = fp_arr.shape[ii]
            elif st_arr is not None:
                if ii >= st_arr.ndim:
                    _decline("structure rank mismatch")
                sz = st_arr.shape[ii]
            else:
                sizes_tmp = _sequence(size, num_axes)
                sz = _index(sizes_tmp[ii], "size")
            o = -orig_seq[ii]
            if not (sz & 1):
                o -= 1
            flipped.append(o)
        origin = flipped

    if st_arr is None:
        if fp_arr is None:
            if size is None:
                _decline("no footprint or size provided")
            separable = True
        else:
            if fp_arr.size == 0 or not fp_arr.any():
                _decline("all-zero or empty footprint")
            if fp_arr.all():
                size = fp_arr.shape
                fp_arr = None
                separable = True
            else:
                separable = False
    else:
        separable = False
        if fp_arr is None:
            fp_arr = np.ones(st_arr.shape, dtype=bool)
        if fp_arr.size == 0 or not fp_arr.any():
            _decline("all-zero or empty footprint")

    cval_f = _cval(cval)

    if separable:
        sizes = _sequence(size, num_axes)
        origins = _sequence(origin, num_axes)
        modes = _sequence(mode, num_axes)
        kind = _nd.MAXIMUM if is_max else _nd.MINIMUM
        active = []
        for i in range(num_axes):
            try:
                sz = int(sizes[i])
            except Exception:
                _decline("size is not a real number")
            if sizes[i] != sz and not isinstance(sizes[i], (int, np.integer, float, np.floating)):
                _decline("size is not a real number")
            if sizes[i] < 1:
                _decline("non-positive filter size goes to SciPy")
            if sizes[i] > 1:
                active.append((i, sz))
        passes = [_minmax_pass(ndim, kind, sz, axes_t[i], modes[i], cval_f, origins[i]) for i, sz in active]
        return True, passes, warn_ignored

    # Non-separable dense footprint or non-flat structure.
    mode_code = _mode(mode)
    _check_dense_padding(array.dtype, mode_code, cval_f)
    orig_fp_shape = fp_arr.shape
    fp_exp = _expand_footprint(ndim, axes_t, fp_arr)
    fshape = [s for s in fp_exp.shape if s > 0]
    if len(fshape) != ndim:
        _decline("footprint.ndim must match len(axes)")
    origins_exp = _expand_origin(ndim, axes_t, origin)
    for o, lenf in zip(origins_exp, fshape):
        if lenf // 2 + o < 0 or lenf // 2 + o >= lenf:
            _decline("invalid origin")
        if lenf > _nd.SM_NDIMAGE_MAX_WINDOW:
            _decline("footprint exceeds maximum window")
    ss = None
    if st_arr is not None:
        if st_arr.ndim != num_axes or st_arr.shape != orig_fp_shape:
            _decline("structure shape does not match footprint")
        ss = st_arr if is_max else -st_arr
    return False, (tuple(fshape), origins_exp, fp_exp, ss, mode_code, cval_f), warn_ignored


def _strict_rect_gpu_eligible(array: np.ndarray, out_dtype) -> bool:
    min_ndim = 2 if array.dtype == np.float64 else 1
    return (
        array.size >= (8 << 20)
        and min_ndim <= array.ndim <= 3
        and out_dtype == array.dtype
        and array.dtype in (np.float32, np.float64)
        and get_precision() == "strict"
        and get_device() == "auto"
        and _native.has_metal()
    )


def _passes_to_rect_spec(ndim: int, passes: list):
    """Convert a uniform-mode separable min/max pass list to a dense-rect spec, or None."""
    if not passes:
        return None
    kind0, _, mode0, _, _, _, cval0 = passes[0]
    if np.isnan(cval0):
        return None
    fshape = [1] * ndim
    origins = [0] * ndim
    seen = set()
    for kind, axis, mode_code, origin, size, _, cval_f in passes:
        if kind != kind0 or mode_code != mode0 or cval_f != cval0 or axis in seen:
            return None
        seen.add(axis)
        fshape[axis] = size
        origins[axis] = origin
    return (kind0 == _nd.MAXIMUM, tuple(fshape), origins, None, None, mode0, cval0)


def _run_minmax_spec(function: str, array: np.ndarray, separable: bool, spec, is_max: bool,
                     target, out_dtype, warn_ignored: bool) -> np.ndarray:
    if warn_ignored:
        warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
    if separable:
        if _strict_rect_gpu_eligible(array, out_dtype):
            rect = _passes_to_rect_spec(array.ndim, spec)
            # Single-stage small rectangular windows (<= 24) run faster on 16-core NEON van Herk CPU;
            # large windows (>= 25, e.g. 101x101) win big on the 64-core Metal GPU.
            if rect is not None and max(rect[1]) >= 25:
                try:
                    result = _nd.minmax_filter(function, array, *rect, out_dtype=out_dtype)
                except NotAccelerated:
                    pass
                else:
                    if target is None:
                        return result
                    target[...] = result
                    return target
        return _run(function, array, spec, target, out_dtype)
    fshape, origins, fp_exp, ss, mode_code, cval_f = spec
    result = _nd.minmax_filter(function, array, is_max, fshape, origins, fp_exp, ss,
                               mode_code, cval_f, out_dtype=out_dtype)
    if target is None:
        return result
    target[...] = result
    return target


def _dense_composite(function: str, array: np.ndarray, op: int, dilation, erosion, dilate_first: bool, target,
                     out_dtype):
    """Morphology of two dense footprints in one native call, or None if it takes separate ones.

    ``dilation`` and ``erosion`` are the ``(separable, spec)`` of the two filters.
    """
    if dilation[0] or erosion[0] or out_dtype != array.dtype or not _nd.has_dense_composite():
        return None
    first, second = (True, *dilation[1]), (False, *erosion[1])
    if not dilate_first:
        first, second = second, first
    result = _nd.dense_composite_filter(function, array, op, first, second)
    if target is None:
        return result
    target[...] = result
    return target


@accelerated("ndimage.minimum_filter1d")
def minimum_filter1d(input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    array, target, out_dtype = _arrays(input, output, window_ns=_MINMAX_NS)
    passes = [_minmax_pass(array.ndim, _nd.MINIMUM, size, axis, mode, cval, origin)]
    return _run_minmax_spec("ndimage.minimum_filter1d", array, True, passes, False, target, out_dtype, False)


@accelerated("ndimage.maximum_filter1d")
def maximum_filter1d(input, size, axis=-1, output=None, mode="reflect", cval=0.0, origin=0):
    array, target, out_dtype = _arrays(input, output, window_ns=_MINMAX_NS)
    passes = [_minmax_pass(array.ndim, _nd.MAXIMUM, size, axis, mode, cval, origin)]
    return _run_minmax_spec("ndimage.maximum_filter1d", array, True, passes, True, target, out_dtype, False)


@accelerated("ndimage.minimum_filter")
def minimum_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint))
    separable, spec, warn_ignored = _prepare_minmax_spec(
        array, size, footprint, None, mode, cval, origin, axes, is_max=False)
    return _run_minmax_spec("ndimage.minimum_filter", array, separable, spec, False, target, out_dtype, warn_ignored)


@accelerated("ndimage.maximum_filter")
def maximum_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint))
    separable, spec, warn_ignored = _prepare_minmax_spec(
        array, size, footprint, None, mode, cval, origin, axes, is_max=True)
    return _run_minmax_spec("ndimage.maximum_filter", array, separable, spec, True, target, out_dtype, warn_ignored)


def _route_rank_1d(array, out_dtype, width: int, rank: int, mode: int, cval: float) -> bool:
    """Check 1-D routing and return True when the output is an exact input copy."""
    # SciPy's sliding 1-D algorithm promotes narrow integers and padding to
    # int64 before ordering. In particular, a negative pad on uint8 sorts first.
    if array.dtype.kind in "iub":
        if not (-(1 << 63) <= cval < (1 << 63)):
            _decline("1-D integer rank cval out of int64 range")
        if array.dtype.kind == "b":
            lo, hi = 0, 1
        else:
            limits = np.iinfo(array.dtype)
            lo, hi = limits.min, limits.max
        if mode == _nd.CONSTANT and not (lo <= int(cval) <= hi):
            _decline("1-D rank padding needs SciPy's promoted integer ordering")
        if array.dtype == np.int64:
            if ((mode == _nd.CONSTANT and abs(cval) >= 1 << 53) or
                    array.min() < -(1 << 53) or array.max() > (1 << 53)):
                _decline("1-D int64 rank values exceed exact double precision")

    if _constant_rank_1d(array, out_dtype, width, mode, cval):
        return True
    if array.dtype != out_dtype:
        return False    # SciPy 1.18.1 stores results of the input's type in an output of any other
    # Even a three-sample window can tie a negative zero in the padding
    # with a positive zero in the input. Compare after conversion to the line's dtype.
    if mode == _nd.CONSTANT and array.dtype.kind == "f":
        with np.errstate(over="ignore", under="ignore"):
            pad = array.dtype.type(cval)
        if np.isnan(pad) or (pad == 0 and np.signbit(pad)):
            _decline("1-D rank NaN or signed-zero padding goes to SciPy")
    if width <= 15:
        return False
    if width <= _LONGEST_SLIDING_RANK:
        # The native CPU engine, for windows of any length. SciPy's own 1-D
        # algorithm orders NaNs and zeros of both signs in ways only it reproduces.
        if array.dtype.kind == "f":
            bits = array.view(f"i{array.itemsize}")
            negative_zero = np.iinfo(bits.dtype).min
            if np.isnan(array.min()) or (bits == negative_zero).any():
                _decline("1-D rank NaN or signed-zero ordering goes to SciPy")
        elif array.dtype.kind == "b" and array.view(np.uint8).max() > 1:
            _decline("1-D rank of booleans stored as other bytes than 0 and 1 goes to SciPy")
        return False
    if get_device() != "auto":
        return False

    # The general CPU kernel selects each window independently. On an M1 Ultra
    # it wins for short windows; SciPy's sliding filter wins beyond ~15 taps.
    reason = "SciPy's sliding 1-D rank filter is faster for this window"
    if get_precision() == "strict" or not _native.has_metal():
        _decline(reason)

    # The Metal dispatch cost amortizes at 32K samples. Its selection kernel
    # can win for 125-tap medians, or wider windows within one rank of an end.
    # Even those near-end ranks still read every tap for every output sample.
    _native.decline_small(array.size, 1 << 15)
    typical_limit = 63 if array.size < (1 << 16) or array.dtype == np.bool_ else 125
    if width <= typical_limit:
        return False
    distance_from_end = min(rank, width - 1 - rank)
    if distance_from_end == 1 and width <= min(511, array.size // 256) and array.dtype != np.bool_:
        return False
    _decline(reason)


def _constant_rank_1d(array, out_dtype, width, mode, cval):
    if get_device() != "auto" or array.dtype != out_dtype:
        return False
    # Compare representations so signed zeros remain distinct. Three samples
    # avoid an extra full scan of an ordinary nonconstant signal.
    bits = array.view(f"u{array.itemsize}")
    first = bits[0]
    if first != bits[-1] or first != bits[array.size // 2]:
        return False
    if (array.dtype.kind == "b" and first > 1) or np.isnan(array[0]):
        return False
    if not (bits == first).all():
        return False
    if mode != _nd.CONSTANT:
        return True
    # SciPy orders floating padding in the input dtype, and integer padding in
    # int64. Comparing bits on the floating path preserves the sign of zero.
    if array.dtype.kind == "f":
        with np.errstate(over="ignore", under="ignore"):
            pad = array.dtype.type(cval)
        if np.isfinite(cval) and not np.isfinite(pad):
            _decline("constant padding overflows the input dtype")
        if pad.view(bits.dtype) == first:
            return True
        if pad == 0 and array[0] == 0:
            _decline("constant rank input and padding have distinct zero signs")
    elif int(cval) == int(array[0]):
        return True
    if width > 15:
        _decline("SciPy's sliding 1-D filter is faster for constant input with differing padding")
    return False


def _rank_common(function: str, input, rank_arg, size, footprint, output, mode, cval, origin, operation: str, axes):
    warn_ignored = (size is not None) and (footprint is not None)
    # SciPy's own 1-D filter must not get an output of another type: it writes past the end of a narrower one.
    converting = output is not None and np.ndim(input) == 1
    array = _input(input, shortest_line=0) if converting else _input(input, **_rank_cost(size, footprint, np.ndim(input)))
    target, out_dtype = _output(output, array)
    if converting and out_dtype == array.dtype:
        array = _input(input, **_rank_cost(size, footprint, np.ndim(input)))
    axes_t = _axes(axes, array.ndim, allow_negative_scalar=False)
    num_axes = len(axes_t)

    if footprint is None:
        if size is None:
            _decline("no footprint or filter size provided")
        sizes = [_index(s, "size") for s in _sequence(size, num_axes)]
        if any(s < 1 for s in sizes):
            _decline("non-positive filter size")
        all_true = True
        fp_arr = None
        # SciPy builds a footprint in the supplied order and inserts singleton
        # dimensions for missing axes. It never transposes a rank footprint.
        if num_axes == array.ndim:
            fshape = tuple(sizes)
        else:
            lengths = iter(sizes)
            fshape = tuple(next(lengths) if ax in axes_t else 1 for ax in range(array.ndim))
        filter_size = 1
        for s in fshape:
            filter_size *= s
    else:
        try:
            fp_raw = np.asarray(footprint, dtype=bool)
        except Exception:
            _decline("footprint is not convertible to bool")
        fp_exp = _expand_footprint(array.ndim, axes_t, fp_raw)
        fshape = tuple(s for s in fp_exp.shape if s > 0)
        if len(fshape) != array.ndim:
            _decline("footprint.ndim must match len(axes)")
        filter_size = int(np.count_nonzero(fp_exp))
        if filter_size == 0:
            _decline("all-zero footprint")
        all_true = bool(fp_exp.all())
        fp_arr = None if all_true else fp_exp

    origins = _expand_origin(array.ndim, axes_t, origin)
    for o, lenf in zip(origins, fshape):
        if lenf // 2 + o < 0 or lenf // 2 + o >= lenf:
            _decline("invalid origin")
        if lenf > _nd.SM_NDIMAGE_MAX_WINDOW:
            _decline("footprint exceeds maximum window")

    if operation == "median":
        rank = filter_size // 2
    elif operation == "percentile":
        if not isinstance(rank_arg, numbers.Real):
            _decline("percentile is not a real number")
        # Keep NumPy's scalar arithmetic. For example, a float32 percentile
        # of 100/3 in a 3x3 window gives rank 3, but widening first gives 2.
        percentile = rank_arg if isinstance(rank_arg, np.floating) else float(rank_arg)
        if percentile < 0.0:
            percentile += 100.0
        if percentile < 0.0 or percentile > 100.0 or np.isnan(percentile):
            _decline("invalid percentile")
        if percentile == 100.0:
            rank = filter_size - 1
        else:
            rank = int(float(filter_size) * percentile / 100.0)
    else:
        rank = _index(rank_arg, "rank")

    if rank < 0:
        rank += filter_size
    if rank < 0 or rank >= filter_size:
        _decline("rank not within filter footprint size")

    # Extreme ranks reduce directly to minimum_filter / maximum_filter (which
    # also allows a sequence of modes when the footprint is separable).
    if rank == 0 or rank == filter_size - 1:
        is_max = rank != 0
        # Like SciPy, pass the expanded footprint, origins and modes in array order.
        if not isinstance(mode, str):
            expanded = ["constant"] * array.ndim
            for ax, item in zip(axes_t, _sequence(mode, num_axes)):
                expanded[ax] = item
            mode = expanded
        separable, spec, _ = _prepare_minmax_spec(
            array, fshape if all_true else None, fp_arr, None, mode, cval, origins, None, is_max=is_max)
        return _run_minmax_spec(function, array, separable, spec, is_max, target, out_dtype, warn_ignored)

    # Non-extreme rank: SciPy rejects sequences of modes.
    mode_code = _mode(mode)
    cval_f = _cval(cval)
    _check_dense_padding(array.dtype, mode_code, cval_f)

    # Match SciPy 1.18.1 1-D _rank_filter_1d corner cases cleanly by declining
    # where SciPy's C++ 1-D path diverges from NI_RankFilter (non-all-true
    # 1-D footprints and uint64 cast to int64).
    copy_constant = False
    if array.ndim == 1:
        f_total = fshape[0]
        lim2 = array.size - ((f_total - 1) // 2 - origins[0])
        if lim2 >= 0 or array.size == 1:
            if not all_true:
                _decline("1-D non-rectangular rank footprint goes to SciPy")
            if array.dtype == np.uint64:
                _decline("1-D uint64 rank filter goes to SciPy")
            copy_constant = _route_rank_1d(array, out_dtype, f_total, rank, mode_code, cval_f)

    if warn_ignored:
        warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
    if copy_constant:
        result = array.copy() if target is None else array
        record(Route(function, "cpu", array.dtype.name, get_precision(), "constant 1-D rank input: copied"))
    else:
        result = _nd.rank_filter(function, array, rank, fshape, origins, fp_arr, mode_code, cval_f, out_dtype=out_dtype)
    if target is None:
        return result
    target[...] = result
    return target


@accelerated("ndimage.rank_filter")
def rank_filter(input, rank, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _rank_common("ndimage.rank_filter", input, rank, size, footprint, output, mode, cval, origin, "rank", axes)


@accelerated("ndimage.median_filter")
def median_filter(input, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0, *, axes=None):
    return _rank_common("ndimage.median_filter", input, 0, size, footprint, output, mode, cval, origin, "median", axes)


@accelerated("ndimage.percentile_filter")
def percentile_filter(input, percentile, size=None, footprint=None, output=None, mode="reflect", cval=0.0, origin=0,
                      *, axes=None):
    return _rank_common("ndimage.percentile_filter", input, percentile, size, footprint, output, mode, cval, origin,
                        "percentile", axes)


def _check_grey_args(size, footprint, structure):
    if size is None and footprint is None and structure is None:
        _decline("size, footprint, or structure must be specified")


def _retag_route(function: str):
    r = last_route()
    if r is not None:
        record(Route(function, r.engine, r.compute_dtype, r.policy, r.reason))


@accelerated("ndimage.grey_erosion")
def grey_erosion(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0,
                 *, axes=None):
    _check_grey_args(size, footprint, structure)
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint, structure))
    separable, spec, warn_ignored = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=False, is_dilation=False)
    return _run_minmax_spec("ndimage.grey_erosion", array, separable, spec, False, target, out_dtype, warn_ignored)


@accelerated("ndimage.grey_dilation")
def grey_dilation(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0,
                  *, axes=None):
    _check_grey_args(size, footprint, structure)
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint, structure))
    separable, spec, warn_ignored = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=True, is_dilation=True)
    return _run_minmax_spec("ndimage.grey_dilation", array, separable, spec, True, target, out_dtype, warn_ignored)


def _grey_open_or_close(function: str, input, size, footprint, structure, output, mode, cval, origin, axes,
                        *, opening: bool):
    _check_grey_args(size, footprint, structure)
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint, structure, passes=2))
    sep_er, spec_er, warn_er = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=False, is_dilation=False)
    sep_di, spec_di, _ = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=True, is_dilation=True)

    # Fuse separable opening/closing into a single command buffer when out_dtype == array.dtype.
    if sep_er and sep_di and out_dtype == array.dtype:
        fused = (spec_er + spec_di) if opening else (spec_di + spec_er)
        if len(fused) <= _nd.SM_NDIMAGE_MAX_PASSES:
            if warn_er:
                warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
            if _strict_rect_gpu_eligible(array, out_dtype) and _nd.has_dense_composite():
                r_er = _passes_to_rect_spec(array.ndim, spec_er)
                r_di = _passes_to_rect_spec(array.ndim, spec_di)
                if r_er is not None and r_di is not None:
                    first, second = (r_er, r_di) if opening else (r_di, r_er)
                    try:
                        result = _nd.dense_composite_filter(function, array, _nd.DENSE_CHAIN, first, second)
                    except NotAccelerated:
                        pass
                    else:
                        if target is None:
                            return result
                        target[...] = result
                        return target
            return _run(function, array, fused, target, out_dtype)

    if warn_er:
        warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
    result = _dense_composite(function, array, _nd.DENSE_CHAIN, (sep_di, spec_di), (sep_er, spec_er), not opening,
                              target, out_dtype)
    if result is not None:
        return result
    if opening:
        tmp = _run_minmax_spec(function, array, sep_er, spec_er, False, None, array.dtype, False)
        return _run_minmax_spec(function, tmp, sep_di, spec_di, True, target, out_dtype, False)
    tmp = _run_minmax_spec(function, array, sep_di, spec_di, True, None, array.dtype, False)
    return _run_minmax_spec(function, tmp, sep_er, spec_er, False, target, out_dtype, False)


@accelerated("ndimage.grey_opening")
def grey_opening(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0,
                 *, axes=None):
    return _grey_open_or_close("ndimage.grey_opening", input, size, footprint, structure, output, mode, cval, origin,
                               axes, opening=True)


@accelerated("ndimage.grey_closing")
def grey_closing(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0,
                 *, axes=None):
    return _grey_open_or_close("ndimage.grey_closing", input, size, footprint, structure, output, mode, cval, origin,
                               axes, opening=False)


@accelerated("ndimage.morphological_gradient")
def morphological_gradient(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0,
                           origin=0, *, axes=None):
    _check_grey_args(size, footprint, structure)
    if output is not None and not isinstance(output, np.ndarray):
        _decline("non-array output goes to SciPy")
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint, structure, passes=2))
    if array.dtype == np.bool_ or out_dtype == np.bool_:
        _decline("boolean morphological_gradient goes to SciPy")
    if target is not None and np.may_share_memory(target, array):
        _decline("in-place morphological_gradient goes to SciPy")
    sep_di, spec_di, warn_di = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=True, is_dilation=True)
    sep_er, spec_er, _ = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=False, is_dilation=False)

    if sep_di and sep_er and out_dtype == array.dtype:
        if warn_di:
            warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=2)
        if _strict_rect_gpu_eligible(array, out_dtype) and _nd.has_dense_composite():
            r_di = _passes_to_rect_spec(array.ndim, spec_di)
            r_er = _passes_to_rect_spec(array.ndim, spec_er)
            if r_di is not None and r_er is not None:
                try:
                    result = _nd.dense_composite_filter(
                        "ndimage.morphological_gradient", array, _nd.DENSE_GRADIENT, r_di, r_er)
                except NotAccelerated:
                    pass
                else:
                    if target is None:
                        return result
                    target[...] = result
                    return target
        result = _nd.composite_filter(
            "ndimage.morphological_gradient", array, [spec_di, spec_er], _nd.COMBINE_SUB, out_dtype=out_dtype)
        if target is None:
            return result
        target[...] = result
        return target

    if warn_di:
        warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=2)
    result = _dense_composite("ndimage.morphological_gradient", array, _nd.DENSE_GRADIENT, (sep_di, spec_di),
                              (sep_er, spec_er), True, target, out_dtype)
    if result is not None:
        return result
    dil = _run_minmax_spec("ndimage.morphological_gradient", array, sep_di, spec_di, True, None, array.dtype, False)
    ero = _run_minmax_spec("ndimage.morphological_gradient", array, sep_er, spec_er, False, None, out_dtype, False)
    if target is not None:
        np.subtract(dil, ero, out=target)
        return target
    return dil - ero


@accelerated("ndimage.morphological_laplace")
def morphological_laplace(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0,
                          origin=0, *, axes=None):
    _check_grey_args(size, footprint, structure)
    if output is not None and not isinstance(output, np.ndarray):
        _decline("non-array output goes to SciPy")
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint, structure, passes=2))
    if array.dtype == np.bool_ or out_dtype == np.bool_:
        _decline("boolean morphological_laplace goes to SciPy")
    if target is not None and np.may_share_memory(target, array):
        _decline("in-place morphological_laplace goes to SciPy")
    sep_di, spec_di, warn_di = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=True, is_dilation=True)
    sep_er, spec_er, _ = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=False, is_dilation=False)

    if sep_di and sep_er and out_dtype == array.dtype:
        if warn_di:
            warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=2)
        if _strict_rect_gpu_eligible(array, out_dtype) and _nd.has_dense_composite():
            r_di = _passes_to_rect_spec(array.ndim, spec_di)
            r_er = _passes_to_rect_spec(array.ndim, spec_er)
            if r_di is not None and r_er is not None:
                try:
                    result = _nd.dense_composite_filter(
                        "ndimage.morphological_laplace", array, _nd.DENSE_LAPLACE, r_di, r_er)
                except NotAccelerated:
                    pass
                else:
                    if target is None:
                        return result
                    target[...] = result
                    return target
        result = _nd.composite_filter(
            "ndimage.morphological_laplace", array, [spec_di, spec_er], _nd.COMBINE_MORPH_LAPLACE, out_dtype=out_dtype)
        if target is None:
            return result
        target[...] = result
        return target

    if warn_di:
        warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=2)
    result = _dense_composite("ndimage.morphological_laplace", array, _nd.DENSE_LAPLACE, (sep_di, spec_di),
                              (sep_er, spec_er), True, target, out_dtype)
    if result is not None:
        return result
    dil = _run_minmax_spec("ndimage.morphological_laplace", array, sep_di, spec_di, True, None, array.dtype, False)
    ero = _run_minmax_spec("ndimage.morphological_laplace", array, sep_er, spec_er, False, None, out_dtype, False)
    out_arr = target if target is not None else ero
    np.add(dil, ero, out=out_arr)
    np.subtract(out_arr, array, out=out_arr)
    np.subtract(out_arr, array, out=out_arr)
    return out_arr


def _tophat(function: str, input, size, footprint, structure, output, mode, cval, origin, axes, *, white: bool):
    _check_grey_args(size, footprint, structure)
    array, target, out_dtype = _arrays(input, output, **_extrema_cost(footprint, structure, passes=2))
    if target is not None and np.may_share_memory(target, array):
        _decline(f"in-place {function} goes to SciPy")
    sep_er, spec_er, warn_er = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=False, is_dilation=False)
    sep_di, spec_di, _ = _prepare_minmax_spec(
        array, size, footprint, structure, mode, cval, origin, axes, is_max=True, is_dilation=True)

    if sep_er and sep_di and out_dtype == array.dtype:
        chain = (spec_er + spec_di) if white else (spec_di + spec_er)
        if len(chain) <= _nd.SM_NDIMAGE_MAX_PASSES:
            if warn_er:
                warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
            if _strict_rect_gpu_eligible(array, out_dtype) and _nd.has_dense_composite():
                r_er = _passes_to_rect_spec(array.ndim, spec_er)
                r_di = _passes_to_rect_spec(array.ndim, spec_di)
                if r_er is not None and r_di is not None:
                    first, second = (r_er, r_di) if white else (r_di, r_er)
                    op = _nd.DENSE_WHITE_TOPHAT if white else _nd.DENSE_BLACK_TOPHAT
                    try:
                        result = _nd.dense_composite_filter(function, array, op, first, second)
                    except NotAccelerated:
                        pass
                    else:
                        if target is None:
                            return result
                        target[...] = result
                        return target
            chains = [[], chain] if white else [chain, []]
            combine_op = _nd.COMBINE_XOR if array.dtype == np.bool_ else _nd.COMBINE_SUB
            result = _nd.composite_filter(function, array, chains, combine_op, out_dtype=out_dtype)
            if target is None:
                return result
            target[...] = result
            return target

    if warn_er:
        warnings.warn("ignoring size because footprint is set", UserWarning, stacklevel=3)
    result = _dense_composite(function, array, _nd.DENSE_WHITE_TOPHAT if white else _nd.DENSE_BLACK_TOPHAT,
                              (sep_di, spec_di), (sep_er, spec_er), not white, target, out_dtype)
    if result is not None:
        return result
    if white:
        tmp = _run_minmax_spec(function, array, sep_er, spec_er, False, None, array.dtype, False)
        opened = _run_minmax_spec(function, tmp, sep_di, spec_di, True, target, out_dtype, False)
        if array.dtype == np.bool_ and opened.dtype == np.bool_:
            np.bitwise_xor(array, opened, out=opened)
        else:
            np.subtract(array, opened, out=opened)
        return opened
    tmp = _run_minmax_spec(function, array, sep_di, spec_di, True, None, array.dtype, False)
    closed = _run_minmax_spec(function, tmp, sep_er, spec_er, False, target, out_dtype, False)
    if array.dtype == np.bool_ and closed.dtype == np.bool_:
        np.bitwise_xor(closed, array, out=closed)
    else:
        np.subtract(closed, array, out=closed)
    return closed


@accelerated("ndimage.white_tophat")
def white_tophat(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0,
                 *, axes=None):
    return _tophat("ndimage.white_tophat", input, size, footprint, structure, output, mode, cval, origin, axes,
                   white=True)


@accelerated("ndimage.black_tophat")
def black_tophat(input, size=None, footprint=None, structure=None, output=None, mode="reflect", cval=0.0, origin=0,
                 *, axes=None):
    return _tophat("ndimage.black_tophat", input, size, footprint, structure, output, mode, cval, origin, axes,
                   white=False)
