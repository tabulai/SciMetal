"""Voigt profiles, natively or by SciPy's own kernel on every core, with the ufunc API of the reference."""
from __future__ import annotations

import ctypes
import functools
import math

import numpy as np
from scipy import special
from scipy.special import cython_special

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated

_reference = special.voigt_profile
_float32, _float64 = np.dtype("float32"), np.dtype("float64")
_default_numpy_errors = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}


@functools.cache
def _entry(name, middle):
    entry = getattr(_native.library(), name, None)
    if entry is None:
        raise NotAccelerated("this native library has no Voigt kernel")
    array = ctypes.POINTER(_native.Array)
    entry.argtypes = [ctypes.c_void_p, array, array, array, middle,
                      ctypes.POINTER(_native.ArrayResult), ctypes.POINTER(_native.RouteInfo)]
    return entry


def _call(entry, args, dtype, middle):
    # Keep the source buffers alive until the synchronous native call finishes.
    packed = [_native.as_native(np.atleast_1d(np.asarray(a, dtype=dtype))) for a in args]
    result, info = _native.ArrayResult(), _native.new_route_info()
    try:
        _native.check(entry(_native.context(), *(ctypes.byref(desc) for desc, _ in packed), middle,
                            ctypes.byref(result), ctypes.byref(info)))
    except MemoryError:
        raise NotAccelerated("the Voigt buffers exceed the memory budget") from None
    return _native.to_numpy(result), info


def _map_reference(kernel, args, dtype):
    return _call(_entry("sm_special_map_ternary", ctypes.c_void_p), args, dtype, kernel)


@functools.cache
def _reference_kernel():
    """The address of SciPy's compiled scalar function, or None unless it returns the bits of the ufunc.

    ``cython_special`` exports it for native callers, which need not hold the GIL.
    """
    capsule = getattr(cython_special, "__pyx_capi__", {}).get("voigt_profile")
    signature = b"double (double, double, double, int __pyx_skip_dispatch)"
    is_valid = ctypes.pythonapi.PyCapsule_IsValid
    is_valid.restype, is_valid.argtypes = ctypes.c_int, [ctypes.py_object, ctypes.c_char_p]
    if capsule is None or not is_valid(capsule, signature):
        return None
    pointer = ctypes.pythonapi.PyCapsule_GetPointer
    pointer.restype, pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    kernel = pointer(capsule, signature)
    # Another build could compile the two differently: compare them wherever the algorithm changes.
    rng = np.random.default_rng(1181)
    x = np.concatenate(([0.0, -0.0], rng.normal(size=1500) * 10.0 ** rng.uniform(-7, 7, 1500)))
    sigma, gamma = 10.0 ** rng.uniform(-4, 4, (2, x.size))
    sigma[::9] = 0
    gamma[::7] = 0
    for dtype in (np.float32, np.float64):
        sample = [a.astype(dtype) for a in (x, sigma, gamma)]
        if _map_reference(kernel, sample, dtype)[0].tobytes() != _reference(*sample).tobytes():
            return None
    return kernel


@accelerated("special.voigt_profile")
def voigt_profile(*args, **kwargs):
    if len(args) != 3 or kwargs:
        raise NotAccelerated("SciPy handles ufunc options, output arrays and argument validation")
    # No broadcast has more elements than this product: tiny calls leave before the closer look.
    _native.decline_small(math.prod([a.size for a in args if type(a) is np.ndarray]), 512)
    # Leave custom array protocols, dtype resolution and ufunc output order
    # intact. NumPy 2 resolves Python float and int scalars weakly when at
    # least one of the other operands specifies a loop.
    shapes, scalars, double = [], [], False
    for value in args:
        if type(value) in (np.ndarray, np.float32, np.float64):
            if value.dtype != _float32 and value.dtype != _float64:
                raise NotAccelerated("native Voigt profiles take native float32 or float64 inputs")
            if (value.ndim > _native.SM_MAX_NDIM or
                    (not value.flags.c_contiguous and sum(n > 1 for n in value.shape) > 1)):
                raise NotAccelerated("SciPy handles this Voigt input rank or memory order")
            shapes.append(value.shape)
            double = double or value.dtype == _float64
        elif type(value) in (float, int) and abs(value) <= 1e8:
            shapes.append(())
            scalars.append(value)
        else:
            raise NotAccelerated("SciPy handles this Voigt input type or scalar range")
    if len(scalars) == 3:
        raise NotAccelerated("default Voigt scalar evaluation uses SciPy")
    dtype = _float64 if double else _float32
    try:
        shape = np.broadcast_shapes(*shapes)
    except ValueError:
        raise NotAccelerated("incompatible Voigt broadcast shapes") from None
    elements = math.prod(shape)
    if not 0 < elements <= (1 << 32) - 1:
        raise NotAccelerated("Voigt shape outside the native grid")
    # From how many elements each engine beats SciPy. One pair of widths is
    # cheap to prepare. Otherwise the GPU round trip has to pay, and without a
    # forced device it has to beat SciPy's kernel on every core as well.
    device = _config.get_device()
    approximate = not double and device != "cpu" and _config.get_precision() != "strict"
    if device == "gpu" and not approximate:
        raise NotAccelerated("the Metal Voigt kernel needs float32 inputs in fast or refined precision")
    fixed_widths = math.prod(shapes[1]) == 1 == math.prod(shapes[2])
    approximate_from = 512 if fixed_widths else 16384 if device == "gpu" else 1 << 16
    exact_from = 32768 if 0 in scalars else 2048
    if device == "gpu":
        _native.decline_small(elements, approximate_from)
    else:
        _native.decline_small(elements, min(approximate_from, exact_from) if approximate else exact_from)
    if np.geterr() != _default_numpy_errors or any(
        value != ("raise" if key == "memory" else "ignore") for key, value in special.geterr().items()
    ):
        raise NotAccelerated("SciPy handles the requested floating-point error mode")
    output = None
    if approximate:
        try:
            _native.decline_small(elements, approximate_from)
            entry = _entry("sm_special_voigt_profile", ctypes.POINTER(_native.RouteOptions))
            output, info = _call(entry, args, dtype, ctypes.byref(_native.route_options()))
        except NotAccelerated:
            if device == "gpu":
                raise
    if output is None:
        _native.decline_small(elements, exact_from)
        kernel = _reference_kernel()
        if kernel is None:
            raise NotAccelerated("this SciPy exports no Voigt kernel equal to its ufunc")
        output, info = _map_reference(kernel, args, dtype)
    _native.record_route("special.voigt_profile", info)
    return output if shape else output[0]


# Users can inspect nin, nout, types, etc. and call the original ufunc methods
# (including .at and .resolve_dtypes) through this callable.
for _name in dir(_reference):
    if not _name.startswith("_"):
        setattr(voigt_profile, _name, getattr(_reference, _name))
