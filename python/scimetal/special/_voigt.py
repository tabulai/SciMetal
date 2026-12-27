"""Metal Voigt profiles and reference handling for the remaining ufunc API."""
from __future__ import annotations

import ctypes
import functools
import math

import numpy as np
from scipy import special

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated

_reference = special.voigt_profile
_float32 = np.dtype("float32")
_default_numpy_errors = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}


@functools.cache
def _entry():
    entry = getattr(_native.library(), "sm_special_voigt_profile", None)
    if entry is None:
        raise NotAccelerated("this native library has no Voigt kernel")
    entry.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_native.Array), ctypes.POINTER(_native.Array),
        ctypes.POINTER(_native.Array), ctypes.POINTER(_native.RouteOptions),
        ctypes.POINTER(_native.ArrayResult), ctypes.POINTER(_native.RouteInfo),
    ]
    return entry


@accelerated("special.voigt_profile")
def voigt_profile(*args, **kwargs):
    if len(args) != 3 or kwargs:
        raise NotAccelerated("SciPy handles ufunc options, output arrays and argument validation")
    if _config.get_precision() == "strict" or _config.get_device() == "cpu":
        raise NotAccelerated("strict or CPU Voigt evaluation uses SciPy")
    # Leave custom array protocols, dtype resolution and ufunc output order
    # intact. NumPy 2 resolves Python float and int scalars weakly when at
    # least one of the other operands specifies a float32 loop.
    shapes = []
    typed_float = False
    for value in args:
        if type(value) is np.ndarray or type(value) is np.float32:
            if value.dtype != _float32:
                raise NotAccelerated("the Metal Voigt kernel needs the float32 ufunc loop")
            if (value.ndim > _native.SM_MAX_NDIM or
                    (not value.flags.c_contiguous and sum(n > 1 for n in value.shape) > 1)):
                raise NotAccelerated("SciPy handles this Voigt input rank or memory order")
            shapes.append(value.shape)
            typed_float = True
        elif type(value) in (float, int) and abs(value) <= 1e8:
            shapes.append(())
        else:
            raise NotAccelerated("SciPy handles this Voigt input type or scalar range")
    if not typed_float:
        raise NotAccelerated("default Voigt scalar evaluation uses double precision")
    try:
        shape = np.broadcast_shapes(*shapes)
    except ValueError:
        raise NotAccelerated("incompatible Voigt broadcast shapes") from None
    elements = math.prod(shape)
    if not 0 < elements <= (1 << 32) - 1:
        raise NotAccelerated("Voigt shape outside the Metal grid")
    # One pair of widths is cheap to prepare; otherwise the GPU round trip has to pay.
    fixed_widths = math.prod(shapes[1]) == 1 == math.prod(shapes[2])
    _native.decline_small(elements, 512 if fixed_widths else 16384)
    if np.geterr() != _default_numpy_errors or any(
        value != ("raise" if key == "memory" else "ignore") for key, value in special.geterr().items()
    ):
        raise NotAccelerated("SciPy handles the requested floating-point error mode")
    entry = _entry()
    # Keep the source buffers alive until the synchronous native call finishes.
    packed = [_native.as_native(np.atleast_1d(np.asarray(a, dtype=_float32))) for a in args]
    result = _native.ArrayResult()
    info = _native.new_route_info()
    options = _native.route_options()
    try:
        _native.check(entry(_native.context(), *(ctypes.byref(desc) for desc, _ in packed),
                            ctypes.byref(options), ctypes.byref(result), ctypes.byref(info)))
    except MemoryError:
        raise NotAccelerated("the Metal Voigt buffers exceed the memory budget") from None
    output = _native.to_numpy(result)
    _native.record_route("special.voigt_profile", info)
    return output if shape else output[0]


# Users can inspect nin, nout, types, etc. and call the original ufunc methods
# (including .at and .resolve_dtypes) through this callable.
for _name in dir(_reference):
    if not _name.startswith("_"):
        setattr(voigt_profile, _name, getattr(_reference, _name))
