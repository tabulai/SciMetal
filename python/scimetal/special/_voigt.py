"""Voigt profiles, natively or by SciPy's own kernel on every core, with the ufunc API of the reference."""
from __future__ import annotations

import ctypes
import functools
import math
import threading

import numpy as np
from scipy import special
from scipy.special import cython_special

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated

_reference = special.voigt_profile
_float32, _float64 = np.dtype("float32"), np.dtype("float64")
_DTYPE_CODE = {_float32: 1, _float64: 2, np.float32: 1, np.float64: 2}
_C_SCALAR = {_float32: ctypes.c_float, _float64: ctypes.c_double, np.float32: ctypes.c_float, np.float64: ctypes.c_double}
_DEFAULT_NUMPY_ERRORS = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
_DEFAULT_SPECIAL_ERRORS = {key: ("raise" if key == "memory" else "ignore") for key in special.geterr()}
_SCALAR_TYPES = (np.float32, np.float64, float, int)


@functools.cache
def _entry(name, middle):
    entry = getattr(_native.library(), name, None)
    if entry is None:
        raise NotAccelerated("this native library has no Voigt kernel")
    array = ctypes.POINTER(_native.Array)
    entry.argtypes = [ctypes.c_void_p, array, array, array, middle,
                      ctypes.POINTER(_native.ArrayResult), ctypes.POINTER(_native.RouteInfo)]
    return entry


_SCALAR_SHAPE = (1,)
_VOIGT_PROFILE_ENTRY = None
_VOIGT_EXACT_ENTRY = None
_VOIGT_EXACT_F64_ENTRY = None
_TLS = threading.local()


class _CallScratch:
    __slots__ = ("d0", "d1", "d2", "f1", "f2", "g1", "g2", "r0", "r1", "r2", "info", "info_ref",
                 "opts", "opts_ref", "res", "res_ref", "f1_addr", "f2_addr", "g1_addr", "g2_addr")

    def __init__(self):
        asz, abi, Array = _native._ARRAY_SIZE, _native.SM_ARRAY_ABI_VERSION, _native.Array
        self.f1, self.f2 = ctypes.c_float(), ctypes.c_float()
        self.g1, self.g2 = ctypes.c_double(), ctypes.c_double()
        self.f1_addr, self.f2_addr = ctypes.addressof(self.f1), ctypes.addressof(self.f2)
        self.g1_addr, self.g2_addr = ctypes.addressof(self.g1), ctypes.addressof(self.g2)
        self.d0 = Array(asz, abi, 0, 1, 1, _SCALAR_SHAPE)
        self.d1 = Array(asz, abi, self.f1_addr, 1, 1, _SCALAR_SHAPE)
        self.d2 = Array(asz, abi, self.f2_addr, 1, 1, _SCALAR_SHAPE)
        self.r0, self.r1, self.r2 = ctypes.byref(self.d0), ctypes.byref(self.d1), ctypes.byref(self.d2)
        self.info = _native.new_route_info()
        self.info_ref = ctypes.byref(self.info)
        self.opts = _native.route_options()
        self.opts_ref = ctypes.byref(self.opts)
        self.res = _native.ArrayResult()
        self.res_ref = ctypes.byref(self.res)


def _scratch():
    s = getattr(_TLS, "voigt", None)
    if s is None:
        s = _CallScratch()
        _TLS.voigt = s
    return s


def _profile_entry():
    global _VOIGT_PROFILE_ENTRY
    entry = _VOIGT_PROFILE_ENTRY
    if entry is None:
        entry = _entry("sm_special_voigt_profile", ctypes.POINTER(_native.RouteOptions))
        _VOIGT_PROFILE_ENTRY = entry
    return entry


def _exact_entry():
    global _VOIGT_EXACT_ENTRY
    entry = _VOIGT_EXACT_ENTRY
    if entry is None:
        try:
            entry = _entry("sm_special_voigt_exact", ctypes.c_void_p)
        except NotAccelerated:
            entry = _entry("sm_special_map_ternary", ctypes.c_void_p)
        _VOIGT_EXACT_ENTRY = entry
    return entry


def _exact_f64_entry():
    global _VOIGT_EXACT_F64_ENTRY
    entry = _VOIGT_EXACT_F64_ENTRY
    if entry is None:
        fn = getattr(_native.library(), "sm_special_voigt_exact_f64", None)
        if fn is None:
            return None
        array = ctypes.POINTER(_native.Array)
        fn.argtypes = [ctypes.c_void_p, array, array, array, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.POINTER(_native.ArrayResult), ctypes.POINTER(_native.RouteInfo)]
        _VOIGT_EXACT_F64_ENTRY = fn
        entry = fn
    return entry


def _pack_arg(value, dtype, code, c_scalar):
    """Describe an ndarray or scalar argument without allocating a NumPy wrapper for scalars."""
    if type(value) is np.ndarray:
        if value.dtype == dtype and value.ndim >= 1:
            return _native.as_native(value)
        return _native.as_native(np.atleast_1d(np.asarray(value, dtype=dtype)))
    buf = c_scalar(value)
    desc = _native.Array(_native._ARRAY_SIZE, _native.SM_ARRAY_ABI_VERSION,
                         ctypes.addressof(buf), code, 1, _SCALAR_SHAPE)
    return desc, buf


def _call(entry, args, dtype, middle):
    code = _DTYPE_CODE[dtype]
    a0, a1, a2 = args
    if (type(a0) is np.ndarray and a0.dtype == dtype and a0.ndim == 1
            and a0.flags.c_contiguous and a0.flags.aligned
            and type(a1) is not np.ndarray and type(a2) is not np.ndarray):
        s = _scratch()
        d0, d1, d2 = s.d0, s.d1, s.d2
        d0.data = a0.ctypes.data
        d0.dtype = code
        d0.shape[0] = a0.size
        if code == 1:
            s.f1.value = a1
            s.f2.value = a2
            d1.data = s.f1_addr
            d2.data = s.f2_addr
        else:
            s.g1.value = a1
            s.g2.value = a2
            d1.data = s.g1_addr
            d2.data = s.g2_addr
        d1.dtype = code
        d2.dtype = code
        res = s.res
        res.buffer = None
        info = s.info
        info.engine = 0
        info.compute_dtype = 0
        try:
            _native.check(entry(_native.context(), s.r0, s.r1, s.r2, middle, s.res_ref, s.info_ref))
        except MemoryError:
            raise NotAccelerated("the Voigt buffers exceed the memory budget") from None
        return _native.to_numpy(res), info
    c_scalar = _C_SCALAR[dtype]
    d0, h0 = _pack_arg(a0, dtype, code, c_scalar)
    d1, h1 = _pack_arg(a1, dtype, code, c_scalar)
    d2, h2 = _pack_arg(a2, dtype, code, c_scalar)
    result, info = _native.ArrayResult(), _native.new_route_info()
    try:
        _native.check(entry(_native.context(), ctypes.byref(d0), ctypes.byref(d1), ctypes.byref(d2), middle,
                            ctypes.byref(result), ctypes.byref(info)))
    except MemoryError:
        raise NotAccelerated("the Voigt buffers exceed the memory budget") from None
    del h0, h1, h2
    return _native.to_numpy(result), info


def _call_f64_exact(entry, args, kernel, erfcx_fn):
    a0, a1, a2 = args
    if (type(a0) is np.ndarray and a0.dtype == _float64 and a0.ndim == 1
            and a0.flags.c_contiguous and a0.flags.aligned
            and type(a1) is not np.ndarray and type(a2) is not np.ndarray):
        s = _scratch()
        d0, d1, d2 = s.d0, s.d1, s.d2
        d0.data = a0.ctypes.data
        d0.dtype = 2
        d0.shape[0] = a0.size
        s.g1.value = a1
        s.g2.value = a2
        d1.data = s.g1_addr
        d2.data = s.g2_addr
        d1.dtype = 2
        d2.dtype = 2
        res = s.res
        res.buffer = None
        info = s.info
        info.engine = 0
        info.compute_dtype = 0
        try:
            _native.check(entry(_native.context(), s.r0, s.r1, s.r2, kernel, erfcx_fn, s.res_ref, s.info_ref))
        except MemoryError:
            raise NotAccelerated("the Voigt buffers exceed the memory budget") from None
        return _native.to_numpy(res), info
    d0, h0 = _pack_arg(a0, _float64, 2, ctypes.c_double)
    d1, h1 = _pack_arg(a1, _float64, 2, ctypes.c_double)
    d2, h2 = _pack_arg(a2, _float64, 2, ctypes.c_double)
    result, info = _native.ArrayResult(), _native.new_route_info()
    try:
        _native.check(entry(_native.context(), ctypes.byref(d0), ctypes.byref(d1), ctypes.byref(d2),
                            kernel, erfcx_fn, ctypes.byref(result), ctypes.byref(info)))
    except MemoryError:
        raise NotAccelerated("the Voigt buffers exceed the memory budget") from None
    del h0, h1, h2
    return _native.to_numpy(result), info


def _map_reference(kernel, args, dtype):
    return _call(_entry("sm_special_map_ternary", ctypes.c_void_p), args, dtype, kernel)


@functools.cache
def _erfcx_kernel():
    capsule = getattr(cython_special, "__pyx_capi__", {}).get("__pyx_fuse_1erfcx")
    signature = b"double (double, int __pyx_skip_dispatch)"
    is_valid = ctypes.pythonapi.PyCapsule_IsValid
    is_valid.restype, is_valid.argtypes = ctypes.c_int, [ctypes.py_object, ctypes.c_char_p]
    if capsule is None or not is_valid(capsule, signature):
        return None
    pointer = ctypes.pythonapi.PyCapsule_GetPointer
    pointer.restype, pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return pointer(capsule, signature)


@functools.cache
def _f64_exact_verified(kernel, erfcx_fn):
    """Verify vectorized float64 Faddeeva::w_re matches SciPy's ufunc bit-for-bit across all regimes."""
    entry = _exact_f64_entry()
    if entry is None:
        return False
    rng = np.random.default_rng(2026)
    xs = np.concatenate([
        np.linspace(-10.0, 10.0, 256, dtype=np.float64),
        np.array([-1e8, -5000.0, -8.5, -6.0, -1e-4, -0.0, 0.0, 1e-4, 6.0, 8.5, 5000.0, 1e8,
                  np.nan, -np.nan, np.inf, -np.inf], dtype=np.float64),
        rng.normal(size=256) * 10.0 ** rng.uniform(-4, 4, 256),
    ])
    for s, g in ((1.0, 0.5), (0.1, 0.8), (0.1, 2.0), (2.0, 0.05), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)):
        got, _ = _call_f64_exact(entry, (xs, np.float64(s), np.float64(g)), kernel, erfcx_fn)
        ref = _reference(xs, np.float64(s), np.float64(g))
        if got.tobytes() != ref.tobytes():
            return False
    return True


def _voigt_exact(kernel, args, dtype):
    if dtype == _float64:
        erfcx_fn = _erfcx_kernel()
        if _f64_exact_verified(kernel, erfcx_fn):
            return _call_f64_exact(_exact_f64_entry(), args, kernel, erfcx_fn)
    return _call(_exact_entry(), args, dtype, kernel)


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
    a0, a1, a2 = args
    t0, t1, t2 = type(a0), type(a1), type(a2)
    # Fast path for the common case: 1-D or C-contiguous ndarray x with scalar widths.
    if (t0 is np.ndarray and t1 in _SCALAR_TYPES and t2 in _SCALAR_TYPES
            and a0.dtype in (_float32, _float64) and a0.ndim <= _native.SM_MAX_NDIM
            and (a0.flags.c_contiguous or sum(n > 1 for n in a0.shape) <= 1)):
        if (t1 in (float, int) and not (abs(a1) <= 1e8)) or (t2 in (float, int) and not (abs(a2) <= 1e8)):
            raise NotAccelerated("SciPy handles this Voigt input type or scalar range")
        elements = a0.size
        _native.decline_small(elements, 512)
        if not 0 < elements <= (1 << 32) - 1:
            raise NotAccelerated("Voigt shape outside the native grid")
        double = a0.dtype == _float64 or t1 is np.float64 or t2 is np.float64
        dtype = _float64 if double else _float32
        shape = a0.shape
        fixed_widths = True
        zero_scalar = (t1 in (float, int) and a1 == 0) or (t2 in (float, int) and a2 == 0)
    else:
        # No broadcast has more elements than this product: tiny calls leave before the closer look.
        _native.decline_small(math.prod([a.size for a in args if type(a) is np.ndarray]), 512)
        # Leave custom array protocols, dtype resolution and ufunc output order
        # intact. NumPy 2 resolves Python float and int scalars weakly when at
        # least one of the other operands specifies a loop.
        shapes, scalars, double = [], [], False
        for value in args:
            tv = type(value)
            if tv in (np.ndarray, np.float32, np.float64):
                if value.dtype != _float32 and value.dtype != _float64:
                    raise NotAccelerated("native Voigt profiles take native float32 or float64 inputs")
                if (value.ndim > _native.SM_MAX_NDIM or
                        (not value.flags.c_contiguous and sum(n > 1 for n in value.shape) > 1)):
                    raise NotAccelerated("SciPy handles this Voigt input rank or memory order")
                shapes.append(value.shape)
                double = double or value.dtype == _float64
            elif tv in (float, int) and abs(value) <= 1e8:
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
        fixed_widths = math.prod(shapes[1]) == 1 == math.prod(shapes[2])
        zero_scalar = 0 in scalars

    # From how many elements each engine beats SciPy. One pair of widths is
    # cheap to prepare. Otherwise the GPU round trip has to pay, and without a
    # forced device it has to beat SciPy's kernel on every core as well.
    device = _config.get_device()
    precision = _config.get_precision()
    approximate = ((not double or (fixed_widths and elements >= 1024 and precision == "fast"))
                   and device != "cpu" and precision != "strict")
    if device == "gpu" and (double or not approximate):
        raise NotAccelerated("the Metal Voigt kernel needs float32 inputs in fast or refined precision")
    approximate_from = 512 if fixed_widths else 16384 if device == "gpu" else 1 << 16
    exact_from = 32768 if zero_scalar else 2048
    if device == "gpu":
        _native.decline_small(elements, approximate_from)
    else:
        _native.decline_small(elements, min(approximate_from, exact_from) if approximate else exact_from)
    if np.geterr() != _DEFAULT_NUMPY_ERRORS or special.geterr() != _DEFAULT_SPECIAL_ERRORS:
        raise NotAccelerated("SciPy handles the requested floating-point error mode")
    output = None
    if approximate:
        try:
            if elements < approximate_from:
                _native.decline_small(elements, approximate_from)
            s = _scratch()
            s.opts.execution = _native._EXECUTIONS[device]
            s.opts.precision = _native._PRECISIONS[precision]
            output, info = _call(_profile_entry(), args, dtype, s.opts_ref)
        except NotAccelerated:
            if device == "gpu":
                raise
    if output is None:
        _native.decline_small(elements, exact_from)
        kernel = _reference_kernel()
        if kernel is None:
            raise NotAccelerated("this SciPy exports no Voigt kernel equal to its ufunc")
        output, info = _voigt_exact(kernel, args, dtype)
    _native.record_route("special.voigt_profile", info)
    return output if shape else output[0]


# Users can inspect nin, nout, types, etc. and call the original ufunc methods
# (including .at and .resolve_dtypes) through this callable.
for _name in dir(_reference):
    if not _name.startswith("_"):
        setattr(voigt_profile, _name, getattr(_reference, _name))
