"""ctypes binding to the native core (libscimetal) and array hand-off.

Inputs go in as C-contiguous NumPy memory; results come back as NumPy arrays
that view the native buffer directly (no copy) and return it to the core's
buffer cache when the last view is dropped.
"""
from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import functools
import math
import os
import pathlib
import threading

import numpy as np

from . import _adopt, _config
from ._dispatch import NotAccelerated, Route, record, warn_precision_once

_CPU_COUNT = os.cpu_count() or 1


@functools.cache
def performance_cores() -> int:
    """Physical performance cores: the worker count handed to SciPy for batches."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        libc.sysctlbyname.argtypes = [
            ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p, ctypes.c_size_t,
        ]
        libc.sysctlbyname.restype = ctypes.c_int
        value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if libc.sysctlbyname(b"hw.perflevel0.physicalcpu", ctypes.byref(value), ctypes.byref(size), None, 0) == 0 \
                and value.value > 0:
            return value.value
    except (OSError, AttributeError):
        pass
    return _CPU_COUNT

SM_OK, SM_EINVAL, SM_ENOTSUP, SM_EOVERFLOW, SM_EOOM, SM_ETIMEOUT, SM_EBACKEND, SM_ESTATE = range(8)
SM_BUFFER_CPU, SM_BUFFER_METAL = 1, 2
SM_EXECUTION_CPU, SM_EXECUTION_GPU, SM_EXECUTION_AUTO = 1, 2, 3
SM_RUNTIME_ABI_VERSION = 1
SM_ARRAY_ABI_VERSION = 3
SM_MAX_NDIM = 8

_DTYPES = {np.dtype(np.float32): 1, np.dtype(np.float64): 2,
           np.dtype(np.complex64): 3, np.dtype(np.complex128): 4,
           np.dtype(np.bool_): 5,
           np.dtype(np.int8): 6, np.dtype(np.int16): 7, np.dtype(np.int32): 8, np.dtype(np.int64): 9,
           np.dtype(np.uint8): 10, np.dtype(np.uint16): 11, np.dtype(np.uint32): 12, np.dtype(np.uint64): 13}
_NUMPY_DTYPES = {code: dtype for dtype, code in _DTYPES.items()}
_NUMPY_TYPESTRS = {code: dtype.str for code, dtype in _NUMPY_DTYPES.items()}
_DTYPE_CHARS = {"f": 1, "d": 2, "F": 3, "D": 4, "?": 5,
                "b": 6, "h": 7, "i": 8, "l": 9, "q": 9,
                "B": 10, "H": 11, "I": 12, "L": 13, "Q": 13}
_PRECISIONS = {"fast": 1, "refined": 2, "strict": 3}
_EXECUTIONS = {"cpu": SM_EXECUTION_CPU, "gpu": SM_EXECUTION_GPU, "auto": SM_EXECUTION_AUTO}
_ENGINES = {SM_EXECUTION_CPU: "cpu", SM_EXECUTION_GPU: "gpu"}


class NativeError(RuntimeError):
    """The native core reported an error."""


class ContextOptions(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("storage_kind", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("memory_limit_bytes", ctypes.c_uint64), ("external_reservation_bytes", ctypes.c_uint64),
                ("reserved", ctypes.c_uint64 * 2)]


class Array(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("data", ctypes.c_void_p), ("dtype", ctypes.c_uint32), ("ndim", ctypes.c_uint32),
                ("shape", ctypes.c_uint64 * SM_MAX_NDIM)]


class RouteOptions(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("execution", ctypes.c_uint32), ("precision", ctypes.c_uint32),
                ("reserved", ctypes.c_uint64 * 2)]


class RouteInfo(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("engine", ctypes.c_uint32), ("compute_dtype", ctypes.c_uint32),
                ("reserved", ctypes.c_uint64 * 2),
                ("reason", ctypes.c_char * 256)]


class ArrayResult(ctypes.Structure):
    _fields_ = [("buffer", ctypes.c_void_p), ("dtype", ctypes.c_uint32), ("ndim", ctypes.c_uint32),
                ("shape", ctypes.c_uint64 * SM_MAX_NDIM)]


def _library_path() -> pathlib.Path:
    override = os.environ.get("SCIMETAL_LIBRARY")
    here = pathlib.Path(__file__).resolve().parent
    candidates = [pathlib.Path(override)] if override else [
        here / "libscimetal.dylib",                                        # installed wheel
        here.parents[1] / ".build" / "metal" / "libscimetal.dylib",        # source tree
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise ImportError("libscimetal.dylib not found; build it (cmake --preset metal && cmake --build "
                      "--preset metal) or set SCIMETAL_LIBRARY")


_lock = threading.Lock()
_lib = None
_sm_buffer_data = None
_sm_buffer_release = None
_sm_array_astype = None
_has_metal_cached: bool | None = None
_context_state: tuple[int, int] | None = None
_context_handle: int = 0
_fork_state = [False]


def library() -> ctypes.CDLL:
    """The loaded native library, with prototypes declared."""
    global _lib, _sm_buffer_data, _sm_buffer_release, _sm_array_astype
    if _lib is None:
        with _lock:
            if _lib is None:
                lib = ctypes.CDLL(str(_library_path()))
                c_void_pp = ctypes.POINTER(ctypes.c_void_p)
                lib.sm_context_create.argtypes = [ctypes.POINTER(ContextOptions), c_void_pp]
                lib.sm_context_release.argtypes = [ctypes.c_void_p]
                lib.sm_context_release.restype = None
                lib.sm_context_error_copy.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
                lib.sm_context_trim.argtypes = [ctypes.c_void_p]
                lib.sm_status_message.argtypes = [ctypes.c_int]
                lib.sm_status_message.restype = ctypes.c_char_p
                lib.sm_buffer_release.argtypes = [ctypes.c_void_p]
                lib.sm_buffer_release.restype = None
                lib.sm_buffer_adopt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, c_void_pp]
                lib.sm_buffer_data.argtypes = [ctypes.c_void_p, c_void_pp, ctypes.POINTER(ctypes.c_uint64)]
                lib.sm_array_astype.argtypes = [ctypes.c_void_p, ctypes.POINTER(Array), ctypes.c_uint32,
                                                ctypes.POINTER(ArrayResult)]
                lib.sm_array_capabilities.argtypes = []
                lib.sm_array_capabilities.restype = ctypes.c_uint32
                _sm_buffer_data = lib.sm_buffer_data
                _sm_buffer_release = lib.sm_buffer_release
                _sm_array_astype = lib.sm_array_astype
                _lib = lib
    return _lib


SM_CAPABILITY_METAL = 1


def has_metal() -> bool:
    """Whether the native library was built with Metal storage and the GPU engines."""
    global _has_metal_cached
    cached = _has_metal_cached
    if cached is None:
        cached = bool(library().sm_array_capabilities() & SM_CAPABILITY_METAL)
        _has_metal_cached = cached
    return cached


def decline_small(elements: int, break_even: int) -> None:
    """Hand a call below its break-even size to SciPy, unless small inputs are kept native."""
    if elements < break_even and _config.small_to_scipy():
        raise NotAccelerated(f"{elements} elements: below the {break_even} where the native route wins")


def _memory_limit() -> int:
    override = os.environ.get("SCIMETAL_MEMORY_LIMIT_GB")
    if override:
        gb = float(override)
        if not math.isfinite(gb) or gb <= 0:
            raise ValueError(f"SCIMETAL_MEMORY_LIMIT_GB must be a positive finite number, got {override!r}")
        limit_bytes = int(gb * (1 << 30))
        if limit_bytes <= 0 or limit_bytes >= (1 << 64):
            raise ValueError(f"SCIMETAL_MEMORY_LIMIT_GB out of range: {override!r}")
        return limit_bytes
    physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return physical // 2


def context() -> int:
    """The process-wide native context (Metal storage), created on first use.

    A forked child cannot use the parent's Metal state, so there the call is
    handed back to SciPy.
    """
    global _context_state, _context_handle
    handle = _context_handle
    if handle:
        return handle
    if _fork_state[0]:
        raise NotAccelerated("the native context is unavailable after fork")
    lib = library()
    with _lock:
        handle = _context_handle
        if handle:
            return handle
        if _fork_state[0]:
            raise NotAccelerated("the native context is unavailable after fork")
        # A build without Metal has CPU storage and the CPU engines only.
        storage = SM_BUFFER_METAL if has_metal() else SM_BUFFER_CPU
        options = ContextOptions(struct_size=ctypes.sizeof(ContextOptions),
                                 abi_version=SM_RUNTIME_ABI_VERSION, storage_kind=storage,
                                 memory_limit_bytes=_memory_limit())
        handle_p = ctypes.c_void_p()
        status = lib.sm_context_create(ctypes.byref(options), ctypes.byref(handle_p))
        if status != SM_OK:
            raise NativeError(lib.sm_status_message(status).decode())
        val = handle_p.value
        _context_state = (val, os.getpid())
        _context_handle = val
        return val


def owns_context() -> bool:
    """Whether this process has a native context of its own."""
    return _context_handle != 0


def check(status: int) -> None:
    """Raise for a failed native call; unsupported requests fall through to SciPy."""
    if status == SM_OK:
        return
    lib = library()
    message = ctypes.create_string_buffer(512)
    state = _context_state
    ctx = state[0] if state is not None and state[1] == os.getpid() else None
    if ctx is None or lib.sm_context_error_copy(ctx, message, len(message)) != SM_OK:
        text = lib.sm_status_message(status).decode()
    else:
        text = message.value.decode(errors="replace")
    if status in (SM_ENOTSUP, SM_ESTATE):
        raise NotAccelerated(text)
    if status == SM_EOOM:
        raise MemoryError(text)
    if status == SM_EINVAL:
        raise ValueError(text)
    raise NativeError(text)


def native_dtype(dtype) -> int | None:
    """The native dtype code for a NumPy dtype, or None when there is no native path."""
    dt = dtype if type(dtype) is np.dtype else np.dtype(dtype)
    return _DTYPE_CHARS.get(dt.char) if dt.isnative else None


def as_native(array: np.ndarray) -> tuple[Array, np.ndarray]:
    """Describe a NumPy array to the native core.

    Returns the descriptor and the (possibly copied) C-contiguous, aligned array
    that must stay alive for the duration of the call.
    """
    if type(array) is not np.ndarray and not isinstance(array, np.ndarray):
        raise NotAccelerated(f"expected a NumPy ndarray, got {type(array).__name__}")
    dt = array.dtype
    code = _DTYPE_CHARS.get(dt.char) if dt.isnative else None
    if code is None:
        raise NotAccelerated(f"no native path for dtype {dt}")
    ndim = array.ndim
    if not 1 <= ndim <= SM_MAX_NDIM:
        raise NotAccelerated(f"no native path for {ndim}-dimensional arrays")
    flags = array.flags
    if flags.c_contiguous and flags.aligned:
        held = array
    else:
        held = np.require(array, requirements=("C", "A"))
        if held.dtype != dt or not 1 <= held.ndim <= SM_MAX_NDIM:
            raise NotAccelerated("array could not be normalized to native C-contiguous aligned storage")
        ndim = held.ndim
    shape = held.shape
    data = held.__array_interface__["data"][0]
    if _adopt.ENABLED and held is array and held.nbytes >= _adopt.MIN_BYTES:
        _adopt.note(held, data)
    descriptor = Array.from_buffer_copy(_EMPTY_ARRAY)
    descriptor.data = data
    descriptor.dtype = code
    descriptor.ndim = ndim
    sh = descriptor.shape
    if ndim == 1:
        sh[0] = shape[0]
    elif ndim == 2:
        sh[0], sh[1] = shape[0], shape[1]
    elif ndim == 3:
        sh[0], sh[1], sh[2] = shape[0], shape[1], shape[2]
    else:
        for i, dim in enumerate(shape):
            sh[i] = dim
    return descriptor, held


class _OwnedBuffer:
    """Keeps a native buffer alive for the NumPy arrays that view it."""

    __slots__ = ("_handle", "_fork_state", "_release", "__array_interface__")

    def __init__(self, handle, pointer, shape, typestr, release, fork_state=_fork_state):
        self._handle = handle
        self._fork_state = fork_state
        self._release = release
        self.__array_interface__ = {"version": 3, "data": (pointer, False), "shape": shape,
                                    "typestr": typestr}

    def __del__(self):
        # Inherited handles must not be touched in a forked child.
        handle = self._handle
        if handle and not self._fork_state[0]:
            self._handle = None
            self._release(handle)


_to_numpy_tls = threading.local()


def to_numpy(result: ArrayResult) -> np.ndarray:
    """A NumPy array viewing a native result without copying it."""
    release = _sm_buffer_release
    buffer_data = _sm_buffer_data
    if release is None:
        lib = library()
        release = lib.sm_buffer_release
        buffer_data = lib.sm_buffer_data
    handle = result.buffer
    try:
        dtype_code = result.dtype
        ndim = result.ndim
        sh = result.shape
        if ndim == 1:
            shape = (sh[0],)
        elif ndim == 2:
            shape = (sh[0], sh[1])
        elif ndim == 3:
            shape = (sh[0], sh[1], sh[2])
        else:
            shape = tuple(sh[:ndim])
        scratch = getattr(_to_numpy_tls, "out", None)
        if scratch is None:
            p = ctypes.c_void_p()
            s = ctypes.c_uint64()
            scratch = (p, s, ctypes.byref(p), ctypes.byref(s))
            _to_numpy_tls.out = scratch
        pointer, size, pointer_ref, size_ref = scratch
        status = buffer_data(handle, pointer_ref, size_ref)
        if status != SM_OK:
            check(status)
        if size.value == 0:
            release(handle)
            handle = None
            return np.empty(shape, _NUMPY_DTYPES[dtype_code])
        owner = _OwnedBuffer(handle, pointer.value, shape, _NUMPY_TYPESTRS[dtype_code], release)
        handle = None
        return np.asarray(owner)
    except BaseException:
        if handle:
            release(handle)
        raise


_route_options: dict[tuple[str, str], bytes] = {}
_route_cache: dict[tuple[str, int, int, str], tuple[Route, str]] = {}
_ARRAY_SIZE = ctypes.sizeof(Array)
_EMPTY_ARRAY = bytes(Array(_ARRAY_SIZE, SM_ARRAY_ABI_VERSION))
_INFO_SIZE = ctypes.sizeof(RouteInfo)
_EMPTY_ROUTE_INFO = bytes(RouteInfo(_INFO_SIZE, SM_ARRAY_ABI_VERSION))
_DTYPE_NAMES = {code: dtype.name for code, dtype in _NUMPY_DTYPES.items()}


def route_options() -> RouteOptions:
    """Routing for the current precision and device policy; the caller's own copy, free to change."""
    key = _config.get_device(), _config.get_precision()
    options = _route_options.get(key)
    if options is None:
        options = _route_options[key] = bytes(RouteOptions(
            struct_size=ctypes.sizeof(RouteOptions), abi_version=SM_ARRAY_ABI_VERSION,
            execution=_EXECUTIONS[key[0]], precision=_PRECISIONS[key[1]]))
    return RouteOptions.from_buffer_copy(options)


def new_route_info() -> RouteInfo:
    return RouteInfo.from_buffer_copy(_EMPTY_ROUTE_INFO)


def record_route(function: str, info: RouteInfo, reason: str = "", input_dtype=None) -> None:
    if not info.reason and not reason:
        policy = _config.get_precision()
        key = (function, info.engine, info.compute_dtype, policy)
        cached = _route_cache.get(key)
        if cached is None:
            compute_dtype = _DTYPE_NAMES[info.compute_dtype]
            route = object.__new__(Route)
            route.__dict__.update(function=function, engine=_ENGINES.get(info.engine, "?"),
                                  compute_dtype=compute_dtype, policy=policy, reason="")
            cached = _route_cache[key] = (route, compute_dtype)
        record(cached[0])
        if input_dtype is not None:
            warn_precision_once(input_dtype, cached[1])
        return
    c_reason = info.reason.decode("utf-8", errors="replace") if info.reason else ""
    final_reason = c_reason or reason
    compute_dtype = _DTYPE_NAMES[info.compute_dtype]
    route = object.__new__(Route)      # what Route(...) does, without a frozen dataclass's slow __init__
    route.__dict__.update(function=function, engine=_ENGINES.get(info.engine, "?"), compute_dtype=compute_dtype,
                          policy=_config.get_precision(), reason=final_reason)
    record(route)
    if input_dtype is not None:
        warn_precision_once(input_dtype, compute_dtype)


def astype(array: np.ndarray, dtype) -> np.ndarray:
    """Threaded precision conversion in the native core (float32 <-> float64, complex64 <-> complex128)."""
    code = native_dtype(dtype)
    if code is None:
        raise NotAccelerated(f"no native path for dtype {np.dtype(dtype)}")
    descriptor, held = as_native(np.asarray(array))
    result = ArrayResult()
    check(library().sm_array_astype(context(), ctypes.byref(descriptor), code, ctypes.byref(result)))
    del held
    return to_numpy(result)


def _disown() -> None:
    """In a forked child: inherited Metal/context state cannot be used, so fall through to SciPy."""
    global _context_state, _context_handle
    if _context_state is not None or _warm:
        _fork_state[0] = True
        _context_state = (0, -1)
        _context_handle = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_disown)


_warm = False


def warm_up() -> None:
    """Start Metal in the background, while the program is still loading its data.

    Otherwise the first call does it, which takes 50 to 100 ms. SCIMETAL_WARM_UP=1
    has the import do the same. It is not the default because of programs that fork:
    a process that has used Metal, and Accelerate with it, leaves its children
    without either, so that even NumPy's linear algebra may crash in them.
    """
    global _warm
    if _warm:
        return
    _warm = True
    try:
        lib = library()
        lib.sm_warm_up.restype = lib.sm_warm_up_finish.restype = None
        lib.sm_warm_up()
    except (OSError, AttributeError):
        return      # the first native call reports it
    atexit.register(lib.sm_warm_up_finish)


if os.environ.get("SCIMETAL_WARM_UP", "0") == "1":
    warm_up()
