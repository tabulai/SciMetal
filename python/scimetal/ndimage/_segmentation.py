"""Exact byte-mask distance transforms and connected-component labeling."""
import ctypes
import threading

import numpy as np

from .. import _config, _native
from .._dispatch import NotAccelerated, accelerated
from ._native_ndimage import library

_BOOL_DTYPE = np.dtype(np.bool_)
_U8_DTYPE = np.dtype(np.uint8)
_BOOL_CODE = _native._DTYPES[_BOOL_DTYPE]
_U8_CODE = _native._DTYPES[_U8_DTYPE]
_TLS = threading.local()
_FN_CACHE = {}
_CACHED_LIB = None


class _SegScratch:
    __slots__ = ("desc", "desc_ref", "opts", "opts_ref", "info", "info_ref", "res", "res_ref", "count", "count_ref")

    def __init__(self):
        self.desc = _native.Array(_native._ARRAY_SIZE, _native.SM_ARRAY_ABI_VERSION, 0, _BOOL_CODE, 2, (1, 1))
        self.desc_ref = ctypes.byref(self.desc)
        self.opts = _native.route_options()
        self.opts_ref = ctypes.byref(self.opts)
        self.info = _native.new_route_info()
        self.info_ref = ctypes.byref(self.info)
        self.res = _native.ArrayResult()
        self.res_ref = ctypes.byref(self.res)
        self.count = ctypes.c_uint32()
        self.count_ref = ctypes.byref(self.count)


def _scratch():
    s = getattr(_TLS, "seg", None)
    if s is None:
        s = _SegScratch()
        _TLS.seg = s
    return s


def _get_fn(operation):
    global _CACHED_LIB
    lib = library()
    if lib is not _CACHED_LIB:
        _FN_CACHE.clear()
        _CACHED_LIB = lib
    fn = _FN_CACHE.get(operation)
    if fn is None:
        fn = getattr(lib, "sm_ndimage_" + operation, None)
        if fn is None:
            raise NotAccelerated("this library was built without native " + operation)
        _FN_CACHE[operation] = fn
    return fn


def _check_mask(mask, min_elements):
    if (type(mask) is not np.ndarray or mask.ndim != 2
            or (mask.dtype != _BOOL_DTYPE and mask.dtype != _U8_DTYPE) or not mask.size):
        raise NotAccelerated("native segmentation takes a nonempty 2-D NumPy bool or uint8 mask")
    _native.decline_small(mask.size, min_elements)


def _output_buffer(output, mask, dtype):
    if (type(output) is not np.ndarray or output.shape != mask.shape or output.dtype != dtype
            or not output.flags.c_contiguous or not output.flags.writeable
            or np.may_share_memory(mask, output)):
        raise NotAccelerated("SciPy handles this output layout or dtype")


def _run(operation, mask):
    function = _get_fn(operation)
    s = _scratch()
    s.opts.execution = _native._EXECUTIONS[_config.get_device()]
    s.opts.precision = _native._PRECISIONS[_config.get_precision()]
    s.info.engine = 0
    s.info.compute_dtype = 0
    result = s.res
    result.buffer = None
    if mask.flags.c_contiguous:
        d = s.desc
        d.data = mask.ctypes.data
        d.dtype = _U8_CODE if mask.dtype == _U8_DTYPE else _BOOL_CODE
        d.shape[0], d.shape[1] = mask.shape
        desc_ref = s.desc_ref
        held = None
    else:
        descriptor, held = _native.as_native(mask)
        desc_ref = ctypes.byref(descriptor)
    try:
        if operation == "label":
            _native.check(function(_native.context(), desc_ref, s.opts_ref,
                                   s.res_ref, s.count_ref, s.info_ref))
        else:
            _native.check(function(_native.context(), desc_ref, s.opts_ref,
                                   s.res_ref, s.info_ref))
    except MemoryError as refusal:
        raise NotAccelerated(f"native segmentation memory unavailable: {refusal}") from None
    del held
    out = _native.to_numpy(result)
    _native.record_route("ndimage." + operation, s.info)
    return out, s.count.value


@accelerated("ndimage.distance_transform_edt")
def distance_transform_edt(input, sampling=None, return_distances=True, return_indices=False,
                           distances=None, indices=None):
    _check_mask(input, 1 << 9)
    if return_distances is not True or return_indices is not False or indices is not None:
        raise NotAccelerated("native distance transform returns distances only")
    if sampling is not None:
        # Avoid consuming iterable arguments that SciPy might subsequently need.
        if type(sampling) in (int, float):
            unit = sampling == 1
        elif type(sampling) in (list, tuple):
            unit = len(sampling) == 2 and all(type(v) in (int, float) and v == 1 for v in sampling)
        else:
            unit = False
        if not unit:
            raise NotAccelerated("native distance transform uses unit pixel spacing")
    if distances is not None:
        _output_buffer(distances, input, np.float64)
    out, _ = _run("distance_transform_edt", input)
    if distances is None:
        return out
    distances[...] = out
    return None


@accelerated("ndimage.label")
def label(input, structure=None, output=None):
    _check_mask(input, 1 << 10)
    if structure is not None:
        if (type(structure) is not np.ndarray or structure.dtype != np.bool_ or structure.shape != (3, 3)
                or not np.array_equal(structure, [[False, True, False], [True, True, True], [False, True, False]])):
            raise NotAccelerated("native labeling uses four-connected neighbors")
    if not input.flags.c_contiguous:
        raise NotAccelerated("native labeling takes C-contiguous masks with default connectivity")
    output_dtype = output is np.int32 or (isinstance(output, np.dtype) and output == np.int32)
    if output is not None and not output_dtype:
        _output_buffer(output, input, np.int32)
    out, count = _run("label", input)
    if output is None or output_dtype:
        return out, count
    output[...] = out
    return count
