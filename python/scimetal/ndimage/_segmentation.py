"""Exact byte-mask distance transforms and connected-component labeling."""
import ctypes

import numpy as np

from .. import _native
from .._config import get_device
from .._dispatch import NotAccelerated, accelerated
from ._native_ndimage import library


def _check_mask(mask, min_elements):
    if (type(mask) is not np.ndarray or mask.ndim != 2 or mask.dtype not in (np.bool_, np.uint8)
            or not mask.size):
        raise NotAccelerated("native segmentation takes a nonempty 2-D NumPy bool or uint8 mask")
    if get_device() == "cpu":
        raise NotAccelerated("CPU segmentation uses SciPy")
    _native.decline_small(mask.size, min_elements)


def _output_buffer(output, mask, dtype):
    if (type(output) is not np.ndarray or output.shape != mask.shape or output.dtype != dtype
            or not output.flags.c_contiguous or not output.flags.writeable
            or np.may_share_memory(mask, output)):
        raise NotAccelerated("SciPy handles this output layout or dtype")


def _run(operation, mask):
    lib = library()
    function = getattr(lib, "sm_ndimage_" + operation, None)
    if function is None:
        raise NotAccelerated("this library was built without native " + operation)
    descriptor, held = _native.as_native(mask)
    options = _native.route_options()
    info = _native.new_route_info()
    result = _native.ArrayResult()
    count = ctypes.c_uint32()
    extra = [ctypes.byref(count)] if operation == "label" else []
    try:
        _native.check(function(_native.context(), ctypes.byref(descriptor), ctypes.byref(options),
                               ctypes.byref(result), *extra, ctypes.byref(info)))
    except MemoryError as refusal:
        raise NotAccelerated(f"native segmentation memory unavailable: {refusal}") from None
    del held
    out = _native.to_numpy(result)
    _native.record_route("ndimage." + operation, info)
    return out, count.value


@accelerated("ndimage.distance_transform_edt")
def distance_transform_edt(input, sampling=None, return_distances=True, return_indices=False,
                           distances=None, indices=None):
    _check_mask(input, 1 << 14)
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
    _check_mask(input, 1 << 18)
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
