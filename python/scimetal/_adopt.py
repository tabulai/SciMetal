"""Large inputs used again: mapped for the GPU where they are, so that later calls need not copy them.

Mapping a NumPy array costs more than copying it once, which rules it out for
an input that is seen a single time. An array that comes back (one image, many
filters) is mapped in the background during its second call and read in place
from the next one on. The mapping goes when the array does.

Opt-in, with SCIMETAL_ADOPT=1: knowing when an array dies takes a weak
reference to it, and NumPy refuses to resize() such an array in place.
scimetal.asarray() asks for the same thing explicitly and has no such effect.
"""
from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import weakref

import numpy as np

from . import _config

MIN_BYTES = 1 << 22         # below, copying is cheap and most calls stay on the CPU
MAX_ARRAYS = 32             # remembered at a time
ENABLED = os.environ.get("SCIMETAL_ADOPT", "0") == "1"


class _Seen:
    __slots__ = ("owner", "data", "nbytes", "uses", "handles")


_seen: dict[int, _Seen] = {}
_work: queue.SimpleQueue = queue.SimpleQueue()
_worker: threading.Thread | None = None


def _forget(key: int) -> None:
    seen = _seen.pop(key, None)
    if seen is not None:
        _release(seen)


def _release(seen: _Seen) -> None:
    try:
        handle = seen.handles.pop()     # one of the threads that come here at a time gets it
    except IndexError:
        return
    # Looked up rather than imported: arrays also die while the interpreter
    # shuts down, and then the process gives the mapping back anyway.
    native = sys.modules.get("scimetal._native") if sys.modules else None
    if native is not None and native.owns_context():
        native.library().sm_buffer_release(handle)


def _adopt_forever() -> None:
    from . import _native
    while True:
        key, seen, owner = _work.get()
        handle = ctypes.c_void_p()
        try:
            status = _native.library().sm_buffer_adopt(_native.context(), seen.data, seen.nbytes, ctypes.byref(handle))
        except Exception:
            status = -1
        if status == 0:
            seen.handles.append(handle)
            if _seen.get(key) is not seen:      # pushed out meanwhile
                _release(seen)
        # Last: this may be the final reference, and then `_forget` runs here.
        del owner, seen


def note(array: np.ndarray, data: int) -> None:
    """Remember that `array`, whose first byte is at `data`, is the input of a call."""
    global _worker
    owner, base = array, array.base
    while type(base) is np.ndarray:
        owner, base = base, base.base
    if base is not None:
        return      # memory of some other object
    key = id(owner)
    seen = _seen.get(key)
    if seen is None:
        while len(_seen) >= MAX_ARRAYS:
            _forget(next(iter(_seen)))
        seen = _Seen()
        seen.owner = weakref.ref(owner, lambda _, key=key: _forget(key))
        seen.data, seen.nbytes, seen.uses, seen.handles = owner.__array_interface__["data"][0], owner.nbytes, 1, []
        _seen[key] = seen
        return
    seen.uses += 1
    if seen.uses == 2 and _config.get_precision() != "strict" and _config.get_device() != "cpu":
        if _worker is None:
            _worker = threading.Thread(target=_adopt_forever, name="scimetal-adopt", daemon=True)
            _worker.start()
        _work.put((key, seen, owner))
