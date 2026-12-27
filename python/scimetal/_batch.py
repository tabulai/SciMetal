"""Public helpers for many calls: arrays that stay in GPU-shared memory, and overlapping calls."""
from __future__ import annotations

import collections
import concurrent.futures
import contextvars

import numpy as np

from . import _native

__all__ = ["asarray", "batch_map"]


def asarray(x) -> np.ndarray:
    """A copy of `x` in memory the CPU and GPU share.

    It is an ordinary NumPy array. Native calls read it where it is, without
    the copy every other input needs, so convert an image once and filter it
    many times. Results of SciMetal calls already are such arrays.
    """
    array = np.asarray(x)
    return _native.astype(array, array.dtype)


def batch_map(function, items, workers: int = 4):
    """Yield ``function(item)`` for each item, in order, with `workers` calls overlapping.

    One call alone leaves the GPU idle while the CPU copies, and the CPU idle
    while the GPU computes; overlapping calls fill those gaps. At most
    ``2 * workers`` results wait to be taken. The precision and device in
    force here apply to every call.
    """
    pending = collections.deque()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        try:
            for item in items:
                pending.append(pool.submit(contextvars.copy_context().run, function, item))
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
