"""uarray backend: ``scipy.fft`` itself uses the native routes.

    import scimetal.fft
    scimetal.fft.register()
    scipy.fft.fft(x)            # native where SciMetal accepts the call, SciPy otherwise

SciPy is not modified: the backend is installed through its public
``scipy.fft.register_backend``. Registered backends are tried before SciPy's
own, and a call this backend answers with ``NotImplemented`` continues to it.

For a limited scope, ``scimetal.fft.backend`` works with SciPy's context
manager: ``with scipy.fft.set_backend(scimetal.fft.backend): ...``.
"""
from __future__ import annotations

import inspect
import threading

import scipy.fft

from .. import _config
from .._dispatch import Route, counters, record
from . import _basic

__all__ = ["backend", "register", "registered", "unregister"]


class _Backend:
    """The ``numpy.scipy.fft`` backend object (also usable with ``scipy.fft.set_backend``)."""

    __ua_domain__ = "numpy.scipy.fft"

    def __init__(self):
        self.enabled = True
        self._routes = {name: getattr(_basic, name).__scimetal_native__ for name in _basic.__all__}
        self._signatures = {name: inspect.signature(route.core) for name, route in self._routes.items()}

    def __ua_function__(self, method, args, kwargs):
        route = self._routes.get(method.__name__)
        if route is None or not self.enabled or _basic._delegating.get():
            return NotImplemented
        qualified = f"fft.{method.__name__}"
        tally = counters[qualified]
        try:
            bound = self._signatures[method.__name__].bind(*args, **kwargs)
        except TypeError:
            # Arguments that do not fit the signature are SciPy's to reject.
            tally[1] += 1
            record(Route(qualified, "scipy", "as given", _config.get_precision(),
                         "arguments do not match signature"))
            return NotImplemented
        try:
            result = route.core(*args, **kwargs)
        except _basic.Declined as why:
            tally[1] += 1
            bound.apply_defaults()
            x, *arguments, workers, plan = bound.arguments.values()  # n|s, axis|axes, norm and overwrite_x between them
            how = _basic.threaded(route.reference, route.kind, x, arguments, why, workers, plan,
                                  is_nd="s" in bound.arguments)
            record(Route(qualified, "scipy", "as given", _config.get_precision(),
                         str(why) if how is None else f"{why}; {how[0]}"))
            return NotImplemented if how is None else how[1]()
        tally[0] += 1
        return result


# For scipy.fft.set_backend(...): always answers.
backend = _Backend()
# The instance register() installs. uarray keeps it for the life of the
# process, so unregister() switches it off instead.
_installed = _Backend()
_installed.enabled = False
_registered = False
_reg_lock = threading.Lock()


def register() -> None:
    """Make ``scipy.fft``'s own functions use the native routes.

    Calls SciMetal does not accept (sizes without a plan, inputs below the
    GPU crossover, double precision under the ``strict`` policy, ...) run on
    SciPy's backend exactly as before.
    """
    global _registered
    with _reg_lock:
        if not _registered:
            scipy.fft.register_backend(_installed)
            _registered = True
        _installed.enabled = True


def unregister() -> None:
    """Hand ``scipy.fft`` back to SciPy's backend.

    uarray has no public call that removes one registered backend (clearing
    the domain would also drop other libraries' backends), so the backend
    stays in SciPy's list and answers ``NotImplemented`` to every call, which
    SciPy's own backend then handles.
    """
    with _reg_lock:
        _installed.enabled = False


def registered() -> bool:
    """Whether ``scipy.fft`` currently routes through SciMetal."""
    with _reg_lock:
        return _installed.enabled
