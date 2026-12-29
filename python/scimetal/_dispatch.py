"""Routing of accelerated functions, with fall-through to stock SciPy.

An accelerated function is written as an implementation that either returns a
result (after calling ``record``) or raises ``NotAccelerated`` to say this call
is one it does not handle (unsupported arguments, a dtype with no native path,
an input too small to win). The wrapper then calls SciPy's own function with
the caller's arguments untouched, so behaviour never regresses.
"""
from __future__ import annotations

import contextvars
import dataclasses
import functools
import importlib
import inspect
import sys
import warnings

import numpy as np

__all__ = ["NotAccelerated", "PrecisionWarning", "Route", "accelerated", "counters", "explain",
           "last_route", "record", "registry", "warn_precision_once"]


class PrecisionWarning(UserWarning):
    """Emitted once by default when a double-precision input is computed in single precision."""


warnings.filterwarnings("once", category=PrecisionWarning, append=True)

_PRECISION_WARNING_MESSAGE = (
    "SciMetal computed a double-precision input in single precision. "
    "Use scimetal.set_precision('strict') for exact double-precision results, "
    "or silence this warning with "
    "warnings.filterwarnings('ignore', category=scimetal.PrecisionWarning)."
)


def _caller_stacklevel() -> int:
    try:
        frame = sys._getframe(1)
    except (AttributeError, ValueError):
        return 2
    level = 1
    while frame is not None:
        name = frame.f_globals.get("__name__") or ""
        if (name != "scimetal" and not name.startswith("scimetal.")
                and not name.startswith("scipy._lib") and not name.startswith("scipy.fft")):
            return level
        frame = frame.f_back
        level += 1
    return 2


_ONCE_KEY = (_PRECISION_WARNING_MESSAGE, PrecisionWarning)
_WARNINGS_CTX = getattr(warnings, "_warnings_context", None)
_warned_filters = None
_warned_version = -1
_warned_action = None
_warned_uses_once_registry = False
_warned_impl = None
_warned_showwarning = None
_warned_ctx = None


def _precision_warning_action() -> str | None:
    for action, msg, cat, mod, lineno in warnings.filters:
        if issubclass(PrecisionWarning, cat):
            if msg is None and mod is None and lineno == 0:
                return action
            return None
    return None


def warn_precision_once(input_dtype, compute_dtype: str) -> None:
    """Emit PrecisionWarning once when a float64/complex128 input runs in float32/complex64."""
    global _warned_filters, _warned_version, _warned_action
    global _warned_uses_once_registry, _warned_impl, _warned_showwarning, _warned_ctx
    if input_dtype is None or (compute_dtype != "float32" and compute_dtype != "complex64"):
        return
    dt = input_dtype if type(input_dtype) is np.dtype else np.dtype(input_dtype)
    if dt.char not in "dD":
        return
    cur_filters = warnings.filters
    cur_ver = getattr(warnings, "_filters_version", -2)
    cur_impl = getattr(warnings, "_showwarnmsg_impl", None)
    cur_show = warnings.showwarning
    cur_ctx = _WARNINGS_CTX.get(None) if _WARNINGS_CTX is not None else None
    if (cur_filters is _warned_filters and cur_ver == _warned_version
            and cur_impl is _warned_impl and cur_show is _warned_showwarning
            and cur_ctx is _warned_ctx):
        if _warned_action == "ignore":
            return
        if _warned_action == "once":
            if not _warned_uses_once_registry or _ONCE_KEY in warnings.onceregistry:
                return
    warnings.warn(_PRECISION_WARNING_MESSAGE, PrecisionWarning, stacklevel=_caller_stacklevel())
    action = _precision_warning_action()
    if action in ("once", "ignore"):
        _warned_filters = warnings.filters
        _warned_version = getattr(warnings, "_filters_version", -2)
        _warned_action = action
        _warned_uses_once_registry = (action == "once" and _ONCE_KEY in warnings.onceregistry)
        _warned_impl = getattr(warnings, "_showwarnmsg_impl", None)
        _warned_showwarning = warnings.showwarning
        _warned_ctx = _WARNINGS_CTX.get(None) if _WARNINGS_CTX is not None else None


class NotAccelerated(Exception):
    """Raised by a native route to hand the call to stock SciPy.

    ``run``, if given, makes SciPy's result in place of the plain call.
    """

    def __init__(self, reason: str, *, context=None, run=None, **overrides):
        super().__init__(reason)
        self.reason = reason
        self.context = context
        self.run = run
        self.overrides = overrides


@dataclasses.dataclass(frozen=True)
class Route:
    """How the most recent accelerated call ran."""

    function: str        # e.g. 'ndimage.gaussian_filter'
    engine: str          # 'gpu', 'cpu' or 'scipy' (fell through)
    compute_dtype: str   # dtype the arithmetic ran in, e.g. 'float32'
    policy: str          # precision policy in effect
    reason: str = ""     # why this route, or why it fell through

    def __str__(self) -> str:
        text = f"{self.function}: engine={self.engine}, computed in {self.compute_dtype}, policy={self.policy}"
        return f"{text} ({self.reason})" if self.reason else text


_last = contextvars.ContextVar("scimetal_last_route", default=None)
# namespace -> names with a native route, e.g. {'ndimage': {'gaussian_filter'}}
registry: dict[str, set[str]] = {}
# 'ndimage.gaussian_filter' -> [calls that ran natively, calls handed to SciPy]
counters: dict[str, list[int]] = {}


def record(route: Route) -> None:
    _last.set(route)


def last_route() -> Route | None:
    """The Route of the most recent accelerated call in this context, if any."""
    return _last.get()


def explain() -> str:
    """One line describing how the most recent accelerated call ran."""
    route = _last.get()
    return str(route) if route else "no accelerated call has run in this context"


def accelerated(qualified_name: str):
    """Register ``impl`` as the native route for ``scipy.<qualified_name>``."""
    namespace, _, name = qualified_name.rpartition(".")
    reference = getattr(importlib.import_module(f"scipy.{namespace}"), name)

    def decorate(impl):
        from ._config import get_precision

        tally = counters.setdefault(qualified_name, [0, 0])
        signature = inspect.signature(impl)

        @functools.wraps(reference)
        def wrapper(*args, **kwargs):
            try:
                result = impl(*args, **kwargs)
            except NotAccelerated as why:
                tally[1] += 1
                record(Route(qualified_name, "scipy", "as given", get_precision(), str(why)))
                if why.run is not None:
                    return why.run()
                ctx = (
                    why.context
                    if hasattr(why.context, "__enter__")
                    else (why.context() if callable(why.context) else why.context)
                )
                if why.overrides:
                    bound = signature.bind_partial(*args, **kwargs)
                    bound.arguments.update(why.overrides)
                    if ctx is not None:
                        with ctx:
                            return reference(*bound.args, **bound.kwargs)
                    return reference(*bound.args, **bound.kwargs)
                if ctx is not None:
                    with ctx:
                        return reference(*args, **kwargs)
                return reference(*args, **kwargs)
            tally[0] += 1
            return result

        # functools.wraps copied SciPy's module and qualified name; under those
        # pickle would find SciPy's own function, not this wrapper, and refuse it
        # (multiprocessing pickles the functions it is handed).
        wrapper.__module__, wrapper.__qualname__ = f"scimetal.{namespace}", name
        wrapper.__scimetal_native__ = impl
        registry.setdefault(namespace, set()).add(name)
        return wrapper

    return decorate
