"""Drop-in for ``scipy.signal``: native routes where they exist, SciPy otherwise.

Native: ``convolve``, ``correlate``, ``fftconvolve``, ``oaconvolve``,
``convolve2d``, ``correlate2d``, ``choose_conv_method``, ``savgol_filter``, and
``freqz_sos``.
"""
from .._fallback import install as _install
from ._filter_design import freqz_sos, savgol_filter
from ._signaltools import (
    choose_conv_method,
    convolve,
    convolve2d,
    correlate,
    correlate2d,
    fftconvolve,
    oaconvolve,
)

_install(globals(), "scipy.signal")
