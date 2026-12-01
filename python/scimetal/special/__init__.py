"""Drop-in for scipy.special, with Metal evaluation of float32 Voigt profiles."""
from .._fallback import install as _install
from ._voigt import voigt_profile

_install(globals(), "scipy.special")
