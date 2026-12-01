# SciMetal

SciMetal accelerates selected SciPy image, Fourier, signal, and special functions
on Apple Silicon. Its SciPy-compatible namespaces can run a call on
the Metal GPU, on a multithreaded Accelerate/NEON CPU engine, or in SciPy.

## Install

The wheel supports Apple Silicon Macs running macOS 15 or later with Python
3.11 or later. pip installs NumPy and SciPy as dependencies.

```sh
python -m pip install --upgrade scimetal
```

## Native coverage

**SciMetal 0.1.2** provides native routes for 30 `ndimage` functions, 12 `fft`
transforms, 9 `signal` functions, and `special.voigt_profile`. This release adds
five functions.

- `ndimage.distance_transform_edt` computes exact distances for 2-D Boolean and uint8 masks with unit spacing.
- `ndimage.label` finds four-connected components in 2-D masks.
- `signal.savgol_filter` smooths signals and estimates derivatives with a Savitzky–Golay filter.
- `signal.freqz_sos` evaluates the frequency response of cascaded float32 second-order sections.
- `special.voigt_profile` evaluates broadcast float32 line profiles.

Use `scimetal.accelerated()` to list the registered functions and
`scimetal.explain()` after a call to see which engine handled your input.
[Coverage and benchmarks](https://github.com/tabulai/SciMetal/tree/v0.1.2#new-in-012)

## Usage

```python
import numpy as np
import scimetal
from scimetal.ndimage import median_filter

native_filters = scimetal.accelerated()["ndimage"]
print(native_filters)                     # Registered filters in this installation

image = np.random.default_rng(0).standard_normal((1024, 1024), dtype=np.float32)
denoised = median_filter(image, size=7)
print(scimetal.explain())                 # Engine and compute dtype for this call
```

The default `fast` policy can use single-precision GPU compute for
double-precision inputs. Use `with scimetal.precision("strict"):` to retain
double-precision computation. Under `strict`, supported `signal.convolve2d`
and `signal.correlate2d` calls use a bit-exact native CPU implementation with
the verified SciPy 1.18.1 Apple Silicon wheels. Other SciPy builds handle those
calls directly.
