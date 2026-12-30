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

## New in 0.1.4

SciMetal 0.1.4 speeds up image filtering, FFTs and signal processing with
updated NEON and Metal kernels. It adjusts when image filters switch to the
GPU and fixes strict Savitzky–Golay edge rounding on older SciPy versions.
Synchronous GPU calls now wait for Metal completion by default.

Across 164 warm workloads on an M1 Ultra with SciPy 1.18.1, automatic routing
gave a median speedup over 0.1.3 of **1.12× in fast mode** and **1.24× in strict
mode**. Six strict signal convolution and correlation results differed in
rounding from 0.1.3. Performance varies with hardware, array shape and dtype.

## Working with repeated calls

- `scimetal.asarray(x)` copies an array into shared CPU and GPU memory for repeated use.
- `scimetal.batch_map(function, items, workers=4)` overlaps calls and yields results in input order.
- `scimetal.warm_up()` starts Metal in the background while data loads. Avoid it if your program will call `fork()` later.

## Native coverage

SciMetal provides native routes for 30 `ndimage` functions, 12 `fft` transforms,
9 `signal` functions and `special.voigt_profile`.

Use `scimetal.accelerated()` to list the registered functions and
`scimetal.explain()` after a call to see which engine handled your input.
[Coverage and benchmarks](https://github.com/tabulai/SciMetal/tree/v0.1.4#new-in-014)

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
