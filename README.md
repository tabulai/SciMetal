# SciMetal

[![PyPI version](https://img.shields.io/pypi/v/scimetal)](https://pypi.org/project/scimetal/)

SciMetal accelerates selected SciPy image, Fourier, signal, and special functions
on Apple Silicon. Its Python namespaces mirror SciPy. A call can use Metal, a
multithreaded Accelerate/NEON CPU engine, or SciPy itself. [Watch the launch video](launch-video/scimetal-launch.mp4)

## Install from PyPI

The wheel supports Apple Silicon Macs running macOS 15 or later with Python 3.11
or later. pip installs NumPy and SciPy as dependencies.

```sh
python -m pip install --upgrade scimetal
```

| Installation | Native `ndimage` functions | `fft` transforms | `signal` functions | `special` functions |
|---|---:|---:|---:|---:|
| [PyPI 0.1.5 wheel](https://pypi.org/project/scimetal/0.1.5/) | 30 | 12 | 9 | 1 |
| [PyPI 0.1.4 wheel](https://pypi.org/project/scimetal/0.1.4/) | 30 | 12 | 9 | 1 |
| [PyPI 0.1.3 wheel](https://pypi.org/project/scimetal/0.1.3/) | 30 | 12 | 9 | 1 |
| [PyPI 0.1.2 wheel](https://pypi.org/project/scimetal/0.1.2/) | 30 | 12 | 9 | 1 |
| [PyPI 0.1.1 wheel](https://pypi.org/project/scimetal/0.1.1/) | 28 | 12 | 7 | 0 |
| [PyPI 0.1.0 wheel](https://pypi.org/project/scimetal/0.1.0/) | 13 | 12 | 7 | 0 |

[Version 0.1.5](#new-in-015) fixes six image filter performance regressions from
0.1.4. Use `scimetal.accelerated()` to inspect your installation.

## Requirements

- Apple Silicon (`arm64`), macOS 15 or later
- Xcode with the Metal toolchain, CMake 3.24+, and Ninja for the source build and presets
- Python 3.11+, NumPy 2+, SciPy 1.15+

## Build, install, and verify

To install from source, run the following from this checkout with Python 3.11+
and the source-build tools listed above. The `test` extra installs pytest and Hypothesis.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ".[test]"
```

### CMake presets (`metal` and `cpu-only`)

```bash
cmake --preset metal && cmake --build --preset metal && ctest --preset metal --output-on-failure
cmake --preset cpu-only && cmake --build --preset cpu-only && ctest --preset cpu-only --output-on-failure
```

- The `metal` preset builds `.build/metal/libscimetal.dylib` with Metal GPU kernels and
  runs 31 native tests (including `_validated` runs under Metal API & shader validation).
- The `cpu-only` preset builds `.build/cpu-only/libscimetal.dylib` (`SM_ENABLE_METAL=OFF`)
  and runs 16 CPU-only native tests.

### Wheel build

```bash
MACOSX_DEPLOYMENT_TARGET=15.0 .venv/bin/python -m pip wheel . -w dist --no-deps
```

This builds `dist/scimetal-<version>-py3-none-macosx_15_0_arm64.whl` bundling
`libscimetal.dylib`.

### Publish a release

Update the version in `pyproject.toml`, `python/scimetal/__init__.py`, and
`CMakeLists.txt` and merge the version bump into `main`. Push a matching tag
such as `v0.2.0`. The [release workflow](.github/workflows/publish-pypi.yml)
builds and tests the Apple Silicon wheel, then uploads it to PyPI using
Trusted Publishing. A manual run in GitHub Actions builds and tests the wheel
without publishing it.

### Run the test suites

```bash
./tools/check.sh           # C++ CTests (metal + cpu-only) and Python suites for both builds
.venv/bin/python -m pip install "scikit-build-core>=0.11"  # --wheel uses the active build backend
./tools/check.sh --wheel   # also builds and tests a fresh-venv wheel install
```

Run SciPy's own test suites through the oracle directly:

```bash
PYTHONPATH=python:tests/oracle .venv/bin/python -m pytest -p scimetal_oracle --pyargs scipy.ndimage.tests.test_filters -q
PYTHONPATH=python:tests/oracle .venv/bin/python -m pytest -p scimetal_oracle --pyargs scipy.ndimage.tests.test_morphology -q
PYTHONPATH=python:tests/oracle .venv/bin/python -m pytest -p scimetal_oracle --pyargs scipy.fft.tests.test_basic -q
PYTHONPATH=python:tests/oracle .venv/bin/python -m pytest -p scimetal_oracle --pyargs scipy.signal.tests.test_signaltools -k "Convolve or Correlate or choose_conv_method" -q
```

## Usage

```python
import numpy as np
import scipy.fft
import scimetal
import scimetal.ndimage as ndimage          # drop-in replacement for scipy.ndimage
import scimetal.fft as mfft                 # drop-in replacement for scipy.fft

# Inspect coverage, then check the engine used for a particular call.
native_filters = scimetal.accelerated()["ndimage"]
image = np.random.default_rng(0).standard_normal((2048, 2048), dtype=np.float32)
smoothed = ndimage.gaussian_filter(image, 3.0)
print(scimetal.explain())

if "median_filter" in native_filters:
    denoised = ndimage.median_filter(image, size=7)
    print(scimetal.last_route().engine)     # gpu, cpu, or scipy

# Keep double-precision computation for a float64 image.
with scimetal.precision("strict"):
    smoothed64 = ndimage.gaussian_filter(image.astype(np.float64), 3.0)

# Prepare the real 2-D transform and use SciMetal as a scipy.fft backend.
mfft.prepare(image.shape, image.dtype, kind="rfft2")
mfft.register()
spectrum = scipy.fft.rfft2(image)
mfft.unregister()
```

`explain()` and `last_route()` describe the most recent call to a registered function
in the current context. Functions exposed directly from SciPy leave that record unchanged.
`precision(...)` and `device(...)` apply within a `with` block in the current thread or
task. The setters `set_precision`, `set_device`, and `set_small_inputs` change process-wide defaults.

## New in 0.1.5

SciMetal adjusts how the CPU and Metal share work for Gaussian Laplacian,
Prewitt and Laplacian filters. It keeps smaller 7×7 double-precision medians
on the CPU and reduces the comparisons needed for 5×5 quartiles.

All six affected cases ran faster than the published 0.1.4 wheel on an M1 Ultra.
The median speedup was **1.30×** across these cases. The table shows warm median
latency with NumPy inputs and automatic routing.

| Filter and input | Mode | 0.1.4 | 0.1.5 candidate |
|---|---|---:|---:|
| `gaussian_laplace` 4096², σ=3 (`float64`) | strict | 8.424 ms | 6.504 ms |
| `prewitt` 4096² (`float32`) | fast | 0.921 ms | 0.649 ms |
| `laplace` 4096² (`float32`) | fast | 1.148 ms | 0.748 ms |
| `median_filter` 1024², 7×7 (`float64`) | strict | 0.673 ms | 0.566 ms |
| `percentile_filter` 1024², 25th percentile, 5×5 (`float64`) | fast | 0.370 ms | 0.285 ms |
| `percentile_filter` 1024², 25th percentile, 5×5 (`float64`) | strict | 0.362 ms | 0.280 ms |

The [measurements](bench/results/m1-ultra/image-filters-v0.1.4.csv) compare the
0.1.4 wheel with a local build of [PR #12](https://github.com/tabulai/SciMetal/pull/12)
using SciPy 1.18.1. The six cases each ran in 36 interleaved blocks over three
runs. In a separate sweep of 164 workloads, the median speedup was 1.004×
in fast mode and 1.000× in strict mode. All 328 outputs matched 0.1.4 byte for byte. Performance
depends on hardware, input shape, dtype and whether the input is already in
shared memory.

## New in 0.1.4

SciMetal 0.1.4 uses faster NEON and Metal kernels and adjusts when image filters
switch to the GPU. Strict Savitzky–Golay filtering checks the installed SciPy's
edge rounding. This release also fixes in-place FFT aliasing and ensures that
changes to Python's warning filters take effect for `PrecisionWarning`.
Synchronous GPU calls now wait for Metal completion by default. The experimental
`SCIMETAL_GPU_SYNC=gate` setting can expose stale results on virtualized GPUs.

On an M1 Ultra with SciPy 1.18.1, the median speedup over 0.1.3 across 164 warm
workloads was **1.12× in fast mode** and **1.24× in strict mode** with automatic
routing. A subset of 81 strict workloads using the CPU policy showed a **1.14×**
median speedup. Hardware, shape and dtype affect the results.

| Strict mode, automatic routing | 0.1.3 | 0.1.4 |
|---|---:|---:|
| `median_filter` 1024², 3×3 (`float64`) | 0.182 ms | 0.101 ms |
| `median_filter` 4096², 5×5 (`float64`) | 5.290 ms | 2.848 ms |
| `savgol_filter` 4096², window 31 (`float32`) | 8.119 ms | 5.183 ms |
| `fftconvolve` 4096² × 4096² (`float64`) | 189.8 ms | 47.5 ms |

Of the 164 strict outputs, 158 matched 0.1.3 byte for byte. Six signal
convolution and correlation cases differed in rounding. The
[release measurements](bench/results/m1-ultra/v0.1.4-vs-v0.1.3.csv) use the
final synchronization defaults. Two local Release builds ran in alternating
order over six blocks after warmup. Each speedup divides the 0.1.3 median
call time by the 0.1.4 median for the same workload.

## New in 0.1.3

Across 164 warm workloads on an M1 Ultra, the median speedup over 0.1.2 was
**2.14× in fast mode** and **2.92× in strict mode**. All 164 strict outputs matched
0.1.2 byte for byte. The [release validation](https://github.com/tabulai/SciMetal/pull/10)
used automatic routing, including the CPU, Metal and threaded SciPy paths.

The table shows selected median times from a separate run during development
on an M1 Ultra (16 performance cores, 64-core GPU, macOS 26.5.1, SciPy 1.18.1).
The two builds ran in alternating bursts with other work on the machine.

| Workload | 0.1.2 `fast` | 0.1.3 `fast` | 0.1.2 `strict` | 0.1.3 `strict` |
|---|---:|---:|---:|---:|
| `gaussian_filter` 4096², σ=3 (`float64`) | 3.40 ms | 1.83 ms (1.9×) | 7.34 ms | 3.95 ms (1.9×) |
| `gaussian_laplace` 4096², σ=3 (`float64`) | 6.01 ms | 2.65 ms (2.3×) | 14.8 ms | 7.67 ms (1.9×) |
| `sobel` 4096² (`float64`) | 2.13 ms | 1.46 ms (1.5×) | 4.17 ms | 1.44 ms (2.9×) |
| `sobel` 1024² (`float64`) | 0.85 ms | 0.11 ms (8.0×) | 0.50 ms | 0.10 ms (4.9×) |
| `minimum_filter` 4096², size 15 (`uint8`) | 3.81 ms | 0.27 ms (14×) | 5.59 ms | 0.24 ms (23×) |
| `median_filter` 4096², 5×5 (`float64`) | 3.00 ms | 1.37 ms (2.2×) | 405 ms | 5.39 ms (75×) |
| `percentile_filter` 4096², p=25, 5×5 (`float64`) | 16.2 ms | 1.32 ms (12×) | 401 ms | 6.27 ms (64×) |
| `median_filter` 256³, 3×3×3 (`float32`) | 21.2 ms | 1.46 ms (15×) | 445 ms | 4.41 ms (101×) |
| `grey_opening` 4096², size 15 (`float64`) | 3.76 ms | 1.83 ms (2.1×) | 13.4 ms | 4.60 ms (2.9×) |
| `distance_transform_edt` 2048², solid square | 6.05 ms | 0.42 ms (14×) | 6.07 ms | 0.36 ms (17×) |
| `label` 2048², random mask | 0.72 ms | 0.26 ms (2.7×) | 0.95 ms | 0.25 ms (3.7×) |
| `fft2` 4096² (`complex128`) | 6.32 ms | 3.18 ms (2.0×) | 206 ms | 17.9 ms (11×) |
| `fft` 4096 × 4096 (`complex64`) | 2.00 ms | 1.62 ms (1.2×) | 1.96 ms | 1.59 ms (1.2×) |
| `fftconvolve` 4096² × 4096² (`float64`) | 24.1 ms | 8.44 ms (2.9×) | 174 ms | 173 ms (1.0×) |
| `convolve` 2^24 × 1025 (`float64`) | 3.85 ms | 1.67 ms (2.3×) | 134 ms | 129 ms (1.0×) |
| `savgol_filter` 4096², window 31 (`float32`) | 8.91 ms | 1.15 ms (7.8×) | 115 ms | 8.18 ms (14×) |
| `freqz_sos` 24 sections × 65,536 | 1.51 ms | 0.18 ms (8.2×) | 22.0 ms | 0.18 ms (119×) |
| `voigt_profile` 2^20 (`float32`) | 0.55 ms | 0.080 ms (6.9×) | 61.9 ms | 4.34 ms (14×) |

The GPU raises its clock when one call follows another without a pause. In such loops 0.1.2 is
quicker as well, and the gains on large arrays are smaller: `gaussian_filter` 1.4×, `sobel` 1.3×
and `median_filter` 5×5 1.6× at 4096² (`float64`), `fft2` 1.4× (`complex64`: 1.1×).

What gains least: single-precision transforms, linear filters on volumes of more than about 160³
samples, one-dimensional minima and maxima of large `float64` images, and strict FFT convolutions,
which SciPy computes. A few calls are slower than in 0.1.2, mostly because they are computed in
double precision now: moving averages over some volumes (up to 1.3×), a minimum or maximum along
the rows of a `float64` image that holds a single NaN (up to 1.5×), and minima of colour images
with NaNs whose window is longer than the colour axis (2×).

New helpers:

- `scimetal.asarray(x)` copies an array into memory that the CPU and the GPU share. Calls read
  such arrays where they are, as they do the results of earlier calls: worthwhile for an image
  that several filters start from.
- `scimetal.batch_map(function, items, workers=4)` yields `function(item)` for many arrays, with
  several calls overlapping.
- `scimetal.warm_up()` starts Metal in the background, which otherwise takes the first call 50 to
  100 ms. Not for programs that `fork()` afterwards.

What to know:

- The engine is chosen per call by the times expected of the CPU and the GPU. More `fast` calls
  than before run on the cores, many of them in double precision; `last_route()` tells.
  `float32` images may in turn be filtered in single precision at smaller sizes than before.
- Rank filters and footprints of a new shape get a GPU kernel compiled for them in the
  background. Until it is ready, 0.1 to 0.6 s the first time, the engines that are there answer,
  with the same results. (On a GPU chosen with `set_device("gpu")`, subnormal numbers may count
  as zero until then.)
- NaNs, infinities and zeros of both signs: `strict` calls and small `fast` calls follow SciPy
  bit for bit, except that a zero may have another sign in small `fast` rank filters of
  one-dimensional arrays. Large `fast` calls on floating-point arrays, those that 0.1.2 sent to
  the GPU, follow the GPU's conventions: a zero may have either sign where a window holds both;
  NaN ranks above every number in rank, median and percentile filters, as in `numpy.sort`; a
  minimum or maximum is NaN if the first sample of the window is, taken axis by axis for
  rectangular windows, and passes over NaNs elsewhere.
- One call keeps up to 16 cores busy. Linear and rank filters leave more to the GPU while other
  threads or processes want the cores. If many of them filter large arrays at the same time,
  `scimetal.set_device("gpu")` gives the highest total throughput.
- `SCIMETAL_ADOPT=1` (experimental) lets repeated calls on one array read it in place. The
  array cannot be resized then, and a repeated call may differ from the first in the last digits.

## New in 0.1.2

| Public SciMetal function | Native workload |
|---|---|
| `ndimage.distance_transform_edt` | Exact float64 distances for 2-D Boolean or uint8 masks with unit spacing, computed on the CPU's performance cores. `device("gpu")` selects the Metal kernels. |
| `ndimage.label` | Four-connected components on C-contiguous 2-D Boolean or uint8 masks. Returns the same int32 labels and component count as SciPy. Runs on the performance cores, or on Metal for very long masks with fewer than 64 columns. |
| `signal.savgol_filter` | Smoothing and derivatives of float32 or float64 signals with the native 1-D filter. For `mode="interp"`, strict precision checks the cached polynomial fit against the installed SciPy. If rounding differs, SciPy fits the two edge windows. |
| `signal.freqz_sos` | Dense frequency sweeps of up to 128 real float32 or float64 second-order sections. The CPU engine repeats NumPy's sequence of rounded operations, so results equal SciPy's under every policy; it checks this against the installed SciPy on first use. `set_device("gpu")` selects a single-precision Metal kernel. Non-finite responses go through SciPy. |
| `special.voigt_profile` | Broadcast float32 or float64 positions and line widths. In fast and refined precision, float32 lines of fixed widths can use CPU interpolation and large float32 grids can run on Metal. With automatic routing, fast precision can also approximate fixed-width float64 profiles from 1,024 elements. Use strict precision for the exact CPU path. Ufunc options such as `out=` and `where=` go through SciPy. |

Use the usual SciPy arguments and inspect `scimetal.explain()` after a call to
see the engine selected for that input. For example, requesting nearest-site
indices or anisotropic spacing with `distance_transform_edt` selects SciPy.
For positive normal float32 Voigt outputs, the largest relative difference
observed against SciPy on the tested line-center, tail, and transition grids
was 1.71 × 10⁻⁵ on Metal and 4.0 × 10⁻⁷ on the CPU. [Numerical method and test inputs](probes/candidate_voigt/README.md)

`scimetal.special.voigt_profile` is a Python callable exposing the underlying
SciPy ufunc's methods and metadata. Code requiring a `numpy.ufunc` object can
use `scipy.special.voigt_profile`.

To time all five public calls against SciPy on your Mac, run
`.venv/bin/python bench/segmentation_signal_voigt.py` after building the Metal
preset. On the M1 Ultra with SciPy 1.18.1, the median times of version 0.1.2 over five
warm calls were 1.84 ms for a 2048² random-mask distance transform (10.73 ms for a
solid square), 1.30 ms for labeling the same random mask, and 0.73 ms for
1,048,576 fixed-width Voigt samples. A batch of 64 × 65,536 samples with a
31-point cubic Savitzky–Golay filter took 1.63 ms on the native CPU route.
A 24-section frequency response at 65,536 frequencies took 2.08 ms on Metal.
[Timings, SciPy baselines, and routes](bench/results/m1-ultra/segmentation_signal_voigt.json)

If an older CMake build directory cached the previous family list,
run `cmake --preset metal -U SM_FAMILIES` before rebuilding to pick up
`special`.

## Native coverage in 0.1.1

- **`ndimage`** (28 filters):
  - Linear & derivative filters (13): `convolve1d`, `correlate1d`, `gaussian_filter1d`,
    `gaussian_filter`, `uniform_filter1d`, `uniform_filter`, `prewitt`, `sobel`,
    `convolve`, `correlate`, `laplace`, `gaussian_laplace`,
    `gaussian_gradient_magnitude`
  - Min/max, rank/median, and grayscale morphology (15): `minimum_filter1d`,
    `maximum_filter1d`, `minimum_filter`, `maximum_filter`, `rank_filter`,
    `median_filter`, `percentile_filter`, `grey_erosion`, `grey_dilation`,
    `grey_opening`, `grey_closing`, `morphological_gradient`,
    `morphological_laplace`, `white_tophat`, `black_tophat`
  - Native routes cover `float32`, `float64`, `bool`, signed and unsigned integers up
    to 64 bits, and cross-dtype `output=` for supported calls. The route depends on the
    function, input shape, dtype, and arguments.
    SciPy runs the derivative callbacks for `generic_laplace` and `generic_gradient_magnitude`.
- **`fft`** (12 transforms + backend + `prepare`): `fft`, `ifft`, `rfft`, `irfft`,
  `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, plus
  `scimetal.fft.register()` / `unregister()` and `scimetal.fft.prepare()`.
- **`signal`** (7 functions): `choose_conv_method`, `convolve`, `convolve2d`,
  `correlate`, `correlate2d`, `fftconvolve`, `oaconvolve`.

## Precision policies and guard rails

- **`fast` (default)**: computes float64 and representable (`|x| < 2^24`) integer/bool
  inputs in single precision (`float32`/`complex64`) on the Metal GPU when above the
  cost crossover, widening outputs to the target dtype (~6–7 significant digits on floats).
  Emits a one-time `scimetal.PrecisionWarning` when narrowing a double-precision input;
  silence with `warnings.filterwarnings("ignore", category=scimetal.PrecisionWarning)`.
  The linear `ndimage` filters (`gaussian_filter`, `uniform_filter`, `correlate1d`, `sobel`,
  `laplace` and their relatives) divide the rows of an array between the GPU and the
  performance cores, or leave a medium-sized array to the cores alone. `last_route()` then
  reports `engine="cpu"` with `compute_dtype="float32"`. The result is the same bit for bit,
  however the rows were divided. Smaller arrays are computed in double precision: for a Gaussian
  of sigma 3 below about 512 × 512, or 1500 × 1500 for `float64`, 32- and 64-bit integer input
  and for results of an integer type. So are arrays of any size if all values are too small for
  the digits of single precision (below about 1e-28; about 1e-12 for
  `gaussian_gradient_magnitude`, which squares them).
- **`refined`**: single-precision compute plus a double-precision correction where one
  exists; otherwise behaves as `fast`.
- **`strict`** keeps double-precision arithmetic on the CPU. Automatic routing
  can use Metal for exact rank and min/max selection on float64 arrays by
  comparing integer keys. For compact 2-D windows the crossover depends on
  the filter, input dtype and image size. `signal.convolve2d` and
  `signal.correlate2d` can use the native CPU engine for real NumPy inputs with a
  `float32` or `float64` result, integer images with a floating-point kernel
  included. SciMetal recognizes the FIR binaries from
  all 12 official SciPy 1.18.1 macOS arm64 wheels, including free-threaded
  CPython builds. SciMetal requires macOS 15 or later.
  Unverified builds, unsupported arguments, nondefault floating-point settings,
  and nonfinite results go through SciPy. Double-precision FFTs respect explicit
  worker settings. When `workers` is unset, SciMetal can parallelize large transforms
  on SciPy. Set `SCIMETAL_FFT_THREADED_FALLBACK=0` to disable automatic threading.
  Large signal FFT convolutions can delegate to multithreaded SciPy.
  [SciPy 1.18.1 release files](https://pypi.org/project/scipy/1.18.1/#files)
- **Guard rails (`auto` re-routing / forced `gpu` decline)**:
  - Double-precision inputs and predicted filter gains outside the GPU's supported
    range can reroute to the native CPU engine or SciPy with a reason in `last_route()`.
    Native `ndimage` filters also reroute when the largest finite input magnitude is
    nonzero and below the smallest normal float32 value.
  - For 32/64-bit integer inputs containing `|x| >= 2^24`, `ndimage` uses the native
    CPU engine or SciPy, and FFTs delegate to SciPy before converting the input.
    Forced `device("gpu")` calls that hit these guards delegate to SciPy.

## Benchmarks and accuracy (Apple M1 Ultra, 16 P-cores, 64-core GPU, 128 GB)

### Wide windows and thin images

These warm median times were measured with automatic device selection at `c10810c`
on macOS 26.5.1 with SciPy 1.18.1 and NumPy 2.5.5. On a 65,536-sample signal,
the shorter median window ran on Metal. The wider window used a CPU algorithm that
updates the ordered window as samples enter and leave.

| Workload (`float32`) | SciPy | SciMetal `fast` | Engine | Speedup |
|---|---:|---:|---|---:|
| `median_filter`, 65,536 samples, size 31 | 1.64 ms | 0.598 ms | Metal | 2.7× |
| `median_filter`, 65,536 samples, size 1023 | 2.90 ms | 0.871 ms | CPU | 3.3× |
| `median_filter`, 1 × 16,384, 15 × 15 disk | 24.20 ms | 1.746 ms | CPU | 13.9× |
| `maximum_filter1d`, 4096 × 4, size 511 along the last axis | 6.16 ms | 0.079 ms | CPU | 78.0× |

Both `fast` and `strict` matched SciPy byte-for-byte on all eight inputs in this
run. To repeat the comparison, build the `metal` CMake preset above, then run the
benchmark from the checkout root.

```sh
.venv/bin/python bench/ndimage_morphology.py --routing
```

### Large images, FFTs, and convolutions

The archived measurements below used the same machine and library versions. For
FFTs and threaded signal calls, paired SciPy timings show one and 16 workers. For
image filters with two dtypes, paired timings follow the dtype order in the workload
column. [Benchmark results](bench/results/m1-ultra/)

| Family | Workload | SciPy | `fast` (GPU) | Speedup | `strict` (CPU) | Error / Scale |
|---|---|---|---|---|---|---|
| `ndimage` | `gaussian_filter` 4096², σ=3 (`float64`) | 390.7 ms | 3.70 ms | **105.6×** | 7.20 ms (**54.3×**, bit-identical) | 2.0e-07 |
| `ndimage` | `gaussian_filter` 4096², σ=3 (`uint8`) | 308.5 ms | 4.79 ms | **64.5×** | 7.95 ms (**38.8×**, bit-identical) | 5.1e-03 |
| `ndimage` | `gaussian_filter` 4096², σ=3 (`uint16`) | 320.0 ms | 4.59 ms | **69.7×** | 7.65 ms (**41.8×**, bit-identical) | 2.0e-05 |
| `ndimage` | `gaussian_laplace` 4096², σ=3 (`float64`) | 771.1 ms | 4.00 ms | **192.8×** | 14.62 ms (**52.7×**, bit-identical) | 1.4e-06 |
| `ndimage` | `correlate` 4096², 5×5 dense (`float64`) | 275.3 ms | 3.44 ms | **79.9×** | 4.56 ms (**60.4×**, bit-identical) | 3.0e-07 |
| `ndimage` | `correlate` 4096², 5×5 dense (`uint8`) | 300.2 ms | 4.71 ms | **63.8×** | 11.12 ms (**27.0×**, bit-identical) | 4.1e-03 |
| `ndimage` | `median_filter` 4096², 3×3 (`float32` / `float64`) | 1605.0 / 1541.8 ms | 1.66 / 2.11 ms | **966.2× / 731.9×** | 81.54 / 82.36 ms (**19.7× / 18.7×**, bit-identical) | 0.0 / 3.5e-08 |
| `ndimage` | `median_filter` 4096², 5×5 (`float32` / `float64`) | 5420.4 / 5336.3 ms | 2.70 / 2.95 ms | **2,010.0× / 1,811.5×** | 411.44 / 414.99 ms (**13.2× / 12.9×**, bit-identical) | 0.0 / 3.6e-08 |
| `ndimage` | `median_filter` 4096², 7×7 (`float32` / `float64`) | 9834.7 / 9693.9 ms | 3.79 / 3.91 ms | **2,598.3× / 2,479.9×** | 604.86 / 603.19 ms (**16.3× / 16.1×**, bit-identical) | 0.0 / 3.7e-08 |
| `ndimage` | `median_filter` 256³, 3×3×3 (`float32` / `float64`) | 5804.6 / 5708.7 ms | 21.53 / 22.30 ms | **269.6× / 256.1×** | 457.19 / 445.68 ms (**12.7× / 12.8×**, bit-identical) | 0.0 / 3.6e-08 |
| `ndimage` | `percentile_filter` 4096², p=25, 5×5 (`float64`) | 4998.9 ms | 16.44 ms | **304.0×** | 426.07 ms (**11.7×**, bit-identical) | 3.8e-08 |
| `ndimage` | `minimum_filter` 4096², size=15 (`float64`) | 483.2 ms | 2.76 ms | **175.0×** | 6.68 ms (**72.3×**, bit-identical) | 4.7e-08 |
| `ndimage` | `maximum_filter` 4096², size=101 (`float64`) | 489.5 ms | 5.68 ms | **86.2×** | 10.33 ms (**47.4×**, bit-identical) | 3.4e-08 |
| `ndimage` | `maximum_filter` 4096², 5×5 disk (`float32`) | 596.7 ms | 2.37 ms | **252.1×** | 8.65 ms (**69.0×**, bit-identical) | 0.0 |
| `ndimage` | `grey_opening` 4096², size=15 (`float64`) | 907.9 ms | 3.07 ms | **295.9×** | 12.32 ms (**73.7×**, bit-identical) | 4.7e-08 |
| `ndimage` | `morphological_gradient` 4096², size=15 (`float64`) | 994.8 ms | 3.35 ms | **297.4×** | 12.59 ms (**79.0×**, bit-identical) | 1.9e-07 |
| `ndimage` | `white_tophat` 4096², size=15 (`float64` / `uint8`) | 921.2 / 635.3 ms | 3.30 / 4.73 ms | **278.8× / 134.2×** | 13.54 / 10.76 ms (**68.0× / 59.1×**, bit-identical) | 2.2e-07 / 0.0 |
| `ndimage` | `morphological_laplace` 4096², size=15 (`float64`) | 1020.8 ms | 3.31 ms | **308.4×** | 15.20 ms (**67.2×**, bit-identical) | 6.5e-07 |
| `fft` | `fft` 2^24 (`complex64`) | 206.1 / 21.6 ms | 5.35 ms | **38.5× / 4.0×** | SciPy | 4.2e-07 |
| `fft` | `fft` 2^24 (`complex128`) | 299.9 / 29.9 ms | 8.01 ms | **37.4× / 3.7×** | SciPy | 4.2e-07 |
| `fft` | `rfft` 2^22 (`float64`) | 47.8 / 9.0 ms | 2.19 ms | **21.9× / 4.1×** | SciPy | 1.2e-06 |
| `fft` | `fft` 1024×65536 (`complex128`) | 644.8 / 52.4 ms | 20.61 ms | **31.3× / 2.5×** | SciPy | 6.7e-07 |
| `signal` | `fftconvolve` 4096² × 4096² (`float64`) | 1393.9 / 176.6 ms | 25.21 ms | **55.3× / 7.0×** | SciPy | 1.3e-06 |
| `signal` | `convolve` 2^24 × 1025 (`float64`) | 518.7 / 129.4 ms | 3.97 ms | **130.7× / 32.6×** | SciPy (threaded) | 1.1e-06 |
| `signal` | `convolve2d` 4096² × 5² (`float64`) | 572.5 ms | 3.35 ms | **171.1×** | See below | 1.9e-07 |

A separate warm run of the same `convolve2d` workload on the M1 Ultra measured
**4.77 ms** for the verified strict CPU route and **588 ms** for SciPy. The outputs
were byte-identical.

For `correlate2d` with the same shapes and dtype, the strict CPU route measured
**5.34 ms** versus **588 ms** in SciPy (**110×**), with byte-identical output.
These medians are from five warm calls under a concurrent system load (one-minute
load average 5.29–5.43).

The saved morphology and rank/median measurements in
`bench/results/m1-ultra/ndimage_morphology.json` used full-precision inputs at a
one-minute load average of 4.95–5.60. The measured `float32`, `uint8`, and
`uint16` GPU results matched SciPy byte-for-byte. The original benchmark timed
the first SciPy call once when it took over 1.5 seconds.

## Provenance

- The Python package calls a versioned C ABI (`SM_ARRAY_ABI_VERSION` 3). [Array ABI header](include/sm_array.h)
- The runtime is derived from `metal-arrow`. [Runtime provenance](src/runtime/PROVENANCE.md)
- The FFT kernels include Apple MLX code under the MIT license. [FFT kernel provenance](third_party/mlx-kernels/PROVENANCE.md)
- Metal builds use Apple's C++ headers. [metal-cpp integration](third_party/metal-cpp/README.md#scimetal-integration)
- The design plan and early experiments document the engine choices. [Design plan](PLAN.md) · [Probe results](probes/README.md)
- Reference behaviour and oracle test suites verify against SciPy 1.18.1 (`arm64`).
