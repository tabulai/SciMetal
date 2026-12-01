# Voigt profile on Metal

This probe evaluates `scipy.special.voigt_profile(x, sigma, gamma)` on a local
Apple GPU. A thread computes one spectral sample. The Python caller accepts
broadcast inputs, packs strided or broadcast arrays as needed, and returns a
fresh NumPy result after the command completes. A scalar parameter occupies
four bytes in its Metal input buffer.

From the SciMetal checkout root, run

```sh
probes/candidate_voigt/build.sh
.venv/bin/python probes/candidate_voigt/run.py
```

Use `--check-only` for accuracy checks or `--repeats 7` to change the timing
sample count. For a programmatic call, instantiate `VoigtProbe` from `run.py`
and call `evaluate(x, sigma, gamma)`. It returns the result and the route.

## Numerical scope

The GPU handles the float32 loop for finite positions with magnitude at most
10⁸ and nonnegative widths that are zero or lie between 10⁻⁸ and 10⁸,
inclusive. Other dtypes, nonfinite or out-of-range elements, subnormal inputs
and Gaussian tails close to float32 underflow delegate the entire call to
SciPy. The probe supports NumPy broadcasting. Its signature has three input
arguments and creates its own output.

For positive widths, the kernel evaluates the real part of the Faddeeva
function. The central region uses Weideman's 24-term rational approximation.
Near the real axis, a Taylor expansion around the Gaussian real part
avoids cancellation in the wings. In the far field the kernel uses an
asymptotic expansion with ten correction terms. Zero-width cases use the
Gaussian or Cauchy formula directly. Two zero widths produce infinity at zero
and zero elsewhere. [Voigt definition and limits](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.voigt_profile.html) · [Weideman's paper](https://doi.org/10.1137/0731077) · [Asymptotic expansion](https://dlmf.nist.gov/7.12)

## Verification

The runner asserts the expected route, shape and dtype. GPU results must be
nonnegative, agree on infinities, reproduce reference zeros, and satisfy
relative error ≤ 5 × 10⁻⁵ on positive finite values. This tolerance is an
empirical acceptance criterion. The tests include a grid across approximation
boundaries, values near the real axis, 90,000 independently sampled positions
and widths spanning 16 orders of magnitude, and degenerate line shapes.

The fixed-width benchmarks evaluate positions in [−10, 10] with sigma = 1 and
gamma = 0.5. A second million-point workload broadcasts 1,024 positions across
1,024 linewidths. Timing includes Python dispatch, input packing and copies,
Metal allocation and synchronization, and the copy into a NumPy output.
Pipeline initialization occurs before the warm-up.
