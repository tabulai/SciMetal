#pragma once
// Savitzky–Golay filtering of contiguous lines on the CPU: the FIR filter and
// what is written at the two ends of a line, in one parallel pass.
#include "ndimage/filters.hpp"

#include <cstddef>
#include <cstdint>

namespace sm::detail::signal {

struct SavgolFilter {
    size_t window = 0;
    const double* weights = nullptr;  // out[i] = sum of weights[j] * x[i - before + j]
    size_t before = 0;
    ndimage::Symmetry symmetry = ndimage::Symmetry::none;
    // The first and last window / 2 outputs of a line as linear maps of its
    // first and last `window` samples (rows of `window` weights each). Without
    // them the line is extended by `mode`, an sm_ndimage_mode.
    const double* left = nullptr;
    const double* right = nullptr;
    uint32_t mode = 0;
    double cval = 0.0;
};

// Lines shorter than this are left to the general filter.
inline uint64_t savgol_shortest_line(size_t window) noexcept { return window * 4 > 256 ? window * 4 : 256; }

// Filters `lines` lines of `length` samples. The filter runs in double
// precision with exactly the rounded operations of the ndimage CPU pass, so its
// results are SciPy's; so do ends made by extension. Fitted ends are
// accumulated in double precision. False if a fitted value is not finite.
template<class T>
bool savgol_exact(const SavgolFilter&, const T* in, T* out, uint64_t lines, uint64_t length);

// The same with the filter in single precision, for symmetric or antisymmetric
// weights. False, with `out` unspecified, for data on which that would lose
// accuracy: non-finite results, magnitudes near the ends of the float32 range,
// and results that are small against the products they are sums of.
template<class T>
bool savgol_single(const SavgolFilter&, const T* in, T* out, uint64_t lines, uint64_t length);

} // namespace sm::detail::signal
