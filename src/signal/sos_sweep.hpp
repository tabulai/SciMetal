#pragma once
// scipy.signal.freqz_sos on the CPU lanes in SciPy's own complex arithmetic:
// the same operations in the same order with the same roundings as NumPy's
// loops, so a response is the one SciPy returns, not an approximation of it,
// and needs none of the conditioning guards of the single-precision kernel.
#include <cstdint>

namespace sm::detail::signal {
struct SweepGrid {
    const void* points = nullptr; // frequencies in the sections' dtype, or null for the even grid
    double step = 0;              // even grid: point i is i * step radians
    double rate = 0;              // the sampling rate: radians = 2 pi * points[i] / rate
};

// Writes `count` frequencies and interleaved complex responses in the precision
// of T (float or double). Returns false when a response is not finite (SciPy
// then has warnings to raise as well) or the build has no NEON; the outputs are
// unspecified in that case.
template<class T>
bool sos_sweep(const T* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count,
               T* frequencies, T* response);
// The frequencies and exp(-i radians) alone, for the GPU kernel.
bool sos_phase(const SweepGrid& grid, uint64_t count, float* frequencies, float* phase);
} // namespace sm::detail::signal
