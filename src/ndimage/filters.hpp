#pragma once
// Separable N-D filters: the validated plan both engines execute.
//
// A pass sees the array as outer x length x inner: `length` positions along
// the filtered axis, `inner` elements between consecutive positions (the
// product of the later extents) and `outer` such blocks. Tap j of output
// position p reads extension position p - before + j.
#include "sm_ndimage.h"
#include "core/array.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace sm::detail::ndimage {
// How SciPy's NI_Correlate1D classifies odd-length weights (to DBL_EPSILON):
// it then sums centre tap first, pairs from the outermost inwards.
enum class Symmetry : int32_t { none = 0, even = 1, odd = -1 };

struct Pass {
    uint32_t kind = 0;   // sm_ndimage_pass_kind
    uint32_t mode = 0;   // sm_ndimage_mode
    double cval = 0.0;
    uint64_t size = 0;   // taps
    const double* weights = nullptr;  // caller's weights (correlate passes)
    Symmetry symmetry = Symmetry::none;
    uint64_t length = 0, inner = 0, outer = 0;
    uint64_t before = 0;  // size/2 + origin: extension positions read before the output position
    uint64_t after = 0;   // size - size/2 - 1 - origin
};

struct Plan {
    array::Shape shape;
    uint32_t dtype = 0;      // SM_FLOAT32 or SM_FLOAT64 (input)
    uint32_t out_dtype = 0;  // 0 (same as dtype), SM_FLOAT32 or SM_FLOAT64
    std::vector<Pass> passes;
};

struct CompositePlan {
    array::Shape shape;
    uint32_t in_dtype = 0;
    uint32_t out_dtype = 0;
    uint32_t combine_op = 0; // SM_NDIMAGE_COMBINE_SUM or SM_NDIMAGE_COMBINE_SQRT_SUM_SQ
    std::vector<std::vector<Pass>> chains;
};

// The line element an extension position outside [0, length) repeats, or -1
// for the constant. Matches SciPy's NI_ExtendLine for every window length,
// including windows longer than the line.
inline int64_t extend(int64_t position, int64_t length, uint32_t mode) noexcept {
    switch (mode) {
    case SM_NDIMAGE_NEAREST:
        return position < 0 ? 0 : length - 1;
    case SM_NDIMAGE_WRAP: {
        const int64_t m = position % length;
        return m < 0 ? m + length : m;
    }
    case SM_NDIMAGE_REFLECT: {
        const int64_t period = 2 * length;
        int64_t m = position % period;
        if (m < 0) m += period;
        return m < length ? m : period - 1 - m;
    }
    case SM_NDIMAGE_MIRROR: {
        if (length == 1) return 0;
        const int64_t period = 2 * length - 2;
        int64_t m = position % period;
        if (m < 0) m += period;
        return m < length ? m : period - m;
    }
    default:
        return -1;
    }
}

// These passes only convert the input through the SciPy line-buffer dtype.
inline bool minmax_identity(const Pass& pass) noexcept {
    return (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) &&
           (pass.size == 1 || (pass.length == 1 && pass.mode != SM_NDIMAGE_CONSTANT));
}

// A pass with the same samples in the window at every position, and no more than
// 2 * length + 1 positions if the window reaches past both ends everywhere. For
// filters that only ask which samples there are, not where or how often.
inline Pass shortened(Pass pass) noexcept {
    const uint64_t n = pass.length;
    if (!n || pass.size <= n) return pass;
    switch (pass.mode) {
    case SM_NDIMAGE_REFLECT: // repeats after 2 n positions
        if (pass.size >= 2 * n) pass.before = pass.after = n;
        break;
    case SM_NDIMAGE_MIRROR:
        if (n > 1 && pass.size >= 2 * n - 2) pass.before = pass.after = n - 1;
        break;
    case SM_NDIMAGE_WRAP:
        pass.before = n / 2, pass.after = n - 1 - n / 2;
        break;
    default: // one value beyond each end, the constant or the last sample
        pass.before = std::min(pass.before, n), pass.after = std::min(pass.after, n);
    }
    pass.size = pass.before + pass.after + 1;
    return pass;
}
// Whether that changes some window, and with it perhaps the sample it begins with.
inline bool shortens(const std::vector<Pass>& passes) noexcept {
    return std::any_of(passes.begin(), passes.end(), [](const Pass& pass) {
        const Pass less = shortened(pass);
        return (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) && (less.size != pass.size || less.before != pass.before);
    });
}

// True when a 1-D min/max pass is eligible for the 2-pass van Herk GPU path
// (window > 64, enough blocks for GPU occupancy, and extended buffer fits 32-bit indices).
inline bool gpu_minmax_use_vanherk(const Pass& pass) noexcept {
    if (pass.kind != SM_NDIMAGE_MINIMUM && pass.kind != SM_NDIMAGE_MAXIMUM) return false;
    if (pass.size <= 64) return false;
    const uint64_t ext_len = pass.length + pass.size - 1;
    if (ext_len > (uint64_t{1} << 29)) return false;
    uint64_t ext_elems = 0;
    if (sm_checked_mul(pass.outer, ext_len, &ext_elems) != SM_OK ||
        sm_checked_mul(ext_elems, pass.inner, &ext_elems) != SM_OK ||
        ext_elems > INT32_MAX) {
        return false;
    }
    const uint64_t blocks_per_line = (ext_len + pass.size - 1) / pass.size;
    uint64_t total_blocks = 0;
    if (sm_checked_mul(pass.outer * pass.inner, blocks_per_line, &total_blocks) != SM_OK) return false;
    return total_blocks >= 512;
}

// CPU engine: every pass in double precision on the performance cores. Minima and maxima
// `like_gpu` may give a zero of either sign where the window holds both, and in every pass
// the NaN that a window begins with, or else ignore NaNs; SciPy's have them in other places.
BufferPtr run_cpu(sm_context*, const Plan&, const void* input, bool like_gpu = false);
BufferPtr run_cpu_composite(sm_context*, const CompositePlan&, const void* input, bool like_gpu = false);

// Minimum and maximum passes in the array's own type (minmax_simd.cpp). They return
// false, with `output` undefined, for plans and data they leave to the passes above.
bool run_cpu_minmax(sm_context*, const Plan&, const void* input, void* output, bool like_gpu);
bool run_cpu_minmax_composite(sm_context*, const CompositePlan&, const void* input, void* output, bool like_gpu);
// One such pass over floating-point data with NaNs or zeros of both signs, in SciPy's order
// (minmax_exact.cpp). Its result replaces the output (sign 0), or is added to it (1) or
// subtracted from it (-1). False, with the output untouched if sign is not 0, for what it leaves.
bool run_cpu_minmax_exact(const Pass&, uint32_t dtype, const void* input, void* output, int sign);

// GPU engine: single precision, one command buffer. gpu_supports says whether
// the plan fits the kernels' 32-bit indexing and the single-buffer time budget.
// If the input range or filter gain rules out float32 execution: when
// `allow_cpu_fallback` is true (SM_EXECUTION_AUTO), returns null and writes the
// reason to `overflow_reason` before any GPU operation begins; when false
// (SM_EXECUTION_GPU), throws SM_ENOTSUP. A caller that passes `engine` allows
// the performance cores to take part of the work, or all of it, still in single
// precision (filters_cpu_fir.hpp): it is set to SM_EXECUTION_CPU if the GPU had
// no part in the result. `finite_only` refuses NaN and infinities as well (only
// NaN for minimum and maximum filters).
bool gpu_supports(const Plan&) noexcept;
bool gpu_supports_composite(const CompositePlan&) noexcept;
BufferPtr run_gpu(sm_context*, const Plan&, const sm_array& input, bool allow_cpu_fallback,
                  std::string& overflow_reason, bool dense_safe = false, uint32_t* engine = nullptr,
                  bool finite_only = false);
BufferPtr run_gpu_composite(sm_context*, const CompositePlan&, const sm_array& input, bool allow_cpu_fallback,
                            std::string& overflow_reason, uint32_t* engine = nullptr, bool finite_only = false);
} // namespace sm::detail::ndimage
