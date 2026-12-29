#pragma once
// Shared dense N-D correlation primitive (CPU + Metal GPU).
// Used by both `ndimage` (correlate / convolve) and `signal` (direct N-D / 2-D).
#include "sm_array.h"
#include "core/array.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sm::detail::gpu {
class Batch;
}

namespace sm::detail::dense_correlate {

enum class AccumMode : uint32_t {
    Double = 0,     // SciPy ndimage (_NI_Correlate) & signal strict CPU
    InputDtype = 1, // float32 / complex64 accumulates in float32
};

// Boundary mode codes matching sm_ndimage_mode.
enum Mode : uint32_t {
    Nearest = 0,
    Wrap = 1,
    Reflect = 2,
    Mirror = 3,
    Constant = 4,
};

struct StencilSpec {
    array::Shape in_shape;
    array::Shape out_shape;          // == in_shape for ndimage; valid/same/full for signal
    uint32_t in_dtype = 0;           // SM_FLOAT32, SM_FLOAT64, SM_COMPLEX64, SM_COMPLEX128
    uint32_t out_dtype = 0;          // SM_FLOAT32, SM_FLOAT64, SM_COMPLEX64, SM_COMPLEX128
    uint32_t mode[SM_MAX_NDIM] = {}; // per-axis Mode
    double cval_real = 0.0;
    double cval_imag = 0.0;
    AccumMode cpu_accum = AccumMode::Double;
    bool prune_zeros = true;         // true for ndimage (|w| > DBL_EPSILON), false for signal
    bool omit_oob = false;           // true for 1-D numpy-style signal convolve/correlate (skip OOB instead of cval * w)
    uint32_t wshape[SM_MAX_NDIM] = {};
    int64_t start[SM_MAX_NDIM] = {}; // input coord for tap 0 at out coord 0
    uint32_t weights_dtype = SM_FLOAT64; // SM_FLOAT32, SM_FLOAT64, SM_COMPLEX64, SM_COMPLEX128
    const void* weights = nullptr;   // C row-major product(wshape) weights

    void set_mode(uint32_t single_mode) noexcept {
        for (uint32_t d = 0; d < SM_MAX_NDIM; ++d) mode[d] = single_mode;
    }
};

struct Tap {
    int64_t coord[SM_MAX_NDIM] = {}; // = w_coord[ax] + start[ax]
    int64_t linear_offset = 0;       // sum_ax coord[ax] * in_stride[ax]
    double weight_re_f64 = 0.0;
    double weight_im_f64 = 0.0;
    float weight_re_f32 = 0.0f;
    float weight_im_f32 = 0.0f;
};

struct TapTable {
    std::vector<Tap> taps;
    int64_t interior_lo[SM_MAX_NDIM] = {}; // min out coord where all taps are in [0, in_dim)
    int64_t interior_hi[SM_MAX_NDIM] = {}; // max+1 out coord where all taps are in [0, in_dim)
    bool has_interior = false;
    bool all_interior = false;
    bool is_complex_weights = false;
    bool weights_overflow_f32 = false;
};

TapTable build_taps(const StencilSpec& spec);

// The element extension position `position` of a line repeats, or -1 for the constant.
inline int64_t extend(int64_t position, int64_t length, uint32_t mode) noexcept {
    if (position >= 0 && position < length) return position;
    switch (mode) {
    case Nearest:
        return position < 0 ? 0 : length - 1;
    case Wrap: {
        if (position >= -length && position < 0) return position + length;
        if (position >= length && position < 2 * length) return position - length;
        const int64_t m = position % length;
        return m < 0 ? m + length : m;
    }
    case Reflect: {
        if (position >= -length && position < 0) return -1 - position;
        if (position >= length && position < 2 * length) return 2 * length - 1 - position;
        const int64_t period = 2 * length;
        int64_t m = position % period;
        if (m < 0) m += period;
        return m < length ? m : period - 1 - m;
    }
    case Mirror: {
        if (length == 1) return 0;
        if (position > -length && position < 0) return -position;
        if (position >= length && position <= 2 * length - 2) return 2 * length - 2 - position;
        const int64_t period = 2 * length - 2;
        int64_t m = position % period;
        if (m < 0) m += period;
        return m < length ? m : period - m;
    }
    default:
        return -1;
    }
}

// Vectorized engine for real data that keeps a block of sums in registers over
// all taps (dense_correlate_blocks.cpp). Same results as the general engine;
// false, with nothing written, when it leaves the case to that engine.
bool run_blocks(const StencilSpec& spec, const TapTable& taps, const void* input, void* output);
// Evaluates exact double-precision output rows [row_begin, row_end) of a 2-D dense real correlation.
bool run_blocks_rows(const StencilSpec& spec, const TapTable& taps, const void* input, void* output,
                     uint64_t row_begin, uint64_t row_end);
// Fast single-precision CPU NEON 2-row fused engine evaluating output rows [row_begin, row_end)
// of a 2-D dense real correlation in exact GPU raster FMA order (from -0.0f, FTZ).
// Direct typed loads/stores with optional ConvertReport tracking; returns false if unsupported.
bool run_single_rows(const StencilSpec& spec, const TapTable& taps, const void* input, void* output,
                     uint64_t row_begin, uint64_t row_end, array::ConvertReport* report);
// The FIR order of run_scipy_fir. Every lane calls enter_lane first. Throws
// SM_ENOTSUP when a result is not finite.
bool run_fir_blocks(const StencilSpec& spec, const void* input, void* output, bool correlate, void (*enter_lane)());

// CPU engine: threaded across P-cores, vectorized across innermost axis.
BufferPtr run_cpu(sm_context* ctx, const StencilSpec& spec, const TapTable& taps, const void* input);

// The verified SciPy arm64 FIR reduction for real 2-D convolution or correlation with a float32 or
// float64 result; both inputs may have any real dtype. spec.weights stores the original (unreversed) kernel.
BufferPtr run_scipy_fir(sm_context* ctx, const StencilSpec& spec, const void* input, bool correlate);

// GPU engine support & execution.
bool gpu_supports(const StencilSpec& spec, const TapTable& taps) noexcept;

// Encodes dense correlation from `single_input` into `output_buf` inside caller's `batch`.
// Returns the device tap-table BufferPtr that the caller must keep alive until `batch.commit_and_wait()`.
BufferPtr encode_gpu(sm_context* ctx, gpu::Batch& batch, const StencilSpec& spec,
                     const TapTable& taps, const sm_buffer* single_input, const sm_buffer* output_buf);

// Full standalone GPU run with A5 overflow guard rails.
BufferPtr run_gpu(sm_context* ctx, const StencilSpec& spec, const TapTable& taps,
                  const sm_array& input, bool allow_cpu_fallback, std::string& overflow_reason);

// Strict bit-exact heterogeneous GPU+CPU 2-D dense engine (Engine A DF + FP64 fixup for
// float32/u8/i8/u16/i16; Engine B branchless exact FP64 for float64). Returns null if unsupported.
BufferPtr run_strict_gpu(sm_context* ctx, const StencilSpec& spec, const TapTable& taps, const sm_array& input);

} // namespace sm::detail::dense_correlate
