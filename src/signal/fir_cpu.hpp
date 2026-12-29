#pragma once
// Direct 1-D and 2-D convolution / correlation of real arrays on the CPU.
#include <cstdint>

namespace sm::detail::signal {
struct Fir {
    int64_t input = 0;   // samples of x
    int64_t taps = 0;    // weights w
    int64_t start = 0;   // out[c] = sum over k of w[k] x[c + start + k], over the samples that exist
    int64_t outputs = 0;
};
// Every output is a chain of fused multiply-adds from +0 in the order of k,
// exactly as in dense_correlate::run_cpu with StencilSpec::omit_oob, so the
// results of the two are the same bits. T is float or double.
template <class T>
void run_fir(const Fir& fir, const T* x, const T* w, T* out);

struct Fir2D {
    int64_t in_h = 0, in_w = 0;
    int64_t out_h = 0, out_w = 0;
    int64_t kh = 0, kw = 0;
    int64_t start_y = 0, start_x = 0;
    uint32_t dense_mode = 4; // dense_correlate::Mode (Constant=4, Wrap=1, Reflect=2)
    double fillvalue = 0.0;
    bool correlate = false;
};

// Fast single-precision NEON 2-D direct correlation for a sub-range of output
// rows [row_begin, row_end), reading and writing float64 with streaming loads/stores.
// Updates max_finite, has_nonfinite, and overflowed across all accessed input rows.
void run_fir2d_fast_f64_range(const Fir2D& fir, const double* input, const float* corr_weights_f32,
                              double* output, int64_t row_begin, int64_t row_end,
                              double& max_finite, bool& has_nonfinite, bool& overflowed);

// Fast single-precision NEON 2-D direct correlation for a sub-range of output
// rows [row_begin, row_end) on float32 inputs/outputs.
void run_fir2d_fast_f32_range(const Fir2D& fir, const float* input, const float* corr_weights,
                              float* output, int64_t row_begin, int64_t row_end);

// Fast single-precision NEON 2-D direct correlation for float32 inputs/outputs.
void run_fir2d_fast_f32(const Fir2D& fir, const float* input, const float* corr_weights, float* output);

// Tile-level interface so heterogeneous GPU staging + CPU FIR can execute in a
// single threadpool dispatch (zero inter-phase barrier or re-wake latency).
struct Fir2DFastTileCtx {
    Fir2D fir{};
    const void* input = nullptr;
    void* output = nullptr;
    alignas(16) float wf[12 * 12]{};
    int64_t wp_stride = 0;
    int64_t row_begin = 0, row_end = 0;
    int64_t row_tile = 64, col_tile = 512;
    int64_t n_rtiles = 0, n_ctiles = 0, total_tiles = 0;
    bool is_f64 = false, stream_out = false, stream_in = false;
};

void fir2d_fast_tile_init(Fir2DFastTileCtx& ctx, const Fir2D& f, const void* input,
                          const float* corr_weights_f32, void* output,
                          int64_t row_begin, int64_t row_end, bool is_f64) noexcept;

void fir2d_fast_run_tile(const Fir2DFastTileCtx& ctx, int64_t tile, float* ring_ptr, int64_t ring_rows,
                         int64_t ring_stride, double& max_finite, bool& has_nonfinite) noexcept;
} // namespace sm::detail::signal
