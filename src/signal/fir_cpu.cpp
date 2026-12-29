// Direct 1-D and 2-D convolution / correlation on the CPU (arm64 NEON).
//
// 1-D: register-blocked over 16 vectors of consecutive outputs with streaming
// stores for large outputs.
// 2-D fast: L1-ring-buffered, 2-row-blocked float32x4_t NEON narrowing each
// float64 input row ONCE into a non-power-of-2 L1 ring buffer with streaming
// loads and stores (used for CPU slices in heterogeneous 2-D execution and
// small/medium float32 2-D convolutions).
#include "fir_cpu.hpp"
#include "core/cpu_neon.hpp"
#include "core/dense_correlate.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::signal {
namespace {

inline float fused(float x, float w, float sum) noexcept { return __builtin_fmaf(x, w, sum); }
inline double fused(double x, double w, double sum) noexcept { return __builtin_fma(x, w, sum); }

#if defined(__ARM_NEON)
template <class T> struct Neon;
template <> struct Neon<float> {
    using Vector = float32x4_t;
    static constexpr int64_t width = 4;
    static SM_INLINE Vector load(const float* p) noexcept { return vld1q_f32(p); }
    static SM_INLINE void store(float* p, Vector v) noexcept { vst1q_f32(p, v); }
    static SM_INLINE void store_pair(float* p, Vector a, Vector b, bool stream) noexcept {
        if (stream) cpu::stream_pair(p, vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b));
        else {
            vst1q_f32(p, a);
            vst1q_f32(p + 4, b);
        }
    }
    static SM_INLINE Vector zero() noexcept { return vdupq_n_f32(0.0f); }
    static SM_INLINE Vector add(Vector a, Vector b) noexcept { return vaddq_f32(a, b); }
    template <int Lane> static SM_INLINE Vector mul(Vector x, Vector w) noexcept { return vmulq_laneq_f32(x, w, Lane); }
    template <int Lane> static SM_INLINE Vector fused(Vector sum, Vector x, Vector w) noexcept {
        __asm__("fmla %0.4s, %1.4s, %2.s[%3]" : "+w"(sum) : "w"(x), "w"(w), "i"(Lane));
        return sum;
    }
    static SM_INLINE Vector fused_scalar(Vector sum, Vector x, float w) noexcept { return vfmaq_n_f32(sum, x, w); }
    static SM_INLINE bool any_nan(Vector v) noexcept { return vminvq_u32(vceqq_f32(v, v)) == 0; }
};
template <> struct Neon<double> {
    using Vector = float64x2_t;
    static constexpr int64_t width = 2;
    static SM_INLINE Vector load(const double* p) noexcept { return vld1q_f64(p); }
    static SM_INLINE void store(double* p, Vector v) noexcept { vst1q_f64(p, v); }
    static SM_INLINE void store_pair(double* p, Vector a, Vector b, bool stream) noexcept {
        if (stream) cpu::stream_pair(p, a, b);
        else {
            vst1q_f64(p, a);
            vst1q_f64(p + 2, b);
        }
    }
    static SM_INLINE Vector zero() noexcept { return vdupq_n_f64(0.0); }
    static SM_INLINE Vector add(Vector a, Vector b) noexcept { return cpu::add(a, b); }
    template <int Lane> static SM_INLINE Vector mul(Vector x, Vector w) noexcept { return cpu::mul<Lane>(x, w); }
    template <int Lane> static SM_INLINE Vector fused(Vector sum, Vector x, Vector w) noexcept { return cpu::fma<Lane>(sum, x, w); }
    static SM_INLINE Vector fused_scalar(Vector sum, Vector x, double w) noexcept { return vfmaq_n_f64(sum, x, w); }
    static SM_INLINE bool any_nan(Vector v) noexcept { return v[0] != v[0] || v[1] != v[1]; }
};

// ===========================================================================
// 1-D Direct FIR
// ===========================================================================

template <class T, int64_t Blocks>
inline void add_taps(const T* __restrict x, const T* __restrict w, int64_t last, bool started, bool stream,
                     T* __restrict out) noexcept {
    using N = Neon<T>;
    typename N::Vector sum[Blocks];
#pragma clang loop unroll(full)
    for (int64_t b = 0; b < Blocks; ++b) sum[b] = started ? N::load(out + b * N::width) : N::zero();
    int64_t k = 0;
    const auto tap = [&]<int Lane>(typename N::Vector weights, const T* at) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
        for (int64_t b = 0; b < Blocks; ++b) sum[b] = N::template fused<Lane>(sum[b], N::load(at + b * N::width), weights);
    };
    for (; k + N::width <= last; k += N::width) {
        const typename N::Vector weights = N::load(w + k);
        tap.template operator()<0>(weights, x + k);
        tap.template operator()<1>(weights, x + k + 1);
        if constexpr (N::width == 4) {
            tap.template operator()<2>(weights, x + k + 2);
            tap.template operator()<3>(weights, x + k + 3);
        }
    }
    for (; k < last; ++k) {
#pragma clang loop unroll(full)
        for (int64_t b = 0; b < Blocks; ++b) sum[b] = N::fused_scalar(sum[b], N::load(x + k + b * N::width), w[k]);
    }
    if constexpr (Blocks >= 2 && (Blocks % 2 == 0)) {
        if (stream && !started) {
#pragma clang loop unroll(full)
            for (int64_t b = 0; b < Blocks; b += 2) N::store_pair(out + b * N::width, sum[b], sum[b + 1], true);
            return;
        }
    }
#pragma clang loop unroll(full)
    for (int64_t b = 0; b < Blocks; ++b) N::store(out + b * N::width, sum[b]);
}

template <class T> inline void add_tap(const T* x, T weight, int64_t end, T* out) noexcept {
    using N = Neon<T>;
    int64_t begin = 0;
    for (; begin + N::width <= end; begin += N::width)
        N::store(out + begin, N::fused_scalar(N::load(out + begin), N::load(x + begin), weight));
    for (; begin < end; ++begin) out[begin] = fused(x[begin], weight, out[begin]);
}
#endif

template <class T>
void scalar_outputs(const Fir& fir, const T* x, const T* w, T* out, int64_t begin, int64_t end) noexcept {
    for (int64_t c = begin; c < end; ++c) {
        const int64_t first = std::max<int64_t>(0, -(c + fir.start)), last = std::min(fir.taps, fir.input - (c + fir.start));
        T sum = 0;
        for (int64_t k = first; k < last; ++k) sum = fused(x[c + fir.start + k], w[k], sum);
        out[c] = sum;
    }
}

#if defined(__ARM_NEON)
template <class T, int64_t Blocks>
inline int64_t blocked_outputs(const Fir& fir, const T* x, const T* w, T* out, int64_t c, int64_t end,
                               bool stream) noexcept {
    constexpr int64_t size = Blocks * Neon<T>::width;
    for (; c + size <= end; c += size) {
        const int64_t at = c + fir.start;
        const int64_t first = std::max<int64_t>(0, -at), last = std::min(fir.taps, fir.input - at - (size - 1));
        if (first == 0 && last == fir.taps) {
            add_taps<T, Blocks>(x + at, w, last, false, stream, out + c);
            continue;
        }
        if (first >= last) {
            scalar_outputs(fir, x, w, out, c, c + size);
            continue;
        }
        const int64_t earliest = std::max<int64_t>(0, first - (size - 1)), latest = std::min(fir.taps, fir.input - at);
        std::fill(out + c, out + c + size, T{0});
        for (int64_t k = earliest; k < first; ++k) {
            const int64_t skip = -(at + k);
            add_tap(x, w[k], size - skip, out + c + skip);
        }
        add_taps<T, Blocks>(x + (at + first), w + first, last - first, true, false, out + c);
        for (int64_t k = last; k < latest; ++k) add_tap(x + (at + k), w[k], fir.input - at - k, out + c);
    }
    return c;
}

// ===========================================================================
// L1 Row Ring Helpers (eliminates 32 KiB power-of-2 L1D cache-set conflicts
// and handles boundary halo ONCE per row!)
// ===========================================================================

template <class T>
SM_INLINE void fill_ring_row_exact(const Fir2D& f, const T* __restrict input, int64_t in_y,
                                   int64_t c0, int64_t span, T* __restrict dst,
                                   bool stream_in = false) noexcept {
    const int64_t ry = dense_correlate::extend(in_y, f.in_h, f.dense_mode);
    const T fill = static_cast<T>(f.fillvalue);
    if (ry < 0) {
        std::fill(dst, dst + span, fill);
        return;
    }
    const T* __restrict row = input + ry * f.in_w;
    const int64_t x0 = c0 + f.start_x;
    auto copy_mid = [&](const T* __restrict src, T* __restrict out, int64_t n) SM_INLINE_LAMBDA {
        if constexpr (std::is_same_v<T, double>) {
            if (stream_in) {
                int64_t i = 0;
                for (; i + 8 <= n; i += 8) {
                    const auto a = cpu::stream_load<float64x2_t>(src + i);
                    const auto b = cpu::stream_load<float64x2_t>(src + i + 4);
                    vst1q_f64(out + i, a.a);
                    vst1q_f64(out + i + 2, a.b);
                    vst1q_f64(out + i + 4, b.a);
                    vst1q_f64(out + i + 6, b.b);
                }
                for (; i < n; ++i) out[i] = src[i];
                return;
            }
        }
        std::memcpy(out, src, static_cast<size_t>(n) * sizeof(T));
    };
    if (x0 >= 0 && x0 + span <= f.in_w) {
        copy_mid(row + x0, dst, span);
        return;
    }
    int64_t i = 0;
    const int64_t left_end = std::clamp<int64_t>(-x0, 0, span);
    for (; i < left_end; ++i) {
        const int64_t ex = dense_correlate::extend(x0 + i, f.in_w, f.dense_mode);
        dst[i] = ex >= 0 ? row[ex] : fill;
    }
    const int64_t mid_end = std::clamp<int64_t>(f.in_w - x0, left_end, span);
    if (mid_end > left_end) {
        copy_mid(row + x0 + left_end, dst + left_end, mid_end - left_end);
        i = mid_end;
    }
    for (; i < span; ++i) {
        const int64_t ex = dense_correlate::extend(x0 + i, f.in_w, f.dense_mode);
        dst[i] = ex >= 0 ? row[ex] : fill;
    }
}

SM_INLINE void fill_ring_row_f64_to_f32(const Fir2D& f, const double* __restrict input, int64_t in_y,
                                        int64_t c0, int64_t span, bool stream_in, float* __restrict dst,
                                        float64x2_t& pk0, float64x2_t& pk1, double& scalar_peak,
                                        bool& lane_nf) noexcept {
    const int64_t ry = dense_correlate::extend(in_y, f.in_h, f.dense_mode);
    const float fill = static_cast<float>(f.fillvalue);
    if (ry < 0) {
        std::fill(dst, dst + span, fill);
        return;
    }
    const double* __restrict row = input + ry * f.in_w;
    const int64_t x0 = c0 + f.start_x;
    const float64x2_t zero64 = vdupq_n_f64(0.0);
    auto convert_mid = [&](const double* __restrict src, float* __restrict out, int64_t n) SM_INLINE_LAMBDA {
        int64_t i = 0;
        if (stream_in) {
            for (; i + 8 <= n; i += 8) {
                const auto a = cpu::stream_load<float64x2_t>(src + i);
                const auto b = cpu::stream_load<float64x2_t>(src + i + 4);
                pk0 = vmaxq_f64(pk0, vabdq_f64(a.a, zero64));
                pk1 = vmaxq_f64(pk1, vabdq_f64(a.b, zero64));
                pk0 = vmaxq_f64(pk0, vabdq_f64(b.a, zero64));
                pk1 = vmaxq_f64(pk1, vabdq_f64(b.b, zero64));
                vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(a.a), a.b));
                vst1q_f32(out + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(b.a), b.b));
            }
        } else {
            for (; i + 8 <= n; i += 8) {
                const float64x2_t d0 = vld1q_f64(src + i);
                const float64x2_t d1 = vld1q_f64(src + i + 2);
                const float64x2_t d2 = vld1q_f64(src + i + 4);
                const float64x2_t d3 = vld1q_f64(src + i + 6);
                pk0 = vmaxq_f64(pk0, vabdq_f64(d0, zero64));
                pk1 = vmaxq_f64(pk1, vabdq_f64(d1, zero64));
                pk0 = vmaxq_f64(pk0, vabdq_f64(d2, zero64));
                pk1 = vmaxq_f64(pk1, vabdq_f64(d3, zero64));
                vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(d0), d1));
                vst1q_f32(out + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(d2), d3));
            }
        }
        for (; i < n; ++i) {
            const double xd = src[i];
            const double ax = std::fabs(xd);
            if (!std::isfinite(ax)) lane_nf = true;
            else if (ax > scalar_peak) scalar_peak = ax;
            out[i] = static_cast<float>(xd);
        }
    };
    if (x0 >= 0 && x0 + span <= f.in_w) {
        convert_mid(row + x0, dst, span);
        return;
    }
    const int64_t left_end = std::clamp<int64_t>(-x0, 0, span);
    for (int64_t i = 0; i < left_end; ++i) {
        const int64_t ex = dense_correlate::extend(x0 + i, f.in_w, f.dense_mode);
        if (ex >= 0) {
            const double xd = row[ex];
            const double ax = std::fabs(xd);
            if (!std::isfinite(ax)) lane_nf = true;
            else if (ax > scalar_peak) scalar_peak = ax;
            dst[i] = static_cast<float>(xd);
        } else {
            dst[i] = fill;
        }
    }
    const int64_t mid_end = std::clamp<int64_t>(f.in_w - x0, left_end, span);
    if (mid_end > left_end) convert_mid(row + x0 + left_end, dst + left_end, mid_end - left_end);
    for (int64_t i = mid_end; i < span; ++i) {
        const int64_t ex = dense_correlate::extend(x0 + i, f.in_w, f.dense_mode);
        if (ex >= 0) {
            const double xd = row[ex];
            const double ax = std::fabs(xd);
            if (!std::isfinite(ax)) lane_nf = true;
            else if (ax > scalar_peak) scalar_peak = ax;
            dst[i] = static_cast<float>(xd);
        } else {
            dst[i] = fill;
        }
    }
}

// ===========================================================================
// 2-D Fast Single-Precision NEON Direct Engine (L1 ring buffer, zero-copy)
// ===========================================================================

constexpr double f32_overflow_threshold = 0x1.ffffffp127;

SM_INLINE void fast_f32_row5_accum(const float* __restrict p, float32x4_t w03, float w4,
                                   float32x4_t (&s)[4]) noexcept {
    const float32x4_t v0 = vld1q_f32(p);
    const float32x4_t v1 = vld1q_f32(p + 4);
    const float32x4_t v2 = vld1q_f32(p + 8);
    const float32x4_t v3 = vld1q_f32(p + 12);
    const float32x4_t v4 = vld1q_f32(p + 16);
    const float32x4_t v[5] = {v0, v1, v2, v3, v4};
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        s[i] = vfmaq_laneq_f32(s[i], v[i], w03, 0);
        s[i] = vfmaq_laneq_f32(s[i], vextq_f32(v[i], v[i + 1], 1), w03, 1);
        s[i] = vfmaq_laneq_f32(s[i], vextq_f32(v[i], v[i + 1], 2), w03, 2);
        s[i] = vfmaq_laneq_f32(s[i], vextq_f32(v[i], v[i + 1], 3), w03, 3);
        s[i] = vfmaq_n_f32(s[i], v[i + 1], w4);
    }
}

SM_INLINE void fast_f32_row5_dual(const float* __restrict p, float32x4_t wa03, float wa4,
                                  float32x4_t wb03, float wb4,
                                  float32x4_t (&sa)[4], float32x4_t (&sb)[4]) noexcept {
    const float32x4_t v[5] = {vld1q_f32(p), vld1q_f32(p + 4), vld1q_f32(p + 8), vld1q_f32(p + 12), vld1q_f32(p + 16)};
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const float32x4_t e1 = vextq_f32(v[i], v[i + 1], 1);
        const float32x4_t e2 = vextq_f32(v[i], v[i + 1], 2);
        const float32x4_t e3 = vextq_f32(v[i], v[i + 1], 3);
        sa[i] = vfmaq_laneq_f32(sa[i], v[i], wa03, 0);
        sb[i] = vfmaq_laneq_f32(sb[i], v[i], wb03, 0);
        sa[i] = vfmaq_laneq_f32(sa[i], e1, wa03, 1);
        sb[i] = vfmaq_laneq_f32(sb[i], e1, wb03, 1);
        sa[i] = vfmaq_laneq_f32(sa[i], e2, wa03, 2);
        sb[i] = vfmaq_laneq_f32(sb[i], e2, wb03, 2);
        sa[i] = vfmaq_laneq_f32(sa[i], e3, wa03, 3);
        sb[i] = vfmaq_laneq_f32(sb[i], e3, wb03, 3);
        sa[i] = vfmaq_n_f32(sa[i], v[i + 1], wa4);
        sb[i] = vfmaq_n_f32(sb[i], v[i + 1], wb4);
    }
}

SM_INLINE void fast_f32_row_gen_accum(const float* __restrict p, const float* __restrict w, int64_t kw,
                                      float32x4_t (&s)[4]) noexcept {
    int64_t k = 0;
    for (; k + 4 <= kw; k += 4) {
        const float32x4_t wv = vld1q_f32(w + k);
        const float32x4_t v[5] = {vld1q_f32(p + k), vld1q_f32(p + k + 4), vld1q_f32(p + k + 8),
                                  vld1q_f32(p + k + 12), vld1q_f32(p + k + 16)};
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            s[i] = vfmaq_laneq_f32(s[i], v[i], wv, 0);
            s[i] = vfmaq_laneq_f32(s[i], vextq_f32(v[i], v[i + 1], 1), wv, 1);
            s[i] = vfmaq_laneq_f32(s[i], vextq_f32(v[i], v[i + 1], 2), wv, 2);
            s[i] = vfmaq_laneq_f32(s[i], vextq_f32(v[i], v[i + 1], 3), wv, 3);
        }
    }
    for (; k < kw; ++k) {
        const float wk = w[k];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) s[i] = vfmaq_n_f32(s[i], vld1q_f32(p + k + i * 4), wk);
    }
}

SM_INLINE void store_f32_to_f64_4(double* __restrict dst, const float32x4_t (&s)[4], bool stream) noexcept {
    if (stream) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            cpu::stream_pair(dst + i * 4, vcvt_f64_f32(vget_low_f32(s[i])), vcvt_high_f64_f32(s[i]));
    } else {
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            vst1q_f64(dst + i * 4, vcvt_f64_f32(vget_low_f32(s[i])));
            vst1q_f64(dst + i * 4 + 2, vcvt_high_f64_f32(s[i]));
        }
    }
}

SM_INLINE void store_f32_4(float* __restrict dst, const float32x4_t (&s)[4], bool stream) noexcept {
    Neon<float>::store_pair(dst, s[0], s[1], stream);
    Neon<float>::store_pair(dst + 8, s[2], s[3], stream);
}

template <class OutT>
void run_fir2d_fast_tile_impl(const Fir2DFastTileCtx& ctx, int64_t tile, float* __restrict ring_ptr,
                              int64_t ring_rows, int64_t ring_stride,
                              double& scalar_peak, bool& lane_nf) noexcept {
    constexpr bool is_f64 = std::is_same_v<OutT, double>;
    const Fir2D& f = ctx.fir;
    const int64_t kh = f.kh, kw = f.kw, wp_stride = ctx.wp_stride;
    const float* __restrict wf = ctx.wf;
    OutT* __restrict output = static_cast<OutT*>(ctx.output);
    const bool stream = ctx.stream_out;
    const bool stream_in = ctx.stream_in;

    const float32x4_t zero32 = vdupq_n_f32(0.0f);
    float64x2_t pk0 = vdupq_n_f64(0.0), pk1 = vdupq_n_f64(0.0);

    auto slot_ptr = [&](int64_t in_y) SM_INLINE_LAMBDA -> float* {
        int64_t idx = in_y % ring_rows;
        if (idx < 0) idx += ring_rows;
        return ring_ptr + idx * ring_stride;
    };
    auto fill_row = [&](int64_t in_y, int64_t c0, int64_t span) SM_INLINE_LAMBDA {
        if constexpr (is_f64) {
            fill_ring_row_f64_to_f32(f, static_cast<const double*>(ctx.input), in_y, c0, span, stream_in,
                                     slot_ptr(in_y), pk0, pk1, scalar_peak, lane_nf);
        } else {
            fill_ring_row_exact<float>(f, static_cast<const float*>(ctx.input), in_y, c0, span, slot_ptr(in_y));
        }
    };

    const int64_t rt = tile / ctx.n_ctiles, ct = tile % ctx.n_ctiles;
    const int64_t y0 = ctx.row_begin + rt * ctx.row_tile, y1 = std::min(y0 + ctx.row_tile, ctx.row_end);
    const int64_t c0 = ct * ctx.col_tile, c_len = std::min(ctx.col_tile, f.out_w - c0);
    const int64_t c_vec = (c_len / 16) * 16;
    const int64_t span = c_len + kw - 1;

    for (int64_t j = 0; j < kh - 1; ++j) fill_row(y0 + f.start_y + j, c0, span);

    int64_t y = y0;
    for (; y + 1 < y1; y += 2) {
        const int64_t r_base = y + f.start_y;
        fill_row(r_base + kh - 1, c0, span);
        fill_row(r_base + kh, c0, span);

        OutT* __restrict dst0 = output + y * f.out_w + c0;
        OutT* __restrict dst1 = output + (y + 1) * f.out_w + c0;

        if (kh == 5 && kw == 5) {
            const float* __restrict p0 = slot_ptr(r_base);
            const float* __restrict p1 = slot_ptr(r_base + 1);
            const float* __restrict p2 = slot_ptr(r_base + 2);
            const float* __restrict p3 = slot_ptr(r_base + 3);
            const float* __restrict p4 = slot_ptr(r_base + 4);
            const float* __restrict p5 = slot_ptr(r_base + 5);
            const float32x4_t w0 = vld1q_f32(wf + 0 * wp_stride), w1 = vld1q_f32(wf + 1 * wp_stride);
            const float32x4_t w2 = vld1q_f32(wf + 2 * wp_stride), w3 = vld1q_f32(wf + 3 * wp_stride);
            const float32x4_t w4 = vld1q_f32(wf + 4 * wp_stride);
            const float w0_4 = wf[0 * wp_stride + 4], w1_4 = wf[1 * wp_stride + 4];
            const float w2_4 = wf[2 * wp_stride + 4], w3_4 = wf[3 * wp_stride + 4], w4_4 = wf[4 * wp_stride + 4];
            for (int64_t c = 0; c < c_vec; c += 16) {
                float32x4_t s0[4] = {zero32, zero32, zero32, zero32};
                float32x4_t s1[4] = {zero32, zero32, zero32, zero32};
                fast_f32_row5_accum(p0 + c, w0, w0_4, s0);
                fast_f32_row5_dual(p1 + c, w1, w1_4, w0, w0_4, s0, s1);
                fast_f32_row5_dual(p2 + c, w2, w2_4, w1, w1_4, s0, s1);
                fast_f32_row5_dual(p3 + c, w3, w3_4, w2, w2_4, s0, s1);
                fast_f32_row5_dual(p4 + c, w4, w4_4, w3, w3_4, s0, s1);
                fast_f32_row5_accum(p5 + c, w4, w4_4, s1);
                if constexpr (is_f64) {
                    store_f32_to_f64_4(dst0 + c, s0, stream);
                    store_f32_to_f64_4(dst1 + c, s1, stream);
                } else {
                    store_f32_4(dst0 + c, s0, stream);
                    store_f32_4(dst1 + c, s1, stream);
                }
            }
        } else {
            for (int64_t c = 0; c < c_vec; c += 16) {
                float32x4_t s0[4] = {zero32, zero32, zero32, zero32};
                float32x4_t s1[4] = {zero32, zero32, zero32, zero32};
                fast_f32_row_gen_accum(slot_ptr(r_base) + c, wf, kw, s0);
                for (int64_t j = 1; j < kh; ++j) {
                    const float* rp = slot_ptr(r_base + j) + c;
                    fast_f32_row_gen_accum(rp, wf + j * wp_stride, kw, s0);
                    fast_f32_row_gen_accum(rp, wf + (j - 1) * wp_stride, kw, s1);
                }
                fast_f32_row_gen_accum(slot_ptr(r_base + kh) + c, wf + (kh - 1) * wp_stride, kw, s1);
                if constexpr (is_f64) {
                    store_f32_to_f64_4(dst0 + c, s0, stream);
                    store_f32_to_f64_4(dst1 + c, s1, stream);
                } else {
                    store_f32_4(dst0 + c, s0, stream);
                    store_f32_4(dst1 + c, s1, stream);
                }
            }
        }
        for (int64_t c = c_vec; c < c_len; ++c) {
            float a0 = 0.0f, a1 = 0.0f;
            for (int64_t j = 0; j < kh; ++j) {
                const float* rp0 = slot_ptr(r_base + j) + c;
                const float* rp1 = slot_ptr(r_base + 1 + j) + c;
                const float* wj = wf + j * wp_stride;
                for (int64_t k = 0; k < kw; ++k) {
                    a0 = __builtin_fmaf(rp0[k], wj[k], a0);
                    a1 = __builtin_fmaf(rp1[k], wj[k], a1);
                }
            }
            dst0[c] = static_cast<OutT>(a0);
            dst1[c] = static_cast<OutT>(a1);
        }
    }
    if (y < y1) {
        const int64_t r_base = y + f.start_y;
        fill_row(r_base + kh - 1, c0, span);
        OutT* __restrict dst = output + y * f.out_w + c0;
        for (int64_t c = 0; c < c_len; ++c) {
            float a = 0.0f;
            for (int64_t j = 0; j < kh; ++j) {
                const float* rp = slot_ptr(r_base + j) + c;
                const float* wj = wf + j * wp_stride;
                for (int64_t k = 0; k < kw; ++k) a = __builtin_fmaf(rp[k], wj[k], a);
            }
            dst[c] = static_cast<OutT>(a);
        }
    }
    if constexpr (is_f64) {
        const float64x2_t pm = vmaxq_f64(pk0, pk1);
        const double l0 = vgetq_lane_f64(pm, 0), l1 = vgetq_lane_f64(pm, 1);
        if (!std::isfinite(l0) || !std::isfinite(l1)) lane_nf = true;
        else scalar_peak = std::max({scalar_peak, l0, l1});
    }
}

template <class OutT>
void run_fir2d_fast_ring_range(const Fir2D& f, const void* input_raw, const float* __restrict wf,
                               int64_t wp_stride, OutT* __restrict output,
                               int64_t row_begin, int64_t row_end,
                               double* out_max_in, bool* out_any_nf) {
    if (row_begin >= row_end) {
        if constexpr (std::is_same_v<OutT, double>) {
            if (out_max_in) *out_max_in = 0.0;
            if (out_any_nf) *out_any_nf = false;
        }
        return;
    }
    constexpr bool is_f64 = std::is_same_v<OutT, double>;
    const int64_t kh = f.kh, kw = f.kw;
    const int64_t total_rows = row_end - row_begin;
    const int64_t col_tile = (total_rows <= 1024 && f.out_w >= 2048) ? 512 : 1024;
    const int64_t n_ctiles = (f.out_w + col_tile - 1) / col_tile;
    const int64_t row_tile = total_rows >= 512 ? 64 : std::max<int64_t>(16, (total_rows + 15) / 16);
    const int64_t ring_rows = kh + 2;
    const int64_t ring_stride = ((col_tile + kw + 15) & ~int64_t{15}) + 16; // non-power-of-2!
    const bool stream = static_cast<uint64_t>(total_rows * f.out_w) * sizeof(OutT) >= (uint64_t{2} << 20);
    const bool stream_in = is_f64 && static_cast<uint64_t>(f.in_h * f.in_w) * sizeof(double) >= (uint64_t{4} << 20);

    Fir2DFastTileCtx ctx{};
    ctx.fir = f;
    ctx.input = input_raw;
    ctx.output = output;
    ctx.wp_stride = wp_stride;
    if (kh * wp_stride <= 144) std::memcpy(ctx.wf, wf, static_cast<size_t>(kh * wp_stride) * sizeof(float));
    ctx.row_begin = row_begin;
    ctx.row_end = row_end;
    ctx.row_tile = row_tile;
    ctx.col_tile = col_tile;
    ctx.n_rtiles = (total_rows + row_tile - 1) / row_tile;
    ctx.n_ctiles = n_ctiles;
    ctx.total_tiles = ctx.n_rtiles * n_ctiles;
    ctx.is_f64 = is_f64;
    ctx.stream_out = stream;
    ctx.stream_in = stream_in;

    const int64_t total_tiles = ctx.total_tiles;
    const uint64_t work = static_cast<uint64_t>(total_rows * f.out_w) * static_cast<uint64_t>(kh * kw);
    const unsigned lanes = static_cast<unsigned>(
        std::clamp<uint64_t>(work / (uint64_t{1} << 16), 1, parallel::hardware_lanes()));

    std::atomic<int64_t> next{0};
    struct alignas(128) LaneStat {
        double max_finite = 0.0;
        bool nonfinite = false;
    };
    std::array<LaneStat, parallel::max_lanes> stats{};

    parallel::run_lanes(std::min<unsigned>(lanes, static_cast<unsigned>(std::max<int64_t>(1, total_tiles))), [&](unsigned lane) {
        alignas(64) float stack_ring[11 * 1072];
        std::vector<float> heap_ring;
        float* ring_ptr = stack_ring;
        if (ring_rows * ring_stride > static_cast<int64_t>(sizeof(stack_ring) / sizeof(float))) {
            heap_ring.resize(static_cast<size_t>(ring_rows * ring_stride));
            ring_ptr = heap_ring.data();
        }
        double scalar_peak = 0.0;
        bool lane_nf = false;

        if (kh * wp_stride <= 144) {
            for (;;) {
                const int64_t tile = next.fetch_add(1, std::memory_order_relaxed);
                if (tile >= total_tiles) break;
                run_fir2d_fast_tile_impl<OutT>(ctx, tile, ring_ptr, ring_rows, ring_stride, scalar_peak, lane_nf);
            }
        } else {
            const float32x4_t zero32 = vdupq_n_f32(0.0f);
            float64x2_t pk0 = vdupq_n_f64(0.0), pk1 = vdupq_n_f64(0.0);
            auto slot_ptr = [&](int64_t in_y) SM_INLINE_LAMBDA -> float* {
                int64_t idx = in_y % ring_rows;
                if (idx < 0) idx += ring_rows;
                return ring_ptr + idx * ring_stride;
            };
            auto fill_row = [&](int64_t in_y, int64_t c0, int64_t span) SM_INLINE_LAMBDA {
                if constexpr (is_f64) {
                    fill_ring_row_f64_to_f32(f, static_cast<const double*>(input_raw), in_y, c0, span, stream_in,
                                             slot_ptr(in_y), pk0, pk1, scalar_peak, lane_nf);
                } else {
                    fill_ring_row_exact<float>(f, static_cast<const float*>(input_raw), in_y, c0, span, slot_ptr(in_y));
                }
            };
            for (;;) {
                const int64_t tile = next.fetch_add(1, std::memory_order_relaxed);
                if (tile >= total_tiles) break;
                const int64_t rt = tile / n_ctiles, ct = tile % n_ctiles;
                const int64_t y0 = row_begin + rt * row_tile, y1 = std::min(y0 + row_tile, row_end);
                const int64_t c0 = ct * col_tile, c_len = std::min(col_tile, f.out_w - c0);
                const int64_t c_vec = (c_len / 16) * 16;
                const int64_t span = c_len + kw - 1;
                for (int64_t j = 0; j < kh - 1; ++j) fill_row(y0 + f.start_y + j, c0, span);
                int64_t y = y0;
                for (; y + 1 < y1; y += 2) {
                    const int64_t r_base = y + f.start_y;
                    fill_row(r_base + kh - 1, c0, span);
                    fill_row(r_base + kh, c0, span);
                    OutT* __restrict dst0 = output + y * f.out_w + c0;
                    OutT* __restrict dst1 = output + (y + 1) * f.out_w + c0;
                    for (int64_t c = 0; c < c_vec; c += 16) {
                        float32x4_t s0[4] = {zero32, zero32, zero32, zero32};
                        float32x4_t s1[4] = {zero32, zero32, zero32, zero32};
                        fast_f32_row_gen_accum(slot_ptr(r_base) + c, wf, kw, s0);
                        for (int64_t j = 1; j < kh; ++j) {
                            const float* rp = slot_ptr(r_base + j) + c;
                            fast_f32_row_gen_accum(rp, wf + j * wp_stride, kw, s0);
                            fast_f32_row_gen_accum(rp, wf + (j - 1) * wp_stride, kw, s1);
                        }
                        fast_f32_row_gen_accum(slot_ptr(r_base + kh) + c, wf + (kh - 1) * wp_stride, kw, s1);
                        if constexpr (is_f64) {
                            store_f32_to_f64_4(dst0 + c, s0, stream);
                            store_f32_to_f64_4(dst1 + c, s1, stream);
                        } else {
                            store_f32_4(dst0 + c, s0, stream);
                            store_f32_4(dst1 + c, s1, stream);
                        }
                    }
                    for (int64_t c = c_vec; c < c_len; ++c) {
                        float a0 = 0.0f, a1 = 0.0f;
                        for (int64_t j = 0; j < kh; ++j) {
                            const float* rp0 = slot_ptr(r_base + j) + c;
                            const float* rp1 = slot_ptr(r_base + 1 + j) + c;
                            const float* wj = wf + j * wp_stride;
                            for (int64_t k = 0; k < kw; ++k) {
                                a0 = __builtin_fmaf(rp0[k], wj[k], a0);
                                a1 = __builtin_fmaf(rp1[k], wj[k], a1);
                            }
                        }
                        dst0[c] = static_cast<OutT>(a0);
                        dst1[c] = static_cast<OutT>(a1);
                    }
                }
                if (y < y1) {
                    const int64_t r_base = y + f.start_y;
                    fill_row(r_base + kh - 1, c0, span);
                    OutT* __restrict dst = output + y * f.out_w + c0;
                    for (int64_t c = 0; c < c_len; ++c) {
                        float a = 0.0f;
                        for (int64_t j = 0; j < kh; ++j) {
                            const float* rp = slot_ptr(r_base + j) + c;
                            const float* wj = wf + j * wp_stride;
                            for (int64_t k = 0; k < kw; ++k) a = __builtin_fmaf(rp[k], wj[k], a);
                        }
                        dst[c] = static_cast<OutT>(a);
                    }
                }
            }
            if constexpr (is_f64) {
                const float64x2_t pm = vmaxq_f64(pk0, pk1);
                const double l0 = vgetq_lane_f64(pm, 0), l1 = vgetq_lane_f64(pm, 1);
                if (!std::isfinite(l0) || !std::isfinite(l1)) lane_nf = true;
                else scalar_peak = std::max({scalar_peak, l0, l1});
            }
        }
        if constexpr (is_f64) {
            stats[lane].nonfinite = lane_nf;
            stats[lane].max_finite = scalar_peak;
        }
    });
    if (stream) std::atomic_thread_fence(std::memory_order_release);
    if constexpr (is_f64) {
        double mx = 0.0;
        bool nf = false;
        for (unsigned l = 0; l < parallel::max_lanes; ++l) {
            nf |= stats[l].nonfinite;
            if (stats[l].max_finite > mx) mx = stats[l].max_finite;
        }
        if (out_max_in) *out_max_in = mx;
        if (out_any_nf) *out_any_nf = nf;
    }
}
#endif

} // namespace

template <class T>
void run_fir(const Fir& fir, const T* x, const T* w, T* out) {
    constexpr double product = sizeof(T) == 8 ? 0.067 : 0.033, wake = 4300;
    const double work = static_cast<double>(fir.outputs) * static_cast<double>(std::max<int64_t>(fir.taps, 8)) * product;
    const auto lanes = static_cast<unsigned>(std::clamp<double>(std::round(std::sqrt(work / wake)), 1, parallel::hardware_lanes()));
    const int64_t piece = std::max<int64_t>(64 * static_cast<int64_t>(16 / sizeof(T)),
                                            (fir.outputs / (int64_t{lanes} * 8) + 255) / 256 * 256);
    const int64_t pieces = (fir.outputs + piece - 1) / piece;
    const bool stream = static_cast<uint64_t>(fir.outputs) * sizeof(T) >= (uint64_t{2} << 20);
    std::atomic<int64_t> next{0};
    parallel::run_lanes(std::min<unsigned>(lanes, static_cast<unsigned>(std::min<int64_t>(pieces, parallel::max_lanes))), [&](unsigned) {
        for (;;) {
            const int64_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= pieces) return;
            const int64_t end = std::min((index + 1) * piece, fir.outputs);
            int64_t c = index * piece;
#if defined(__ARM_NEON)
            c = blocked_outputs<T, 16>(fir, x, w, out, c, end, stream);
            c = blocked_outputs<T, 4>(fir, x, w, out, c, end, stream);
            c = blocked_outputs<T, 1>(fir, x, w, out, c, end, false);
#endif
            scalar_outputs(fir, x, w, out, c, end);
        }
    });
    if (stream) std::atomic_thread_fence(std::memory_order_release);
}
template void run_fir<float>(const Fir&, const float*, const float*, float*);
template void run_fir<double>(const Fir&, const double*, const double*, double*);

void run_fir2d_fast_f64_range(const Fir2D& f, const double* __restrict input, const float* __restrict corr_weights_f32,
                              double* __restrict output, int64_t row_begin, int64_t row_end,
                              double& max_finite, bool& has_nonfinite, bool& overflowed) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const int64_t kh = f.kh, kw = f.kw;
    const int64_t wp_stride = (kw + 3) & ~int64_t{3};
    alignas(16) float wf[12 * 12] = {};
    for (int64_t j = 0; j < kh; ++j)
        for (int64_t k = 0; k < kw; ++k) wf[j * wp_stride + k] = corr_weights_f32[j * kw + k];
    double mx = 0.0;
    bool nf = false;
    run_fir2d_fast_ring_range<double>(f, input, wf, wp_stride, output, row_begin, row_end, &mx, &nf);
    max_finite = std::max(max_finite, mx);
    has_nonfinite |= nf;
    if (mx >= f32_overflow_threshold) overflowed = true;
#else
    (void)f; (void)input; (void)corr_weights_f32; (void)output; (void)row_begin; (void)row_end;
    (void)max_finite; (void)has_nonfinite; (void)overflowed;
#endif
}

void run_fir2d_fast_f32_range(const Fir2D& f, const float* __restrict input, const float* __restrict corr_weights,
                              float* __restrict output, int64_t row_begin, int64_t row_end) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const int64_t kh = f.kh, kw = f.kw;
    const int64_t wp_stride = (kw + 3) & ~int64_t{3};
    alignas(16) float wf[12 * 12] = {};
    for (int64_t j = 0; j < kh; ++j)
        for (int64_t k = 0; k < kw; ++k) wf[j * wp_stride + k] = corr_weights[j * kw + k];
    run_fir2d_fast_ring_range<float>(f, input, wf, wp_stride, output, row_begin, row_end, nullptr, nullptr);
#else
    (void)f; (void)input; (void)corr_weights; (void)output; (void)row_begin; (void)row_end;
#endif
}

void run_fir2d_fast_f32(const Fir2D& f, const float* __restrict input, const float* __restrict corr_weights,
                        float* __restrict output) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const int64_t kh = f.kh, kw = f.kw;
    const int64_t wp_stride = (kw + 3) & ~int64_t{3};
    std::vector<float> wf(static_cast<size_t>(kh * wp_stride), 0.0f);
    for (int64_t j = 0; j < kh; ++j)
        for (int64_t k = 0; k < kw; ++k) wf[static_cast<size_t>(j * wp_stride + k)] = corr_weights[j * kw + k];
    run_fir2d_fast_ring_range<float>(f, input, wf.data(), wp_stride, output, 0, f.out_h, nullptr, nullptr);
#else
    (void)f; (void)input; (void)corr_weights; (void)output;
#endif
}

void fir2d_fast_tile_init(Fir2DFastTileCtx& ctx, const Fir2D& f, const void* input,
                          const float* corr_weights_f32, void* output,
                          int64_t row_begin, int64_t row_end, bool is_f64) noexcept {
    ctx = {};
    ctx.fir = f;
    ctx.input = input;
    ctx.output = output;
    ctx.row_begin = row_begin;
    ctx.row_end = row_end;
    ctx.is_f64 = is_f64;
    if (row_begin >= row_end) return;
    const int64_t kh = f.kh, kw = f.kw;
    ctx.wp_stride = (kw + 3) & ~int64_t{3};
    for (int64_t j = 0; j < kh; ++j)
        for (int64_t k = 0; k < kw; ++k) ctx.wf[j * ctx.wp_stride + k] = corr_weights_f32[j * kw + k];
    const int64_t total_rows = row_end - row_begin;
    ctx.col_tile = (total_rows <= 1024 && f.out_w >= 2048) ? 512 : 1024;
    ctx.row_tile = total_rows >= 512 ? 64 : std::max<int64_t>(16, (total_rows + 15) / 16);
    ctx.n_rtiles = (total_rows + ctx.row_tile - 1) / ctx.row_tile;
    ctx.n_ctiles = (f.out_w + ctx.col_tile - 1) / ctx.col_tile;
    ctx.total_tiles = ctx.n_rtiles * ctx.n_ctiles;
    const size_t elem_sz = is_f64 ? sizeof(double) : sizeof(float);
    ctx.stream_out = static_cast<uint64_t>(total_rows * f.out_w) * elem_sz >= (uint64_t{2} << 20);
    ctx.stream_in = is_f64 && static_cast<uint64_t>(f.in_h * f.in_w) * sizeof(double) >= (uint64_t{4} << 20);
}

void fir2d_fast_run_tile(const Fir2DFastTileCtx& ctx, int64_t tile, float* ring_ptr, int64_t ring_rows,
                         int64_t ring_stride, double& max_finite, bool& has_nonfinite) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (ctx.is_f64)
        run_fir2d_fast_tile_impl<double>(ctx, tile, ring_ptr, ring_rows, ring_stride, max_finite, has_nonfinite);
    else
        run_fir2d_fast_tile_impl<float>(ctx, tile, ring_ptr, ring_rows, ring_stride, max_finite, has_nonfinite);
#else
    (void)ctx; (void)tile; (void)ring_ptr; (void)ring_rows; (void)ring_stride; (void)max_finite; (void)has_nonfinite;
#endif
}

} // namespace sm::detail::signal
