#include "savgol_lines.hpp"

#include "core/cpu_neon.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::signal {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using ndimage::Symmetry;
using namespace sm::detail::cpu;
#define SM_UNROLL _Pragma("clang loop unroll(full)")

constexpr size_t exact_block = 16;
constexpr size_t single_block = 32;
constexpr size_t stream_threshold_bytes = size_t{12} << 20;

inline float to_double_with_peak(const float* in, double* out, size_t n) noexcept {
    float32x4_t p0 = vdupq_n_f32(0.0f), p1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t v0 = vld1q_f32(in + i), v1 = vld1q_f32(in + i + 4);
        p0 = vmaxq_f32(p0, vabsq_f32(v0));
        p1 = vmaxq_f32(p1, vabsq_f32(v1));
        vst1q_f64(out + i, vcvt_f64_f32(vget_low_f32(v0)));
        vst1q_f64(out + i + 2, vcvt_high_f64_f32(v0));
        vst1q_f64(out + i + 4, vcvt_f64_f32(vget_low_f32(v1)));
        vst1q_f64(out + i + 6, vcvt_high_f64_f32(v1));
    }
    float peak = vmaxvq_f32(vmaxq_f32(p0, p1));
    for (; i < n; ++i) {
        const float v = in[i];
        out[i] = static_cast<double>(v);
        const float a = std::fabs(v);
        if (a > peak || std::isnan(a)) peak = a; // keeps NaN
    }
    return peak;
}

inline void to_float(const double* in, float* out, size_t n) noexcept {
    size_t i = 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(in) & 15u) == 0;
    if (aligned) {
        for (; i + 8 <= n; i += 8) {
            const auto p0 = stream_load<Vec>(in + i);
            const auto p1 = stream_load<Vec>(in + i + 4);
            vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(p0.a), p0.b));
            vst1q_f32(out + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(p1.a), p1.b));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            const float64x2_t a0 = vld1q_f64(in + i), a1 = vld1q_f64(in + i + 2);
            const float64x2_t a2 = vld1q_f64(in + i + 4), a3 = vld1q_f64(in + i + 6);
            vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(a0), a1));
            vst1q_f32(out + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(a2), a3));
        }
    }
    for (; i < n; ++i) out[i] = static_cast<float>(in[i]);
}

SM_INLINE void stnp_f64_pair(void* dst, float64x2_t a, float64x2_t b) noexcept {
    asm volatile("stnp %q1, %q2, [%3]"
                 : "=m"(*reinterpret_cast<char (*)[32]>(dst))
                 : "w"(a), "w"(b), "r"(dst));
}

template <bool Stream>
SM_INLINE void put_f64_16(double* out, const Vec (&s)[8]) noexcept {
    if constexpr (Stream) {
        SM_UNROLL for (size_t i = 0; i < 8; i += 2) stnp_f64_pair(out + 2 * i, s[i], s[i + 1]);
    } else {
        Doubles::put(out, s[0], s[1], s[2], s[3]);
        Doubles::put(out + 8, s[4], s[5], s[6], s[7]);
    }
}

template <bool Stream>
SM_INLINE void put_f64_16(float* out, const Vec (&s)[8]) noexcept {
    if constexpr (Stream) {
        SM_UNROLL for (size_t i = 0; i < 8; i += 4) {
            const float32x4_t lo = vcvt_high_f32_f64(vcvt_f32_f64(s[i]), s[i + 1]);
            const float32x4_t hi = vcvt_high_f32_f64(vcvt_f32_f64(s[i + 2]), s[i + 3]);
            stnp_f64_pair(out + 2 * i, vreinterpretq_f64_f32(lo), vreinterpretq_f64_f32(hi));
        }
    } else {
        Floats::put(out, s[0], s[1], s[2], s[3]);
        Floats::put(out + 8, s[4], s[5], s[6], s[7]);
    }
}

template <bool Stream>
SM_INLINE void put_f32_32(float* out, const float32x4_t (&s)[8]) noexcept {
    if constexpr (Stream) {
        SM_UNROLL for (size_t i = 0; i < 8; i += 2)
            stnp_f64_pair(out + 4 * i, vreinterpretq_f64_f32(s[i]), vreinterpretq_f64_f32(s[i + 1]));
    } else {
        SM_UNROLL for (size_t i = 0; i < 8; ++i) vst1q_f32(out + 4 * i, s[i]);
    }
}

template <bool Stream>
SM_INLINE void put_f32_32(double* out, const float32x4_t (&s)[8]) noexcept {
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        const Vec lo = vcvt_f64_f32(vget_low_f32(s[i])), hi = vcvt_high_f64_f32(s[i]);
        if constexpr (Stream) stnp_f64_pair(out + 4 * i, lo, hi);
        else {
            vst1q_f64(out + 4 * i, lo);
            vst1q_f64(out + 4 * i + 2, hi);
        }
    }
}

template <bool Stream>
SM_INLINE uint32x4_t put_bounded_f32_8(float* out, Vec s0, Vec s1, Vec s2, Vec s3, Vec span) noexcept {
    const float32x4_t lo = vcvt_high_f32_f64(vcvt_f32_f64(s0), s1);
    const float32x4_t hi = vcvt_high_f32_f64(vcvt_f32_f64(s2), s3);
    const float32x4_t lo2 = vcvt_high_f32_f64(vcvt_f32_f64(vaddq_f64(s0, span)), vaddq_f64(s1, span));
    const float32x4_t hi2 = vcvt_high_f32_f64(vcvt_f32_f64(vaddq_f64(s2, span)), vaddq_f64(s3, span));
    if constexpr (Stream) {
        stnp_f64_pair(out, vreinterpretq_f64_f32(lo), vreinterpretq_f64_f32(hi));
    } else {
        vst1q_f32(out, lo);
        vst1q_f32(out + 4, hi);
    }
    return vorrq_u32(veorq_u32(vreinterpretq_u32_f32(lo), vreinterpretq_u32_f32(lo2)),
                     veorq_u32(vreinterpretq_u32_f32(hi), vreinterpretq_u32_f32(hi2)));
}

// ---- double precision (exact SciPy order, zero-spill 8-accumulator) ---------

template <Symmetry S>
SM_INLINE Vec pair_d(Vec low, Vec high) noexcept {
    return S == Symmetry::odd ? sub(low, high) : add(low, high);
}

template <bool Fused, int Lane>
SM_INLINE Vec step_d(Vec sum, Vec value, Vec weights) noexcept {
    return Fused ? fma<Lane>(sum, value, weights) : add(sum, mul<Lane>(value, weights));
}

// 4 consecutive symmetric taps (k, k+1, k+2, k+3) in exact SciPy order:
// reuses even/odd a and b loads across taps with zero mov/vext instructions (36 vs 64 loads).
template <Symmetry S, bool Fused>
SM_INLINE void four_consec_16(const double* a, const double* b, const double* w, Vec (&s)[8]) noexcept {
    const Vec w01 = load(w), w23 = load(w + 2);
    Vec ae0 = load(a), ao0 = load(a + 1);
    Vec be_prev = load(b - 2), bo_prev = load(b - 3);
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        const Vec be0 = load(b + 2 * i), bo0 = load(b - 1 + 2 * i);
        const Vec ae1 = load(a + 2 * i + 2), ao1 = load(a + 2 * i + 3);
        Vec v = s[i];
        v = step_d<Fused, 0>(v, pair_d<S>(ae0, be0), w01);
        v = step_d<Fused, 1>(v, pair_d<S>(ao0, bo0), w01);
        v = step_d<Fused, 0>(v, pair_d<S>(ae1, be_prev), w23);
        v = step_d<Fused, 1>(v, pair_d<S>(ao1, bo_prev), w23);
        s[i] = v;
        ae0 = ae1;
        ao0 = ao1;
        be_prev = be0;
        bo_prev = bo0;
    }
}

// 4 stride-2 symmetric taps (k, k+2, k+4, k+6) for bounded_sums: 22 vs 64 loads, zero spills/movs.
template <Symmetry S>
SM_INLINE void four_stride2_16(const double* a, const double* b, Vec w01, Vec w23, Vec (&s)[8]) noexcept {
    Vec a0 = load(a), a1 = load(a + 2), a2 = load(a + 4);
    Vec b3 = load(b - 6), b2 = load(b - 4), b1 = load(b - 2);
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        const Vec a3 = load(a + 2 * i + 6), b0 = load(b + 2 * i);
        Vec v = s[i];
        v = fma<0>(v, pair_d<S>(a0, b0), w01);
        v = fma<1>(v, pair_d<S>(a1, b1), w01);
        v = fma<0>(v, pair_d<S>(a2, b2), w23);
        v = fma<1>(v, pair_d<S>(a3, b3), w23);
        s[i] = v;
        a0 = a1; a1 = a2; a2 = a3;
        b3 = b2; b2 = b1; b1 = b0;
    }
}

template <Symmetry S>
SM_INLINE void three_stride2_16(const double* a, const double* b, Vec w01, Vec w2, Vec (&s)[8]) noexcept {
    Vec a0 = load(a), a1 = load(a + 2);
    Vec b2 = load(b - 4), b1 = load(b - 2);
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        const Vec a2 = load(a + 2 * i + 4), b0 = load(b + 2 * i);
        Vec v = s[i];
        v = fma<0>(v, pair_d<S>(a0, b0), w01);
        v = fma<1>(v, pair_d<S>(a1, b1), w01);
        v = fma<0>(v, pair_d<S>(a2, b2), w2);
        s[i] = v;
        a0 = a1; a1 = a2;
        b2 = b1; b1 = b0;
    }
}

template <Symmetry S>
SM_INLINE void two_stride2_16(const double* a, const double* b, Vec w01, Vec (&s)[8]) noexcept {
    Vec a0 = load(a), b1 = load(b - 2);
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        const Vec a1 = load(a + 2 * i + 2), b0 = load(b + 2 * i);
        Vec v = s[i];
        v = fma<0>(v, pair_d<S>(a0, b0), w01);
        v = fma<1>(v, pair_d<S>(a1, b1), w01);
        s[i] = v;
        a0 = a1; b1 = b0;
    }
}

// 8-accumulator exact step across 2 consecutive symmetric taps k and k+1:
// Keeps all 8 independent accumulators sum[0..7] in flight to completely hide the
// 6-cycle unfused fmul+fadd latency while sharing loads across all 16 outputs.
template <Symmetry S, bool Fused>
SM_INLINE void two_distances_16(const double* a, const double* b, const double* w, Vec (&s)[8]) noexcept {
    const Vec wv = load(w);
    SM_UNROLL for (size_t i = 0; i < 8; ++i)
        s[i] = step_d<Fused, 0>(s[i], pair_d<S>(load(a + 2 * i), load(b + 2 * i)), wv);
    SM_UNROLL for (size_t i = 0; i < 8; ++i)
        s[i] = step_d<Fused, 1>(s[i], pair_d<S>(load(a + 1 + 2 * i), load(b - 1 + 2 * i)), wv);
}

SM_INLINE void four_taps_8(const double* x, const double* w, Vec* s) noexcept {
    const Vec v = load(w), u = load(w + 2);
    const Vec x0 = load(x), x2 = load(x + 2), x4 = load(x + 4), x6 = load(x + 6);
    s[0] = fma<0>(s[0], x0, v);
    s[1] = fma<0>(s[1], x2, v);
    s[2] = fma<0>(s[2], x4, v);
    s[3] = fma<0>(s[3], x6, v);
    const Vec x1 = load(x + 1), x3 = load(x + 3), x5 = load(x + 5), x7 = load(x + 7);
    s[0] = fma<1>(s[0], x1, v);
    s[1] = fma<1>(s[1], x3, v);
    s[2] = fma<1>(s[2], x5, v);
    s[3] = fma<1>(s[3], x7, v);
    s[0] = fma<0>(s[0], x2, u);
    s[1] = fma<0>(s[1], x4, u);
    s[2] = fma<0>(s[2], x6, u);
    s[3] = fma<0>(s[3], load(x + 8), u);
    s[0] = fma<1>(s[0], x3, u);
    s[1] = fma<1>(s[1], x5, u);
    s[2] = fma<1>(s[2], x7, u);
    s[3] = fma<1>(s[3], load(x + 9), u);
}

template <Symmetry S>
SM_INLINE void exact_sums(const double* x, const double* w, size_t taps, Vec (&sum)[8]) noexcept {
    if constexpr (S == Symmetry::none) {
        const Vec wlast = splat(w + taps - 1);
        SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = mul(load(x + taps - 1 + 2 * i), wlast);
        size_t j = 0;
        for (; j + 4 < taps; j += 4) {
            four_taps_8(x + j, w + j, sum);
            four_taps_8(x + j + 8, w + j, sum + 4);
        }
        for (; j + 1 < taps; ++j) {
            const Vec wj = splat(w + j);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = fma<0>(sum[i], load(x + j + 2 * i), wj);
        }
    } else {
        const size_t half = taps / 2, unfused = half >= 10 ? half & ~size_t{7} : 0;
        const Vec whalf = splat(w + half);
        SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = mul(load(x + half + 2 * i), whalf);
        const double *a = x, *b = x + 2 * half;
        size_t k = 0;
        for (; k < unfused; k += 4, a += 4, b -= 4) four_consec_16<S, false>(a, b, w + k, sum);
        for (; k + 4 <= half; k += 4, a += 4, b -= 4) four_consec_16<S, true>(a, b, w + k, sum);
        for (; k + 2 <= half; k += 2, a += 2, b -= 2) two_distances_16<S, true>(a, b, w + k, sum);
        for (; k < half; ++k, ++a, --b) {
            const Vec wk = splat(w + k);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = fma<0>(sum[i], pair_d<S>(load(a + 2 * i), load(b + 2 * i)), wk);
        }
    }
}

// Bounded double-precision FMA kernel for float32 outputs: stride-2 register sharing
// cuts L1 loads 3x with zero spills while Higham's slack_factor covers any summation order.
template <Symmetry S>
SM_INLINE void bounded_sums(const double* x, const double* w, size_t taps, Vec below, Vec (&sum)[8]) noexcept {
    const size_t half = taps / 2;
    const Vec whalf = splat(w + half);
    SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = fma<0>(below, load(x + half + 2 * i), whalf);
    for (size_t m = 0; m < 2 && m < half; ++m) {
        size_t k = m;
        for (; k + 6 < half; k += 8) {
            const Vec w01 = {w[k], w[k + 2]}, w23 = {w[k + 4], w[k + 6]};
            four_stride2_16<S>(x + k, x + 2 * half - k, w01, w23, sum);
        }
        if (k + 4 < half) {
            const Vec w01 = {w[k], w[k + 2]}, w2 = {w[k + 4], 0.0};
            three_stride2_16<S>(x + k, x + 2 * half - k, w01, w2, sum);
        } else if (k + 2 < half) {
            const Vec w01 = {w[k], w[k + 2]};
            two_stride2_16<S>(x + k, x + 2 * half - k, w01, sum);
        } else if (k < half) {
            const Vec wk = splat(w + k);
            const double *a = x + k, *b = x + 2 * half - k;
            SM_UNROLL for (size_t i = 0; i < 8; ++i)
                sum[i] = fma<0>(sum[i], pair_d<S>(load(a + 2 * i), load(b + 2 * i)), wk);
        }
    }
}

template <Symmetry S, bool Stream>
[[gnu::noinline]] void exact_fallback_16(const double* x, const double* w, size_t taps, float* out) noexcept {
    Vec sum[8];
    exact_sums<S>(x, w, taps, sum);
    put_f64_16<Stream>(out, sum);
}

template <Symmetry S, bool Stream, class T>
[[gnu::noinline]] void exact_run(const double* x, const double* w, size_t taps, T* out, size_t n, double slack) noexcept { // n >= exact_block
    constexpr bool can_bound = std::is_same_v<T, float> && S != Symmetry::none;
    if constexpr (can_bound) {
        if (slack > 0.0) {
            const Vec below = vdupq_n_f64(-slack), span = vdupq_n_f64(2.0 * slack);
            // Align streaming stores to 32-byte boundaries when streaming.
            size_t at = 0;
            if constexpr (Stream) {
                const size_t mis = (reinterpret_cast<uintptr_t>(out) / sizeof(float)) & 7u;
                if (mis != 0) {
                    Vec sum[8];
                    bounded_sums<S>(x, w, taps, below, sum);
                    const uint32x4_t doubt = vorrq_u32(
                        put_bounded_f32_8<false>(out, sum[0], sum[1], sum[2], sum[3], span),
                        put_bounded_f32_8<false>(out + 8, sum[4], sum[5], sum[6], sum[7], span));
                    if (vmaxvq_u32(doubt)) [[unlikely]] exact_fallback_16<S, false>(x, w, taps, out);
                    const size_t step = 8 - mis;
                    at = (step + exact_block <= n) ? step : exact_block;
                }
            }
            for (; at + exact_block <= n; at += exact_block) {
                Vec sum[8];
                bounded_sums<S>(x + at, w, taps, below, sum);
                const uint32x4_t doubt = vorrq_u32(
                    put_bounded_f32_8<Stream>(out + at, sum[0], sum[1], sum[2], sum[3], span),
                    put_bounded_f32_8<Stream>(out + at + 8, sum[4], sum[5], sum[6], sum[7], span));
                if (vmaxvq_u32(doubt)) [[unlikely]] exact_fallback_16<S, Stream>(x + at, w, taps, out + at);
            }
            if (at < n) {
                const size_t tail = n - exact_block;
                Vec sum[8];
                bounded_sums<S>(x + tail, w, taps, below, sum);
                const uint32x4_t doubt = vorrq_u32(
                    put_bounded_f32_8<false>(out + tail, sum[0], sum[1], sum[2], sum[3], span),
                    put_bounded_f32_8<false>(out + tail + 8, sum[4], sum[5], sum[6], sum[7], span));
                if (vmaxvq_u32(doubt)) [[unlikely]] exact_fallback_16<S, false>(x + tail, w, taps, out + tail);
            }
            return;
        }
    }
    size_t at = 0;
    if constexpr (Stream) {
        const size_t align_elems = 32 / sizeof(T);
        const size_t mis = (reinterpret_cast<uintptr_t>(out) / sizeof(T)) & (align_elems - 1);
        if (mis != 0) {
            Vec sum[8];
            exact_sums<S>(x, w, taps, sum);
            put_f64_16<false>(out, sum);
            const size_t step = align_elems - mis;
            at = (step + exact_block <= n) ? step : exact_block;
        }
    }
    for (; at + exact_block <= n; at += exact_block) {
        Vec sum[8];
        exact_sums<S>(x + at, w, taps, sum);
        put_f64_16<Stream>(out + at, sum);
    }
    if (at < n) {
        const size_t tail = n - exact_block;
        Vec sum[8];
        exact_sums<S>(x + tail, w, taps, sum);
        put_f64_16<false>(out + tail, sum);
    }
}

struct Exact {
    using Sample = double;
    static constexpr size_t block = exact_block;
    const SavgolFilter& filter;
    double norm = 0.0, slack_factor = 0.0;
    bool stream = false;
    Exact(const SavgolFilter& f, bool use_stream) : filter(f), stream(use_stream) {
        for (size_t j = 0; j < f.window; ++j) norm += std::fabs(f.weights[j]);
        norm *= 1.0 + 0x1p-20;
        const size_t half = f.window / 2;
        slack_factor = 4.0 * static_cast<double>(half + 8) * 0x1p-53 * norm;
    }
    double slack_for(double peak) const noexcept {
        constexpr double most = 0x1p+127;
        if (filter.symmetry != Symmetry::none && peak > 0.0 && peak * norm < most && norm < most)
            return slack_factor * peak + 0x1p-1000;
        return 0.0;
    }
    template <class T>
    void dispatch(const double* x, T* out, size_t n, double slack) const noexcept {
        const auto w = filter.weights;
        const size_t win = filter.window;
        if (stream) {
            if (filter.symmetry == Symmetry::even) exact_run<Symmetry::even, true>(x, w, win, out, n, slack);
            else if (filter.symmetry == Symmetry::odd) exact_run<Symmetry::odd, true>(x, w, win, out, n, slack);
            else exact_run<Symmetry::none, true>(x, w, win, out, n, slack);
        } else {
            if (filter.symmetry == Symmetry::even) exact_run<Symmetry::even, false>(x, w, win, out, n, slack);
            else if (filter.symmetry == Symmetry::odd) exact_run<Symmetry::odd, false>(x, w, win, out, n, slack);
            else exact_run<Symmetry::none, false>(x, w, win, out, n, slack);
        }
    }
    void run_raw(const double* x, size_t, double* out, size_t n, std::vector<double>&) const noexcept {
        dispatch(x, out, n, 0.0);
    }
    void run_raw(const float* x, size_t, float* out, size_t n, std::vector<double>& buf) const {
        // Process in L1-resident strips of 2048 outputs, aligned to 32-byte (8-float) boundaries
        // after chunk 0 so every subsequent strip streams with zero misaligned head/tail blocks.
        constexpr size_t strip = 2048;
        const size_t win = filter.window;
        const size_t need = std::min(n, strip + 8) + win - 1;
        alignas(64) double stack_buf[strip + 8 + 128];
        double* dst_buf = stack_buf;
        if (need > sizeof(stack_buf) / sizeof(double)) {
            if (buf.size() < need) buf.resize(need);
            dst_buf = buf.data();
        }
        const size_t mis = (reinterpret_cast<uintptr_t>(out) / sizeof(float)) & 7u;
        const size_t first_bump = mis ? (8 - mis) : 0;
        for (size_t off = 0; off < n;) {
            size_t chunk = std::min(off == 0 ? strip + first_bump : strip, n - off);
            if (n - off - chunk > 0 && n - off - chunk < exact_block) chunk = n - off - exact_block;
            const float peak = to_double_with_peak(x + off, dst_buf, chunk + win - 1);
            dispatch(dst_buf, out + off, chunk, slack_for(static_cast<double>(peak)));
            off += chunk;
        }
    }
    template <class T>
    void run_extended(const double* x, size_t, T* out, size_t n) const noexcept {
        // Extended edge chunks are tiny (<= window); run exact non-streamed directly.
        const auto w = filter.weights;
        const size_t win = filter.window;
        if (filter.symmetry == Symmetry::even) exact_run<Symmetry::even, false>(x, w, win, out, n, 0.0);
        else if (filter.symmetry == Symmetry::odd) exact_run<Symmetry::odd, false>(x, w, win, out, n, 0.0);
        else exact_run<Symmetry::none, false>(x, w, win, out, n, 0.0);
    }
};

// ---- single precision (4-tap register sharing, fused input peak, streaming) -

template <bool Odd>
SM_INLINE float32x4_t fold_f32(float32x4_t a, float32x4_t b) noexcept {
    return Odd ? vsubq_f32(a, b) : vaddq_f32(a, b);
}

template <bool Odd, bool TrackPeak>
SM_INLINE void single_stride4_4(const float* a, const float* b, float32x4_t w,
                                float32x4_t (&sum)[8], float32x4_t (&other)[8], float32x4_t& in_peak) noexcept {
    float32x4_t b0 = vld1q_f32(a), b1 = vld1q_f32(a + 4), b2 = vld1q_f32(a + 8);
    float32x4_t u3 = vld1q_f32(b - 12), u2 = vld1q_f32(b - 8), u1 = vld1q_f32(b - 4);
    float32x4_t p0 = in_peak, p1 = in_peak;
    if constexpr (TrackPeak) {
        p0 = vmaxq_f32(p0, vabsq_f32(b0));
        p1 = vmaxq_f32(p1, vabsq_f32(b1));
        p0 = vmaxq_f32(p0, vabsq_f32(b2));
    }
    SM_UNROLL for (size_t i = 0; i < 8; i += 2) {
        const float32x4_t b3 = vld1q_f32(a + 4 * i + 12), b4 = vld1q_f32(a + 4 * i + 16);
        const float32x4_t u0 = vld1q_f32(b + 4 * i), un = vld1q_f32(b + 4 * i + 4);
        if constexpr (TrackPeak) {
            p0 = vmaxq_f32(p0, vabsq_f32(b3));
            p1 = vmaxq_f32(p1, vabsq_f32(b4));
        }
        sum[i]       = vfmaq_laneq_f32(sum[i],       fold_f32<Odd>(b0, u0), w, 0);
        other[i]     = vfmaq_laneq_f32(other[i],     fold_f32<Odd>(b1, u1), w, 1);
        sum[i + 1]   = vfmaq_laneq_f32(sum[i + 1],   fold_f32<Odd>(b1, un), w, 0);
        other[i + 1] = vfmaq_laneq_f32(other[i + 1], fold_f32<Odd>(b2, u0), w, 1);
        sum[i]       = vfmaq_laneq_f32(sum[i],       fold_f32<Odd>(b2, u2), w, 2);
        other[i]     = vfmaq_laneq_f32(other[i],     fold_f32<Odd>(b3, u3), w, 3);
        sum[i + 1]   = vfmaq_laneq_f32(sum[i + 1],   fold_f32<Odd>(b3, u1), w, 2);
        other[i + 1] = vfmaq_laneq_f32(other[i + 1], fold_f32<Odd>(b4, u2), w, 3);
        b0 = b2; b1 = b3; b2 = b4;
        u3 = u1; u2 = u0; u1 = un;
    }
    if constexpr (TrackPeak) in_peak = vmaxq_f32(p0, p1);
}

template <bool Odd, bool TrackPeak>
SM_INLINE void single_stride4_3(const float* a, const float* b, float32x4_t w,
                                float32x4_t (&sum)[8], float32x4_t (&other)[8], float32x4_t& in_peak) noexcept {
    float32x4_t b0 = vld1q_f32(a), b1 = vld1q_f32(a + 4);
    float32x4_t u2 = vld1q_f32(b - 8), u1 = vld1q_f32(b - 4);
    float32x4_t p0 = in_peak, p1 = in_peak;
    if constexpr (TrackPeak) {
        p0 = vmaxq_f32(p0, vabsq_f32(b0));
        p1 = vmaxq_f32(p1, vabsq_f32(b1));
    }
    SM_UNROLL for (size_t i = 0; i < 8; i += 2) {
        const float32x4_t b2 = vld1q_f32(a + 4 * i + 8), b3 = vld1q_f32(a + 4 * i + 12);
        const float32x4_t u0 = vld1q_f32(b + 4 * i), un = vld1q_f32(b + 4 * i + 4);
        if constexpr (TrackPeak) {
            p0 = vmaxq_f32(p0, vabsq_f32(b2));
            p1 = vmaxq_f32(p1, vabsq_f32(b3));
        }
        sum[i]       = vfmaq_laneq_f32(sum[i],       fold_f32<Odd>(b0, u0), w, 0);
        other[i]     = vfmaq_laneq_f32(other[i],     fold_f32<Odd>(b1, u1), w, 1);
        sum[i + 1]   = vfmaq_laneq_f32(sum[i + 1],   fold_f32<Odd>(b1, un), w, 0);
        other[i + 1] = vfmaq_laneq_f32(other[i + 1], fold_f32<Odd>(b2, u0), w, 1);
        sum[i]       = vfmaq_laneq_f32(sum[i],       fold_f32<Odd>(b2, u2), w, 2);
        sum[i + 1]   = vfmaq_laneq_f32(sum[i + 1],   fold_f32<Odd>(b3, u1), w, 2);
        b0 = b2; b1 = b3;
        u2 = u0; u1 = un;
    }
    if constexpr (TrackPeak) in_peak = vmaxq_f32(p0, p1);
}

template <bool Odd, bool TrackPeak>
SM_INLINE void single_stride4_2(const float* a, const float* b, float32x4_t w,
                                float32x4_t (&sum)[8], float32x4_t (&other)[8], float32x4_t& in_peak) noexcept {
    float32x4_t b0 = vld1q_f32(a), u1 = vld1q_f32(b - 4);
    if constexpr (TrackPeak) in_peak = vmaxq_f32(in_peak, vabsq_f32(b0));
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        const float32x4_t b1 = vld1q_f32(a + 4 * i + 4);
        const float32x4_t u0 = vld1q_f32(b + 4 * i);
        if constexpr (TrackPeak) in_peak = vmaxq_f32(in_peak, vabsq_f32(b1));
        sum[i] = vfmaq_laneq_f32(sum[i], fold_f32<Odd>(b0, u0), w, 0);
        other[i] = vfmaq_laneq_f32(other[i], fold_f32<Odd>(b1, u1), w, 1);
        b0 = b1; u1 = u0;
    }
}

template <bool Odd, bool Stream, size_t Window = 0, class T>
SM_INLINE void single_outputs(const float* x, const float* w, size_t taps, T* out,
                              float32x4_t& out_peak, float32x4_t& in_peak) noexcept {
    if constexpr (Window != 0) taps = Window;
    const size_t half = taps / 2;
    float32x4_t sum[8], other[8];
    SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = other[i] = vdupq_n_f32(0.0f);
    if constexpr (Window == 31 || Window == 51) {
        // Each vector holds one stride-four group. Preserve the two sums
        // and their tap order, including the shorter group at the end.
        const auto packed = vld4q_f32(w);
        if constexpr (Window == 31) {
            single_stride4_4<Odd, true>(x, x + 30, packed.val[0], sum, other, in_peak);
            single_stride4_4<Odd, false>(x + 1, x + 29, packed.val[1], sum, other, in_peak);
            single_stride4_4<Odd, false>(x + 2, x + 28, packed.val[2], sum, other, in_peak);
            single_stride4_3<Odd, false>(x + 3, x + 27, packed.val[3], sum, other, in_peak);
        } else {
            const auto rest = vld4q_f32(w + 16);
            single_stride4_4<Odd, true>(x, x + 50, packed.val[0], sum, other, in_peak);
            single_stride4_3<Odd, false>(x + 16, x + 34, rest.val[0], sum, other, in_peak);
            SM_UNROLL for (size_t m = 1; m < 4; ++m) {
                single_stride4_4<Odd, false>(x + m, x + 50 - m, packed.val[m], sum, other, in_peak);
                single_stride4_2<Odd, false>(x + m + 16, x + 34 - m, rest.val[m], sum, other, in_peak);
            }
        }
    } else for (size_t m = 0; m < 4 && m < half; ++m) {
        size_t k = m;
        bool tracked = (m != 0);
        for (; k + 12 < half; k += 16) {
            const float32x4_t wv = {w[k], w[k + 4], w[k + 8], w[k + 12]};
            if (!tracked) {
                single_stride4_4<Odd, true>(x + k, x + taps - 1 - k, wv, sum, other, in_peak);
                tracked = true;
            } else {
                single_stride4_4<Odd, false>(x + k, x + taps - 1 - k, wv, sum, other, in_peak);
            }
        }
        if (k + 8 < half) {
            const float32x4_t wv = {w[k], w[k + 4], w[k + 8], 0.0f};
            if (!tracked) {
                single_stride4_3<Odd, true>(x + k, x + taps - 1 - k, wv, sum, other, in_peak);
                tracked = true;
            } else {
                single_stride4_3<Odd, false>(x + k, x + taps - 1 - k, wv, sum, other, in_peak);
            }
        } else if (k + 4 < half) {
            const float32x4_t wv = {w[k], w[k + 4], 0.0f, 0.0f};
            if (!tracked) {
                single_stride4_2<Odd, true>(x + k, x + taps - 1 - k, wv, sum, other, in_peak);
                tracked = true;
            } else {
                single_stride4_2<Odd, false>(x + k, x + taps - 1 - k, wv, sum, other, in_peak);
            }
        } else if (k < half) {
            const float32x4_t wk = vdupq_n_f32(w[k]);
            const float *a = x + k, *b = x + taps - 1 - k;
            if (!tracked) {
                SM_UNROLL for (size_t i = 0; i < 8; ++i) {
                    const float32x4_t va = vld1q_f32(a + 4 * i);
                    in_peak = vmaxq_f32(in_peak, vabsq_f32(va));
                    sum[i] = vfmaq_f32(sum[i], fold_f32<Odd>(va, vld1q_f32(b + 4 * i)), wk);
                }
            } else {
                SM_UNROLL for (size_t i = 0; i < 8; ++i)
                    sum[i] = vfmaq_f32(sum[i], fold_f32<Odd>(vld1q_f32(a + 4 * i), vld1q_f32(b + 4 * i)), wk);
            }
        }
    }
    if (half == 0) {
        SM_UNROLL for (size_t i = 0; i < 8; ++i) in_peak = vmaxq_f32(in_peak, vabsq_f32(vld1q_f32(x + 4 * i)));
    }
    if (taps % 2) {
        const float wh = w[half];
        SM_UNROLL for (size_t i = 0; i < 8; ++i) other[i] = vfmaq_n_f32(other[i], vld1q_f32(x + half + 4 * i), wh);
    }
    SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vaddq_f32(sum[i], other[i]);
    put_f32_32<Stream>(out, sum);
    float32x4_t p0 = vabsq_f32(sum[0]), p1 = vabsq_f32(sum[1]);
    SM_UNROLL for (size_t i = 2; i < 8; i += 2) {
        p0 = vmaxq_f32(p0, vabsq_f32(sum[i]));
        p1 = vmaxq_f32(p1, vabsq_f32(sum[i + 1]));
    }
    out_peak = vmaxq_f32(out_peak, vmaxq_f32(p0, p1));
}

inline float largest_tail(const float* x, size_t n) noexcept {
    float32x4_t peak = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(x + i)));
    float result = vmaxvq_f32(peak);
    for (; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > result || std::isnan(a)) result = a;
    }
    return result;
}

template <bool Odd, bool Stream, class T>
void single_run(const float* x, size_t samples, const float* __restrict__ w, size_t taps, T* out, size_t n,
                float& in_max, float& out_max) noexcept { // n >= single_block
    float32x4_t out_peak = vdupq_n_f32(0.0f), in_peak = vdupq_n_f32(0.0f);
    size_t at = 0;
    if constexpr (Stream) {
        // Align to 32-byte boundary for clean stnp pairs (8 floats or 4 doubles).
        const size_t align_elems = 32 / sizeof(T);
        const size_t mis = (reinterpret_cast<uintptr_t>(out) / sizeof(T)) & (align_elems - 1);
        if (mis != 0) {
            single_outputs<Odd, false>(x, w, taps, out, out_peak, in_peak);
            const size_t step = align_elems - mis;
            at = (step + single_block <= n) ? step : single_block;
        }
    }
    // Hoist the weights and omit the variable tap loop on common windows.
    // Keep each loop out of line so it gets its own register allocation.
    const auto bulk = [&]<size_t Window>() __attribute__((noinline)) {
        for (; at + single_block <= n; at += single_block)
            single_outputs<Odd, Stream, Window>(x + at, w, taps, out + at, out_peak, in_peak);
    };
    switch (taps) {
    case 15: bulk.template operator()<15>(); break;
    case 31: bulk.template operator()<31>(); break;
    case 51: bulk.template operator()<51>(); break;
    default: bulk.template operator()<0>(); break;
    }
    if (at < n)
        single_outputs<Odd, false>(x + n - single_block, w, taps, out + n - single_block, out_peak, in_peak);
    // Cover the trailing taps - 1 input samples not reached by x + at (for m = 0).
    float ip = vmaxvq_f32(in_peak);
    if (samples > n) {
        const float tp = largest_tail(x + n, samples - n);
        if (tp > ip || std::isnan(tp)) ip = tp;
    }
    in_max = ip;
    out_max = vmaxvq_f32(out_peak);
}

struct Single {
    using Sample = float;
    static constexpr size_t block = single_block;
    const SavgolFilter& filter;
    std::vector<float> weights;
    float input_peak = 0.0f, output_peak = 0.0f;
    bool finite = true;
    bool stream = false;
    Single(const SavgolFilter& f, bool use_stream) : filter(f), weights(f.weights, f.weights + f.window), stream(use_stream) {}
    template <bool Stream, class T>
    void dispatch(const float* x, size_t samples, T* out, size_t n) noexcept {
        float ip = 0.0f, op = 0.0f;
        if (filter.symmetry == Symmetry::odd) single_run<true, Stream>(x, samples, weights.data(), filter.window, out, n, ip, op);
        else single_run<false, Stream>(x, samples, weights.data(), filter.window, out, n, ip, op);
        if (ip <= FLT_MAX && op <= FLT_MAX) {
            input_peak = std::max(input_peak, ip);
            output_peak = std::max(output_peak, op);
        } else {
            finite = false;
        }
    }
    void run_raw(const float* x, size_t samples, float* out, size_t n, std::vector<float>&) noexcept {
        if (stream) dispatch<true>(x, samples, out, n);
        else dispatch<false>(x, samples, out, n);
    }
    void run_raw(const double* x, size_t, double* out, size_t n, std::vector<float>& buf) {
        // Align chunk boundaries to 32 bytes (4 doubles) so every 4096-element strip streams
        // cleanly with zero extra head/tail misalignment blocks.
        constexpr size_t strip = 4096;
        const size_t win = filter.window;
        const size_t need = std::min(n, strip + 4) + win - 1;
        if (buf.size() < need) buf.resize(need);
        const size_t mis = (reinterpret_cast<uintptr_t>(out) / sizeof(double)) & 3u;
        const size_t first_bump = mis ? (4 - mis) : 0;
        for (size_t off = 0; off < n;) {
            size_t chunk = std::min(off == 0 ? strip + first_bump : strip, n - off);
            if (n - off - chunk > 0 && n - off - chunk < single_block) chunk = n - off - single_block;
            to_float(x + off, buf.data(), chunk + win - 1);
            if (stream) dispatch<true>(buf.data(), chunk + win - 1, out + off, chunk);
            else dispatch<false>(buf.data(), chunk + win - 1, out + off, chunk);
            off += chunk;
        }
    }
    template <class T>
    void run_extended(const float* x, size_t samples, T* out, size_t n) noexcept {
        dispatch<false>(x, samples, out, n);
    }
};

// ---- lines -------------------------------------------------------------------

template <class T>
bool fitted_end(const double* map, size_t half, size_t window, const T* x, T* out) {
    constexpr T limit = std::is_same_v<T, float> ? 0x1p100f : static_cast<T>(0x1p1000);
    bool finite = true;
    for (size_t j = 0; j < window; ++j) finite &= std::fabs(x[j]) <= limit;
    for (size_t r = 0; r < half; ++r) {
        const double* const w = map + r * window;
        float64x2_t sum[4] = {};
        size_t j = 0;
        for (; j + 8 <= window; j += 8) {
            float64x2_t v[4];
            if constexpr (std::is_same_v<T, double>) {
                SM_UNROLL for (size_t i = 0; i < 4; ++i) v[i] = vld1q_f64(x + j + 2 * i);
            } else {
                const float32x4_t lo = vld1q_f32(x + j), hi = vld1q_f32(x + j + 4);
                v[0] = vcvt_f64_f32(vget_low_f32(lo)), v[1] = vcvt_high_f64_f32(lo);
                v[2] = vcvt_f64_f32(vget_low_f32(hi)), v[3] = vcvt_high_f64_f32(hi);
            }
            SM_UNROLL for (size_t i = 0; i < 4; ++i) sum[i] = vfmaq_f64(sum[i], v[i], vld1q_f64(w + j + 2 * i));
        }
        double total = vaddvq_f64(vaddq_f64(vaddq_f64(sum[0], sum[1]), vaddq_f64(sum[2], sum[3])));
        for (; j < window; ++j) total = std::fma(static_cast<double>(x[j]), w[j], total);
        out[r] = static_cast<T>(total);
        finite &= std::isfinite(out[r]);
    }
    return finite;
}

template <class Engine, class T, class Finish>
bool filter_lines(const SavgolFilter& filter, const T* in, T* out, uint64_t lines, uint64_t length, Finish&& finish) {
    using Sample = typename Engine::Sample;
    const size_t window = filter.window, half = window / 2;
    const bool fitted = filter.left != nullptr;
    const uint64_t head = fitted ? half : filter.before, tail = fitted ? half : window - 1 - filter.before;
    const uint64_t inner = length - head - tail;
    const unsigned max_l = parallel::choose_lanes(lines * length * (half + 1), uint64_t{1} << 18);
    // Keep whole lines as single items when there are plenty of lines (avoids atomic overhead & overlap).
    // Split long lines when there are fewer lines than 2 * lanes so all P-cores stay busy.
    const uint64_t target_chunks = uint64_t{max_l} * 8;
    const uint64_t runs = lines >= target_chunks
                              ? 1
                              : std::max<uint64_t>(1, std::min<uint64_t>((inner + 16383) / 16384,
                                                                         (target_chunks + lines - 1) / lines));
    const uint64_t items = lines * runs;
    const uint64_t claim = std::max<uint64_t>(1, items / (uint64_t{max_l} * 8));
    const bool use_stream = lines * length * sizeof(T) >= stream_threshold_bytes;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> good{true};
    const unsigned lanes = static_cast<unsigned>(std::min<uint64_t>(max_l, (items + claim - 1) / claim));
    parallel::run_lanes(lanes, [&](unsigned) {
        Engine engine(filter, use_stream);
        std::vector<Sample> buffer, ends;
        std::vector<T> result;
        bool finite = true;
        for (uint64_t first; (first = next.fetch_add(claim, std::memory_order_relaxed)) < items &&
                             good.load(std::memory_order_relaxed);) {
            const uint64_t stop_item = std::min(items, first + claim);
            for (uint64_t item = first; item < stop_item; ++item) {
                const uint64_t line = item / runs, run = item % runs;
                const T* const x = in + line * length;
                T* const y = out + line * length;
                const uint64_t begin = head + inner * run / runs, end = head + inner * (run + 1) / runs;
                const size_t n = end - begin, reach = n + window - 1;
                engine.run_raw(x + begin - filter.before, reach, y + begin, n, buffer);
                if (fitted) {
                    if (run == 0) finite &= fitted_end(filter.left, half, window, x, y);
                    if (run + 1 == runs) finite &= fitted_end(filter.right, half, window, x + length - window, y + length - half);
                    continue;
                }
                const auto extended = [&](uint64_t from, size_t outputs) {
                    ends.resize(outputs + window - 1);
                    result.resize(outputs);
                    for (size_t t = 0; t < ends.size(); ++t) {
                        int64_t at = static_cast<int64_t>(from + t) - static_cast<int64_t>(filter.before);
                        if (at < 0 || at >= static_cast<int64_t>(length))
                            at = ndimage::extend(at, static_cast<int64_t>(length), filter.mode);
                        ends[t] = static_cast<Sample>(at < 0 ? filter.cval : static_cast<double>(x[at]));
                    }
                    engine.run_extended(ends.data(), ends.size(), result.data(), outputs);
                };
                if (run == 0 && head) {
                    extended(0, std::max<size_t>(head, Engine::block));
                    std::copy_n(result.data(), head, y);
                }
                if (run + 1 == runs && tail) {
                    const size_t outputs = std::max<size_t>(tail, Engine::block);
                    extended(length - outputs, outputs);
                    std::copy_n(result.data() + outputs - tail, tail, y + length - tail);
                }
            }
            if (!finite) good.store(false, std::memory_order_relaxed);
        }
        finish(engine);
    });
    return good.load();
}
} // namespace

template <class T>
bool savgol_exact(const SavgolFilter& filter, const T* in, T* out, uint64_t lines, uint64_t length) {
    return filter_lines<Exact>(filter, in, out, lines, length, [](const Exact&) {});
}

template <class T>
bool savgol_single(const SavgolFilter& filter, const T* in, T* out, uint64_t lines, uint64_t length) {
    if (filter.symmetry == Symmetry::none || filter.window > 255) return false;
    double gain = 0.0, sum = 0.0;
    for (size_t j = 0; j < filter.window; ++j) {
        gain += std::fabs(filter.weights[j]);
        sum += filter.weights[j];
    }
    if (!(gain >= 0x1p-40 && gain <= 0x1p40)) return false;
    if (filter.symmetry == Symmetry::even && std::fabs(sum) < gain / 4) return false;
    std::atomic<float> input_peak{0.0f}, output_peak{0.0f};
    std::atomic<bool> finite{true};
    const auto raise = [](std::atomic<float>& peak, float value) {
        for (float seen = peak.load(); seen < value && !peak.compare_exchange_weak(seen, value);) {}
    };
    if (!filter_lines<Single>(filter, in, out, lines, length, [&](const Single& engine) {
            raise(input_peak, engine.input_peak);
            raise(output_peak, engine.output_peak);
            if (!engine.finite) finite.store(false);
        }))
        return false;
    const float x = input_peak.load(), y = output_peak.load();
    return finite.load() && x >= 0x1p-80f && x <= 0x1p80f && y >= gain * x / 16;
}
#else
template <class T>
bool savgol_exact(const SavgolFilter&, const T*, T*, uint64_t, uint64_t) { return false; }
template <class T>
bool savgol_single(const SavgolFilter&, const T*, T*, uint64_t, uint64_t) { return false; }
#endif
template bool savgol_exact(const SavgolFilter&, const float*, float*, uint64_t, uint64_t);
template bool savgol_exact(const SavgolFilter&, const double*, double*, uint64_t, uint64_t);
template bool savgol_single(const SavgolFilter&, const float*, float*, uint64_t, uint64_t);
template bool savgol_single(const SavgolFilter&, const double*, double*, uint64_t, uint64_t);
} // namespace sm::detail::signal
