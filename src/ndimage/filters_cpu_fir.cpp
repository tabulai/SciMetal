#include "filters_cpu_fir.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <bit>
#include <cmath>
#include <cstring>

namespace sm::detail::ndimage::fir {
namespace {
using F4 = float32x4_t;
#define SM_UNROLL _Pragma("clang loop unroll(full)")

// Output sinks: 8 elements (2 F4 vectors) at a time.
struct PutF32 {
    using Type = float;
    static inline __attribute__((always_inline)) void put8(float* p, F4 a, F4 b) noexcept {
        vst1q_f32(p, a);
        vst1q_f32(p + 4, b);
    }
};
struct PutF32Stream {
    using Type = float;
    static inline __attribute__((always_inline)) void put8(float* p, F4 a, F4 b) noexcept {
        nt::store_f32(p, a, b);
    }
};
struct PutF64 {
    using Type = double;
    static inline __attribute__((always_inline)) void put8(double* p, F4 a, F4 b) noexcept {
        vst1q_f64(p, vcvt_f64_f32(vget_low_f32(a)));
        vst1q_f64(p + 2, vcvt_high_f64_f32(a));
        vst1q_f64(p + 4, vcvt_f64_f32(vget_low_f32(b)));
        vst1q_f64(p + 6, vcvt_high_f64_f32(b));
    }
};
struct PutF64Stream {
    using Type = double;
    static inline __attribute__((always_inline)) void put8(double* p, F4 a, F4 b) noexcept {
        nt::store_f64(p, vcvt_f64_f32(vget_low_f32(a)), vcvt_high_f64_f32(a));
        nt::store_f64(p + 4, vcvt_f64_f32(vget_low_f32(b)), vcvt_high_f64_f32(b));
    }
};
struct PutU8 {
    using Type = uint8_t;
    static inline __attribute__((always_inline)) void put8(uint8_t* p, F4 a, F4 b) noexcept {
        const int16x8_t v = vcombine_s16(vmovn_s32(vcvtq_s32_f32(a)), vmovn_s32(vcvtq_s32_f32(b)));
        vst1_u8(p, vreinterpret_u8_s8(vmovn_s16(v)));
    }
};
struct PutU16 {
    using Type = uint16_t;
    static inline __attribute__((always_inline)) void put8(uint16_t* p, F4 a, F4 b) noexcept {
        const int16x8_t v = vcombine_s16(vmovn_s32(vcvtq_s32_f32(a)), vmovn_s32(vcvtq_s32_f32(b)));
        vst1q_u16(p, vreinterpretq_u16_s16(v));
    }
};

template <uint32_t KIND> inline __attribute__((always_inline)) F4 fold(F4 below, F4 above) noexcept {
    return KIND == SM_NDIMAGE_SYMMETRY_ODD ? vsubq_f32(below, above) : vaddq_f32(below, above);
}

// Four rows of outputs, 8 columns (2 F4 vectors), from in[0 .. taps + 2].
// Halves L1 loads per output vs down_two: only 2 loads (NONE) or 4 loads (EVEN/ODD) per 32 outputs!
constexpr size_t down4_block = 8;
template <uint32_t KIND, class Sink>
inline __attribute__((always_inline)) void down_four_block(const float* const* in, const float* w, size_t taps, size_t x,
                                                           typename Sink::Type* out0, typename Sink::Type* out1,
                                                           typename Sink::Type* out2, typename Sink::Type* out3) noexcept {
    F4 s0[2], s1[2], s2[2], s3[2];
    const F4 start = vdupq_n_f32(w[taps]);
    if constexpr (KIND == SM_NDIMAGE_SYMMETRY_NONE) {
        const F4 wlast = vdupq_n_f32(w[taps - 1]);
        F4 b0[2], b1[2], b2[2], b3[2];
        SM_UNROLL for (size_t i = 0; i < 2; ++i) {
            s0[i] = vfmaq_f32(start, vld1q_f32(in[taps - 1] + x + 4 * i), wlast);
            s1[i] = vfmaq_f32(start, vld1q_f32(in[taps] + x + 4 * i), wlast);
            s2[i] = vfmaq_f32(start, vld1q_f32(in[taps + 1] + x + 4 * i), wlast);
            s3[i] = vfmaq_f32(start, vld1q_f32(in[taps + 2] + x + 4 * i), wlast);
        }
        if (taps > 1) {
            SM_UNROLL for (size_t i = 0; i < 2; ++i) {
                b0[i] = vld1q_f32(in[0] + x + 4 * i);
                b1[i] = vld1q_f32(in[1] + x + 4 * i);
                b2[i] = vld1q_f32(in[2] + x + 4 * i);
            }
        }
        auto step = [&](size_t j, F4 wv, auto lane_tag, F4* r0, F4* r1, F4* r2, F4* r3) __attribute__((always_inline)) {
            constexpr int L = decltype(lane_tag)::value;
            const float* const p = in[j + 3] + x;
            SM_UNROLL for (size_t i = 0; i < 2; ++i) {
                r3[i] = vld1q_f32(p + 4 * i);
                s0[i] = vfmaq_laneq_f32(s0[i], r0[i], wv, L);
                s1[i] = vfmaq_laneq_f32(s1[i], r1[i], wv, L);
                s2[i] = vfmaq_laneq_f32(s2[i], r2[i], wv, L);
                s3[i] = vfmaq_laneq_f32(s3[i], r3[i], wv, L);
            }
        };
        size_t j = 0;
        for (; j + 4 < taps; j += 4) {
            const F4 wv = vld1q_f32(w + j);
            step(j, wv, std::integral_constant<int, 0>{}, b0, b1, b2, b3);
            step(j + 1, wv, std::integral_constant<int, 1>{}, b1, b2, b3, b0);
            step(j + 2, wv, std::integral_constant<int, 2>{}, b2, b3, b0, b1);
            step(j + 3, wv, std::integral_constant<int, 3>{}, b3, b0, b1, b2);
        }
        for (; j + 1 < taps; ++j) {
            const F4 wj = vdupq_n_f32(w[j]);
            const float* const p = in[j + 3] + x;
            SM_UNROLL for (size_t i = 0; i < 2; ++i) {
                b3[i] = vld1q_f32(p + 4 * i);
                s0[i] = vfmaq_f32(s0[i], b0[i], wj);
                s1[i] = vfmaq_f32(s1[i], b1[i], wj);
                s2[i] = vfmaq_f32(s2[i], b2[i], wj);
                s3[i] = vfmaq_f32(s3[i], b3[i], wj);
                b0[i] = b1[i];
                b1[i] = b2[i];
                b2[i] = b3[i];
            }
        }
    } else {
        const size_t radius = taps / 2, last = taps - 1;
        const F4 wc = vdupq_n_f32(w[radius]);
        F4 b0[2], b1[2], b2[2], b3[2];
        F4 a0[2], a1[2], a2[2], a3[2];
        SM_UNROLL for (size_t i = 0; i < 2; ++i) {
            s0[i] = vfmaq_f32(start, vld1q_f32(in[radius] + x + 4 * i), wc);
            s1[i] = vfmaq_f32(start, vld1q_f32(in[radius + 1] + x + 4 * i), wc);
            s2[i] = vfmaq_f32(start, vld1q_f32(in[radius + 2] + x + 4 * i), wc);
            s3[i] = vfmaq_f32(start, vld1q_f32(in[radius + 3] + x + 4 * i), wc);
        }
        if (radius > 0) {
            SM_UNROLL for (size_t i = 0; i < 2; ++i) {
                b0[i] = vld1q_f32(in[0] + x + 4 * i);
                b1[i] = vld1q_f32(in[1] + x + 4 * i);
                b2[i] = vld1q_f32(in[2] + x + 4 * i);
                a1[i] = vld1q_f32(in[last + 1] + x + 4 * i);
                a2[i] = vld1q_f32(in[last + 2] + x + 4 * i);
                a3[i] = vld1q_f32(in[last + 3] + x + 4 * i);
            }
        }
        auto step = [&](size_t j, F4 wv, auto lane_tag, F4* l0, F4* l1, F4* l2, F4* l3,
                        F4* u0, F4* u1, F4* u2, F4* u3) __attribute__((always_inline)) {
            constexpr int L = decltype(lane_tag)::value;
            const float *const pl = in[j + 3] + x, *const pu = in[last - j] + x;
            SM_UNROLL for (size_t i = 0; i < 2; ++i) {
                l3[i] = vld1q_f32(pl + 4 * i);
                u0[i] = vld1q_f32(pu + 4 * i);
                s0[i] = vfmaq_laneq_f32(s0[i], fold<KIND>(l0[i], u0[i]), wv, L);
                s1[i] = vfmaq_laneq_f32(s1[i], fold<KIND>(l1[i], u1[i]), wv, L);
                s2[i] = vfmaq_laneq_f32(s2[i], fold<KIND>(l2[i], u2[i]), wv, L);
                s3[i] = vfmaq_laneq_f32(s3[i], fold<KIND>(l3[i], u3[i]), wv, L);
            }
        };
        size_t j = 0;
        for (; j + 4 <= radius; j += 4) {
            const F4 wv = vld1q_f32(w + j);
            step(j, wv, std::integral_constant<int, 0>{}, b0, b1, b2, b3, a0, a1, a2, a3);
            step(j + 1, wv, std::integral_constant<int, 1>{}, b1, b2, b3, b0, a3, a0, a1, a2);
            step(j + 2, wv, std::integral_constant<int, 2>{}, b2, b3, b0, b1, a2, a3, a0, a1);
            step(j + 3, wv, std::integral_constant<int, 3>{}, b3, b0, b1, b2, a1, a2, a3, a0);
        }
        for (; j < radius; ++j) {
            const F4 wj = vdupq_n_f32(w[j]);
            const float *const pl = in[j + 3] + x, *const pu = in[last - j] + x;
            SM_UNROLL for (size_t i = 0; i < 2; ++i) {
                b3[i] = vld1q_f32(pl + 4 * i);
                a0[i] = vld1q_f32(pu + 4 * i);
                s0[i] = vfmaq_f32(s0[i], fold<KIND>(b0[i], a0[i]), wj);
                s1[i] = vfmaq_f32(s1[i], fold<KIND>(b1[i], a1[i]), wj);
                s2[i] = vfmaq_f32(s2[i], fold<KIND>(b2[i], a2[i]), wj);
                s3[i] = vfmaq_f32(s3[i], fold<KIND>(b3[i], a3[i]), wj);
                b0[i] = b1[i];
                b1[i] = b2[i];
                b2[i] = b3[i];
                a3[i] = a2[i];
                a2[i] = a1[i];
                a1[i] = a0[i];
            }
        }
    }
    Sink::put8(out0, s0[0], s0[1]);
    Sink::put8(out1, s1[0], s1[1]);
    Sink::put8(out2, s2[0], s2[1]);
    Sink::put8(out3, s3[0], s3[1]);
}

template <uint32_t KIND, class Sink>
void down4(const float* const* in, const float* w, size_t taps, size_t first, size_t width,
           void* o0, void* o1, void* o2, void* o3) noexcept {
    using Out = typename Sink::Type;
    Out *out0 = static_cast<Out*>(o0), *out1 = static_cast<Out*>(o1),
        *out2 = static_cast<Out*>(o2), *out3 = static_cast<Out*>(o3);
    size_t x = 0;
    for (; x + down4_block <= width; x += down4_block)
        down_four_block<KIND, Sink>(in, w, taps, first + x, out0 + x, out1 + x, out2 + x, out3 + x);
    if (x == width) return;
    Out t0[down4_block], t1[down4_block], t2[down4_block], t3[down4_block];
    down_four_block<KIND, Sink>(in, w, taps, first + x, t0, t1, t2, t3);
    const size_t n = (width - x) * sizeof(Out);
    std::memcpy(out0 + x, t0, n);
    std::memcpy(out1 + x, t1, n);
    std::memcpy(out2 + x, t2, n);
    std::memcpy(out3 + x, t3, n);
}

// Two rows of outputs, 16 columns, from in[0 .. taps].
constexpr size_t down_block = 16;
template <uint32_t KIND, class Sink>
inline __attribute__((always_inline)) void down_two_block(const float* const* in, const float* w, size_t taps, size_t x,
                                                          typename Sink::Type* out0, typename Sink::Type* out1) noexcept {
    F4 s0[4], s1[4], below[2][4], above[2][4];
    const F4 start = vdupq_n_f32(w[taps]);
    if constexpr (KIND == SM_NDIMAGE_SYMMETRY_NONE) {
        const F4 wlast = vdupq_n_f32(w[taps - 1]);
        SM_UNROLL for (size_t i = 0; i < 4; ++i) {
            s0[i] = vfmaq_f32(start, vld1q_f32(in[taps - 1] + x + 4 * i), wlast);
            s1[i] = vfmaq_f32(start, vld1q_f32(in[taps] + x + 4 * i), wlast);
            below[0][i] = vld1q_f32(in[0] + x + 4 * i);
        }
        const auto step = [&](size_t j, F4* b0, F4* b1) __attribute__((always_inline)) {
            const float* const next = in[j + 1] + x;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 4; ++i) {
                b1[i] = vld1q_f32(next + 4 * i);
                s0[i] = vfmaq_f32(s0[i], b0[i], wj);
                s1[i] = vfmaq_f32(s1[i], b1[i], wj);
            }
        };
        size_t j = 0;
        for (; j + 2 < taps; j += 2) step(j, below[0], below[1]), step(j + 1, below[1], below[0]);
        if (j + 1 < taps) step(j, below[0], below[1]);
    } else {
        const size_t radius = taps / 2, last = taps - 1;
        const F4 wc = vdupq_n_f32(w[radius]);
        SM_UNROLL for (size_t i = 0; i < 4; ++i) {
            s0[i] = vfmaq_f32(start, vld1q_f32(in[radius] + x + 4 * i), wc);
            s1[i] = vfmaq_f32(start, vld1q_f32(in[radius + 1] + x + 4 * i), wc);
            below[0][i] = vld1q_f32(in[0] + x + 4 * i);
            above[0][i] = vld1q_f32(in[taps] + x + 4 * i);
        }
        const auto step = [&](size_t j, F4* b0, F4* b1, F4* a0, F4* a1) __attribute__((always_inline)) {
            const float *const lower = in[j + 1] + x, *const upper = in[last - j] + x;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 4; ++i) {
                b1[i] = vld1q_f32(lower + 4 * i);
                a0[i] = vld1q_f32(upper + 4 * i);
                s0[i] = vfmaq_f32(s0[i], fold<KIND>(b0[i], a0[i]), wj);
                s1[i] = vfmaq_f32(s1[i], fold<KIND>(b1[i], a1[i]), wj);
            }
        };
        size_t j = 0;
        for (; j + 2 <= radius; j += 2)
            step(j, below[0], below[1], above[1], above[0]), step(j + 1, below[1], below[0], above[0], above[1]);
        if (j < radius) step(j, below[0], below[1], above[1], above[0]);
    }
    Sink::put8(out0, s0[0], s0[1]);
    Sink::put8(out0 + 8, s0[2], s0[3]);
    Sink::put8(out1, s1[0], s1[1]);
    Sink::put8(out1 + 8, s1[2], s1[3]);
}

template <uint32_t KIND, class Sink>
void down2(const float* const* in, const float* w, size_t taps, size_t first, size_t width, void* o0, void* o1) noexcept {
    using Out = typename Sink::Type;
    Out *out0 = static_cast<Out*>(o0), *out1 = static_cast<Out*>(o1);
    size_t x = 0;
    for (; x + down_block <= width; x += down_block) down_two_block<KIND, Sink>(in, w, taps, first + x, out0 + x, out1 + x);
    if (x == width) return;
    Out tail0[down_block], tail1[down_block];
    down_two_block<KIND, Sink>(in, w, taps, first + x, tail0, tail1);
    std::memcpy(out0 + x, tail0, (width - x) * sizeof(Out));
    std::memcpy(out1 + x, tail1, (width - x) * sizeof(Out));
}

// Fused dual vertical pass (SPLIT): computes two symmetric/antisymmetric filters
// over the same input rows in ONE sweep, sharing all loads (and pair sums when KIND1 == KIND2!).
template <uint32_t KIND1, uint32_t KIND2>
inline __attribute__((always_inline)) void down_two_dual_block(const float* const* in, const float* w1, const float* w2,
                                                               size_t taps, size_t x, float* o1_0, float* o1_1,
                                                               float* o2_0, float* o2_1) noexcept {
    F4 s1_0[2], s1_1[2], s2_0[2], s2_1[2];
    F4 b0[2], b1[2], a0[2], a1[2];
    const size_t radius = taps / 2, last = taps - 1;
    const F4 start1 = vdupq_n_f32(w1[taps]), start2 = vdupq_n_f32(w2[taps]);
    const F4 wc1 = vdupq_n_f32(w1[radius]), wc2 = vdupq_n_f32(w2[radius]);
    SM_UNROLL for (size_t i = 0; i < 2; ++i) {
        const F4 c0 = vld1q_f32(in[radius] + x + 4 * i);
        const F4 c1 = vld1q_f32(in[radius + 1] + x + 4 * i);
        s1_0[i] = vfmaq_f32(start1, c0, wc1);
        s1_1[i] = vfmaq_f32(start1, c1, wc1);
        s2_0[i] = vfmaq_f32(start2, c0, wc2);
        s2_1[i] = vfmaq_f32(start2, c1, wc2);
        b0[i] = vld1q_f32(in[0] + x + 4 * i);
        a0[i] = vld1q_f32(in[taps] + x + 4 * i);
    }
    auto step = [&](size_t j, F4 wv1, F4 wv2, auto lane_tag, F4* lb, F4* nb, F4* la, F4* ua) __attribute__((always_inline)) {
        constexpr int L = decltype(lane_tag)::value;
        const float *const pl = in[j + 1] + x, *const pu = in[last - j] + x;
        SM_UNROLL for (size_t i = 0; i < 2; ++i) {
            nb[i] = vld1q_f32(pl + 4 * i);
            la[i] = vld1q_f32(pu + 4 * i);
            const F4 p0 = fold<KIND1>(lb[i], la[i]);
            const F4 p1 = fold<KIND1>(nb[i], ua[i]);
            s1_0[i] = vfmaq_laneq_f32(s1_0[i], p0, wv1, L);
            s1_1[i] = vfmaq_laneq_f32(s1_1[i], p1, wv1, L);
            if constexpr (KIND1 == KIND2) {
                s2_0[i] = vfmaq_laneq_f32(s2_0[i], p0, wv2, L);
                s2_1[i] = vfmaq_laneq_f32(s2_1[i], p1, wv2, L);
            } else {
                s2_0[i] = vfmaq_laneq_f32(s2_0[i], fold<KIND2>(lb[i], la[i]), wv2, L);
                s2_1[i] = vfmaq_laneq_f32(s2_1[i], fold<KIND2>(nb[i], ua[i]), wv2, L);
            }
        }
    };
    size_t j = 0;
    for (; j + 4 <= radius; j += 4) {
        const F4 wv1 = vld1q_f32(w1 + j), wv2 = vld1q_f32(w2 + j);
        step(j, wv1, wv2, std::integral_constant<int, 0>{}, b0, b1, a1, a0);
        step(j + 1, wv1, wv2, std::integral_constant<int, 1>{}, b1, b0, a0, a1);
        step(j + 2, wv1, wv2, std::integral_constant<int, 2>{}, b0, b1, a1, a0);
        step(j + 3, wv1, wv2, std::integral_constant<int, 3>{}, b1, b0, a0, a1);
    }
    for (; j + 2 <= radius; j += 2) {
        const F4 wv1 = vld1q_f32(w1 + j), wv2 = vld1q_f32(w2 + j);
        step(j, wv1, wv2, std::integral_constant<int, 0>{}, b0, b1, a1, a0);
        step(j + 1, wv1, wv2, std::integral_constant<int, 1>{}, b1, b0, a0, a1);
    }
    if (j < radius) {
        const F4 wv1 = vdupq_n_f32(w1[j]), wv2 = vdupq_n_f32(w2[j]);
        step(j, wv1, wv2, std::integral_constant<int, 0>{}, b0, b1, a1, a0);
    }
    PutF32::put8(o1_0, s1_0[0], s1_0[1]);
    PutF32::put8(o1_1, s1_1[0], s1_1[1]);
    PutF32::put8(o2_0, s2_0[0], s2_0[1]);
    PutF32::put8(o2_1, s2_1[0], s2_1[1]);
}

template <uint32_t KIND1, uint32_t KIND2>
void down_dual(const float* const* in, const float* w1, const float* w2, size_t taps, size_t first, size_t width,
               float* o1_0, float* o1_1, float* o2_0, float* o2_1) noexcept {
    size_t x = 0;
    for (; x + 8 <= width; x += 8)
        down_two_dual_block<KIND1, KIND2>(in, w1, w2, taps, first + x, o1_0 + x, o1_1 + x, o2_0 + x, o2_1 + x);
    if (x == width) return;
    float t10[8], t11[8], t20[8], t21[8];
    down_two_dual_block<KIND1, KIND2>(in, w1, w2, taps, first + x, t10, t11, t20, t21);
    const size_t n = (width - x) * sizeof(float);
    std::memcpy(o1_0 + x, t10, n);
    std::memcpy(o1_1 + x, t11, n);
    std::memcpy(o2_0 + x, t20, n);
    std::memcpy(o2_1 + x, t21, n);
}

// 32 outputs along a line; `in` is the first sample of the first one's window.
// Loads 4 weights at a time into a single vector and uses vfmaq_laneq_f32 (zero vdupq).
constexpr size_t across_block = 32;
template <uint32_t KIND, class Sink>
inline __attribute__((always_inline)) void across_one(const float* in, const float* w, size_t taps,
                                                      typename Sink::Type* out) noexcept {
    F4 s[8];
    const F4 start = vdupq_n_f32(w[taps]);
    if constexpr (KIND == SM_NDIMAGE_SYMMETRY_NONE) {
        const F4 wlast = vdupq_n_f32(w[taps - 1]);
        SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(start, vld1q_f32(in + taps - 1 + 4 * i), wlast);
        size_t j = 0;
        for (; j + 4 < taps; j += 4) {
            const F4 wv = vld1q_f32(w + j);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], vld1q_f32(in + j + 4 * i), wv, 0);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], vld1q_f32(in + j + 1 + 4 * i), wv, 1);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], vld1q_f32(in + j + 2 + 4 * i), wv, 2);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], vld1q_f32(in + j + 3 + 4 * i), wv, 3);
        }
        for (; j + 1 < taps; ++j) {
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(s[i], vld1q_f32(in + j + 4 * i), wj);
        }
    } else {
        const size_t radius = taps / 2;
        const F4 wc = vdupq_n_f32(w[radius]);
        SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(start, vld1q_f32(in + radius + 4 * i), wc);
        size_t j = 0;
        for (; j + 4 <= radius; j += 4) {
            const F4 wv = vld1q_f32(w + j);
            const float *b = in + j, *a = in + taps - 1 - j;
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], fold<KIND>(vld1q_f32(b + 4 * i), vld1q_f32(a + 4 * i)), wv, 0);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], fold<KIND>(vld1q_f32(b + 1 + 4 * i), vld1q_f32(a - 1 + 4 * i)), wv, 1);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], fold<KIND>(vld1q_f32(b + 2 + 4 * i), vld1q_f32(a - 2 + 4 * i)), wv, 2);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_laneq_f32(s[i], fold<KIND>(vld1q_f32(b + 3 + 4 * i), vld1q_f32(a - 3 + 4 * i)), wv, 3);
        }
        for (; j < radius; ++j) {
            const float *const below = in + j, *const above = in + taps - 1 - j;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i)
                s[i] = vfmaq_f32(s[i], fold<KIND>(vld1q_f32(below + 4 * i), vld1q_f32(above + 4 * i)), wj);
        }
    }
    SM_UNROLL for (size_t i = 0; i < 8; i += 2) Sink::put8(out + 4 * i, s[i], s[i + 1]);
}

template <uint32_t KIND, class Sink>
void across(const float* in, const float* w, size_t taps, size_t width, void* target) noexcept {
    using Out = typename Sink::Type;
    Out* out = static_cast<Out*>(target);
    size_t x = 0;
    for (; x + across_block <= width; x += across_block) across_one<KIND, Sink>(in + x, w, taps, out + x);
    if (x == width) return;
    Out tail[across_block];
    across_one<KIND, Sink>(in + x, w, taps, tail);
    std::memcpy(out + x, tail, (width - x) * sizeof(Out));
}

// Fused across + add (for 2-D laplace): computes F(in) + addend[x] in registers and stores via Sink.
template <uint32_t KIND, class Sink>
inline __attribute__((always_inline)) void across_add_one(const float* in, const float* addend, const float* w,
                                                          size_t taps, typename Sink::Type* out) noexcept {
    F4 s[8];
    const F4 start = vdupq_n_f32(w[taps]);
    if constexpr (KIND == SM_NDIMAGE_SYMMETRY_NONE) {
        const F4 wlast = vdupq_n_f32(w[taps - 1]);
        SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(start, vld1q_f32(in + taps - 1 + 4 * i), wlast);
        for (size_t j = 0; j + 1 < taps; ++j) {
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(s[i], vld1q_f32(in + j + 4 * i), wj);
        }
    } else {
        const size_t radius = taps / 2;
        const F4 wc = vdupq_n_f32(w[radius]);
        SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(start, vld1q_f32(in + radius + 4 * i), wc);
        for (size_t j = 0; j < radius; ++j) {
            const float *const below = in + j, *const above = in + taps - 1 - j;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i)
                s[i] = vfmaq_f32(s[i], fold<KIND>(vld1q_f32(below + 4 * i), vld1q_f32(above + 4 * i)), wj);
        }
    }
    SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vaddq_f32(s[i], vld1q_f32(addend + 4 * i));
    SM_UNROLL for (size_t i = 0; i < 8; i += 2) Sink::put8(out + 4 * i, s[i], s[i + 1]);
}

template <uint32_t KIND, class Sink>
void across_add(const float* in, const float* addend, const float* w, size_t taps, size_t width, void* target) noexcept {
    using Out = typename Sink::Type;
    Out* out = static_cast<Out*>(target);
    size_t x = 0;
    for (; x + across_block <= width; x += across_block) across_add_one<KIND, Sink>(in + x, addend + x, w, taps, out + x);
    if (x == width) return;
    Out tail[across_block];
    across_add_one<KIND, Sink>(in + x, addend + x, w, taps, tail);
    std::memcpy(out + x, tail, (width - x) * sizeof(Out));
}

// Fused dual across + combine (MERGE = s1 + s2, NORM = sqrt(s1^2 + s2^2)):
// computes 16 outputs (4 vectors per filter = 8 accumulators) in registers and streams directly to target!
template <uint32_t KIND1, uint32_t KIND2, bool NORM, class Sink>
inline __attribute__((always_inline)) void across_dual_one(const float* in1, const float* in2, const float* w1,
                                                           const float* w2, size_t taps,
                                                           typename Sink::Type* out) noexcept {
    F4 s1[4], s2[4];
    const size_t radius = taps / 2;
    const F4 start1 = vdupq_n_f32(w1[taps]), start2 = vdupq_n_f32(w2[taps]);
    const F4 wc1 = vdupq_n_f32(w1[radius]), wc2 = vdupq_n_f32(w2[radius]);
    SM_UNROLL for (size_t i = 0; i < 4; ++i) {
        s1[i] = vfmaq_f32(start1, vld1q_f32(in1 + radius + 4 * i), wc1);
        s2[i] = vfmaq_f32(start2, vld1q_f32(in2 + radius + 4 * i), wc2);
    }
    size_t j = 0;
    for (; j + 4 <= radius; j += 4) {
        const F4 wv1 = vld1q_f32(w1 + j), wv2 = vld1q_f32(w2 + j);
        auto step = [&](size_t k, auto lane_tag) __attribute__((always_inline)) {
            constexpr int L = decltype(lane_tag)::value;
            const float *b1 = in1 + j + k, *a1 = in1 + taps - 1 - j - k;
            const float *b2 = in2 + j + k, *a2 = in2 + taps - 1 - j - k;
            SM_UNROLL for (size_t i = 0; i < 4; ++i) {
                s1[i] = vfmaq_laneq_f32(s1[i], fold<KIND1>(vld1q_f32(b1 + 4 * i), vld1q_f32(a1 + 4 * i)), wv1, L);
                s2[i] = vfmaq_laneq_f32(s2[i], fold<KIND2>(vld1q_f32(b2 + 4 * i), vld1q_f32(a2 + 4 * i)), wv2, L);
            }
        };
        step(0, std::integral_constant<int, 0>{});
        step(1, std::integral_constant<int, 1>{});
        step(2, std::integral_constant<int, 2>{});
        step(3, std::integral_constant<int, 3>{});
    }
    for (; j < radius; ++j) {
        const F4 wj1 = vdupq_n_f32(w1[j]), wj2 = vdupq_n_f32(w2[j]);
        const float *b1 = in1 + j, *a1 = in1 + taps - 1 - j;
        const float *b2 = in2 + j, *a2 = in2 + taps - 1 - j;
        SM_UNROLL for (size_t i = 0; i < 4; ++i) {
            s1[i] = vfmaq_f32(s1[i], fold<KIND1>(vld1q_f32(b1 + 4 * i), vld1q_f32(a1 + 4 * i)), wj1);
            s2[i] = vfmaq_f32(s2[i], fold<KIND2>(vld1q_f32(b2 + 4 * i), vld1q_f32(a2 + 4 * i)), wj2);
        }
    }
    F4 res[4];
    SM_UNROLL for (size_t i = 0; i < 4; ++i) {
        if constexpr (NORM) res[i] = vsqrtq_f32(vaddq_f32(vmulq_f32(s1[i], s1[i]), vmulq_f32(s2[i], s2[i])));
        else res[i] = vaddq_f32(s1[i], s2[i]);
    }
    Sink::put8(out, res[0], res[1]);
    Sink::put8(out + 8, res[2], res[3]);
}

template <uint32_t KIND1, uint32_t KIND2, bool NORM, class Sink>
void across_dual(const float* in1, const float* in2, const float* w1, const float* w2, size_t taps, size_t width,
                 void* target) noexcept {
    using Out = typename Sink::Type;
    Out* out = static_cast<Out*>(target);
    size_t x = 0;
    for (; x + 16 <= width; x += 16) across_dual_one<KIND1, KIND2, NORM, Sink>(in1 + x, in2 + x, w1, w2, taps, out + x);
    if (x == width) return;
    Out tail[16];
    across_dual_one<KIND1, KIND2, NORM, Sink>(in1 + x, in2 + x, w1, w2, taps, tail);
    std::memcpy(out + x, tail, (width - x) * sizeof(Out));
}

using Down4Fn = void (*)(const float* const*, const float*, size_t, size_t, size_t, void*, void*, void*, void*) noexcept;
using Down2Fn = void (*)(const float* const*, const float*, size_t, size_t, size_t, void*, void*) noexcept;
using DownDualFn = void (*)(const float* const*, const float*, const float*, size_t, size_t, size_t,
                            float*, float*, float*, float*) noexcept;
using AcrossFn = void (*)(const float*, const float*, size_t, size_t, void*) noexcept;
using AcrossAddFn = void (*)(const float*, const float*, const float*, size_t, size_t, void*) noexcept;
using AcrossDualFn = void (*)(const float*, const float*, const float*, const float*, size_t, size_t, void*) noexcept;

struct SinkOps {
    Down4Fn d4[3];
    Down2Fn d2[3];
    AcrossFn ac[3];
    AcrossAddFn ac_add[3];
    AcrossDualFn ac_dual[2][2][2]; // [norm][k1==odd][k2==odd]
};

template <class Sink>
constexpr SinkOps make_sink_ops() noexcept {
    return {
        {&down4<SM_NDIMAGE_SYMMETRY_NONE, Sink>, &down4<SM_NDIMAGE_SYMMETRY_EVEN, Sink>, &down4<SM_NDIMAGE_SYMMETRY_ODD, Sink>},
        {&down2<SM_NDIMAGE_SYMMETRY_NONE, Sink>, &down2<SM_NDIMAGE_SYMMETRY_EVEN, Sink>, &down2<SM_NDIMAGE_SYMMETRY_ODD, Sink>},
        {&across<SM_NDIMAGE_SYMMETRY_NONE, Sink>, &across<SM_NDIMAGE_SYMMETRY_EVEN, Sink>, &across<SM_NDIMAGE_SYMMETRY_ODD, Sink>},
        {&across_add<SM_NDIMAGE_SYMMETRY_NONE, Sink>, &across_add<SM_NDIMAGE_SYMMETRY_EVEN, Sink>, &across_add<SM_NDIMAGE_SYMMETRY_ODD, Sink>},
        {{
            {&across_dual<SM_NDIMAGE_SYMMETRY_EVEN, SM_NDIMAGE_SYMMETRY_EVEN, false, Sink>,
             &across_dual<SM_NDIMAGE_SYMMETRY_EVEN, SM_NDIMAGE_SYMMETRY_ODD, false, Sink>},
            {&across_dual<SM_NDIMAGE_SYMMETRY_ODD, SM_NDIMAGE_SYMMETRY_EVEN, false, Sink>,
             &across_dual<SM_NDIMAGE_SYMMETRY_ODD, SM_NDIMAGE_SYMMETRY_ODD, false, Sink>},
        }, {
            {&across_dual<SM_NDIMAGE_SYMMETRY_EVEN, SM_NDIMAGE_SYMMETRY_EVEN, true, Sink>,
             &across_dual<SM_NDIMAGE_SYMMETRY_EVEN, SM_NDIMAGE_SYMMETRY_ODD, true, Sink>},
            {&across_dual<SM_NDIMAGE_SYMMETRY_ODD, SM_NDIMAGE_SYMMETRY_EVEN, true, Sink>,
             &across_dual<SM_NDIMAGE_SYMMETRY_ODD, SM_NDIMAGE_SYMMETRY_ODD, true, Sink>},
        }},
    };
}

constexpr SinkOps ops_f32 = make_sink_ops<PutF32>();
constexpr SinkOps ops_f32_s = make_sink_ops<PutF32Stream>();
constexpr SinkOps ops_f64 = make_sink_ops<PutF64>();
constexpr SinkOps ops_f64_s = make_sink_ops<PutF64Stream>();
constexpr SinkOps ops_u8 = make_sink_ops<PutU8>();
constexpr SinkOps ops_u16 = make_sink_ops<PutU16>();

DownDualFn down_dual_kernel(uint32_t k1, uint32_t k2) noexcept {
    if (k1 == SM_NDIMAGE_SYMMETRY_EVEN && k2 == SM_NDIMAGE_SYMMETRY_EVEN)
        return &down_dual<SM_NDIMAGE_SYMMETRY_EVEN, SM_NDIMAGE_SYMMETRY_EVEN>;
    if (k1 == SM_NDIMAGE_SYMMETRY_EVEN && k2 == SM_NDIMAGE_SYMMETRY_ODD)
        return &down_dual<SM_NDIMAGE_SYMMETRY_EVEN, SM_NDIMAGE_SYMMETRY_ODD>;
    if (k1 == SM_NDIMAGE_SYMMETRY_ODD && k2 == SM_NDIMAGE_SYMMETRY_EVEN)
        return &down_dual<SM_NDIMAGE_SYMMETRY_ODD, SM_NDIMAGE_SYMMETRY_EVEN>;
    return &down_dual<SM_NDIMAGE_SYMMETRY_ODD, SM_NDIMAGE_SYMMETRY_ODD>;
}

// While one lives, this thread's arithmetic takes subnormals for zeros, as the
// GPU does: which engine filters a row must not show in its result.
class FlushToZero {
public:
    FlushToZero() : before_(__builtin_arm_rsr64("FPCR")) { __builtin_arm_wsr64("FPCR", before_ | uint64_t{1} << 24); }
    ~FlushToZero() { __builtin_arm_wsr64("FPCR", before_); }
    FlushToZero(const FlushToZero&) = delete;
    FlushToZero& operator=(const FlushToZero&) = delete;

private:
    uint64_t before_;
};

struct Filter {
    const Pass* pass = nullptr;
    uint32_t kind = SM_NDIMAGE_SYMMETRY_NONE;
    std::vector<float> weights; // weights[0..size-1], sum_start at [size], padded by +4 for 4-wide loads
    Filter() = default;
    explicit Filter(const Pass* p) : pass(p), kind(kind_of(p)), weights(p->size + 5, 0.0f) {
        for (uint64_t j = 0; j < p->size; ++j) weights[j] = weight(*p, j);
        weights[p->size] = sum_start(*p);
    }
    explicit operator bool() const noexcept { return pass; }
};
constexpr uint64_t round_up(uint64_t n, uint64_t step) { return (n + step - 1) / step * step; }

constexpr uint64_t spaced(uint64_t floats, uint64_t strip) {
    constexpr uint64_t way = 4096, line = 32;
    const uint64_t row = round_up(floats, line);
    if (row > way) return strip + round_up(row - strip, way);
    const uint64_t offset = row % (way / 2);
    return row > way / 4 && offset < way / 8 ? row + way / 8 - offset : row;
}
} // namespace

constexpr uint64_t tile_rows = 16;
constexpr uint64_t row_batch = 8;
constexpr uint64_t longest_piece = 8192;
constexpr uint64_t strip_floats = 16384;
constexpr uint64_t slab_floats = uint64_t{1} << 19;

struct LaneFilter::Tiles {
    uint64_t stacks = 1, rows = 1, width = 1, depth = 1, line = 1;
    uint64_t first_stack = 0, first_row = 0;
    uint32_t form = SM_FIR_FORM_ONE;
    Filter down, down2, mid, across, across2;
    bool across_first = false;

    uint64_t pieces = 1;
    uint64_t group = 1;
    uint64_t lines = 1;
    uint64_t left = 0, right = 0;
    uint64_t batch = 0;
    uint64_t strip = 0;
    uint64_t ring = 0, slab = 0, stride = 0, spares = 0;

    const sm_array* input = nullptr;
    uint32_t out_dtype = 0;
    uint64_t out_size = 0;
    uint8_t* out = nullptr;
    bool dense_safe = false, direct = true, stream = false;
    const SinkOps* out_ops = &ops_f32;
    BufferPtr scratch;
    uint8_t* memory = nullptr;

    uint64_t groups() const noexcept { return (depth + group - 1) / group; }
    uint64_t strips() const noexcept { return width / (line * depth) * groups() * pieces; }
    uint64_t blocks() const noexcept { return (rows - first_row + tile_rows - 1) / tile_rows; }
    uint64_t count() const noexcept { return (stacks - first_stack) * strips() * blocks(); }
    uint64_t piece_begin(uint64_t piece) const noexcept {
        return piece == pieces ? line : line * piece / pieces / 32 * 32;
    }
    uint64_t slabs() const noexcept { return ring + (mid ? batch : 0); }
    uint64_t scratch_bytes() const noexcept {
        return round_up((slabs() * slab + spares * stride) * sizeof(float), 16384);
    }
};

struct LaneFilter::Worker {
    const Tiles* t;
    SingleReader& reader;
    float* memory;
    std::vector<const float*> ring;
    std::vector<const float*> inner;
    uint64_t strip = UINT64_MAX, expected = UINT64_MAX;
    int64_t loaded = 0;
    uint64_t x0 = 0, x1 = 0, l0 = 0, l1 = 1, origin = 0;

    void load(uint64_t row, uint64_t line, float* to) {
        const int64_t n = static_cast<int64_t>(t->line), first = static_cast<int64_t>(x0) - static_cast<int64_t>(t->left);
        const int64_t last = static_cast<int64_t>(x1 + t->right);
        const int64_t begin = std::max<int64_t>(first, 0), end = std::min(last, n);
        const uint64_t base = origin + row * t->width + line * t->line;
        reader.read(base + static_cast<uint64_t>(begin), to + (begin - first), static_cast<uint64_t>(end - begin));
        if (first >= 0 && last <= n) return;
        const uint32_t mode = t->across.pass->mode;
        if (mode == SM_NDIMAGE_CONSTANT) return margins(to);
        if (mode == SM_NDIMAGE_WRAP) {
            if (first < 0) reader.read(base + static_cast<uint64_t>(first + n), to, static_cast<uint64_t>(-first));
            if (last > n) reader.read(base, to + (n - first), static_cast<uint64_t>(last - n));
            return;
        }
        for (int64_t x = first; x < 0; ++x) to[x - first] = to[extend(x, n, mode) - first];
        for (int64_t x = n; x < last; ++x) to[x - first] = to[extend(x, n, mode) - first];
    }
    void margins(float* to) const {
        const float value = static_cast<float>(t->across.pass->cval);
        if (x0 < t->left) std::fill_n(to, t->left - x0, value);
        const uint64_t inside = t->left + t->line - x0, all = t->left + (x1 - x0) + t->right;
        if (inside < all) std::fill_n(to + inside, all - inside, value);
    }

    uint64_t lines_here() const { return l1 - l0 + t->lines - t->group; }
    float* slab(uint64_t i) const { return memory + (t->ring + i) * t->slab; }
    float* spare(uint64_t i) const { return memory + t->slabs() * t->slab + i * t->stride; }
    uint64_t slot(int64_t row) const { return static_cast<uint64_t>(row + (int64_t{1} << 40)) % t->ring; }

    void feed(int64_t row) {
        const Pass& pass = *t->down.pass;
        const int64_t n = static_cast<int64_t>(t->rows);
        float* const to = memory + slot(row) * t->slab;
        const int64_t real = row >= 0 && row < n ? row : extend(row, n, pass.mode);
        if (real < 0) {
            std::fill_n(to, t->lines * t->stride, static_cast<float>(pass.cval));
        } else if (t->across_first) {
            float* const line = spare(t->spares - 1);
            load(static_cast<uint64_t>(real), 0, line);
            const FlushToZero flush;
            ops_f32.ac[t->across.kind](line, t->across.weights.data(), t->across.pass->size, x1 - x0, to);
        } else if (t->mid) {
            for (uint64_t k = 0; k < lines_here(); ++k) {
                const int64_t line = line_of(k);
                if (line >= 0) load(static_cast<uint64_t>(real), static_cast<uint64_t>(line), to + k * t->stride);
                else std::fill_n(to + k * t->stride, t->stride, 0.0f);
            }
        } else load(static_cast<uint64_t>(real), 0, to);
    }
    int64_t line_of(uint64_t k) const {
        const int64_t n = static_cast<int64_t>(t->depth);
        const int64_t line = static_cast<int64_t>(l0 + k) - static_cast<int64_t>(t->mid.pass->before);
        return line >= 0 && line < n ? line : extend(line, n, t->mid.pass->mode);
    }
    void close_slab(float* slab) const {
        if (t->mid.pass->mode != SM_NDIMAGE_CONSTANT) return;
        for (uint64_t k = 0; k < lines_here(); ++k)
            if (line_of(k) < 0) std::fill_n(slab + k * t->stride, t->stride, static_cast<float>(t->mid.pass->cval));
    }

    uint8_t* result(uint64_t row, uint64_t line = 0) const {
        return t->out + (origin + row * t->width + line * t->line + x0) * t->out_size;
    }
    void cast(const float* from, uint64_t row, uint64_t line = 0) const {
        cast_run(from, t->out_dtype, result(row, line), x1 - x0, t->dense_safe);
    }

    // Outputs of `rows` rows, `width` columns from `first` on, using down4 (4 rows at a time) + down2 remainder.
    void filter_down(const SinkOps& ops, uint64_t elem_size, const Filter& filter, const float* const* in,
                     uint64_t rows, uint64_t first, uint64_t width, auto&& to) const {
        const Down4Fn k4 = ops.d4[filter.kind];
        const Down2Fn k2 = ops.d2[filter.kind];
        uint8_t* const nowhere = reinterpret_cast<uint8_t*>(spare(t->spares - 3));
        for (uint64_t x = 0; x < width; x += t->strip) {
            const uint64_t w = std::min(width - x, t->strip);
            uint64_t i = 0;
            for (; i + 4 <= rows; i += 4)
                k4(in + i, filter.weights.data(), filter.pass->size, first + x, w,
                   static_cast<uint8_t*>(to(i)) + x * elem_size,
                   static_cast<uint8_t*>(to(i + 1)) + x * elem_size,
                   static_cast<uint8_t*>(to(i + 2)) + x * elem_size,
                   static_cast<uint8_t*>(to(i + 3)) + x * elem_size);
            for (; i < rows; i += 2)
                k2(in + i, filter.weights.data(), filter.pass->size, first + x, w,
                   static_cast<uint8_t*>(to(i)) + x * elem_size,
                   (i + 1 < rows ? static_cast<uint8_t*>(to(i + 1)) : nowhere) + x * elem_size);
        }
    }

    void filter_down_dual(const Filter& f1, const Filter& f2, const float* const* in, uint64_t rows, uint64_t first,
                          uint64_t width) const {
        const DownDualFn kd = down_dual_kernel(f1.kind, f2.kind);
        float* const nowhere1 = spare(t->spares - 3);
        float* const nowhere2 = spare(t->spares - 2);
        for (uint64_t x = 0; x < width; x += t->strip) {
            const uint64_t w = std::min(width - x, t->strip);
            for (uint64_t i = 0; i < rows; i += 2)
                kd(in + i, f1.weights.data(), f2.weights.data(), f1.pass->size, first + x, w,
                   spare(i) + x, (i + 1 < rows ? spare(i + 1) : nowhere1) + x,
                   spare(t->batch + i) + x, (i + 1 < rows ? spare(t->batch + i + 1) : nowhere2) + x);
        }
    }

    void run(uint64_t tile) {
        const uint64_t blocks = t->blocks(), at = tile / blocks;
        if (at != strip) {
            strip = at;
            const uint64_t strips = t->strips(), s = at % strips, piece = s % t->pieces, group = s / t->pieces;
            origin = ((t->first_stack + at / strips) * t->rows * t->width) + group / t->groups() * t->depth * t->line;
            x0 = t->piece_begin(piece), x1 = t->piece_begin(piece + 1);
            l0 = group % t->groups() * t->group, l1 = std::min(t->depth, l0 + t->group);
        }
        if (tile != expected || tile % blocks == 0) loaded = INT64_MIN;
        expected = tile + 1;
        const uint64_t y0 = t->first_row + tile % blocks * tile_rows, y1 = std::min(t->rows, y0 + tile_rows);
        const SinkOps& out_ops = t->direct ? *t->out_ops : ops_f32;
        const uint64_t out_elem = t->direct ? t->out_size : sizeof(float);
        const auto row_or = [&](uint64_t row, float* floats) -> void* {
            return t->direct ? static_cast<void*>(result(row)) : static_cast<void*>(floats);
        };
        if (!t->down) {
            const AcrossFn fn = out_ops.ac[t->across.kind];
            const uint64_t n_rows = y1 - y0;
            // Batch loads in chunks of 4 rows so FlushToZero (MSR FPCR) executes once per 4 rows instead of every row.
            for (uint64_t y = y0; y < y1; y += 4) {
                const uint64_t m = std::min<uint64_t>(4, y1 - y);
                for (uint64_t i = 0; i < m; ++i) load(y + i, 0, spare(i));
                const FlushToZero flush;
                for (uint64_t i = 0; i < m; ++i) {
                    fn(spare(i), t->across.weights.data(), t->across.pass->size, x1 - x0, row_or(y + i, spare(4)));
                    if (!t->direct) cast(spare(4), y + i);
                }
            }
            (void)n_rows;
            return;
        }
        const Pass& pass = *t->down.pass;
        const bool only_down = !t->across || t->across_first;
        const uint64_t width = x1 - x0, all = t->left + width + t->right, extra = 2 * t->batch;
        for (uint64_t y = y0; y < y1; y += t->batch) {
            const uint64_t rows = std::min(t->batch, y1 - y);
            const int64_t first = static_cast<int64_t>(y) - static_cast<int64_t>(pass.before);
            for (loaded = std::max(loaded, first); loaded < first + static_cast<int64_t>(pass.size + rows - 1); ++loaded)
                feed(loaded);
            const float* const* const in = ring.data() + slot(first);
            const FlushToZero flush;
            if (only_down) {
                filter_down(out_ops, out_elem, t->down, in, rows, 0, width, [&](uint64_t i) { return row_or(y + i, spare(i)); });
                for (uint64_t i = 0; i < rows && !t->direct; ++i) cast(spare(i), y + i);
                continue;
            }
            if (t->mid) {
                const uint64_t end = lines_here() * t->stride, run_w = t->stride - all < 128 ? end : round_up(all, down_block);
                for (uint64_t pos = 0; pos < end; pos += run_w == end ? end : t->stride)
                    filter_down(ops_f32, sizeof(float), t->down, in, t->batch, pos, run_w,
                                [&](uint64_t i) -> void* { return slab(i) + pos; });
                const AcrossFn ac_fn = out_ops.ac[t->across.kind];
                for (uint64_t i = 0; i < rows; ++i) {
                    close_slab(slab(i));
                    for (uint64_t k = 0; k < inner.size(); ++k) inner[k] = slab(i) + std::min(k, t->lines - 1) * t->stride;
                    for (uint64_t l = l0; l < l1; l += 4) {
                        const uint64_t grp = std::min<uint64_t>(4, l1 - l);
                        filter_down(ops_f32, sizeof(float), t->mid, inner.data() + (l - l0), grp, 0, all,
                                    [&](uint64_t k) -> void* { return spare(k); });
                        for (uint64_t k = 0; k < grp; ++k) {
                            if (t->across.pass->mode == SM_NDIMAGE_CONSTANT) margins(spare(k));
                            void* const out = t->direct ? static_cast<void*>(result(y + i, l + k)) : static_cast<void*>(spare(4));
                            ac_fn(spare(k), t->across.weights.data(), t->across.pass->size, width, out);
                            if (!t->direct) cast(spare(4), y + i, l + k);
                        }
                    }
                }
                continue;
            }
            const bool add = t->form == SM_FIR_FORM_ADD;
            if (t->down2) {
                filter_down_dual(t->down, t->down2, in, rows, 0, all);
                const AcrossDualFn dual_fn = out_ops.ac_dual[t->form == SM_FIR_FORM_NORM]
                                                            [t->across.kind == SM_NDIMAGE_SYMMETRY_ODD]
                                                            [t->across2.kind == SM_NDIMAGE_SYMMETRY_ODD];
                for (uint64_t i = 0; i < rows; ++i) {
                    void* const out = row_or(y + i, spare(extra));
                    float *const one = spare(i), *const two = spare(t->batch + i);
                    if (t->across.pass->mode == SM_NDIMAGE_CONSTANT) {
                        margins(one);
                        margins(two);
                    }
                    dual_fn(two, one, t->across.weights.data(), t->across2.weights.data(),
                            t->across.pass->size, width, out);
                    if (!t->direct) cast(spare(extra), y + i);
                }
            } else {
                filter_down(ops_f32, sizeof(float), t->down, in, rows, add ? t->left : 0, add ? width : all,
                            [&](uint64_t i) -> void* { return spare(i); });
                const AcrossFn ac_fn = out_ops.ac[t->across.kind];
                const AcrossAddFn add_fn = out_ops.ac_add[t->across.kind];
                for (uint64_t i = 0; i < rows; ++i) {
                    void* const out = row_or(y + i, spare(extra));
                    float* const one = spare(i);
                    if (!add && t->across.pass->mode == SM_NDIMAGE_CONSTANT) margins(one);
                    if (add) add_fn(in[pass.before + i], one, t->across.weights.data(), t->across.pass->size, width, out);
                    else ac_fn(one, t->across.weights.data(), t->across.pass->size, width, out);
                    if (!t->direct) cast(spare(extra), y + i);
                }
            }
        }
    }
};

namespace {
template <class AnyPlan> bool covered(const AnyPlan& plan, uint32_t dtype) {
    if (!array::is_real(dtype) || !plan.shape.elements) return false;
    sm_array input{};
    input.dtype = dtype;
    Program program;
    return build(plan, Rows(plan.shape), program) && LaneFilter::make(program, input, plan.out_dtype ? plan.out_dtype : dtype, false);
}
} // namespace
bool lanes_cover(const Plan& plan) { return covered(plan, plan.dtype); }
bool lanes_cover(const CompositePlan& plan) { return covered(plan, plan.in_dtype); }

LaneFilter::LaneFilter() = default;
LaneFilter::~LaneFilter() = default;

std::unique_ptr<LaneFilter> LaneFilter::make(const Program& program, const sm_array& input, uint32_t out_dtype,
                                             bool dense_safe) {
    auto tiles = std::make_unique<Tiles>();
    Tiles& t = *tiles;
    const auto& stages = program.stages;
    if (stages.empty() || stages.size() > 3) return nullptr;
    const auto lengthwise = [](const Stage& stage) { return stage.f->inner == 1; };
    if (stages.size() == 1) {
        if (stages[0].form != SM_FIR_FORM_ONE) return nullptr;
        (lengthwise(stages[0]) ? t.across : t.down) = Filter(stages[0].f);
    } else if (stages.size() == 3) {
        const Pass &x = *stages[0].f, &y = *stages[1].f, &z = *stages[2].f;
        for (const Stage& stage : stages)
            if (stage.form != SM_FIR_FORM_ONE) return nullptr;
        if (z.inner != 1 || y.inner != z.length || x.inner % (y.inner * y.length)) return nullptr;
        t.down = Filter(&x), t.mid = Filter(&y), t.across = Filter(&z);
        t.depth = y.length;
    } else {
        t.across_first = lengthwise(stages[0]);
        if (lengthwise(stages[1]) == t.across_first) return nullptr;
        t.form = stages[1].form;
        const bool split = stages[0].form == SM_FIR_FORM_SPLIT;
        if (split ? t.across_first || (t.form != SM_FIR_FORM_MERGE && t.form != SM_FIR_FORM_NORM)
                  : t.form != SM_FIR_FORM_ONE && (t.across_first || t.form != SM_FIR_FORM_ADD))
            return nullptr;
        (t.across_first ? t.across : t.down) = Filter(stages[0].f);
        (t.across_first ? t.down : t.across) = Filter(stages[1].f);
        if (split) t.down2 = Filter(stages[0].g), t.across2 = Filter(stages[1].g);
    }
    if (t.down) {
        const Pass& pass = *t.down.pass;
        t.stacks = pass.outer, t.rows = pass.length, t.width = pass.inner;
    } else t.rows = t.across.pass->outer, t.width = t.across.pass->length;
    t.line = t.across ? t.across.pass->length : t.width;
    if (t.width % (t.line * t.depth) || t.line < 2 * across_block) return nullptr;
    const uint64_t across_taps = t.across ? t.across.pass->size : 0, down_taps = t.down ? t.down.pass->size : 0;
    if (t.across) t.left = t.across.pass->before, t.right = t.across.pass->after;

    t.pieces = std::max<uint64_t>(1, t.line / std::max<uint64_t>(longest_piece, 4 * across_taps));
    uint64_t widest = 0;
    for (uint64_t piece = 0; piece < t.pieces; ++piece)
        widest = std::max(widest, t.piece_begin(piece + 1) - t.piece_begin(piece));
    t.batch = t.mid ? row_batch / 2 : t.down ? row_batch : 0;
    t.strip = std::max<uint64_t>(64, strip_floats / (down_taps + 4) / 32 * 32);
    t.ring = t.down ? down_taps + t.batch : 0;
    t.spares = 2 * t.batch + 6;
    const uint64_t row = t.left + widest + t.right + across_block;
    t.stride = t.slab = spaced(row, t.strip);
    if (t.mid) {
        const uint64_t beside = t.mid.pass->size - 1, fit = slab_floats / ((t.ring + t.batch) * t.stride);
        t.group = std::min(t.depth, std::max<uint64_t>(fit > beside ? (fit - beside) / 8 * 8 : 0, 16));
        t.lines = t.group + beside;
        t.slab = spaced(t.lines * t.stride, t.strip);
    }
    if (t.count() >= UINT32_MAX) return nullptr;
    t.input = &input;
    t.out_dtype = out_dtype, t.out_size = array::dtype_size(out_dtype);
    t.dense_safe = dense_safe;
    const uint64_t total_out_bytes = t.stacks * t.rows * t.width * t.out_size;
    t.stream = total_out_bytes >= (uint64_t{1} << 20);
    if (out_dtype == SM_FLOAT32) {
        t.direct = true;
        t.out_ops = t.stream ? &ops_f32_s : &ops_f32;
    } else if (out_dtype == SM_FLOAT64) {
        t.direct = true;
        t.out_ops = t.stream ? &ops_f64_s : &ops_f64;
    } else if ((out_dtype == SM_UINT8 || out_dtype == SM_INT8) && (!dense_safe || out_dtype == SM_INT8)) {
        t.direct = true;
        t.out_ops = &ops_u8;
    } else if ((out_dtype == SM_UINT16 || out_dtype == SM_INT16) && (!dense_safe || out_dtype == SM_INT16)) {
        t.direct = true;
        t.out_ops = &ops_u16;
    } else {
        t.direct = false;
        t.out_ops = &ops_f32;
    }
    std::unique_ptr<LaneFilter> filter(new LaneFilter);
    filter->tiles_ = std::move(tiles);
    return filter;
}

double LaneFilter::cost() const {
    const Tiles& t = *tiles_;
    const auto taps = [](const Filter& filter) { return static_cast<double>(filter.pass->size); };
    double cost = t.input->dtype == SM_FLOAT64 ? 34.0 : t.input->dtype == SM_FLOAT32 ? 16.0 : 9.0;
    if (t.mid) {
        cost = (cost + 60.0 + 2.5 * taps(t.down)) * static_cast<double>(t.lines) / static_cast<double>(t.group);
        cost += 14.0 + 1.8 * taps(t.mid);
    } else if (t.down2) {
        cost += 16.0 + 3.2 * taps(t.down);
    } else if (t.down) {
        cost += 12.0 + 1.9 * taps(t.down);
    }
    if (t.across2) {
        cost += 10.0 + 3.2 * taps(t.across);
    } else if (t.across) {
        cost += 4.0 + (t.across.kind == SM_NDIMAGE_SYMMETRY_NONE ? 1.5 : 1.4) * taps(t.across);
    }
    if (t.out_dtype == SM_FLOAT64) cost += 22.0;
    else if (t.out_dtype == SM_FLOAT32) cost += 10.0;
    else cost += 5.0;
    return cost;
}

bool LaneFilter::skip(uint64_t elements) {
    Tiles& t = *tiles_;
    const uint64_t unit = t.stacks > 1 ? t.rows * t.width : t.width;
    if (elements % unit) return false;
    (t.stacks > 1 ? t.first_stack : t.first_row) = elements / unit;
    return true;
}

void LaneFilter::start(sm_context* context, void* result, unsigned lanes) {
    Tiles& t = *tiles_;
    t.out = static_cast<uint8_t*>(result);
    t.scratch = array::allocate(context, std::bit_ceil(t.scratch_bytes() * lanes));
    t.memory = mutable_data(t.scratch.get());
    shares_ = std::vector<Share>(lanes);
    const uint64_t count = t.count();
    for (uint64_t lane = 0; lane < lanes; ++lane)
        shares_[lane].span.store((count * lane / lanes) << 32 | (count * (lane + 1) / lanes), std::memory_order_relaxed);
}

bool LaneFilter::next(unsigned lane, uint64_t& tile) {
    auto& own = shares_[lane].span;
    for (uint64_t span = own.load(std::memory_order_relaxed);;) {
        const uint64_t first = span >> 32, end = span & UINT32_MAX;
        if (first >= end) break;
        if (own.compare_exchange_weak(span, (first + 1) << 32 | end, std::memory_order_relaxed)) {
            tile = first;
            return true;
        }
    }
    for (;;) {
        uint64_t most = 0, span = 0;
        size_t victim = 0;
        for (size_t i = 0; i < shares_.size(); ++i) {
            const uint64_t s = shares_[i].span.load(std::memory_order_relaxed), first = s >> 32, end = s & UINT32_MAX;
            if (first < end && end - first > most) most = end - first, span = s, victim = i;
        }
        if (!most) return false;
        const uint64_t first = span >> 32, end = span & UINT32_MAX, middle = first + most / 2;
        if (!shares_[victim].span.compare_exchange_strong(span, first << 32 | middle, std::memory_order_relaxed)) continue;
        tile = middle;
        own.store((middle + 1) << 32 | end, std::memory_order_relaxed);
        return true;
    }
}

void LaneFilter::work(unsigned lane, SingleReader& reader) {
    const Tiles& t = *tiles_;
    Worker worker{&t, reader, reinterpret_cast<float*>(t.memory + t.scratch_bytes() * lane), {}, {}};
    worker.ring.resize(2 * t.ring);
    for (uint64_t i = 0; i < worker.ring.size(); ++i) worker.ring[i] = worker.memory + i % t.ring * t.slab;
    if (t.mid) worker.inner.resize(t.lines + 1);
    for (uint64_t tile = 0; next(lane, tile);) worker.run(tile);
}
} // namespace sm::detail::ndimage::fir
