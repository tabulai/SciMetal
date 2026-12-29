#pragma once
// Between a caller's array and rows of float32, on the calling lane: reading
// keeps the statistics the range checks need (array::ConvertReport), writing
// casts like SciPy does. One reader per lane: nothing here is shared.
#include "core/array.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace sm::detail::ndimage::fir {
namespace nt {
template <class V> struct Pair { V a, b; };
template <class V>
inline __attribute__((always_inline)) Pair<V> load(const void* p) noexcept {
    static_assert(sizeof(V) == 16);
    Pair<V> v;
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(v.a), "=w"(v.b) : "r"(p), "m"(*static_cast<const uint8_t(*)[32]>(p)));
    return v;
}
inline __attribute__((always_inline)) void store_f32(void* p, float32x4_t a, float32x4_t b) noexcept {
    __asm__("stnp %q1, %q2, [%0]" : : "r"(p), "w"(a), "w"(b) : "memory");
}
inline __attribute__((always_inline)) void store_f64(void* p, float64x2_t a, float64x2_t b) noexcept {
    __asm__("stnp %q1, %q2, [%0]" : : "r"(p), "w"(a), "w"(b) : "memory");
}
} // namespace nt

class SingleReader {
public:
    SingleReader() = default;
    explicit SingleReader(const sm_array& array)
        : source_(static_cast<const uint8_t*>(array.data)),
          dtype_(array.dtype == SM_BOOL ? uint32_t{SM_UINT8} : array.dtype), // the bytes, like SciPy
          size_(array::dtype_size(array.dtype)) {}

    void read(uint64_t element, float* to, uint64_t count) {
        read_impl<false>(element, to, count);
    }
    void read_streamed(uint64_t element, float* to, uint64_t count) {
        read_impl<true>(element, to, count);
    }

    void merge_into(array::ConvertReport& report) const {
        constexpr double float32_overflow_threshold = 0x1.ffffffp127;
        report.max_finite = std::max(report.max_finite, max_finite_);
        report.max_magnitude = infinite_ ? INFINITY : std::max(report.max_magnitude, max_finite_);
        report.has_nonfinite |= nonfinite_;
        report.inexact_int |= inexact_;
        report.overflowed |= dtype_ == SM_FLOAT64 && max_finite_ >= float32_overflow_threshold;
    }

private:
    template <bool StreamOut>
    void read_impl(uint64_t element, float* to, uint64_t count) {
        const uint8_t* const from = source_ + element * size_;
        switch (dtype_) {
        case SM_FLOAT32: return take<StreamOut>(reinterpret_cast<const float*>(from), to, count);
        case SM_FLOAT64: return take<StreamOut>(reinterpret_cast<const double*>(from), to, count);
        case SM_UINT8: return take_integers<StreamOut>(from, to, count);
        case SM_INT8: return take_integers<StreamOut>(reinterpret_cast<const int8_t*>(from), to, count);
        case SM_UINT16: return take_integers<StreamOut>(reinterpret_cast<const uint16_t*>(from), to, count);
        case SM_INT16: return take_integers<StreamOut>(reinterpret_cast<const int16_t*>(from), to, count);
        case SM_UINT32: return take_integers<StreamOut>(reinterpret_cast<const uint32_t*>(from), to, count);
        case SM_INT32: return take_integers<StreamOut>(reinterpret_cast<const int32_t*>(from), to, count);
        default: break;
        }
        array::ConvertReport part;
        array::convert(from, dtype_, to, SM_FLOAT32, count, &part);
        max_finite_ = std::max(max_finite_, part.max_finite);
        inexact_ |= part.inexact_int;
    }

    template <bool StreamOut>
    static inline __attribute__((always_inline)) void write_f32_pair(float* to, float32x4_t a, float32x4_t b) noexcept {
        if constexpr (StreamOut) nt::store_f32(to, a, b);
        else {
            vst1q_f32(to, a);
            vst1q_f32(to + 4, b);
        }
    }

    static void add_magnitudes(const float* p, float32x4_t& top, uint32x4_t& infinite) {
        const float32x4_t a = vabsq_f32(vld1q_f32(p)), inf = vdupq_n_f32(INFINITY);
        top = vmaxq_f32(top, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vcltq_f32(a, inf))));
        infinite = vorrq_u32(infinite, vceqq_f32(a, inf));
    }
    static void add_magnitudes(const double* p, float64x2_t& top, uint32x4_t& infinite) {
        const float64x2_t a = vabsq_f64(vld1q_f64(p)), inf = vdupq_n_f64(INFINITY);
        top = vmaxq_f64(top, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a), vcltq_f64(a, inf))));
        infinite = vorrq_u32(infinite, vreinterpretq_u32_u64(vceqq_f64(a, inf)));
    }

    template <class T> void settle(double most, const T* in, size_t n) {
        if (most < static_cast<double>(INFINITY)) {
            max_finite_ = std::max(max_finite_, most);
            return;
        }
        nonfinite_ = true;
        constexpr size_t vector = 16 / sizeof(T);
        std::conditional_t<sizeof(T) == 4, float32x4_t, float64x2_t> tops[4] = {};
        uint32x4_t infinite = vdupq_n_u32(0);
        size_t i = 0;
        for (; i + 4 * vector <= n; i += 4 * vector) {
            _Pragma("clang loop unroll(full)") for (size_t k = 0; k < 4; ++k) add_magnitudes(in + i + k * vector, tops[k], infinite);
        }
        T values[4 * vector];
        std::memcpy(values, tops, sizeof values);
        double top = static_cast<double>(*std::max_element(values, values + 4 * vector));
        infinite_ |= vmaxvq_u32(infinite) != 0;
        for (; i < n; ++i) {
            const double a = std::fabs(static_cast<double>(in[i]));
            if (std::isfinite(a)) top = std::max(top, a);
            else infinite_ |= std::isinf(a);
        }
        max_finite_ = std::max(max_finite_, top);
    }

    template <bool StreamOut>
    void take(const float* __restrict__ in, float* __restrict__ to, size_t n) {
        float32x4_t top0 = vdupq_n_f32(0.0f), top1 = top0, top2 = top0, top3 = top0;
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const auto p0 = nt::load<float32x4_t>(in + i);
            const auto p1 = nt::load<float32x4_t>(in + i + 8);
            write_f32_pair<StreamOut>(to + i, p0.a, p0.b);
            write_f32_pair<StreamOut>(to + i + 8, p1.a, p1.b);
            top0 = vmaxq_f32(top0, vabsq_f32(p0.a));
            top1 = vmaxq_f32(top1, vabsq_f32(p0.b));
            top2 = vmaxq_f32(top2, vabsq_f32(p1.a));
            top3 = vmaxq_f32(top3, vabsq_f32(p1.b));
        }
        float most = vmaxvq_f32(vmaxq_f32(vmaxq_f32(top0, top1), vmaxq_f32(top2, top3)));
        for (; i < n; ++i) {
            to[i] = in[i];
            const float a = std::fabs(in[i]);
            most = a > most || std::isnan(a) ? a : most;
        }
        settle(most, in, n);
    }

    template <bool StreamOut>
    void take(const double* __restrict__ in, float* __restrict__ to, size_t n) {
        float64x2_t top0 = vdupq_n_f64(0.0), top1 = top0, top2 = top0, top3 = top0;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const auto p0 = nt::load<float64x2_t>(in + i);
            const auto p1 = nt::load<float64x2_t>(in + i + 4);
            top0 = vmaxq_f64(top0, vabsq_f64(p0.a));
            top1 = vmaxq_f64(top1, vabsq_f64(p0.b));
            top2 = vmaxq_f64(top2, vabsq_f64(p1.a));
            top3 = vmaxq_f64(top3, vabsq_f64(p1.b));
            const float32x4_t f0 = vcvt_high_f32_f64(vcvt_f32_f64(p0.a), p0.b);
            const float32x4_t f1 = vcvt_high_f32_f64(vcvt_f32_f64(p1.a), p1.b);
            write_f32_pair<StreamOut>(to + i, f0, f1);
        }
        double most = vmaxvq_f64(vmaxq_f64(vmaxq_f64(top0, top1), vmaxq_f64(top2, top3)));
        for (; i < n; ++i) {
            to[i] = static_cast<float>(in[i]);
            const double a = std::fabs(in[i]);
            most = a > most || std::isnan(a) ? a : most;
        }
        settle(most, in, n);
    }

    template <bool StreamOut>
    static inline __attribute__((always_inline)) void put8_u16(float* to, uint16x8_t v, uint32x4_t& top) noexcept {
        const uint32x4_t lo = vmovl_u16(vget_low_u16(v)), hi = vmovl_u16(vget_high_u16(v));
        write_f32_pair<StreamOut>(to, vcvtq_f32_u32(lo), vcvtq_f32_u32(hi));
        top = vmaxq_u32(top, vmaxq_u32(lo, hi));
    }
    template <bool StreamOut>
    static inline __attribute__((always_inline)) void put8_s16(float* to, int16x8_t v, uint32x4_t& top) noexcept {
        const int32x4_t lo = vmovl_s16(vget_low_s16(v)), hi = vmovl_s16(vget_high_s16(v));
        write_f32_pair<StreamOut>(to, vcvtq_f32_s32(lo), vcvtq_f32_s32(hi));
        top = vmaxq_u32(top, vmaxq_u32(vreinterpretq_u32_s32(vabsq_s32(lo)), vreinterpretq_u32_s32(vabsq_s32(hi))));
    }

    template <bool StreamOut, class T> void take_integers(const T* __restrict__ in, float* __restrict__ to, size_t n) {
        uint32x4_t top0 = vdupq_n_u32(0), top1 = vdupq_n_u32(0);
        size_t i = 0;
        if constexpr (std::is_same_v<T, uint8_t>) {
            for (; i + 32 <= n; i += 32) {
                const auto p = nt::load<uint8x16_t>(in + i);
                put8_u16<StreamOut>(to + i, vmovl_u8(vget_low_u8(p.a)), top0);
                put8_u16<StreamOut>(to + i + 8, vmovl_high_u8(p.a), top1);
                put8_u16<StreamOut>(to + i + 16, vmovl_u8(vget_low_u8(p.b)), top0);
                put8_u16<StreamOut>(to + i + 24, vmovl_high_u8(p.b), top1);
            }
        } else if constexpr (std::is_same_v<T, int8_t>) {
            for (; i + 32 <= n; i += 32) {
                const auto p = nt::load<int8x16_t>(in + i);
                put8_s16<StreamOut>(to + i, vmovl_s8(vget_low_s8(p.a)), top0);
                put8_s16<StreamOut>(to + i + 8, vmovl_high_s8(p.a), top1);
                put8_s16<StreamOut>(to + i + 16, vmovl_s8(vget_low_s8(p.b)), top0);
                put8_s16<StreamOut>(to + i + 24, vmovl_high_s8(p.b), top1);
            }
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            for (; i + 16 <= n; i += 16) {
                const auto p = nt::load<uint16x8_t>(in + i);
                put8_u16<StreamOut>(to + i, p.a, top0);
                put8_u16<StreamOut>(to + i + 8, p.b, top1);
            }
        } else if constexpr (std::is_same_v<T, int16_t>) {
            for (; i + 16 <= n; i += 16) {
                const auto p = nt::load<int16x8_t>(in + i);
                put8_s16<StreamOut>(to + i, p.a, top0);
                put8_s16<StreamOut>(to + i + 8, p.b, top1);
            }
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            for (; i + 8 <= n; i += 8) {
                const auto p = nt::load<uint32x4_t>(in + i);
                write_f32_pair<StreamOut>(to + i, vcvtq_f32_u32(p.a), vcvtq_f32_u32(p.b));
                top0 = vmaxq_u32(top0, p.a);
                top1 = vmaxq_u32(top1, p.b);
            }
        } else if constexpr (std::is_same_v<T, int32_t>) {
            for (; i + 8 <= n; i += 8) {
                const auto p = nt::load<int32x4_t>(in + i);
                write_f32_pair<StreamOut>(to + i, vcvtq_f32_s32(p.a), vcvtq_f32_s32(p.b));
                top0 = vmaxq_u32(top0, vreinterpretq_u32_s32(vabsq_s32(p.a)));
                top1 = vmaxq_u32(top1, vreinterpretq_u32_s32(vabsq_s32(p.b)));
            }
        }
        uint32_t most = vmaxvq_u32(vmaxq_u32(top0, top1));
        for (; i < n; ++i) {
            to[i] = static_cast<float>(in[i]);
            const uint32_t v = static_cast<uint32_t>(in[i]);
            most = std::max(most, in[i] < T{0} ? 0u - v : v);
        }
        max_finite_ = std::max(max_finite_, static_cast<double>(most));
        inexact_ |= most >= (uint32_t{1} << 24);
    }

    const uint8_t* source_ = nullptr;
    uint32_t dtype_ = 0;
    uint64_t size_ = 0;
    double max_finite_ = 0.0;
    bool infinite_ = false, nonfinite_ = false, inexact_ = false;
};

// array::ndimage_cast_from_float for a short run. FCVTZS and FCVTZU truncate,
// saturate and take NaN to 0 as the scalar rules do; narrower types keep the
// low bits.
inline void cast_run(const float* from, uint32_t dtype, void* to, uint64_t count, bool dense_safe) {
    const auto whole = [&](float32x4_t v) {
        const int32x4_t plain = vcvtq_s32_f32(v);
        if (!dense_safe) return plain;
        return vbslq_s32(vcleq_f32(v, vdupq_n_f32(-1.0f)), vsubq_s32(vdupq_n_s32(0), vcvtq_s32_f32(vnegq_f32(v))), plain);
    };
    const auto run = [&](auto* out, uint64_t step, auto&& vector) {
        uint64_t i = 0;
        for (; i + step <= count; i += step) vector(from + i, out + i);
        if (i < count) array::ndimage_cast_from_float(from + i, dtype, out + i, count - i, dense_safe);
    };
    const auto low16 = [&](const float* p) {
        return vcombine_s16(vmovn_s32(whole(vld1q_f32(p))), vmovn_s32(whole(vld1q_f32(p + 4))));
    };
    const bool sign = dtype == SM_INT8 || dtype == SM_INT16;
    if (sign) dense_safe = false;
    switch (dtype) {
    case SM_BOOL:
    case SM_UINT8:
    case SM_INT8:
        return run(static_cast<uint8_t*>(to), 16, [&](const float* p, uint8_t* q) {
            vst1q_u8(q, vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(low16(p)), vmovn_s16(low16(p + 8)))));
        });
    case SM_UINT16:
    case SM_INT16:
        return run(static_cast<uint16_t*>(to), 8, [&](const float* p, uint16_t* q) { vst1q_u16(q, vreinterpretq_u16_s16(low16(p))); });
    case SM_INT32:
        return run(static_cast<int32_t*>(to), 4, [&](const float* p, int32_t* q) { vst1q_s32(q, vcvtq_s32_f32(vld1q_f32(p))); });
    default:
        return array::ndimage_cast_from_float(from, dtype, to, count, dense_safe);
    }
}
} // namespace sm::detail::ndimage::fir
