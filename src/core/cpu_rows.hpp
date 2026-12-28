#pragma once
// Rows of any real dtype to and from doubles, vectorized (arm64). The casts
// are array::cast_double_ndimage's: truncation toward zero, saturating at 32
// (or 64) bits and then keeping the low bits, as SciPy's line buffers do. With
// Dense they are SciPy's for dense kernels: a value of -1 or less goes to an
// unsigned type through its magnitude.
#include "core/array.hpp"
#include "core/cpu_neon.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

namespace sm::detail::cpu {
using LoadRow = void (*)(const void* source, double* values, size_t count);
using StoreRow = void (*)(const double* values, void* target, size_t count);
using SettleRow = void (*)(double* values, size_t count);

// ---- to doubles -------------------------------------------------------------
SM_INLINE void put_doubles(double* p, float32x4_t v) noexcept {
    vst1q_f64(p, vcvt_f64_f32(vget_low_f32(v)));
    vst1q_f64(p + 2, vcvt_high_f64_f32(v));
}
SM_INLINE void put_doubles(double* p, int32x4_t v) noexcept {
    vst1q_f64(p, vcvtq_f64_s64(vmovl_s32(vget_low_s32(v))));
    vst1q_f64(p + 2, vcvtq_f64_s64(vmovl_high_s32(v)));
}
SM_INLINE void put_doubles(double* p, uint32x4_t v) noexcept {
    vst1q_f64(p, vcvtq_f64_u64(vmovl_u32(vget_low_u32(v))));
    vst1q_f64(p + 2, vcvtq_f64_u64(vmovl_high_u32(v)));
}
// 8- and 16-bit integers are exact in float32, which converts four at a time.
SM_INLINE void put_doubles(double* p, int16x8_t v) noexcept {
    put_doubles(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))));
    put_doubles(p + 4, vcvtq_f32_s32(vmovl_high_s16(v)));
}
SM_INLINE void put_doubles(double* p, uint16x8_t v) noexcept {
    put_doubles(p, vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))));
    put_doubles(p + 4, vcvtq_f32_u32(vmovl_high_u16(v)));
}

template<class T>
void load_row(const void* source, double* values, size_t count) {
    const T* in = static_cast<const T*>(source);
    size_t i = 0;
    if constexpr (std::is_same_v<T, double>) {
        for (; i + 8 <= count; i += 8) {
            const auto v = stream_load<Vec>(in + i), w = stream_load<Vec>(in + i + 4);
            Doubles::put(values + i, v.a, v.b, w.a, w.b);
        }
    } else if constexpr (std::is_same_v<T, float>) {
        for (; i + 8 <= count; i += 8) {
            const auto v = stream_load<float32x4_t>(in + i);
            put_doubles(values + i, v.a);
            put_doubles(values + i + 4, v.b);
        }
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        for (; i + 32 <= count; i += 32) {
            const auto v = stream_load<uint8x16_t>(in + i);
            put_doubles(values + i, vmovl_u8(vget_low_u8(v.a)));
            put_doubles(values + i + 8, vmovl_high_u8(v.a));
            put_doubles(values + i + 16, vmovl_u8(vget_low_u8(v.b)));
            put_doubles(values + i + 24, vmovl_high_u8(v.b));
        }
    } else if constexpr (std::is_same_v<T, int8_t>) {
        for (; i + 32 <= count; i += 32) {
            const auto v = stream_load<int8x16_t>(in + i);
            put_doubles(values + i, vmovl_s8(vget_low_s8(v.a)));
            put_doubles(values + i + 8, vmovl_high_s8(v.a));
            put_doubles(values + i + 16, vmovl_s8(vget_low_s8(v.b)));
            put_doubles(values + i + 24, vmovl_high_s8(v.b));
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        for (; i + 16 <= count; i += 16) {
            const auto v = stream_load<uint16x8_t>(in + i);
            put_doubles(values + i, v.a);
            put_doubles(values + i + 8, v.b);
        }
    } else if constexpr (std::is_same_v<T, int16_t>) {
        for (; i + 16 <= count; i += 16) {
            const auto v = stream_load<int16x8_t>(in + i);
            put_doubles(values + i, v.a);
            put_doubles(values + i + 8, v.b);
        }
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (; i + 8 <= count; i += 8) {
            const auto v = stream_load<uint32x4_t>(in + i);
            put_doubles(values + i, v.a);
            put_doubles(values + i + 4, v.b);
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (; i + 8 <= count; i += 8) {
            const auto v = stream_load<int32x4_t>(in + i);
            put_doubles(values + i, v.a);
            put_doubles(values + i + 4, v.b);
        }
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        for (; i + 2 <= count; i += 2) vst1q_f64(values + i, vcvtq_f64_u64(vld1q_u64(in + i)));
    } else {
        for (; i + 2 <= count; i += 2) vst1q_f64(values + i, vcvtq_f64_s64(vld1q_s64(in + i)));
    }
    for (; i < count; ++i) values[i] = static_cast<double>(in[i]);
}

// ---- from doubles -----------------------------------------------------------
SM_INLINE int32x4_t to_i32(Vec a, Vec b) noexcept {
    return vqmovn_high_s64(vqmovn_s64(vcvtq_s64_f64(a)), vcvtq_s64_f64(b));
}
SM_INLINE uint32x4_t to_u32(Vec a, Vec b) noexcept {
    return vqmovn_high_u64(vqmovn_u64(vcvtq_u64_f64(a)), vcvtq_u64_f64(b));
}
SM_INLINE int32x4_t four_i32(const double* p) noexcept { return to_i32(vld1q_f64(p), vld1q_f64(p + 2)); }
// The unsigned value of |x|, negated modulo 2^64 (2^32) where x is negative.
SM_INLINE uint64x2_t through_magnitude(Vec x) noexcept {
    const uint64x2_t negative = vcltzq_f64(x);
    return vsubq_u64(veorq_u64(vcvtq_u64_f64(vabsq_f64(x)), negative), negative);
}
SM_INLINE uint32x4_t through_magnitude(Vec a, Vec b) noexcept {
    const uint32x4_t negative = vuzp1q_u32(vreinterpretq_u32_u64(vcltzq_f64(a)), vreinterpretq_u32_u64(vcltzq_f64(b)));
    return vsubq_u32(veorq_u32(to_u32(vabsq_f64(a), vabsq_f64(b)), negative), negative);
}

template<class T, bool Dense = false>
void store_row(const double* values, void* target, size_t count) {
    T* out = static_cast<T*>(target);
    size_t i = 0;
    // Through the magnitude, a value below the int32 range saturates one above its end.
    const auto four = [](const double* p) SM_INLINE_LAMBDA {
        const int32x4_t v = four_i32(p);
        return Dense && std::is_unsigned_v<T> ? vmaxq_s32(v, vdupq_n_s32(-INT32_MAX)) : v;
    };
    if constexpr (std::is_same_v<T, double>) {
        for (; i + 8 <= count; i += 8) vst1q_f64_x4(out + i, vld1q_f64_x4(values + i));
    } else if constexpr (std::is_same_v<T, float>) {
        for (; i + 4 <= count; i += 4)
            vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(values + i)), vld1q_f64(values + i + 2)));
    } else if constexpr (sizeof(T) == 1) {
        for (; i + 16 <= count; i += 16) {
            const int16x8_t low = vuzp1q_s16(vreinterpretq_s16_s32(four(values + i)),
                                             vreinterpretq_s16_s32(four(values + i + 4)));
            const int16x8_t high = vuzp1q_s16(vreinterpretq_s16_s32(four(values + i + 8)),
                                              vreinterpretq_s16_s32(four(values + i + 12)));
            vst1q_u8(reinterpret_cast<uint8_t*>(out + i),
                     vuzp1q_u8(vreinterpretq_u8_s16(low), vreinterpretq_u8_s16(high)));
        }
    } else if constexpr (sizeof(T) == 2) {
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v = vuzp1q_s16(vreinterpretq_s16_s32(four(values + i)),
                                           vreinterpretq_s16_s32(four(values + i + 4)));
            vst1q_u16(reinterpret_cast<uint16_t*>(out + i), vreinterpretq_u16_s16(v));
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (; i + 4 <= count; i += 4) vst1q_s32(out + i, four_i32(values + i));
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (; i + 4 <= count; i += 4) {
            const Vec a = vld1q_f64(values + i), b = vld1q_f64(values + i + 2);
            vst1q_u32(out + i, Dense ? through_magnitude(a, b) : to_u32(a, b));
        }
    } else if constexpr (std::is_same_v<T, int64_t>) {
        for (; i + 2 <= count; i += 2) vst1q_s64(out + i, vcvtq_s64_f64(vld1q_f64(values + i)));
    } else {
        for (; i + 2 <= count; i += 2) {
            const Vec x = vld1q_f64(values + i);
            vst1q_u64(out + i, Dense ? through_magnitude(x) : vcvtq_u64_f64(x));
        }
    }
    for (; i < count; ++i) out[i] = array::cast_double_ndimage<T>(values[i], Dense);
}

// The values as they read back after a pass stored them as T.
template<class T>
void settle_row(double* values, size_t count) {
    size_t i = 0;
    if constexpr (std::is_same_v<T, float>) {
        for (; i + 2 <= count; i += 2) vst1q_f64(values + i, vcvt_f64_f32(vcvt_f32_f64(vld1q_f64(values + i))));
    } else if constexpr (sizeof(T) <= 2) {
        for (; i + 4 <= count; i += 4) {
            const int32x4_t v = four_i32(values + i);
            constexpr int drop = 32 - 8 * static_cast<int>(sizeof(T));
            if constexpr (std::is_signed_v<T>) {
                put_doubles(values + i, vcvtq_f32_s32(vshrq_n_s32(vshlq_n_s32(v, drop), drop)));
            } else {
                put_doubles(values + i, vcvtq_f32_u32(vandq_u32(vreinterpretq_u32_s32(v), vdupq_n_u32(~0u >> drop))));
            }
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (; i + 4 <= count; i += 4) put_doubles(values + i, four_i32(values + i));
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (; i + 4 <= count; i += 4) put_doubles(values + i, to_u32(vld1q_f64(values + i), vld1q_f64(values + i + 2)));
    } else if constexpr (std::is_same_v<T, int64_t>) {
        for (; i + 2 <= count; i += 2) vst1q_f64(values + i, vcvtq_f64_s64(vcvtq_s64_f64(vld1q_f64(values + i))));
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        for (; i + 2 <= count; i += 2) vst1q_f64(values + i, vcvtq_f64_u64(vcvtq_u64_f64(vld1q_f64(values + i))));
    }
    for (; i < count; ++i) values[i] = static_cast<double>(array::cast_double_ndimage<T>(values[i]));
}

// load_row<float>, and the largest magnitude among the values: infinity when
// one is not finite.
inline double load_floats_bounded(const void* src, double* dst, size_t count) noexcept {
    const auto* in = static_cast<const float*>(src);
    const uint32x4_t magnitude = vdupq_n_u32(0x7fffffffu);
    uint32x4_t most = vdupq_n_u32(0), most2 = most;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const auto v = stream_load<float32x4_t>(in + i);
        most = vmaxq_u32(most, vandq_u32(vreinterpretq_u32_f32(v.a), magnitude));
        most2 = vmaxq_u32(most2, vandq_u32(vreinterpretq_u32_f32(v.b), magnitude));
        put_doubles(dst + i, v.a);
        put_doubles(dst + i + 4, v.b);
    }
    uint32_t bits = std::max(vmaxvq_u32(most), vmaxvq_u32(most2));
    for (; i < count; ++i) {
        uint32_t own;
        std::memcpy(&own, in + i, sizeof(own));
        bits = std::max(bits, own & 0x7fffffffu);
        dst[i] = in[i];
    }
    float peak;
    std::memcpy(&peak, &bits, sizeof(peak));
    return bits >= 0x7f800000u ? std::numeric_limits<double>::infinity() : peak;
}

struct RowOps {
    size_t size = 0;           // bytes per element
    LoadRow load = nullptr;
    StoreRow store = nullptr;
    SettleRow settle = nullptr;  // null for float64: nothing to do
};
template<class T, bool Dense>
RowOps ops_of() noexcept {
    return {sizeof(T), &load_row<T>, &store_row<T, Dense>, std::is_same_v<T, double> ? nullptr : &settle_row<T>};
}
template<bool Dense = false>
RowOps ops_of(uint32_t dtype) noexcept {
    switch (dtype) {
    case SM_FLOAT64: return ops_of<double, Dense>();
    case SM_FLOAT32: return ops_of<float, Dense>();
    case SM_BOOL:  // raw bytes, as SciPy's line buffers read and write them
    case SM_UINT8: return ops_of<uint8_t, Dense>();
    case SM_UINT16: return ops_of<uint16_t, Dense>();
    case SM_UINT32: return ops_of<uint32_t, Dense>();
    case SM_UINT64: return ops_of<uint64_t, Dense>();
    case SM_INT8: return ops_of<int8_t, Dense>();
    case SM_INT16: return ops_of<int16_t, Dense>();
    case SM_INT32: return ops_of<int32_t, Dense>();
    case SM_INT64: return ops_of<int64_t, Dense>();
    default: return {};
    }
}

// to[x * to_pitch + y] = from[y * from_pitch + x]
inline void transpose(const double* from, size_t from_pitch, double* to, size_t to_pitch, size_t rows,
                      size_t columns) noexcept {
    size_t y = 0;
    for (; y + 2 <= rows; y += 2) {
        const double *upper = from + y * from_pitch, *lower = upper + from_pitch;
        size_t x = 0;
        for (; x + 2 <= columns; x += 2) {
            const Vec a = vld1q_f64(upper + x), b = vld1q_f64(lower + x);
            vst1q_f64(to + x * to_pitch + y, vzip1q_f64(a, b));
            vst1q_f64(to + (x + 1) * to_pitch + y, vzip2q_f64(a, b));
        }
        if (x < columns) {
            to[x * to_pitch + y] = upper[x];
            to[x * to_pitch + y + 1] = lower[x];
        }
    }
    if (y < rows)
        for (size_t x = 0; x < columns; ++x) to[x * to_pitch + y] = from[y * from_pitch + x];
}
} // namespace sm::detail::cpu
#endif
