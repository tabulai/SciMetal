#pragma once
// Rows of any real dtype to and from doubles, vectorized (arm64). The casts
// are array::cast_double_ndimage's: truncation toward zero, saturating at 32
// (or 64) bits and then keeping the low bits, as SciPy's line buffers do.
#include "filters_cpu_fused.hpp"
#include "filters_cpu_kernels.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <cstring>
#include <type_traits>

namespace sm::detail::ndimage::rows {
using kernels::Vec;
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
            const float64x2x4_t v = vld1q_f64_x4(in + i);
            vst1q_f64_x4(values + i, v);
        }
    } else if constexpr (std::is_same_v<T, float>) {
        for (; i + 8 <= count; i += 8) {
            put_doubles(values + i, vld1q_f32(in + i));
            put_doubles(values + i + 4, vld1q_f32(in + i + 4));
        }
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        for (; i + 16 <= count; i += 16) {
            const uint8x16_t v = vld1q_u8(in + i);
            put_doubles(values + i, vmovl_u8(vget_low_u8(v)));
            put_doubles(values + i + 8, vmovl_high_u8(v));
        }
    } else if constexpr (std::is_same_v<T, int8_t>) {
        for (; i + 16 <= count; i += 16) {
            const int8x16_t v = vld1q_s8(in + i);
            put_doubles(values + i, vmovl_s8(vget_low_s8(v)));
            put_doubles(values + i + 8, vmovl_high_s8(v));
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        for (; i + 8 <= count; i += 8) put_doubles(values + i, vld1q_u16(in + i));
    } else if constexpr (std::is_same_v<T, int16_t>) {
        for (; i + 8 <= count; i += 8) put_doubles(values + i, vld1q_s16(in + i));
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (; i + 4 <= count; i += 4) put_doubles(values + i, vld1q_u32(in + i));
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (; i + 4 <= count; i += 4) put_doubles(values + i, vld1q_s32(in + i));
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

template<class T>
void store_row(const double* values, void* target, size_t count) {
    T* out = static_cast<T*>(target);
    size_t i = 0;
    if constexpr (std::is_same_v<T, double>) {
        for (; i + 8 <= count; i += 8) vst1q_f64_x4(out + i, vld1q_f64_x4(values + i));
    } else if constexpr (std::is_same_v<T, float>) {
        for (; i + 4 <= count; i += 4)
            vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(values + i)), vld1q_f64(values + i + 2)));
    } else if constexpr (sizeof(T) == 1) {
        for (; i + 16 <= count; i += 16) {
            const int16x8_t low = vuzp1q_s16(vreinterpretq_s16_s32(four_i32(values + i)),
                                             vreinterpretq_s16_s32(four_i32(values + i + 4)));
            const int16x8_t high = vuzp1q_s16(vreinterpretq_s16_s32(four_i32(values + i + 8)),
                                              vreinterpretq_s16_s32(four_i32(values + i + 12)));
            vst1q_u8(reinterpret_cast<uint8_t*>(out + i),
                     vuzp1q_u8(vreinterpretq_u8_s16(low), vreinterpretq_u8_s16(high)));
        }
    } else if constexpr (sizeof(T) == 2) {
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v = vuzp1q_s16(vreinterpretq_s16_s32(four_i32(values + i)),
                                           vreinterpretq_s16_s32(four_i32(values + i + 4)));
            vst1q_u16(reinterpret_cast<uint16_t*>(out + i), vreinterpretq_u16_s16(v));
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (; i + 4 <= count; i += 4) vst1q_s32(out + i, four_i32(values + i));
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (; i + 4 <= count; i += 4) vst1q_u32(out + i, to_u32(vld1q_f64(values + i), vld1q_f64(values + i + 2)));
    } else if constexpr (std::is_same_v<T, int64_t>) {
        for (; i + 2 <= count; i += 2) vst1q_s64(out + i, vcvtq_s64_f64(vld1q_f64(values + i)));
    } else {
        for (; i + 2 <= count; i += 2) vst1q_u64(out + i, vcvtq_u64_f64(vld1q_f64(values + i)));
    }
    for (; i < count; ++i) out[i] = array::cast_double_ndimage<T>(values[i]);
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

// ---- chains into a float result ----------------------------------------------
SM_INLINE float32x4_t add(float32x4_t a, float32x4_t b) noexcept {
    float32x4_t r;
    __asm__("fadd %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(a), "w"(b));
    return r;
}
SM_INLINE float32x4_t sub(float32x4_t a, float32x4_t b) noexcept { return vsubq_f32(a, b); }
SM_INLINE float32x4_t mul(float32x4_t a, float32x4_t b) noexcept { return vmulq_f32(a, b); }
SM_INLINE float32x4_t root(float32x4_t a) noexcept { return vsqrtq_f32(a); }
SM_INLINE Vec root(Vec a) noexcept { return vsqrtq_f64(a); }
using kernels::add;
using kernels::mul;
using kernels::sub;

// Eight values as the result's dtype holds them.
template<class T> struct Eight;
template<> struct Eight<double> {
    static constexpr size_t N = 4;
    Vec v[N];
    static SM_INLINE Eight cast(const double* p) noexcept {
        return {{vld1q_f64(p), vld1q_f64(p + 2), vld1q_f64(p + 4), vld1q_f64(p + 6)}};
    }
    static SM_INLINE Eight load(const double* p) noexcept { return cast(p); }
    SM_INLINE void store(double* p) const noexcept { kernels::Doubles::put(p, v[0], v[1], v[2], v[3]); }
    SM_INLINE void stream(double* p) const noexcept { kernels::DoublesStreamed::put(p, v[0], v[1], v[2], v[3]); }
};
template<> struct Eight<float> {
    static constexpr size_t N = 2;
    float32x4_t v[N];
    static SM_INLINE Eight cast(const double* p) noexcept {
        return {{vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(p)), vld1q_f64(p + 2)),
                 vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(p + 4)), vld1q_f64(p + 6))}};
    }
    static SM_INLINE Eight load(const float* p) noexcept { return {{vld1q_f32(p), vld1q_f32(p + 4)}}; }
    SM_INLINE void store(float* p) const noexcept {
        vst1q_f32(p, v[0]);
        vst1q_f32(p + 4, v[1]);
    }
    SM_INLINE void stream(float* p) const noexcept {
        kernels::stream_pair(p, vreinterpretq_f64_f32(v[0]), vreinterpretq_f64_f32(v[1]));
    }
};
template<class E>
SM_INLINE void combine_eight(Combine op, E& sum, const E& x) noexcept {
    for (size_t i = 0; i < E::N; ++i) {
        switch (op) {
        case Combine::add: sum.v[i] = add(sum.v[i], x.v[i]); break;
        case Combine::sub: sum.v[i] = sub(sum.v[i], x.v[i]); break;
        case Combine::square: sum.v[i] = mul(x.v[i], x.v[i]); break;
        case Combine::square_add: sum.v[i] = add(sum.v[i], mul(x.v[i], x.v[i])); break;
        case Combine::square_sqrt: sum.v[i] = root(mul(x.v[i], x.v[i])); break;
        case Combine::square_add_sqrt: sum.v[i] = root(add(sum.v[i], mul(x.v[i], x.v[i]))); break;
        default: sum.v[i] = x.v[i]; break;  // write, and xor_op, which only bool results use
        }
    }
}
inline bool reads_target(Combine op) noexcept {
    return op == Combine::add || op == Combine::sub || op == Combine::square_add || op == Combine::square_add_sqrt;
}
// target[i] = the chains' values combined in order; the first operation may read the target.
template<class T>
void combine_rows(const Combine* ops, const double* const* values, size_t chains, T* target, size_t count,
                  bool stream) noexcept {
    using E = Eight<T>;
    const auto run = [&](auto&& block) {
        size_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const E result = block(i, target + i);
            if (stream) result.stream(target + i);
            else result.store(target + i);
        }
        if (i < count) {
            alignas(16) T tail[8] = {};
            std::memcpy(tail, target + i, (count - i) * sizeof(T));
            block(i, tail).store(tail);
            std::memcpy(target + i, tail, (count - i) * sizeof(T));
        }
    };
    // The values may be read up to the next multiple of 8.
    const auto two = [&]<Combine First, Combine Second>() {
        const double *a = values[0], *b = values[1];
        run([a, b](size_t i, const T*) __attribute__((always_inline)) {
            E sum{};
            combine_eight(First, sum, E::cast(a + i));
            combine_eight(Second, sum, E::cast(b + i));
            return sum;
        });
    };
    if (chains == 2 && ops[0] == Combine::write && ops[1] == Combine::add) {
        two.template operator()<Combine::write, Combine::add>();
    } else if (chains == 2 && ops[0] == Combine::square && ops[1] == Combine::square_add_sqrt) {
        two.template operator()<Combine::square, Combine::square_add_sqrt>();
    } else {
        const bool reads = reads_target(ops[0]);
        run([&](size_t i, const T* old) {
            E sum = reads ? E::load(old) : E{};
            for (size_t c = 0; c < chains; ++c) combine_eight(ops[c], sum, E::cast(values[c] + i));
            return sum;
        });
    }
}

struct RowOps {
    size_t size = 0;           // bytes per element
    LoadRow load = nullptr;
    StoreRow store = nullptr;
    SettleRow settle = nullptr;  // null for float64: nothing to do
};
template<class T>
RowOps ops_of() noexcept {
    return {sizeof(T), &load_row<T>, &store_row<T>, std::is_same_v<T, double> ? nullptr : &settle_row<T>};
}
inline RowOps ops_of(uint32_t dtype) noexcept {
    switch (dtype) {
    case SM_FLOAT64: return ops_of<double>();
    case SM_FLOAT32: return ops_of<float>();
    case SM_BOOL:  // raw bytes, as SciPy's line buffers read and write them
    case SM_UINT8: return ops_of<uint8_t>();
    case SM_UINT16: return ops_of<uint16_t>();
    case SM_UINT32: return ops_of<uint32_t>();
    case SM_UINT64: return ops_of<uint64_t>();
    case SM_INT8: return ops_of<int8_t>();
    case SM_INT16: return ops_of<int16_t>();
    case SM_INT32: return ops_of<int32_t>();
    case SM_INT64: return ops_of<int64_t>();
    default: return {};
    }
}
} // namespace sm::detail::ndimage::rows
#endif
