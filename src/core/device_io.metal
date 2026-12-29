// Conversions the GPU does around a call so the CPU does not have to: 8- and
// 16-bit integers to float32, float64 bit patterns to float32, and float32
// results to every integer dtype with SciPy's casts.
//
// All kernels access memory with threadgroup-strided coalesced vector loads
// and stores so adjacent lanes within each 32-thread SIMD group hit contiguous
// 128-byte cache lines.
#include <metal_stdlib>
#include "device_io_kernels.h"
using namespace metal;

template <typename T>
static inline float4 sm_io_load4(device const T* src, ulong at) {
    return float4(float(src[at]), float(src[at + 1]), float(src[at + 2]), float(src[at + 3]));
}
template <>
inline float4 sm_io_load4(device const uchar* src, ulong at) {
    return float4(*reinterpret_cast<device const uchar4*>(src + at));
}
template <>
inline float4 sm_io_load4(device const char* src, ulong at) {
    return float4(*reinterpret_cast<device const char4*>(src + at));
}
template <>
inline float4 sm_io_load4(device const ushort* src, ulong at) {
    return float4(*reinterpret_cast<device const ushort4*>(src + at));
}
template <>
inline float4 sm_io_load4(device const short* src, ulong at) {
    return float4(*reinterpret_cast<device const short4*>(src + at));
}

template <typename T>
kernel void sm_io_expand(constant SMIoParams& p [[buffer(0)]], device const T* src [[buffer(1)]],
                         device float* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]]) {
    constexpr ulong group_elems = ulong(SM_GPU_THREADS) * SM_IO_ELEMENTS_PER_THREAD;
    const ulong group_base = ulong(tg_id) * group_elems;
    if (group_base + group_elems <= p.elements) {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 4u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 4ul;
            *reinterpret_cast<device float4*>(dst + at) = sm_io_load4(src, at);
        }
        return;
    }
    for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 4u; ++iter) {
        const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 4ul;
        if (at + 4ul <= p.elements) {
            *reinterpret_cast<device float4*>(dst + at) = sm_io_load4(src, at);
        } else if (at < p.elements) {
            for (ulong i = at; i < p.elements; ++i) dst[i] = float(src[i]);
        }
    }
}
template [[host_name("sm_io_expand_u8")]] kernel void sm_io_expand<uchar>(constant SMIoParams&, device const uchar*, device float*, uint, uint);
template [[host_name("sm_io_expand_i8")]] kernel void sm_io_expand<char>(constant SMIoParams&, device const char*, device float*, uint, uint);
template [[host_name("sm_io_expand_u16")]] kernel void sm_io_expand<ushort>(constant SMIoParams&, device const ushort*, device float*, uint, uint);
template [[host_name("sm_io_expand_i16")]] kernel void sm_io_expand<short>(constant SMIoParams&, device const short*, device float*, uint, uint);

// binary64 bits -> binary32 bits, nearest even, NaNs quieted: what a C cast
// does (validated bit for bit against numpy.astype in probes/e3_narrow).
static inline uint sm_io_narrow_bits_u2(uint lo, uint hi) {
    const uint sign = hi & 0x80000000u;
    const uint e = (hi >> 20) & 0x7FFu;
    const uint mant = ((hi & 0x000FFFFFu) << 3) | (lo >> 29);
    const uint rem = lo & 0x1FFFFFFFu;
    // Fast path: normal float32 range (1 <= e - 896 <= 254). Overflow from
    // rounding 0x1.ffffffp127 carries cleanly into 0x7F800000 (+Inf).
    if (e - 897u < 254u) {
        uint r = ((e - 896u) << 23) | mant;
        r += (rem > 0x10000000u || (rem == 0x10000000u && (mant & 1u) != 0u)) ? 1u : 0u;
        return sign | r;
    }
    if (e == 0x7FFu) return sign | 0x7F800000u | ((mant | rem) != 0u ? (0x00400000u | mant) : 0u);
    const int E = int(e) - 896;
    if (E >= 255) return sign | 0x7F800000u;
    if (E < -23) return sign;
    const ulong b = (ulong(hi) << 32) | ulong(lo);
    const ulong M = (b & 0x000FFFFFFFFFFFFFul) | 0x0010000000000000ul;
    const uint shift = uint(30 - E);
    const ulong q = M >> shift, r2 = M & ((1ul << shift) - 1ul), tie = 1ul << (shift - 1u);
    uint r = uint(q);
    r += (r2 > tie || (r2 == tie && (r & 1u) != 0u)) ? 1u : 0u;
    return sign | r;
}
// The value range a call must know before it can trust float32, gathered while
// (or instead of) converting: each thread folds its elements, each SIMD group
// its threads, and then one atomic per SIMD group reaches the shared result.
struct SMIoSeen {
    uint finite = 0u, classes = 0u;
    uint4 finite4 = uint4(0u);
    void f64(uint hi, uint lo) {
        hi &= 0x7FFFFFFFu;
        if (hi < 0x7FF00000u) finite = max(finite, hi);
        else classes |= (hi == 0x7FF00000u && lo == 0u) ? SM_IO_HAS_INF : SM_IO_HAS_NAN;
    }
    void f32(uint4 bits) {
        bits &= 0x7FFFFFFFu;
        if (all(bits < 0x7F800000u)) {
            finite4 = max(finite4, bits);
        } else {
            const uint4 usual = select(uint4(0u), bits, bits < 0x7F800000u);
            finite4 = max(finite4, usual);
            classes |= (any(bits == 0x7F800000u) ? SM_IO_HAS_INF : 0u) |
                       (any(bits > 0x7F800000u) ? SM_IO_HAS_NAN : 0u);
        }
    }
    void publish(device atomic_uint* peaks) {
        finite = max(finite, max(max(finite4.x, finite4.y), max(finite4.z, finite4.w)));
        const uint group_finite = simd_max(finite), group_classes = simd_or(classes);
        if (!simd_is_first()) return;
        // Most groups find the running maximum already there: read before writing.
        if (group_finite > atomic_load_explicit(&peaks[0], memory_order_relaxed))
            atomic_fetch_max_explicit(&peaks[0], group_finite, memory_order_relaxed);
        if (group_classes) atomic_fetch_or_explicit(&peaks[1], group_classes, memory_order_relaxed);
    }
};
// dst is declared uint so that no float register ever holds the value.
// Each iteration loads 1 uint4 (2 doubles = 16 bytes) per thread coalesced
// across all 32 SIMD lanes (512 bytes contiguous) and writes 1 uint2 (8 bytes).
kernel void sm_io_narrow(constant SMIoParams& p [[buffer(0)]], device const uint2* src [[buffer(1)]],
                         device uint* dst [[buffer(2)]], device atomic_uint* peaks [[buffer(3)]],
                         uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    constexpr ulong group_elems = ulong(SM_GPU_THREADS) * SM_IO_ELEMENTS_PER_THREAD;
    const ulong group_base = ulong(tg_id) * group_elems;
    SMIoSeen seen;
    if (group_base + group_elems <= p.elements) {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 2u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 2ul;
            const uint4 ab = *reinterpret_cast<device const uint4*>(src + at);
            seen.f64(ab.y, ab.x);
            seen.f64(ab.w, ab.z);
            *reinterpret_cast<device uint2*>(dst + at) =
                uint2(sm_io_narrow_bits_u2(ab.x, ab.y), sm_io_narrow_bits_u2(ab.z, ab.w));
        }
    } else {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 2u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 2ul;
            if (at + 2ul <= p.elements) {
                const uint4 ab = *reinterpret_cast<device const uint4*>(src + at);
                seen.f64(ab.y, ab.x);
                seen.f64(ab.w, ab.z);
                *reinterpret_cast<device uint2*>(dst + at) =
                    uint2(sm_io_narrow_bits_u2(ab.x, ab.y), sm_io_narrow_bits_u2(ab.z, ab.w));
            } else if (at < p.elements) {
                const uint2 v = src[at];
                seen.f64(v.y, v.x);
                dst[at] = sm_io_narrow_bits_u2(v.x, v.y);
            }
        }
    }
    seen.publish(peaks);
}
// The range alone, for float32 input that is bound in place.
kernel void sm_io_peaks_f32(constant SMIoParams& p [[buffer(0)]], device const uint* src [[buffer(1)]],
                            device atomic_uint* peaks [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]]) {
    constexpr ulong group_elems = ulong(SM_GPU_THREADS) * SM_IO_ELEMENTS_PER_THREAD;
    const ulong group_base = ulong(tg_id) * group_elems;
    SMIoSeen seen;
    if (group_base + group_elems <= p.elements) {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 4u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 4ul;
            seen.f32(*reinterpret_cast<device const uint4*>(src + at));
        }
    } else {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 4u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 4ul;
            if (at + 4ul <= p.elements) {
                seen.f32(*reinterpret_cast<device const uint4*>(src + at));
            } else if (at < p.elements) {
                for (ulong i = at; i < p.elements; ++i) seen.f32(uint4(src[i]));
            }
        }
    }
    seen.publish(peaks);
}

// float32 -> integer as array::cast_double_ndimage does it: truncation,
// saturation at 32 or 64 bits, NaN to 0, then the low bits for narrow types.
static inline int4 sm_io_i32_sat(float4 x) {
    const bool4 in_range = x > -2147483648.0f && x < 2147483648.0f; // false for NaN
    int4 i = int4(select(float4(0.0f), x, in_range));
    i = select(i, int4(INT_MAX), x >= 2147483648.0f);
    return select(i, int4(INT_MIN), x <= -2147483648.0f);
}
static inline uint4 sm_io_u32_sat(float4 x) { // negative and NaN give 0
    const bool4 in_range = x >= 0.0f && x < 4294967296.0f;
    const uint4 u = uint4(select(float4(0.0f), x, in_range));
    return select(u, uint4(UINT_MAX), x >= 4294967296.0f);
}
// trunc(x) for 0 <= x < 2^64.
static inline ulong sm_io_trunc_u64(float x) {
    const uint b = as_type<uint>(x);
    if (b < 0x3F800000u) return 0ul;
    const int shift = int(b >> 23) - 150;
    const ulong m = (b & 0x007FFFFFu) | 0x00800000u;
    return shift >= 0 ? m << shift : m >> -shift;
}
static inline ulong sm_io_u64_sat(float x) {
    if (!(x >= 0.0f)) return 0ul;
    return x >= 18446744073709551616.0f ? ~0ul : sm_io_trunc_u64(x);
}
static inline ulong sm_io_i64_sat(float x) {
    if (isnan(x)) return 0ul;
    if (x >= 9223372036854775808.0f) return 0x7FFFFFFFFFFFFFFFul;
    if (x <= -9223372036854775808.0f) return 0x8000000000000000ul;
    const ulong m = sm_io_trunc_u64(fabs(x));
    return x < 0.0f ? 0ul - m : m;
}
// SciPy's dense filters negate, cast and negate back for unsigned outputs, which
// differs from plain truncation only where the 32-bit cast saturates.
static inline uint4 sm_io_low_bits(float4 x, bool dense_safe) {
    const uint4 plain = uint4(sm_io_i32_sat(x));
    return dense_safe ? select(plain, 0u - uint4(sm_io_i32_sat(-x)), x <= -1.0f) : plain;
}
static inline uint4 sm_io_to_u32(float4 x, bool dense_safe) {
    const uint4 plain = sm_io_u32_sat(x);
    return dense_safe ? select(plain, 0u - sm_io_u32_sat(-x), x <= -1.0f) : plain;
}

#define SM_IO_BODY(STORE4, STORE1)                                                                       \
    constexpr ulong group_elems = ulong(SM_GPU_THREADS) * SM_IO_ELEMENTS_PER_THREAD;                     \
    const ulong group_base = ulong(tg_id) * group_elems;                                                 \
    if (group_base + group_elems <= p.elements) {                                                        \
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 4u; ++iter) {                             \
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 4ul;             \
            const float4 x = *reinterpret_cast<device const float4*>(src + at);                          \
            STORE4;                                                                                      \
        }                                                                                                \
        return;                                                                                          \
    }                                                                                                    \
    for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 4u; ++iter) {                                 \
        const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 4ul;                 \
        if (at + 4ul <= p.elements) {                                                                    \
            const float4 x = *reinterpret_cast<device const float4*>(src + at);                          \
            STORE4;                                                                                      \
        } else if (at < p.elements) {                                                                    \
            for (ulong i = at; i < p.elements; ++i) {                                                    \
                const float4 x = float4(src[i]);                                                         \
                STORE1;                                                                                  \
            }                                                                                            \
        }                                                                                                \
    }

// Signed 8- and 16-bit types ignore dense_safe on the host: pass 0 for them.
kernel void sm_io_store_8(constant SMIoParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                          device uchar* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]]) {
    const bool safe = p.dense_safe != 0u;
    SM_IO_BODY(*reinterpret_cast<device uchar4*>(dst + at) = uchar4(sm_io_low_bits(x, safe) & 0xFFu),
               dst[i] = uchar(sm_io_low_bits(x, safe).x & 0xFFu))
}
kernel void sm_io_store_16(constant SMIoParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                           device ushort* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
    const bool safe = p.dense_safe != 0u;
    SM_IO_BODY(*reinterpret_cast<device ushort4*>(dst + at) = ushort4(sm_io_low_bits(x, safe) & 0xFFFFu),
               dst[i] = ushort(sm_io_low_bits(x, safe).x & 0xFFFFu))
}
kernel void sm_io_store_i32(constant SMIoParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                            device int* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]]) {
    SM_IO_BODY(*reinterpret_cast<device int4*>(dst + at) = sm_io_i32_sat(x), dst[i] = sm_io_i32_sat(x).x)
}
kernel void sm_io_store_u32(constant SMIoParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                            device uint* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]]) {
    const bool safe = p.dense_safe != 0u;
    SM_IO_BODY(*reinterpret_cast<device uint4*>(dst + at) = sm_io_to_u32(x, safe), dst[i] = sm_io_to_u32(x, safe).x)
}
kernel void sm_io_store_i64(constant SMIoParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                            device ulong* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]]) {
    constexpr ulong group_elems = ulong(SM_GPU_THREADS) * SM_IO_ELEMENTS_PER_THREAD;
    const ulong group_base = ulong(tg_id) * group_elems;
    if (group_base + group_elems <= p.elements) {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 2u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 2ul;
            const float2 x = *reinterpret_cast<device const float2*>(src + at);
            *reinterpret_cast<device ulong2*>(dst + at) = ulong2(sm_io_i64_sat(x.x), sm_io_i64_sat(x.y));
        }
        return;
    }
    for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 2u; ++iter) {
        const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 2ul;
        if (at + 2ul <= p.elements) {
            const float2 x = *reinterpret_cast<device const float2*>(src + at);
            *reinterpret_cast<device ulong2*>(dst + at) = ulong2(sm_io_i64_sat(x.x), sm_io_i64_sat(x.y));
        } else if (at < p.elements) {
            dst[at] = sm_io_i64_sat(src[at]);
        }
    }
}
static inline ulong sm_io_to_u64(float v, bool safe) {
    return (safe && v <= -1.0f) ? 0ul - sm_io_u64_sat(-v) : sm_io_u64_sat(v);
}
kernel void sm_io_store_u64(constant SMIoParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                            device ulong* dst [[buffer(2)]], uint tg_id [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]]) {
    const bool safe = p.dense_safe != 0u;
    constexpr ulong group_elems = ulong(SM_GPU_THREADS) * SM_IO_ELEMENTS_PER_THREAD;
    const ulong group_base = ulong(tg_id) * group_elems;
    if (group_base + group_elems <= p.elements) {
        for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 2u; ++iter) {
            const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 2ul;
            const float2 x = *reinterpret_cast<device const float2*>(src + at);
            *reinterpret_cast<device ulong2*>(dst + at) = ulong2(sm_io_to_u64(x.x, safe), sm_io_to_u64(x.y, safe));
        }
        return;
    }
    for (uint iter = 0; iter < SM_IO_ELEMENTS_PER_THREAD / 2u; ++iter) {
        const ulong at = group_base + (ulong(iter) * SM_GPU_THREADS + ulong(tid)) * 2ul;
        if (at + 2ul <= p.elements) {
            const float2 x = *reinterpret_cast<device const float2*>(src + at);
            *reinterpret_cast<device ulong2*>(dst + at) = ulong2(sm_io_to_u64(x.x, safe), sm_io_to_u64(x.y, safe));
        } else if (at < p.elements) {
            dst[at] = sm_io_to_u64(src[at], safe);
        }
    }
}
