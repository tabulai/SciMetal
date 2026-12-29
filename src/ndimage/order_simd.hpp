#pragma once
// NEON building blocks for order statistics: one trait per lane type, and
// comparator networks on lists of vectors. A list is sorted lane by lane, so
// every lane holds an independent problem. Results a caller does not use are
// removed by the compiler, which prunes the networks to the ranks needed.
#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <utility>

#define SM_SIMD_INLINE inline __attribute__((always_inline))

namespace sm::detail::ndimage::simd {

template<class V> SM_SIMD_INLINE V select_bits(V mask, V x, V y) noexcept {
    return (V)vbslq_u8((uint8x16_t)mask, (uint8x16_t)x, (uint8x16_t)y);
}

template<class T> struct Lanes;
// Floating-point min and max are FMIN and FMAX: a NaN operand gives NaN, and
// -0.0 orders below +0.0.
#define SM_DEFINE_LANES(T, VECTOR, COUNT, S)                                                            \
    template<> struct Lanes<T> {                                                                        \
        using V = VECTOR;                                                                               \
        static constexpr size_t count = COUNT;                                                          \
        static SM_SIMD_INLINE V load(const T* p) noexcept { return vld1q_##S(p); }                      \
        static SM_SIMD_INLINE void store(T* p, V v) noexcept { vst1q_##S(p, v); }                       \
        static SM_SIMD_INLINE V splat(T x) noexcept { return vdupq_n_##S(x); }                          \
        static SM_SIMD_INLINE V min(V a, V b) noexcept { return vminq_##S(a, b); }                      \
        static SM_SIMD_INLINE V max(V a, V b) noexcept { return vmaxq_##S(a, b); }                      \
        static SM_SIMD_INLINE V add(V a, V b) noexcept { return vaddq_##S(a, b); } /* integers wrap */  \
        static SM_SIMD_INLINE V sub(V a, V b) noexcept { return vsubq_##S(a, b); } /* integers wrap */  \
        template<int Shift> static SM_SIMD_INLINE V ext(V a, V b) noexcept {                            \
            if constexpr (Shift == 0) return a;                                                         \
            else return vextq_##S(a, b, Shift);                                                         \
        }                                                                                               \
        static SM_SIMD_INLINE V uzp1(V a, V b) noexcept { return vuzp1q_##S(a, b); }                    \
        static SM_SIMD_INLINE V uzp2(V a, V b) noexcept { return vuzp2q_##S(a, b); }                    \
        static SM_SIMD_INLINE V zip1(V a, V b) noexcept { return vzip1q_##S(a, b); }                    \
        static SM_SIMD_INLINE V zip2(V a, V b) noexcept { return vzip2q_##S(a, b); }                    \
        /* a > b ? x : y, a < b ? x : y */                                                              \
        static SM_SIMD_INLINE V pick_gt(V a, V b, V x, V y) noexcept { return vbslq_##S(vcgtq_##S(a, b), x, y); } \
        static SM_SIMD_INLINE V pick_lt(V a, V b, V x, V y) noexcept { return vbslq_##S(vcltq_##S(a, b), x, y); } \
        /* x where the bits of mask are set, else y */                                                  \
        static SM_SIMD_INLINE V select(V mask, V x, V y) noexcept { return select_bits(mask, x, y); }   \
    };
SM_DEFINE_LANES(uint8_t, uint8x16_t, 16, u8)
SM_DEFINE_LANES(int8_t, int8x16_t, 16, s8)
SM_DEFINE_LANES(uint16_t, uint16x8_t, 8, u16)
SM_DEFINE_LANES(int16_t, int16x8_t, 8, s16)
SM_DEFINE_LANES(uint32_t, uint32x4_t, 4, u32)
SM_DEFINE_LANES(int32_t, int32x4_t, 4, s32)
SM_DEFINE_LANES(float, float32x4_t, 4, f32)
SM_DEFINE_LANES(double, float64x2_t, 2, f64)
#undef SM_DEFINE_LANES
// 64-bit integers have a comparison but no min or max instruction.
#define SM_DEFINE_LANES(T, VECTOR, S)                                                                   \
    template<> struct Lanes<T> {                                                                        \
        using V = VECTOR;                                                                               \
        static constexpr size_t count = 2;                                                              \
        static SM_SIMD_INLINE V load(const T* p) noexcept { return vld1q_##S(p); }                      \
        static SM_SIMD_INLINE void store(T* p, V v) noexcept { vst1q_##S(p, v); }                       \
        static SM_SIMD_INLINE V splat(T x) noexcept { return vdupq_n_##S(x); }                          \
        static SM_SIMD_INLINE V min(V a, V b) noexcept { return vbslq_##S(vcltq_##S(a, b), a, b); }     \
        static SM_SIMD_INLINE V max(V a, V b) noexcept { return vbslq_##S(vcgtq_##S(a, b), a, b); }     \
        static SM_SIMD_INLINE V add(V a, V b) noexcept { return vaddq_##S(a, b); }                      \
        static SM_SIMD_INLINE V sub(V a, V b) noexcept { return vsubq_##S(a, b); }                      \
        template<int Shift> static SM_SIMD_INLINE V ext(V a, V b) noexcept {                            \
            if constexpr (Shift == 0) return a;                                                         \
            else return vextq_##S(a, b, Shift);                                                         \
        }                                                                                               \
        static SM_SIMD_INLINE V select(V mask, V x, V y) noexcept { return select_bits(mask, x, y); }   \
    };
SM_DEFINE_LANES(int64_t, int64x2_t, s64)
SM_DEFINE_LANES(uint64_t, uint64x2_t, u64)
#undef SM_DEFINE_LANES

// Non-temporal 32-byte store pair (`stnp`) for large write-only outputs (>=12 MiB),
// avoiding DRAM Read-For-Ownership traffic and L2 cache eviction of ring/suffix buffers.
template<class T, bool Stream>
SM_SIMD_INLINE void store_pair(T* p, typename Lanes<T>::V a, typename Lanes<T>::V b) noexcept {
#if defined(__aarch64__)
    if constexpr (Stream) {
        struct Block32 { char bytes[32]; };
        asm volatile("stnp %q1, %q2, [%3]"
                     : "=m"(*reinterpret_cast<Block32*>(p))
                     : "w"(a), "w"(b), "r"(p));
        return;
    }
#endif
    Lanes<T>::store(p, a);
    Lanes<T>::store(p + Lanes<T>::count, b);
}

SM_SIMD_INLINE void stream_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dmb ishst" ::: "memory");
#endif
}

// Loads and stores of N interleaved sequences, N from 2 to 4.
template<int N> struct Interleaved;
#define SM_DEFINE_INTERLEAVED(N, T, S)                                                                  \
    static SM_SIMD_INLINE void load(const T* p, typename Lanes<T>::V* v) noexcept {                     \
        const auto all = vld##N##q_##S(p);                                                              \
        for (int i = 0; i < N; ++i) v[i] = all.val[i];                                                  \
    }                                                                                                   \
    static SM_SIMD_INLINE void store(T* p, const typename Lanes<T>::V* v) noexcept {                    \
        decltype(vld##N##q_##S(p)) all;                                                                 \
        for (int i = 0; i < N; ++i) all.val[i] = v[i];                                                  \
        vst##N##q_##S(p, all);                                                                          \
    }
#define SM_DEFINE_INTERLEAVED_TYPES(N)                                                                  \
    template<> struct Interleaved<N> {                                                                  \
        SM_DEFINE_INTERLEAVED(N, uint8_t, u8) SM_DEFINE_INTERLEAVED(N, int8_t, s8)                      \
        SM_DEFINE_INTERLEAVED(N, uint16_t, u16) SM_DEFINE_INTERLEAVED(N, int16_t, s16)                  \
        SM_DEFINE_INTERLEAVED(N, uint32_t, u32) SM_DEFINE_INTERLEAVED(N, int32_t, s32)                  \
        SM_DEFINE_INTERLEAVED(N, uint64_t, u64) SM_DEFINE_INTERLEAVED(N, int64_t, s64)                  \
        SM_DEFINE_INTERLEAVED(N, float, f32) SM_DEFINE_INTERLEAVED(N, double, f64)                      \
    };
SM_DEFINE_INTERLEAVED_TYPES(2)
SM_DEFINE_INTERLEAVED_TYPES(3)
SM_DEFINE_INTERLEAVED_TYPES(4)
#undef SM_DEFINE_INTERLEAVED_TYPES
#undef SM_DEFINE_INTERLEAVED

// True when every one of the n values is a nonzero number: no NaN, no zero of either sign.
inline bool all_nonzero_numbers(const float* p, size_t n) noexcept {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    uint32x4_t ok[4] = {vdupq_n_u32(~0u), vdupq_n_u32(~0u), vdupq_n_u32(~0u), vdupq_n_u32(~0u)};
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (size_t k = 0; k < 4; ++k) ok[k] = vandq_u32(ok[k], vcagtq_f32(vld1q_f32(p + i + 4 * k), zero));
    bool rest = true;
    for (; i < n; ++i) rest &= p[i] > 0.0f || p[i] < 0.0f;
    return rest && vminvq_u32(vandq_u32(vandq_u32(ok[0], ok[1]), vandq_u32(ok[2], ok[3]))) != 0;
}
inline bool all_nonzero_numbers(const double* p, size_t n) noexcept {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const uint64x2_t all = vdupq_n_u64(~uint64_t{0});
    uint64x2_t ok[4] = {all, all, all, all};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (size_t k = 0; k < 4; ++k) ok[k] = vandq_u64(ok[k], vcagtq_f64(vld1q_f64(p + i + 2 * k), zero));
    bool rest = true;
    for (; i < n; ++i) rest &= p[i] > 0.0 || p[i] < 0.0;
    const uint64x2_t both = vandq_u64(vandq_u64(ok[0], ok[1]), vandq_u64(ok[2], ok[3]));
    return rest && (vgetq_lane_u64(both, 0) & vgetq_lane_u64(both, 1)) != 0;
}

// Tracks whether every vector passed to update() holds only nonzero numbers (no NaN, no +/-0.0).
template<class T> struct NonzeroTracker {
    SM_SIMD_INLINE void update(typename Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update2(typename Lanes<T>::V, typename Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update4(typename Lanes<T>::V, typename Lanes<T>::V, typename Lanes<T>::V, typename Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update_notnan(typename Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update_notnan2(typename Lanes<T>::V, typename Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update_notnan4(typename Lanes<T>::V, typename Lanes<T>::V, typename Lanes<T>::V, typename Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update_scalar(T) noexcept {}
    SM_SIMD_INLINE void update_scalar_notnan(T) noexcept {}
    SM_SIMD_INLINE bool all_nonzero() const noexcept { return true; }
};
template<> struct NonzeroTracker<float> {
    uint32x4_t ok0 = vdupq_n_u32(~0u), ok1 = vdupq_n_u32(~0u), ok2 = vdupq_n_u32(~0u), ok3 = vdupq_n_u32(~0u);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    bool scalar_ok = true;
    SM_SIMD_INLINE void update(float32x4_t v) noexcept { ok0 = vandq_u32(ok0, vcagtq_f32(v, zero)); }
    SM_SIMD_INLINE void update2(float32x4_t a, float32x4_t b) noexcept {
        ok0 = vandq_u32(ok0, vcagtq_f32(a, zero));
        ok1 = vandq_u32(ok1, vcagtq_f32(b, zero));
    }
    SM_SIMD_INLINE void update4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        ok0 = vandq_u32(ok0, vcagtq_f32(a, zero));
        ok1 = vandq_u32(ok1, vcagtq_f32(b, zero));
        ok2 = vandq_u32(ok2, vcagtq_f32(c, zero));
        ok3 = vandq_u32(ok3, vcagtq_f32(d, zero));
    }
    SM_SIMD_INLINE void update_notnan(float32x4_t v) noexcept { ok0 = vandq_u32(ok0, vceqq_f32(v, v)); }
    SM_SIMD_INLINE void update_notnan2(float32x4_t a, float32x4_t b) noexcept {
        ok0 = vandq_u32(ok0, vceqq_f32(a, a));
        ok1 = vandq_u32(ok1, vceqq_f32(b, b));
    }
    SM_SIMD_INLINE void update_notnan4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        ok0 = vandq_u32(ok0, vceqq_f32(a, a));
        ok1 = vandq_u32(ok1, vceqq_f32(b, b));
        ok2 = vandq_u32(ok2, vceqq_f32(c, c));
        ok3 = vandq_u32(ok3, vceqq_f32(d, d));
    }
    SM_SIMD_INLINE void update_scalar(float x) noexcept { scalar_ok &= (x > 0.0f || x < 0.0f); }
    SM_SIMD_INLINE void update_scalar_notnan(float x) noexcept { scalar_ok &= (x == x); }
    SM_SIMD_INLINE bool all_nonzero() const noexcept {
        return scalar_ok && vminvq_u32(vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3))) != 0;
    }
};
template<> struct NonzeroTracker<double> {
    uint64x2_t ok0 = vdupq_n_u64(~uint64_t{0}), ok1 = vdupq_n_u64(~uint64_t{0});
    uint64x2_t ok2 = vdupq_n_u64(~uint64_t{0}), ok3 = vdupq_n_u64(~uint64_t{0});
    const float64x2_t zero = vdupq_n_f64(0.0);
    bool scalar_ok = true;
    SM_SIMD_INLINE void update(float64x2_t v) noexcept { ok0 = vandq_u64(ok0, vcagtq_f64(v, zero)); }
    SM_SIMD_INLINE void update2(float64x2_t a, float64x2_t b) noexcept {
        ok0 = vandq_u64(ok0, vcagtq_f64(a, zero));
        ok1 = vandq_u64(ok1, vcagtq_f64(b, zero));
    }
    SM_SIMD_INLINE void update4(float64x2_t a, float64x2_t b, float64x2_t c, float64x2_t d) noexcept {
        ok0 = vandq_u64(ok0, vcagtq_f64(a, zero));
        ok1 = vandq_u64(ok1, vcagtq_f64(b, zero));
        ok2 = vandq_u64(ok2, vcagtq_f64(c, zero));
        ok3 = vandq_u64(ok3, vcagtq_f64(d, zero));
    }
    SM_SIMD_INLINE void update_notnan(float64x2_t v) noexcept { ok0 = vandq_u64(ok0, vceqq_f64(v, v)); }
    SM_SIMD_INLINE void update_notnan2(float64x2_t a, float64x2_t b) noexcept {
        ok0 = vandq_u64(ok0, vceqq_f64(a, a));
        ok1 = vandq_u64(ok1, vceqq_f64(b, b));
    }
    SM_SIMD_INLINE void update_notnan4(float64x2_t a, float64x2_t b, float64x2_t c, float64x2_t d) noexcept {
        ok0 = vandq_u64(ok0, vceqq_f64(a, a));
        ok1 = vandq_u64(ok1, vceqq_f64(b, b));
        ok2 = vandq_u64(ok2, vceqq_f64(c, c));
        ok3 = vandq_u64(ok3, vceqq_f64(d, d));
    }
    SM_SIMD_INLINE void update_scalar(double x) noexcept { scalar_ok &= (x > 0.0 || x < 0.0); }
    SM_SIMD_INLINE void update_scalar_notnan(double x) noexcept { scalar_ok &= (x == x); }
    SM_SIMD_INLINE bool all_nonzero() const noexcept {
        const uint64x2_t both = vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3));
        return scalar_ok && (vgetq_lane_u64(both, 0) & vgetq_lane_u64(both, 1)) != 0;
    }
};
// True when some value is a NaN.
inline bool has_nan(const float* p, size_t n) noexcept {
    uint32x4_t ok[4] = {vdupq_n_u32(~0u), vdupq_n_u32(~0u), vdupq_n_u32(~0u), vdupq_n_u32(~0u)};
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (size_t k = 0; k < 4; ++k) {
            const float32x4_t v = vld1q_f32(p + i + 4 * k);
            ok[k] = vandq_u32(ok[k], vceqq_f32(v, v));
        }
    }
    bool rest = true;
    for (; i < n; ++i) rest &= p[i] == p[i];
    return !rest || vminvq_u32(vandq_u32(vandq_u32(ok[0], ok[1]), vandq_u32(ok[2], ok[3]))) == 0;
}
inline bool has_nan(const double* p, size_t n) noexcept {
    const uint64x2_t all = vdupq_n_u64(~uint64_t{0});
    uint64x2_t ok[4] = {all, all, all, all};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (size_t k = 0; k < 4; ++k) {
            const float64x2_t v = vld1q_f64(p + i + 2 * k);
            ok[k] = vandq_u64(ok[k], vceqq_f64(v, v));
        }
    }
    bool rest = true;
    for (; i < n; ++i) rest &= p[i] == p[i];
    const uint64x2_t both = vandq_u64(vandq_u64(ok[0], ok[1]), vandq_u64(ok[2], ok[3]));
    return !rest || (vgetq_lane_u64(both, 0) & vgetq_lane_u64(both, 1)) == 0;
}
// NaNs become `other`; other values stay.
template<class T> inline void replace_nans(T* __restrict__ p, size_t n, T other) noexcept {
    for (size_t i = 0; i < n; ++i) p[i] = p[i] != p[i] ? other : p[i];
}
// The NaNs of `p`, made quiet, take the place of what `to` holds there.
template<class T> inline void put_nans(const T* __restrict__ p, T* __restrict__ to, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) to[i] = p[i] != p[i] ? p[i] + p[i] : to[i];
}
// True when some value is -0.0.
inline bool has_negative_zero(const float* p, size_t n) noexcept {
    uint32x4_t found = vdupq_n_u32(0);
    const uint32x4_t pattern = vdupq_n_u32(0x80000000u);
    const uint32_t* bits = reinterpret_cast<const uint32_t*>(p);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) found = vorrq_u32(found, vceqq_u32(vld1q_u32(bits + i), pattern));
    bool rest = false;
    for (; i < n; ++i) rest |= bits[i] == 0x80000000u;
    return rest || vmaxvq_u32(found) != 0;
}
inline bool has_negative_zero(const double* p, size_t n) noexcept {
    uint64x2_t found = vdupq_n_u64(0);
    const uint64x2_t pattern = vdupq_n_u64(uint64_t{1} << 63);
    const uint64_t* bits = reinterpret_cast<const uint64_t*>(p);
    size_t i = 0;
    for (; i + 2 <= n; i += 2) found = vorrq_u64(found, vceqq_u64(vld1q_u64(bits + i), pattern));
    bool rest = false;
    for (; i < n; ++i) rest |= bits[i] == uint64_t{1} << 63;
    return rest || (vgetq_lane_u64(found, 0) | vgetq_lane_u64(found, 1)) != 0;
}

template<class V, int N> struct List { V v[N]; };

template<class L> struct Network {
    using V = typename L::V;
    template<int N> using Sorted = List<V, N>;

    static SM_SIMD_INLINE void sort2(V& a, V& b) noexcept {
        const V low = L::min(a, b);
        b = L::max(a, b);
        a = low;
    }

    // The fewest known comparators for each length.
    template<int N> static SM_SIMD_INLINE void sort(V* v) noexcept {
        static_assert(N >= 1 && N <= 9);
        const auto c = [v](int i, int j) __attribute__((always_inline)) { sort2(v[i], v[j]); };
        if constexpr (N == 2) { c(0, 1); }
        if constexpr (N == 3) { c(0, 2); c(0, 1); c(1, 2); }
        if constexpr (N == 4) { c(0, 2); c(1, 3); c(0, 1); c(2, 3); c(1, 2); }
        if constexpr (N == 5) { c(0, 3); c(1, 4); c(0, 2); c(1, 3); c(0, 1); c(2, 4); c(1, 2); c(3, 4); c(2, 3); }
        if constexpr (N == 6) {
            c(0, 5); c(1, 3); c(2, 4); c(1, 2); c(3, 4); c(0, 3); c(2, 5); c(0, 1); c(2, 3); c(4, 5); c(1, 2); c(3, 4);
        }
        if constexpr (N == 7) {
            c(0, 6); c(2, 3); c(4, 5); c(0, 2); c(1, 4); c(3, 6); c(0, 1); c(2, 5); c(3, 4); c(1, 2); c(4, 6);
            c(2, 3); c(4, 5); c(1, 2); c(3, 4); c(5, 6);
        }
        if constexpr (N == 8) {
            c(0, 2); c(1, 3); c(4, 6); c(5, 7); c(0, 4); c(1, 5); c(2, 6); c(3, 7); c(0, 1); c(2, 3); c(4, 5); c(6, 7);
            c(2, 4); c(3, 5); c(1, 4); c(3, 6); c(1, 2); c(3, 4); c(5, 6);
        }
        if constexpr (N == 9) {
            c(0, 3); c(1, 7); c(2, 5); c(4, 8); c(0, 7); c(2, 4); c(3, 8); c(5, 6); c(0, 2); c(1, 3); c(4, 5); c(7, 8);
            c(1, 4); c(3, 6); c(5, 7); c(0, 1); c(2, 4); c(3, 5); c(6, 8); c(2, 3); c(4, 5); c(6, 7); c(1, 2); c(3, 4);
            c(5, 6);
        }
    }

    template<int First, int Step, int N, int M>
    static SM_SIMD_INLINE Sorted<N> every(const Sorted<M>& a) noexcept {
        Sorted<N> out;
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            ((out.v[I] = a.v[First + Step * I]), ...);
        }(std::make_integer_sequence<int, N>{});
        return out;
    }

    // Batcher's odd-even merge for lists of any two lengths: merge the even and
    // the odd entries, then one comparator between neighbours.
    template<int A, int B>
    static SM_SIMD_INLINE Sorted<A + B> merge(const Sorted<A>& a, const Sorted<B>& b) noexcept {
        Sorted<A + B> out;
        if constexpr (A == 1 && B == 1) {
            out.v[0] = L::min(a.v[0], b.v[0]);
            out.v[1] = L::max(a.v[0], b.v[0]);
        } else {
            constexpr int even_a = (A + 1) / 2, odd_a = A / 2, even_b = (B + 1) / 2, odd_b = B / 2;
            constexpr int evens = even_a + even_b, odds = odd_a + odd_b;
            const Sorted<evens> d = merge<even_a, even_b>(every<0, 2, even_a>(a), every<0, 2, even_b>(b));
            Sorted<odds> e;
            if constexpr (odd_a == 0) e = every<1, 2, odd_b>(b);
            else if constexpr (odd_b == 0) e = every<1, 2, odd_a>(a);
            else e = merge<odd_a, odd_b>(every<1, 2, odd_a>(a), every<1, 2, odd_b>(b));
            out.v[0] = d.v[0];
            [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                ([&]() __attribute__((always_inline)) {
                    if constexpr (I + 1 < evens && I < odds) {
                        out.v[2 * I + 1] = L::min(d.v[I + 1], e.v[I]);
                        out.v[2 * I + 2] = L::max(d.v[I + 1], e.v[I]);
                    } else if constexpr (I + 1 < evens) {
                        out.v[2 * I + 1] = d.v[I + 1];
                    } else {
                        out.v[2 * I + 1] = e.v[I];
                    }
                }(), ...);
            }(std::make_integer_sequence<int, (evens - 1 > odds ? evens - 1 : odds)>{});
        }
        return out;
    }
};

} // namespace sm::detail::ndimage::simd
