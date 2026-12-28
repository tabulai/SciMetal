#pragma once
// NEON building blocks of the CPU stencil engines (arm64): arithmetic with a
// fixed operand order, and the ways a kernel stores a block of outputs.
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

#define SM_INLINE inline __attribute__((always_inline))
#define SM_INLINE_LAMBDA __attribute__((always_inline))

namespace sm::detail::cpu {
using Vec = float64x2_t;

// When both operands of an operation are NaN the first one's payload survives.
// Compilers exchange the operands of the intrinsics freely; these do not.
SM_INLINE Vec add(Vec a, Vec b) noexcept {
    Vec r;
    __asm__("fadd %0.2d, %1.2d, %2.2d" : "=w"(r) : "w"(a), "w"(b));
    return r;
}
SM_INLINE Vec sub(Vec a, Vec b) noexcept {
    Vec r;
    __asm__("fsub %0.2d, %1.2d, %2.2d" : "=w"(r) : "w"(a), "w"(b));
    return r;
}
SM_INLINE Vec mul(Vec a, Vec b) noexcept {
    Vec r;
    __asm__("fmul %0.2d, %1.2d, %2.2d" : "=w"(r) : "w"(a), "w"(b));
    return r;
}
// Weights are loaded two at a time and used by lane: broadcasting each one
// would take a slot in the arithmetic pipes, which bound these loops.
template<int Lane>
SM_INLINE Vec mul(Vec a, Vec weights) noexcept {
    Vec r;
    if constexpr (Lane == 0) __asm__("fmul %0.2d, %1.2d, %2.d[0]" : "=w"(r) : "w"(a), "w"(weights));
    else __asm__("fmul %0.2d, %1.2d, %2.d[1]" : "=w"(r) : "w"(a), "w"(weights));
    return r;
}
// sum + a * weight, rounded once.
template<int Lane>
SM_INLINE Vec fma(Vec sum, Vec a, Vec weights) noexcept {
    if constexpr (Lane == 0) __asm__("fmla %0.2d, %1.2d, %2.d[0]" : "+w"(sum) : "w"(a), "w"(weights));
    else __asm__("fmla %0.2d, %1.2d, %2.d[1]" : "+w"(sum) : "w"(a), "w"(weights));
    return sum;
}
SM_INLINE Vec load(const double* p) noexcept { return vld1q_f64(p); }
SM_INLINE Vec splat(const double* p) noexcept { return vld1q_dup_f64(p); }
// Loads for a source that is read once, 32 bytes at a time. Lines loaded this
// way do not displace others in the L2 cache; with 16 lanes on arrays larger
// than the caches that takes a quarter off the time of a light pass.
template<class V>
struct Two {
    V a, b;
};
template<class V>
SM_INLINE Two<V> stream_load(const void* p) noexcept {
    static_assert(sizeof(V) == 16);
    Two<V> v;
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(v.a), "=w"(v.b) : "r"(p), "m"(*static_cast<const uint8_t(*)[32]>(p)));
    return v;
}
SM_INLINE void stream_pair(void* p, Vec a, Vec b) noexcept {
    __asm__("stnp %q1, %q2, [%0]" : : "r"(p), "w"(a), "w"(b) : "memory");
}

// Where a kernel puts its outputs, eight at a time.
struct Doubles {
    using Type = double;
    static SM_INLINE void put(double* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        vst1q_f64(p, a);
        vst1q_f64(p + 2, b);
        vst1q_f64(p + 4, c);
        vst1q_f64(p + 6, d);
    }
};
// Past the caches: for outputs too large to stay in them.
struct DoublesStreamed {
    using Type = double;
    static SM_INLINE void put(double* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        stream_pair(p, a, b);
        stream_pair(p + 4, c, d);
    }
};
struct Floats {
    using Type = float;
    static SM_INLINE void put(float* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        vst1q_f32(p, vcvt_high_f32_f64(vcvt_f32_f64(a), b));
        vst1q_f32(p + 4, vcvt_high_f32_f64(vcvt_f32_f64(c), d));
    }
};
struct FloatsStreamed {
    using Type = float;
    static SM_INLINE void put(float* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        stream_pair(p, vreinterpretq_f64_f32(vcvt_high_f32_f64(vcvt_f32_f64(a), b)),
                    vreinterpretq_f64_f32(vcvt_high_f32_f64(vcvt_f32_f64(c), d)));
    }
};
// Doubles that went through float32, as a pass stored to a float32 array and read back.
struct DoublesViaFloat {
    using Type = double;
    static SM_INLINE Vec settle(Vec v) noexcept { return vcvt_f64_f32(vcvt_f32_f64(v)); }
    static SM_INLINE void put(double* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        Doubles::put(p, settle(a), settle(b), settle(c), settle(d));
    }
};
} // namespace sm::detail::cpu
#endif
