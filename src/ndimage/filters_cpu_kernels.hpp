#pragma once
// NEON micro-kernels of the CPU linear filters (arm64).
//
// Each kernel computes a block of 8 or 16 outputs over every tap before it
// stores anything, so the sums never leave the registers. Per output the
// operations, their order and their operand order are those of correlate_row
// in filters_cpu.cpp, which are SciPy's.
#include "filters.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

#define SM_INLINE inline __attribute__((always_inline))
#define SM_INLINE_LAMBDA __attribute__((always_inline))

namespace sm::detail::ndimage::kernels {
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

// A correlation as the kernels take it. The first `unfused` pairs (an even
// number) multiply and add in two roundings, the others fuse (see correlate_row).
struct Taps {
    const double* weights = nullptr;
    size_t size = 0, half = 0, unfused = 0;
    Symmetry symmetry = Symmetry::none;
};

template<Symmetry S>
SM_INLINE Vec pair(Vec low, Vec high) noexcept {
    return S == Symmetry::odd ? sub(low, high) : add(low, high);
}
template<bool Fused, int Lane>
SM_INLINE Vec step(Vec sum, Vec value, Vec weights) noexcept {
    return Fused ? fma<Lane>(sum, value, weights) : add(sum, mul<Lane>(value, weights));
}

// Columns [first, first + count) of the two rows a window gained, copied from
// `fresh` into the window as the kernel gets to them: a copy interleaved with
// arithmetic costs almost nothing, a separate one about a cycle per element.
struct Fresh {
    const double* source[2] = {nullptr, nullptr};
    double* slot[2] = {nullptr, nullptr};
    SM_INLINE void copy(size_t c) const noexcept {
        for (size_t row = 0; row < 2; ++row)
            Doubles::put(slot[row] + c, load(source[row] + c), load(source[row] + c + 2), load(source[row] + c + 4),
                         load(source[row] + c + 6));
    }
};

// One output row of a pass down the columns: rows[j] is tap j's row. Column
// first + c goes to target[c]; `count` is a multiple of 8.
template<Symmetry S, class Sink>
void one_row(const Taps& taps, const double* const* rows, size_t first, void* target, size_t count) noexcept {
    constexpr size_t B = 4;
    auto* out = static_cast<typename Sink::Type*>(target);
    const double* w = taps.weights;
    const size_t half = taps.half, size = taps.size;
    for (size_t done = 0; done < count; done += 2 * B) {
        const size_t c = first + done;
        Vec s[B];
        if constexpr (S == Symmetry::none) {
            const double* x = rows[size - 1] + c;
            Vec v = splat(w + size - 1);
            for (size_t i = 0; i < B; ++i) s[i] = mul(load(x + 2 * i), v);
            size_t j = 0;
            for (; j + 2 < size; j += 2) {
                const double *x0 = rows[j] + c, *x1 = rows[j + 1] + c;
                v = load(w + j);
                for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(x0 + 2 * i), v);
                for (size_t i = 0; i < B; ++i) s[i] = fma<1>(s[i], load(x1 + 2 * i), v);
            }
            if (j + 1 < size) {
                x = rows[j] + c;
                v = splat(w + j);
                for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(x + 2 * i), v);
            }
        } else {
            const double* x = rows[half] + c;
            Vec v = splat(w + half);
            for (size_t i = 0; i < B; ++i) s[i] = mul(load(x + 2 * i), v);
            const double* const* high = rows + 2 * half;
            const auto two_distances = [&]<bool Fused>(size_t k) SM_INLINE_LAMBDA {
                v = load(w + k);
                const double *a = rows[k] + c, *b = high[0] + c;
                for (size_t i = 0; i < B; ++i)
                    s[i] = step<Fused, 0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
                a = rows[k + 1] + c;
                b = high[-1] + c;
                for (size_t i = 0; i < B; ++i)
                    s[i] = step<Fused, 1>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
                high -= 2;
            };
            size_t k = 0;
            for (; k < taps.unfused; k += 2) two_distances.template operator()<false>(k);
            for (; k + 2 <= half; k += 2) two_distances.template operator()<true>(k);
            if (k < half) {
                v = splat(w + k);
                const double *a = rows[k] + c, *b = high[0] + c;
                for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
            }
        }
        Sink::put(out + done, s[0], s[1], s[2], s[3]);
    }
}

// Two adjacent output rows: rows[j] and rows[j + 1] are tap j of the upper and
// the lower one, so the pair needs size + 1 rows and every row is loaded once.
template<Symmetry S, class Sink, bool Refill>
void two_rows(const Taps& taps, const double* const* rows, size_t first, void* target, void* next_target, size_t count,
              const Fresh* fresh) noexcept {
    constexpr size_t B = 4;
    auto* upper = static_cast<typename Sink::Type*>(target);
    auto* lower = static_cast<typename Sink::Type*>(next_target);
    const double* w = taps.weights;
    const size_t half = taps.half, size = taps.size;
    for (size_t done = 0; done < count; done += 2 * B) {
        const size_t c = first + done;
        if constexpr (Refill) fresh->copy(c);
        Vec s[B], t[B];
        if constexpr (S == Symmetry::none) {
            Vec v = splat(w + size - 1);
            const double *x = rows[size - 1] + c, *y = rows[size] + c;
            for (size_t i = 0; i < B; ++i) {
                s[i] = mul(load(x + 2 * i), v);
                t[i] = mul(load(y + 2 * i), v);
            }
            if (size > 1) {
                x = rows[0] + c;
                v = splat(w);
                for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(x + 2 * i), v);
                for (size_t j = 1; j + 1 < size; ++j) {
                    x = rows[j] + c;
                    v = load(w + j - 1);
                    for (size_t i = 0; i < B; ++i) {
                        const Vec value = load(x + 2 * i);
                        t[i] = fma<0>(t[i], value, v);
                        s[i] = fma<1>(s[i], value, v);
                    }
                }
                x = rows[size - 1] + c;
                v = splat(w + size - 2);
                for (size_t i = 0; i < B; ++i) t[i] = fma<0>(t[i], load(x + 2 * i), v);
            }
        } else {
            // At distance k the upper row pairs rows k and 2h - k, the lower
            // one k + 1 and 2h + 1 - k. a/d and b/e below are the two on each
            // side; from one distance to the next they swap roles.
            const double *x = rows[half] + c, *y = rows[half + 1] + c;
            Vec v = splat(w + half);
            for (size_t i = 0; i < B; ++i) {
                s[i] = mul(load(x + 2 * i), v);
                t[i] = mul(load(y + 2 * i), v);
            }
            Vec a[B], b[B], d[B], e[B];
            const double* const* low = rows;
            const double* const* high = rows + 2 * half;
            const double* wk = w;
            x = low[0] + c;
            y = high[1] + c;
            for (size_t i = 0; i < B; ++i) {
                a[i] = load(x + 2 * i);
                b[i] = load(y + 2 * i);
            }
            const auto two_distances = [&]<bool Fused>() SM_INLINE_LAMBDA {
                const double *p = low[1] + c, *q = high[0] + c;
                v = load(wk);
                for (size_t i = 0; i < B; ++i) {
                    e[i] = load(q + 2 * i);
                    s[i] = step<Fused, 0>(s[i], pair<S>(a[i], e[i]), v);
                    d[i] = load(p + 2 * i);
                    t[i] = step<Fused, 0>(t[i], pair<S>(d[i], b[i]), v);
                }
                p = low[2] + c;
                q = high[-1] + c;
                for (size_t i = 0; i < B; ++i) {
                    b[i] = load(q + 2 * i);
                    s[i] = step<Fused, 1>(s[i], pair<S>(d[i], b[i]), v);
                    a[i] = load(p + 2 * i);
                    t[i] = step<Fused, 1>(t[i], pair<S>(a[i], e[i]), v);
                }
                low += 2;
                high -= 2;
                wk += 2;
            };
            size_t k = 0;
            for (; k < taps.unfused; k += 2) two_distances.template operator()<false>();
            for (; k + 2 <= half; k += 2) two_distances.template operator()<true>();
            if (k < half) {
                const double *p = low[1] + c, *q = high[0] + c;
                v = splat(wk);
                for (size_t i = 0; i < B; ++i) {
                    s[i] = fma<0>(s[i], pair<S>(a[i], load(q + 2 * i)), v);
                    t[i] = fma<0>(t[i], pair<S>(load(p + 2 * i), b[i]), v);
                }
            }
        }
        Sink::put(upper + done, s[0], s[1], s[2], s[3]);
        Sink::put(lower + done, t[0], t[1], t[2], t[3]);
    }
}

// A pass along a line: x[c + j] is tap j of output c. `count` is a multiple of 8.
template<Symmetry S, size_t B>
SM_INLINE void line_block(const Taps& taps, const double* x, Vec* s) noexcept {
    const double* w = taps.weights;
    const size_t half = taps.half, size = taps.size;
    if constexpr (S == Symmetry::none) {
        const double* p = x + size - 1;
        Vec v = splat(w + size - 1);
        for (size_t i = 0; i < B; ++i) s[i] = mul(load(p + 2 * i), v);
        size_t j = 0;
        for (; j + 2 < size; j += 2) {
            v = load(w + j);
            for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(x + j + 2 * i), v);
            for (size_t i = 0; i < B; ++i) s[i] = fma<1>(s[i], load(x + j + 1 + 2 * i), v);
        }
        if (j + 1 < size) {
            v = splat(w + j);
            for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(x + j + 2 * i), v);
        }
    } else {
        const double* p = x + half;
        Vec v = splat(w + half);
        for (size_t i = 0; i < B; ++i) s[i] = mul(load(p + 2 * i), v);
        const double *a = x, *b = x + 2 * half, *wk = w;
        const auto two_distances = [&]<bool Fused>() SM_INLINE_LAMBDA {
            v = load(wk);
            for (size_t i = 0; i < B; ++i)
                s[i] = step<Fused, 0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
            for (size_t i = 0; i < B; ++i)
                s[i] = step<Fused, 1>(s[i], pair<S>(load(a + 1 + 2 * i), load(b - 1 + 2 * i)), v);
            a += 2;
            b -= 2;
            wk += 2;
        };
        size_t k = 0;
        for (; k < taps.unfused; k += 2) two_distances.template operator()<false>();
        for (; k + 2 <= half; k += 2) two_distances.template operator()<true>();
        if (k < half) {
            v = splat(wk);
            for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
        }
    }
}
template<Symmetry S, class Sink>
void line(const Taps& taps, const double* x, void* target, size_t count) noexcept {
    auto* out = static_cast<typename Sink::Type*>(target);
    size_t c = 0;
    for (; c + 16 <= count; c += 16) {
        Vec s[8];
        line_block<S, 8>(taps, x + c, s);
        Sink::put(out + c, s[0], s[1], s[2], s[3]);
        Sink::put(out + c + 8, s[4], s[5], s[6], s[7]);
    }
    for (; c < count; c += 8) {
        Vec s[4];
        line_block<S, 4>(taps, x + c, s);
        Sink::put(out + c, s[0], s[1], s[2], s[3]);
    }
}
} // namespace sm::detail::ndimage::kernels
#endif
