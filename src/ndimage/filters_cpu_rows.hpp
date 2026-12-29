#pragma once
// The chains of a composite filter combined into rows of the result, in the
// result's own arithmetic (arm64).
#include "core/cpu_rows.hpp"
#include "filters_cpu_fused.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <cmath>
#include <type_traits>

namespace sm::detail::ndimage::rows {
using cpu::Vec;

SM_INLINE float32x4_t add(float32x4_t a, float32x4_t b) noexcept {
    float32x4_t r;
    __asm__("fadd %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(a), "w"(b));
    return r;
}
SM_INLINE float32x4_t sub(float32x4_t a, float32x4_t b) noexcept { return vsubq_f32(a, b); }
SM_INLINE float32x4_t mul(float32x4_t a, float32x4_t b) noexcept { return vmulq_f32(a, b); }
SM_INLINE float32x4_t root(float32x4_t a) noexcept { return vsqrtq_f32(a); }
SM_INLINE Vec root(Vec a) noexcept { return vsqrtq_f64(a); }
using cpu::add;
using cpu::mul;
using cpu::sub;

// Eight values as the result's dtype holds them.
template<class T> struct Eight;
template<> struct Eight<double> {
    static constexpr size_t N = 4;
    Vec v[N];
    static SM_INLINE Eight cast(const double* p) noexcept {
        return {{vld1q_f64(p), vld1q_f64(p + 2), vld1q_f64(p + 4), vld1q_f64(p + 6)}};
    }
    static SM_INLINE Eight load(const double* p) noexcept { return cast(p); }
    SM_INLINE void store(double* p) const noexcept { cpu::Doubles::put(p, v[0], v[1], v[2], v[3]); }
    SM_INLINE void stream(double* p) const noexcept { cpu::DoublesStreamed::put(p, v[0], v[1], v[2], v[3]); }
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
        cpu::stream_pair(p, vreinterpretq_f64_f32(v[0]), vreinterpretq_f64_f32(v[1]));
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

// Integers wrap around; a root is cut off, and that of a negative number is 0.
template<class T>
void combine_integers(Combine op, T* __restrict sum, const T* __restrict x, size_t n) noexcept {
    using U = std::common_type_t<std::make_unsigned_t<T>, unsigned>;  // as int, squares of 16 bits would overflow
    const auto square = [](T v) { return static_cast<U>(v) * static_cast<U>(v); };
    const auto root = [](T v) {
        // Below 2^16 the root of a number that is no square is further from the
        // next integer than a float32 rounds.
        using Real = std::conditional_t<sizeof(T) <= 2, float, double>;
        return v < 0 ? T{0} : static_cast<T>(std::sqrt(static_cast<Real>(v)));
    };
    const auto each = [&](auto&& f) SM_INLINE_LAMBDA {
        for (size_t i = 0; i < n; ++i) sum[i] = f(static_cast<U>(sum[i]), x[i]);
    };
    switch (op) {
    case Combine::add: each([&](U s, T v) { return static_cast<T>(s + static_cast<U>(v)); }); break;
    case Combine::sub: each([&](U s, T v) { return static_cast<T>(s - static_cast<U>(v)); }); break;
    // The first derivative initializes sum, so these unary operations must not read it.
    case Combine::square:
        for (size_t i = 0; i < n; ++i) sum[i] = static_cast<T>(square(x[i]));
        break;
    case Combine::square_sqrt:
        for (size_t i = 0; i < n; ++i) sum[i] = root(static_cast<T>(square(x[i])));
        break;
    case Combine::square_add: each([&](U s, T v) { return static_cast<T>(s + square(v)); }); break;
    case Combine::square_add_sqrt: each([&](U s, T v) { return root(static_cast<T>(s + square(v))); }); break;
    default: std::memcpy(sum, x, n * sizeof(T)); break;  // write, and xor_op as above
    }
}

// combine_rows by dtype; null for bool, whose arithmetic is logic (store_combined).
using CombineRows = void (*)(const Combine* ops, const double* const* values, size_t chains, void* target,
                             size_t count, bool stream) noexcept;
template<class T>
void combine_rows_of(const Combine* ops, const double* const* values, size_t chains, void* target, size_t count,
                     bool stream) noexcept {
    T* out = static_cast<T*>(target);
    if constexpr (std::is_floating_point_v<T>) {
        combine_rows<T>(ops, values, chains, out, count, stream);
    } else {
        constexpr size_t block = 256;
        for (size_t i = 0; i < count; i += block) {
            const size_t n = std::min(block, count - i);
            alignas(16) T sum[block], x[block];
            if (reads_target(ops[0])) std::memcpy(sum, out + i, n * sizeof(T));
            for (size_t c = 0; c < chains; ++c) {
                const bool alone = c == 0 && ops[0] == Combine::write;
                cpu::store_row<T>(values[c] + i, alone ? sum : x, n);
                if (!alone) combine_integers(ops[c], sum, x, n);
            }
            std::memcpy(out + i, sum, n * sizeof(T));
        }
    }
}
inline CombineRows combine_rows_for(uint32_t dtype) noexcept {
    switch (dtype) {
    case SM_FLOAT64: return &combine_rows_of<double>;
    case SM_FLOAT32: return &combine_rows_of<float>;
    case SM_UINT8: return &combine_rows_of<uint8_t>;
    case SM_UINT16: return &combine_rows_of<uint16_t>;
    case SM_UINT32: return &combine_rows_of<uint32_t>;
    case SM_UINT64: return &combine_rows_of<uint64_t>;
    case SM_INT8: return &combine_rows_of<int8_t>;
    case SM_INT16: return &combine_rows_of<int16_t>;
    case SM_INT32: return &combine_rows_of<int32_t>;
    case SM_INT64: return &combine_rows_of<int64_t>;
    default: return nullptr;
    }
}
} // namespace sm::detail::ndimage::rows
#endif
