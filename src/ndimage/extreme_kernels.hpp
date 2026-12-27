#pragma once
// Row kernels for minimum and maximum filters in the array's own type.
//
// Floating-point kernels use FMIN and FMAX: a NaN in the window gives NaN and
// a tie between zeros gives the sign those instructions prefer. Callers look
// for both in the results and redo such windows in SciPy's order.
#include "order_simd.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace sm::detail::ndimage::extreme {

inline constexpr int max_inputs = 8;

template<class T, bool Max> struct Kernels {
    using L = simd::Lanes<T>;
    using V = typename L::V;
    static SM_SIMD_INLINE V best(V a, V b) noexcept {
        if constexpr (Max) return L::max(a, b);
        else return L::min(a, b);
    }

    // Calls body(x) for vectors that cover [0, n); the last one may overlap the
    // one before it, which repeats a min or max without changing it.
    template<class Body> static SM_SIMD_INLINE void sweep(size_t n, Body&& body) noexcept {
        size_t x = 0;
        for (; x + 4 * L::count <= n; x += 4 * L::count) {
            body(x);
            body(x + L::count);
            body(x + 2 * L::count);
            body(x + 3 * L::count);
        }
        for (; x + L::count <= n; x += L::count) body(x);
        if (x < n) body(n - L::count);
    }

    // out[x] = the extreme of in[0][x] .. in[Count - 1][x].
    template<int Count> static void reduce(const T* const* in, T* out, size_t n) noexcept {
        if (n < L::count) {
            T padded[Count][L::count] = {}, result[L::count];
            const T* rows[Count];
            for (int i = 0; i < Count; ++i) {
                std::memcpy(padded[i], in[i], n * sizeof(T));
                rows[i] = padded[i];
            }
            reduce<Count>(rows, result, L::count);
            std::memcpy(out, result, n * sizeof(T));
            return;
        }
        const T* p[Count];
        for (int i = 0; i < Count; ++i) p[i] = in[i];
        sweep(n, [&](size_t x) __attribute__((always_inline)) {
            V v[Count];
            for (int i = 0; i < Count; ++i) v[i] = L::load(p[i] + x);
            for (int left = Count; left > 1; left = (left + 1) / 2) {
                for (int i = 0; i < left / 2; ++i) v[i] = best(v[2 * i], v[2 * i + 1]);
                if (left % 2) v[left / 2] = v[left - 1];
            }
            L::store(out + x, v[0]);
        });
    }
    using Reduce = void (*)(const T* const*, T*, size_t) noexcept;
    static constexpr std::array<Reduce, max_inputs + 1> reduces{
        nullptr, &reduce<1>, &reduce<2>, &reduce<3>, &reduce<4>, &reduce<5>, &reduce<6>, &reduce<7>, &reduce<8>};
    // The same for any number of inputs.
    static void reduce_all(const T* const* in, size_t count, T* out, size_t n) noexcept {
        const size_t first = std::min<size_t>(count, max_inputs);
        reduces[first](in, out, n);
        const T* some[max_inputs];
        for (size_t i = first; i < count;) {
            const size_t more = std::min<size_t>(count - i, max_inputs - 1);
            some[0] = out;
            std::copy_n(in + i, more, some + 1);
            reduces[more + 1](some, out, n);
            i += more;
        }
    }

    // next[x] = best(carry[x], row[x]) and out[x] = best(next[x], suffix[x]).
    static void advance(const T* carry, const T* row, const T* suffix, T* next, T* out, size_t n) noexcept {
        if (n < L::count) {
            const T* two[2] = {carry, row};
            T sum[L::count];
            reduce<2>(two, sum, n);
            std::memcpy(next, sum, n * sizeof(T));
            two[0] = sum;
            two[1] = suffix;
            reduce<2>(two, out, n);
            return;
        }
        sweep(n, [&](size_t x) __attribute__((always_inline)) {
            const V v = best(L::load(carry + x), L::load(row + x));
            L::store(next + x, v);
            L::store(out + x, best(v, L::load(suffix + x)));
        });
    }
};

} // namespace sm::detail::ndimage::extreme
