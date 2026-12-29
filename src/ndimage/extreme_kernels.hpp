#pragma once
// Row kernels for minimum and maximum filters in the array's own type.
//
// Floating-point kernels use FMIN and FMAX: a NaN in the window gives NaN and
// a tie between zeros gives the sign those instructions prefer. Callers look
// for both in the results and redo such windows in SciPy's order, which the
// ordered kernels keep: inputs come in the order of the window, and the last of
// equal values wins. They must not meet a NaN.
#include "order_simd.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace sm::detail::ndimage::extreme {

inline constexpr int max_inputs = 8;

template<class T, bool Max, bool Ordered = false> struct Kernels {
    using L = simd::Lanes<T>;
    using V = typename L::V;
    static constexpr bool ordered = Ordered;
    static SM_SIMD_INLINE V best(V a, V b) noexcept {
        if constexpr (Ordered && Max) return L::pick_gt(a, b, a, b);
        else if constexpr (Ordered) return L::pick_lt(a, b, a, b);
        else if constexpr (Max) return L::max(a, b);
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

    // The extreme of in[i][x] + add[i] over i, and of out[x] unless this is the first part.
    template<int Count, bool First> static void reduce_sums(const T* const* in, const T* add, T* out, size_t n) noexcept {
        if (n < L::count) {
            T padded[Count][L::count] = {}, result[L::count] = {};
            const T* rows[Count];
            for (int i = 0; i < Count; ++i) {
                std::memcpy(padded[i], in[i], n * sizeof(T));
                rows[i] = padded[i];
            }
            if (!First) std::memcpy(result, out, n * sizeof(T));
            reduce_sums<Count, First>(rows, add, result, L::count);
            std::memcpy(out, result, n * sizeof(T));
            return;
        }
        const T* p[Count];
        V a[Count];
        for (int i = 0; i < Count; ++i) p[i] = in[i], a[i] = L::splat(add[i]);
        sweep(n, [&](size_t x) __attribute__((always_inline)) {
            V v[Count];
            for (int i = 0; i < Count; ++i) v[i] = L::add(L::load(p[i] + x), a[i]);
            for (int left = Count; left > 1; left = (left + 1) / 2) {
                for (int i = 0; i < left / 2; ++i) v[i] = best(v[2 * i], v[2 * i + 1]);
                if (left % 2) v[left / 2] = v[left - 1];
            }
            L::store(out + x, First ? v[0] : best(v[0], L::load(out + x)));
        });
    }
    using ReduceSums = void (*)(const T* const*, const T*, T*, size_t) noexcept;
    template<bool First> static constexpr std::array<ReduceSums, max_inputs + 1> sums{
        nullptr, &reduce_sums<1, First>, &reduce_sums<2, First>, &reduce_sums<3, First>, &reduce_sums<4, First>,
        &reduce_sums<5, First>, &reduce_sums<6, First>, &reduce_sums<7, First>, &reduce_sums<8, First>};
    static void reduce_all_sums(const T* const* in, const T* add, size_t count, T* out, size_t n, bool first) noexcept {
        for (size_t i = 0; i < count; i += max_inputs, first = false) {
            const size_t some = std::min<size_t>(count - i, max_inputs);
            (first ? sums<true> : sums<false>)[some](in + i, add + i, out, n);
        }
    }

    // The value that changes no extreme.
    static constexpr T neutral() noexcept {
        if constexpr (std::numeric_limits<T>::has_infinity)
            return Max ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity();
        else return Max ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max();
    }
    // Within every group of N samples, sample j becomes the extreme of the
    // samples whose bit is set in members[j] and of extra[j]. n is a multiple of N.
    template<int N> static void mix(T* row, size_t n, const uint8_t* members, const T* extra) noexcept {
        V more[N];
        T masks[N][N];
        for (int j = 0; j < N; ++j) {
            more[j] = L::splat(extra[j]);
            for (int k = 0; k < N; ++k) std::memset(&masks[j][k], members[j] >> k & 1 ? 0xff : 0, sizeof(T));
        }
        V keep[N][N];
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k) keep[j][k] = L::splat(masks[j][k]);
        const V none = L::splat(neutral());
        const auto group = [&](T* p) __attribute__((always_inline)) {
            V v[N], out[N];
            simd::Interleaved<N>::load(p, v);
            for (int j = 0; j < N; ++j) {
                out[j] = more[j];
                for (int k = 0; k < N; ++k) out[j] = best(out[j], L::select(keep[j][k], v[k], none));
            }
            simd::Interleaved<N>::store(p, out);
        };
        size_t x = 0;
        for (; x + N * L::count <= n; x += N * L::count) group(row + x);
        if (x < n) {
            T rest[N * L::count] = {};
            std::memcpy(rest, row + x, (n - x) * sizeof(T));
            group(rest);
            std::memcpy(row + x, rest, (n - x) * sizeof(T));
        }
    }

    // The same where the order counts: member s of sample j is order[j][s], and N stands for the padding.
    template<int N> static void mix_in_order(T* row, size_t n, const int8_t (*order)[5], T padding) noexcept {
        const auto group = [&](T* p) __attribute__((always_inline)) {
            V v[N + 1], out[N];
            simd::Interleaved<N>::load(p, v);
            v[N] = L::splat(padding);
            for (int j = 0; j < N; ++j) {
                out[j] = v[order[j][0]];
                for (int s = 1; s <= N; ++s) out[j] = best(out[j], v[order[j][s]]);
            }
            simd::Interleaved<N>::store(p, out);
        };
        size_t x = 0;
        for (; x + N * L::count <= n; x += N * L::count) group(row + x);
        if (x < n) {
            T rest[N * L::count] = {};
            std::memcpy(rest, row + x, (n - x) * sizeof(T));
            group(rest);
            std::memcpy(row + x, rest, (n - x) * sizeof(T));
        }
    }

    // next[x] = best(carry[x], row[x]) and out[x] = best(suffix[x], next[x]): the
    // rows of the suffix come first in the window.
    static void advance(const T* carry, const T* row, const T* suffix, T* next, T* out, size_t n) noexcept {
        if (n < L::count) {
            const T* two[2] = {carry, row};
            T sum[L::count];
            reduce<2>(two, sum, n);
            std::memcpy(next, sum, n * sizeof(T));
            two[0] = Ordered ? suffix : sum;
            two[1] = Ordered ? sum : suffix;
            reduce<2>(two, out, n);
            return;
        }
        sweep(n, [&](size_t x) __attribute__((always_inline)) {
            const V v = best(L::load(carry + x), L::load(row + x));
            L::store(next + x, v);
            L::store(out + x, Ordered ? best(L::load(suffix + x), v) : best(v, L::load(suffix + x)));
        });
    }
};

} // namespace sm::detail::ndimage::extreme
