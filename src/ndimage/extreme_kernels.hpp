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

    // Single-instruction scalar extreme with identical NaN / signed-zero semantics to `best(V, V)`.
    static SM_SIMD_INLINE T best_scalar(T a, T b) noexcept {
        if constexpr (std::is_same_v<T, double>) {
            if constexpr (Ordered) return Max ? (a > b ? a : b) : (a < b ? a : b);
            else if constexpr (Max) return vget_lane_f64(vmax_f64(vdup_n_f64(a), vdup_n_f64(b)), 0);
            else return vget_lane_f64(vmin_f64(vdup_n_f64(a), vdup_n_f64(b)), 0);
        } else if constexpr (std::is_same_v<T, float>) {
            if constexpr (Ordered) return Max ? (a > b ? a : b) : (a < b ? a : b);
            else if constexpr (Max) return vget_lane_f32(vmax_f32(vdup_n_f32(a), vdup_n_f32(b)), 0);
            else return vget_lane_f32(vmin_f32(vdup_n_f32(a), vdup_n_f32(b)), 0);
        } else {
            return Max ? (a > b ? a : b) : (a < b ? a : b);
        }
    }

    // Dispatches runtime value `r` in [0, N) to compile-time integral_constant<int, R>.
    template<size_t N, class Fn> static SM_SIMD_INLINE void dispatch_const(size_t r, Fn&& fn) noexcept {
        auto run = [&]<size_t... I>(std::index_sequence<I...>) __attribute__((always_inline)) {
            (void)(((r == I ? (fn(std::integral_constant<int, static_cast<int>(I)>{}), true) : false) || ...));
        };
        run(std::make_index_sequence<N>{});
    }

    // Applies final store transform: -1 = store v (no tracking), 0 = store v,
    // 1 = v - orig (black tophat), 2 = orig - v (white tophat).
    // Tracks extremum `v` for nonzero+not-NaN and (when StoreMode > 0) `res` for not-NaN,
    // so `orig - v == 0.0` for nonzero `v` never triggers false negative-zero rescans!
    template<int StoreMode>
    static SM_SIMD_INLINE V apply_store_vec(V v, const T* orig, size_t x) noexcept {
        if constexpr (StoreMode == 1) return L::sub(v, L::load(orig + x));
        else if constexpr (StoreMode == 2) return L::sub(L::load(orig + x), v);
        else return v;
    }
    template<int StoreMode>
    static SM_SIMD_INLINE void track_vec(simd::NonzeroTracker<T>& tr, V v, V res) noexcept {
        if constexpr (StoreMode >= 0) {
            tr.update(v);
            if constexpr (StoreMode > 0) tr.update_notnan(res);
        } else {
            (void)tr; (void)v; (void)res;
        }
    }
    template<int StoreMode>
    static SM_SIMD_INLINE void track_vec4(simd::NonzeroTracker<T>& tr, V v0, V v1, V v2, V v3,
                                          V r0, V r1, V r2, V r3) noexcept {
        if constexpr (StoreMode >= 0) {
            tr.update4(v0, v1, v2, v3);
            if constexpr (StoreMode > 0) tr.update_notnan4(r0, r1, r2, r3);
        } else {
            (void)tr; (void)v0; (void)v1; (void)v2; (void)v3; (void)r0; (void)r1; (void)r2; (void)r3;
        }
    }
    template<int StoreMode>
    static SM_SIMD_INLINE T apply_store_scalar(T v, const T* orig, size_t x) noexcept {
        if constexpr (StoreMode <= 0) return v;
        else if constexpr (std::is_floating_point_v<T>) return StoreMode == 1 ? v - orig[x] : orig[x] - v;
        else {
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(StoreMode == 1 ? static_cast<U>(v) - static_cast<U>(orig[x])
                                                 : static_cast<U>(orig[x]) - static_cast<U>(v));
        }
    }
    template<int StoreMode>
    static SM_SIMD_INLINE void track_scalar(simd::NonzeroTracker<T>& tr, T v, T res) noexcept {
        if constexpr (StoreMode >= 0) {
            tr.update_scalar(v);
            if constexpr (StoreMode > 0) tr.update_scalar_notnan(res);
        } else {
            (void)tr; (void)v; (void)res;
        }
    }

    // 4-block-parallel horizontal van Herk / Gil-Werman for wide windows (size >= 16, sizeof(T) == 8).
    // Runs 4 independent blocks in parallel across Firestorm's 4 FP/ASIMD units: O(1) ops per element!
    template<int StoreMode>
    static bool slide_vanherk_4blk(const T* __restrict in, const T* __restrict orig, T* __restrict out,
                                   size_t n, size_t S) noexcept {
        bool ok0 = true, ok1 = true, ok2 = true, ok3 = true;
        auto chk = [&](bool& ok, T v, T res) __attribute__((always_inline)) noexcept {
            if constexpr (std::is_floating_point_v<T> && StoreMode > 0) {
                ok &= (std::fabs(v) > T(0)) && (res == res);
            } else {
                (void)ok; (void)v; (void)res;
            }
        };
        T suf[512][4]; // interleaved across 4 blocks: single cache line per k, zero bank conflicts!
        size_t pos = 0;
        const size_t stride4 = 4 * S;
        for (; pos + stride4 <= n; pos += stride4) {
            const T* const p0 = in + pos;
            const T* const p1 = p0 + S;
            const T* const p2 = p1 + S;
            const T* const p3 = p2 + S;
            T s0 = p0[S - 1], s1 = p1[S - 1], s2 = p2[S - 1], s3 = p3[S - 1];
            suf[S - 1][0] = s0; suf[S - 1][1] = s1; suf[S - 1][2] = s2; suf[S - 1][3] = s3;
            for (size_t k = S - 1; k-- > 0;) {
                s0 = best_scalar(p0[k], s0); suf[k][0] = s0;
                s1 = best_scalar(p1[k], s1); suf[k][1] = s1;
                s2 = best_scalar(p2[k], s2); suf[k][2] = s2;
                s3 = best_scalar(p3[k], s3); suf[k][3] = s3;
            }
            T* const o0 = out + pos;
            T* const o1 = o0 + S;
            T* const o2 = o1 + S;
            T* const o3 = o2 + S;
            const T v0_0 = suf[0][0], v1_0 = suf[0][1], v2_0 = suf[0][2], v3_0 = suf[0][3];
            const T r0 = apply_store_scalar<StoreMode>(v0_0, orig, pos);
            const T r1 = apply_store_scalar<StoreMode>(v1_0, orig, pos + S);
            const T r2 = apply_store_scalar<StoreMode>(v2_0, orig, pos + 2 * S);
            const T r3 = apply_store_scalar<StoreMode>(v3_0, orig, pos + 3 * S);
            o0[0] = r0; o1[0] = r1; o2[0] = r2; o3[0] = r3;
            chk(ok0, v0_0, r0); chk(ok1, v1_0, r1); chk(ok2, v2_0, r2); chk(ok3, v3_0, r3);
            T q0 = p0[S], q1 = p1[S], q2 = p2[S], q3 = p3[S];
            const T v0_1 = best_scalar(suf[1][0], q0), v1_1 = best_scalar(suf[1][1], q1);
            const T v2_1 = best_scalar(suf[1][2], q2), v3_1 = best_scalar(suf[1][3], q3);
            const T u0 = apply_store_scalar<StoreMode>(v0_1, orig, pos + 1);
            const T u1 = apply_store_scalar<StoreMode>(v1_1, orig, pos + S + 1);
            const T u2 = apply_store_scalar<StoreMode>(v2_1, orig, pos + 2 * S + 1);
            const T u3 = apply_store_scalar<StoreMode>(v3_1, orig, pos + 3 * S + 1);
            o0[1] = u0; o1[1] = u1; o2[1] = u2; o3[1] = u3;
            chk(ok0, v0_1, u0); chk(ok1, v1_1, u1); chk(ok2, v2_1, u2); chk(ok3, v3_1, u3);
            for (size_t k = 2; k < S; ++k) {
                q0 = best_scalar(q0, p0[S + k - 1]);
                q1 = best_scalar(q1, p1[S + k - 1]);
                q2 = best_scalar(q2, p2[S + k - 1]);
                q3 = best_scalar(q3, p3[S + k - 1]);
                const T e0 = best_scalar(suf[k][0], q0);
                const T e1 = best_scalar(suf[k][1], q1);
                const T e2 = best_scalar(suf[k][2], q2);
                const T e3 = best_scalar(suf[k][3], q3);
                const T a0 = apply_store_scalar<StoreMode>(e0, orig, pos + k);
                const T a1 = apply_store_scalar<StoreMode>(e1, orig, pos + S + k);
                const T a2 = apply_store_scalar<StoreMode>(e2, orig, pos + 2 * S + k);
                const T a3 = apply_store_scalar<StoreMode>(e3, orig, pos + 3 * S + k);
                o0[k] = a0; o1[k] = a1; o2[k] = a2; o3[k] = a3;
                chk(ok0, e0, a0); chk(ok1, e1, a1); chk(ok2, e2, a2); chk(ok3, e3, a3);
            }
        }
        // Remaining single blocks of size S (and final partial block).
        for (; pos < n; pos += S) {
            const size_t rem_n = std::min(S, n - pos);
            const T* const p = in + pos;
            T s = p[S - 1];
            suf[S - 1][0] = s;
            for (size_t k = S - 1; k-- > 0;) {
                s = best_scalar(p[k], s);
                suf[k][0] = s;
            }
            const T r0 = apply_store_scalar<StoreMode>(suf[0][0], orig, pos);
            out[pos] = r0;
            chk(ok0, suf[0][0], r0);
            if (rem_n > 1) {
                T q = p[S];
                const T e1 = best_scalar(suf[1][0], q);
                const T u0 = apply_store_scalar<StoreMode>(e1, orig, pos + 1);
                out[pos + 1] = u0;
                chk(ok0, e1, u0);
                for (size_t k = 2; k < rem_n; ++k) {
                    q = best_scalar(q, p[S + k - 1]);
                    const T ek = best_scalar(suf[k][0], q);
                    const T a = apply_store_scalar<StoreMode>(ek, orig, pos + k);
                    out[pos + k] = a;
                    chk(ok0, ek, a);
                }
            }
        }
        if constexpr (std::is_floating_point_v<T> && StoreMode == 0) {
            return simd::all_nonzero_numbers(out, n);
        }
        return ok0 && ok1 && ok2 && ok3;
    }

    // Zero-spill 4x-unrolled SSA-register horizontal slide for P == 8 (sizes 8..15).
    template<int Rem, int StoreMode, bool Stream = false>
    static bool slide_p8(const T* __restrict in, const T* __restrict orig, T* __restrict out, size_t n) noexcept {
        constexpr size_t W = L::count;
        constexpr size_t S = 8 + static_cast<size_t>(Rem);
        simd::NonzeroTracker<T> tracker;
        const auto finish_tail = [&](size_t start) __attribute__((always_inline)) {
            for (size_t x = start; x < n; ++x) {
                T acc = in[x];
                for (size_t j = 1; j < S; ++j) acc = best_scalar(acc, in[x + j]);
                const T res = apply_store_scalar<StoreMode>(acc, orig, x);
                out[x] = res;
                track_scalar<StoreMode>(tracker, acc, res);
            }
        };
        const size_t in_vecs = (n + S - 1) / W;
        if constexpr (W == 2) {
            constexpr int Q = Rem / 2;
            constexpr int R = Rem & 1;
            constexpr int D = Q + R; // 0..4
            constexpr size_t Warmup = 3 + static_cast<size_t>(D);
            if (in_vecs <= Warmup + 1) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / 2, in_vecs - (Warmup + 1));
            V v_prev = L::load(in);
            V r2_b[Warmup], r4_b[Warmup - 1], r8_c[D > 0 ? D : 1];
            for (size_t k = 0; k < Warmup; ++k) {
                const V vc = L::load(in + (k + 1) * 2);
                r2_b[k] = best(v_prev, L::template ext<1>(v_prev, vc));
                v_prev = vc;
            }
            for (size_t k = 0; k + 1 < Warmup; ++k) r4_b[k] = best(r2_b[k], r2_b[k + 1]);
            if constexpr (D > 0) {
                for (int k = 0; k < D; ++k) r8_c[k] = best(r4_b[k], r4_b[k + 2]);
            }
            V r2_last = r2_b[Warmup - 1];
            V r4_m2 = r4_b[Warmup - 3];
            V r4_m1 = r4_b[Warmup - 2];
            size_t j = 0;
            for (; j + 4 <= out_vecs; j += 4) {
                const T* const p = in + (j + Warmup + 1) * 2;
                const V v0 = L::load(p + 0), v1 = L::load(p + 2), v2 = L::load(p + 4), v3 = L::load(p + 6);
                const V r2_0 = best(v_prev, L::template ext<1>(v_prev, v0));
                const V r2_1 = best(v0, L::template ext<1>(v0, v1));
                const V r2_2 = best(v1, L::template ext<1>(v1, v2));
                const V r2_3 = best(v2, L::template ext<1>(v2, v3));
                const V r4_0 = best(r2_last, r2_0);
                const V r4_1 = best(r2_0, r2_1);
                const V r4_2 = best(r2_1, r2_2);
                const V r4_3 = best(r2_2, r2_3);
                const V r8_0 = best(r4_m2, r4_0);
                const V r8_1 = best(r4_m1, r4_1);
                const V r8_2 = best(r4_0, r4_2);
                const V r8_3 = best(r4_1, r4_3);
                v_prev = v3; r2_last = r2_3; r4_m2 = r4_2; r4_m1 = r4_3;
                V h[D + 4];
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((h[I] = r8_c[I]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
                h[D + 0] = r8_0; h[D + 1] = r8_1; h[D + 2] = r8_2; h[D + 3] = r8_3;
                auto eval = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return h[k];
                    else if constexpr (R == 0) return best(h[k], h[k + Q]);
                    else return best(h[k], L::template ext<1>(h[k + Q], h[k + Q + 1]));
                };
                const size_t ox = j * 2;
                const V e0 = eval(std::integral_constant<int, 0>{});
                const V e1 = eval(std::integral_constant<int, 1>{});
                const V e2 = eval(std::integral_constant<int, 2>{});
                const V e3 = eval(std::integral_constant<int, 3>{});
                const V a0 = apply_store_vec<StoreMode>(e0, orig, ox + 0);
                const V a1 = apply_store_vec<StoreMode>(e1, orig, ox + 2);
                const V a2 = apply_store_vec<StoreMode>(e2, orig, ox + 4);
                const V a3 = apply_store_vec<StoreMode>(e3, orig, ox + 6);
                simd::store_pair<T, Stream>(out + ox + 0, a0, a1);
                simd::store_pair<T, Stream>(out + ox + 4, a2, a3);
                track_vec4<StoreMode>(tracker, e0, e1, e2, e3, a0, a1, a2, a3);
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((r8_c[I] = h[I + 4]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
            }
            for (; j < out_vecs; ++j) {
                const V vc = L::load(in + (j + Warmup + 1) * 2);
                const V r2_n = best(v_prev, L::template ext<1>(v_prev, vc));
                const V r4_n = best(r2_last, r2_n);
                const V r8_n = best(r4_m2, r4_n);
                v_prev = vc; r2_last = r2_n; r4_m2 = r4_m1; r4_m1 = r4_n;
                V ans;
                if constexpr (Rem == 0) ans = r8_n;
                else if constexpr (R == 0) ans = best(r8_c[0], r8_n);
                else ans = best(r8_c[0], L::template ext<1>(r8_c[Q], r8_n));
                const V res = apply_store_vec<StoreMode>(ans, orig, j * 2);
                L::store(out + j * 2, res);
                track_vec<StoreMode>(tracker, ans, res);
                if constexpr (D > 0) {
                    for (int m = 0; m + 1 < D; ++m) r8_c[m] = r8_c[m + 1];
                    r8_c[D - 1] = r8_n;
                }
            }
            finish_tail(out_vecs * 2);
            return tracker.all_nonzero();
        } else if constexpr (W == 4) {
            constexpr int Q = Rem / 4;
            constexpr int R = Rem & 3;
            constexpr int D = Q + (R > 0 ? 1 : 0); // 0..2
            constexpr size_t Warmup = 2 + static_cast<size_t>(D);
            if (in_vecs <= Warmup + 1) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / 4, in_vecs - (Warmup + 1));
            V v_prev = L::load(in);
            V r2_b[Warmup], r4_b[Warmup - 1], r8_c[D > 0 ? D : 1];
            for (size_t k = 0; k < Warmup; ++k) {
                const V vc = L::load(in + (k + 1) * 4);
                r2_b[k] = best(v_prev, L::template ext<1>(v_prev, vc));
                v_prev = vc;
            }
            for (size_t k = 0; k + 1 < Warmup; ++k) r4_b[k] = best(r2_b[k], L::template ext<2>(r2_b[k], r2_b[k + 1]));
            if constexpr (D > 0) {
                for (int k = 0; k < D; ++k) r8_c[k] = best(r4_b[k], r4_b[k + 1]);
            }
            V r2_last = r2_b[Warmup - 1];
            V r4_last = r4_b[Warmup - 2];
            size_t j = 0;
            for (; j + 4 <= out_vecs; j += 4) {
                const T* const p = in + (j + Warmup + 1) * 4;
                const V v0 = L::load(p + 0), v1 = L::load(p + 4), v2 = L::load(p + 8), v3 = L::load(p + 12);
                const V r2_0 = best(v_prev, L::template ext<1>(v_prev, v0));
                const V r2_1 = best(v0, L::template ext<1>(v0, v1));
                const V r2_2 = best(v1, L::template ext<1>(v1, v2));
                const V r2_3 = best(v2, L::template ext<1>(v2, v3));
                const V r4_0 = best(r2_last, L::template ext<2>(r2_last, r2_0));
                const V r4_1 = best(r2_0, L::template ext<2>(r2_0, r2_1));
                const V r4_2 = best(r2_1, L::template ext<2>(r2_1, r2_2));
                const V r4_3 = best(r2_2, L::template ext<2>(r2_2, r2_3));
                const V r8_0 = best(r4_last, r4_0);
                const V r8_1 = best(r4_0, r4_1);
                const V r8_2 = best(r4_1, r4_2);
                const V r8_3 = best(r4_2, r4_3);
                v_prev = v3; r2_last = r2_3; r4_last = r4_3;
                V h[D + 4];
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((h[I] = r8_c[I]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
                h[D + 0] = r8_0; h[D + 1] = r8_1; h[D + 2] = r8_2; h[D + 3] = r8_3;
                auto eval = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return h[k];
                    else if constexpr (R == 0) return best(h[k], h[k + Q]);
                    else return best(h[k], L::template ext<R>(h[k + Q], h[k + Q + 1]));
                };
                const size_t ox = j * 4;
                const V e0 = eval(std::integral_constant<int, 0>{});
                const V e1 = eval(std::integral_constant<int, 1>{});
                const V e2 = eval(std::integral_constant<int, 2>{});
                const V e3 = eval(std::integral_constant<int, 3>{});
                const V a0 = apply_store_vec<StoreMode>(e0, orig, ox + 0);
                const V a1 = apply_store_vec<StoreMode>(e1, orig, ox + 4);
                const V a2 = apply_store_vec<StoreMode>(e2, orig, ox + 8);
                const V a3 = apply_store_vec<StoreMode>(e3, orig, ox + 12);
                simd::store_pair<T, Stream>(out + ox + 0, a0, a1);
                simd::store_pair<T, Stream>(out + ox + 8, a2, a3);
                track_vec4<StoreMode>(tracker, e0, e1, e2, e3, a0, a1, a2, a3);
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((r8_c[I] = h[I + 4]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
            }
            for (; j < out_vecs; ++j) {
                const V vc = L::load(in + (j + Warmup + 1) * 4);
                const V r2_n = best(v_prev, L::template ext<1>(v_prev, vc));
                const V r4_n = best(r2_last, L::template ext<2>(r2_last, r2_n));
                const V r8_n = best(r4_last, r4_n);
                v_prev = vc; r2_last = r2_n; r4_last = r4_n;
                V ans;
                if constexpr (Rem == 0) ans = r8_n;
                else if constexpr (R == 0) ans = best(r8_c[0], r8_n);
                else ans = best(r8_c[0], L::template ext<R>(r8_c[Q], r8_n));
                const V res = apply_store_vec<StoreMode>(ans, orig, j * 4);
                L::store(out + j * 4, res);
                track_vec<StoreMode>(tracker, ans, res);
                if constexpr (D > 0) {
                    for (int m = 0; m + 1 < D; ++m) r8_c[m] = r8_c[m + 1];
                    r8_c[D - 1] = r8_n;
                }
            }
            finish_tail(out_vecs * 4);
            return tracker.all_nonzero();
        } else {
            // W == 8 or W == 16
            constexpr size_t NeedExtra = Rem > 0 ? 4 : 3;
            if (in_vecs <= NeedExtra) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / W, in_vecs - NeedExtra);
            V v_prev = L::load(in);
            V v_cur = L::load(in + W);
            V r2_0 = best(v_prev, L::template ext<1>(v_prev, v_cur));
            v_prev = v_cur; v_cur = L::load(in + 2 * W);
            V r2_1 = best(v_prev, L::template ext<1>(v_prev, v_cur));
            V r4_0 = best(r2_0, L::template ext<2>(r2_0, r2_1));
            V r8_0 = r4_0;
            if constexpr (Rem > 0) {
                v_prev = v_cur; v_cur = L::load(in + 3 * W);
                const V r2_2 = best(v_prev, L::template ext<1>(v_prev, v_cur));
                const V r4_1 = best(r2_1, L::template ext<2>(r2_1, r2_2));
                r8_0 = best(r4_0, L::template ext<4>(r4_0, r4_1));
                r2_1 = r2_2; r4_0 = r4_1;
            }
            size_t j = 0;
            for (; j + 4 <= out_vecs; j += 4) {
                const T* const p = in + (j + NeedExtra) * W;
                const V v0 = L::load(p + 0), v1 = L::load(p + W), v2 = L::load(p + 2 * W), v3 = L::load(p + 3 * W);
                const V n2_0 = best(v_cur, L::template ext<1>(v_cur, v0));
                const V n2_1 = best(v0, L::template ext<1>(v0, v1));
                const V n2_2 = best(v1, L::template ext<1>(v1, v2));
                const V n2_3 = best(v2, L::template ext<1>(v2, v3));
                const V n4_0 = best(r2_1, L::template ext<2>(r2_1, n2_0));
                const V n4_1 = best(n2_0, L::template ext<2>(n2_0, n2_1));
                const V n4_2 = best(n2_1, L::template ext<2>(n2_1, n2_2));
                const V n4_3 = best(n2_2, L::template ext<2>(n2_2, n2_3));
                const V n8_0 = best(r4_0, L::template ext<4>(r4_0, n4_0));
                const V n8_1 = best(n4_0, L::template ext<4>(n4_0, n4_1));
                const V n8_2 = best(n4_1, L::template ext<4>(n4_1, n4_2));
                const V n8_3 = best(n4_2, L::template ext<4>(n4_2, n4_3));
                v_cur = v3; r2_1 = n2_3; r4_0 = n4_3;
                V a0, a1, a2, a3;
                if constexpr (Rem == 0) {
                    a0 = n8_0; a1 = n8_1; a2 = n8_2; a3 = n8_3;
                } else {
                    a0 = best(r8_0, L::template ext<Rem>(r8_0, n8_0));
                    a1 = best(n8_0, L::template ext<Rem>(n8_0, n8_1));
                    a2 = best(n8_1, L::template ext<Rem>(n8_1, n8_2));
                    a3 = best(n8_2, L::template ext<Rem>(n8_2, n8_3));
                    r8_0 = n8_3;
                }
                const size_t ox = j * W;
                simd::store_pair<T, Stream>(out + ox + 0, apply_store_vec<StoreMode>(a0, orig, ox + 0),
                                            apply_store_vec<StoreMode>(a1, orig, ox + W));
                simd::store_pair<T, Stream>(out + ox + 2 * W, apply_store_vec<StoreMode>(a2, orig, ox + 2 * W),
                                            apply_store_vec<StoreMode>(a3, orig, ox + 3 * W));
            }
            for (; j < out_vecs; ++j) {
                const V vn = L::load(in + (j + NeedExtra) * W);
                const V n2 = best(v_cur, L::template ext<1>(v_cur, vn));
                const V n4 = best(r2_1, L::template ext<2>(r2_1, n2));
                const V n8 = best(r4_0, L::template ext<4>(r4_0, n4));
                v_cur = vn; r2_1 = n2; r4_0 = n4;
                V ans = n8;
                if constexpr (Rem > 0) {
                    ans = best(r8_0, L::template ext<Rem>(r8_0, n8));
                    r8_0 = n8;
                }
                L::store(out + j * W, apply_store_vec<StoreMode>(ans, orig, j * W));
            }
            finish_tail(out_vecs * W);
            return true;
        }
    }

    // Zero-spill 4x-unrolled SSA-register horizontal slide for P == 4 (sizes 4..7).
    template<int Rem, int StoreMode>
    static bool slide_p4(const T* __restrict in, const T* __restrict orig, T* __restrict out, size_t n) noexcept {
        constexpr size_t W = L::count;
        constexpr size_t S = 4 + static_cast<size_t>(Rem);
        simd::NonzeroTracker<T> tracker;
        const auto finish_tail = [&](size_t start) __attribute__((always_inline)) {
            for (size_t x = start; x < n; ++x) {
                T acc = in[x];
                for (size_t j = 1; j < S; ++j) acc = best_scalar(acc, in[x + j]);
                const T res = apply_store_scalar<StoreMode>(acc, orig, x);
                out[x] = res;
                track_scalar<StoreMode>(tracker, acc, res);
            }
        };
        const size_t in_vecs = (n + S - 1) / W;
        if constexpr (W == 2) {
            constexpr int Q = Rem / 2;
            constexpr int R = Rem & 1;
            constexpr int D = Q + R; // 0..2
            constexpr size_t Warmup = 1 + static_cast<size_t>(D);
            if (in_vecs <= Warmup + 1) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / 2, in_vecs - (Warmup + 1));
            V v_prev = L::load(in);
            V r2_b[Warmup], r4_c[D > 0 ? D : 1];
            for (size_t k = 0; k < Warmup; ++k) {
                const V vc = L::load(in + (k + 1) * 2);
                r2_b[k] = best(v_prev, L::template ext<1>(v_prev, vc));
                v_prev = vc;
            }
            if constexpr (D > 0) {
                for (int k = 0; k < D; ++k) r4_c[k] = best(r2_b[k], r2_b[k + 1]);
            }
            V r2_last = r2_b[Warmup - 1];
            size_t j = 0;
            for (; j + 4 <= out_vecs; j += 4) {
                const T* const p = in + (j + Warmup + 1) * 2;
                const V v0 = L::load(p + 0), v1 = L::load(p + 2), v2 = L::load(p + 4), v3 = L::load(p + 6);
                const V r2_0 = best(v_prev, L::template ext<1>(v_prev, v0));
                const V r2_1 = best(v0, L::template ext<1>(v0, v1));
                const V r2_2 = best(v1, L::template ext<1>(v1, v2));
                const V r2_3 = best(v2, L::template ext<1>(v2, v3));
                const V r4_0 = best(r2_last, r2_0);
                const V r4_1 = best(r2_0, r2_1);
                const V r4_2 = best(r2_1, r2_2);
                const V r4_3 = best(r2_2, r2_3);
                v_prev = v3; r2_last = r2_3;
                V h[D + 4];
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((h[I] = r4_c[I]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
                h[D + 0] = r4_0; h[D + 1] = r4_1; h[D + 2] = r4_2; h[D + 3] = r4_3;
                auto eval = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return h[k];
                    else if constexpr (R == 0) return best(h[k], h[k + Q]);
                    else return best(h[k], L::template ext<1>(h[k + Q], h[k + Q + 1]));
                };
                const size_t ox = j * 2;
                const V a0 = apply_store_vec<StoreMode>(eval(std::integral_constant<int, 0>{}), orig, ox + 0);
                const V a1 = apply_store_vec<StoreMode>(eval(std::integral_constant<int, 1>{}), orig, ox + 2);
                const V a2 = apply_store_vec<StoreMode>(eval(std::integral_constant<int, 2>{}), orig, ox + 4);
                const V a3 = apply_store_vec<StoreMode>(eval(std::integral_constant<int, 3>{}), orig, ox + 6);
                L::store(out + ox + 0, a0); L::store(out + ox + 2, a1);
                L::store(out + ox + 4, a2); L::store(out + ox + 6, a3);
                tracker.update4(a0, a1, a2, a3);
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((r4_c[I] = h[I + 4]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
            }
            for (; j < out_vecs; ++j) {
                const V vc = L::load(in + (j + Warmup + 1) * 2);
                const V r2_n = best(v_prev, L::template ext<1>(v_prev, vc));
                const V r4_n = best(r2_last, r2_n);
                v_prev = vc; r2_last = r2_n;
                V ans;
                if constexpr (Rem == 0) ans = r4_n;
                else if constexpr (R == 0) ans = best(r4_c[0], r4_n);
                else ans = best(r4_c[0], L::template ext<1>(r4_c[Q], r4_n));
                const V res = apply_store_vec<StoreMode>(ans, orig, j * 2);
                L::store(out + j * 2, res);
                track_vec<StoreMode>(tracker, ans, res);
                if constexpr (D > 0) {
                    for (int m = 0; m + 1 < D; ++m) r4_c[m] = r4_c[m + 1];
                    r4_c[D - 1] = r4_n;
                }
            }
            finish_tail(out_vecs * 2);
            return tracker.all_nonzero();
        } else {
            // W >= 4: Rem in 0..3 < W!
            constexpr size_t NeedExtra = Rem > 0 ? 3 : 2;
            if (in_vecs <= NeedExtra) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / W, in_vecs - NeedExtra);
            V v_prev = L::load(in);
            V v_cur = L::load(in + W);
            V r2_0 = best(v_prev, L::template ext<1>(v_prev, v_cur));
            V r4_0 = r2_0;
            if constexpr (Rem > 0) {
                v_prev = v_cur; v_cur = L::load(in + 2 * W);
                const V r2_1 = best(v_prev, L::template ext<1>(v_prev, v_cur));
                r4_0 = best(r2_0, L::template ext<2>(r2_0, r2_1));
                r2_0 = r2_1;
            }
            size_t j = 0;
            for (; j + 4 <= out_vecs; j += 4) {
                const T* const p = in + (j + NeedExtra) * W;
                const V v0 = L::load(p + 0), v1 = L::load(p + W), v2 = L::load(p + 2 * W), v3 = L::load(p + 3 * W);
                const V n2_0 = best(v_cur, L::template ext<1>(v_cur, v0));
                const V n2_1 = best(v0, L::template ext<1>(v0, v1));
                const V n2_2 = best(v1, L::template ext<1>(v1, v2));
                const V n2_3 = best(v2, L::template ext<1>(v2, v3));
                const V n4_0 = best(r2_0, L::template ext<2>(r2_0, n2_0));
                const V n4_1 = best(n2_0, L::template ext<2>(n2_0, n2_1));
                const V n4_2 = best(n2_1, L::template ext<2>(n2_1, n2_2));
                const V n4_3 = best(n2_2, L::template ext<2>(n2_2, n2_3));
                v_cur = v3; r2_0 = n2_3;
                V a0, a1, a2, a3;
                if constexpr (Rem == 0) {
                    a0 = n4_0; a1 = n4_1; a2 = n4_2; a3 = n4_3;
                } else {
                    a0 = best(r4_0, L::template ext<Rem>(r4_0, n4_0));
                    a1 = best(n4_0, L::template ext<Rem>(n4_0, n4_1));
                    a2 = best(n4_1, L::template ext<Rem>(n4_1, n4_2));
                    a3 = best(n4_2, L::template ext<Rem>(n4_2, n4_3));
                    r4_0 = n4_3;
                }
                const size_t ox = j * W;
                const V s0 = apply_store_vec<StoreMode>(a0, orig, ox + 0);
                const V s1 = apply_store_vec<StoreMode>(a1, orig, ox + W);
                const V s2 = apply_store_vec<StoreMode>(a2, orig, ox + 2 * W);
                const V s3 = apply_store_vec<StoreMode>(a3, orig, ox + 3 * W);
                L::store(out + ox + 0, s0); L::store(out + ox + W, s1);
                L::store(out + ox + 2 * W, s2); L::store(out + ox + 3 * W, s3);
                tracker.update4(s0, s1, s2, s3);
            }
            for (; j < out_vecs; ++j) {
                const V vn = L::load(in + (j + NeedExtra) * W);
                const V n2 = best(v_cur, L::template ext<1>(v_cur, vn));
                const V n4 = best(r2_0, L::template ext<2>(r2_0, n2));
                v_cur = vn; r2_0 = n2;
                V ans = n4;
                if constexpr (Rem > 0) {
                    ans = best(r4_0, L::template ext<Rem>(r4_0, n4));
                    r4_0 = n4;
                }
                const V res = apply_store_vec<StoreMode>(ans, orig, j * W);
                L::store(out + j * W, res);
                tracker.update(res);
            }
            finish_tail(out_vecs * W);
            return tracker.all_nonzero();
        }
    }

    // Single-pass vectorized horizontal sliding extreme of `size` contiguous samples:
    // out[x] = store_op(extreme_{j=0..size-1}(in[x + j]), orig[x]) for x in [0, n).
    // `in` must have at least `n + size - 1` readable elements.
    // Returns true iff every stored floating-point output is a nonzero number.
    template<int StoreMode = 0, bool Stream = false>
    static bool slide_horizontal(const T* __restrict in, const T* __restrict orig, T* __restrict out,
                                 size_t n, int64_t size) noexcept {
        constexpr size_t W = L::count;
        simd::NonzeroTracker<T> tracker;
        const auto finish_tail = [&](size_t start) __attribute__((always_inline)) {
            for (size_t x = start; x < n; ++x) {
                T acc = in[x];
                for (int64_t j = 1; j < size; ++j) acc = best_scalar(acc, in[x + static_cast<size_t>(j)]);
                const T res = apply_store_scalar<StoreMode>(acc, orig, x);
                out[x] = res;
                track_scalar<StoreMode>(tracker, acc, res);
            }
        };
        if (size <= 1) {
            size_t x = 0;
            for (; x + 4 * W <= n; x += 4 * W) {
                const V s0 = apply_store_vec<StoreMode>(L::load(in + x + 0 * W), orig, x + 0 * W);
                const V s1 = apply_store_vec<StoreMode>(L::load(in + x + 1 * W), orig, x + 1 * W);
                const V s2 = apply_store_vec<StoreMode>(L::load(in + x + 2 * W), orig, x + 2 * W);
                const V s3 = apply_store_vec<StoreMode>(L::load(in + x + 3 * W), orig, x + 3 * W);
                L::store(out + x + 0 * W, s0); L::store(out + x + 1 * W, s1);
                L::store(out + x + 2 * W, s2); L::store(out + x + 3 * W, s3);
                tracker.update4(s0, s1, s2, s3);
            }
            for (; x + W <= n; x += W) {
                const V res = apply_store_vec<StoreMode>(L::load(in + x), orig, x);
                L::store(out + x, res);
                tracker.update(res);
            }
            finish_tail(x);
            return tracker.all_nonzero();
        }
        if (size == 2 || size == 3) {
            const size_t in_vecs = (n + static_cast<size_t>(size) - 1) / W;
            if (in_vecs < 3) { finish_tail(0); return tracker.all_nonzero(); }
            V v0 = L::load(in), v1 = L::load(in + W);
            V r2_0 = best(v0, L::template ext<1>(v0, v1));
            if (size == 2) {
                const size_t out_vecs = std::min(n / W, in_vecs - 1);
                size_t j = 0;
                for (; j + 4 <= out_vecs && j + 4 < in_vecs; j += 4) {
                    const T* const p = in + (j + 1) * W;
                    const V u1 = L::load(p + 0), u2 = L::load(p + W), u3 = L::load(p + 2 * W), u4 = L::load(p + 3 * W);
                    const V s0 = apply_store_vec<StoreMode>(r2_0, orig, j * W);
                    const V s1 = apply_store_vec<StoreMode>(best(u1, L::template ext<1>(u1, u2)), orig, (j + 1) * W);
                    const V s2 = apply_store_vec<StoreMode>(best(u2, L::template ext<1>(u2, u3)), orig, (j + 2) * W);
                    const V s3 = apply_store_vec<StoreMode>(best(u3, L::template ext<1>(u3, u4)), orig, (j + 3) * W);
                    L::store(out + j * W, s0); L::store(out + (j + 1) * W, s1);
                    L::store(out + (j + 2) * W, s2); L::store(out + (j + 3) * W, s3);
                    tracker.update4(s0, s1, s2, s3);
                    v0 = u4;
                    if (j + 4 < out_vecs) {
                        v1 = L::load(in + (j + 5) * W);
                        r2_0 = best(v0, L::template ext<1>(v0, v1));
                    }
                }
                for (; j < out_vecs; ++j) {
                    const V res = apply_store_vec<StoreMode>(r2_0, orig, j * W);
                    L::store(out + j * W, res);
                    tracker.update(res);
                    if (j + 1 < out_vecs) {
                        v0 = v1; v1 = L::load(in + (j + 2) * W);
                        r2_0 = best(v0, L::template ext<1>(v0, v1));
                    }
                }
                finish_tail(out_vecs * W);
                return tracker.all_nonzero();
            } else {
                const size_t out_vecs = std::min(n / W, in_vecs - 2);
                size_t j = 0;
                for (; j + 4 <= out_vecs; j += 4) {
                    const T* const p = in + (j + 2) * W;
                    const V u0 = L::load(p + 0), u1 = L::load(p + W), u2 = L::load(p + 2 * W), u3 = L::load(p + 3 * W);
                    const V r2_1 = best(v1, L::template ext<1>(v1, u0));
                    const V r2_2 = best(u0, L::template ext<1>(u0, u1));
                    const V r2_3 = best(u1, L::template ext<1>(u1, u2));
                    const V r2_4 = best(u2, L::template ext<1>(u2, u3));
                    const V s0 = apply_store_vec<StoreMode>(best(r2_0, L::template ext<1>(r2_0, r2_1)), orig, j * W);
                    const V s1 = apply_store_vec<StoreMode>(best(r2_1, L::template ext<1>(r2_1, r2_2)), orig, (j + 1) * W);
                    const V s2 = apply_store_vec<StoreMode>(best(r2_2, L::template ext<1>(r2_2, r2_3)), orig, (j + 2) * W);
                    const V s3 = apply_store_vec<StoreMode>(best(r2_3, L::template ext<1>(r2_3, r2_4)), orig, (j + 3) * W);
                    L::store(out + j * W, s0); L::store(out + (j + 1) * W, s1);
                    L::store(out + (j + 2) * W, s2); L::store(out + (j + 3) * W, s3);
                    tracker.update4(s0, s1, s2, s3);
                    v1 = u3; r2_0 = r2_4;
                }
                for (; j < out_vecs; ++j) {
                    const V v2 = L::load(in + (j + 2) * W);
                    const V r2_1 = best(v1, L::template ext<1>(v1, v2));
                    const V res = apply_store_vec<StoreMode>(best(r2_0, L::template ext<1>(r2_0, r2_1)), orig, j * W);
                    L::store(out + j * W, res);
                    tracker.update(res);
                    v1 = v2; r2_0 = r2_1;
                }
                finish_tail(out_vecs * W);
                return tracker.all_nonzero();
            }
        }
        if (size >= 4 && size <= 7) {
            bool ok = true;
            dispatch_const<4>(static_cast<size_t>(size - 4), [&](auto RemC) __attribute__((always_inline)) {
                ok = slide_p4<RemC.value, StoreMode>(in, orig, out, n);
            });
            return ok;
        }
        if (size >= 8 && size <= 15) {
            bool ok = true;
            dispatch_const<8>(static_cast<size_t>(size - 8), [&](auto RemC) __attribute__((always_inline)) {
                ok = slide_p8<RemC.value, StoreMode, (Stream && StoreMode >= 0 && !Ordered)>(in, orig, out, n);
            });
            return ok;
        }
        // Wide windows (16 <= size <= 512):
        // For 64-bit types (f64, i64, u64) and 32-bit floats with size >= 32, 4-block-parallel van Herk does O(1) ops!
        if constexpr (sizeof(T) == 8 || std::is_same_v<T, float>) {
            constexpr int64_t vh_min = sizeof(T) == 8 ? 16 : 32;
            if (size >= vh_min && size <= 512) {
                return slide_vanherk_4blk<StoreMode>(in, orig, out, n, static_cast<size_t>(size));
            }
        }
        // For 8-bit and 16-bit wide windows (W = 8 or 16), 4x-unrolled chunked binary doubling in L1D!
        size_t P = 1;
        while (P * 2 <= static_cast<size_t>(size)) P *= 2;
        const size_t rem = static_cast<size_t>(size) - P;
        if (size <= 512 && n >= 2 * W) {
            constexpr size_t kChunkVecs = 128;
            constexpr size_t kMaxBufVecs = kChunkVecs + 512 / W + 16;
            V buf[kMaxBufVecs];
            const size_t q = rem / W, r = rem % W;
            size_t sub_steps = 0;
            for (size_t s = 1; s < P && s < W; s *= 2) ++sub_steps;
            const size_t vec_steps = P > W ? (P / W - 1) : 0;
            const size_t extra_vecs = sub_steps + vec_steps + q + (r > 0 ? 1 : 0);
            size_t done = 0;
            dispatch_const<W>(r, [&](auto R) __attribute__((always_inline)) {
                constexpr int Shift = R.value;
                while (done + W <= n) {
                    const size_t out_vecs = std::min(kChunkVecs, (n - done) / W);
                    const size_t avail_vecs = (n - done + static_cast<size_t>(size) - 1) / W;
                    const size_t safe_out = avail_vecs > extra_vecs ? std::min(out_vecs, avail_vecs - extra_vecs) : 0;
                    if (!safe_out) break;
                    const size_t load_vecs = safe_out + extra_vecs;
                    const T* const src = in + done;
                    V prev = L::load(src);
                    size_t valid = load_vecs - 1;
                    for (size_t j = 0; j < valid; ++j) {
                        const V cur = L::load(src + (j + 1) * W);
                        buf[j] = best(prev, L::template ext<1>(prev, cur));
                        prev = cur;
                    }
                    for (size_t s = 2; s < P; s *= 2) {
                        if (s < W) {
                            dispatch_const<W>(s, [&](auto S) __attribute__((always_inline)) {
                                constexpr int SubShift = S.value;
                                --valid;
                                for (size_t j = 0; j < valid; ++j)
                                    buf[j] = best(buf[j], L::template ext<SubShift>(buf[j], buf[j + 1]));
                            });
                        } else {
                            const size_t d = s / W;
                            valid -= d;
                            size_t j = 0;
                            for (; j + 4 <= valid; j += 4) {
                                buf[j + 0] = best(buf[j + 0], buf[j + 0 + d]);
                                buf[j + 1] = best(buf[j + 1], buf[j + 1 + d]);
                                buf[j + 2] = best(buf[j + 2], buf[j + 2 + d]);
                                buf[j + 3] = best(buf[j + 3], buf[j + 3 + d]);
                            }
                            for (; j < valid; ++j) buf[j] = best(buf[j], buf[j + d]);
                        }
                    }
                    size_t j = 0;
                    for (; j + 2 <= safe_out; j += 2) {
                        V ans0, ans1;
                        if (rem == 0) { ans0 = buf[j]; ans1 = buf[j + 1]; }
                        else if constexpr (Shift == 0) {
                            ans0 = best(buf[j], buf[j + q]);
                            ans1 = best(buf[j + 1], buf[j + 1 + q]);
                        } else {
                            ans0 = best(buf[j], L::template ext<Shift>(buf[j + q], buf[j + q + 1]));
                            ans1 = best(buf[j + 1], L::template ext<Shift>(buf[j + 1 + q], buf[j + 1 + q + 1]));
                        }
                        const V res0 = apply_store_vec<StoreMode>(ans0, orig, done + j * W);
                        const V res1 = apply_store_vec<StoreMode>(ans1, orig, done + (j + 1) * W);
                        simd::store_pair<T, Stream>(out + done + j * W, res0, res1);
                        tracker.update2(res0, res1);
                    }
                    for (; j < safe_out; ++j) {
                        V ans;
                        if (rem == 0) ans = buf[j];
                        else if constexpr (Shift == 0) ans = best(buf[j], buf[j + q]);
                        else ans = best(buf[j], L::template ext<Shift>(buf[j + q], buf[j + q + 1]));
                        const V res = apply_store_vec<StoreMode>(ans, orig, done + j * W);
                        L::store(out + done + j * W, res);
                        tracker.update(res);
                    }
                    done += safe_out * W;
                }
            });
            finish_tail(done);
            return tracker.all_nonzero();
        }
        finish_tail(0);
        return tracker.all_nonzero();
    }
};

// Joint Min + Max row kernels: read each input row ONCE and compute both extrema together.
template<class T, bool Ordered = false> struct DualKernels {
    using KMin = Kernels<T, false, Ordered>;
    using KMax = Kernels<T, true, Ordered>;
    using L = simd::Lanes<T>;
    using V = typename L::V;

    static void reduce2(const T* a, const T* b_lo, const T* b_hi, T* out_lo, T* out_hi, size_t n) noexcept {
        if (n < L::count) {
            for (size_t i = 0; i < n; ++i) {
                out_lo[i] = KMin::best_scalar(a[i], b_lo[i]);
                out_hi[i] = KMax::best_scalar(a[i], b_hi[i]);
            }
            return;
        }
        KMin::sweep(n, [&](size_t x) __attribute__((always_inline)) {
            const V va = L::load(a + x);
            L::store(out_lo + x, KMin::best(va, L::load(b_lo + x)));
            L::store(out_hi + x, KMax::best(va, L::load(b_hi + x)));
        });
    }

    static void advance(const T* carry_lo, const T* carry_hi, const T* row,
                        const T* suf_lo, const T* suf_hi,
                        T* next_lo, T* next_hi, T* out_lo, T* out_hi, size_t n) noexcept {
        if (n < L::count) {
            for (size_t i = 0; i < n; ++i) {
                const T r = row[i];
                const T nlo = KMin::best_scalar(carry_lo[i], r);
                const T nhi = KMax::best_scalar(carry_hi[i], r);
                next_lo[i] = nlo;
                next_hi[i] = nhi;
                out_lo[i] = Ordered ? KMin::best_scalar(suf_lo[i], nlo) : KMin::best_scalar(nlo, suf_lo[i]);
                out_hi[i] = Ordered ? KMax::best_scalar(suf_hi[i], nhi) : KMax::best_scalar(nhi, suf_hi[i]);
            }
            return;
        }
        KMin::sweep(n, [&](size_t x) __attribute__((always_inline)) {
            const V r = L::load(row + x);
            const V nlo = KMin::best(L::load(carry_lo + x), r);
            const V nhi = KMax::best(L::load(carry_hi + x), r);
            L::store(next_lo + x, nlo);
            L::store(next_hi + x, nhi);
            const V slo = L::load(suf_lo + x), shi = L::load(suf_hi + x);
            L::store(out_lo + x, Ordered ? KMin::best(slo, nlo) : KMin::best(nlo, slo));
            L::store(out_hi + x, Ordered ? KMax::best(shi, nhi) : KMax::best(nhi, shi));
        });
    }

    // Small-window direct vertical reduction (size 2..8): reads each row once!
    static void reduce_many(const T* const* rows, size_t count, T* out_lo, T* out_hi, size_t n) noexcept {
        if (n < L::count) {
            for (size_t i = 0; i < n; ++i) {
                T lo = rows[0][i], hi = rows[0][i];
                for (size_t k = 1; k < count; ++k) {
                    const T v = rows[k][i];
                    lo = KMin::best_scalar(lo, v);
                    hi = KMax::best_scalar(hi, v);
                }
                out_lo[i] = lo;
                out_hi[i] = hi;
            }
            return;
        }
        KMin::sweep(n, [&](size_t x) __attribute__((always_inline)) {
            V lo = L::load(rows[0] + x), hi = lo;
            for (size_t k = 1; k < count; ++k) {
                const V v = L::load(rows[k] + x);
                lo = KMin::best(lo, v);
                hi = KMax::best(hi, v);
            }
            L::store(out_lo + x, lo);
            L::store(out_hi + x, hi);
        });
    }

    // Combines hi & lo (and orig for laplace) into out, returning all_nonzero.
    // Mode: 0 = gradient (hi - lo), 1 = laplace (((hi + lo) - orig) - orig).
    template<int Mode>
    static SM_SIMD_INLINE V combine_vec(V hi, V lo, const T* orig, size_t x) noexcept {
        if constexpr (Mode == 0) return L::sub(hi, lo);
        else {
            const V o = L::load(orig + x);
            return L::sub(L::sub(L::add(hi, lo), o), o);
        }
    }
    template<int Mode>
    static SM_SIMD_INLINE T combine_scalar(T hi, T lo, const T* orig, size_t x) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            return Mode == 0 ? hi - lo : ((hi + lo) - orig[x]) - orig[x];
        } else {
            using U = std::make_unsigned_t<T>;
            const U uh = static_cast<U>(hi), ul = static_cast<U>(lo), uo = static_cast<U>(orig[x]);
            return static_cast<T>(Mode == 0 ? uh - ul : ((uh + ul) - uo) - uo);
        }
    }

    // Zero-spill 2x-unrolled SSA-register dual horizontal slide for P == 8 (sizes 8..15).
    template<int Rem, int Mode, bool Stream = false>
    static bool dual_slide_p8(const T* __restrict in_lo, const T* __restrict in_hi,
                              const T* __restrict orig, T* __restrict out, size_t n) noexcept {
        constexpr size_t W = L::count;
        constexpr size_t S = 8 + static_cast<size_t>(Rem);
        simd::NonzeroTracker<T> tracker;
        const auto finish_tail = [&](size_t start) __attribute__((always_inline)) {
            for (size_t x = start; x < n; ++x) {
                T lo = in_lo[x], hi = in_hi[x];
                for (size_t j = 1; j < S; ++j) {
                    lo = KMin::best_scalar(lo, in_lo[x + j]);
                    hi = KMax::best_scalar(hi, in_hi[x + j]);
                }
                const T res = combine_scalar<Mode>(hi, lo, orig, x);
                out[x] = res;
                tracker.update_scalar(hi);
                tracker.update_scalar(lo);
                tracker.update_scalar_notnan(res);
            }
        };
        const size_t in_vecs = (n + S - 1) / W;
        if constexpr (W == 2) {
            constexpr int Q = Rem / 2;
            constexpr int R = Rem & 1;
            constexpr int D = Q + R;
            constexpr size_t Warmup = 3 + static_cast<size_t>(D);
            if (in_vecs <= Warmup + 1) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / 2, in_vecs - (Warmup + 1));
            V plo = L::load(in_lo), phi = L::load(in_hi);
            V r2l[Warmup], r2h[Warmup], r4l[Warmup - 1], r4h[Warmup - 1], r8l_c[D > 0 ? D : 1], r8h_c[D > 0 ? D : 1];
            for (size_t k = 0; k < Warmup; ++k) {
                const V clo = L::load(in_lo + (k + 1) * 2), chi = L::load(in_hi + (k + 1) * 2);
                r2l[k] = KMin::best(plo, L::template ext<1>(plo, clo));
                r2h[k] = KMax::best(phi, L::template ext<1>(phi, chi));
                plo = clo; phi = chi;
            }
            for (size_t k = 0; k + 1 < Warmup; ++k) {
                r4l[k] = KMin::best(r2l[k], r2l[k + 1]);
                r4h[k] = KMax::best(r2h[k], r2h[k + 1]);
            }
            if constexpr (D > 0) {
                for (int k = 0; k < D; ++k) {
                    r8l_c[k] = KMin::best(r4l[k], r4l[k + 2]);
                    r8h_c[k] = KMax::best(r4h[k], r4h[k + 2]);
                }
            }
            V r2l_last = r2l[Warmup - 1], r2h_last = r2h[Warmup - 1];
            V r4l_m2 = r4l[Warmup - 3], r4l_m1 = r4l[Warmup - 2];
            V r4h_m2 = r4h[Warmup - 3], r4h_m1 = r4h[Warmup - 2];
            size_t j = 0;
            for (; j + 2 <= out_vecs; j += 2) {
                const size_t off = (j + Warmup + 1) * 2;
                const V vl0 = L::load(in_lo + off), vl1 = L::load(in_lo + off + 2);
                const V vh0 = L::load(in_hi + off), vh1 = L::load(in_hi + off + 2);
                const V n2l0 = KMin::best(plo, L::template ext<1>(plo, vl0));
                const V n2l1 = KMin::best(vl0, L::template ext<1>(vl0, vl1));
                const V n2h0 = KMax::best(phi, L::template ext<1>(phi, vh0));
                const V n2h1 = KMax::best(vh0, L::template ext<1>(vh0, vh1));
                const V n4l0 = KMin::best(r2l_last, n2l0), n4l1 = KMin::best(n2l0, n2l1);
                const V n4h0 = KMax::best(r2h_last, n2h0), n4h1 = KMax::best(n2h0, n2h1);
                const V n8l0 = KMin::best(r4l_m2, n4l0), n8l1 = KMin::best(r4l_m1, n4l1);
                const V n8h0 = KMax::best(r4h_m2, n4h0), n8h1 = KMax::best(r4h_m1, n4h1);
                plo = vl1; phi = vh1; r2l_last = n2l1; r2h_last = n2h1;
                r4l_m2 = n4l0; r4l_m1 = n4l1; r4h_m2 = n4h0; r4h_m1 = n4h1;
                V hl[D + 2], hh[D + 2];
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((hl[I] = r8l_c[I], hh[I] = r8h_c[I]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
                hl[D] = n8l0; hl[D + 1] = n8l1;
                hh[D] = n8h0; hh[D + 1] = n8h1;
                auto eval_l = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return hl[k];
                    else if constexpr (R == 0) return KMin::best(hl[k], hl[k + Q]);
                    else return KMin::best(hl[k], L::template ext<1>(hl[k + Q], hl[k + Q + 1]));
                };
                auto eval_h = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return hh[k];
                    else if constexpr (R == 0) return KMax::best(hh[k], hh[k + Q]);
                    else return KMax::best(hh[k], L::template ext<1>(hh[k + Q], hh[k + Q + 1]));
                };
                const size_t ox = j * 2;
                const V h0 = eval_h(std::integral_constant<int, 0>{}), l0 = eval_l(std::integral_constant<int, 0>{});
                const V h1 = eval_h(std::integral_constant<int, 1>{}), l1 = eval_l(std::integral_constant<int, 1>{});
                const V a0 = combine_vec<Mode>(h0, l0, orig, ox);
                const V a1 = combine_vec<Mode>(h1, l1, orig, ox + 2);
                simd::store_pair<T, Stream>(out + ox, a0, a1);
                tracker.update4(h0, l0, h1, l1);
                tracker.update_notnan2(a0, a1);
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((r8l_c[I] = hl[I + 2], r8h_c[I] = hh[I + 2]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
            }
            for (; j < out_vecs; ++j) {
                const size_t off = (j + Warmup + 1) * 2;
                const V clo = L::load(in_lo + off), chi = L::load(in_hi + off);
                const V n2l = KMin::best(plo, L::template ext<1>(plo, clo));
                const V n2h = KMax::best(phi, L::template ext<1>(phi, chi));
                const V n4l = KMin::best(r2l_last, n2l), n4h = KMax::best(r2h_last, n2h);
                const V n8l = KMin::best(r4l_m2, n4l), n8h = KMax::best(r4h_m2, n4h);
                plo = clo; phi = chi; r2l_last = n2l; r2h_last = n2h;
                r4l_m2 = r4l_m1; r4l_m1 = n4l; r4h_m2 = r4h_m1; r4h_m1 = n4h;
                V alo, ahi;
                if constexpr (Rem == 0) { alo = n8l; ahi = n8h; }
                else if constexpr (R == 0) { alo = KMin::best(r8l_c[0], n8l); ahi = KMax::best(r8h_c[0], n8h); }
                else {
                    alo = KMin::best(r8l_c[0], L::template ext<1>(r8l_c[Q], n8l));
                    ahi = KMax::best(r8h_c[0], L::template ext<1>(r8h_c[Q], n8h));
                }
                const V res = combine_vec<Mode>(ahi, alo, orig, j * 2);
                L::store(out + j * 2, res);
                tracker.update2(ahi, alo);
                tracker.update_notnan(res);
                if constexpr (D > 0) {
                    for (int m = 0; m + 1 < D; ++m) { r8l_c[m] = r8l_c[m + 1]; r8h_c[m] = r8h_c[m + 1]; }
                    r8l_c[D - 1] = n8l; r8h_c[D - 1] = n8h;
                }
            }
            finish_tail(out_vecs * 2);
            return tracker.all_nonzero();
        } else if constexpr (W == 4) {
            constexpr int Q = Rem / 4;
            constexpr int R = Rem & 3;
            constexpr int D = Q + (R > 0 ? 1 : 0);
            constexpr size_t Warmup = 2 + static_cast<size_t>(D);
            if (in_vecs <= Warmup + 1) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / 4, in_vecs - (Warmup + 1));
            V plo = L::load(in_lo), phi = L::load(in_hi);
            V r2l[Warmup], r2h[Warmup], r4l[Warmup - 1], r4h[Warmup - 1], r8l_c[D > 0 ? D : 1], r8h_c[D > 0 ? D : 1];
            for (size_t k = 0; k < Warmup; ++k) {
                const V clo = L::load(in_lo + (k + 1) * 4), chi = L::load(in_hi + (k + 1) * 4);
                r2l[k] = KMin::best(plo, L::template ext<1>(plo, clo));
                r2h[k] = KMax::best(phi, L::template ext<1>(phi, chi));
                plo = clo; phi = chi;
            }
            for (size_t k = 0; k + 1 < Warmup; ++k) {
                r4l[k] = KMin::best(r2l[k], L::template ext<2>(r2l[k], r2l[k + 1]));
                r4h[k] = KMax::best(r2h[k], L::template ext<2>(r2h[k], r2h[k + 1]));
            }
            if constexpr (D > 0) {
                for (int k = 0; k < D; ++k) {
                    r8l_c[k] = KMin::best(r4l[k], r4l[k + 1]);
                    r8h_c[k] = KMax::best(r4h[k], r4h[k + 1]);
                }
            }
            V r2l_last = r2l[Warmup - 1], r2h_last = r2h[Warmup - 1];
            V r4l_last = r4l[Warmup - 2], r4h_last = r4h[Warmup - 2];
            size_t j = 0;
            for (; j + 2 <= out_vecs; j += 2) {
                const size_t off = (j + Warmup + 1) * 4;
                const V vl0 = L::load(in_lo + off), vl1 = L::load(in_lo + off + 4);
                const V vh0 = L::load(in_hi + off), vh1 = L::load(in_hi + off + 4);
                const V n2l0 = KMin::best(plo, L::template ext<1>(plo, vl0));
                const V n2l1 = KMin::best(vl0, L::template ext<1>(vl0, vl1));
                const V n2h0 = KMax::best(phi, L::template ext<1>(phi, vh0));
                const V n2h1 = KMax::best(vh0, L::template ext<1>(vh0, vh1));
                const V n4l0 = KMin::best(r2l_last, L::template ext<2>(r2l_last, n2l0));
                const V n4l1 = KMin::best(n2l0, L::template ext<2>(n2l0, n2l1));
                const V n4h0 = KMax::best(r2h_last, L::template ext<2>(r2h_last, n2h0));
                const V n4h1 = KMax::best(n2h0, L::template ext<2>(n2h0, n2h1));
                const V n8l0 = KMin::best(r4l_last, n4l0), n8l1 = KMin::best(n4l0, n4l1);
                const V n8h0 = KMax::best(r4h_last, n4h0), n8h1 = KMax::best(n4h0, n4h1);
                plo = vl1; phi = vh1; r2l_last = n2l1; r2h_last = n2h1; r4l_last = n4l1; r4h_last = n4h1;
                V hl[D + 2], hh[D + 2];
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((hl[I] = r8l_c[I], hh[I] = r8h_c[I]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
                hl[D] = n8l0; hl[D + 1] = n8l1;
                hh[D] = n8h0; hh[D + 1] = n8h1;
                auto eval_l = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return hl[k];
                    else if constexpr (R == 0) return KMin::best(hl[k], hl[k + Q]);
                    else return KMin::best(hl[k], L::template ext<R>(hl[k + Q], hl[k + Q + 1]));
                };
                auto eval_h = [&](auto K) __attribute__((always_inline)) -> V {
                    constexpr int k = K.value;
                    if constexpr (Rem == 0) return hh[k];
                    else if constexpr (R == 0) return KMax::best(hh[k], hh[k + Q]);
                    else return KMax::best(hh[k], L::template ext<R>(hh[k + Q], hh[k + Q + 1]));
                };
                const size_t ox = j * 4;
                const V h0 = eval_h(std::integral_constant<int, 0>{}), l0 = eval_l(std::integral_constant<int, 0>{});
                const V h1 = eval_h(std::integral_constant<int, 1>{}), l1 = eval_l(std::integral_constant<int, 1>{});
                const V a0 = combine_vec<Mode>(h0, l0, orig, ox);
                const V a1 = combine_vec<Mode>(h1, l1, orig, ox + 4);
                simd::store_pair<T, Stream>(out + ox, a0, a1);
                tracker.update4(h0, l0, h1, l1);
                tracker.update_notnan2(a0, a1);
                if constexpr (D > 0) {
                    [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                        ((r8l_c[I] = hl[I + 2], r8h_c[I] = hh[I + 2]), ...);
                    }(std::make_integer_sequence<int, D>{});
                }
            }
            for (; j < out_vecs; ++j) {
                const size_t off = (j + Warmup + 1) * 4;
                const V clo = L::load(in_lo + off), chi = L::load(in_hi + off);
                const V n2l = KMin::best(plo, L::template ext<1>(plo, clo));
                const V n2h = KMax::best(phi, L::template ext<1>(phi, chi));
                const V n4l = KMin::best(r2l_last, L::template ext<2>(r2l_last, n2l));
                const V n4h = KMax::best(r2h_last, L::template ext<2>(r2h_last, n2h));
                const V n8l = KMin::best(r4l_last, n4l), n8h = KMax::best(r4h_last, n4h);
                plo = clo; phi = chi; r2l_last = n2l; r2h_last = n2h; r4l_last = n4l; r4h_last = n4h;
                V alo, ahi;
                if constexpr (Rem == 0) { alo = n8l; ahi = n8h; }
                else if constexpr (R == 0) { alo = KMin::best(r8l_c[0], n8l); ahi = KMax::best(r8h_c[0], n8h); }
                else {
                    alo = KMin::best(r8l_c[0], L::template ext<R>(r8l_c[Q], n8l));
                    ahi = KMax::best(r8h_c[0], L::template ext<R>(r8h_c[Q], n8h));
                }
                const V res = combine_vec<Mode>(ahi, alo, orig, j * 4);
                L::store(out + j * 4, res);
                tracker.update2(ahi, alo);
                tracker.update_notnan(res);
                if constexpr (D > 0) {
                    for (int m = 0; m + 1 < D; ++m) { r8l_c[m] = r8l_c[m + 1]; r8h_c[m] = r8h_c[m + 1]; }
                    r8l_c[D - 1] = n8l; r8h_c[D - 1] = n8h;
                }
            }
            finish_tail(out_vecs * 4);
            return tracker.all_nonzero();
        } else {
            // W == 8 or 16
            constexpr size_t NeedExtra = Rem > 0 ? 4 : 3;
            if (in_vecs <= NeedExtra) { finish_tail(0); return tracker.all_nonzero(); }
            const size_t out_vecs = std::min(n / W, in_vecs - NeedExtra);
            V plo = L::load(in_lo), phi = L::load(in_hi);
            V clo = L::load(in_lo + W), chi = L::load(in_hi + W);
            V r2l_0 = KMin::best(plo, L::template ext<1>(plo, clo));
            V r2h_0 = KMax::best(phi, L::template ext<1>(phi, chi));
            plo = clo; phi = chi; clo = L::load(in_lo + 2 * W); chi = L::load(in_hi + 2 * W);
            V r2l_1 = KMin::best(plo, L::template ext<1>(plo, clo));
            V r2h_1 = KMax::best(phi, L::template ext<1>(phi, chi));
            V r4l_0 = KMin::best(r2l_0, L::template ext<2>(r2l_0, r2l_1));
            V r4h_0 = KMax::best(r2h_0, L::template ext<2>(r2h_0, r2h_1));
            V r8l_0 = r4l_0, r8h_0 = r4h_0;
            if constexpr (Rem > 0) {
                plo = clo; phi = chi; clo = L::load(in_lo + 3 * W); chi = L::load(in_hi + 3 * W);
                const V r2l_2 = KMin::best(plo, L::template ext<1>(plo, clo));
                const V r2h_2 = KMax::best(phi, L::template ext<1>(phi, chi));
                const V r4l_1 = KMin::best(r2l_1, L::template ext<2>(r2l_1, r2l_2));
                const V r4h_1 = KMax::best(r2h_1, L::template ext<2>(r2h_1, r2h_2));
                r8l_0 = KMin::best(r4l_0, L::template ext<4>(r4l_0, r4l_1));
                r8h_0 = KMax::best(r4h_0, L::template ext<4>(r4h_0, r4h_1));
                r2l_1 = r2l_2; r2h_1 = r2h_2; r4l_0 = r4l_1; r4h_0 = r4h_1;
            }
            for (size_t j = 0; j < out_vecs; ++j) {
                const size_t off = (j + NeedExtra) * W;
                const V nlo = L::load(in_lo + off), nhi = L::load(in_hi + off);
                const V n2l = KMin::best(clo, L::template ext<1>(clo, nlo));
                const V n2h = KMax::best(chi, L::template ext<1>(chi, nhi));
                const V n4l = KMin::best(r2l_1, L::template ext<2>(r2l_1, n2l));
                const V n4h = KMax::best(r2h_1, L::template ext<2>(r2h_1, n2h));
                const V n8l = KMin::best(r4l_0, L::template ext<4>(r4l_0, n4l));
                const V n8h = KMax::best(r4h_0, L::template ext<4>(r4h_0, n4h));
                clo = nlo; chi = nhi; r2l_1 = n2l; r2h_1 = n2h; r4l_0 = n4l; r4h_0 = n4h;
                V alo = n8l, ahi = n8h;
                if constexpr (Rem > 0) {
                    alo = KMin::best(r8l_0, L::template ext<Rem>(r8l_0, n8l));
                    ahi = KMax::best(r8h_0, L::template ext<Rem>(r8h_0, n8h));
                    r8l_0 = n8l; r8h_0 = n8h;
                }
                L::store(out + j * W, combine_vec<Mode>(ahi, alo, orig, j * W));
            }
            finish_tail(out_vecs * W);
            return true;
        }
    }

    // Dual horizontal slide + fused gradient/laplace combine + nonzero check in one pass!
    template<int Mode, bool Stream = false>
    static bool slide_horizontal_combine(const T* __restrict in_lo, const T* __restrict in_hi,
                                         const T* __restrict orig, T* __restrict out,
                                         size_t n, int64_t size) noexcept {
        constexpr size_t W = L::count;
        simd::NonzeroTracker<T> tracker;
        const auto finish_tail = [&](size_t start) __attribute__((always_inline)) {
            for (size_t x = start; x < n; ++x) {
                T lo = in_lo[x], hi = in_hi[x];
                for (int64_t j = 1; j < size; ++j) {
                    lo = KMin::best_scalar(lo, in_lo[x + static_cast<size_t>(j)]);
                    hi = KMax::best_scalar(hi, in_hi[x + static_cast<size_t>(j)]);
                }
                const T res = combine_scalar<Mode>(hi, lo, orig, x);
                out[x] = res;
                tracker.update_scalar(hi);
                tracker.update_scalar(lo);
                tracker.update_scalar_notnan(res);
            }
        };
        if (size <= 1) {
            size_t x = 0;
            for (; x + 4 * W <= n; x += 4 * W) {
                const V a0 = combine_vec<Mode>(L::load(in_hi + x + 0 * W), L::load(in_lo + x + 0 * W), orig, x + 0 * W);
                const V a1 = combine_vec<Mode>(L::load(in_hi + x + 1 * W), L::load(in_lo + x + 1 * W), orig, x + 1 * W);
                const V a2 = combine_vec<Mode>(L::load(in_hi + x + 2 * W), L::load(in_lo + x + 2 * W), orig, x + 2 * W);
                const V a3 = combine_vec<Mode>(L::load(in_hi + x + 3 * W), L::load(in_lo + x + 3 * W), orig, x + 3 * W);
                L::store(out + x + 0 * W, a0); L::store(out + x + 1 * W, a1);
                L::store(out + x + 2 * W, a2); L::store(out + x + 3 * W, a3);
                tracker.update4(a0, a1, a2, a3);
            }
            for (; x + W <= n; x += W) {
                const V res = combine_vec<Mode>(L::load(in_hi + x), L::load(in_lo + x), orig, x);
                L::store(out + x, res);
                tracker.update(res);
            }
            finish_tail(x);
            return tracker.all_nonzero();
        }
        if (size >= 8 && size <= 15) {
            bool ok = true;
            KMin::template dispatch_const<8>(static_cast<size_t>(size - 8), [&](auto RemC) __attribute__((always_inline)) {
                ok = dual_slide_p8<RemC.value, Mode, Stream>(in_lo, in_hi, orig, out, n);
            });
            return ok;
        }
        size_t P = 1;
        while (P * 2 <= static_cast<size_t>(size)) P *= 2;
        const size_t rem = static_cast<size_t>(size) - P;
        const size_t q = rem / W, r = rem % W;

        // Chunked L1-hot dual binary doubling (for 2..7 and 16..512).
        if (size <= 512 && n >= 2 * W) {
            constexpr size_t kChunkVecs = 64;
            constexpr size_t kMaxBufVecs = kChunkVecs + 512 / W + 16;
            V blo[kMaxBufVecs], bhi[kMaxBufVecs];
            size_t sub_steps = 0;
            for (size_t s = 1; s < P && s < W; s *= 2) ++sub_steps;
            const size_t vec_steps = P > W ? (P / W - 1) : 0;
            const size_t extra_vecs = sub_steps + vec_steps + q + (r > 0 ? 1 : 0);
            size_t done = 0;
            KMin::template dispatch_const<W>(r, [&](auto R) __attribute__((always_inline)) {
                constexpr int Shift = R.value;
                while (done + W <= n) {
                    const size_t out_vecs = std::min(kChunkVecs, (n - done) / W);
                    const size_t avail_vecs = (n - done + static_cast<size_t>(size) - 1) / W;
                    const size_t safe_out = avail_vecs > extra_vecs ? std::min(out_vecs, avail_vecs - extra_vecs) : 0;
                    if (!safe_out) break;
                    const size_t load_vecs = safe_out + extra_vecs;
                    const T* const slo = in_lo + done;
                    const T* const shi = in_hi + done;
                    V plo = L::load(slo), phi = L::load(shi);
                    size_t valid = load_vecs - 1;
                    for (size_t j = 0; j < valid; ++j) {
                        const V clo = L::load(slo + (j + 1) * W), chi = L::load(shi + (j + 1) * W);
                        blo[j] = KMin::best(plo, L::template ext<1>(plo, clo));
                        bhi[j] = KMax::best(phi, L::template ext<1>(phi, chi));
                        plo = clo;
                        phi = chi;
                    }
                    for (size_t s = 2; s < P; s *= 2) {
                        if (s < W) {
                            KMin::template dispatch_const<W>(s, [&](auto S) __attribute__((always_inline)) {
                                constexpr int SubShift = S.value;
                                --valid;
                                for (size_t j = 0; j < valid; ++j) {
                                    blo[j] = KMin::best(blo[j], L::template ext<SubShift>(blo[j], blo[j + 1]));
                                    bhi[j] = KMax::best(bhi[j], L::template ext<SubShift>(bhi[j], bhi[j + 1]));
                                }
                            });
                        } else {
                            const size_t d = s / W;
                            valid -= d;
                            for (size_t j = 0; j < valid; ++j) {
                                blo[j] = KMin::best(blo[j], blo[j + d]);
                                bhi[j] = KMax::best(bhi[j], bhi[j + d]);
                            }
                        }
                    }
                    for (size_t j = 0; j < safe_out; ++j) {
                        V alo, ahi;
                        if (rem == 0) {
                            alo = blo[j];
                            ahi = bhi[j];
                        } else if constexpr (Shift == 0) {
                            alo = KMin::best(blo[j], blo[j + q]);
                            ahi = KMax::best(bhi[j], bhi[j + q]);
                        } else {
                            alo = KMin::best(blo[j], L::template ext<Shift>(blo[j + q], blo[j + q + 1]));
                            ahi = KMax::best(bhi[j], L::template ext<Shift>(bhi[j + q], bhi[j + q + 1]));
                        }
                        const V res = combine_vec<Mode>(ahi, alo, orig, done + j * W);
                        L::store(out + done + j * W, res);
                        tracker.update(res);
                    }
                    done += safe_out * W;
                }
            });
            finish_tail(done);
            return tracker.all_nonzero();
        }
        finish_tail(0);
        return tracker.all_nonzero();
    }
};

} // namespace sm::detail::ndimage::extreme
