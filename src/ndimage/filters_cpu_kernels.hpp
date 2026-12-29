#pragma once
// NEON micro-kernels of the CPU linear filters (arm64).
//
// Each kernel computes a block of 8 to 32 outputs over every tap before it
// stores anything, so the sums never leave the registers. Per output the
// operations, their order and their operand order are those of correlate_row
// in filters_cpu.cpp, which are SciPy's.
#include "core/cpu_neon.hpp"
#include "filters.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
namespace sm::detail::ndimage::kernels {
using namespace sm::detail::cpu;

// Direct integer sinks for 16-bit integer strict filters (avoiding values_ and settle_row round-trips).
struct DoublesViaU16 {
    using Type = double;
    static SM_INLINE Vec settle1(Vec a) noexcept {
        return vcvtq_f64_u64(vandq_u64(vreinterpretq_u64_s64(vcvtq_s64_f64(a)), vdupq_n_u64(0xffffULL)));
    }
    static SM_INLINE void put(double* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        Doubles::put(p, settle1(a), settle1(b), settle1(c), settle1(d));
    }
};
struct DoublesViaI16 {
    using Type = double;
    static SM_INLINE Vec settle1(Vec a) noexcept {
        return vcvtq_f64_s64(vshrq_n_s64(vshlq_n_s64(vcvtq_s64_f64(a), 48), 48));
    }
    static SM_INLINE void put(double* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        Doubles::put(p, settle1(a), settle1(b), settle1(c), settle1(d));
    }
};
struct U16Direct {
    using Type = uint16_t;
    static SM_INLINE void put(uint16_t* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        const int32x4_t lo = vqmovn_high_s64(vqmovn_s64(vcvtq_s64_f64(a)), vcvtq_s64_f64(b));
        const int32x4_t hi = vqmovn_high_s64(vqmovn_s64(vcvtq_s64_f64(c)), vcvtq_s64_f64(d));
        vst1q_u16(p, vreinterpretq_u16_s16(vuzp1q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi))));
    }
};
struct I16Direct {
    using Type = int16_t;
    static SM_INLINE void put(int16_t* p, Vec a, Vec b, Vec c, Vec d) noexcept {
        const int32x4_t lo = vqmovn_high_s64(vqmovn_s64(vcvtq_s64_f64(a)), vcvtq_s64_f64(b));
        const int32x4_t hi = vqmovn_high_s64(vqmovn_s64(vcvtq_s64_f64(c)), vcvtq_s64_f64(d));
        vst1q_s16(p, vuzp1q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi)));
    }
};

// Bounded float64 -> int16/uint16 sinks: allows unfused=0 (100% FMA) with bit-identical truncation!
SM_INLINE uint32x4_t trunc_bounded_i64(Vec a, Vec b, Vec span, int64x2_t& la, int64x2_t& lb) noexcept {
    la = vcvtq_s64_f64(a);
    lb = vcvtq_s64_f64(b);
    const int64x2_t ha = vcvtq_s64_f64(add(a, span));
    const int64x2_t hb = vcvtq_s64_f64(add(b, span));
    const Vec lim = vdupq_n_f64(0x1p+30);
    const uint64x2_t diff = vorrq_u64(veorq_u64(vreinterpretq_u64_s64(la), vreinterpretq_u64_s64(ha)),
                                      veorq_u64(vreinterpretq_u64_s64(lb), vreinterpretq_u64_s64(hb)));
    const uint64x2_t ok = vandq_u64(vcltq_f64(vabsq_f64(a), lim), vcltq_f64(vabsq_f64(b), lim));
    return vorrq_u32(vreinterpretq_u32_u64(diff), vmvnq_u32(vreinterpretq_u32_u64(ok)));
}
template<class Sink>
struct Bounded16Direct {
    using Exact = Sink;
    using Type = typename Sink::Type;
    static SM_INLINE uint32x4_t put(Type* p, Vec a, Vec b, Vec c, Vec d, Vec span) noexcept {
        int64x2_t la, lb, lc, ld;
        const uint32x4_t doubt = vorrq_u32(trunc_bounded_i64(a, b, span, la, lb), trunc_bounded_i64(c, d, span, lc, ld));
        const int32x4_t lo = vqmovn_high_s64(vqmovn_s64(la), lb);
        const int32x4_t hi = vqmovn_high_s64(vqmovn_s64(lc), ld);
        const int16x8_t v = vuzp1q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
        if constexpr (std::is_unsigned_v<Type>) vst1q_u16(p, vreinterpretq_u16_s16(v));
        else vst1q_s16(p, v);
        return doubt;
    }
};
template<class Sink, bool Signed>
struct BoundedDoublesVia16 {
    using Exact = Sink;
    using Type = double;
    static SM_INLINE uint32x4_t put(double* p, Vec a, Vec b, Vec c, Vec d, Vec span) noexcept {
        int64x2_t la, lb, lc, ld;
        const uint32x4_t doubt = vorrq_u32(trunc_bounded_i64(a, b, span, la, lb), trunc_bounded_i64(c, d, span, lc, ld));
        const auto to_d = [](int64x2_t v) SM_INLINE_LAMBDA -> Vec {
            if constexpr (Signed) return vcvtq_f64_s64(vshrq_n_s64(vshlq_n_s64(v, 48), 48));
            else return vcvtq_f64_u64(vandq_u64(vreinterpretq_u64_s64(v), vdupq_n_u64(0xffffULL)));
        };
        Doubles::put(p, to_d(la), to_d(lb), to_d(lc), to_d(ld));
        return doubt;
    }
};

// A correlation as the kernels take it. The first `unfused` pairs (a multiple
// of eight) multiply and add in two roundings, the others fuse (see correlate_row).
struct Taps {
    const double* weights = nullptr;
    size_t size = 0, half = 0, unfused = 0;
    size_t spacing = 1;  // of a line's values, for line(): the number of lines that are interleaved
    Symmetry symmetry = Symmetry::none;
    double slack = 0;
};
SM_INLINE bool any(uint32x4_t doubt) noexcept { return vmaxvq_u32(doubt) != 0; }

template<Symmetry S>
SM_INLINE Vec pair(Vec low, Vec high) noexcept {
    return S == Symmetry::odd ? sub(low, high) : add(low, high);
}
template<bool Fused, int Lane>
SM_INLINE Vec step(Vec sum, Vec value, Vec weights) noexcept {
    return Fused ? fma<Lane>(sum, value, weights) : add(sum, mul<Lane>(value, weights));
}

struct Fresh {
    const double* source[2] = {nullptr, nullptr};
    double* slot[2] = {nullptr, nullptr};
    SM_INLINE void copy(size_t c) const noexcept {
        for (size_t row = 0; row < 2; ++row) {
            const auto v = stream_load<Vec>(source[row] + c), w = stream_load<Vec>(source[row] + c + 4);
            Doubles::put(slot[row] + c, v.a, v.b, w.a, w.b);
        }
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
    auto* upper = static_cast<typename Sink::Type*>(target);
    auto* lower = static_cast<typename Sink::Type*>(next_target);
    const double* w = taps.weights;
    const size_t half = taps.half, size = taps.size;
    if constexpr (S == Symmetry::none) {
        const auto block = [&]<size_t B>(size_t done) SM_INLINE_LAMBDA {
            const size_t c = first + done;
            for (size_t part = 0; Refill && part < 2 * B; part += 8) fresh->copy(c + part);
            Vec s[B], t[B];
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
            for (size_t i = 0; i < B; i += 4) {
                Sink::put(upper + done + 2 * i, s[i], s[i + 1], s[i + 2], s[i + 3]);
                Sink::put(lower + done + 2 * i, t[i], t[i + 1], t[i + 2], t[i + 3]);
            }
        };
        size_t done = 0;
        for (; done + 16 <= count; done += 16) block.template operator()<8>(done);
        if (done < count) block.template operator()<4>(done);
    } else {
        constexpr size_t B = 4;
        const size_t unfused = Bounded<Sink> ? 0 : taps.unfused;
        const Vec below = vdupq_n_f64(-taps.slack), span = vdupq_n_f64(2 * taps.slack);
        for (size_t done = 0; done < count; done += 2 * B) {
            const size_t c = first + done;
            if constexpr (Refill) fresh->copy(c);
            Vec s[B], t[B];
            const double *x = rows[half] + c, *y = rows[half + 1] + c;
            Vec v = splat(w + half);
            for (size_t i = 0; i < B; ++i) {
                s[i] = Bounded<Sink> ? fma<0>(below, load(x + 2 * i), v) : mul(load(x + 2 * i), v);
                t[i] = Bounded<Sink> ? fma<0>(below, load(y + 2 * i), v) : mul(load(y + 2 * i), v);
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
            for (; k < unfused; k += 2) two_distances.template operator()<false>();
            for (; k + 2 <= half; k += 2) two_distances.template operator()<true>();
            if (k < half) {
                const double *p = low[1] + c, *q = high[0] + c;
                v = splat(wk);
                for (size_t i = 0; i < B; ++i) {
                    s[i] = fma<0>(s[i], pair<S>(a[i], load(q + 2 * i)), v);
                    t[i] = fma<0>(t[i], pair<S>(load(p + 2 * i), b[i]), v);
                }
            }
            if constexpr (Bounded<Sink>) {
                const uint32x4_t doubt = vorrq_u32(Sink::put(upper + done, s[0], s[1], s[2], s[3], span),
                                                   Sink::put(lower + done, t[0], t[1], t[2], t[3], span));
                if (any(doubt)) [[unlikely]]
                    two_rows<S, typename Sink::Exact, false>(taps, rows, c, upper + done, lower + done, 2 * B, nullptr);
            } else {
                Sink::put(upper + done, s[0], s[1], s[2], s[3]);
                Sink::put(lower + done, t[0], t[1], t[2], t[3]);
            }
        }
    }
}

// Fused dual vertical pass for 2-chain composites (gaussian_laplace, gaussian_gradient_magnitude):
// computes 2 adjacent rows for BOTH chains from ONE ring sweep, sharing all loads AND sharing
// low+high pair sums when S0 == S1 (e.g. gaussian_laplace).
template<Symmetry S0, Symmetry S1, class Sink, bool Refill>
void two_rows_dual(const Taps& taps0, const Taps& taps1, const double* const* rows, size_t first,
                   void* u0_ptr, void* l0_ptr, void* u1_ptr, void* l1_ptr, size_t count,
                   const Fresh* fresh) noexcept {
    using Out = typename Sink::Type;
    Out *u0 = static_cast<Out*>(u0_ptr), *l0 = static_cast<Out*>(l0_ptr),
        *u1 = static_cast<Out*>(u1_ptr), *l1 = static_cast<Out*>(l1_ptr);
    const double *w0 = taps0.weights, *w1 = taps1.weights;
    const size_t half = taps0.half;
    const size_t unfused = Bounded<Sink> ? 0 : taps0.unfused;
    const Vec below0 = vdupq_n_f64(-taps0.slack), span0 = vdupq_n_f64(2 * taps0.slack);
    const Vec below1 = vdupq_n_f64(-taps1.slack), span1 = vdupq_n_f64(2 * taps1.slack);

    const auto half_block = [&](size_t c, Vec* s0, Vec* t0, Vec* s1, Vec* t1) SM_INLINE_LAMBDA {
        const Vec wc0 = splat(w0 + half), wc1 = splat(w1 + half);
        const double *cx = rows[half] + c, *cy = rows[half + 1] + c;
        for (size_t i = 0; i < 2; ++i) {
            const Vec vx = load(cx + 2 * i), vy = load(cy + 2 * i);
            s0[i] = Bounded<Sink> ? fma<0>(below0, vx, wc0) : mul(vx, wc0);
            t0[i] = Bounded<Sink> ? fma<0>(below0, vy, wc0) : mul(vy, wc0);
            s1[i] = Bounded<Sink> ? fma<0>(below1, vx, wc1) : mul(vx, wc1);
            t1[i] = Bounded<Sink> ? fma<0>(below1, vy, wc1) : mul(vy, wc1);
        }
        Vec a[2], b[2], d[2], e[2];
        const double* const* low = rows;
        const double* const* high = rows + 2 * half;
        const double *wk0 = w0, *wk1 = w1;
        for (size_t i = 0; i < 2; ++i) {
            a[i] = load(low[0] + c + 2 * i);
            b[i] = load(high[1] + c + 2 * i);
        }
        const auto two_distances = [&]<bool Fused>() SM_INLINE_LAMBDA {
            const double *p = low[1] + c, *q = high[0] + c;
            const Vec v0 = load(wk0), v1 = load(wk1);
            for (size_t i = 0; i < 2; ++i) {
                e[i] = load(q + 2 * i);
                d[i] = load(p + 2 * i);
                const Vec pa0 = pair<S0>(a[i], e[i]), pb0 = pair<S0>(d[i], b[i]);
                s0[i] = step<Fused, 0>(s0[i], pa0, v0);
                t0[i] = step<Fused, 0>(t0[i], pb0, v0);
                if constexpr (S0 == S1) {
                    s1[i] = step<Fused, 0>(s1[i], pa0, v1);
                    t1[i] = step<Fused, 0>(t1[i], pb0, v1);
                } else {
                    s1[i] = step<Fused, 0>(s1[i], pair<S1>(a[i], e[i]), v1);
                    t1[i] = step<Fused, 0>(t1[i], pair<S1>(d[i], b[i]), v1);
                }
            }
            p = low[2] + c;
            q = high[-1] + c;
            for (size_t i = 0; i < 2; ++i) {
                b[i] = load(q + 2 * i);
                a[i] = load(p + 2 * i);
                const Vec pa0 = pair<S0>(d[i], b[i]), pb0 = pair<S0>(a[i], e[i]);
                s0[i] = step<Fused, 1>(s0[i], pa0, v0);
                t0[i] = step<Fused, 1>(t0[i], pb0, v0);
                if constexpr (S0 == S1) {
                    s1[i] = step<Fused, 1>(s1[i], pa0, v1);
                    t1[i] = step<Fused, 1>(t1[i], pb0, v1);
                } else {
                    s1[i] = step<Fused, 1>(s1[i], pair<S1>(d[i], b[i]), v1);
                    t1[i] = step<Fused, 1>(t1[i], pair<S1>(a[i], e[i]), v1);
                }
            }
            low += 2; high -= 2; wk0 += 2; wk1 += 2;
        };
        size_t k = 0;
        for (; k < unfused; k += 2) two_distances.template operator()<false>();
        for (; k + 2 <= half; k += 2) two_distances.template operator()<true>();
        if (k < half) {
            const double *p = low[1] + c, *q = high[0] + c;
            const Vec v0 = splat(wk0), v1 = splat(wk1);
            for (size_t i = 0; i < 2; ++i) {
                const Vec eq = load(q + 2 * i), dp = load(p + 2 * i);
                const Vec pa0 = pair<S0>(a[i], eq), pb0 = pair<S0>(dp, b[i]);
                s0[i] = fma<0>(s0[i], pa0, v0);
                t0[i] = fma<0>(t0[i], pb0, v0);
                if constexpr (S0 == S1) {
                    s1[i] = fma<0>(s1[i], pa0, v1);
                    t1[i] = fma<0>(t1[i], pb0, v1);
                } else {
                    s1[i] = fma<0>(s1[i], pair<S1>(a[i], eq), v1);
                    t1[i] = fma<0>(t1[i], pair<S1>(dp, b[i]), v1);
                }
            }
        }
    };

    for (size_t done = 0; done < count; done += 8) {
        const size_t c = first + done;
        if constexpr (Refill) fresh->copy(c);
        Vec s0[4], t0[4], s1[4], t1[4];
        half_block(c, s0, t0, s1, t1);
        half_block(c + 4, s0 + 2, t0 + 2, s1 + 2, t1 + 2);
        if constexpr (Bounded<Sink>) {
            const uint32x4_t d0 = vorrq_u32(Sink::put(u0 + done, s0[0], s0[1], s0[2], s0[3], span0),
                                            Sink::put(l0 + done, t0[0], t0[1], t0[2], t0[3], span0));
            const uint32x4_t d1 = vorrq_u32(Sink::put(u1 + done, s1[0], s1[1], s1[2], s1[3], span1),
                                            Sink::put(l1 + done, t1[0], t1[1], t1[2], t1[3], span1));
            if (any(vorrq_u32(d0, d1))) [[unlikely]]
                two_rows_dual<S0, S1, typename Sink::Exact, false>(taps0, taps1, rows, c,
                                                                   u0 + done, l0 + done, u1 + done, l1 + done, 8, nullptr);
        } else {
            Sink::put(u0 + done, s0[0], s0[1], s0[2], s0[3]);
            Sink::put(l0 + done, t0[0], t0[1], t0[2], t0[3]);
            Sink::put(u1 + done, s1[0], s1[1], s1[2], s1[3]);
            Sink::put(l1 + done, t1[0], t1[1], t1[2], t1[3]);
        }
    }
}

template<Symmetry S, bool Fused>
SM_INLINE void four_distances(const double* a, const double* b, const double* w, Vec* s) noexcept {
    const auto put = [&]<int Lane>(size_t i, Vec low, Vec high, Vec weights) SM_INLINE_LAMBDA {
        s[i] = step<Fused, Lane>(s[i], pair<S>(low, high), weights);
    };
    const Vec v = load(w), u = load(w + 2);
    const Vec a0 = load(a), a2 = load(a + 2), a4 = load(a + 4), a6 = load(a + 6);
    const Vec b0 = load(b), b2 = load(b + 2), b4 = load(b + 4), b6 = load(b + 6);
    put.template operator()<0>(0, a0, b0, v);
    put.template operator()<0>(1, a2, b2, v);
    put.template operator()<0>(2, a4, b4, v);
    put.template operator()<0>(3, a6, b6, v);
    const Vec a1 = load(a + 1), a3 = load(a + 3), a5 = load(a + 5), a7 = load(a + 7);
    const Vec c1 = load(b - 1), b1 = load(b + 1), b3 = load(b + 3), b5 = load(b + 5);
    put.template operator()<1>(0, a1, c1, v);
    put.template operator()<1>(1, a3, b1, v);
    put.template operator()<1>(2, a5, b3, v);
    put.template operator()<1>(3, a7, b5, v);
    put.template operator()<0>(0, a2, load(b - 2), u);
    put.template operator()<0>(1, a4, b0, u);
    put.template operator()<0>(2, a6, b2, u);
    put.template operator()<0>(3, load(a + 8), b4, u);
    put.template operator()<1>(0, a3, load(b - 3), u);
    put.template operator()<1>(1, a5, c1, u);
    put.template operator()<1>(2, a7, b1, u);
    put.template operator()<1>(3, load(a + 9), b3, u);
}
SM_INLINE void four_taps(const double* x, const double* w, Vec* s) noexcept {
    const Vec v = load(w), u = load(w + 2);
    const Vec x0 = load(x), x2 = load(x + 2), x4 = load(x + 4), x6 = load(x + 6);
    s[0] = fma<0>(s[0], x0, v);
    s[1] = fma<0>(s[1], x2, v);
    s[2] = fma<0>(s[2], x4, v);
    s[3] = fma<0>(s[3], x6, v);
    const Vec x1 = load(x + 1), x3 = load(x + 3), x5 = load(x + 5), x7 = load(x + 7);
    s[0] = fma<1>(s[0], x1, v);
    s[1] = fma<1>(s[1], x3, v);
    s[2] = fma<1>(s[2], x5, v);
    s[3] = fma<1>(s[3], x7, v);
    s[0] = fma<0>(s[0], x2, u);
    s[1] = fma<0>(s[1], x4, u);
    s[2] = fma<0>(s[2], x6, u);
    s[3] = fma<0>(s[3], load(x + 8), u);
    s[0] = fma<1>(s[0], x3, u);
    s[1] = fma<1>(s[1], x5, u);
    s[2] = fma<1>(s[2], x7, u);
    s[3] = fma<1>(s[3], load(x + 9), u);
}
template<Symmetry S, size_t B, bool Fused>
SM_INLINE void line_block(const Taps& taps, const double* x, Vec* s) noexcept {
    const double* w = taps.weights;
    const size_t half = taps.half, size = taps.size, unfused = Fused ? 0 : taps.unfused;
    if constexpr (S == Symmetry::none) {
        const double* p = x + size - 1;
        Vec v = splat(w + size - 1);
        for (size_t i = 0; i < B; ++i) s[i] = mul(load(p + 2 * i), v);
        size_t j = 0;
        for (; j + 4 < size; j += 4) {
            four_taps(x + j, w + j, s);
            if constexpr (B > 4) four_taps(x + j + 8, w + j, s + 4);
            if constexpr (B > 8) four_taps(x + j + 16, w + j, s + 8);
            if constexpr (B > 12) four_taps(x + j + 24, w + j, s + 12);
        }
        for (; j + 1 < size; ++j) {
            v = splat(w + j);
            for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(x + j + 2 * i), v);
        }
    } else {
        const double* p = x + half;
        Vec v = splat(w + half);
        const Vec below = vdupq_n_f64(-taps.slack);
        for (size_t i = 0; i < B; ++i) s[i] = Fused ? fma<0>(below, load(p + 2 * i), v) : mul(load(p + 2 * i), v);
        const double *a = x, *b = x + 2 * half;
        size_t k = 0;
        for (; k < unfused; k += 4, a += 4, b -= 4) {
            four_distances<S, false>(a, b, w + k, s);
            if constexpr (B > 4) four_distances<S, false>(a + 8, b + 8, w + k, s + 4);
        }
        for (; k + 4 <= half; k += 4, a += 4, b -= 4) {
            four_distances<S, true>(a, b, w + k, s);
            if constexpr (B > 4) four_distances<S, true>(a + 8, b + 8, w + k, s + 4);
        }
        for (; k < half; ++k, ++a, --b) {
            v = splat(w + k);
            for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
        }
    }
}
template<Symmetry S, size_t B, bool Fused>
SM_INLINE void interleaved_block(const Taps& taps, const double* x, Vec* s) noexcept {
    const double* w = taps.weights;
    const size_t spacing = taps.spacing, unfused = Fused ? 0 : taps.unfused;
    if constexpr (S == Symmetry::none) {
        const double* p = x + (taps.size - 1) * spacing;
        Vec v = splat(w + taps.size - 1);
        for (size_t i = 0; i < B; ++i) s[i] = mul(load(p + 2 * i), v);
        p = x;
        for (size_t j = 0; j + 1 < taps.size; ++j, p += spacing) {
            v = splat(w + j);
            for (size_t i = 0; i < B; ++i) s[i] = fma<0>(s[i], load(p + 2 * i), v);
        }
    } else {
        const double* p = x + taps.half * spacing;
        Vec v = splat(w + taps.half);
        const Vec below = vdupq_n_f64(-taps.slack);
        for (size_t i = 0; i < B; ++i) s[i] = Fused ? fma<0>(below, load(p + 2 * i), v) : mul(load(p + 2 * i), v);
        const double *a = x, *b = x + 2 * taps.half * spacing;
        size_t k = 0;
        for (; k < unfused; ++k, a += spacing, b -= spacing) {
            v = splat(w + k);
            for (size_t i = 0; i < B; ++i) s[i] = step<false, 0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
        }
        for (; k < taps.half; ++k, a += spacing, b -= spacing) {
            v = splat(w + k);
            for (size_t i = 0; i < B; ++i) s[i] = step<true, 0>(s[i], pair<S>(load(a + 2 * i), load(b + 2 * i)), v);
        }
    }
}
struct Along {
    const double* source = nullptr;
    double* slot = nullptr;
    const uint8_t* ahead = nullptr;
    size_t step = 0;

    static Along nothing(const void* mapped) noexcept { return {nullptr, nullptr, static_cast<const uint8_t*>(mapped), 0}; }
    template<size_t Count>
    SM_INLINE void block(size_t c) const noexcept {
        for (size_t i = 0; i < Count; i += 16) __builtin_prefetch(ahead + (c + i) * step, 0, 2);
        if (!source) return;
        for (size_t i = 0; i < Count; i += 8) {
            const auto v = stream_load<Vec>(source + c + i), u = stream_load<Vec>(source + c + i + 4);
            Doubles::put(slot + c + i, v.a, v.b, u.a, u.b);
        }
    }
};
template<Symmetry S, class Sink>
void line(const Taps& taps, const double* x, void* target, size_t count, Along along) noexcept {
    auto* out = static_cast<typename Sink::Type*>(target);
    size_t c = 0;
    const Vec span = vdupq_n_f64(2 * taps.slack);
    const auto blocks = [&]<size_t B, bool Interleaved>() SM_INLINE_LAMBDA {
        for (; c + 2 * B <= count; c += 2 * B) {
            along.block<2 * B>(c);
            Vec s[B];
            if constexpr (Interleaved) interleaved_block<S, B, Bounded<Sink>>(taps, x + c, s);
            else line_block<S, B, Bounded<Sink>>(taps, x + c, s);
            if constexpr (Bounded<Sink>) {
                uint32x4_t doubt = Sink::put(out + c, s[0], s[1], s[2], s[3], span);
                if constexpr (B > 4) doubt = vorrq_u32(doubt, Sink::put(out + c + 8, s[4], s[5], s[6], s[7], span));
                if (any(doubt)) [[unlikely]] line<S, typename Sink::Exact>(taps, x + c, out + c, 2 * B, Along::nothing(x));
            } else {
                for (size_t i = 0; i < B; i += 4) Sink::put(out + c + 2 * i, s[i], s[i + 1], s[i + 2], s[i + 3]);
            }
        }
    };
    const auto all = [&]<bool Interleaved>() SM_INLINE_LAMBDA {
        if constexpr (S == Symmetry::none) blocks.template operator()<16, Interleaved>();
        blocks.template operator()<8, Interleaved>();
        blocks.template operator()<4, Interleaved>();
    };
    if (taps.spacing == 1) all.template operator()<false>();
    else all.template operator()<true>();
}

SM_INLINE float32x4_t f32_add(float32x4_t a, float32x4_t b) noexcept {
    float32x4_t r;
    __asm__("fadd %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(a), "w"(b));
    return r;
}

// Fused dual horizontal pass + combine (Sum or Norm) streaming directly to float/double target.
template<Symmetry S0, Symmetry S1, bool Norm, class OutT, bool Stream, bool IsBounded>
void line_dual_combine(const Taps& taps0, const Taps& taps1, const double* x0, const double* x1,
                       void* target, size_t count) noexcept {
    auto* out = static_cast<OutT*>(target);
    const Vec span0 = vdupq_n_f64(2 * taps0.slack), span1 = vdupq_n_f64(2 * taps1.slack);
    for (size_t c = 0; c + 8 <= count; c += 8) {
        Vec s0[4], s1[4];
        line_block<S0, 4, IsBounded>(taps0, x0 + c, s0);
        line_block<S1, 4, IsBounded>(taps1, x1 + c, s1);
        if constexpr (std::is_same_v<OutT, double>) {
            Vec r[4];
            for (size_t i = 0; i < 4; ++i) {
                if constexpr (Norm) r[i] = vsqrtq_f64(add(mul(s0[i], s0[i]), mul(s1[i], s1[i])));
                else r[i] = add(s0[i], s1[i]);
            }
            if constexpr (Stream) DoublesStreamed::put(out + c, r[0], r[1], r[2], r[3]);
            else Doubles::put(out + c, r[0], r[1], r[2], r[3]);
        } else {
            float32x4_t a0, a1, b0, b1;
            if constexpr (IsBounded) {
                uint32x4_t d = vorrq_u32(round_bounded(s0[0], s0[1], span0, a0), round_bounded(s0[2], s0[3], span0, a1));
                d = vorrq_u32(d, vorrq_u32(round_bounded(s1[0], s1[1], span1, b0), round_bounded(s1[2], s1[3], span1, b1)));
                if (any(d)) [[unlikely]] {
                    line_dual_combine<S0, S1, Norm, float, Stream, false>(taps0, taps1, x0 + c, x1 + c, out + c, 8);
                    continue;
                }
            } else {
                a0 = vcvt_high_f32_f64(vcvt_f32_f64(s0[0]), s0[1]);
                a1 = vcvt_high_f32_f64(vcvt_f32_f64(s0[2]), s0[3]);
                b0 = vcvt_high_f32_f64(vcvt_f32_f64(s1[0]), s1[1]);
                b1 = vcvt_high_f32_f64(vcvt_f32_f64(s1[2]), s1[3]);
            }
            float32x4_t r0, r1;
            if constexpr (Norm) {
                r0 = vsqrtq_f32(f32_add(vmulq_f32(a0, a0), vmulq_f32(b0, b0)));
                r1 = vsqrtq_f32(f32_add(vmulq_f32(a1, a1), vmulq_f32(b1, b1)));
            } else {
                r0 = f32_add(a0, b0);
                r1 = f32_add(a1, b1);
            }
            if constexpr (Stream) stream_pair(out + c, vreinterpretq_f64_f32(r0), vreinterpretq_f64_f32(r1));
            else {
                vst1q_f32(out + c, r0);
                vst1q_f32(out + c + 4, r1);
            }
        }
    }
}

// Direct-input single-pass 2-D 3-tap separable kernel (sobel, prewitt, 3x3 gaussian):
// reads 4 consecutive source rows directly without ring/between/carry buffers and computes
// 2 output rows x 8 cols per iteration in registers. Bit-identical to SciPy (including float32 settle).
template<class InT, class OutT, bool Stream, Symmetry Sy, Symmetry Sx>
void sep3x3_direct_interior(const InT* r0, const InT* r1, const InT* r2, const InT* r3,
                            const double* wy, const double* wx,
                            OutT* o0, OutT* o1, size_t count) noexcept {
    const Vec vy0 = splat(wy), vy1 = splat(wy + 1);
    const Vec vx0 = splat(wx), vx1 = splat(wx + 1);
    const auto ld2 = [](const InT* p) SM_INLINE_LAMBDA -> Vec {
        if constexpr (std::is_same_v<InT, double>) return vld1q_f64(p);
        else return vcvt_f64_f32(vld1_f32(p));
    };
    const auto ypass = [&](const InT* p0, const InT* p1, const InT* p2, const InT* p3, Vec& d0, Vec& d1) SM_INLINE_LAMBDA {
        const Vec c0 = ld2(p0), c1 = ld2(p1), c2 = ld2(p2), c3 = ld2(p3);
        d0 = fma<0>(mul(c1, vy1), pair<Sy>(c0, c2), vy0);
        d1 = fma<0>(mul(c2, vy1), pair<Sy>(c1, c3), vy0);
        if constexpr (std::is_same_v<OutT, float>) {
            d0 = vcvt_f64_f32(vcvt_f32_f64(d0));
            d1 = vcvt_f64_f32(vcvt_f32_f64(d1));
        }
    };
    const auto xpass = [&](Vec prev, Vec cur, Vec next) SM_INLINE_LAMBDA -> Vec {
        const Vec lo = vextq_f64(prev, cur, 1);
        const Vec hi = vextq_f64(cur, next, 1);
        return fma<0>(mul(cur, vx1), pair<Sx>(lo, hi), vx0);
    };
    // Prime prev (ending at x-1) and d[0] (at x..x+1). Caller ensures r0..r3 are valid from -1 to count+1.
    Vec prev0, prev1, d0_cur, d1_cur;
    {
        const double s0_m1 = __builtin_fma(Sy == Symmetry::odd ? (static_cast<double>(r0[-1]) - static_cast<double>(r2[-1]))
                                                               : (static_cast<double>(r0[-1]) + static_cast<double>(r2[-1])),
                                           wy[0], static_cast<double>(r1[-1]) * wy[1]);
        const double s1_m1 = __builtin_fma(Sy == Symmetry::odd ? (static_cast<double>(r1[-1]) - static_cast<double>(r3[-1]))
                                                               : (static_cast<double>(r1[-1]) + static_cast<double>(r3[-1])),
                                           wy[0], static_cast<double>(r2[-1]) * wy[1]);
        const double p0m = std::is_same_v<OutT, float> ? static_cast<double>(static_cast<float>(s0_m1)) : s0_m1;
        const double p1m = std::is_same_v<OutT, float> ? static_cast<double>(static_cast<float>(s1_m1)) : s1_m1;
        prev0 = vdupq_n_f64(p0m);
        prev1 = vdupq_n_f64(p1m);
    }
    ypass(r0, r1, r2, r3, d0_cur, d1_cur);

    for (size_t done = 0; done < count; done += 8) {
        Vec d0[5], d1[5];
        d0[0] = d0_cur;
        d1[0] = d1_cur;
        ypass(r0 + done + 2, r1 + done + 2, r2 + done + 2, r3 + done + 2, d0[1], d1[1]);
        ypass(r0 + done + 4, r1 + done + 4, r2 + done + 4, r3 + done + 4, d0[2], d1[2]);
        ypass(r0 + done + 6, r1 + done + 6, r2 + done + 6, r3 + done + 6, d0[3], d1[3]);
        if (done + 8 < count) {
            ypass(r0 + done + 8, r1 + done + 8, r2 + done + 8, r3 + done + 8, d0[4], d1[4]);
        } else {
            const size_t e = done + 8;
            const double s0_e = __builtin_fma(Sy == Symmetry::odd ? (static_cast<double>(r0[e]) - static_cast<double>(r2[e]))
                                                                  : (static_cast<double>(r0[e]) + static_cast<double>(r2[e])),
                                              wy[0], static_cast<double>(r1[e]) * wy[1]);
            const double s1_e = __builtin_fma(Sy == Symmetry::odd ? (static_cast<double>(r1[e]) - static_cast<double>(r3[e]))
                                                                  : (static_cast<double>(r1[e]) + static_cast<double>(r3[e])),
                                              wy[0], static_cast<double>(r2[e]) * wy[1]);
            d0[4] = vdupq_n_f64(std::is_same_v<OutT, float> ? static_cast<double>(static_cast<float>(s0_e)) : s0_e);
            d1[4] = vdupq_n_f64(std::is_same_v<OutT, float> ? static_cast<double>(static_cast<float>(s1_e)) : s1_e);
        }
        const Vec u0 = xpass(prev0, d0[0], d0[1]);
        const Vec u1 = xpass(d0[0], d0[1], d0[2]);
        const Vec u2 = xpass(d0[1], d0[2], d0[3]);
        const Vec u3 = xpass(d0[2], d0[3], d0[4]);
        const Vec v0 = xpass(prev1, d1[0], d1[1]);
        const Vec v1 = xpass(d1[0], d1[1], d1[2]);
        const Vec v2 = xpass(d1[1], d1[2], d1[3]);
        const Vec v3 = xpass(d1[2], d1[3], d1[4]);
        if constexpr (std::is_same_v<OutT, double>) {
            if constexpr (Stream) {
                DoublesStreamed::put(o0 + done, u0, u1, u2, u3);
                DoublesStreamed::put(o1 + done, v0, v1, v2, v3);
            } else {
                Doubles::put(o0 + done, u0, u1, u2, u3);
                Doubles::put(o1 + done, v0, v1, v2, v3);
            }
        } else {
            if constexpr (Stream) {
                FloatsStreamed::put(o0 + done, u0, u1, u2, u3);
                FloatsStreamed::put(o1 + done, v0, v1, v2, v3);
            } else {
                Floats::put(o0 + done, u0, u1, u2, u3);
                Floats::put(o1 + done, v0, v1, v2, v3);
            }
        }
        prev0 = d0[3];
        prev1 = d1[3];
        d0_cur = d0[4];
        d1_cur = d1[4];
    }
}

// Direct-input single-pass 2-D 3-tap symmetric additive kernel (laplace) reading source rows directly.
template<class InT, class OutT, bool Stream>
void laplace3_direct_interior(const InT* r0, const InT* r1, const InT* r2, const InT* r3,
                              const double* wy, const double* wx,
                              OutT* o0, OutT* o1, size_t count) noexcept {
    const Vec vy0 = splat(wy), vy1 = splat(wy + 1);
    const Vec vx0 = splat(wx), vx1 = splat(wx + 1);
    const auto ld2 = [](const InT* p) SM_INLINE_LAMBDA -> Vec {
        if constexpr (std::is_same_v<InT, double>) return vld1q_f64(p);
        else return vcvt_f64_f32(vld1_f32(p));
    };
    Vec prev1 = vdupq_n_f64(static_cast<double>(r1[-1]));
    Vec prev2 = vdupq_n_f64(static_cast<double>(r2[-1]));
    Vec cur1 = ld2(r1), cur2 = ld2(r2);
    for (size_t done = 0; done < count; done += 8) {
        Vec c1[5], c2[5];
        c1[0] = cur1; c2[0] = cur2;
        c1[1] = ld2(r1 + done + 2); c2[1] = ld2(r2 + done + 2);
        c1[2] = ld2(r1 + done + 4); c2[2] = ld2(r2 + done + 4);
        c1[3] = ld2(r1 + done + 6); c2[3] = ld2(r2 + done + 6);
        if (done + 8 < count) {
            c1[4] = ld2(r1 + done + 8); c2[4] = ld2(r2 + done + 8);
        } else {
            c1[4] = vdupq_n_f64(static_cast<double>(r1[done + 8]));
            c2[4] = vdupq_n_f64(static_cast<double>(r2[done + 8]));
        }
        Vec y0[4], y1[4], x0[4], x1[4];
        Vec p1 = prev1, p2 = prev2;
        for (size_t i = 0; i < 4; ++i) {
            const Vec c0 = ld2(r0 + done + 2 * i), c3 = ld2(r3 + done + 2 * i);
            y0[i] = fma<0>(mul(c1[i], vy1), add(c0, c2[i]), vy0);
            y1[i] = fma<0>(mul(c2[i], vy1), add(c1[i], c3), vy0);
            x0[i] = fma<0>(mul(c1[i], vx1), add(vextq_f64(p1, c1[i], 1), vextq_f64(c1[i], c1[i + 1], 1)), vx0);
            x1[i] = fma<0>(mul(c2[i], vx1), add(vextq_f64(p2, c2[i], 1), vextq_f64(c2[i], c2[i + 1], 1)), vx0);
            p1 = c1[i]; p2 = c2[i];
        }
        prev1 = c1[3]; prev2 = c2[3];
        cur1 = c1[4]; cur2 = c2[4];
        const auto put_row = [&](OutT* dst, const Vec* a, const Vec* b) SM_INLINE_LAMBDA {
            if constexpr (std::is_same_v<OutT, double>) {
                const Vec s0 = add(a[0], b[0]), s1 = add(a[1], b[1]), s2 = add(a[2], b[2]), s3 = add(a[3], b[3]);
                if constexpr (Stream) DoublesStreamed::put(dst, s0, s1, s2, s3);
                else Doubles::put(dst, s0, s1, s2, s3);
            } else {
                const float32x4_t fa0 = vcvt_high_f32_f64(vcvt_f32_f64(a[0]), a[1]);
                const float32x4_t fa1 = vcvt_high_f32_f64(vcvt_f32_f64(a[2]), a[3]);
                const float32x4_t fb0 = vcvt_high_f32_f64(vcvt_f32_f64(b[0]), b[1]);
                const float32x4_t fb1 = vcvt_high_f32_f64(vcvt_f32_f64(b[2]), b[3]);
                const float32x4_t r0v = f32_add(fa0, fb0), r1v = f32_add(fa1, fb1);
                if constexpr (Stream) stream_pair(dst, vreinterpretq_f64_f32(r0v), vreinterpretq_f64_f32(r1v));
                else { vst1q_f32(dst, r0v); vst1q_f32(dst + 4, r1v); }
            }
        };
        put_row(o0 + done, y0, x0);
        put_row(o1 + done, y1, x1);
    }
}

// Fused 2-D 3-tap symmetric additive filter (laplace: [w0, w1, w0] along Y + [u0, u1, u0] along X)
// directly from the ring of 4 rows -> target (zero `between_` or `values_` buffers).
template<class OutT, bool Stream>
void laplace3_two_rows(const double* const* rows, size_t first,
                       const double* wy, const double* wx,
                       void* out0, void* out1, size_t count, size_t n_rows) noexcept {
    auto *o0 = static_cast<OutT*>(out0), *o1 = static_cast<OutT*>(out1);
    const Vec vy0 = splat(wy), vy1 = splat(wy + 1);
    const Vec vx0 = splat(wx), vx1 = splat(wx + 1);
    const double *r0 = rows[0] + first, *r1 = rows[1] + first, *r2 = rows[2] + first, *r3 = rows[3] + first;
    for (size_t done = 0; done < count; done += 8) {
        Vec y0[4], y1[4], x0[4], x1[4];
        for (size_t i = 0; i < 4; ++i) {
            const size_t k = done + 2 * i;
            const Vec c0 = load(r0 + k), c1 = load(r1 + k), c2 = load(r2 + k), c3 = load(r3 + k);
            y0[i] = fma<0>(mul(c1, vy1), add(c0, c2), vy0);
            x0[i] = fma<0>(mul(c1, vx1), add(load(r1 + k - 1), load(r1 + k + 1)), vx0);
            if (n_rows == 2) {
                y1[i] = fma<0>(mul(c2, vy1), add(c1, c3), vy0);
                x1[i] = fma<0>(mul(c2, vx1), add(load(r2 + k - 1), load(r2 + k + 1)), vx0);
            }
        }
        const auto put_row = [&](OutT* dst, const Vec* a, const Vec* b) SM_INLINE_LAMBDA {
            if constexpr (std::is_same_v<OutT, double>) {
                const Vec s0 = add(a[0], b[0]), s1 = add(a[1], b[1]), s2 = add(a[2], b[2]), s3 = add(a[3], b[3]);
                if constexpr (Stream) DoublesStreamed::put(dst, s0, s1, s2, s3);
                else Doubles::put(dst, s0, s1, s2, s3);
            } else {
                const float32x4_t fa0 = vcvt_high_f32_f64(vcvt_f32_f64(a[0]), a[1]);
                const float32x4_t fa1 = vcvt_high_f32_f64(vcvt_f32_f64(a[2]), a[3]);
                const float32x4_t fb0 = vcvt_high_f32_f64(vcvt_f32_f64(b[0]), b[1]);
                const float32x4_t fb1 = vcvt_high_f32_f64(vcvt_f32_f64(b[2]), b[3]);
                const float32x4_t r0v = f32_add(fa0, fb0), r1v = f32_add(fa1, fb1);
                if constexpr (Stream) stream_pair(dst, vreinterpretq_f64_f32(r0v), vreinterpretq_f64_f32(r1v));
                else { vst1q_f32(dst, r0v); vst1q_f32(dst + 4, r1v); }
            }
        };
        put_row(o0 + done, y0, x0);
        if (n_rows == 2) put_row(o1 + done, y1, x1);
    }
}
} // namespace sm::detail::ndimage::kernels
#endif
