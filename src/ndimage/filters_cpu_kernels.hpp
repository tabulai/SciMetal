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

// A correlation as the kernels take it. The first `unfused` pairs (a multiple
// of eight) multiply and add in two roundings, the others fuse (see correlate_row).
struct Taps {
    const double* weights = nullptr;
    size_t size = 0, half = 0, unfused = 0;
    size_t spacing = 1;  // of a line's values, for line(): the number of lines that are interleaved
    Symmetry symmetry = Symmetry::none;
    // For bounded sinks (cpu_neon.hpp), whose kernels fuse every pair, two
    // operations instead of three: how far their sums and correlate_row's can
    // be apart. Starting a sum at -slack makes it the lower end of the range.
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

// Columns [first, first + count) of the two rows a window gained, copied from
// `fresh` into the window as the kernel gets to them: a copy interleaved with
// arithmetic costs almost nothing, a separate one about a cycle per element.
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
        // One multiply-add per tap: it takes 16 sums to cover its latency.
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
            // At distance k the upper row pairs rows k and 2h - k, the lower
            // one k + 1 and 2h + 1 - k. a/d and b/e below are the two on each
            // side; from one distance to the next they swap roles.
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

// A pass along a line, or along `spacing` interleaved ones: x[c + j spacing] is
// tap j of output c. `count` is a multiple of 8.
//
// A pair takes two loads and two or three operations per vector, about as many
// loads as the core has pipes for, or more. Neighbouring outputs read the same
// vectors two taps apart, so four outputs (vectors) are taken through four taps
// at a time.
template<Symmetry S, bool Fused>
SM_INLINE void four_distances(const double* a, const double* b, const double* w, Vec* s) noexcept {
    // Output i at distance j pairs a[j + 2i] with b[2i - j].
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
// B = 4 G vectors of outputs. The groups are written out: a loop over them
// would keep the sums in memory.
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
// Interleaved lines: the taps of an output share no vectors with those of its neighbours.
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
// What the row kernel does to memory on the way, a block at a time, hidden
// behind the arithmetic. Done for a whole row at once, the lines would keep each
// other waiting.
struct Along {
    // Values that enter the window: value c goes from source + c to slot + c
    // before output c is computed. Null when all are in place.
    const double* source = nullptr;
    double* slot = nullptr;
    // Memory to fetch for the rows read next, `step` bytes per output. It must
    // be mapped: a prefetch from an unmapped page costs a page walk.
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
} // namespace sm::detail::ndimage::kernels
#endif
