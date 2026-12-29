// Register-blocked dense correlation of real arrays (arm64).
//
// The general engine (dense_correlate.cpp) sweeps a row of sums once per four
// taps, loading and storing every sum each time. Here a block of outputs goes
// through all taps before anything is stored, and outputs share their loads.
// Each output sees the operations of the general engine in the same order:
// a fused multiply-add per tap from zero, or, for the FIR order of SciPy's 2-D
// signal functions, groups of four taps that are added as one term.
//
// The array is a set of sections, each an image; lanes take rows by tiles of
// columns. In a tile every row the taps reach has one entry in a table: a
// converted and extended copy, made when the first output row needs it.
//
// A short last axis, such as the channels of a picture, does not make the rows:
// the axis before it does, with the short one's lines interleaved. Taps that
// are apart along the short axis read copies of a row whose channels are shifted.
#include "cpu_neon.hpp"
#include "cpu_rows.hpp"
#include "cpu_tiles.hpp"
#include "dense_correlate.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::dense_correlate {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using cpu::RowOps;

// ---- vectors of the sums' type ------------------------------------------------
template<class T> struct Simd;
template<> struct Simd<double> {
    using V = float64x2_t;
    static constexpr int N = 2;
    static SM_INLINE V zero() noexcept { return vdupq_n_f64(0.0); }
    static SM_INLINE V load(const double* p) noexcept { return vld1q_f64(p); }
    static SM_INLINE V add(V a, V b) noexcept { return cpu::add(a, b); }
    template<int Lane> static SM_INLINE V mul(V x, V weights) noexcept { return cpu::mul<Lane>(x, weights); }
    template<int Lane> static SM_INLINE V fma(V sum, V x, V weights) noexcept { return cpu::fma<Lane>(sum, x, weights); }
    template<int Shift> static SM_INLINE V ext(V a, V b) noexcept { return vextq_f64(a, b, Shift); }
    static SM_INLINE bool any_nan(V v) noexcept { return v[0] != v[0] || v[1] != v[1]; }
};
template<> struct Simd<float> {
    using V = float32x4_t;
    static constexpr int N = 4;
    static SM_INLINE V zero() noexcept { return vdupq_n_f32(0.0f); }
    static SM_INLINE V load(const float* p) noexcept { return vld1q_f32(p); }
    static SM_INLINE V add(V a, V b) noexcept { return vaddq_f32(a, b); }
    template<int Lane> static SM_INLINE V mul(V x, V weights) noexcept { return vmulq_laneq_f32(x, weights, Lane); }
    template<int Lane> static SM_INLINE V fma(V sum, V x, V weights) noexcept {
        __asm__("fmla %0.4s, %1.4s, %2.s[%3]" : "+w"(sum) : "w"(x), "w"(weights), "i"(Lane));
        return sum;
    }
    template<int Shift> static SM_INLINE V ext(V a, V b) noexcept { return vextq_f32(a, b, Shift); }
    static SM_INLINE bool any_nan(V v) noexcept { return vminvq_u32(vceqq_f32(v, v)) == 0; }
};

// Where four vectors of finished sums go.
struct FloatRow {
    using Type = float;
    static SM_INLINE void put(float* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        vst1q_f32(p, a);
        vst1q_f32(p + 4, b);
        vst1q_f32(p + 8, c);
        vst1q_f32(p + 12, d);
    }
};
struct FloatRowStreamed {
    using Type = float;
    static SM_INLINE void put(float* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        cpu::stream_pair(p, vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b));
        cpu::stream_pair(p + 8, vreinterpretq_f64_f32(c), vreinterpretq_f64_f32(d));
    }
};

// ---- kernels ------------------------------------------------------------------
// The samples that Count neighbouring taps read for four vectors of outputs:
// tap t of vector i lies at x + Dir t + N i, so what a tap reads for one vector
// the tap N places on reads for the next. A tap is taken after the one N before it.
template<class T, int Count, int Dir>
struct Samples {
    using S = Simd<T>;
    using V = typename S::V;
    const T* x;
    V held[Count][4];
    template<int Tap> SM_INLINE const V* tap() noexcept {
        held[Tap][0] = sample<Tap, 0>();
        held[Tap][1] = sample<Tap, 1>();
        held[Tap][2] = sample<Tap, 2>();
        held[Tap][3] = sample<Tap, 3>();
        return held[Tap];
    }

private:
    template<int Tap, int I> SM_INLINE V sample() const noexcept {
        if constexpr (Tap >= S::N && Dir > 0 && I < 3) return held[Tap - S::N][I + 1];
        else if constexpr (Tap >= S::N && Dir < 0 && I > 0) return held[Tap - S::N][I - 1];
        else return S::load(x + Dir * Tap + S::N * I);
    }
};

// The next Count (1 to 7) taps of a run for four vectors of sums. Grouped
// takes the first four as one term, sum += ((w1 x1 + w0 x0) + w2 x2) + w3 x3
// with each step in the group fused; every other tap is sum = fma(sum, x, w).
template<class T, bool Grouped, int Count, int Dir>
SM_INLINE void next_taps(const T* x, const T* w, typename Simd<T>::V* sums) noexcept {
    static_assert(Count >= 1 && Count <= 7, "next_taps handles 1..7 taps");
    using S = Simd<T>;
    using V = typename S::V;
    Samples<T, Count, Dir> samples{x, {}};
    // Each register of weights serves N taps.
    const V w0 = S::load(w), w2 = S::N == 2 && Count > 2 ? S::load(w + 2) : w0;
    const auto tap = [&]<int Tap>(V* to, V weights) SM_INLINE_LAMBDA {
        const V* v = samples.template tap<Tap>();
        to[0] = S::template fma<Tap % S::N>(to[0], v[0], weights);
        to[1] = S::template fma<Tap % S::N>(to[1], v[1], weights);
        to[2] = S::template fma<Tap % S::N>(to[2], v[2], weights);
        to[3] = S::template fma<Tap % S::N>(to[3], v[3], weights);
    };
    if constexpr (Grouped && Count >= 4) {
        const V* v = samples.template tap<1>();
        V group[4] = {S::template mul<1>(v[0], w0), S::template mul<1>(v[1], w0), S::template mul<1>(v[2], w0),
                      S::template mul<1>(v[3], w0)};
        tap.template operator()<0>(group, w0);
        tap.template operator()<2>(group, w2);
        tap.template operator()<3>(group, w2);
        sums[0] = S::add(sums[0], group[0]);
        sums[1] = S::add(sums[1], group[1]);
        sums[2] = S::add(sums[2], group[2]);
        sums[3] = S::add(sums[3], group[3]);
    } else {
        tap.template operator()<0>(sums, w0);
        if constexpr (Count > 1) tap.template operator()<1>(sums, w0);
        if constexpr (Count > 2) tap.template operator()<2>(sums, w2);
        if constexpr (Count > 3) tap.template operator()<3>(sums, w2);
    }
    if constexpr (Count > 4) {
        const V w4 = S::load(w + 4);
        tap.template operator()<4>(sums, w4);
        if constexpr (Count > 5) tap.template operator()<5>(sums, w4);
        if constexpr (Count > 6) tap.template operator()<6>(sums, S::N == 2 ? S::load(w + 6) : w4);
    }
}

// Taps that follow each other along the rows.
template<class T>
struct Run {
    const T* weights = nullptr;  // readable up to three past the end
    uint32_t count = 0;
    uint32_t row = 0;            // of the taps: which of the table's rows it reads
    int64_t column = 0;          // the first tap's, relative to the output's
};

// Outputs [column, column + count) of a row: starts[r] is where run r's first
// tap reads for column 0, `count` a multiple of 4 vectors. Grouped is the FIR
// order; it returns whether all results are finite. Every run has Fixed taps,
// or any number when it is 0.
template<class T, class Sink, bool Grouped, int Dir, int Fixed>
bool kernel(const std::vector<Run<T>>& runs, const T* const* starts, int64_t column, int64_t count, void* target) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr int64_t four = 4 * S::N;  // outputs of four vectors
    auto* out = static_cast<typename Sink::Type*>(target);
    V invalid = S::zero();
    const auto blocks = [&]<int... F>(std::integer_sequence<int, F...>) SM_INLINE_LAMBDA {
        constexpr int fours = sizeof...(F);
        for (; count >= fours * four; count -= fours * four, column += fours * four, out += fours * four) {
            V sums[4 * fours];
            for (V& sum : sums) sum = S::zero();
            for (size_t r = 0; r < runs.size(); ++r) {
                const T* x = starts[r] + column;
                const T* w = runs[r].weights;
                // Written out over the fours: a loop would keep the sums in memory.
                const auto next = [&]<int Count>() SM_INLINE_LAMBDA {
                    (next_taps<T, Grouped, Count, Dir>(x + F * four, w, sums + 4 * F), ...);
                };
                if constexpr (Fixed > 0) {
                    next.template operator()<Fixed>();
                    continue;
                }
                uint32_t left = runs[r].count;
                for (; left >= 8; left -= 4, x += 4 * Dir, w += 4) next.template operator()<4>();
                switch (left) {
                case 1: next.template operator()<1>(); break;
                case 2: next.template operator()<2>(); break;
                case 3: next.template operator()<3>(); break;
                case 4: next.template operator()<4>(); break;
                case 5: next.template operator()<5>(); break;
                case 6: next.template operator()<6>(); break;
                default: next.template operator()<7>(); break;
                }
            }
            const auto finish = [&](int f) SM_INLINE_LAMBDA {
                const V* s = sums + 4 * f;
                Sink::put(out + f * four, s[0], s[1], s[2], s[3]);
                // 0 * s is NaN for an infinity or a NaN.
                if constexpr (Grouped)
                    for (int i = 0; i < 4; ++i) invalid = S::template fma<0>(invalid, s[i], S::zero());
            };
            (finish(F), ...);
        }
    };
    // One dependent operation of four cycles per tap: it takes 16 sums to keep
    // four pipes busy, and floats, which load more, gain from a few more. The
    // groups of the FIR order depend on each other only through their sums.
    blocks(std::make_integer_sequence<int, Grouped ? 2 : S::N == 2 ? 4 : 6>{});
    if constexpr (!Grouped) blocks(std::make_integer_sequence<int, 2>{});
    blocks(std::make_integer_sequence<int, 1>{});
    return !Grouped || !S::any_nan(invalid);
}
template<class T>
using Kernel = bool (*)(const std::vector<Run<T>>&, const T* const*, int64_t, int64_t, void*) noexcept;

// Zero-spill 16-accumulator (8 vectors x 2 rows = 19 vector regs <= 24!) micro-step:
// Loads directly on Firestorm's 3 L1D load pipes (zero ext.16b stealing ALU pipes, zero stack spills!)
// with 1 load feeding 2 FMAs (s0 and s1) -> 100% 4-pipe FMA saturation!
template<class T, int Fixed, bool Dual>
SM_INLINE void vext_taps8(const T* x, const T* w0, typename Simd<T>::V* s0,
                          const T* w1, typename Simd<T>::V* s1) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    const auto do_tap = [&]<int Tap>(V wa, V wb) SM_INLINE_LAMBDA {
        constexpr int wl = Tap % S::N;
        const T* p = x + Tap;
        for (int i = 0; i < 8; ++i) {
            const V v = S::load(p + i * S::N);
            s0[i] = S::template fma<wl>(s0[i], v, wa);
            if constexpr (Dual) s1[i] = S::template fma<wl>(s1[i], v, wb);
        }
    };
    const auto do_group = [&]<int G>() SM_INLINE_LAMBDA {
        constexpr int t0 = G * S::N;
        if constexpr (G > 0) __asm__ volatile("" : "+r"(x), "+r"(w0), "+r"(w1));
        const V wa = S::load(w0 + t0);
        const V wb = Dual ? S::load(w1 + t0) : wa;
        do_tap.template operator()<t0>(wa, wb);
        if constexpr (t0 + 1 < Fixed) do_tap.template operator()<t0 + 1>(wa, wb);
        if constexpr (S::N == 4 && t0 + 2 < Fixed) do_tap.template operator()<t0 + 2>(wa, wb);
        if constexpr (S::N == 4 && t0 + 3 < Fixed) do_tap.template operator()<t0 + 3>(wa, wb);
    };
    constexpr int Groups = (Fixed + S::N - 1) / S::N;
    [&]<int... G>(std::integer_sequence<int, G...>) SM_INLINE_LAMBDA {
        (do_group.template operator()<G>(), ...);
    }(std::make_integer_sequence<int, Groups>{});
}

// 4-vector tail helper for remaining 1*four outputs (zero spills).
template<class T, int Fixed, bool Dual>
SM_INLINE void vext_taps4(const T* x, const T* w0, typename Simd<T>::V* s0,
                          const T* w1, typename Simd<T>::V* s1) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    const auto do_tap = [&]<int Tap>(V wa, V wb) SM_INLINE_LAMBDA {
        constexpr int wl = Tap % S::N;
        const T* p = x + Tap;
        for (int i = 0; i < 4; ++i) {
            const V v = S::load(p + i * S::N);
            s0[i] = S::template fma<wl>(s0[i], v, wa);
            if constexpr (Dual) s1[i] = S::template fma<wl>(s1[i], v, wb);
        }
    };
    const auto do_group = [&]<int G>() SM_INLINE_LAMBDA {
        constexpr int t0 = G * S::N;
        if constexpr (G > 0) __asm__ volatile("" : "+r"(x), "+r"(w0), "+r"(w1));
        const V wa = S::load(w0 + t0);
        const V wb = Dual ? S::load(w1 + t0) : wa;
        do_tap.template operator()<t0>(wa, wb);
        if constexpr (t0 + 1 < Fixed) do_tap.template operator()<t0 + 1>(wa, wb);
        if constexpr (S::N == 4 && t0 + 2 < Fixed) do_tap.template operator()<t0 + 2>(wa, wb);
        if constexpr (S::N == 4 && t0 + 3 < Fixed) do_tap.template operator()<t0 + 3>(wa, wb);
    };
    constexpr int Groups = (Fixed + S::N - 1) / S::N;
    [&]<int... G>(std::integer_sequence<int, G...>) SM_INLINE_LAMBDA {
        (do_group.template operator()<G>(), ...);
    }(std::make_integer_sequence<int, Groups>{});
}

// Variable-width 8-vector x 2-row micro-step for arbitrary window widths (e.g. 9x9, 11x11, 13x13).
template<class T, bool Dual>
SM_INLINE void vext_taps8_var(const T* x, const T* w0, typename Simd<T>::V* s0,
                              const T* w1, typename Simd<T>::V* s1, uint32_t width) noexcept {
    uint32_t left = width;
    for (; left >= 4; left -= 4, x += 4, w0 += 4, w1 += 4)
        vext_taps8<T, 4, Dual>(x, w0, s0, w1, s1);
    if (left == 1) vext_taps8<T, 1, Dual>(x, w0, s0, w1, s1);
    else if (left == 2) vext_taps8<T, 2, Dual>(x, w0, s0, w1, s1);
    else if (left == 3) vext_taps8<T, 3, Dual>(x, w0, s0, w1, s1);
}

template<class T, bool Dual>
SM_INLINE void vext_taps4_var(const T* x, const T* w0, typename Simd<T>::V* s0,
                              const T* w1, typename Simd<T>::V* s1, uint32_t width) noexcept {
    uint32_t left = width;
    for (; left >= 4; left -= 4, x += 4, w0 += 4, w1 += 4)
        vext_taps4<T, 4, Dual>(x, w0, s0, w1, s1);
    if (left == 1) vext_taps4<T, 1, Dual>(x, w0, s0, w1, s1);
    else if (left == 2) vext_taps4<T, 2, Dual>(x, w0, s0, w1, s1);
    else if (left == 3) vext_taps4<T, 3, Dual>(x, w0, s0, w1, s1);
}

// 2-row vertically fused kernel for consecutive-row 2-D stencils (3x3, 5x5, 7x7, 9x9, ...):
// 16 interleaved accumulators (8 vectors x 2 rows) saturate all 4 NEON FMA pipes!
template<class T, class Sink, int Fixed>
void kernel_2rows(const std::vector<Run<T>>& runs, const T* const* rows, int64_t column, int64_t count,
                  void* target0, void* target1) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr int64_t four = 4 * S::N;
    constexpr int64_t eight = 8 * S::N;
    auto* out0 = static_cast<typename Sink::Type*>(target0);
    auto* out1 = static_cast<typename Sink::Type*>(target1);
    const size_t H = runs.size();
    const uint32_t rw = runs[0].count;
    for (; count >= eight; count -= eight, column += eight, out0 += eight, out1 += eight) {
        V s0[8], s1[8];
        for (int i = 0; i < 8; ++i) s0[i] = s1[i] = S::zero();
        if constexpr (Fixed > 0) {
            vext_taps8<T, Fixed, false>(rows[0] + column, runs[0].weights, s0, nullptr, nullptr);
            for (size_t r = 1; r < H; ++r)
                vext_taps8<T, Fixed, true>(rows[r] + column, runs[r].weights, s0, runs[r - 1].weights, s1);
            vext_taps8<T, Fixed, false>(rows[H] + column, runs[H - 1].weights, s1, nullptr, nullptr);
        } else {
            vext_taps8_var<T, false>(rows[0] + column, runs[0].weights, s0, nullptr, nullptr, rw);
            for (size_t r = 1; r < H; ++r)
                vext_taps8_var<T, true>(rows[r] + column, runs[r].weights, s0, runs[r - 1].weights, s1, rw);
            vext_taps8_var<T, false>(rows[H] + column, runs[H - 1].weights, s1, nullptr, nullptr, rw);
        }
        Sink::put(out0, s0[0], s0[1], s0[2], s0[3]);
        Sink::put(out0 + four, s0[4], s0[5], s0[6], s0[7]);
        Sink::put(out1, s1[0], s1[1], s1[2], s1[3]);
        Sink::put(out1 + four, s1[4], s1[5], s1[6], s1[7]);
    }
    if (count >= four) {
        V s0[4], s1[4];
        for (int i = 0; i < 4; ++i) s0[i] = s1[i] = S::zero();
        if constexpr (Fixed > 0) {
            vext_taps4<T, Fixed, false>(rows[0] + column, runs[0].weights, s0, nullptr, nullptr);
            for (size_t r = 1; r < H; ++r)
                vext_taps4<T, Fixed, true>(rows[r] + column, runs[r].weights, s0, runs[r - 1].weights, s1);
            vext_taps4<T, Fixed, false>(rows[H] + column, runs[H - 1].weights, s1, nullptr, nullptr);
        } else {
            vext_taps4_var<T, false>(rows[0] + column, runs[0].weights, s0, nullptr, nullptr, rw);
            for (size_t r = 1; r < H; ++r)
                vext_taps4_var<T, true>(rows[r] + column, runs[r].weights, s0, runs[r - 1].weights, s1, rw);
            vext_taps4_var<T, false>(rows[H] + column, runs[H - 1].weights, s1, nullptr, nullptr, rw);
        }
        Sink::put(out0, s0[0], s0[1], s0[2], s0[3]);
        Sink::put(out1, s1[0], s1[1], s1[2], s1[3]);
    }
}
template<class T>
using Kernel2 = bool (*)(const std::vector<Run<T>>&, const T* const*, int64_t, int64_t, void*, void*) noexcept;

// Wrap void kernel_2rows into bool-returning Kernel2 (always finite for non-grouped).
template<class T, class Sink, int Fixed>
bool kernel_2rows_wrap(const std::vector<Run<T>>& runs, const T* const* rows, int64_t column, int64_t count,
                       void* target0, void* target1) noexcept {
    kernel_2rows<T, Sink, Fixed>(runs, rows, column, count, target0, target1);
    return true;
}

// 2-row vertically fused grouped-4 FIR micro-step (exact SciPy signal.convolve2d / correlate2d order!).
// Evaluates 8 vectors x 2 rows = 16 accumulators with shared L1 loads (zero register spills!).
template<class T, int Dir, bool Dual, int Vecs>
SM_INLINE void fir_run_2rows(const T* x, const T* w0, typename Simd<T>::V* s0,
                             const T* w1, typename Simd<T>::V* s1, uint32_t width) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    uint32_t left = width;
    for (; left >= 4; left -= 4, x += 4 * Dir, w0 += 4, w1 += 4) {
        const V wa0 = S::load(w0);
        const V wa2 = S::N == 2 ? S::load(w0 + 2) : wa0;
        const V wb0 = Dual ? S::load(w1) : wa0;
        const V wb2 = Dual ? (S::N == 2 ? S::load(w1 + 2) : wb0) : wa2;
        for (int i = 0; i < Vecs; ++i) {
            const T* p = x + i * S::N;
            const V v1 = S::load(p + Dir);
            V g0 = S::template mul<1>(v1, wa0);
            V g1 = Dual ? S::template mul<1>(v1, wb0) : g0;
            const V v0 = S::load(p);
            g0 = S::template fma<0>(g0, v0, wa0);
            if constexpr (Dual) g1 = S::template fma<0>(g1, v0, wb0);
            const V v2 = S::load(p + 2 * Dir);
            g0 = S::template fma<2 % S::N>(g0, v2, wa2);
            if constexpr (Dual) g1 = S::template fma<2 % S::N>(g1, v2, wb2);
            const V v3 = S::load(p + 3 * Dir);
            g0 = S::template fma<3 % S::N>(g0, v3, wa2);
            if constexpr (Dual) g1 = S::template fma<3 % S::N>(g1, v3, wb2);
            s0[i] = S::add(s0[i], g0);
            if constexpr (Dual) s1[i] = S::add(s1[i], g1);
        }
    }
    if (left > 0) {
        const V wa0 = S::load(w0);
        const V wa2 = (S::N == 2 && left > 2) ? S::load(w0 + 2) : wa0;
        const V wb0 = Dual ? S::load(w1) : wa0;
        const V wb2 = Dual ? ((S::N == 2 && left > 2) ? S::load(w1 + 2) : wb0) : wa2;
        for (int i = 0; i < Vecs; ++i) {
            const T* p = x + i * S::N;
            const V v0 = S::load(p);
            s0[i] = S::template fma<0>(s0[i], v0, wa0);
            if constexpr (Dual) s1[i] = S::template fma<0>(s1[i], v0, wb0);
            if (left > 1) {
                const V v1 = S::load(p + Dir);
                s0[i] = S::template fma<1>(s0[i], v1, wa0);
                if constexpr (Dual) s1[i] = S::template fma<1>(s1[i], v1, wb0);
            }
            if (left > 2) {
                const V v2 = S::load(p + 2 * Dir);
                s0[i] = S::template fma<2 % S::N>(s0[i], v2, wa2);
                if constexpr (Dual) s1[i] = S::template fma<2 % S::N>(s1[i], v2, wb2);
            }
        }
    }
}

template<class T, class Sink, int Dir>
bool kernel_fir_2rows(const std::vector<Run<T>>& runs, const T* const* rows, int64_t column, int64_t count,
                      void* target0, void* target1) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr int64_t four = 4 * S::N;
    constexpr int64_t eight = 8 * S::N;
    auto* out0 = static_cast<typename Sink::Type*>(target0);
    auto* out1 = static_cast<typename Sink::Type*>(target1);
    const size_t H = runs.size();
    const uint32_t rw = runs[0].count;
    V invalid = S::zero();
    for (; count >= eight; count -= eight, column += eight, out0 += eight, out1 += eight) {
        V s0[8], s1[8];
        for (int i = 0; i < 8; ++i) s0[i] = s1[i] = S::zero();
        fir_run_2rows<T, Dir, false, 8>(rows[0] + column, runs[0].weights, s0, nullptr, nullptr, rw);
        for (size_t r = 1; r < H; ++r)
            fir_run_2rows<T, Dir, true, 8>(rows[r] + column, runs[r].weights, s0, runs[r - 1].weights, s1, rw);
        fir_run_2rows<T, Dir, false, 8>(rows[H] + column, runs[H - 1].weights, s1, nullptr, nullptr, rw);
        Sink::put(out0, s0[0], s0[1], s0[2], s0[3]);
        Sink::put(out0 + four, s0[4], s0[5], s0[6], s0[7]);
        Sink::put(out1, s1[0], s1[1], s1[2], s1[3]);
        Sink::put(out1 + four, s1[4], s1[5], s1[6], s1[7]);
        for (int i = 0; i < 8; ++i) {
            invalid = S::template fma<0>(invalid, s0[i], S::zero());
            invalid = S::template fma<0>(invalid, s1[i], S::zero());
        }
    }
    if (count >= four) {
        V s0[4], s1[4];
        for (int i = 0; i < 4; ++i) s0[i] = s1[i] = S::zero();
        fir_run_2rows<T, Dir, false, 4>(rows[0] + column, runs[0].weights, s0, nullptr, nullptr, rw);
        for (size_t r = 1; r < H; ++r)
            fir_run_2rows<T, Dir, true, 4>(rows[r] + column, runs[r].weights, s0, runs[r - 1].weights, s1, rw);
        fir_run_2rows<T, Dir, false, 4>(rows[H] + column, runs[H - 1].weights, s1, nullptr, nullptr, rw);
        Sink::put(out0, s0[0], s0[1], s0[2], s0[3]);
        Sink::put(out1, s1[0], s1[1], s1[2], s1[3]);
        for (int i = 0; i < 4; ++i) {
            invalid = S::template fma<0>(invalid, s0[i], S::zero());
            invalid = S::template fma<0>(invalid, s1[i], S::zero());
        }
    }
    return !S::any_nan(invalid);
}

// ---- the work -------------------------------------------------------------------
// Rows of taps with the same offsets along all axes but the last two read
// successive rows of one image: they share a ring of table entries.
struct Group {
    int64_t offset[SM_MAX_NDIM] = {};  // along those axes
    int64_t channel = 0;               // along interleaved lines
    int64_t low = 0, high = 0;         // rows reached, relative to the output's
    size_t slot = 0;                   // of its first table entry
    int64_t span() const noexcept { return high - low + 1; }
};
struct TapRow {
    uint32_t group = 0;
    int64_t row = 0;
};
struct Tile {
    int64_t begin = 0, end = 0;  // output columns
};

template<class T>
struct Stage {
    const StencilSpec* spec = nullptr;
    std::vector<T> weights;  // of all runs
    std::vector<Run<T>> runs;
    std::vector<TapRow> tap_rows;
    std::vector<Group> groups;
    std::vector<Tile> tiles;
    Kernel<T> plain = nullptr;   // sums as they are: into a tail, or a row of values to cast
    Kernel<T> into = nullptr;    // whole blocks into the target; null when the target takes a cast
    Kernel2<T> plain2 = nullptr; // 2-row vertically fused kernels (when consecutive 2-D stencil)
    Kernel2<T> into2 = nullptr;
    bool two_rows = false;
    bool two_rows_rev = false; // true for grouped Dir == -1 (convolve2d)
    RowOps in, out;
    bool grouped = false;
    const uint8_t* source = nullptr;
    uint8_t* target = nullptr;
    int64_t in_columns = 0, in_rows = 1, columns = 0, rows = 1;
    int64_t lines = 1;                  // interleaved in a row
    uint32_t channel_mode = 0;          // the boundary from line to line
    int64_t stride[SM_MAX_NDIM] = {};   // of the input, in elements
    int64_t least = 0, most = 0;        // first and last column the taps reach, relative to the output's
    int64_t widest = 0;                 // tile
    size_t entries = 0;                 // of the table
    int64_t prefetch_rows = 0;
};
constexpr int64_t most_interleaved = 16;
template<class T> constexpr int64_t unit = 4 * Simd<T>::N;  // outputs a kernel makes at once
template<class T> constexpr int64_t whole_units(int64_t n) noexcept { return n - n % unit<T>; }

template<class T>
class Lane {
public:
    explicit Lane(const Stage<T>& stage)
        : st_(stage), pitch_(room(stage.widest + stage.most - stage.least + 2 * (stage.lines - 1) + unit<T>)) {
        using cpu::Workspace;
        const size_t values = static_cast<size_t>(st_.widest + unit<T>) * (st_.two_rows ? 2 : 1);
        const size_t copies = st_.entries * pitch_;
        const size_t ptr_slots = std::max(st_.runs.size() + 1, st_.entries);
        workspace_ = std::make_unique<Workspace>(Workspace::room(copies) + Workspace::room(pitch_) +
                                                 Workspace::room(values) + Workspace::room(st_.entries) +
                                                 Workspace::room(ptr_slots));
        copies_ = reinterpret_cast<T*>(workspace_->carve(copies));
        constant_ = reinterpret_cast<T*>(workspace_->carve(pitch_));
        values_ = reinterpret_cast<T*>(workspace_->carve(values));
        table_ = reinterpret_cast<const T**>(workspace_->carve(st_.entries));
        starts_ = reinterpret_cast<const T**>(workspace_->carve(ptr_slots));
        std::fill_n(constant_, pitch_ * sizeof(double) / sizeof(T), static_cast<T>(st_.spec->cval_real));
    }
    void run(uint64_t section, int64_t y0, int64_t y1, size_t k0, size_t k1) {
        place(section);
        for (size_t k = k0; k < k1; ++k) run(section, y0, y1, st_.tiles[k]);
    }

private:
    // Doubles that hold n elements of T.
    static size_t room(int64_t n) noexcept {
        return (static_cast<size_t>(n) * sizeof(T) + sizeof(double) - 1) / sizeof(double);
    }
    // The images the groups read for a section of the output: null outside a constant boundary.
    void place(uint64_t section) {
        const StencilSpec& spec = *st_.spec;
        const uint32_t ndim = spec.out_shape.ndim;
        int64_t at[SM_MAX_NDIM] = {};
        for (int32_t d = static_cast<int32_t>(ndim) - 3; d >= 0; --d) {
            at[d] = static_cast<int64_t>(section % spec.out_shape.dims[d]);
            section /= spec.out_shape.dims[d];
        }
        images_.resize(st_.groups.size());
        for (size_t g = 0; g < images_.size(); ++g) {
            const uint8_t* image = st_.source;
            for (uint32_t d = 0; image && d + 2 < ndim; ++d) {
                const int64_t q = extend(at[d] + st_.groups[g].offset[d], static_cast<int64_t>(spec.in_shape.dims[d]),
                                         spec.mode[d]);
                image = q < 0 ? nullptr : image + static_cast<size_t>(q * st_.stride[d]) * st_.in.size;
            }
            images_[g] = image;
        }
    }
    const uint8_t* source_row(size_t group, int64_t position) const {
        const uint32_t ndim = st_.spec->out_shape.ndim;
        const uint8_t* image = images_[group];
        if (!image || ndim < 2) return image;
        const int64_t y = extend(position, st_.in_rows, st_.spec->mode[ndim - 2]);
        return y < 0 ? nullptr : image + static_cast<size_t>(y * st_.in_columns) * st_.in.size;
    }
    void convert(const uint8_t* row, T* out, int64_t n) const {
        if constexpr (std::is_same_v<T, double>) {
            st_.in.load(row, out, static_cast<size_t>(n));
        } else if (st_.spec->in_dtype == SM_FLOAT32) {
            std::memcpy(out, row, static_cast<size_t>(n) * sizeof(T));
        } else {
            double values[64];
            for (int64_t i = 0; i < n; i += 64) {
                const size_t count = static_cast<size_t>(std::min<int64_t>(64, n - i));
                st_.in.load(row + static_cast<size_t>(i) * st_.in.size, values, count);
                for (size_t j = 0; j < count; ++j) out[static_cast<size_t>(i) + j] = static_cast<T>(values[j]);
            }
        }
        // The signal functions take a bool as 0 or 1, ndimage as the byte it is.
        if (st_.grouped && st_.spec->in_dtype == SM_BOOL)
            for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(out[i] != T{0});
    }
    // Input columns [from, to), extended, then zeros for the columns a last block reads too many.
    void copy_row(const uint8_t* row, int64_t from, int64_t to, T* out) const {
        const uint32_t mode = st_.spec->mode[st_.spec->out_shape.ndim - 1];
        const int64_t lines = st_.lines;
        const auto outside = [&](int64_t position) {
            const int64_t at = position >= 0 ? position / lines : (position + 1) / lines - 1;
            const int64_t x = extend(at, st_.in_columns / lines, mode);
            if (x < 0) *out++ = constant_[0];
            else convert(row + static_cast<size_t>(x * lines + (position - at * lines)) * st_.in.size, out++, 1);
        };
        for (; from < std::min<int64_t>(to, 0); ++from) outside(from);
        const int64_t inside = std::min(to, st_.in_columns);
        if (from < inside) {
            convert(row + static_cast<size_t>(from) * st_.in.size, out, inside - from);
            out += inside - from;
            from = inside;
        }
        for (; from < to; ++from) outside(from);
        std::fill_n(out, unit<T>, T{0});
    }
    // Every line of a copied row replaced by the one `channel` places on.
    void shift_channels(T* values, int64_t count, int64_t channel) const {
        T held[most_interleaved + 1];
        size_t from[most_interleaved];
        const size_t lines = static_cast<size_t>(st_.lines);
        held[lines] = constant_[0];
        for (size_t c = 0; c < lines; ++c) {
            const int64_t x = extend(static_cast<int64_t>(c) + channel, st_.lines, st_.channel_mode);
            from[c] = x < 0 ? lines : static_cast<size_t>(x);
        }
        for (T* const end = values + count; values < end; values += lines) {
            for (size_t c = 0; c < lines; ++c) held[c] = values[c];
            for (size_t c = 0; c < lines; ++c) values[c] = held[from[c]];
        }
    }
    void run(uint64_t section, int64_t y0, int64_t y1, const Tile& tile) {
        int64_t from = tile.begin + st_.least, to = tile.end + st_.most;
        if (st_.lines > 1) {  // no line's place in the row alone
            const int64_t lines = st_.lines;
            from = (from >= 0 ? from / lines : (from + 1) / lines - 1) * lines;
            to = (to >= 0 ? (to + lines - 1) / lines : to / lines) * lines;
        }
        const int64_t count = tile.end - tile.begin;
        const bool direct_in =
            ((std::is_same_v<T, double> && st_.spec->in_dtype == SM_FLOAT64) ||
             (std::is_same_v<T, float> && st_.spec->in_dtype == SM_FLOAT32)) &&
            from >= 0 && to + unit<T> <= st_.in_columns && st_.lines == 1;
        const int64_t extra = st_.two_rows ? 1 : 0;
        // Entry of extension row `position` of a group: column 0 of that row.
        const auto entry = [&](size_t g, int64_t position) {
            const int64_t span = st_.groups[g].span() + extra;
            const int64_t m = position % span;
            return st_.groups[g].slot + static_cast<size_t>(m < 0 ? m + span : m);
        };
        const auto fill = [&](size_t g, int64_t position) {
            const size_t slot = entry(g, position);
            const uint8_t* row = source_row(g, position);
            if (!row) {
                table_[slot] = constant_ - from;
                return;
            }
            if (st_.prefetch_rows && position >= 0 && position + st_.prefetch_rows < st_.in_rows) {
                const int64_t left = std::max<int64_t>(from, 0), right = std::min(to, st_.in_columns);
                if (left < right)
                    cpu::prefetch(images_[g] + static_cast<size_t>((position + st_.prefetch_rows) * st_.in_columns + left) *
                                                   st_.in.size, static_cast<size_t>(right - left) * st_.in.size);
            }
            if (direct_in && st_.groups[g].channel == 0) {
                table_[slot] = reinterpret_cast<const T*>(row);
                return;
            }
            T* copy = reinterpret_cast<T*>(reinterpret_cast<double*>(copies_) + slot * pitch_);
            copy_row(row, from, to, copy);
            if (const int64_t channel = st_.groups[g].channel) shift_channels(copy, to - from, channel);
            table_[slot] = copy - from;
        };
        for (size_t g = 0; g < st_.groups.size(); ++g)
            for (int64_t dy = st_.groups[g].low; dy < st_.groups[g].high; ++dy) fill(g, y0 + dy);
        const size_t out_row_bytes = static_cast<size_t>(st_.columns) * st_.out.size;
        uint8_t* out = st_.target + (static_cast<size_t>(section) * static_cast<size_t>(st_.rows) +
                                     static_cast<size_t>(y0)) * out_row_bytes +
                       static_cast<size_t>(tile.begin) * st_.out.size;
        const size_t val_stride = static_cast<size_t>(st_.widest + unit<T>);
        int64_t y = y0;
        if (st_.two_rows) {
            const int64_t col_off = st_.runs[0].column;
            const int64_t g_low = st_.groups[0].low, g_high = st_.groups[0].high;
            const size_t H = st_.runs.size();
            for (; y + 1 < y1; y += 2, out += 2 * out_row_bytes) {
                fill(0, y + g_high);
                fill(0, y + g_high + 1);
                if (st_.two_rows_rev) {
                    for (size_t r = 0; r <= H; ++r)
                        starts_[r] = table_[entry(0, y + 1 + g_high - static_cast<int64_t>(r))] + col_off;
                } else {
                    for (size_t r = 0; r <= H; ++r)
                        starts_[r] = table_[entry(0, y + g_low + static_cast<int64_t>(r))] + col_off;
                }
                uint8_t* out1 = out + out_row_bytes;
                uint8_t* dst_a = st_.two_rows_rev ? out1 : out;
                uint8_t* dst_b = st_.two_rows_rev ? out : out1;
                bool finite = true;
                if (st_.into2) {
                    const int64_t whole = whole_units<T>(count);
                    if (whole) finite = st_.into2(st_.runs, starts_, tile.begin, whole, dst_a, dst_b);
                    if (whole < count) {
                        finite &= st_.plain2(st_.runs, starts_, tile.begin + whole, unit<T>, values_, values_ + val_stride);
                        store_from(values_, dst_a + static_cast<size_t>(whole) * st_.out.size, count - whole);
                        store_from(values_ + val_stride, dst_b + static_cast<size_t>(whole) * st_.out.size, count - whole);
                    }
                } else {
                    const int64_t padded = whole_units<T>(count + unit<T> - 1);
                    finite = st_.plain2(st_.runs, starts_, tile.begin, padded, values_, values_ + val_stride);
                    store_from(values_, dst_a, count);
                    store_from(values_ + val_stride, dst_b, count);
                }
                if (!finite) throw Error(SM_ENOTSUP, "strict FIR delegates nonfinite results to SciPy");
            }
        }
        for (; y < y1; ++y, out += out_row_bytes) {
            for (size_t g = 0; g < st_.groups.size(); ++g) fill(g, y + st_.groups[g].high);
            for (size_t r = 0; r < st_.runs.size(); ++r) {
                const Run<T>& run = st_.runs[r];
                const TapRow& taps = st_.tap_rows[run.row];
                starts_[r] = table_[entry(taps.group, y + taps.row)] + run.column;
            }
            bool finite = true;
            if (st_.into) {
                const int64_t whole = whole_units<T>(count);
                if (whole) finite = st_.into(st_.runs, starts_, tile.begin, whole, out);
                if (whole < count) {
                    finite &= st_.plain(st_.runs, starts_, tile.begin + whole, unit<T>, values_);
                    store_from(values_, out + static_cast<size_t>(whole) * st_.out.size, count - whole);
                }
            } else {
                finite = st_.plain(st_.runs, starts_, tile.begin, whole_units<T>(count + unit<T> - 1), values_);
                store_from(values_, out, count);
            }
            if (!finite) throw Error(SM_ENOTSUP, "strict FIR delegates nonfinite results to SciPy");
        }
    }
    void store_from(const T* vals, uint8_t* out, int64_t count) const {
        if constexpr (std::is_same_v<T, double>) st_.out.store(vals, out, static_cast<size_t>(count));
        else std::memcpy(out, vals, static_cast<size_t>(count) * sizeof(T));
    }

    const Stage<T>& st_;
    const size_t pitch_;  // doubles per copied row
    std::unique_ptr<cpu::Workspace> workspace_;
    T* copies_ = nullptr;
    T* constant_ = nullptr;
    T* values_ = nullptr;
    const T** table_ = nullptr;
    const T** starts_ = nullptr;
    std::vector<const uint8_t*> images_;
};

// Lanes: one per so many taps times outputs.
constexpr uint64_t min_work_per_lane = uint64_t{1} << 17;

template<class T, bool Grouped, int Dir, int Fixed>
void set_kernels(Stage<T>& st, uint32_t out_dtype, bool stream) {
    constexpr int KFixed = Fixed <= 7 ? Fixed : 0;
    if constexpr (std::is_same_v<T, double>) {
        st.plain = &kernel<T, cpu::Doubles, Grouped, Dir, KFixed>;
        if (out_dtype == SM_FLOAT64)
            st.into = stream ? &kernel<T, cpu::DoublesStreamed, Grouped, Dir, KFixed> : st.plain;
        if constexpr (!Grouped)
            if (out_dtype == SM_FLOAT32)
                st.into = stream ? &kernel<T, cpu::FloatsStreamed, Grouped, Dir, KFixed>
                                 : &kernel<T, cpu::Floats, Grouped, Dir, KFixed>;
        if constexpr (!Grouped && Dir == 1) {
            st.plain2 = &kernel_2rows_wrap<T, cpu::Doubles, Fixed>;
            if (out_dtype == SM_FLOAT64)
                st.into2 = stream ? &kernel_2rows_wrap<T, cpu::DoublesStreamed, Fixed> : st.plain2;
            else if (out_dtype == SM_FLOAT32)
                st.into2 = stream ? &kernel_2rows_wrap<T, cpu::FloatsStreamed, Fixed> : &kernel_2rows_wrap<T, cpu::Floats, Fixed>;
        } else if constexpr (Grouped) {
            st.plain2 = &kernel_fir_2rows<T, cpu::Doubles, Dir>;
            if (out_dtype == SM_FLOAT64)
                st.into2 = stream ? &kernel_fir_2rows<T, cpu::DoublesStreamed, Dir> : st.plain2;
        }
    } else {
        st.plain = &kernel<T, FloatRow, Grouped, Dir, KFixed>;
        st.into = stream ? &kernel<T, FloatRowStreamed, Grouped, Dir, KFixed> : st.plain;
        if constexpr (!Grouped && Dir == 1) {
            st.plain2 = &kernel_2rows_wrap<T, FloatRow, Fixed>;
            st.into2 = stream ? &kernel_2rows_wrap<T, FloatRowStreamed, Fixed> : st.plain2;
        } else if constexpr (Grouped) {
            st.plain2 = &kernel_fir_2rows<T, FloatRow, Dir>;
            st.into2 = stream ? &kernel_fir_2rows<T, FloatRowStreamed, Dir> : st.plain2;
        }
    }
}
template<class T, bool Grouped, int Dir>
void choose_kernels(Stage<T>& st, uint32_t out_dtype, bool stream) {
    uint32_t taps = st.runs[0].count;
    for (const Run<T>& run : st.runs)
        if (run.count != taps) taps = 0;
    switch (taps) {
    case 1: return set_kernels<T, Grouped, Dir, 1>(st, out_dtype, stream);
    case 3: return set_kernels<T, Grouped, Dir, 3>(st, out_dtype, stream);
    case 5: return set_kernels<T, Grouped, Dir, 5>(st, out_dtype, stream);
    case 7: return set_kernels<T, Grouped, Dir, 7>(st, out_dtype, stream);
    case 9: return set_kernels<T, Grouped, Dir, 9>(st, out_dtype, stream);
    default: return set_kernels<T, Grouped, Dir, 0>(st, out_dtype, stream);
    }
}

// The taps' runs are in place: the rest of the stage, and the sweep.
template<class T>
bool run_stage(Stage<T>& st, const StencilSpec& spec, const void* input, void* output, void (*enter_lane)(),
               uint64_t row_begin = 0, uint64_t row_end = UINT64_MAX) {
    const uint32_t ndim = spec.out_shape.ndim;
    st.spec = &spec;
    st.source = static_cast<const uint8_t*>(input);
    st.target = static_cast<uint8_t*>(output);
    st.in = cpu::ops_of<true>(spec.in_dtype);
    st.out = cpu::ops_of<true>(spec.out_dtype);
    st.in_columns = static_cast<int64_t>(spec.in_shape.dims[ndim - 1]);
    st.columns = static_cast<int64_t>(spec.out_shape.dims[ndim - 1]);
    if (ndim > 1) {
        st.in_rows = static_cast<int64_t>(spec.in_shape.dims[ndim - 2]);
        st.rows = static_cast<int64_t>(spec.out_shape.dims[ndim - 2]);
    }
    st.stride[ndim - 1] = 1;
    for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d)
        st.stride[d] = st.stride[d + 1] * static_cast<int64_t>(spec.in_shape.dims[d + 1]);
    const bool can_two_rows =
        st.plain2 && st.groups.size() == 1 && st.lines == 1 &&
        st.runs.size() >= 2 && static_cast<int64_t>(st.runs.size()) == st.groups[0].span() &&
        st.rows >= 2;
    if (can_two_rows) {
        bool ok_fwd = true, ok_rev = st.grouped;
        const int64_t col0 = st.runs[0].column;
        const int64_t low0 = st.groups[0].low, high0 = st.groups[0].high;
        const uint32_t cnt0 = st.runs[0].count;
        for (size_t r = 0; r < st.runs.size(); ++r) {
            if (st.runs[r].row != r || st.runs[r].column != col0 || st.runs[r].count != cnt0 ||
                st.tap_rows[r].group != 0) {
                ok_fwd = ok_rev = false;
                break;
            }
            if (st.tap_rows[r].row != low0 + static_cast<int64_t>(r)) ok_fwd = false;
            if (st.tap_rows[r].row != high0 - static_cast<int64_t>(r)) ok_rev = false;
        }
        st.two_rows = ok_fwd || ok_rev;
        st.two_rows_rev = !ok_fwd && ok_rev;
    }
    const size_t extra_slot = st.two_rows ? 1 : 0;
    for (Group& group : st.groups) {
        group.slot = st.entries;
        st.entries += static_cast<size_t>(group.span()) + extra_slot;
    }

    // Tiles whose rows stay in the L1 cache, of a width that all blocks of the kernels divide.
    constexpr int64_t step = 96;
    constexpr int64_t budget = (96 << 10) / static_cast<int64_t>(sizeof(T));
    const int64_t tile = std::clamp<int64_t>(budget / static_cast<int64_t>(st.entries) / step * step, step, 960);
    // One tile for a remainder of up to half a tile more.
    for (int64_t begin = 0; begin < st.columns;) {
        const int64_t left = st.columns - begin, end = left <= tile + tile / 2 ? st.columns : begin + tile;
        st.tiles.push_back({begin, end});
        st.widest = std::max(st.widest, end - begin);
        begin = end;
    }
    if (st.entries * static_cast<size_t>(st.widest + st.most - st.least) > size_t{1} << 27) return false;
    st.prefetch_rows = cpu::rows_ahead(st.widest * static_cast<int64_t>(st.in.size));

    const uint64_t r0 = row_end == UINT64_MAX ? 0 : row_begin;
    const uint64_t r1 = row_end == UINT64_MAX ? static_cast<uint64_t>(st.rows) : std::min<uint64_t>(row_end, static_cast<uint64_t>(st.rows));
    if (r0 >= r1) return true;
    const uint64_t sections = spec.out_shape.elements / static_cast<uint64_t>(st.rows) / static_cast<uint64_t>(st.columns);
    uint64_t work = 0, taps = 0;
    for (const Run<T>& run : st.runs) taps += run.count;
    if (sm_checked_mul(sections * (r1 - r0) * static_cast<uint64_t>(st.columns), taps, &work) != SM_OK) work = UINT64_MAX;
    const unsigned lanes =
        static_cast<unsigned>(std::clamp<uint64_t>(work / min_work_per_lane, 1, parallel::hardware_lanes()));
    cpu::Grid grid;
    grid.rows = r1 - r0;
    grid.columns = st.columns;
    grid.sections = sections;
    grid.tiles = st.tiles.size();
    grid.operations = taps;
    grid.neighbours = st.entries > st.groups.size();
    cpu::Schedule schedule(grid, lanes);
    parallel::run_lanes(lanes, [&](unsigned) {
        if (enter_lane) enter_lane();
        Lane<T> lane(st);
        for (cpu::Schedule::Block block; schedule.next(block);) {
            for (uint64_t at = block.begin; at < block.end;) {
                const uint64_t row = at % grid.rows, last = std::min(row + (block.end - at), grid.rows);
                lane.run(at / grid.rows, static_cast<int64_t>(r0 + row), static_cast<int64_t>(r0 + last), block.k0, block.k1);
                at += last - row;
            }
        }
    });
    return true;
}

template<class T>
bool run_taps(const StencilSpec& spec, const TapTable& table, const void* input, void* output,
              uint64_t row_begin = 0, uint64_t row_end = UINT64_MAX) {
    Stage<T> st;
    StencilSpec view = spec;  // the arrays as the lanes see them
    const uint32_t last = spec.out_shape.ndim - 1;
    const uint64_t lines = spec.in_shape.dims[last];
    const bool interleaved = last > 0 && lines <= most_interleaved && spec.out_shape.dims[last] == lines;
    if (interleaved) {
        st.lines = static_cast<int64_t>(lines);
        st.channel_mode = spec.mode[last];
        for (array::Shape* shape : {&view.in_shape, &view.out_shape}) {
            shape->dims[last - 1] *= lines;
            --shape->ndim;
        }
    }
    const uint32_t ndim = view.out_shape.ndim;
    const size_t count = table.taps.size();
    st.weights.assign(count + 4, T{0});
    const auto column_of = [&](const Tap& tap) { return tap.coord[ndim - 1] * st.lines; };
    st.least = st.most = column_of(table.taps[0]);
    // Where rows of taps with the same offsets as `tap`, but for the channel, begin.
    size_t first_group = 0, first_row = 0;
    for (size_t k = 0; k < count; ++k) {
        const Tap& tap = table.taps[k];
        if constexpr (std::is_same_v<T, double>) st.weights[k] = tap.weight_re_f64;
        else st.weights[k] = tap.weight_re_f32;
        const int64_t column = column_of(tap), channel = interleaved ? tap.coord[last] : 0;
        const int64_t row = ndim > 1 ? tap.coord[ndim - 2] : 0;
        st.least = std::min(st.least, column);
        st.most = std::max(st.most, column);
        // Taps are in raster order, so rows of one group follow each other.
        const Tap& before = table.taps[k ? k - 1 : 0];
        if (ndim > 2 && !std::equal(tap.coord, tap.coord + (ndim - 2), before.coord)) first_group = st.groups.size();
        if (ndim > 1 && !std::equal(tap.coord, tap.coord + (ndim - 1), before.coord)) first_row = st.tap_rows.size();
        size_t g = first_group;
        while (g < st.groups.size() && st.groups[g].channel != channel) ++g;
        if (g == st.groups.size()) {
            Group group;
            for (uint32_t d = 0; d + 2 < ndim; ++d) group.offset[d] = tap.coord[d];
            group.channel = channel;
            group.low = row;
            st.groups.push_back(group);
        }
        st.groups[g].high = row;
        size_t r = first_row;
        while (r < st.tap_rows.size() && st.tap_rows[r].group != g) ++r;
        if (r == st.tap_rows.size()) st.tap_rows.push_back({static_cast<uint32_t>(g), row});
        if (!st.runs.empty() && st.runs.back().row == r && st.lines == 1 &&
            column == st.runs.back().column + st.runs.back().count)
            ++st.runs.back().count;
        else st.runs.push_back({&st.weights[k], 1, static_cast<uint32_t>(r), column});
    }
    // Taps that read every row at one place share nothing. When each output row
    // also needs new rows from many images, the general engine, which reads long
    // rows in place, is ahead of tiles of copies; but it converts integers slowly.
    if (st.runs.size() == count && !interleaved && st.groups.size() >= 7 && view.in_shape.dims[ndim - 1] >= 64 &&
        array::is_float(spec.in_dtype))
        return false;
    const bool stream = spec.out_shape.elements * array::dtype_size(spec.out_dtype) >= cpu::least_streamed;
    choose_kernels<T, false, 1>(st, spec.out_dtype, stream);
    return run_stage(st, view, input, output, nullptr, row_begin, row_end);
}
// ---- Bounded float32 NEON exact-rounding engine for 2-D u8/i8 strict dense ----
struct ByteDenseRun {
    const float* wf = nullptr;
    uint32_t count = 0;
    int64_t dy = 0;
    int64_t dx = 0;
};

template<class InT, class OutT>
[[gnu::noinline]] void fix_byte_dense_masked(const TapTable& table, const float* const* row_ptrs,
                                             int64_t row_base, int64_t col_base, uint32_t mask,
                                             OutT* dst) noexcept {
    while (mask) {
        const unsigned m = static_cast<unsigned>(__builtin_ctz(mask));
        mask &= mask - 1u;
        const int64_t col = col_base + static_cast<int64_t>(m);
        double acc = 0.0;
        for (const Tap& tap : table.taps) {
            const float* rp = row_ptrs[tap.coord[0] - row_base];
            acc = __builtin_fma(static_cast<double>(rp[col + tap.coord[1]]), tap.weight_re_f64, acc);
        }
        dst[m] = array::cast_double_ndimage<OutT>(acc, /*dense_safe=*/true);
    }
}

template<class InT, class OutT>
[[gnu::noinline]] void fix_byte_dense_block(const TapTable& table, const float* const* row_ptrs,
                                            int64_t row_base, int64_t col_base, int64_t n_cols,
                                            OutT* dst) noexcept {
    for (int64_t m = 0; m < n_cols; ++m) {
        const int64_t col = col_base + m;
        double acc = 0.0;
        for (const Tap& tap : table.taps) {
            const float* rp = row_ptrs[tap.coord[0] - row_base];
            acc = __builtin_fma(static_cast<double>(rp[col + tap.coord[1]]), tap.weight_re_f64, acc);
        }
        dst[m] = array::cast_double_ndimage<OutT>(acc, /*dense_safe=*/true);
    }
}

// Convert 4 float32x4_t sums -> 16 packed bytes + 16-bit doubtful-pixel bitmask (in GPR, 0 vector regs live).
SM_INLINE uint32_t pack_byte_16(const float32x4_t* s, float32x4_t vmargin, float32x4_t vlim,
                                uint8x16_t bits_w, uint8x16_t& packed_out) noexcept {
    const int32x4_t lo0 = vcvtq_s32_f32(vsubq_f32(s[0], vmargin));
    const int32x4_t hi0 = vcvtq_s32_f32(vaddq_f32(s[0], vmargin));
    const uint32x4_t b0 = vornq_u32(vcgtq_f32(vabsq_f32(s[0]), vlim), vceqq_s32(lo0, hi0));
    const int32x4_t lo1 = vcvtq_s32_f32(vsubq_f32(s[1], vmargin));
    const int32x4_t hi1 = vcvtq_s32_f32(vaddq_f32(s[1], vmargin));
    const uint32x4_t b1 = vornq_u32(vcgtq_f32(vabsq_f32(s[1]), vlim), vceqq_s32(lo1, hi1));
    const int32x4_t lo2 = vcvtq_s32_f32(vsubq_f32(s[2], vmargin));
    const int32x4_t hi2 = vcvtq_s32_f32(vaddq_f32(s[2], vmargin));
    const uint32x4_t b2 = vornq_u32(vcgtq_f32(vabsq_f32(s[2]), vlim), vceqq_s32(lo2, hi2));
    const int32x4_t lo3 = vcvtq_s32_f32(vsubq_f32(s[3], vmargin));
    const int32x4_t hi3 = vcvtq_s32_f32(vaddq_f32(s[3], vmargin));
    const uint32x4_t b3 = vornq_u32(vcgtq_f32(vabsq_f32(s[3]), vlim), vceqq_s32(lo3, hi3));

    const int16x8_t p0 = vuzp1q_s16(vreinterpretq_s16_s32(lo0), vreinterpretq_s16_s32(lo1));
    const int16x8_t p1 = vuzp1q_s16(vreinterpretq_s16_s32(lo2), vreinterpretq_s16_s32(lo3));
    packed_out = vuzp1q_u8(vreinterpretq_u8_s16(p0), vreinterpretq_u8_s16(p1));

    const uint16x8_t m0 = vuzp1q_u16(vreinterpretq_u16_u32(b0), vreinterpretq_u16_u32(b1));
    const uint16x8_t m1 = vuzp1q_u16(vreinterpretq_u16_u32(b2), vreinterpretq_u16_u32(b3));
    const uint8x16_t mb = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1)), bits_w);
    return static_cast<uint32_t>(vaddv_u8(vget_low_u8(mb))) | (static_cast<uint32_t>(vaddv_u8(vget_high_u8(mb))) << 8);
}

template<class OutT, bool Stream>
SM_INLINE uint32_t pack_store_byte_32(OutT* dst, const float32x4_t* s, float32x4_t vmargin, float32x4_t vlim,
                                      uint8x16_t bits_w) noexcept {
    uint8x16_t p0, p1;
    const uint32_t m0 = pack_byte_16(s,     vmargin, vlim, bits_w, p0);
    const uint32_t m1 = pack_byte_16(s + 4, vmargin, vlim, bits_w, p1);
    if constexpr (Stream) cpu::stream_pair(dst, vreinterpretq_f64_u8(p0), vreinterpretq_f64_u8(p1));
    else {
        vst1q_u8(reinterpret_cast<uint8_t*>(dst), p0);
        vst1q_u8(reinterpret_cast<uint8_t*>(dst) + 16, p1);
    }
    return m0 | (m1 << 16);
}

template<class OutT>
SM_INLINE uint32_t pack_store_byte_16(OutT* dst, const float32x4_t* s, float32x4_t vmargin, float32x4_t vlim,
                                      uint8x16_t bits_w) noexcept {
    uint8x16_t p0;
    const uint32_t m0 = pack_byte_16(s, vmargin, vlim, bits_w, p0);
    vst1q_u8(reinterpret_cast<uint8_t*>(dst), p0);
    return m0;
}

// Standalone zero-spill 2-row bounded float32 kernel for strict u8/i8 dense correlation.
template<class InT, class OutT, int Fixed, bool Stream>
void byte_dense_kernel_2rows(const TapTable& table, const std::vector<ByteDenseRun>& runs,
                             const float* const* rows, int64_t low_y, int64_t col, int64_t count,
                             float margin, OutT* o0, OutT* o1) noexcept {
    alignas(16) static constexpr uint8_t kBits[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    const size_t H = runs.size();
    const int64_t dx0 = runs[0].dx;
    const uint32_t rw = runs[0].count;
    for (; count >= 32; count -= 32, col += 32, o0 += 32, o1 += 32) {
        const float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t s0[8] = {z, z, z, z, z, z, z, z};
        float32x4_t s1[8] = {z, z, z, z, z, z, z, z};
        if constexpr (Fixed > 0) {
            vext_taps8<float, Fixed, false>(rows[0] + col + dx0, runs[0].wf, s0, nullptr, nullptr);
            for (size_t r = 1; r < H; ++r)
                vext_taps8<float, Fixed, true>(rows[r] + col + dx0, runs[r].wf, s0, runs[r - 1].wf, s1);
            vext_taps8<float, Fixed, false>(rows[H] + col + dx0, runs[H - 1].wf, s1, nullptr, nullptr);
        } else {
            vext_taps8_var<float, false>(rows[0] + col + dx0, runs[0].wf, s0, nullptr, nullptr, rw);
            for (size_t r = 1; r < H; ++r)
                vext_taps8_var<float, true>(rows[r] + col + dx0, runs[r].wf, s0, runs[r - 1].wf, s1, rw);
            vext_taps8_var<float, false>(rows[H] + col + dx0, runs[H - 1].wf, s1, nullptr, nullptr, rw);
        }
        const float32x4_t vmargin = vdupq_n_f32(margin), vlim = vdupq_n_f32(1e7f);
        const uint8x16_t bits_w = vld1q_u8(kBits);
        const uint32_t m0 = pack_store_byte_32<OutT, Stream>(o0, s0, vmargin, vlim, bits_w);
        const uint32_t m1 = pack_store_byte_32<OutT, Stream>(o1, s1, vmargin, vlim, bits_w);
        if ((m0 | m1) != 0u) [[unlikely]] {
            if (m0) fix_byte_dense_masked<InT, OutT>(table, rows, low_y, col, m0, o0);
            if (m1) fix_byte_dense_masked<InT, OutT>(table, rows + 1, low_y, col, m1, o1);
        }
    }
    if (count >= 16) {
        const float32x4_t z = vdupq_n_f32(0.0f);
        float32x4_t s0[4] = {z, z, z, z};
        float32x4_t s1[4] = {z, z, z, z};
        if constexpr (Fixed > 0) {
            vext_taps4<float, Fixed, false>(rows[0] + col + dx0, runs[0].wf, s0, nullptr, nullptr);
            for (size_t r = 1; r < H; ++r)
                vext_taps4<float, Fixed, true>(rows[r] + col + dx0, runs[r].wf, s0, runs[r - 1].wf, s1);
            vext_taps4<float, Fixed, false>(rows[H] + col + dx0, runs[H - 1].wf, s1, nullptr, nullptr);
        } else {
            vext_taps4_var<float, false>(rows[0] + col + dx0, runs[0].wf, s0, nullptr, nullptr, rw);
            for (size_t r = 1; r < H; ++r)
                vext_taps4_var<float, true>(rows[r] + col + dx0, runs[r].wf, s0, runs[r - 1].wf, s1, rw);
            vext_taps4_var<float, false>(rows[H] + col + dx0, runs[H - 1].wf, s1, nullptr, nullptr, rw);
        }
        const float32x4_t vmargin = vdupq_n_f32(margin), vlim = vdupq_n_f32(1e7f);
        const uint8x16_t bits_w = vld1q_u8(kBits);
        const uint32_t m0 = pack_store_byte_16<OutT>(o0, s0, vmargin, vlim, bits_w);
        const uint32_t m1 = pack_store_byte_16<OutT>(o1, s1, vmargin, vlim, bits_w);
        if ((m0 | m1) != 0u) [[unlikely]] {
            if (m0) fix_byte_dense_masked<InT, OutT>(table, rows, low_y, col, m0, o0);
            if (m1) fix_byte_dense_masked<InT, OutT>(table, rows + 1, low_y, col, m1, o1);
        }
    }
}

template<class InT>
SM_INLINE void load_u8i8_to_f32(const uint8_t* raw, float* dst, size_t n) noexcept {
    const InT* in = reinterpret_cast<const InT*>(raw);
    size_t i = 0;
    if constexpr (std::is_same_v<InT, uint8_t>) {
        for (; i + 32 <= n; i += 32) {
            const auto p = cpu::stream_load<uint8x16_t>(in + i);
            const uint16x8_t a0 = vmovl_u8(vget_low_u8(p.a)), a1 = vmovl_high_u8(p.a);
            const uint16x8_t b0 = vmovl_u8(vget_low_u8(p.b)), b1 = vmovl_high_u8(p.b);
            vst1q_f32(dst + i,      vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0))));
            vst1q_f32(dst + i + 4,  vcvtq_f32_u32(vmovl_high_u16(a0)));
            vst1q_f32(dst + i + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(a1))));
            vst1q_f32(dst + i + 12, vcvtq_f32_u32(vmovl_high_u16(a1)));
            vst1q_f32(dst + i + 16, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b0))));
            vst1q_f32(dst + i + 20, vcvtq_f32_u32(vmovl_high_u16(b0)));
            vst1q_f32(dst + i + 24, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b1))));
            vst1q_f32(dst + i + 28, vcvtq_f32_u32(vmovl_high_u16(b1)));
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const auto p = cpu::stream_load<int8x16_t>(in + i);
            const int16x8_t a0 = vmovl_s8(vget_low_s8(p.a)), a1 = vmovl_high_s8(p.a);
            const int16x8_t b0 = vmovl_s8(vget_low_s8(p.b)), b1 = vmovl_high_s8(p.b);
            vst1q_f32(dst + i,      vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))));
            vst1q_f32(dst + i + 4,  vcvtq_f32_s32(vmovl_high_s16(a0)));
            vst1q_f32(dst + i + 8,  vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))));
            vst1q_f32(dst + i + 12, vcvtq_f32_s32(vmovl_high_s16(a1)));
            vst1q_f32(dst + i + 16, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))));
            vst1q_f32(dst + i + 20, vcvtq_f32_s32(vmovl_high_s16(b0)));
            vst1q_f32(dst + i + 24, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))));
            vst1q_f32(dst + i + 28, vcvtq_f32_s32(vmovl_high_s16(b1)));
        }
    }
    for (; i < n; ++i) dst[i] = static_cast<float>(in[i]);
}

template<class InT, class OutT>
bool run_byte_dense_strict_impl(const StencilSpec& spec, const TapTable& table, const void* input, void* output,
                                uint64_t row_begin = 0, uint64_t row_end = UINT64_MAX) {
    const int64_t H = static_cast<int64_t>(spec.out_shape.dims[0]);
    const int64_t W = static_cast<int64_t>(spec.out_shape.dims[1]);
    const int64_t in_H = static_cast<int64_t>(spec.in_shape.dims[0]);
    const int64_t in_W = static_cast<int64_t>(spec.in_shape.dims[1]);
    if (H < 4 || W < 32) return false;
    const uint64_t r0 = row_end == UINT64_MAX ? 0 : row_begin;
    const uint64_t r1 = row_end == UINT64_MAX ? static_cast<uint64_t>(H) : std::min<uint64_t>(row_end, static_cast<uint64_t>(H));
    if (r0 >= r1) return true;

    double max_in = std::is_same_v<InT, int8_t> ? 128.0 : 255.0;
    const bool has_const = spec.mode[0] == Constant || spec.mode[1] == Constant;
    if (has_const) {
        if (!std::isfinite(spec.cval_real) || std::fabs(spec.cval_real) > 65536.0) return false;
        if (static_cast<double>(static_cast<float>(spec.cval_real)) != spec.cval_real) return false;
        max_in = std::max(max_in, std::fabs(spec.cval_real));
    }
    const size_t K = table.taps.size();
    std::vector<float> wf(K + 4, 0.0f);
    double norm = 0.0, eps_w = 0.0;
    int64_t low_y = table.taps[0].coord[0], high_y = low_y;
    int64_t low_x = table.taps[0].coord[1], high_x = low_x;
    for (size_t k = 0; k < K; ++k) {
        const Tap& t = table.taps[k];
        if (!std::isfinite(t.weight_re_f64)) return false;
        wf[k] = t.weight_re_f32;
        norm += std::fabs(t.weight_re_f64);
        eps_w += std::fabs(t.weight_re_f64 - static_cast<double>(t.weight_re_f32));
        low_y = std::min(low_y, t.coord[0]);
        high_y = std::max(high_y, t.coord[0]);
        low_x = std::min(low_x, t.coord[1]);
        high_x = std::max(high_x, t.coord[1]);
    }
    const double max_out = norm * max_in;
    if (!std::isfinite(max_out) || max_out >= 1e7) return false;
    const double eps_d = (eps_w + (static_cast<double>(K) + 6.0) * 0x1p-24 * norm) * max_in * 1.002 +
                         0x1p-21 * max_out + 0x1p-20;
    if (eps_d >= 0.02) return false;
    const float margin = std::nextafter(static_cast<float>(eps_d), std::numeric_limits<float>::infinity());
    const float cval_f = static_cast<float>(spec.cval_real);

    // Build consecutive runs along X.
    std::vector<ByteDenseRun> runs;
    for (size_t k = 0; k < K; ++k) {
        const Tap& t = table.taps[k];
        if (!runs.empty() && runs.back().dy == t.coord[0] && t.coord[1] == runs.back().dx + runs.back().count)
            ++runs.back().count;
        else runs.push_back({&wf[k], 1, t.coord[0], t.coord[1]});
    }
    const int64_t span_y = high_y - low_y + 1;
    bool use_2row = static_cast<int64_t>(runs.size()) == span_y && span_y >= 2 && runs[0].count >= 2;
    if (use_2row) {
        for (size_t r = 0; r < runs.size(); ++r) {
            if (runs[r].count != runs[0].count || runs[r].dx != runs[0].dx || runs[r].dy != low_y + static_cast<int64_t>(r)) {
                use_2row = false;
                break;
            }
        }
    }
    const size_t ring_rows = static_cast<size_t>(span_y + (use_2row ? 1 : 0));
    constexpr int64_t step = 64;
    const int64_t tile_w = std::clamp<int64_t>(((84 << 10) / static_cast<int64_t>(4 * ring_rows)) / step * step, 128, 1024);
    std::vector<Tile> tiles;
    for (int64_t b = 0; b < W;) {
        const int64_t left = W - b, e = left <= tile_w + tile_w / 2 ? W : b + tile_w;
        tiles.push_back({b, e});
        b = e;
    }
    int64_t widest = 0;
    for (const Tile& tl : tiles) widest = std::max(widest, tl.end - tl.begin);
    const size_t pitch = static_cast<size_t>(((widest + high_x - low_x + 31) & ~int64_t{15}) + 16);
    const int64_t prefetch_rows = cpu::rows_ahead(widest);

    uint64_t work = 0;
    if (sm_checked_mul((r1 - r0) * static_cast<uint64_t>(W), static_cast<uint64_t>(K), &work) != SM_OK) work = UINT64_MAX;
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(work / min_work_per_lane, 1, parallel::hardware_lanes()));
    cpu::Grid grid;
    grid.rows = r1 - r0;
    grid.columns = W;
    grid.sections = 1;
    grid.tiles = tiles.size();
    grid.operations = K;
    grid.neighbours = span_y > 1;
    cpu::Schedule schedule(grid, lanes);

    const auto* src_base = static_cast<const uint8_t*>(input);
    auto* dst_base = static_cast<OutT*>(output);
    const uint32_t mode_y = spec.mode[0], mode_x = spec.mode[1];
    const uint32_t fixed_w = use_2row ? runs[0].count : 0;
    const bool stream = spec.out_shape.elements >= cpu::least_streamed;
    using BK2Fn = void (*)(const TapTable&, const std::vector<ByteDenseRun>&, const float* const*, int64_t, int64_t,
                           int64_t, float, OutT*, OutT*) noexcept;
    const BK2Fn bk2 = stream
        ? (fixed_w == 3 ? &byte_dense_kernel_2rows<InT, OutT, 3, true>
         : fixed_w == 5 ? &byte_dense_kernel_2rows<InT, OutT, 5, true>
         : fixed_w == 7 ? &byte_dense_kernel_2rows<InT, OutT, 7, true>
         : fixed_w == 9 ? &byte_dense_kernel_2rows<InT, OutT, 9, true>
                        : &byte_dense_kernel_2rows<InT, OutT, 0, true>)
        : (fixed_w == 3 ? &byte_dense_kernel_2rows<InT, OutT, 3, false>
         : fixed_w == 5 ? &byte_dense_kernel_2rows<InT, OutT, 5, false>
         : fixed_w == 7 ? &byte_dense_kernel_2rows<InT, OutT, 7, false>
         : fixed_w == 9 ? &byte_dense_kernel_2rows<InT, OutT, 9, false>
                        : &byte_dense_kernel_2rows<InT, OutT, 0, false>);

    parallel::run_lanes(lanes, [&](unsigned) {
        const size_t ring_d = (ring_rows * pitch + 1) / 2;
        const size_t const_d = (pitch + 1) / 2;
        cpu::Workspace ws(cpu::Workspace::room(ring_d) + cpu::Workspace::room(const_d));
        float* ring = reinterpret_cast<float*>(ws.carve(ring_d));
        float* cbuf = reinterpret_cast<float*>(ws.carve(const_d));
        std::fill_n(cbuf, pitch, cval_f);
        std::vector<const float*> table_p(ring_rows);
        std::vector<const float*> win_p(ring_rows);

        for (cpu::Schedule::Block block; schedule.next(block);) {
            const int64_t y0 = static_cast<int64_t>(r0 + block.begin), y1 = static_cast<int64_t>(r0 + block.end);
            for (size_t k = block.k0; k < block.k1; ++k) {
                const Tile& tl = tiles[k];
                const int64_t from = tl.begin + low_x, to = tl.end + high_x;
                const int64_t count = tl.end - tl.begin;
                const auto entry = [&](int64_t pos) -> size_t {
                    const int64_t m = pos % static_cast<int64_t>(ring_rows);
                    return static_cast<size_t>(m < 0 ? m + static_cast<int64_t>(ring_rows) : m);
                };
                const auto fill = [&](int64_t pos) {
                    const size_t sl = entry(pos);
                    const int64_t ry = extend(pos, in_H, mode_y);
                    if (ry < 0) { table_p[sl] = cbuf - from; return; }
                    const uint8_t* row = src_base + static_cast<size_t>(ry) * static_cast<size_t>(in_W);
                    if (prefetch_rows && ry + prefetch_rows < in_H) {
                        const int64_t l = std::max<int64_t>(from, 0), r = std::min(to, in_W);
                        if (l < r) cpu::prefetch(src_base + static_cast<size_t>(ry + prefetch_rows) * static_cast<size_t>(in_W) + static_cast<size_t>(l), static_cast<size_t>(r - l));
                    }
                    float* dst_r = ring + sl * pitch;
                    int64_t p = from;
                    for (; p < std::min<int64_t>(to, 0); ++p) {
                        const int64_t x = extend(p, in_W, mode_x);
                        dst_r[p - from] = x < 0 ? cval_f : static_cast<float>(reinterpret_cast<const InT*>(row)[x]);
                    }
                    const int64_t inside = std::min(to, in_W);
                    if (p < inside) {
                        load_u8i8_to_f32<InT>(row + p, dst_r + (p - from), static_cast<size_t>(inside - p));
                        p = inside;
                    }
                    for (; p < to; ++p) {
                        const int64_t x = extend(p, in_W, mode_x);
                        dst_r[p - from] = x < 0 ? cval_f : static_cast<float>(reinterpret_cast<const InT*>(row)[x]);
                    }
                    std::fill_n(dst_r + (to - from), 16, 0.0f);
                    table_p[sl] = dst_r - from;
                };
                for (int64_t dy = low_y; dy < high_y; ++dy) fill(y0 + dy);
                int64_t y = y0;
                const int64_t whole = count & ~int64_t{15};
                if (use_2row) {
                    const size_t Rh = runs.size();
                    for (; y + 1 < y1; y += 2) {
                        fill(y + high_y);
                        fill(y + high_y + 1);
                        for (size_t r = 0; r <= Rh; ++r) win_p[r] = table_p[entry(y + low_y + static_cast<int64_t>(r))];
                        OutT* o0 = dst_base + static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(tl.begin);
                        OutT* o1 = o0 + W;
                        if (whole) bk2(table, runs, win_p.data(), low_y, tl.begin, whole, margin, o0, o1);
                        if (whole < count) {
                            fix_byte_dense_block<InT, OutT>(table, win_p.data(), low_y, tl.begin + whole, count - whole, o0 + whole);
                            fix_byte_dense_block<InT, OutT>(table, win_p.data() + 1, low_y, tl.begin + whole, count - whole, o1 + whole);
                        }
                    }
                }
                for (; y < y1; ++y) {
                    fill(y + high_y);
                    for (int64_t r = 0; r < span_y; ++r) win_p[static_cast<size_t>(r)] = table_p[entry(y + low_y + r)];
                    OutT* o0 = dst_base + static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(tl.begin);
                    int64_t done = 0;
                    const float32x4_t vmargin = vdupq_n_f32(margin), vlim = vdupq_n_f32(1e7f);
                    alignas(16) static constexpr uint8_t kBits[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
                    const uint8x16_t bits_w = vld1q_u8(kBits);
                    for (; done + 16 <= count; done += 16) {
                        const int64_t col = tl.begin + done;
                        const float32x4_t z = vdupq_n_f32(0.0f);
                        float32x4_t s0[4] = {z, z, z, z};
                        for (const ByteDenseRun& rn : runs) {
                            const float* x = win_p[static_cast<size_t>(rn.dy - low_y)] + col + rn.dx;
                            const float* w = rn.wf;
                            uint32_t left = rn.count;
                            for (; left >= 4; left -= 4, x += 4, w += 4)
                                next_taps<float, false, 4, 1>(x, w, s0);
                            if (left == 1) next_taps<float, false, 1, 1>(x, w, s0);
                            else if (left == 2) next_taps<float, false, 2, 1>(x, w, s0);
                            else if (left == 3) next_taps<float, false, 3, 1>(x, w, s0);
                        }
                        const uint32_t m = pack_store_byte_16<OutT>(o0 + done, s0, vmargin, vlim, bits_w);
                        if (m) [[unlikely]]
                            fix_byte_dense_masked<InT, OutT>(table, win_p.data(), low_y, col, m, o0 + done);
                    }
                    if (done < count)
                        fix_byte_dense_block<InT, OutT>(table, win_p.data(), low_y, tl.begin + done, count - done, o0 + done);
                }
            }
        }
    });
    return true;
}

// ---- Fast single-precision zero-copy CPU NEON dense engine (matches dense_tile.metal bit-for-bit!) ----
struct FlushToZeroScope {
    uint64_t saved = 0;
    FlushToZeroScope() noexcept {
        __asm__ volatile("mrs %0, fpcr" : "=r"(saved));
        const uint64_t fz = saved | (uint64_t{1} << 24);
        if (fz != saved) __asm__ volatile("msr fpcr, %0" : : "r"(fz));
    }
    ~FlushToZeroScope() noexcept {
        if ((saved & (uint64_t{1} << 24)) == 0) __asm__ volatile("msr fpcr, %0" : : "r"(saved));
    }
};

struct RowPeak {
    bool overflowed = false;
    bool has_nonfinite = false;
    uint64_t max_finite_bits = 0;
    uint64_t max_mag_bits = 0;
    void merge(const RowPeak& o) noexcept {
        overflowed |= o.overflowed;
        has_nonfinite |= o.has_nonfinite;
        if (o.max_finite_bits > max_finite_bits) max_finite_bits = o.max_finite_bits;
        if (o.max_mag_bits > max_mag_bits) max_mag_bits = o.max_mag_bits;
    }
};

// Pure bitwise-unsigned magnitude tracking: 100% immune to FPCR.FZ=1 (preserves f64 & f32 subnormals!).
SM_INLINE void track_scalar_f64(double v, RowPeak& pk) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    const uint64_t ab = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (ab >= 0x7FF0000000000000ULL) {
        pk.has_nonfinite = true;
        if (ab == 0x7FF0000000000000ULL) pk.max_mag_bits = 0x7FF0000000000000ULL;
    } else {
        if (ab >= 0x47EFFFFFF0000000ULL) pk.overflowed = true; // >= 0x1.ffffffp127
        if (ab > pk.max_finite_bits) pk.max_finite_bits = ab;
        if (ab > pk.max_mag_bits) pk.max_mag_bits = ab;
    }
}

SM_INLINE void track_scalar_f32(float v, RowPeak& pk) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint32_t ab = bits & 0x7FFFFFFFu;
    if (ab >= 0x7F800000u) {
        pk.has_nonfinite = true;
        if (ab == 0x7F800000u) pk.max_mag_bits = 0x7FF0000000000000ULL;
    } else if (ab != 0u) {
        // Reconstruct exact magnitude in double (always a normal double >= 2^-149) without FTZ float32 ops!
        double av = 0.0;
        if (ab < 0x00800000u) {
            av = std::ldexp(static_cast<double>(ab), -149);
        } else {
            float f = 0.0f;
            std::memcpy(&f, &ab, 4);
            av = static_cast<double>(f);
        }
        uint64_t ab64 = 0;
        std::memcpy(&ab64, &av, 8);
        if (ab64 > pk.max_finite_bits) pk.max_finite_bits = ab64;
        if (ab64 > pk.max_mag_bits) pk.max_mag_bits = ab64;
    }
}

SM_INLINE void load_f32_track(const float* src, float* dst, size_t n, bool track, RowPeak& pk) noexcept {
    if (!track) {
        std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    const uint32x4_t vmask = vdupq_n_u32(0x7FFFFFFFu);
    uint32x4_t umax0 = vdupq_n_u32(0), umax1 = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto p = cpu::stream_load<float32x4_t>(src + i);
        umax0 = vmaxq_u32(umax0, vandq_u32(vreinterpretq_u32_f32(p.a), vmask));
        umax1 = vmaxq_u32(umax1, vandq_u32(vreinterpretq_u32_f32(p.b), vmask));
        vst1q_f32(dst + i, p.a);
        vst1q_f32(dst + i + 4, p.b);
    }
    const uint32_t m = vmaxvq_u32(vmaxq_u32(umax0, umax1));
    if (m >= 0x7F800000u) [[unlikely]] {
        for (size_t j = 0; j < i; ++j) track_scalar_f32(src[j], pk);
    } else if (m != 0u) {
        float fm = 0.0f;
        std::memcpy(&fm, &m, 4);
        track_scalar_f32(fm, pk);
    }
    for (; i < n; ++i) {
        dst[i] = src[i];
        track_scalar_f32(src[i], pk);
    }
}

SM_INLINE void narrow_f64_to_f32_track(const double* src, float* dst, size_t n, bool track, RowPeak& pk) noexcept {
    size_t i = 0;
    if (!track) {
        for (; i + 8 <= n; i += 8) {
            const auto a = cpu::stream_load<float64x2_t>(src + i);
            const auto b = cpu::stream_load<float64x2_t>(src + i + 4);
            vst1q_f32(dst + i,     vcvt_high_f32_f64(vcvt_f32_f64(a.a), a.b));
            vst1q_f32(dst + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(b.a), b.b));
        }
        for (; i < n; ++i) dst[i] = static_cast<float>(src[i]);
        return;
    }
    // Bitwise uint64 max is exact for all finite/subnormal/inf/NaN IEEE-754 doubles even with FPCR.FZ=1!
    const uint64x2_t vmask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
    uint64x2_t umax0 = vdupq_n_u64(0), umax1 = vdupq_n_u64(0);
    auto umax_u64 = [](uint64x2_t x, uint64x2_t y) SM_INLINE_LAMBDA {
        return vbslq_u64(vcgtq_u64(x, y), x, y);
    };
    for (; i + 8 <= n; i += 8) {
        const auto a = cpu::stream_load<float64x2_t>(src + i);
        const auto b = cpu::stream_load<float64x2_t>(src + i + 4);
        const uint64x2_t aa = vandq_u64(vreinterpretq_u64_f64(a.a), vmask);
        const uint64x2_t ab = vandq_u64(vreinterpretq_u64_f64(a.b), vmask);
        const uint64x2_t ba = vandq_u64(vreinterpretq_u64_f64(b.a), vmask);
        const uint64x2_t bb = vandq_u64(vreinterpretq_u64_f64(b.b), vmask);
        umax0 = umax_u64(umax0, umax_u64(aa, ab));
        umax1 = umax_u64(umax1, umax_u64(ba, bb));
        vst1q_f32(dst + i,     vcvt_high_f32_f64(vcvt_f32_f64(a.a), a.b));
        vst1q_f32(dst + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(b.a), b.b));
    }
    const uint64x2_t um = umax_u64(umax0, umax1);
    const uint64_t m = std::max(um[0], um[1]);
    if (m >= 0x47EFFFFFF0000000ULL) [[unlikely]] { // overflow or nonfinite
        for (size_t j = 0; j < i; ++j) track_scalar_f64(src[j], pk);
    } else if (m != 0ULL) {
        if (m > pk.max_finite_bits) pk.max_finite_bits = m;
        if (m > pk.max_mag_bits) pk.max_mag_bits = m;
    }
    for (; i < n; ++i) {
        const double v = src[i];
        dst[i] = static_cast<float>(v);
        track_scalar_f64(v, pk);
    }
}

SM_INLINE void load_u16i16_to_f32(const uint8_t* raw, float* dst, size_t n, bool is_signed) noexcept {
    size_t i = 0;
    if (!is_signed) {
        const auto* in = reinterpret_cast<const uint16_t*>(raw);
        for (; i + 16 <= n; i += 16) {
            const auto p = cpu::stream_load<uint16x8_t>(in + i);
            vst1q_f32(dst + i,      vcvtq_f32_u32(vmovl_u16(vget_low_u16(p.a))));
            vst1q_f32(dst + i + 4,  vcvtq_f32_u32(vmovl_high_u16(p.a)));
            vst1q_f32(dst + i + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(p.b))));
            vst1q_f32(dst + i + 12, vcvtq_f32_u32(vmovl_high_u16(p.b)));
        }
        for (; i < n; ++i) dst[i] = static_cast<float>(in[i]);
    } else {
        const auto* in = reinterpret_cast<const int16_t*>(raw);
        for (; i + 16 <= n; i += 16) {
            const auto p = cpu::stream_load<int16x8_t>(in + i);
            vst1q_f32(dst + i,      vcvtq_f32_s32(vmovl_s16(vget_low_s16(p.a))));
            vst1q_f32(dst + i + 4,  vcvtq_f32_s32(vmovl_high_s16(p.a)));
            vst1q_f32(dst + i + 8,  vcvtq_f32_s32(vmovl_s16(vget_low_s16(p.b))));
            vst1q_f32(dst + i + 12, vcvtq_f32_s32(vmovl_high_s16(p.b)));
        }
        for (; i < n; ++i) dst[i] = static_cast<float>(in[i]);
    }
}

// Direct float32 -> target stores (16 elements = 4 float32x4_t) matching dense_tile.metal::tile_store!
struct SingleToF64Streamed {
    using Type = double;
    static SM_INLINE void put(double* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        cpu::stream_pair(p,      vcvt_f64_f32(vget_low_f32(a)), vcvt_high_f64_f32(a));
        cpu::stream_pair(p + 4,  vcvt_f64_f32(vget_low_f32(b)), vcvt_high_f64_f32(b));
        cpu::stream_pair(p + 8,  vcvt_f64_f32(vget_low_f32(c)), vcvt_high_f64_f32(c));
        cpu::stream_pair(p + 12, vcvt_f64_f32(vget_low_f32(d)), vcvt_high_f64_f32(d));
    }
};
struct SingleToF64 {
    using Type = double;
    static SM_INLINE void put(double* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        cpu::Doubles::put(p,     vcvt_f64_f32(vget_low_f32(a)), vcvt_high_f64_f32(a),
                                 vcvt_f64_f32(vget_low_f32(b)), vcvt_high_f64_f32(b));
        cpu::Doubles::put(p + 8, vcvt_f64_f32(vget_low_f32(c)), vcvt_high_f64_f32(c),
                                 vcvt_f64_f32(vget_low_f32(d)), vcvt_high_f64_f32(d));
    }
};
template<bool Unsigned, bool Stream>
struct SingleToByte {
    using Type = std::conditional_t<Unsigned, uint8_t, int8_t>;
    static SM_INLINE int32x4_t cvt(float32x4_t v) noexcept {
        const int32x4_t x = vcvtq_s32_f32(v);
        if constexpr (Unsigned) return vmaxq_s32(x, vdupq_n_s32(-INT32_MAX));
        return x;
    }
    static SM_INLINE uint8x16_t pack16(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        const int16x8_t lo = vuzp1q_s16(vreinterpretq_s16_s32(cvt(a)), vreinterpretq_s16_s32(cvt(b)));
        const int16x8_t hi = vuzp1q_s16(vreinterpretq_s16_s32(cvt(c)), vreinterpretq_s16_s32(cvt(d)));
        return vuzp1q_u8(vreinterpretq_u8_s16(lo), vreinterpretq_u8_s16(hi));
    }
    static SM_INLINE void put(Type* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        vst1q_u8(reinterpret_cast<uint8_t*>(p), pack16(a, b, c, d));
    }
    static SM_INLINE void put32(Type* p, const float32x4_t* s) noexcept {
        const uint8x16_t b0 = pack16(s[0], s[1], s[2], s[3]);
        const uint8x16_t b1 = pack16(s[4], s[5], s[6], s[7]);
        if constexpr (Stream) cpu::stream_pair(p, vreinterpretq_f64_u8(b0), vreinterpretq_f64_u8(b1));
        else {
            vst1q_u8(reinterpret_cast<uint8_t*>(p), b0);
            vst1q_u8(reinterpret_cast<uint8_t*>(p) + 16, b1);
        }
    }
};
template<bool Unsigned, bool Stream>
struct SingleToShort {
    using Type = std::conditional_t<Unsigned, uint16_t, int16_t>;
    static SM_INLINE int32x4_t cvt(float32x4_t v) noexcept {
        const int32x4_t x = vcvtq_s32_f32(v);
        if constexpr (Unsigned) return vmaxq_s32(x, vdupq_n_s32(-INT32_MAX));
        return x;
    }
    static SM_INLINE void put(Type* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        const int16x8_t lo = vuzp1q_s16(vreinterpretq_s16_s32(cvt(a)), vreinterpretq_s16_s32(cvt(b)));
        const int16x8_t hi = vuzp1q_s16(vreinterpretq_s16_s32(cvt(c)), vreinterpretq_s16_s32(cvt(d)));
        if constexpr (Stream) cpu::stream_pair(p, vreinterpretq_f64_s16(lo), vreinterpretq_f64_s16(hi));
        else {
            vst1q_s16(reinterpret_cast<int16_t*>(p), lo);
            vst1q_s16(reinterpret_cast<int16_t*>(p) + 8, hi);
        }
    }
};

template<class Sink, int Fixed>
void single_kernel_2rows(const std::vector<ByteDenseRun>& runs, const float* const* rows,
                         int64_t col, int64_t count, void* t0, void* t1) noexcept {
    constexpr int64_t four = 16;
    constexpr int64_t eight = 32;
    auto* o0 = static_cast<typename Sink::Type*>(t0);
    auto* o1 = static_cast<typename Sink::Type*>(t1);
    const size_t H = runs.size();
    const uint32_t rw = runs[0].count;
    // Construct -0.0f via immediate movi (#0x80 << 24) and explicit aggregate init so
    // Clang never turns the init loop into bl _memset_pattern16 (which would block SROA!).
    auto neg_zero = []() SM_INLINE_LAMBDA {
        return vreinterpretq_f32_u32(vdupq_n_u32(0x80000000u));
    };
    for (; count >= eight; count -= eight, col += eight, o0 += eight, o1 += eight) {
        float32x4_t s0[8] = {neg_zero(), neg_zero(), neg_zero(), neg_zero(),
                             neg_zero(), neg_zero(), neg_zero(), neg_zero()};
        float32x4_t s1[8] = {neg_zero(), neg_zero(), neg_zero(), neg_zero(),
                             neg_zero(), neg_zero(), neg_zero(), neg_zero()};
        if constexpr (Fixed > 0) {
            vext_taps8<float, Fixed, false>(rows[0] + col, runs[0].wf, s0, nullptr, nullptr);
            for (size_t r = 1; r < H; ++r)
                vext_taps8<float, Fixed, true>(rows[r] + col, runs[r].wf, s0, runs[r - 1].wf, s1);
            vext_taps8<float, Fixed, false>(rows[H] + col, runs[H - 1].wf, s1, nullptr, nullptr);
        } else {
            vext_taps8_var<float, false>(rows[0] + col, runs[0].wf, s0, nullptr, nullptr, rw);
            for (size_t r = 1; r < H; ++r)
                vext_taps8_var<float, true>(rows[r] + col, runs[r].wf, s0, runs[r - 1].wf, s1, rw);
            vext_taps8_var<float, false>(rows[H] + col, runs[H - 1].wf, s1, nullptr, nullptr, rw);
        }
        if constexpr (requires { Sink::put32(o0, s0); }) {
            Sink::put32(o0, s0);
            Sink::put32(o1, s1);
        } else {
            Sink::put(o0, s0[0], s0[1], s0[2], s0[3]);
            Sink::put(o0 + four, s0[4], s0[5], s0[6], s0[7]);
            Sink::put(o1, s1[0], s1[1], s1[2], s1[3]);
            Sink::put(o1 + four, s1[4], s1[5], s1[6], s1[7]);
        }
    }
    if (count >= four) {
        float32x4_t s0[4] = {neg_zero(), neg_zero(), neg_zero(), neg_zero()};
        float32x4_t s1[4] = {neg_zero(), neg_zero(), neg_zero(), neg_zero()};
        if constexpr (Fixed > 0) {
            vext_taps4<float, Fixed, false>(rows[0] + col, runs[0].wf, s0, nullptr, nullptr);
            for (size_t r = 1; r < H; ++r)
                vext_taps4<float, Fixed, true>(rows[r] + col, runs[r].wf, s0, runs[r - 1].wf, s1);
            vext_taps4<float, Fixed, false>(rows[H] + col, runs[H - 1].wf, s1, nullptr, nullptr);
        } else {
            vext_taps4_var<float, false>(rows[0] + col, runs[0].wf, s0, nullptr, nullptr, rw);
            for (size_t r = 1; r < H; ++r)
                vext_taps4_var<float, true>(rows[r] + col, runs[r].wf, s0, runs[r - 1].wf, s1, rw);
            vext_taps4_var<float, false>(rows[H] + col, runs[H - 1].wf, s1, nullptr, nullptr, rw);
        }
        Sink::put(o0, s0[0], s0[1], s0[2], s0[3]);
        Sink::put(o1, s1[0], s1[1], s1[2], s1[3]);
    }
}

template<class Sink>
void single_kernel_1row(const std::vector<ByteDenseRun>& runs, const float* const* rows,
                        int64_t low_y, int64_t col, int64_t count, void* t0) noexcept {
    constexpr int64_t four = 16;
    auto* o0 = static_cast<typename Sink::Type*>(t0);
    const float32x4_t neg0 = vdupq_n_f32(-0.0f);
    for (; count >= four; count -= four, col += four, o0 += four) {
        float32x4_t s0[4] = {neg0, neg0, neg0, neg0};
        for (const ByteDenseRun& rn : runs) {
            const float* x = rows[rn.dy - low_y] + col + rn.dx;
            const float* w = rn.wf;
            uint32_t left = rn.count;
            for (; left >= 4; left -= 4, x += 4, w += 4) next_taps<float, false, 4, 1>(x, w, s0);
            if (left == 1) next_taps<float, false, 1, 1>(x, w, s0);
            else if (left == 2) next_taps<float, false, 2, 1>(x, w, s0);
            else if (left == 3) next_taps<float, false, 3, 1>(x, w, s0);
        }
        Sink::put(o0, s0[0], s0[1], s0[2], s0[3]);
    }
}

template<class Sink>
void run_single_rows_sink(const StencilSpec& spec, const TapTable& table, const std::vector<ByteDenseRun>& runs,
                          const void* input, void* output, uint64_t row_begin, uint64_t row_end,
                          int64_t low_y, int64_t high_y, int64_t low_x, int64_t high_x,
                          bool use_2row, uint32_t fixed_w, array::ConvertReport* report) {
    const int64_t W = static_cast<int64_t>(spec.out_shape.dims[1]);
    const int64_t in_H = static_cast<int64_t>(spec.in_shape.dims[0]);
    const int64_t in_W = static_cast<int64_t>(spec.in_shape.dims[1]);
    const int64_t span_y = high_y - low_y + 1;
    const size_t ring_rows = static_cast<size_t>(span_y + (use_2row ? 1 : 0));
    constexpr int64_t step = 64;
    const int64_t tile_w = std::clamp<int64_t>(((96 << 10) / static_cast<int64_t>(4 * ring_rows)) / step * step, 128, 1024);
    std::vector<Tile> tiles;
    for (int64_t b = 0; b < W;) {
        const int64_t left = W - b, e = left <= tile_w + tile_w / 2 ? W : b + tile_w;
        tiles.push_back({b, e});
        b = e;
    }
    int64_t widest = 0;
    for (const Tile& tl : tiles) widest = std::max(widest, tl.end - tl.begin);
    const size_t pitch = static_cast<size_t>(((widest + high_x - low_x + 31) & ~int64_t{15}) + 16);
    const size_t in_es = array::dtype_size(spec.in_dtype);
    const size_t out_es = array::dtype_size(spec.out_dtype);
    const int64_t prefetch_rows = cpu::rows_ahead(widest * static_cast<int64_t>(in_es));
    const float cval_f = static_cast<float>(spec.cval_real);
    const uint32_t mode_y = spec.mode[0], mode_x = spec.mode[1];
    const auto* src_base = static_cast<const uint8_t*>(input);
    auto* dst_base = static_cast<uint8_t*>(output);
    const bool track_f64 = report != nullptr && spec.in_dtype == SM_FLOAT64;
    const bool track_f32 = report != nullptr && spec.in_dtype == SM_FLOAT32;
    const bool track_any = track_f64 || track_f32;
    const bool direct_f32 = spec.in_dtype == SM_FLOAT32;

    using K2Fn = void (*)(const std::vector<ByteDenseRun>&, const float* const*, int64_t, int64_t, void*, void*) noexcept;
    const K2Fn k2 = fixed_w == 3 ? &single_kernel_2rows<Sink, 3>
                  : fixed_w == 5 ? &single_kernel_2rows<Sink, 5>
                  : fixed_w == 7 ? &single_kernel_2rows<Sink, 7>
                  : fixed_w == 9 ? &single_kernel_2rows<Sink, 9>
                                 : &single_kernel_2rows<Sink, 0>;

    const uint64_t rows_n = row_end - row_begin;
    uint64_t work = 0;
    if (sm_checked_mul(rows_n * static_cast<uint64_t>(W), static_cast<uint64_t>(table.taps.size()), &work) != SM_OK)
        work = UINT64_MAX;
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(work / min_work_per_lane, 1, parallel::hardware_lanes()));

    cpu::Grid grid;
    grid.rows = rows_n;
    grid.columns = W;
    grid.sections = 1;
    grid.tiles = tiles.size();
    grid.operations = table.taps.size();
    grid.neighbours = span_y > 1;
    cpu::Schedule schedule(grid, lanes);

    std::vector<RowPeak> lane_peaks(lanes);
    const auto store_scalar = [&](float val, uint8_t* dst) SM_INLINE_LAMBDA {
        using OutT = typename Sink::Type;
        *reinterpret_cast<OutT*>(dst) = array::cast_double_ndimage<OutT>(static_cast<double>(val), /*dense_safe=*/true);
    };

    parallel::run_lanes(lanes, [&](unsigned lane_id) {
        FlushToZeroScope ftz;
        RowPeak pk;
        const size_t ring_d = (ring_rows * pitch + 1) / 2;
        const size_t const_d = (pitch + 1) / 2;
        cpu::Workspace ws(cpu::Workspace::room(ring_d) + cpu::Workspace::room(const_d));
        float* ring = reinterpret_cast<float*>(ws.carve(ring_d));
        float* cbuf = reinterpret_cast<float*>(ws.carve(const_d));
        std::fill_n(cbuf, pitch, cval_f);
        std::vector<const float*> table_p(ring_rows);
        std::vector<const float*> win_p(ring_rows);

        const auto load_elem = [&](const uint8_t* row, int64_t x) -> float {
            switch (spec.in_dtype) {
            case SM_FLOAT64: {
                const double v = reinterpret_cast<const double*>(row)[x];
                if (track_f64) track_scalar_f64(v, pk);
                return static_cast<float>(v);
            }
            case SM_FLOAT32: {
                const float v = reinterpret_cast<const float*>(row)[x];
                if (track_f32) track_scalar_f32(v, pk);
                return v;
            }
            case SM_BOOL:
            case SM_UINT8:   return static_cast<float>(row[x]);
            case SM_INT8:    return static_cast<float>(reinterpret_cast<const int8_t*>(row)[x]);
            case SM_UINT16:  return static_cast<float>(reinterpret_cast<const uint16_t*>(row)[x]);
            case SM_INT16:   return static_cast<float>(reinterpret_cast<const int16_t*>(row)[x]);
            default: return 0.0f;
            }
        };

        for (cpu::Schedule::Block block; schedule.next(block);) {
            const int64_t y0 = static_cast<int64_t>(row_begin + block.begin);
            const int64_t y1 = static_cast<int64_t>(row_begin + block.end);
            for (size_t k = block.k0; k < block.k1; ++k) {
                const Tile& tl = tiles[k];
                const int64_t from = tl.begin + low_x, to = tl.end + high_x;
                const int64_t count = tl.end - tl.begin;
                const bool use_direct = direct_f32 && from >= 0 && to + 16 <= in_W;
                const auto entry = [&](int64_t pos) -> size_t {
                    const int64_t m = pos % static_cast<int64_t>(ring_rows);
                    return static_cast<size_t>(m < 0 ? m + static_cast<int64_t>(ring_rows) : m);
                };
                const auto fill = [&](int64_t pos) {
                    const size_t sl = entry(pos);
                    const int64_t ry = extend(pos, in_H, mode_y);
                    if (ry < 0) { table_p[sl] = cbuf - from; return; }
                    const uint8_t* row = src_base + static_cast<size_t>(ry) * static_cast<size_t>(in_W) * in_es;
                    if (prefetch_rows && ry + prefetch_rows < in_H) {
                        const int64_t l = std::max<int64_t>(from, 0), r = std::min(to, in_W);
                        if (l < r) cpu::prefetch(src_base + (static_cast<size_t>(ry + prefetch_rows) * static_cast<size_t>(in_W) + static_cast<size_t>(l)) * in_es,
                                                 static_cast<size_t>(r - l) * in_es);
                    }
                    if (use_direct) {
                        const float* fp = reinterpret_cast<const float*>(row);
                        if (track_f32) {
                            // Read-only NEON peak/nonfinite scan directly from source (zero ring copies!).
                            const float* scan = fp + from;
                            const size_t len = static_cast<size_t>(to - from);
                            uint32x4_t vmax_f = vdupq_n_u32(0), vnf = vdupq_n_u32(0);
                            const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u), abs_m = vdupq_n_u32(0x7FFFFFFFu);
                            size_t i = 0;
                            for (; i + 16 <= len; i += 16) {
                                const uint32x4_t u0 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(scan + i)), abs_m);
                                const uint32x4_t u1 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(scan + i + 4)), abs_m);
                                const uint32x4_t u2 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(scan + i + 8)), abs_m);
                                const uint32x4_t u3 = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(scan + i + 12)), abs_m);
                                const uint32x4_t nf0 = vcgeq_u32(u0, exp_m), nf1 = vcgeq_u32(u1, exp_m);
                                const uint32x4_t nf2 = vcgeq_u32(u2, exp_m), nf3 = vcgeq_u32(u3, exp_m);
                                vnf = vorrq_u32(vnf, vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)));
                                vmax_f = vmaxq_u32(vmax_f, vmaxq_u32(vmaxq_u32(vbicq_u32(u0, nf0), vbicq_u32(u1, nf1)),
                                                                     vmaxq_u32(vbicq_u32(u2, nf2), vbicq_u32(u3, nf3))));
                            }
                            for (; i + 4 <= len; i += 4) {
                                const uint32x4_t u = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(scan + i)), abs_m);
                                const uint32x4_t nf = vcgeq_u32(u, exp_m);
                                vnf = vorrq_u32(vnf, nf);
                                vmax_f = vmaxq_u32(vmax_f, vbicq_u32(u, nf));
                            }
                            const uint32_t mf32 = vmaxvq_u32(vmax_f);
                            float fmax = 0.0f;
                            std::memcpy(&fmax, &mf32, 4);
                            const double dmax = static_cast<double>(fmax);
                            uint64_t dbits = 0;
                            std::memcpy(&dbits, &dmax, 8);
                            if (dbits > pk.max_finite_bits) pk.max_finite_bits = dbits;
                            if (dbits > pk.max_mag_bits) pk.max_mag_bits = dbits;
                            if (vmaxvq_u32(vnf) != 0) pk.has_nonfinite = true;
                            for (; i < len; ++i) track_scalar_f32(scan[i], pk);
                        }
                        table_p[sl] = fp;
                        return;
                    }
                    float* dst_r = ring + sl * pitch;
                    int64_t p = from;
                    for (; p < std::min<int64_t>(to, 0); ++p) {
                        const int64_t x = extend(p, in_W, mode_x);
                        dst_r[p - from] = x < 0 ? cval_f : load_elem(row, x);
                    }
                    const int64_t inside = std::min(to, in_W);
                    if (p < inside) {
                        const size_t len = static_cast<size_t>(inside - p);
                        const uint8_t* ptr = row + static_cast<size_t>(p) * in_es;
                        float* out_f = dst_r + (p - from);
                        switch (spec.in_dtype) {
                        case SM_FLOAT64: narrow_f64_to_f32_track(reinterpret_cast<const double*>(ptr), out_f, len, track_f64, pk); break;
                        case SM_FLOAT32: load_f32_track(reinterpret_cast<const float*>(ptr), out_f, len, track_f32, pk); break;
                        case SM_BOOL:
                        case SM_UINT8:   load_u8i8_to_f32<uint8_t>(ptr, out_f, len); break;
                        case SM_INT8:    load_u8i8_to_f32<int8_t>(ptr, out_f, len); break;
                        case SM_UINT16:  load_u16i16_to_f32(ptr, out_f, len, false); break;
                        case SM_INT16:   load_u16i16_to_f32(ptr, out_f, len, true); break;
                        default: break;
                        }
                        p = inside;
                    }
                    for (; p < to; ++p) {
                        const int64_t x = extend(p, in_W, mode_x);
                        dst_r[p - from] = x < 0 ? cval_f : load_elem(row, x);
                    }
                    std::fill_n(dst_r + (to - from), 16, 0.0f);
                    table_p[sl] = dst_r - from;
                };
                for (int64_t dy = low_y; dy < high_y; ++dy) fill(y0 + dy);
                int64_t y = y0;
                const int64_t whole = count & ~int64_t{15};
                if (use_2row) {
                    const size_t Rh = runs.size();
                    const int64_t dx0 = runs[0].dx;
                    for (; y + 1 < y1; y += 2) {
                        fill(y + high_y);
                        fill(y + high_y + 1);
                        for (size_t r = 0; r <= Rh; ++r) win_p[r] = table_p[entry(y + low_y + static_cast<int64_t>(r))] + dx0;
                        uint8_t* o0 = dst_base + (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(tl.begin)) * out_es;
                        uint8_t* o1 = o0 + static_cast<size_t>(W) * out_es;
                        if (whole) k2(runs, win_p.data(), tl.begin, whole, o0, o1);
                        for (int64_t done = whole; done < count; ++done) {
                            const int64_t col = tl.begin + done;
                            float a0 = -0.0f, a1 = -0.0f;
                            for (const Tap& tap : table.taps) {
                                const size_t ri = static_cast<size_t>(tap.coord[0] - low_y);
                                a0 = __builtin_fmaf(win_p[ri][col + tap.coord[1] - dx0], tap.weight_re_f32, a0);
                                a1 = __builtin_fmaf(win_p[ri + 1][col + tap.coord[1] - dx0], tap.weight_re_f32, a1);
                            }
                            store_scalar(a0, o0 + static_cast<size_t>(done) * out_es);
                            store_scalar(a1, o1 + static_cast<size_t>(done) * out_es);
                        }
                    }
                }
                for (; y < y1; ++y) {
                    fill(y + high_y);
                    for (int64_t r = 0; r < span_y; ++r) win_p[static_cast<size_t>(r)] = table_p[entry(y + low_y + r)];
                    uint8_t* o0 = dst_base + (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(tl.begin)) * out_es;
                    if (whole) single_kernel_1row<Sink>(runs, win_p.data(), low_y, tl.begin, whole, o0);
                    for (int64_t done = whole; done < count; ++done) {
                        const int64_t col = tl.begin + done;
                        float acc = -0.0f;
                        for (const Tap& tap : table.taps)
                            acc = __builtin_fmaf(win_p[static_cast<size_t>(tap.coord[0] - low_y)][col + tap.coord[1]], tap.weight_re_f32, acc);
                        store_scalar(acc, o0 + static_cast<size_t>(done) * out_es);
                    }
                }
            }
        }
        if (track_any) lane_peaks[lane_id] = pk;
    });

    if (track_any) {
        RowPeak all;
        for (const RowPeak& lp : lane_peaks) all.merge(lp);
        double max_finite = 0.0, max_mag = 0.0;
        std::memcpy(&max_finite, &all.max_finite_bits, 8);
        std::memcpy(&max_mag, &all.max_mag_bits, 8);
        report->overflowed |= all.overflowed;
        report->has_nonfinite |= all.has_nonfinite;
        if (max_finite > report->max_finite) report->max_finite = max_finite;
        if (max_mag > report->max_magnitude) report->max_magnitude = max_mag;
    }
}
} // namespace

bool run_blocks(const StencilSpec& spec, const TapTable& table, const void* input, void* output) {
    return run_blocks_rows(spec, table, input, output, 0, UINT64_MAX);
}

bool run_blocks_rows(const StencilSpec& spec, const TapTable& table, const void* input, void* output,
                     uint64_t row_begin, uint64_t row_end) {
    if (!spec.in_shape.elements || !spec.out_shape.elements || table.taps.empty() || table.is_complex_weights ||
        !array::is_real(spec.in_dtype) || !array::is_real(spec.out_dtype))
        return false;
    if (row_end != UINT64_MAX && spec.out_shape.ndim != 2) return false;
    // Taps that skip the outside rather than read a constant there.
    if (spec.omit_oob && !table.all_interior) return false;
    if (spec.cpu_accum == AccumMode::InputDtype && spec.in_dtype == SM_FLOAT32 && spec.out_dtype == SM_FLOAT32)
        return run_taps<float>(spec, table, input, output, row_begin, row_end);
    if (spec.cpu_accum == AccumMode::Double && spec.in_shape.ndim == 2 &&
        (spec.in_dtype == SM_UINT8 || spec.in_dtype == SM_INT8) &&
        (spec.out_dtype == SM_UINT8 || spec.out_dtype == SM_INT8)) {
        const bool ok = spec.in_dtype == SM_UINT8
                            ? (spec.out_dtype == SM_UINT8 ? run_byte_dense_strict_impl<uint8_t, uint8_t>(spec, table, input, output, row_begin, row_end)
                                                          : run_byte_dense_strict_impl<uint8_t, int8_t>(spec, table, input, output, row_begin, row_end))
                            : (spec.out_dtype == SM_UINT8 ? run_byte_dense_strict_impl<int8_t, uint8_t>(spec, table, input, output, row_begin, row_end)
                                                          : run_byte_dense_strict_impl<int8_t, int8_t>(spec, table, input, output, row_begin, row_end));
        if (ok) return true;
    }
    return run_taps<double>(spec, table, input, output, row_begin, row_end);
}

bool run_single_rows(const StencilSpec& spec, const TapTable& table, const void* input, void* output,
                     uint64_t row_begin, uint64_t row_end, array::ConvertReport* report) {
    if (row_begin >= row_end) return true;
    if (spec.in_shape.ndim != 2 || spec.out_shape.ndim != 2 || table.taps.empty() || table.is_complex_weights)
        return false;
    if (spec.omit_oob && !table.all_interior) return false;
    const auto supported_in = [](uint32_t dt) {
        return dt == SM_FLOAT64 || dt == SM_FLOAT32 || dt == SM_BOOL || dt == SM_UINT8 || dt == SM_INT8 ||
               dt == SM_UINT16 || dt == SM_INT16;
    };
    const auto supported_out = [](uint32_t dt) {
        return dt == SM_FLOAT64 || dt == SM_FLOAT32 || dt == SM_UINT8 || dt == SM_INT8 ||
               dt == SM_UINT16 || dt == SM_INT16;
    };
    if (!supported_in(spec.in_dtype) || !supported_out(spec.out_dtype)) return false;
    if (spec.out_shape.dims[1] < 16) return false;

    const size_t K = table.taps.size();
    std::vector<float> wf(K + 4, 0.0f);
    int64_t low_y = table.taps[0].coord[0], high_y = low_y;
    int64_t low_x = table.taps[0].coord[1], high_x = low_x;
    std::vector<ByteDenseRun> runs;
    for (size_t k = 0; k < K; ++k) {
        const Tap& t = table.taps[k];
        wf[k] = t.weight_re_f32;
        low_y = std::min(low_y, t.coord[0]);
        high_y = std::max(high_y, t.coord[0]);
        low_x = std::min(low_x, t.coord[1]);
        high_x = std::max(high_x, t.coord[1]);
        if (!runs.empty() && runs.back().dy == t.coord[0] && t.coord[1] == runs.back().dx + runs.back().count)
            ++runs.back().count;
        else runs.push_back({&wf[k], 1, t.coord[0], t.coord[1]});
    }
    const int64_t span_y = high_y - low_y + 1;
    bool use_2row = static_cast<int64_t>(runs.size()) == span_y && span_y >= 2 && runs[0].count >= 2;
    if (use_2row) {
        for (size_t r = 0; r < runs.size(); ++r) {
            if (runs[r].count != runs[0].count || runs[r].dx != runs[0].dx || runs[r].dy != low_y + static_cast<int64_t>(r)) {
                use_2row = false;
                break;
            }
        }
    }
    const uint32_t fixed_w = use_2row ? runs[0].count : 0;
    const bool stream = (row_end - row_begin) * spec.out_shape.dims[1] * array::dtype_size(spec.out_dtype) >= cpu::least_streamed;

    switch (spec.out_dtype) {
    case SM_FLOAT64:
        if (stream) run_single_rows_sink<SingleToF64Streamed>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        else run_single_rows_sink<SingleToF64>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        break;
    case SM_FLOAT32:
        if (stream) run_single_rows_sink<FloatRowStreamed>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        else run_single_rows_sink<FloatRow>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        break;
    case SM_UINT8:
        if (stream) run_single_rows_sink<SingleToByte<true, true>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        else run_single_rows_sink<SingleToByte<true, false>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        break;
    case SM_INT8:
        if (stream) run_single_rows_sink<SingleToByte<false, true>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        else run_single_rows_sink<SingleToByte<false, false>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        break;
    case SM_UINT16:
        if (stream) run_single_rows_sink<SingleToShort<true, true>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        else run_single_rows_sink<SingleToShort<true, false>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        break;
    case SM_INT16:
        if (stream) run_single_rows_sink<SingleToShort<false, true>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        else run_single_rows_sink<SingleToShort<false, false>>(spec, table, runs, input, output, row_begin, row_end, low_y, high_y, low_x, high_x, use_2row, fixed_w, report);
        break;
    default:
        return false;
    }
    return true;
}

template<class T>
static bool run_fir(const StencilSpec& spec, const void* input, void* output, bool correlate, void (*enter_lane)()) {
    // SciPy visits the weights in increasing order for both operations. Only
    // the direction of the samples changes.
    const int64_t height = spec.wshape[0], width = spec.wshape[1];
    Stage<T> st;
    st.grouped = true;
    const T* weights = static_cast<const T*>(spec.weights);
    st.weights.assign(weights, weights + height * width);
    st.weights.resize(st.weights.size() + 4);
    st.least = spec.start[1];
    st.most = spec.start[1] + width - 1;
    Group group;
    group.low = spec.start[0];
    group.high = spec.start[0] + height - 1;
    st.groups.push_back(group);
    for (int64_t j = 0; j < height; ++j) {
        st.tap_rows.push_back({0, correlate ? group.low + j : group.high - j});
        st.runs.push_back({&st.weights[static_cast<size_t>(j * width)], static_cast<uint32_t>(width),
                           static_cast<uint32_t>(j), correlate ? st.least : st.most});
    }
    const bool stream = spec.out_shape.elements * sizeof(T) >= cpu::least_streamed;
    if (correlate) choose_kernels<T, true, 1>(st, spec.out_dtype, stream);
    else choose_kernels<T, true, -1>(st, spec.out_dtype, stream);
    return run_stage(st, spec, input, output, enter_lane);
}

bool run_fir_blocks(const StencilSpec& spec, const void* input, void* output, bool correlate, void (*enter_lane)()) {
    if (!spec.in_shape.elements || !spec.out_shape.elements) return false;
    return spec.out_dtype == SM_FLOAT32 ? run_fir<float>(spec, input, output, correlate, enter_lane)
                                        : run_fir<double>(spec, input, output, correlate, enter_lane);
}
#else
bool run_blocks(const StencilSpec&, const TapTable&, const void*, void*) { return false; }
bool run_blocks_rows(const StencilSpec&, const TapTable&, const void*, void*, uint64_t, uint64_t) { return false; }
bool run_single_rows(const StencilSpec&, const TapTable&, const void*, void*, uint64_t, uint64_t, array::ConvertReport*) { return false; }
bool run_fir_blocks(const StencilSpec&, const void*, void*, bool, void (*)()) { return false; }
#endif
} // namespace sm::detail::dense_correlate
