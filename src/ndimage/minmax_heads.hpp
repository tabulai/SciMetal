#pragma once
// SciPy's sliding minimum and maximum for many lines at once, comparison by
// comparison: NaNs, infinities and zeros of both signs come out as they do there.
//
// SciPy keeps a queue of candidates per line. A new sample that is as good as
// the head empties it; else it drops the worse candidates at the end, up to a
// NaN, and queues up. The head leaves with the window. Only the head is ever a
// result, and its successor has a simple form: nothing since has been as good
// as the head, so it is the best of the samples after it, the last one among
// equals, up to the first NaN; or that NaN, if it comes next. Such a range of
// samples ends one block of `size` samples and begins another, so two running
// extremes that stop at NaNs give it, as in van Herk's algorithm. All of this
// takes selections only, and all lines go at the same pace whatever they hold.
#include "order_simd.hpp"

#include <algorithm>
#include <memory>

namespace sm::detail::ndimage::extreme {

template<class T> struct Bits;
#define SM_DEFINE_BITS(T, INTEGER, VECTOR, MASK, F, U)                                                          \
    template<> struct Bits<T> {                                                                                 \
        using V = VECTOR;                                                                                       \
        using M = MASK;                                                                                         \
        using I = INTEGER;                                                                                      \
        static constexpr size_t count = sizeof(V) / sizeof(T);                                                  \
        static SM_SIMD_INLINE V load(const T* p) noexcept { return vld1q_##F(p); }                              \
        static SM_SIMD_INLINE M load(const I* p) noexcept { return vld1q_##U(p); }                              \
        static SM_SIMD_INLINE void store(T* p, V v) noexcept { vst1q_##F(p, v); }                               \
        static SM_SIMD_INLINE void store(I* p, M v) noexcept { vst1q_##U(p, v); }                               \
        static SM_SIMD_INLINE M splat(int64_t x) noexcept { return vdupq_n_##U(static_cast<I>(x)); }            \
        static SM_SIMD_INLINE M at_least(V a, V b) noexcept { return vcgeq_##F(a, b); }                         \
        static SM_SIMD_INLINE M at_most(V a, V b) noexcept { return vcleq_##F(a, b); }                          \
        static SM_SIMD_INLINE M same(M a, M b) noexcept { return vceqq_##U(a, b); }                             \
        static SM_SIMD_INLINE M numbers(V a) noexcept { return vceqq_##F(a, a); }                               \
        static SM_SIMD_INLINE V pick(M m, V a, V b) noexcept { return vbslq_##F(m, a, b); }                     \
        static SM_SIMD_INLINE M pick(M m, M a, M b) noexcept { return vbslq_##U(m, a, b); }                     \
        static SM_SIMD_INLINE M and_not(M a, M b) noexcept { return vbicq_##U(a, b); }                          \
        static SM_SIMD_INLINE M or_not(M a, M b) noexcept { return vornq_##U(a, b); }                           \
        static SM_SIMD_INLINE M invert(M a) noexcept { return vornq_##U(splat(0), a); }                         \
    };
SM_DEFINE_BITS(double, uint64_t, float64x2_t, uint64x2_t, f64, u64)
SM_DEFINE_BITS(float, uint32_t, float32x4_t, uint32x4_t, f32, u32)
#undef SM_DEFINE_BITS

// Transposes `rows` rows of n values each, going along the lines that lie further
// apart: many of them at once would compete for the same places in the cache.
template<class T> void transpose(const T* from, int64_t from_pitch, int64_t rows, int64_t n, T* to, int64_t to_pitch) noexcept {
    using L = simd::Lanes<T>;
    constexpr int64_t w = L::count;
    static_assert(w == 2 || w == 4);
    const auto square = [&](int64_t r, int64_t t) __attribute__((always_inline)) {
        typename L::V v[4], u[4];
        for (int64_t k = 0; k < w; ++k) v[k] = L::load(from + (r + k) * from_pitch + t);
        if constexpr (w == 2) {
            u[0] = L::zip1(v[0], v[1]), u[1] = L::zip2(v[0], v[1]);
        } else {
            const auto a = L::zip1(v[0], v[2]), b = L::zip1(v[1], v[3]), c = L::zip2(v[0], v[2]), d = L::zip2(v[1], v[3]);
            u[0] = L::zip1(a, b), u[1] = L::zip2(a, b), u[2] = L::zip1(c, d), u[3] = L::zip2(c, d);
        }
        for (int64_t k = 0; k < w; ++k) L::store(to + (t + k) * to_pitch + r, u[k]);
    };
    for (int64_t top = 0; top < rows; top += 64)
        for (int64_t left = 0; left < n; left += 64) {
            const int64_t bottom = std::min(top + 64, rows), right = std::min(left + 64, n);
            const int64_t r_end = top + (bottom - top) / w * w, t_end = left + (right - left) / w * w;
            if (from_pitch >= to_pitch) for (int64_t r = top; r < r_end; r += w) for (int64_t t = left; t < t_end; t += w) square(r, t);
            else for (int64_t t = left; t < t_end; t += w) for (int64_t r = top; r < r_end; r += w) square(r, t);
            for (int64_t r = top; r < bottom; ++r)
                for (int64_t t = r < r_end ? t_end : left; t < right; ++t) to[t * to_pitch + r] = from[r * from_pitch + t];
        }
}

template<class T, bool Max> class Heads {
    using B = Bits<T>;
    using V = typename B::V;
    using M = typename B::M;
    using I = typename B::I;

public:
    // For windows of `size` >= 2 samples, over n lines, at least B::count.
    Heads(int64_t size, size_t n)
        : size_(size), n_(n), pitch_((n + 15) / 16 * 16), values_(new T[pitch_ * static_cast<size_t>(size + 3)]),
          integers_(new I[pitch_ * static_cast<size_t>(2 * size + 3)]) {}

    // row(t) is sample t of every line, 0 <= t < samples. Result y, that of samples
    // y .. y + size - 1, is written to place(y); then done(y) is called.
    template<class Row, class Place, class Done> void run(int64_t samples, Row&& row, Place&& place, Done&& done) {
        for (int64_t block = 0; block < samples; block += size_) {
            const int64_t end = std::min(block + size_, samples);
            for (int64_t t = block; t < end; ++t) {
                const int64_t k = t - block, y = t - size_ + 1;
                T* const out = y < 0 ? value(size_ + 2) : place(y);
                if (t == 0) step<Next::start>(row(t), t, out);
                else if (block == 0) step<Next::none>(row(t), t, out);
                else if (k == size_ - 1) step<Next::began>(row(t), t, out);
                else if (k == 0) step<Next::ended>(row(t), t, out);
                else step<Next::either>(row(t), t, out);
                if (y >= 0) done(y);
            }
            if (end == samples) break;
            for (int64_t k = size_ - 1; k > 0; --k) finish(row(block + k), block + k, k);
        }
    }

private:
    // Where the successor of a head comes from: there is none yet; from the
    // samples that ended the last block; from those that began this one; or from both.
    enum class Next { start, none, ended, began, either };

    static SM_SIMD_INLINE M as_good(V a, V b) noexcept {
        if constexpr (Max) return B::at_least(a, b);
        else return B::at_most(a, b);
    }
    static SM_SIMD_INLINE V quiet(V v) noexcept {  // a float32 goes through double in SciPy
        if constexpr (sizeof(T) == 8) return v;
        else return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(v), B::and_not(B::splat(0x00400000), B::numbers(v))));
    }
    template<class Body> SM_SIMD_INLINE void sweep(Body&& body) const noexcept {
        size_t i = 0;
        for (; i + B::count <= n_; i += B::count) body(i);
        if (i < n_) body(n_ - B::count);  // taking a sample twice changes nothing
    }
    // Rows 1 to size - 1 of the last block: the best from there to its end or the first NaN,
    // its sample number, and whether there was a NaN. Rows 0: the same for the start of
    // this block; rows size: the heads.
    T* value(int64_t row) const noexcept { return values_.get() + static_cast<size_t>(row) * pitch_; }
    I* number(int64_t row) const noexcept { return integers_.get() + static_cast<size_t>(row) * pitch_; }
    I* closed(int64_t row) const noexcept { return integers_.get() + static_cast<size_t>(size_ + 1 + row) * pitch_; }

    template<Next From> void step(const T* __restrict x, int64_t t, T* __restrict out) noexcept {
        const M now = B::splat(t), gone = B::splat(t - size_);
        const int64_t k = t % size_ + 1;
        T* const heads = value(size_);
        I* const taken = number(size_);
        T* const best = value(0);
        I *const best_at = number(0), *const stopped = closed(0);
        const T* const ended = From == Next::ended || From == Next::either ? value(k) : nullptr;
        const I* const ended_at = ended ? number(k) : nullptr;
        const I* const ended_closed = ended ? closed(k) : nullptr;
        sweep([&](size_t i) __attribute__((always_inline)) {
            const V v = B::load(x + i);
            if constexpr (From == Next::start) {
                B::store(heads + i, v), B::store(taken + i, now), B::store(out + i, quiet(v));
                B::store(best + i, v), B::store(best_at + i, now), B::store(stopped + i, B::invert(B::numbers(v)));
                return;
            }
            V head = B::load(heads + i), b = B::load(best + i);
            M at = B::load(taken + i), b_at = B::load(best_at + i), stop = B::load(stopped + i);
            if constexpr (From != Next::none) {
                V next = b;
                M next_at = b_at;
                if constexpr (From != Next::began) next = B::load(ended + i), next_at = B::load(ended_at + i);
                if constexpr (From == Next::either) {
                    const M later = B::and_not(as_good(b, next), B::load(ended_closed + i));
                    next = B::pick(later, b, next);
                    next_at = B::pick(later, b_at, next_at);
                }
                const M left = B::same(at, gone);
                head = B::pick(left, next, head);
                at = B::pick(left, next_at, at);
            }
            const M wins = as_good(v, head);
            head = B::pick(wins, v, head);
            at = B::pick(wins, now, at);
            B::store(heads + i, head), B::store(taken + i, at), B::store(out + i, quiet(head));
            if constexpr (From == Next::ended) {  // the first sample of a block
                b = v, b_at = now, stop = B::invert(B::numbers(v));
            } else {
                const M better = B::and_not(as_good(v, b), stop);
                b = B::pick(better, v, b);
                b_at = B::pick(better, now, b_at);
                stop = B::or_not(stop, B::numbers(v));
            }
            B::store(best + i, b), B::store(best_at + i, b_at), B::store(stopped + i, stop);
        });
    }
    void finish(const T* __restrict x, int64_t t, int64_t k) noexcept {
        const M now = B::splat(t);
        const bool last = k == size_ - 1;
        const T* const after = value(last ? k : k + 1);
        const I *const after_at = number(last ? k : k + 1), *const after_closed = closed(last ? k : k + 1);
        T* const to = value(k);
        I *const to_at = number(k), *const to_closed = closed(k);
        sweep([&](size_t i) __attribute__((always_inline)) {
            const V v = B::load(x + i);
            const M nan = B::invert(B::numbers(v));
            if (last) {
                B::store(to + i, v), B::store(to_at + i, now), B::store(to_closed + i, nan);
                return;
            }
            const V next = B::load(after + i);
            const M keep = as_good(next, v);  // false next to a NaN
            B::store(to + i, B::pick(keep, next, v));
            B::store(to_at + i, B::pick(keep, B::load(after_at + i), now));
            B::store(to_closed + i, B::or_not(nan, B::invert(B::load(after_closed + i))));
        });
    }

    int64_t size_;
    size_t n_, pitch_;
    std::unique_ptr<T[]> values_;
    std::unique_ptr<I[]> integers_;
};

} // namespace sm::detail::ndimage::extreme
