#pragma once
// Transforms of several sequences at once on the CPU, one sequence per vector
// lane: the butterflies need no shuffles.
//
// n values are a polynomial modulo z^n - r. A pass replaces it by its remainders
// modulo z^(n/4) - t, + t, - it and + it with t^4 = r, until constants are left:
// the values at the n-th roots of r, in the order of the passes. The factor t
// belongs to a block, not to an element. r = 1 gives the DFT. With r = i a
// product of polynomials convolves 2n real samples packed as x[k] + i x[k + n]
// ("right-angle convolution") without any further factors. The inverse undoes
// the passes in reverse order, so nothing is ever reordered.
//
// The forward passes leave some blocks negated, always the same ones: that
// cancels in the product of two spectra.
#include <arm_neon.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace sm::detail::signal::lane_fft {

template <class T> struct Simd;
template <> struct Simd<float> {
    using V = float32x4_t;
    static constexpr int64_t lanes = 4;
};
template <> struct Simd<double> {
    using V = float64x2_t;
    static constexpr int64_t lanes = 2;
};
template <class T> using Vec = typename Simd<T>::V;
template <class T> inline constexpr int64_t lanes = Simd<T>::lanes;

inline float32x4_t load(const float* p) { return vld1q_f32(p); }
inline float64x2_t load(const double* p) { return vld1q_f64(p); }
inline float32x4_t splat(const float* p) { return vld1q_dup_f32(p); }
inline float64x2_t splat(const double* p) { return vld1q_dup_f64(p); }
inline void store(float* p, float32x4_t v) { vst1q_f32(p, v); }
inline void store(double* p, float64x2_t v) { vst1q_f64(p, v); }
// a + b c and a - b c, rounded once
inline float32x4_t fma(float32x4_t a, float32x4_t b, float32x4_t c) { return vfmaq_f32(a, b, c); }
inline float64x2_t fma(float64x2_t a, float64x2_t b, float64x2_t c) { return vfmaq_f64(a, b, c); }
inline float32x4_t fms(float32x4_t a, float32x4_t b, float32x4_t c) { return vfmsq_f32(a, b, c); }
inline float64x2_t fms(float64x2_t a, float64x2_t b, float64x2_t c) { return vfmsq_f64(a, b, c); }

// One complex value of every lane; in memory the real parts, then the imaginary parts.
template <class T> struct Point {
    Vec<T> re, im;
};
template <class T> inline constexpr int64_t point_scalars = 2 * lanes<T>;
template <class T> inline Point<T> load_point(const T* p) { return {load(p), load(p + lanes<T>)}; }
template <class T> inline void store_point(T* p, Point<T> z) {
    store(p, z.re);
    store(p + lanes<T>, z.im);
}
template <class T> inline Point<T> times(Point<T> a, Point<T> b) {
    return {fms(a.re * b.re, a.im, b.im), fma(a.re * b.im, a.im, b.re)};
}
template <class T> inline Point<T> times_conj(Point<T> a, Point<T> b) {
    return {fma(a.re * b.re, a.im, b.im), fms(a.im * b.re, a.re, b.im)};
}

// t, t^2 and t^3 of one block.
template <class T> struct Factor {
    T t[6];
};
template <class T> struct Factors {
    Point<T> t, t2, t3;
};
template <class T> inline Factors<T> splat_factors(const Factor<T>& f) {
    return {{splat(f.t), splat(f.t + 1)}, {splat(f.t + 2), splat(f.t + 3)}, {splat(f.t + 4), splat(f.t + 5)}};
}

// a, b -> a + b w, -(a - b w) = b w - a
template <class T> inline void split2(Point<T>& a, Point<T>& b, Point<T> w) {
    const Point<T> bw = times<T>(b, w);
    b = {bw.re - a.re, bw.im - a.im};
    a = {a.re + bw.re, a.im + bw.im};
}
template <class T> inline void split4(Point<T> (&a)[4], const Factors<T>& f) {
    split2<T>(a[0], a[2], f.t2);
    split2<T>(a[1], a[3], f.t2);
    split2<T>(a[0], a[1], f.t);
    split2<T>(a[2], a[3], {-f.t.im, f.t.re});
}
template <class T> inline void join4(Point<T> (&a)[4], const Factors<T>& f) { // 4 times the inverse, without the signs
    const Point<T> p0{a[0].re + a[1].re, a[0].im + a[1].im}, p1{a[0].re - a[1].re, a[0].im - a[1].im};
    const Point<T> p2{a[2].re + a[3].re, a[2].im + a[3].im}, p3{a[2].re - a[3].re, a[2].im - a[3].im};
    a[0] = {p0.re + p2.re, p0.im + p2.im};
    a[1] = times_conj<T>({p1.re + p3.im, p1.im - p3.re}, f.t);
    a[2] = times_conj<T>({p0.re - p2.re, p0.im - p2.im}, f.t2);
    a[3] = times_conj<T>({p1.re - p3.im, p1.im + p3.re}, f.t3);
}

// The factors of transforms modulo z^n - exp(2 pi i turns), n = 4^passes or 2 * 4^passes.
template <class T> struct Table {
    static constexpr int max_passes = 7;
    std::vector<Factor<T>> pass[max_passes];   // of the 4^l blocks of pass l
    std::vector<T> last[max_passes + 1];       // t with t^2 = r of the 4^l blocks of 2 points after l passes
    std::vector<double> turns[max_passes + 1]; // of r of the 4^l blocks after l passes
    explicit Table(double start) {
        const auto put = [](T* at, double angle) {
            at[0] = static_cast<T>(std::cos(2.0 * std::numbers::pi * angle));
            at[1] = static_cast<T>(std::sin(2.0 * std::numbers::pi * angle));
        };
        turns[0] = {start};
        for (int l = 0; l <= max_passes; ++l) {
            for (const double r : turns[l]) {
                T half[2];
                put(half, r / 2);
                last[l].insert(last[l].end(), half, half + 2);
                if (l == max_passes) continue;
                Factor<T> f;
                for (int k = 1; k <= 3; ++k) put(f.t + 2 * (k - 1), r / 4 * k);
                pass[l].push_back(f);
                for (const double part : {0.0, 0.5, 0.25, 0.75}) turns[l + 1].push_back(r / 4 + part);
            }
        }
    }
};
// r = 1, for complex values, and r = i, for pairs of real samples.
template <class T> const Table<T>& plain_table() {
    static const Table<T> table(0.0);
    return table;
}
template <class T> const Table<T>& paired_table() {
    static const Table<T> table(0.25);
    return table;
}

struct Length {
    int passes = 0;
    bool odd = false; // a pass of radix 2 comes last
    static Length of(int log2) { return {log2 / 2, (log2 & 1) != 0}; }
    int log2() const { return 2 * passes + odd; }
    int64_t points() const { return int64_t{1} << log2(); }
};

// The factors of a block: the same in every lane, or for lanes that each have their own r.
template <class T> struct SameRoot {
    const Table<T>& table;
    Factors<T> operator()(int pass, int64_t block) const { return splat_factors(table.pass[pass][static_cast<size_t>(block)]); }
};
template <class T> struct LaneRoots {
    Point<T> shift[Table<T>::max_passes];
    explicit LaneRoots(const double (&turns)[lanes<T>], int passes) {
        double part = 0.25;
        for (int l = 0; l < passes; ++l, part /= 4) {
            T re[lanes<T>], im[lanes<T>];
            for (int64_t k = 0; k < lanes<T>; ++k) {
                re[k] = static_cast<T>(std::cos(2.0 * std::numbers::pi * turns[k] * part));
                im[k] = static_cast<T>(std::sin(2.0 * std::numbers::pi * turns[k] * part));
            }
            shift[l] = {load(re), load(im)};
        }
    }
    Factors<T> operator()(int pass, int64_t block) const {
        const T* plain = plain_table<T>().pass[pass][static_cast<size_t>(block)].t;
        const Point<T> t = times<T>(shift[pass], {splat(plain), splat(plain + 1)}), t2 = times<T>(t, t);
        return {t, t2, times<T>(t2, t)};
    }
};

template <bool Forward, class T, class Roots>
[[gnu::noinline]] void run_pass(T* x, int pass, int64_t h, const Roots& roots) {
    const int64_t blocks = int64_t{1} << (2 * pass), step = h * point_scalars<T>;
    for (int64_t b = 0; b < blocks; ++b, x += 3 * step) {
        const Factors<T> f = roots(pass, b);
        int64_t j = 0;
        for (; j + 2 <= h; j += 2, x += 2 * point_scalars<T>) {
            Point<T> a[4] = {load_point(x), load_point(x + step), load_point(x + 2 * step), load_point(x + 3 * step)};
            T* const x1 = x + point_scalars<T>;
            Point<T> c[4] = {load_point(x1), load_point(x1 + step), load_point(x1 + 2 * step), load_point(x1 + 3 * step)};
            if constexpr (Forward) {
                split4<T>(a, f);
                split4<T>(c, f);
            } else {
                join4<T>(a, f);
                join4<T>(c, f);
            }
            for (int k = 0; k < 4; ++k) {
                store_point(x + k * step, a[k]);
                store_point(x1 + k * step, c[k]);
            }
        }
        for (; j < h; ++j, x += point_scalars<T>) {
            Point<T> a[4] = {load_point(x), load_point(x + step), load_point(x + 2 * step), load_point(x + 3 * step)};
            if constexpr (Forward) split4<T>(a, f);
            else join4<T>(a, f);
            for (int k = 0; k < 4; ++k) store_point(x + k * step, a[k]);
        }
    }
}
template <class T> inline void join2(Point<T>& a, Point<T>& b, Point<T> w) {
    const Point<T> difference{a.re - b.re, a.im - b.im};
    a = {a.re + b.re, a.im + b.im};
    b = times_conj<T>(difference, w);
}
template <bool Forward, class T> [[gnu::noinline]] void run_last_pass(T* x, int passes, const Table<T>& table) {
    const T* w = table.last[passes].data();
    int64_t b = int64_t{1} << (2 * passes);
    for (; b >= 2; b -= 2, w += 4, x += 4 * point_scalars<T>) {
        Point<T> p0 = load_point(x), q0 = load_point(x + point_scalars<T>);
        Point<T> p1 = load_point(x + 2 * point_scalars<T>), q1 = load_point(x + 3 * point_scalars<T>);
        const Point<T> t0{splat(w), splat(w + 1)}, t1{splat(w + 2), splat(w + 3)};
        if constexpr (Forward) {
            split2<T>(p0, q0, t0);
            split2<T>(p1, q1, t1);
        } else {
            join2<T>(p0, q0, t0);
            join2<T>(p1, q1, t1);
        }
        store_point(x, p0);
        store_point(x + point_scalars<T>, q0);
        store_point(x + 2 * point_scalars<T>, p1);
        store_point(x + 3 * point_scalars<T>, q1);
    }
    for (; b; --b, w += 2, x += 2 * point_scalars<T>) {
        Point<T> p = load_point(x), q = load_point(x + point_scalars<T>);
        if constexpr (Forward) split2<T>(p, q, {splat(w), splat(w + 1)});
        else join2<T>(p, q, {splat(w), splat(w + 1)});
        store_point(x, p);
        store_point(x + point_scalars<T>, q);
    }
}

template <class T> void forward(T* x, Length n, const Table<T>& table) {
    for (int l = 0; l < n.passes; ++l) run_pass<true>(x, l, n.points() >> (2 * l + 2), SameRoot<T>{table});
    if (n.odd) run_last_pass<true>(x, n.passes, table);
}
template <class T> void inverse(T* x, Length n, const Table<T>& table) { // n times the inverse
    if (n.odd) run_last_pass<false>(x, n.passes, table);
    for (int l = n.passes - 1; l >= 0; --l) run_pass<false>(x, l, n.points() >> (2 * l + 2), SameRoot<T>{table});
}

// Spectra to multiply by: one value for all lanes, or a point as transformed.
template <class T> struct SameSpectrum {
    const T* values; // real part, imaginary part
    Point<T> operator()(int64_t bin) const { return {splat(values + 2 * bin), splat(values + 2 * bin + 1)}; }
};
template <class T> struct LaneSpectrum {
    const T* points;
    Point<T> operator()(int64_t bin) const { return load_point(points + bin * point_scalars<T>); }
};
// The last pass forward, the product and the first pass back in one sweep.
template <class T, class Roots, class Spectrum>
[[gnu::noinline]] void run_middle4(T* x, int pass, const Roots& roots, const Spectrum& y) {
    const int64_t blocks = int64_t{1} << (2 * pass);
    int64_t b = 0;
    for (; b + 2 <= blocks; b += 2, x += 8 * point_scalars<T>) {
        const Factors<T> f0 = roots(pass, b), f1 = roots(pass, b + 1);
        Point<T> a[4], c[4];
        for (int k = 0; k < 4; ++k) {
            a[k] = load_point(x + k * point_scalars<T>);
            c[k] = load_point(x + (4 + k) * point_scalars<T>);
        }
        split4<T>(a, f0);
        split4<T>(c, f1);
        for (int k = 0; k < 4; ++k) {
            a[k] = times<T>(a[k], y(4 * b + k));
            c[k] = times<T>(c[k], y(4 * (b + 1) + k));
        }
        join4<T>(a, f0);
        join4<T>(c, f1);
        for (int k = 0; k < 4; ++k) {
            store_point(x + k * point_scalars<T>, a[k]);
            store_point(x + (4 + k) * point_scalars<T>, c[k]);
        }
    }
    for (; b < blocks; ++b, x += 4 * point_scalars<T>) {
        const Factors<T> f = roots(pass, b);
        Point<T> a[4];
        for (int k = 0; k < 4; ++k) a[k] = load_point(x + k * point_scalars<T>);
        split4<T>(a, f);
        for (int k = 0; k < 4; ++k) a[k] = times<T>(a[k], y(4 * b + k));
        join4<T>(a, f);
        for (int k = 0; k < 4; ++k) store_point(x + k * point_scalars<T>, a[k]);
    }
}
template <class T, class Spectrum> [[gnu::noinline]] void run_middle2(T* x, int passes, const Table<T>& table, const Spectrum& y) {
    const T* w = table.last[passes].data();
    const int64_t blocks = int64_t{1} << (2 * passes);
    int64_t b = 0;
    for (; b + 2 <= blocks; b += 2, w += 4, x += 4 * point_scalars<T>) {
        const Point<T> t0{splat(w), splat(w + 1)}, t1{splat(w + 2), splat(w + 3)};
        Point<T> p0 = load_point(x), q0 = load_point(x + point_scalars<T>);
        Point<T> p1 = load_point(x + 2 * point_scalars<T>), q1 = load_point(x + 3 * point_scalars<T>);
        split2<T>(p0, q0, t0);
        split2<T>(p1, q1, t1);
        p0 = times<T>(p0, y(2 * b));
        q0 = times<T>(q0, y(2 * b + 1));
        p1 = times<T>(p1, y(2 * b + 2));
        q1 = times<T>(q1, y(2 * b + 3));
        join2<T>(p0, q0, t0);
        join2<T>(p1, q1, t1);
        store_point(x, p0);
        store_point(x + point_scalars<T>, q0);
        store_point(x + 2 * point_scalars<T>, p1);
        store_point(x + 3 * point_scalars<T>, q1);
    }
    for (; b < blocks; ++b, w += 2, x += 2 * point_scalars<T>) {
        const Point<T> t{splat(w), splat(w + 1)};
        Point<T> p = load_point(x), q = load_point(x + point_scalars<T>);
        split2<T>(p, q, t);
        p = times<T>(p, y(2 * b));
        q = times<T>(q, y(2 * b + 1));
        join2<T>(p, q, t);
        store_point(x, p);
        store_point(x + point_scalars<T>, q);
    }
}
// x becomes n times its product with the transform y, which is not read before `ready` returns.
template <class T, class Spectrum, class Ready>
void convolve(T* x, Length n, const Table<T>& table, const Spectrum& y, const Ready& ready) {
    const int outer = n.odd ? n.passes : n.passes - 1;
    for (int l = 0; l < outer; ++l) run_pass<true>(x, l, n.points() >> (2 * l + 2), SameRoot<T>{table});
    ready();
    if (n.odd) run_middle2(x, n.passes, table, y);
    else run_middle4(x, outer, SameRoot<T>{table}, y);
    for (int l = outer - 1; l >= 0; --l) run_pass<false>(x, l, n.points() >> (2 * l + 2), SameRoot<T>{table});
}

// Rows become columns: the lanes' next values and points of consecutive elements are transposes of each other.
inline void transpose(float32x4_t (&r)[4]) {
    const float32x4_t a = vzip1q_f32(r[0], r[2]), b = vzip2q_f32(r[0], r[2]), c = vzip1q_f32(r[1], r[3]), d = vzip2q_f32(r[1], r[3]);
    r[0] = vzip1q_f32(a, c);
    r[1] = vzip2q_f32(a, c);
    r[2] = vzip1q_f32(b, d);
    r[3] = vzip2q_f32(b, d);
}
inline void transpose(float64x2_t (&r)[2]) {
    const float64x2_t a = vzip1q_f64(r[0], r[1]);
    r[1] = vzip2q_f64(r[0], r[1]);
    r[0] = a;
}

} // namespace sm::detail::signal::lane_fft
