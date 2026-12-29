#include "signal/sos_sweep.hpp"
#include "sm/detail/parallel.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numbers>

// Built with -fno-fast-math -ffp-contract=off (src/signal/sources.cmake): every
// rounding below is written out.
namespace sm::detail::signal {
#if defined(__ARM_NEON) && defined(__APPLE__)
namespace {
constexpr uint32_t block = 256; // points per step (exact divisor of 4096 = 65536/16; multiple of 8 & 4)
#define SM_SOS_UNROLL _Pragma("clang loop unroll(full)")

// The C library's cexpf and cexp, which NumPy calls, declared with structures:
// arm64 passes a pair of floats exactly as it passes a complex number.
struct Pair32 {
    float re, im;
};
struct Pair64 {
    double re, im;
};
extern "C" Pair32 sm_libm_cexpf(Pair32) __asm__("_cexpf");
extern "C" Pair64 sm_libm_cexp(Pair64) __asm__("_cexp");
inline Pair32 exponential(float re, float im) { return sm_libm_cexpf({re, im}); }
inline Pair64 exponential(double re, double im) { return sm_libm_cexp({re, im}); }

// The few vector operations below for either precision.
struct F32 {
    using scalar = float;
    using vector = float32x4_t;
    using mask = uint32x4_t;
    static constexpr uint32_t width = 4;
    static vector load(const float* p) { return vld1q_f32(p); }
    static void store(float* p, vector v) { vst1q_f32(p, v); }
    static void interleave(float* p, vector a, vector b) { vst2q_f32(p, (float32x4x2_t{{a, b}})); }
    static vector all(float x) { return vdupq_n_f32(x); }
    static vector add(vector a, vector b) { return vaddq_f32(a, b); }
    static vector mul(vector a, vector b) { return vmulq_f32(a, b); }
    static vector div(vector a, vector b) { return vdivq_f32(a, b); }
    static vector neg(vector a) { return vnegq_f32(a); }
    static vector fma(vector a, vector b, vector c) { return vfmaq_f32(a, b, c); } // a + b * c
    static vector fms(vector a, vector b, vector c) { return vfmsq_f32(a, b, c); } // a - b * c
    static vector vmin(vector a, vector b) { return vminq_f32(a, b); }
    static vector vmax(vector a, vector b) { return vmaxq_f32(a, b); }
    static float hmin(vector a) { return vminvq_f32(a); }
    static float hmax(vector a) { return vmaxvq_f32(a); }
    static mask abs_ge(vector a, vector b) { return vcageq_f32(a, b); }
    static vector select(mask m, vector a, vector b) { return vbslq_f32(m, a, b); }
    static vector negate_unless(mask m, vector a) {
        return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a), vbicq_u32(vdupq_n_u32(0x80000000u), m)));
    }
    static vector peak(vector p, vector a) { return vmaxq_f32(p, vabsq_f32(a)); } // NaN stays
    static bool finite(vector p) { return vmaxvq_f32(p) <= std::numeric_limits<float>::max(); }
};
struct F64 {
    using scalar = double;
    using vector = float64x2_t;
    using mask = uint64x2_t;
    static constexpr uint32_t width = 2;
    static vector load(const double* p) { return vld1q_f64(p); }
    static void store(double* p, vector v) { vst1q_f64(p, v); }
    static void interleave(double* p, vector a, vector b) { vst2q_f64(p, (float64x2x2_t{{a, b}})); }
    static vector all(double x) { return vdupq_n_f64(x); }
    static vector add(vector a, vector b) { return vaddq_f64(a, b); }
    static vector mul(vector a, vector b) { return vmulq_f64(a, b); }
    static vector div(vector a, vector b) { return vdivq_f64(a, b); }
    static vector neg(vector a) { return vnegq_f64(a); }
    static vector fma(vector a, vector b, vector c) { return vfmaq_f64(a, b, c); }
    static vector fms(vector a, vector b, vector c) { return vfmsq_f64(a, b, c); }
    static vector vmin(vector a, vector b) { return vminq_f64(a, b); }
    static vector vmax(vector a, vector b) { return vmaxq_f64(a, b); }
    static double hmin(vector a) { return vminvq_f64(a); }
    static double hmax(vector a) { return vmaxvq_f64(a); }
    static mask abs_ge(vector a, vector b) { return vcageq_f64(a, b); }
    static vector select(mask m, vector a, vector b) { return vbslq_f64(m, a, b); }
    static vector negate_unless(mask m, vector a) {
        return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(a), vbicq_u64(vdupq_n_u64(1ull << 63), m)));
    }
    static vector peak(vector p, vector a) { return vmaxq_f64(p, vabsq_f64(a)); }
    static bool finite(vector p) { return vmaxvq_f64(p) <= std::numeric_limits<double>::max(); }
};

template <class V>
struct Planes {
    alignas(64) typename V::scalar re[block + 16], im[block + 16];
};
template <class V>
struct Complex {
    typename V::vector re, im;
};

// Vectorized bit-exact exp(-i * radians) for float32 using double-precision
// Cody-Waite reduction + degree-13/12 Taylor polynomials on [-pi/4, pi/4].
// Evaluates 4 points per iteration (2 float64x2_t -> 16-byte vst1q_f32 stores)
// for high FMA ILP; max Taylor error <= 4e-13 with margin 1e-11 gives <0.03% fallbacks.
[[gnu::noinline]] bool phases_f32_fast(const float* radians, uint32_t n, float* re_out, float* im_out,
                                       bool& nonzero_im) {
    alignas(64) static constexpr double sc[12] = {
        -1.0 / 6.0, -0.5,
        1.0 / 120.0, 1.0 / 24.0,
        -1.0 / 5040.0, -1.0 / 720.0,
        1.0 / 362880.0, 1.0 / 40320.0,
        -1.0 / 39916800.0, -1.0 / 3628800.0,
        1.0 / 6227020800.0, 1.0 / 479001600.0,
    };
    const float64x2_t inv_pi2 = vdupq_n_f64(0.636619772367581382432888403855);
    const float64x2_t pi2_hi = vdupq_n_f64(1.5707963267948965579989817342720925807952880859375);
    const float64x2_t pi2_mid = vdupq_n_f64(6.1232339957367658861303296613750014646421275244551e-17);
    const float64x2_t max_arg = vdupq_n_f64(1e6), zero_d = vdupq_n_f64(0.0);
    const float64x2_t rel_eps = vdupq_n_f64(1e-11), abs_eps = vdupq_n_f64(1e-13);
    const float64x2_t one_d = vdupq_n_f64(1.0);
    const uint64x2_t one_u = vdupq_n_u64(1), sign_mask = vdupq_n_u64(1ull << 63);
    const float64x2_t sc1 = vld1q_f64(sc + 0), sc2 = vld1q_f64(sc + 2), sc3 = vld1q_f64(sc + 4);
    const float64x2_t sc4 = vld1q_f64(sc + 6), sc5 = vld1q_f64(sc + 8), sc6 = vld1q_f64(sc + 10);

    bool all_finite = true;
    float32x4_t min_abs_im = vdupq_n_f32(1.0f);
    uint32x4_t any_bad = vdupq_n_u32(0);
    alignas(64) uint32_t bad_flags[block];

    const auto eval2 = [&](float32x2_t rad2, float32x2_t& c_out, float32x2_t& s_out,
                           uint32x2_t& bad_out) __attribute__((always_inline)) {
        const float64x2_t x = vcvt_f64_f32(vneg_f32(rad2));
        const float64x2_t ax = vabsq_f64(x);
        const uint64x2_t in_range = vandq_u64(vcgtq_f64(ax, zero_d), vcleq_f64(ax, max_arg));
        const float64x2_t xs = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(x), in_range));
        const float64x2_t kf = vrndnq_f64(vmulq_f64(xs, inv_pi2));
        const uint64x2_t qu = vreinterpretq_u64_s64(vcvtq_s64_f64(kf));
        const float64x2_t r = vfmsq_f64(vfmsq_f64(xs, kf, pi2_hi), kf, pi2_mid);
        const float64x2_t r2 = vmulq_f64(r, r), r4 = vmulq_f64(r2, r2);
        const float64x2_t s12 = vfmaq_laneq_f64(vdupq_laneq_f64(sc1, 0), r2, sc2, 0);
        const float64x2_t s34 = vfmaq_laneq_f64(vdupq_laneq_f64(sc3, 0), r2, sc4, 0);
        const float64x2_t s56 = vfmaq_laneq_f64(vdupq_laneq_f64(sc5, 0), r2, sc6, 0);
        const float64x2_t sp = vfmaq_f64(r, vmulq_f64(r, r2), vfmaq_f64(s12, r4, vfmaq_f64(s34, r4, s56)));
        const float64x2_t c12 = vfmaq_laneq_f64(vdupq_laneq_f64(sc1, 1), r2, sc2, 1);
        const float64x2_t c34 = vfmaq_laneq_f64(vdupq_laneq_f64(sc3, 1), r2, sc4, 1);
        const float64x2_t c56 = vfmaq_laneq_f64(vdupq_laneq_f64(sc5, 1), r2, sc6, 1);
        const float64x2_t cp = vfmaq_f64(one_d, r2, vfmaq_f64(c12, r4, vfmaq_f64(c34, r4, c56)));
        const uint64x2_t swap = vtstq_u64(qu, one_u);
        const uint64x2_t neg_c = vandq_u64(vshlq_n_u64(vaddq_u64(qu, one_u), 62), sign_mask);
        const uint64x2_t neg_s = vandq_u64(vshlq_n_u64(qu, 62), sign_mask);
        const float64x2_t cv = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swap, sp, cp)), neg_c));
        const float64x2_t sv = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swap, cp, sp)), neg_s));
        const float64x2_t ec = vfmaq_f64(abs_eps, vabsq_f64(cv), rel_eps);
        const float64x2_t es = vfmaq_f64(abs_eps, vabsq_f64(sv), rel_eps);
        const float32x2_t clo = vcvt_f32_f64(vsubq_f64(cv, ec)), chi = vcvt_f32_f64(vaddq_f64(cv, ec));
        const float32x2_t slo = vcvt_f32_f64(vsubq_f64(sv, es)), shi = vcvt_f32_f64(vaddq_f64(sv, es));
        c_out = clo;
        s_out = slo;
        const uint32x2_t diff = vorr_u32(veor_u32(vreinterpret_u32_f32(clo), vreinterpret_u32_f32(chi)),
                                         veor_u32(vreinterpret_u32_f32(slo), vreinterpret_u32_f32(shi)));
        bad_out = vorr_u32(vmvn_u32(vmovn_u64(in_range)), diff);
    };

    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t rad4 = vld1q_f32(radians + i);
        float32x2_t c0, s0, c1, s1;
        uint32x2_t b0, b1;
        eval2(vget_low_f32(rad4), c0, s0, b0);
        eval2(vget_high_f32(rad4), c1, s1, b1);
        const float32x4_t cv4 = vcombine_f32(c0, c1), sv4 = vcombine_f32(s0, s1);
        const uint32x4_t bad4 = vcombine_u32(b0, b1);
        vst1q_f32(re_out + i, cv4);
        vst1q_f32(im_out + i, sv4);
        min_abs_im = vminq_f32(min_abs_im, vabsq_f32(sv4));
        any_bad = vorrq_u32(any_bad, bad4);
        vst1q_u32(bad_flags + i, bad4);
    }
    if (vmaxvq_u32(any_bad)) [[unlikely]] {
        for (uint32_t j = 0; j < i; ++j) {
            if (!bad_flags[j]) continue;
            const float r = radians[j];
            if (!std::isfinite(r)) all_finite = false;
            const auto val = exponential(0.0f, -r);
            re_out[j] = val.re;
            im_out[j] = val.im;
            if (!(std::fabs(val.im) >= 0x1p-40f)) min_abs_im = vdupq_n_f32(0.0f);
        }
    }
    for (; i < n; ++i) {
        const float r = radians[i];
        if (!std::isfinite(r)) all_finite = false;
        const auto v = exponential(0.0f, -r);
        re_out[i] = v.re;
        im_out[i] = v.im;
        if (!(std::fabs(v.im) >= 0x1p-40f)) min_abs_im = vdupq_n_f32(0.0f);
    }
    nonzero_im = vminvq_f32(min_abs_im) >= 0x1p-40f;
    return all_finite;
}

// w and exp(-iw) of points [first, first + n), padded to a multiple of 2*V::width
// with copies of the last point. Returns whether every phase is finite.
template <class V>
bool phases(const SweepGrid& grid, uint64_t first, uint32_t n, typename V::scalar* frequencies, Planes<V>& z,
            bool& nonzero_im) {
    using T = typename V::scalar;
    alignas(64) T radians[block];
    const T back = static_cast<T>(grid.rate / (2 * std::numbers::pi));
    const auto vback = V::all(back);
    const bool unit_back = (back == T(1));
    if (grid.points) {
        const T* points = static_cast<const T*>(grid.points) + first;
        const T turn = static_cast<T>(2 * std::numbers::pi), rate = static_cast<T>(grid.rate);
        const auto vturn = V::all(turn), vrate = V::all(rate);
        uint32_t i = 0;
        if (unit_back) {
            for (; i + 2 * V::width <= n; i += 2 * V::width) {
                const auto r0 = V::div(V::mul(vturn, V::load(points + i)), vrate);
                const auto r1 = V::div(V::mul(vturn, V::load(points + i + V::width)), vrate);
                V::store(radians + i, r0);
                V::store(radians + i + V::width, r1);
                V::store(frequencies + first + i, r0);
                V::store(frequencies + first + i + V::width, r1);
            }
            for (; i < n; ++i) {
                const T r = turn * points[i] / rate;
                radians[i] = r;
                frequencies[first + i] = r;
            }
        } else {
            for (; i + 2 * V::width <= n; i += 2 * V::width) {
                const auto r0 = V::div(V::mul(vturn, V::load(points + i)), vrate);
                const auto r1 = V::div(V::mul(vturn, V::load(points + i + V::width)), vrate);
                V::store(radians + i, r0);
                V::store(radians + i + V::width, r1);
                V::store(frequencies + first + i, V::mul(r0, vback));
                V::store(frequencies + first + i + V::width, V::mul(r1, vback));
            }
            for (; i < n; ++i) {
                const T r = turn * points[i] / rate;
                radians[i] = r;
                frequencies[first + i] = r * back;
            }
        }
    } else {
        const float64x2_t vstep = vdupq_n_f64(grid.step), vtwo = vdupq_n_f64(2.0);
        float64x2_t idx = {static_cast<double>(first), static_cast<double>(first + 1)};
        uint32_t i = 0;
        if constexpr (std::is_same_v<V, F32>) {
            for (; i + 4 <= n; i += 4) {
                const float32x2_t lo = vcvt_f32_f64(vmulq_f64(idx, vstep));
                idx = vaddq_f64(idx, vtwo);
                const float32x2_t hi = vcvt_f32_f64(vmulq_f64(idx, vstep));
                idx = vaddq_f64(idx, vtwo);
                const float32x4_t r = vcombine_f32(lo, hi);
                vst1q_f32(radians + i, r);
                vst1q_f32(frequencies + first + i, unit_back ? r : vmulq_f32(r, vback));
            }
        } else {
            for (; i + 2 <= n; i += 2) {
                const float64x2_t r = vmulq_f64(idx, vstep);
                idx = vaddq_f64(idx, vtwo);
                vst1q_f64(radians + i, r);
                vst1q_f64(frequencies + first + i, unit_back ? r : vmulq_f64(r, vback));
            }
        }
        for (; i < n; ++i) {
            const T r = static_cast<T>(static_cast<double>(first + i) * grid.step);
            radians[i] = r;
            frequencies[first + i] = unit_back ? r : r * back;
        }
    }

    bool all_finite = true;
    if constexpr (std::is_same_v<V, F32>) {
        all_finite = phases_f32_fast(radians, n, z.re, z.im, nonzero_im);
    } else {
        bool nz = true;
        for (uint32_t j = 0; j < n; ++j) {
            if (!std::isfinite(radians[j])) all_finite = false;
            const auto value = exponential(T(0), -radians[j]);
            z.re[j] = value.re;
            z.im[j] = value.im;
            if (!(std::fabs(value.im) >= 0x1p-200)) nz = false;
        }
        nonzero_im = nz;
    }
    const uint32_t padded = (n + 2 * V::width - 1) & ~(2 * V::width - 1);
    for (uint32_t j = n; j < padded; ++j) z.re[j] = z.re[n - 1], z.im[j] = z.im[n - 1];
    return all_finite;
}

// c0 + z * (c1 + z * c2) as numpy.polynomial's polyval evaluates it.
// When NonZeroB holds (|c1| >= 2^-20, |c2| in [2^-20, 2^20], |im| >= 2^-40 for f32),
// neither c2*im nor fma(b*re, a, im) can ever evaluate to -0.0, so both +0.0 ops are exact no-ops.
template <class V, bool FiniteAndNonZeroC1, bool NonZeroB, class X = typename V::vector>
inline Complex<V> polynomial(X c0, X c1, X c2, X re, X im, X negative_im, X zero) {
    if constexpr (FiniteAndNonZeroC1) {
        const X a = V::add(c1, V::mul(c2, re));
        if constexpr (NonZeroB) {
            const X b = V::mul(c2, im);
            return {V::add(c0, V::fma(V::mul(b, negative_im), a, re)), V::fma(V::mul(b, re), a, im)};
        } else {
            const X b = V::add(zero, V::mul(c2, im));
            return {V::add(c0, V::fma(V::mul(b, negative_im), a, re)), V::add(zero, V::fma(V::mul(b, re), a, im))};
        }
    } else {
        const X a = V::add(c1, V::fma(V::mul(zero, negative_im), c2, re));
        const X b = V::add(zero, V::fma(V::mul(zero, re), c2, im));
        return {V::add(c0, V::fma(V::mul(b, negative_im), a, re)), V::add(zero, V::fma(V::mul(b, re), a, im))};
    }
}

// Smith's division with NumPy's branches: the larger denominator part divides.
template <class V, class X = typename V::vector>
inline Complex<V> quotient(Complex<V> num, Complex<V> den, X one) {
    const auto real = V::abs_ge(den.re, den.im);
    const X large = V::select(real, den.re, den.im), small = V::select(real, den.im, den.re);
    const X u = V::select(real, num.re, num.im), v = V::select(real, num.im, num.re);
    const X ratio = V::div(small, large);
    const X scale = V::div(one, V::fma(large, small, ratio));
    return {V::mul(V::fma(u, v, ratio), scale),
            V::mul(V::fms(V::negate_unless(real, v), V::negate_unless(real, u), ratio), scale)};
}

// Interval-proven section-outer cascade for finite z and nonzero c1:
// Precomputes the bounding box of z over the block once (~15 ns), then proves per section via
// an exact Lipschitz + FP-rounding margin whether |den.re| > |den.im| (cls=0) or |den.im| > |den.re|
// (cls=1) holds strictly at every frequency in the block. Proven sections (~96-98% on smooth grids)
// run branch-free quotient loops without facge/bsl/bcax (~8.3 cyc/sec-vec vs 10.3); mixed/random
// sections use exact branchless quotient<V>. Bit-identical to NumPy/SciPy everywhere.
template <class T>
inline int classify_section_block(const T* c, double xm, double ym, double rad, double r_bound, bool box_ok) {
    if (!box_ok) return 2;
    const double a1 = static_cast<double>(c[4]), a2 = static_cast<double>(c[5]);
    const double M = 1.0 + std::fabs(a1) * r_bound + std::fabs(a2) * r_bound * r_bound;
    if (!(M < 1e20)) return 2;
    const double dr = 1.0 + a1 * xm + a2 * (xm * xm - ym * ym);
    const double di = a1 * ym + 2.0 * a2 * xm * ym;
    const double L = (std::fabs(a1) + 2.0 * std::fabs(a2) * r_bound) * rad;
    const double err = std::is_same_v<T, float> ? (1.5e-5 * M + 1e-30) : (1e-12 * M + 1e-250);
    const double margin = 2.0 * (L + err);
    const double adr = std::fabs(dr), adi = std::fabs(di);
    if (adr - adi > margin) return 0;
    if (adi - adr > margin) return 1;
    return 2;
}

template <class V, bool NonZeroB, int Mode, int Branch> // Mode: 0=first, 1=mid, 2=last, 3=only
static inline __attribute__((always_inline)) void sec_loop_interval(
    const typename V::scalar* c, const typename V::scalar* zre, const typename V::scalar* zim,
    const typename V::scalar* znim, uint32_t n, uint32_t padded, typename V::scalar* hre, typename V::scalar* him,
    typename V::scalar* out, typename V::vector& peak) {
    using T = typename V::scalar;
    using X = typename V::vector;
    constexpr uint32_t W = V::width;
    const X zero = V::all(0), one = V::all(1);
    const X b0 = V::all(c[0]), b1 = V::all(c[1]), b2 = V::all(c[2]);
    const X a1 = V::all(c[4]), a2 = V::all(c[5]);

    const auto eval_one = [&](uint32_t j) __attribute__((always_inline)) -> Complex<V> {
        const X re = V::load(zre + j), im = V::load(zim + j), nim = V::load(znim + j);
        const Complex<V> d = polynomial<V, true, NonZeroB>(one, a1, a2, re, im, nim, zero);
        if constexpr (Branch == 0) {
            const X rat = V::div(d.im, d.re);
            const Complex<V> num = polynomial<V, true, NonZeroB>(b0, b1, b2, re, im, nim, zero);
            const X sc = V::div(one, V::fma(d.re, d.im, rat));
            return {V::mul(V::fma(num.re, num.im, rat), sc), V::mul(V::fms(num.im, num.re, rat), sc)};
        } else if constexpr (Branch == 1) {
            const X rat = V::div(d.re, d.im);
            const Complex<V> num = polynomial<V, true, NonZeroB>(b0, b1, b2, re, im, nim, zero);
            const X sc = V::div(one, V::fma(d.im, d.re, rat));
            // fms(-num.re, -num.im, rat) == fma(-num.re, num.im, rat) bit-for-bit in IEEE-754.
            return {V::mul(V::fma(num.im, num.re, rat), sc), V::mul(V::fma(V::neg(num.re), num.im, rat), sc)};
        } else {
            return quotient<V>(polynomial<V, true, NonZeroB>(b0, b1, b2, re, im, nim, zero), d, one);
        }
    };

    const auto mul_h = [&](X& hr, X& hi, Complex<V> row) __attribute__((always_inline)) {
        const X nhr = V::fma(V::neg(V::mul(hi, row.im)), hr, row.re);
        const X nhi = V::fma(V::mul(hi, row.re), hr, row.im);
        hr = nhr;
        hi = nhi;
    };

    const auto store_vec = [&](uint32_t j, X hr, X hi) __attribute__((always_inline)) {
        peak = V::peak(V::peak(peak, hr), hi);
        if (j + W <= n) {
            V::interleave(out + 2 * j, hr, hi);
        } else {
            alignas(32) T tr[W], ti[W];
            V::store(tr, hr);
            V::store(ti, hi);
            for (uint32_t l = 0; j + l < n; ++l) {
                out[2 * (j + l)] = tr[l];
                out[2 * (j + l) + 1] = ti[l];
            }
        }
    };

    if constexpr (Mode == 0) {
        for (uint32_t i = 0; i < padded; i += 2 * W) {
            const Complex<V> q0 = eval_one(i);
            X hr0 = one, hi0 = zero;
            mul_h(hr0, hi0, q0);
            V::store(hre + i, hr0);
            V::store(him + i, hi0);
            const Complex<V> q1 = eval_one(i + W);
            X hr1 = one, hi1 = zero;
            mul_h(hr1, hi1, q1);
            V::store(hre + i + W, hr1);
            V::store(him + i + W, hi1);
        }
    } else if constexpr (Mode == 1) {
        for (uint32_t i = 0; i < padded; i += 2 * W) {
            const Complex<V> q0 = eval_one(i);
            X hr0 = V::load(hre + i), hi0 = V::load(him + i);
            mul_h(hr0, hi0, q0);
            V::store(hre + i, hr0);
            V::store(him + i, hi0);
            const Complex<V> q1 = eval_one(i + W);
            X hr1 = V::load(hre + i + W), hi1 = V::load(him + i + W);
            mul_h(hr1, hi1, q1);
            V::store(hre + i + W, hr1);
            V::store(him + i + W, hi1);
        }
    } else if constexpr (Mode == 2) {
        uint32_t i = 0;
        for (; i + 2 * W <= n; i += 2 * W) {
            const Complex<V> q0 = eval_one(i);
            X hr0 = V::load(hre + i), hi0 = V::load(him + i);
            mul_h(hr0, hi0, q0);
            peak = V::peak(V::peak(peak, hr0), hi0);
            V::interleave(out + 2 * i, hr0, hi0);
            const Complex<V> q1 = eval_one(i + W);
            X hr1 = V::load(hre + i + W), hi1 = V::load(him + i + W);
            mul_h(hr1, hi1, q1);
            peak = V::peak(V::peak(peak, hr1), hi1);
            V::interleave(out + 2 * (i + W), hr1, hi1);
        }
        for (; i < n; i += W) {
            const Complex<V> q = eval_one(i);
            X hr = V::load(hre + i), hi = V::load(him + i);
            mul_h(hr, hi, q);
            store_vec(i, hr, hi);
        }
    } else { // Mode == 3 (single section)
        uint32_t i = 0;
        for (; i + 2 * W <= n; i += 2 * W) {
            const Complex<V> q0 = eval_one(i);
            X hr0 = one, hi0 = zero;
            mul_h(hr0, hi0, q0);
            peak = V::peak(V::peak(peak, hr0), hi0);
            V::interleave(out + 2 * i, hr0, hi0);
            const Complex<V> q1 = eval_one(i + W);
            X hr1 = one, hi1 = zero;
            mul_h(hr1, hi1, q1);
            peak = V::peak(V::peak(peak, hr1), hi1);
            V::interleave(out + 2 * (i + W), hr1, hi1);
        }
        for (; i < n; i += W) {
            const Complex<V> q = eval_one(i);
            X hr = one, hi = zero;
            mul_h(hr, hi, q);
            store_vec(i, hr, hi);
        }
    }
}

template <class V, bool NonZeroB>
[[gnu::noinline]] bool cascade_and_store_interval(const typename V::scalar* sections, uint32_t section_count,
                                                  const Planes<V>& z, uint32_t n, typename V::scalar* out) {
    using T = typename V::scalar;
    using X = typename V::vector;
    constexpr uint32_t W = V::width;
    const uint32_t padded = (n + 2 * W - 1) & ~(2 * W - 1);
    alignas(64) T hre[block + 16], him[block + 16], znim[block + 16];

    X vmin_r = V::load(z.re), vmax_r = vmin_r;
    X vmin_i = V::load(z.im), vmax_i = vmin_i;
    for (uint32_t i = 0; i < padded; i += 2 * W) {
        const X r0 = V::load(z.re + i), r1 = V::load(z.re + i + W);
        const X m0 = V::load(z.im + i), m1 = V::load(z.im + i + W);
        vmin_r = V::vmin(vmin_r, V::vmin(r0, r1));
        vmax_r = V::vmax(vmax_r, V::vmax(r0, r1));
        vmin_i = V::vmin(vmin_i, V::vmin(m0, m1));
        vmax_i = V::vmax(vmax_i, V::vmax(m0, m1));
        V::store(znim + i, V::neg(m0));
        V::store(znim + i + W, V::neg(m1));
    }
    const double xmin = static_cast<double>(V::hmin(vmin_r)), xmax = static_cast<double>(V::hmax(vmax_r));
    const double ymin = static_cast<double>(V::hmin(vmin_i)), ymax = static_cast<double>(V::hmax(vmax_i));
    const double xm = 0.5 * (xmin + xmax), ym = 0.5 * (ymin + ymax);
    const double dx = 0.5 * (xmax - xmin), dy = 0.5 * (ymax - ymin);
    const double rad = std::is_same_v<T, float> ? (std::hypot(dx, dy) + 1e-7)
                                                : (std::hypot(dx, dy) * (1.0 + 1e-12) + 1e-15);
    const double mx = std::max(std::fabs(xmin), std::fabs(xmax));
    const double my = std::max(std::fabs(ymin), std::fabs(ymax));
    const double r_bound = std::hypot(mx, my) + 1e-6;
    const bool box_ok = (mx <= 2.0 && my <= 2.0);

    X peak = V::all(0);
    auto dispatch = [&]<int Mode>(const T* c) __attribute__((always_inline)) {
        const int cls = classify_section_block<T>(c, xm, ym, rad, r_bound, box_ok);
        if (cls == 0) sec_loop_interval<V, NonZeroB, Mode, 0>(c, z.re, z.im, znim, n, padded, hre, him, out, peak);
        else if (cls == 1) sec_loop_interval<V, NonZeroB, Mode, 1>(c, z.re, z.im, znim, n, padded, hre, him, out, peak);
        else sec_loop_interval<V, NonZeroB, Mode, 2>(c, z.re, z.im, znim, n, padded, hre, him, out, peak);
    };
    if (section_count == 1) {
        dispatch.template operator()<3>(sections);
    } else {
        dispatch.template operator()<0>(sections);
        for (uint32_t s = 1; s + 1 < section_count; ++s) dispatch.template operator()<1>(sections + 6 * s);
        dispatch.template operator()<2>(sections + 6 * (section_count - 1));
    }
    return V::finite(peak);
}

// Fallback register-resident 3-vector cascade for non-finite z or zero c1.
template <class V, bool FastPoly, bool NonZeroB>
[[gnu::noinline]] bool cascade_and_store(const typename V::scalar* sections, uint32_t section_count, const Planes<V>& z,
                                         uint32_t n, typename V::scalar* out) {
    using X = typename V::vector;
    constexpr uint32_t W = V::width;
    const X zero = V::all(0), one = V::all(1);
    X peak = zero;

    const auto mul_h = [&](X& hr, X& hi, Complex<V> row) __attribute__((always_inline)) {
        const X nhr = V::fma(V::neg(V::mul(hi, row.im)), hr, row.re);
        const X nhi = V::fma(V::mul(hi, row.re), hr, row.im);
        hr = nhr;
        hi = nhi;
    };

    const auto store_vec = [&](uint32_t i, X hr, X hi) __attribute__((always_inline)) {
        peak = V::peak(V::peak(peak, hr), hi);
        if (i + W <= n) {
            V::interleave(out + 2 * i, hr, hi);
        } else {
            alignas(32) typename V::scalar tr[W], ti[W];
            V::store(tr, hr);
            V::store(ti, hi);
            for (uint32_t l = 0; i + l < n; ++l) {
                out[2 * (i + l)] = tr[l];
                out[2 * (i + l) + 1] = ti[l];
            }
        }
    };

    uint32_t i = 0;
    for (; i + 3 * W <= n; i += 3 * W) {
        const X re0 = V::load(z.re + i), im0 = V::load(z.im + i), nim0 = V::neg(im0);
        const X re1 = V::load(z.re + i + W), im1 = V::load(z.im + i + W), nim1 = V::neg(im1);
        const X re2 = V::load(z.re + i + 2 * W), im2 = V::load(z.im + i + 2 * W), nim2 = V::neg(im2);
        X hr0 = one, hi0 = zero, hr1 = one, hi1 = zero, hr2 = one, hi2 = zero;
        for (uint32_t s = 0; s < section_count; ++s) {
            const auto* c = sections + 6 * s;
            const X b0 = V::all(c[0]), b1 = V::all(c[1]), b2 = V::all(c[2]);
            const X a1 = V::all(c[4]), a2 = V::all(c[5]);
            mul_h(hr0, hi0,
                  quotient<V>(polynomial<V, FastPoly, NonZeroB>(b0, b1, b2, re0, im0, nim0, zero),
                              polynomial<V, FastPoly, NonZeroB>(one, a1, a2, re0, im0, nim0, zero), one));
            mul_h(hr1, hi1,
                  quotient<V>(polynomial<V, FastPoly, NonZeroB>(b0, b1, b2, re1, im1, nim1, zero),
                              polynomial<V, FastPoly, NonZeroB>(one, a1, a2, re1, im1, nim1, zero), one));
            mul_h(hr2, hi2,
                  quotient<V>(polynomial<V, FastPoly, NonZeroB>(b0, b1, b2, re2, im2, nim2, zero),
                              polynomial<V, FastPoly, NonZeroB>(one, a1, a2, re2, im2, nim2, zero), one));
        }
        peak = V::peak(V::peak(peak, hr0), hi0);
        peak = V::peak(V::peak(peak, hr1), hi1);
        peak = V::peak(V::peak(peak, hr2), hi2);
        V::interleave(out + 2 * i, hr0, hi0);
        V::interleave(out + 2 * (i + W), hr1, hi1);
        V::interleave(out + 2 * (i + 2 * W), hr2, hi2);
    }
    for (; i < n; i += W) {
        const X re = V::load(z.re + i), im = V::load(z.im + i), nim = V::neg(im);
        X hr = one, hi = zero;
        for (uint32_t s = 0; s < section_count; ++s) {
            const auto* c = sections + 6 * s;
            const X b0 = V::all(c[0]), b1 = V::all(c[1]), b2 = V::all(c[2]);
            const X a1 = V::all(c[4]), a2 = V::all(c[5]);
            mul_h(hr, hi,
                  quotient<V>(polynomial<V, FastPoly, NonZeroB>(b0, b1, b2, re, im, nim, zero),
                              polynomial<V, FastPoly, NonZeroB>(one, a1, a2, re, im, nim, zero), one));
        }
        store_vec(i, hr, hi);
    }
    return V::finite(peak);
}

template <class V, class Step>
bool sweep(uint64_t count, uint64_t work_per_point, const Step& step) {
    const uint64_t blocks = (count + block - 1) / block;
    const unsigned lanes = static_cast<unsigned>(
        std::min<uint64_t>(blocks, parallel::choose_lanes(count * work_per_point, 1u << 14)));
    if (lanes <= 1) {
        Planes<V> z;
        for (uint64_t first = 0; first < count; first += block) {
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(block, count - first));
            if (!step(first, n, z)) return false;
        }
        return true;
    }
    const uint64_t claim = std::clamp<uint64_t>(blocks / (uint64_t{lanes} * 4), 1, 4);
    const uint64_t tail_start = (blocks > uint64_t{lanes} * 4) ? (blocks - uint64_t{lanes} * 4) : 0;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> good{true};
    parallel::run_lanes(lanes, [&](unsigned) {
        Planes<V> z;
        while (good.load(std::memory_order_relaxed)) {
            const uint64_t cur = next.load(std::memory_order_relaxed);
            if (cur >= blocks) break;
            const uint64_t take = (cur < tail_start) ? claim : 1;
            const uint64_t first_b = next.fetch_add(take, std::memory_order_relaxed);
            if (first_b >= blocks) break;
            const uint64_t stop_b = std::min(blocks, first_b + take);
            for (uint64_t b = first_b; b < stop_b; ++b) {
                const uint64_t first = b * block;
                const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(block, count - first));
                if (!step(first, n, z)) {
                    good.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        }
    });
    return good.load(std::memory_order_relaxed);
}

template <class V, class T = typename V::scalar>
bool run(const T* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count, T* frequencies, T* response) {
    constexpr T min_c = std::is_same_v<T, float> ? T(0x1p-20) : T(0x1p-100);
    constexpr T max_c = std::is_same_v<T, float> ? T(0x1p+20) : T(0x1p+100);
    bool nonzero_c1 = true, well_scaled_b = true;
    for (uint32_t s = 0; s < section_count; ++s) {
        const T b1 = std::fabs(sections[6 * s + 1]), b2 = std::fabs(sections[6 * s + 2]);
        const T a1 = std::fabs(sections[6 * s + 4]), a2 = std::fabs(sections[6 * s + 5]);
        if (b1 == T(0) || a1 == T(0)) nonzero_c1 = false;
        if (!(b1 >= min_c && a1 >= min_c && b2 >= min_c && b2 <= max_c && a2 >= min_c && a2 <= max_c))
            well_scaled_b = false;
    }
    return sweep<V>(count, (8 + section_count) * (4 / V::width), [&](uint64_t first, uint32_t n, Planes<V>& z) {
        bool nonzero_im = false;
        const bool all_finite = phases<V>(grid, first, n, frequencies, z, nonzero_im);
        T* out = response + 2 * first;
        if (all_finite && nonzero_c1) {
            if (well_scaled_b && nonzero_im)
                return cascade_and_store_interval<V, true>(sections, section_count, z, n, out);
            return cascade_and_store_interval<V, false>(sections, section_count, z, n, out);
        }
        return cascade_and_store<V, false, false>(sections, section_count, z, n, out);
    });
}
} // namespace

template <>
bool sos_sweep(const float* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count,
               float* frequencies, float* response) {
    return run<F32>(sections, section_count, grid, count, frequencies, response);
}
template <>
bool sos_sweep(const double* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count,
               double* frequencies, double* response) {
    return run<F64>(sections, section_count, grid, count, frequencies, response);
}
bool sos_phase(const SweepGrid& grid, uint64_t count, float* frequencies, float* phase) {
    return sweep<F32>(count, 8, [&](uint64_t first, uint32_t n, Planes<F32>& z) {
        bool unused = false;
        phases<F32>(grid, first, n, frequencies, z, unused);
        float* out = phase + 2 * first;
        uint32_t i = 0;
        for (; i + F32::width <= n; i += F32::width)
            F32::interleave(out + 2 * i, F32::load(z.re + i), F32::load(z.im + i));
        for (; i < n; ++i) out[2 * i] = z.re[i], out[2 * i + 1] = z.im[i];
        return true;
    });
}
#else
template <>
bool sos_sweep(const float*, uint32_t, const SweepGrid&, uint64_t, float*, float*) { return false; }
template <>
bool sos_sweep(const double*, uint32_t, const SweepGrid&, uint64_t, double*, double*) { return false; }
bool sos_phase(const SweepGrid&, uint64_t, float*, float*) { return false; }
#endif
} // namespace sm::detail::signal
