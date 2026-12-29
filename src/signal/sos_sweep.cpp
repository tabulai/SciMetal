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
constexpr uint32_t block = 240; // points per step (exact multiple of 12 & 6 for 3-vector inner cascade)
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
// Processes 2 points per iteration (1 float64x2_t) for zero NEON spills;
// max Taylor error <= 4e-13 with margin 1e-11 gives <0.03% boundary fallbacks.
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
    float32x2_t min_abs_im = vdup_n_f32(1.0f);
    uint32x2_t any_bad = vdup_n_u32(0);
    alignas(64) uint32_t bad_flags[block];

    uint32_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2_t x = vcvt_f64_f32(vneg_f32(vld1_f32(radians + i)));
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
        vst1_f32(re_out + i, clo);
        vst1_f32(im_out + i, slo);
        min_abs_im = vmin_f32(min_abs_im, vabs_f32(slo));
        const uint32x2_t diff = vorr_u32(veor_u32(vreinterpret_u32_f32(clo), vreinterpret_u32_f32(chi)),
                                         veor_u32(vreinterpret_u32_f32(slo), vreinterpret_u32_f32(shi)));
        const uint32x2_t bad = vorr_u32(vmvn_u32(vmovn_u64(in_range)), diff);
        any_bad = vorr_u32(any_bad, bad);
        vst1_u32(bad_flags + i, bad);
    }
    if (vget_lane_u64(vreinterpret_u64_u32(any_bad), 0)) [[unlikely]] {
        for (uint32_t j = 0; j < i; ++j) {
            if (!bad_flags[j]) continue;
            const float r = radians[j];
            if (!std::isfinite(r)) all_finite = false;
            const auto val = exponential(0.0f, -r);
            re_out[j] = val.re;
            im_out[j] = val.im;
            if (!(std::fabs(val.im) >= 0x1p-40f)) min_abs_im = vdup_n_f32(0.0f);
        }
    }
    for (; i < n; ++i) {
        const float r = radians[i];
        if (!std::isfinite(r)) all_finite = false;
        const auto v = exponential(0.0f, -r);
        re_out[i] = v.re;
        im_out[i] = v.im;
        if (!(std::fabs(v.im) >= 0x1p-40f)) min_abs_im = vdup_n_f32(0.0f);
    }
    nonzero_im = std::min(vget_lane_f32(min_abs_im, 0), vget_lane_f32(min_abs_im, 1)) >= 0x1p-40f;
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
    if (grid.points) {
        const T* points = static_cast<const T*>(grid.points) + first;
        const T turn = static_cast<T>(2 * std::numbers::pi), rate = static_cast<T>(grid.rate);
        const auto vturn = V::all(turn), vrate = V::all(rate);
        uint32_t i = 0;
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
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            const T r = static_cast<T>(static_cast<double>(first + i) * grid.step);
            radians[i] = r;
            frequencies[first + i] = r * back;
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

// Register-resident 3-vector inner-section cascade:
// Keeps 3 independent frequency vectors (12 float32 / 6 float64 points) in NEON registers
// across all sections: zero h loads/stores, zero z reloads, zero fneg(im) recomputations,
// and 6 fdiv instructions overlapping in M1 Firestorm's ROB at ~10.48 cycles/section-vector.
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
    const uint64_t claim = std::clamp<uint64_t>(blocks / (uint64_t{lanes} * 8), 1, 2);
    std::atomic<uint64_t> next{0};
    std::atomic<bool> good{true};
    parallel::run_lanes(lanes, [&](unsigned) {
        Planes<V> z;
        for (uint64_t first_b; good.load(std::memory_order_relaxed) &&
                               (first_b = next.fetch_add(claim, std::memory_order_relaxed)) < blocks;) {
            const uint64_t stop_b = std::min(blocks, first_b + claim);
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
    return good.load();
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
            if (well_scaled_b && nonzero_im) return cascade_and_store<V, true, true>(sections, section_count, z, n, out);
            return cascade_and_store<V, true, false>(sections, section_count, z, n, out);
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
