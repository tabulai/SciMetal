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
constexpr uint32_t block = 256; // points per step; its arrays stay in the L1 cache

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

template<class V>
struct Planes {
    alignas(64) typename V::scalar re[block], im[block];
};
template<class V>
struct Complex {
    typename V::vector re, im;
};

// w and exp(-iw) of points [first, first + n), padded to a whole vector with
// copies of the last point. Scalars take part in the array's precision, as
// Python floats do in NumPy expressions.
template<class V>
void phases(const SweepGrid& grid, uint64_t first, uint32_t n, typename V::scalar* frequencies, Planes<V>& z) {
    using T = typename V::scalar;
    T radians[block];
    if (grid.points) {
        const T* points = static_cast<const T*>(grid.points) + first;
        const T turn = static_cast<T>(2 * std::numbers::pi), rate = static_cast<T>(grid.rate);
        for (uint32_t i = 0; i < n; ++i) radians[i] = turn * points[i] / rate;
    } else {
        for (uint32_t i = 0; i < n; ++i) radians[i] = static_cast<T>(static_cast<double>(first + i) * grid.step);
    }
    const T back = static_cast<T>(grid.rate / (2 * std::numbers::pi));
    for (uint32_t i = 0; i < n; ++i) frequencies[first + i] = radians[i] * back;
    for (uint32_t i = 0; i < n; ++i) {
        const auto value = exponential(T(0), -radians[i]);
        z.re[i] = value.re;
        z.im[i] = value.im;
    }
    for (uint32_t i = n; i % V::width; ++i) z.re[i] = z.re[n - 1], z.im[i] = z.im[n - 1];
}

// c0 + z * (c1 + z * c2) as numpy.polynomial's polyval evaluates it: one part of
// each product of complex numbers is rounded before the fused step, and a real
// coefficient adds +0 to the imaginary part.
template<class V, class X = typename V::vector>
inline Complex<V> polynomial(X c0, X c1, X c2, X re, X im, X negative_im) {
    const X zero = V::all(0);
    const X a = V::add(c1, V::fma(V::mul(zero, negative_im), c2, re));
    const X b = V::add(zero, V::fma(V::mul(zero, re), c2, im));
    return {V::add(c0, V::fma(V::mul(b, negative_im), a, re)), V::add(zero, V::fma(V::mul(b, re), a, im))};
}

// Smith's division with NumPy's branches: the larger denominator part divides.
template<class V, class X = typename V::vector>
inline Complex<V> quotient(Complex<V> num, Complex<V> den) {
    const auto real = V::abs_ge(den.re, den.im);
    const X large = V::select(real, den.re, den.im), small = V::select(real, den.im, den.re);
    const X u = V::select(real, num.re, num.im), v = V::select(real, num.im, num.re);
    const X ratio = V::div(small, large);
    const X scale = V::div(V::all(1), V::fma(large, small, ratio));
    return {V::mul(V::fma(u, v, ratio), scale),
            V::mul(V::fms(V::negate_unless(real, v), V::negate_unless(real, u), ratio), scale)};
}

template<class V>
void cascade(const typename V::scalar* sections, uint32_t section_count, const Planes<V>& z, uint32_t n, Planes<V>& h) {
    using X = typename V::vector;
    for (uint32_t i = 0; i < n; i += V::width) V::store(h.re + i, V::all(1)), V::store(h.im + i, V::all(0));
    for (uint32_t s = 0; s < section_count; ++s) {
        const auto* c = sections + 6 * s;
        const X b0 = V::all(c[0]), b1 = V::all(c[1]), b2 = V::all(c[2]);
        const X a0 = V::all(c[3]), a1 = V::all(c[4]), a2 = V::all(c[5]);
        for (uint32_t i = 0; i < n; i += V::width) {
            const X re = V::load(z.re + i), im = V::load(z.im + i), negative_im = V::neg(im);
            const Complex<V> row = quotient<V>(polynomial<V>(b0, b1, b2, re, im, negative_im),
                                               polynomial<V>(a0, a1, a2, re, im, negative_im));
            const X hr = V::load(h.re + i), hi = V::load(h.im + i);
            V::store(h.re + i, V::fma(V::neg(V::mul(hi, row.im)), hr, row.re));
            V::store(h.im + i, V::fma(V::mul(hi, row.re), hr, row.im));
        }
    }
}

// Runs step(first, n, z, h) over blocks of points on the lanes until one fails.
template<class V, class Step>
bool sweep(uint64_t count, uint64_t work_per_point, const Step& step) {
    const uint64_t blocks = (count + block - 1) / block;
    const unsigned lanes = static_cast<unsigned>(
        std::min<uint64_t>(blocks, parallel::choose_lanes(count * work_per_point, 1u << 14)));
    std::atomic<uint64_t> next{0};
    std::atomic<bool> good{true};
    parallel::run_lanes(lanes, [&](unsigned) {
        Planes<V> z, h;
        for (uint64_t b; good.load(std::memory_order_relaxed) && (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks;)
            if (!step(b * block, static_cast<uint32_t>(std::min<uint64_t>(block, count - b * block)), z, h))
                good.store(false, std::memory_order_relaxed);
    });
    return good.load();
}

template<class V, class T = typename V::scalar>
bool run(const T* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count, T* frequencies, T* response) {
    return sweep<V>(count, (8 + section_count) * (4 / V::width), [&](uint64_t first, uint32_t n, Planes<V>& z, Planes<V>& h) {
        phases<V>(grid, first, n, frequencies, z);
        cascade<V>(sections, section_count, z, n, h);
        auto peak = V::all(0);
        for (uint32_t i = 0; i < n; i += V::width) peak = V::peak(V::peak(peak, V::load(h.re + i)), V::load(h.im + i));
        T* out = response + 2 * first;
        uint32_t i = 0;
        for (; i + V::width <= n; i += V::width) V::interleave(out + 2 * i, V::load(h.re + i), V::load(h.im + i));
        for (; i < n; ++i) out[2 * i] = h.re[i], out[2 * i + 1] = h.im[i];
        return V::finite(peak);
    });
}
} // namespace

template<> bool sos_sweep(const float* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count,
                          float* frequencies, float* response) {
    return run<F32>(sections, section_count, grid, count, frequencies, response);
}
template<> bool sos_sweep(const double* sections, uint32_t section_count, const SweepGrid& grid, uint64_t count,
                          double* frequencies, double* response) {
    return run<F64>(sections, section_count, grid, count, frequencies, response);
}
bool sos_phase(const SweepGrid& grid, uint64_t count, float* frequencies, float* phase) {
    return sweep<F32>(count, 8, [&](uint64_t first, uint32_t n, Planes<F32>& z, Planes<F32>&) {
        phases<F32>(grid, first, n, frequencies, z);
        for (uint32_t i = 0; i < n; ++i) phase[2 * (first + i)] = z.re[i], phase[2 * (first + i) + 1] = z.im[i];
        return true;
    });
}
#else
template<> bool sos_sweep(const float*, uint32_t, const SweepGrid&, uint64_t, float*, float*) { return false; }
template<> bool sos_sweep(const double*, uint32_t, const SweepGrid&, uint64_t, double*, double*) { return false; }
bool sos_phase(const SweepGrid&, uint64_t, float*, float*) { return false; }
#endif
} // namespace sm::detail::signal
