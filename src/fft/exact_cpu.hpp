#pragma once
// Bit-exact depth-first L1D-resident NEON complex128 1-D FFT kernels for
// power-of-two lengths (1024, 2048, 4096), matching SciPy 1.18 ducc0's 2-row
// SIMD output bit-for-bit (0 ULP / 0 bit differences) across both forward and
// inverse transforms, with optional fused ducc0 2-level 4-step twiddle and
// optional fused output scaling.

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <vector>

namespace sm::detail::fft::exact_cpu {

struct C128 {
    double r, i;
};

struct ExactTwiddle2Level {
    uint64_t B = 0;
    uint64_t mask = 0;
    unsigned shift = 0;
    std::vector<double> lo_r, lo_i;
    std::vector<double> hi_r, hi_i;
};

inline C128 ducc_sincos_general(uint64_t k, uint64_t N) noexcept {
    if (k == 0) return {1.0, 0.0};
    const uint64_t n2 = N / 2, n4 = N / 4, n8 = N / 8;
    if (N % 2 == 0 && k == n2) return {-1.0, 0.0};
    if (N % 4 == 0 && k == n4) return {-0.0, -1.0};
    const double twopi_N = 2.0 * std::numbers::pi / static_cast<double>(N);
    if (N % 8 == 0) {
        if (k <= n8) {
            const double a = static_cast<double>(k) * twopi_N;
            return {std::cos(a), -std::sin(a)};
        } else if (k < n4) {
            const double a = static_cast<double>(n4 - k) * twopi_N;
            return {std::sin(a), -std::cos(a)};
        } else if (k <= n4 + n8) {
            const double a = static_cast<double>(k - n4) * twopi_N;
            return {-std::sin(a), -std::cos(a)};
        } else {
            const double a = static_cast<double>(n2 - k) * twopi_N;
            return {-std::cos(a), -std::sin(a)};
        }
    }
    const double a = static_cast<double>(k) * twopi_N;
    return {std::cos(a), -std::sin(a)};
}

inline ExactTwiddle2Level make_twiddle_2level(uint64_t m1, uint64_t m2) {
    ExactTwiddle2Level tbl;
    const uint64_t N = m1 * m2;
    const bool pow2 = (m1 & (m1 - 1)) == 0 && (m2 & (m2 - 1)) == 0;
    if (pow2) {
        tbl.B = m2;
        tbl.shift = static_cast<unsigned>(std::countr_zero(m2));
        tbl.mask = m2 - 1;
        tbl.lo_r.resize(m2);
        tbl.lo_i.resize(m2);
        tbl.hi_r.resize(m1);
        tbl.hi_i.resize(m1);
        const double twopi_N = 2.0 * std::numbers::pi / static_cast<double>(N);
        for (uint64_t j = 0; j < m2; ++j) {
            const double a = static_cast<double>(j) * twopi_N;
            tbl.lo_r[j] = std::cos(a);
            tbl.lo_i[j] = -std::sin(a);
        }
        // Exact ducc0 sincos_2pibyn(m1) octant symmetry (matching pi/4 & 3pi/4 write order bit-for-bit).
        const double twopi_m1 = 2.0 * std::numbers::pi / static_cast<double>(m1);
        const uint64_t n8 = m1 / 8, n4 = m1 / 4, n2 = m1 / 2;
        tbl.hi_r[0] = 1.0;
        tbl.hi_i[0] = 0.0;
        for (uint64_t k = 1; k <= n8; ++k) {
            const double a = static_cast<double>(k) * twopi_m1;
            const double c = std::cos(a), s = std::sin(a);
            tbl.hi_r[k] = c;
            tbl.hi_i[k] = -s;
            tbl.hi_r[n4 - k] = s;
            tbl.hi_i[n4 - k] = -c;
            tbl.hi_r[n4 + k] = -s;
            tbl.hi_i[n4 + k] = -c;
            tbl.hi_r[n2 - k] = -c;
            tbl.hi_i[n2 - k] = -s;
        }
        tbl.hi_r[n4] = -0.0;
        tbl.hi_i[n4] = -1.0;
        tbl.hi_r[n2] = -1.0;
        tbl.hi_i[n2] = 0.0;
        for (uint64_t k = 1; k < n2; ++k) {
            tbl.hi_r[m1 - k] = tbl.hi_r[k];
            tbl.hi_i[m1 - k] = -tbl.hi_i[k];
        }
        return tbl;
    }
    uint64_t root = static_cast<uint64_t>(std::sqrt(static_cast<double>(N)));
    while ((root + 1u) * (root + 1u) <= N) ++root;
    while (root * root > N) --root;
    const uint64_t B = std::bit_ceil(root);
    const uint64_t M_hi = (N / 2) / B + 1;
    tbl.B = B;
    tbl.shift = static_cast<unsigned>(std::countr_zero(B));
    tbl.mask = B - 1;
    tbl.lo_r.resize(B);
    tbl.lo_i.resize(B);
    tbl.hi_r.resize(M_hi);
    tbl.hi_i.resize(M_hi);
    const double twopi_N = 2.0 * std::numbers::pi / static_cast<double>(N);
    for (uint64_t j = 0; j < B; ++j) {
        const double a = static_cast<double>(j) * twopi_N;
        tbl.lo_r[j] = std::cos(a);
        tbl.lo_i[j] = -std::sin(a);
    }
    for (uint64_t q = 0; q < M_hi; ++q) {
        const C128 w = ducc_sincos_general(q * B, N);
        tbl.hi_r[q] = w.r;
        tbl.hi_i[q] = w.i;
    }
    return tbl;
}

#if defined(__aarch64__)
static inline void stnp_64_f64(double* dst, float64x2_t v0, float64x2_t v1, float64x2_t v2, float64x2_t v3) noexcept {
    __asm__ volatile(
        "stnp %q0, %q1, [%4, #0]\n"
        "stnp %q2, %q3, [%4, #32]\n"
        :
        : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(dst)
        : "memory");
}

template<bool Fwd>
__attribute__((always_inline)) static inline void cmul_vec(
    float64x2_t ar, float64x2_t ai, float64x2_t c, float64x2_t s, float64x2_t& out_r, float64x2_t& out_i) noexcept {
#pragma clang fp contract(off)
    if constexpr (Fwd) {
        out_r = vaddq_f64(vmulq_f64(ar, c), vmulq_f64(ai, s));
        out_i = vsubq_f64(vmulq_f64(ai, c), vmulq_f64(ar, s));
    } else {
        out_r = vsubq_f64(vmulq_f64(ar, c), vmulq_f64(ai, s));
        out_i = vaddq_f64(vmulq_f64(ai, c), vmulq_f64(ar, s));
    }
}

template<bool Fwd>
__attribute__((always_inline)) static inline void cmul_fma_vec(
    float64x2_t ar, float64x2_t ai, float64x2_t c, float64x2_t s, float64x2_t& out_r, float64x2_t& out_i) noexcept {
    if constexpr (Fwd) {
        out_r = vfmaq_f64(vmulq_f64(ai, s), ar, c);
        out_i = vfmaq_f64(vnegq_f64(vmulq_f64(ar, s)), ai, c);
    } else {
        out_r = vfmaq_f64(vnegq_f64(vmulq_f64(ai, s)), ar, c);
        out_i = vfmaq_f64(vmulq_f64(ai, c), ar, s);
    }
}

__attribute__((always_inline)) static inline void cmul_nofma_vec(
    float64x2_t ar, float64x2_t ai, float64x2_t wr, float64x2_t wi, float64x2_t& out_r, float64x2_t& out_i) noexcept {
#pragma clang fp contract(off)
    out_r = vsubq_f64(vmulq_f64(ar, wr), vmulq_f64(ai, wi));
    out_i = vaddq_f64(vmulq_f64(ar, wi), vmulq_f64(ai, wr));
    // Match C++ std::complex<double>::operator* (C99 Annex G ___muldc3) when both real and imag are NaN.
    const uint64x2_t not_both_nan = vorrq_u64(vceqq_f64(out_r, out_r), vceqq_f64(out_i, out_i));
    if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(not_both_nan)) == 0u, 0)) {
        if (vgetq_lane_u64(not_both_nan, 0) == 0u) {
            const std::complex<double> p =
                std::complex<double>(vgetq_lane_f64(ar, 0), vgetq_lane_f64(ai, 0)) *
                std::complex<double>(vgetq_lane_f64(wr, 0), vgetq_lane_f64(wi, 0));
            out_r = vsetq_lane_f64(p.real(), out_r, 0);
            out_i = vsetq_lane_f64(p.imag(), out_i, 0);
        }
        if (vgetq_lane_u64(not_both_nan, 1) == 0u) {
            const std::complex<double> p =
                std::complex<double>(vgetq_lane_f64(ar, 1), vgetq_lane_f64(ai, 1)) *
                std::complex<double>(vgetq_lane_f64(wr, 1), vgetq_lane_f64(wi, 1));
            out_r = vsetq_lane_f64(p.real(), out_r, 1);
            out_i = vsetq_lane_f64(p.imag(), out_i, 1);
        }
    }
}

template<bool Fwd>
__attribute__((always_inline)) static inline void r8_vec(
    const float64x2_t xr[8], const float64x2_t xi[8], float64x2_t yr[8], float64x2_t yi[8]) noexcept {
#pragma clang fp contract(off)
    const float64x2_t vh = vdupq_n_f64(0.707106781186547524400844362104849039);
    const float64x2_t a0r = vaddq_f64(xr[0], xr[4]), a0i = vaddq_f64(xi[0], xi[4]);
    const float64x2_t a1r = vsubq_f64(xr[0], xr[4]), a1i = vsubq_f64(xi[0], xi[4]);
    const float64x2_t a2r = vaddq_f64(xr[2], xr[6]), a2i = vaddq_f64(xi[2], xi[6]);
    const float64x2_t a3dr = vsubq_f64(xr[2], xr[6]), a3di = vsubq_f64(xi[2], xi[6]);
    const float64x2_t a3r = Fwd ? a3di : vnegq_f64(a3di);
    const float64x2_t a3i = Fwd ? vnegq_f64(a3dr) : a3dr;
    const float64x2_t e0r = vaddq_f64(a0r, a2r), e0i = vaddq_f64(a0i, a2i);
    const float64x2_t e2r = vsubq_f64(a0r, a2r), e2i = vsubq_f64(a0i, a2i);
    const float64x2_t e1r = vaddq_f64(a1r, a3r), e1i = vaddq_f64(a1i, a3i);
    const float64x2_t e3r = vsubq_f64(a1r, a3r), e3i = vsubq_f64(a1i, a3i);

    const float64x2_t b0r = vaddq_f64(xr[1], xr[5]), b0i = vaddq_f64(xi[1], xi[5]);
    const float64x2_t b1r = vsubq_f64(xr[1], xr[5]), b1i = vsubq_f64(xi[1], xi[5]);
    const float64x2_t b2r = vaddq_f64(xr[3], xr[7]), b2i = vaddq_f64(xi[3], xi[7]);
    const float64x2_t b3dr = vsubq_f64(xr[3], xr[7]), b3di = vsubq_f64(xi[3], xi[7]);
    const float64x2_t b3r = Fwd ? b3di : vnegq_f64(b3di);
    const float64x2_t b3i = Fwd ? vnegq_f64(b3dr) : b3dr;
    const float64x2_t o0r = vaddq_f64(b0r, b2r), o0i = vaddq_f64(b0i, b2i);
    const float64x2_t o2dr = vsubq_f64(b0r, b2r), o2di = vsubq_f64(b0i, b2i);
    const float64x2_t o2r = Fwd ? o2di : vnegq_f64(o2di);
    const float64x2_t o2i = Fwd ? vnegq_f64(o2dr) : o2dr;

    const float64x2_t o1ur = vaddq_f64(b1r, b3r), o1ui = vaddq_f64(b1i, b3i);
    const float64x2_t o3ur = vsubq_f64(b1r, b3r), o3ui = vsubq_f64(b1i, b3i);
    float64x2_t o1r, o1i, o3r, o3i;
    if constexpr (Fwd) {
        o1r = vmulq_f64(vh, vaddq_f64(o1ur, o1ui));
        o1i = vmulq_f64(vh, vsubq_f64(o1ui, o1ur));
        o3r = vmulq_f64(vh, vsubq_f64(o3ui, o3ur));
        o3i = vmulq_f64(vh, vsubq_f64(vnegq_f64(o3ur), o3ui));
    } else {
        o1r = vmulq_f64(vh, vsubq_f64(o1ur, o1ui));
        o1i = vmulq_f64(vh, vaddq_f64(o1ur, o1ui));
        o3r = vmulq_f64(vh, vsubq_f64(vnegq_f64(o3ui), o3ur));
        o3i = vmulq_f64(vh, vsubq_f64(o3ur, o3ui));
    }
    yr[0] = vaddq_f64(e0r, o0r); yi[0] = vaddq_f64(e0i, o0i);
    yr[4] = vsubq_f64(e0r, o0r); yi[4] = vsubq_f64(e0i, o0i);
    yr[1] = vaddq_f64(e1r, o1r); yi[1] = vaddq_f64(e1i, o1i);
    yr[5] = vsubq_f64(e1r, o1r); yi[5] = vsubq_f64(e1i, o1i);
    yr[2] = vaddq_f64(e2r, o2r); yi[2] = vaddq_f64(e2i, o2i);
    yr[6] = vsubq_f64(e2r, o2r); yi[6] = vsubq_f64(e2i, o2i);
    yr[3] = vaddq_f64(e3r, o3r); yi[3] = vaddq_f64(e3i, o3i);
    yr[7] = vsubq_f64(e3r, o3r); yi[7] = vsubq_f64(e3i, o3i);
}

template<bool Fwd>
__attribute__((always_inline)) static inline void r4_vec(
    const float64x2_t xr[4], const float64x2_t xi[4], float64x2_t yr[4], float64x2_t yi[4]) noexcept {
#pragma clang fp contract(off)
    const float64x2_t t1r = vaddq_f64(xr[0], xr[2]), t1i = vaddq_f64(xi[0], xi[2]);
    const float64x2_t t2r = vsubq_f64(xr[0], xr[2]), t2i = vsubq_f64(xi[0], xi[2]);
    const float64x2_t t3r = vaddq_f64(xr[1], xr[3]), t3i = vaddq_f64(xi[1], xi[3]);
    const float64x2_t dr = vsubq_f64(xr[1], xr[3]), di = vsubq_f64(xi[1], xi[3]);
    const float64x2_t t4r = Fwd ? di : vnegq_f64(di);
    const float64x2_t t4i = Fwd ? vnegq_f64(dr) : dr;
    yr[0] = vaddq_f64(t1r, t3r); yi[0] = vaddq_f64(t1i, t3i);
    yr[2] = vsubq_f64(t1r, t3r); yi[2] = vsubq_f64(t1i, t3i);
    yr[1] = vaddq_f64(t2r, t4r); yi[1] = vaddq_f64(t2i, t4i);
    yr[3] = vsubq_f64(t2r, t4r); yi[3] = vsubq_f64(t2i, t4i);
}

// Helper to build ducc0's exact UnityRoots(N, B) table (stored as (cos, +sin)).
inline void build_unity_roots(size_t N, size_t B, std::vector<double>& out_c, std::vector<double>& out_s) {
    const size_t M = N / B;
    const unsigned shift = static_cast<unsigned>(std::countr_zero(B));
    const size_t mask = B - 1;
    std::vector<C128> lo(B), hi(M);
    const double twopi_N = 2.0 * std::numbers::pi / static_cast<double>(N);
    for (size_t j = 0; j < B; ++j) {
        const double a = static_cast<double>(j) * twopi_N;
        lo[j] = {std::cos(a), std::sin(a)};
    }
    const double twopi_M = 2.0 * std::numbers::pi / static_cast<double>(M);
    hi[0] = {1.0, 0.0};
    for (size_t k = 1; k <= M / 8; ++k) {
        const double a = static_cast<double>(k) * twopi_M;
        const double cc = std::cos(a), ss = std::sin(a);
        hi[k] = {cc, ss};
        hi[M / 4 - k] = {ss, cc};
        hi[M / 4 + k] = {-ss, cc};
        hi[M / 2 - k] = {-cc, ss};
    }
    hi[M / 4] = {-0.0, 1.0};
    hi[M / 2] = {-1.0, 0.0};
    for (size_t k = 1; k < M / 2; ++k) hi[M - k] = {hi[k].r, -hi[k].i};

    out_c.resize(N);
    out_s.resize(N);
    for (size_t idx = 0; idx < N; ++idx) {
        size_t k = idx;
        const bool neg = k > (N >> 1);
        if (neg) k = N - k;
        const size_t q = k >> shift, rem = k & mask;
        C128 w;
        if (q == 0) {
            w = lo[rem];
        } else {
            w.r = std::fma(lo[rem].r, hi[q].r, -(lo[rem].i * hi[q].i));
            w.i = std::fma(lo[rem].r, hi[q].i, lo[rem].i * hi[q].r);
        }
        if (neg) w.i = -w.i;
        out_c[idx] = w.r;
        out_s[idx] = w.i;
    }
}

// Inline fused ducc0 2-level 4-step twiddle for 2 adjacent frequency indices (r, r+1) on row c.
template<bool Fwd>
__attribute__((always_inline)) static inline void apply_4step_twiddle_pair(
    float64x2_t& vr, float64x2_t& vi, uint64_t r, uint64_t c, uint64_t N, uint64_t half_N,
    unsigned shift, uint64_t mask, const ExactTwiddle2Level& tbl) noexcept {
    uint64_t k0 = r * c;
    uint64_t k1 = k0 + c;
    const bool neg0 = k0 > half_N;
    const bool neg1 = k1 > half_N;
    if (neg0) k0 = N - k0;
    if (neg1) k1 = N - k1;
    const uint64_t q0 = k0 >> shift, rem0 = k0 & mask;
    const uint64_t q1 = k1 >> shift, rem1 = k1 & mask;

    const double* __restrict__ lo_r = tbl.lo_r.data();
    const double* __restrict__ lo_i = tbl.lo_i.data();
    const float64x2_t lr = {lo_r[rem0], lo_r[rem1]};
    const float64x2_t li = {lo_i[rem0], lo_i[rem1]};
    float64x2_t wr, wi;
    if (q0 == 0 && q1 == 0) {
        wr = lr;
        wi = li;
    } else {
        const double* __restrict__ hi_r = tbl.hi_r.data();
        const double* __restrict__ hi_i = tbl.hi_i.data();
        const float64x2_t hr = {hi_r[q0], hi_r[q1]};
        const float64x2_t hi_ = {hi_i[q0], hi_i[q1]};
        wr = vfmaq_f64(vnegq_f64(vmulq_f64(li, hi_)), lr, hr);
        wi = vfmaq_f64(vmulq_f64(li, hr), lr, hi_);
        if (q0 == 0) {
            wr = vsetq_lane_f64(lo_r[rem0], wr, 0);
            wi = vsetq_lane_f64(lo_i[rem0], wi, 0);
        } else if (q1 == 0) {
            wr = vsetq_lane_f64(lo_r[rem1], wr, 1);
            wi = vsetq_lane_f64(lo_i[rem1], wi, 1);
        }
    }
    constexpr bool inv = !Fwd;
    const float64x2_t sgn = {static_cast<double>((neg0 ^ inv) ? -1.0 : 1.0),
                             static_cast<double>((neg1 ^ inv) ? -1.0 : 1.0)};
    wi = vmulq_f64(wi, sgn);
    float64x2_t or_, oi_;
    cmul_nofma_vec(vr, vi, wr, wi, or_, oi_);
    vr = or_;
    vi = oi_;
}

// ---- 4096 = 8 * 8 * 8 * 8 (B = 64) ------------------------------------------
struct Tw4096 {
    alignas(64) double s0_c[7][512], s0_s[7][512];
    alignas(64) double s1_c[7][64], s1_s[7][64];
    alignas(64) double s2_c[7][8], s2_s[7][8];
    Tw4096() {
        std::vector<double> c, s;
        build_unity_roots(4096, 64, c, s);
        for (int k = 1; k < 8; ++k) {
            for (int i = 0; i < 512; ++i) { s0_c[k - 1][i] = c[(k * i) & 4095]; s0_s[k - 1][i] = s[(k * i) & 4095]; }
            for (int i = 0; i < 64; ++i)  { s1_c[k - 1][i] = c[(k * i * 8) & 4095]; s1_s[k - 1][i] = s[(k * i * 8) & 4095]; }
            for (int i = 0; i < 8; ++i)   { s2_c[k - 1][i] = c[(k * i * 64) & 4095]; s2_s[k - 1][i] = s[(k * i * 64) & 4095]; }
        }
    }
};
inline const Tw4096& tw4096() noexcept {
    static const Tw4096 t;
    return t;
}

template<bool Fwd, bool UseStnp, bool FuseTwiddle, bool FuseScale>
void fft4096_row(const double* __restrict__ in, double* __restrict__ out, uint64_t row_idx, uint64_t m2,
                 const ExactTwiddle2Level* tw_tbl, double scale) noexcept {
    const Tw4096& tw = tw4096();
    // Stage 1 operates in-place on r0/i0 -> 72 KiB total stack (fits 100% inside 128 KiB L1D!).
    alignas(64) double r0[512][8], i0[512][8];
    alignas(64) double r2[8][8][8], i2[8][8][8];

    // Stage 0: radix-8, ido=512, l1=1 (vectorized over i, i+1 with vtrn1q/vtrn2q stores)
    for (int i = 0; i < 512; i += 2) {
        float64x2_t xr[8], xi[8], yr[8], yi[8], tr[8], ti[8];
        for (int k = 0; k < 8; ++k) {
            const float64x2x2_t v = vld2q_f64(in + (k * 512 + i) * 2);
            xr[k] = v.val[0];
            xi[k] = v.val[1];
        }
        r8_vec<Fwd>(xr, xi, yr, yi);
        tr[0] = yr[0];
        ti[0] = yi[0];
        if (i == 0) {
            for (int k = 1; k < 8; ++k) {
                cmul_vec<Fwd>(yr[k], yi[k], vld1q_f64(&tw.s0_c[k - 1][0]), vld1q_f64(&tw.s0_s[k - 1][0]), tr[k], ti[k]);
                tr[k] = vsetq_lane_f64(vgetq_lane_f64(yr[k], 0), tr[k], 0);
                ti[k] = vsetq_lane_f64(vgetq_lane_f64(yi[k], 0), ti[k], 0);
            }
        } else {
            for (int k = 1; k < 8; ++k) {
                cmul_vec<Fwd>(yr[k], yi[k], vld1q_f64(&tw.s0_c[k - 1][i]), vld1q_f64(&tw.s0_s[k - 1][i]), tr[k], ti[k]);
            }
        }
        for (int k = 0; k < 8; k += 2) {
            vst1q_f64(&r0[i][k], vtrn1q_f64(tr[k], tr[k + 1]));
            vst1q_f64(&r0[i + 1][k], vtrn2q_f64(tr[k], tr[k + 1]));
            vst1q_f64(&i0[i][k], vtrn1q_f64(ti[k], ti[k + 1]));
            vst1q_f64(&i0[i + 1][k], vtrn2q_f64(ti[k], ti[k + 1]));
        }
    }

    // Stage 1: radix-8, ido=64, l1=8 (in-place on r0/i0; twiddles hoisted across k0)
    for (int i = 0; i < 64; ++i) {
        float64x2_t wc[7], ws[7];
        if (i > 0) {
            for (int k = 1; k < 8; ++k) {
                wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]);
                ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]);
            }
        }
        for (int k0 = 0; k0 < 8; k0 += 2) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r0[k * 64 + i][k0]);
                xi[k] = vld1q_f64(&i0[k * 64 + i][k0]);
            }
            r8_vec<Fwd>(xr, xi, yr, yi);
            vst1q_f64(&r0[i][k0], yr[0]);
            vst1q_f64(&i0[i][k0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) {
                    vst1q_f64(&r0[k * 64][k0], yr[k]);
                    vst1q_f64(&i0[k * 64][k0], yi[k]);
                }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                    vst1q_f64(&r0[k * 64 + i][k0], vr);
                    vst1q_f64(&i0[k * 64 + i][k0], vi);
                }
            }
        }
    }

    const uint64_t N = 4096u * m2;
    const uint64_t half_N = N >> 1;
    const unsigned shift = FuseTwiddle ? static_cast<unsigned>(std::countr_zero(m2)) : 0u;
    const uint64_t mask = m2 - 1u;
    const float64x2_t vscale = vdupq_n_f64(scale);

    // Stage 2 + Stage 3 fused per k1 (8 KiB hot tile r2/i2, 128-byte full cache line stnp!)
    for (int k1 = 0; k1 < 8; ++k1) {
        for (int i = 0; i < 8; ++i) {
            float64x2_t wc[7], ws[7];
            if (i > 0) {
                for (int k = 1; k < 8; ++k) {
                    wc[k - 1] = vdupq_n_f64(tw.s2_c[k - 1][i]);
                    ws[k - 1] = vdupq_n_f64(tw.s2_s[k - 1][i]);
                }
            }
            for (int k0 = 0; k0 < 8; k0 += 2) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) {
                    xr[k] = vld1q_f64(&r0[k1 * 64 + k * 8 + i][k0]);
                    xi[k] = vld1q_f64(&i0[k1 * 64 + k * 8 + i][k0]);
                }
                r8_vec<Fwd>(xr, xi, yr, yi);
                vst1q_f64(&r2[0][i][k0], yr[0]);
                vst1q_f64(&i2[0][i][k0], yi[0]);
                if (i == 0) {
                    for (int k = 1; k < 8; ++k) {
                        vst1q_f64(&r2[k][0][k0], yr[k]);
                        vst1q_f64(&i2[k][0][k0], yi[k]);
                    }
                } else {
                    for (int k = 1; k < 8; ++k) {
                        float64x2_t vr, vi;
                        cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                        vst1q_f64(&r2[k][i][k0], vr);
                        vst1q_f64(&i2[k][i][k0], vi);
                    }
                }
            }
        }
        for (int k2 = 0; k2 < 8; ++k2) {
            float64x2_t out_r[8][4], out_i[8][4];
            for (int p = 0; p < 4; ++p) {
                const int k0 = p * 2;
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) {
                    xr[k] = vld1q_f64(&r2[k2][k][k0]);
                    xi[k] = vld1q_f64(&i2[k2][k][k0]);
                }
                r8_vec<Fwd>(xr, xi, yr, yi);
                for (int k3 = 0; k3 < 8; ++k3) {
                    out_r[k3][p] = yr[k3];
                    out_i[k3][p] = yi[k3];
                }
            }
            for (int k3 = 0; k3 < 8; ++k3) {
                const uint64_t r_base = static_cast<uint64_t>(k3 * 512 + k2 * 64 + k1 * 8);
                if constexpr (FuseTwiddle) {
                    for (int p = 0; p < 4; ++p) {
                        apply_4step_twiddle_pair<Fwd>(out_r[k3][p], out_i[k3][p], r_base + static_cast<uint64_t>(p * 2),
                                                      row_idx, N, half_N, shift, mask, *tw_tbl);
                    }
                }
                if constexpr (FuseScale) {
                    for (int p = 0; p < 4; ++p) {
                        out_r[k3][p] = vmulq_f64(out_r[k3][p], vscale);
                        out_i[k3][p] = vmulq_f64(out_i[k3][p], vscale);
                    }
                }
                double* dst = out + r_base * 2;
                const float64x2_t z0 = vzip1q_f64(out_r[k3][0], out_i[k3][0]);
                const float64x2_t z1 = vzip2q_f64(out_r[k3][0], out_i[k3][0]);
                const float64x2_t z2 = vzip1q_f64(out_r[k3][1], out_i[k3][1]);
                const float64x2_t z3 = vzip2q_f64(out_r[k3][1], out_i[k3][1]);
                const float64x2_t z4 = vzip1q_f64(out_r[k3][2], out_i[k3][2]);
                const float64x2_t z5 = vzip2q_f64(out_r[k3][2], out_i[k3][2]);
                const float64x2_t z6 = vzip1q_f64(out_r[k3][3], out_i[k3][3]);
                const float64x2_t z7 = vzip2q_f64(out_r[k3][3], out_i[k3][3]);
                if constexpr (UseStnp) {
                    stnp_64_f64(dst + 0, z0, z1, z2, z3);
                    stnp_64_f64(dst + 8, z4, z5, z6, z7);
                } else {
                    vst1q_f64(dst + 0, z0); vst1q_f64(dst + 2, z1);
                    vst1q_f64(dst + 4, z2); vst1q_f64(dst + 6, z3);
                    vst1q_f64(dst + 8, z4); vst1q_f64(dst + 10, z5);
                    vst1q_f64(dst + 12, z6); vst1q_f64(dst + 14, z7);
                }
            }
        }
    }
}

// ---- 2048 = 8 * 8 * 8 * 4 (B = 64) ------------------------------------------
struct Tw2048 {
    alignas(64) double s0_c[7][256], s0_s[7][256];
    alignas(64) double s1_c[7][32], s1_s[7][32];
    alignas(64) double s2_c[7][4], s2_s[7][4];
    Tw2048() {
        std::vector<double> c, s;
        build_unity_roots(2048, 64, c, s);
        for (int k = 1; k < 8; ++k) {
            for (int i = 0; i < 256; ++i) { s0_c[k - 1][i] = c[(k * i) & 2047]; s0_s[k - 1][i] = s[(k * i) & 2047]; }
            for (int i = 0; i < 32; ++i)  { s1_c[k - 1][i] = c[(k * i * 8) & 2047]; s1_s[k - 1][i] = s[(k * i * 8) & 2047]; }
            for (int i = 0; i < 4; ++i)   { s2_c[k - 1][i] = c[(k * i * 64) & 2047]; s2_s[k - 1][i] = s[(k * i * 64) & 2047]; }
        }
    }
};
inline const Tw2048& tw2048() noexcept {
    static const Tw2048 t;
    return t;
}

template<bool Fwd, bool UseStnp, bool FuseTwiddle, bool FuseScale>
void fft2048_row(const double* __restrict__ in, double* __restrict__ out, uint64_t row_idx, uint64_t m2,
                 const ExactTwiddle2Level* tw_tbl, double scale) noexcept {
    const Tw2048& tw = tw2048();
    // Stage 1 operates in-place on r0/i0 -> 36 KiB total stack (fits even E-core 64 KiB L1D!).
    alignas(64) double r0[256][8], i0[256][8];   // 32 KiB
    alignas(64) double r2[8][4][8], i2[8][4][8]; // 4 KiB

    for (int i = 0; i < 256; i += 2) {
        float64x2_t xr[8], xi[8], yr[8], yi[8], tr[8], ti[8];
        for (int k = 0; k < 8; ++k) {
            const float64x2x2_t v = vld2q_f64(in + (k * 256 + i) * 2);
            xr[k] = v.val[0];
            xi[k] = v.val[1];
        }
        r8_vec<Fwd>(xr, xi, yr, yi);
        tr[0] = yr[0];
        ti[0] = yi[0];
        if (i == 0) {
            for (int k = 1; k < 8; ++k) {
                cmul_vec<Fwd>(yr[k], yi[k], vld1q_f64(&tw.s0_c[k - 1][0]), vld1q_f64(&tw.s0_s[k - 1][0]), tr[k], ti[k]);
                tr[k] = vsetq_lane_f64(vgetq_lane_f64(yr[k], 0), tr[k], 0);
                ti[k] = vsetq_lane_f64(vgetq_lane_f64(yi[k], 0), ti[k], 0);
            }
        } else {
            for (int k = 1; k < 8; ++k) {
                cmul_vec<Fwd>(yr[k], yi[k], vld1q_f64(&tw.s0_c[k - 1][i]), vld1q_f64(&tw.s0_s[k - 1][i]), tr[k], ti[k]);
            }
        }
        for (int k = 0; k < 8; k += 2) {
            vst1q_f64(&r0[i][k], vtrn1q_f64(tr[k], tr[k + 1]));
            vst1q_f64(&r0[i + 1][k], vtrn2q_f64(tr[k], tr[k + 1]));
            vst1q_f64(&i0[i][k], vtrn1q_f64(ti[k], ti[k + 1]));
            vst1q_f64(&i0[i + 1][k], vtrn2q_f64(ti[k], ti[k + 1]));
        }
    }

    for (int i = 0; i < 32; ++i) {
        float64x2_t wc[7], ws[7];
        if (i > 0) {
            for (int k = 1; k < 8; ++k) {
                wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]);
                ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]);
            }
        }
        for (int k0 = 0; k0 < 8; k0 += 2) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r0[k * 32 + i][k0]);
                xi[k] = vld1q_f64(&i0[k * 32 + i][k0]);
            }
            r8_vec<Fwd>(xr, xi, yr, yi);
            vst1q_f64(&r0[i][k0], yr[0]);
            vst1q_f64(&i0[i][k0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) {
                    vst1q_f64(&r0[k * 32][k0], yr[k]);
                    vst1q_f64(&i0[k * 32][k0], yi[k]);
                }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                    vst1q_f64(&r0[k * 32 + i][k0], vr);
                    vst1q_f64(&i0[k * 32 + i][k0], vi);
                }
            }
        }
    }

    const uint64_t N = 2048u * m2;
    const uint64_t half_N = N >> 1;
    const unsigned shift = FuseTwiddle ? static_cast<unsigned>(std::countr_zero(m2)) : 0u;
    const uint64_t mask = m2 - 1u;
    const float64x2_t vscale = vdupq_n_f64(scale);

    for (int k1 = 0; k1 < 8; ++k1) {
        for (int i = 0; i < 4; ++i) {
            float64x2_t wc[7], ws[7];
            if (i > 0) {
                for (int k = 1; k < 8; ++k) {
                    wc[k - 1] = vdupq_n_f64(tw.s2_c[k - 1][i]);
                    ws[k - 1] = vdupq_n_f64(tw.s2_s[k - 1][i]);
                }
            }
            for (int k0 = 0; k0 < 8; k0 += 2) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) {
                    xr[k] = vld1q_f64(&r0[k1 * 32 + k * 4 + i][k0]);
                    xi[k] = vld1q_f64(&i0[k1 * 32 + k * 4 + i][k0]);
                }
                r8_vec<Fwd>(xr, xi, yr, yi);
                vst1q_f64(&r2[0][i][k0], yr[0]);
                vst1q_f64(&i2[0][i][k0], yi[0]);
                if (i == 0) {
                    for (int k = 1; k < 8; ++k) {
                        vst1q_f64(&r2[k][0][k0], yr[k]);
                        vst1q_f64(&i2[k][0][k0], yi[k]);
                    }
                } else {
                    for (int k = 1; k < 8; ++k) {
                        float64x2_t vr, vi;
                        cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                        vst1q_f64(&r2[k][i][k0], vr);
                        vst1q_f64(&i2[k][i][k0], vi);
                    }
                }
            }
        }
        // Stage 3: radix-4, ido=1, l1=512
        for (int k2 = 0; k2 < 8; ++k2) {
            float64x2_t out_r[4][4], out_i[4][4];
            for (int p = 0; p < 4; ++p) {
                const int k0 = p * 2;
                float64x2_t xr[4], xi[4], yr[4], yi[4];
                for (int k = 0; k < 4; ++k) {
                    xr[k] = vld1q_f64(&r2[k2][k][k0]);
                    xi[k] = vld1q_f64(&i2[k2][k][k0]);
                }
                r4_vec<Fwd>(xr, xi, yr, yi);
                for (int k3 = 0; k3 < 4; ++k3) {
                    out_r[k3][p] = yr[k3];
                    out_i[k3][p] = yi[k3];
                }
            }
            for (int k3 = 0; k3 < 4; ++k3) {
                const uint64_t r_base = static_cast<uint64_t>(k3 * 512 + k2 * 64 + k1 * 8);
                if constexpr (FuseTwiddle) {
                    for (int p = 0; p < 4; ++p) {
                        apply_4step_twiddle_pair<Fwd>(out_r[k3][p], out_i[k3][p], r_base + static_cast<uint64_t>(p * 2),
                                                      row_idx, N, half_N, shift, mask, *tw_tbl);
                    }
                }
                if constexpr (FuseScale) {
                    for (int p = 0; p < 4; ++p) {
                        out_r[k3][p] = vmulq_f64(out_r[k3][p], vscale);
                        out_i[k3][p] = vmulq_f64(out_i[k3][p], vscale);
                    }
                }
                double* dst = out + r_base * 2;
                const float64x2_t z0 = vzip1q_f64(out_r[k3][0], out_i[k3][0]);
                const float64x2_t z1 = vzip2q_f64(out_r[k3][0], out_i[k3][0]);
                const float64x2_t z2 = vzip1q_f64(out_r[k3][1], out_i[k3][1]);
                const float64x2_t z3 = vzip2q_f64(out_r[k3][1], out_i[k3][1]);
                const float64x2_t z4 = vzip1q_f64(out_r[k3][2], out_i[k3][2]);
                const float64x2_t z5 = vzip2q_f64(out_r[k3][2], out_i[k3][2]);
                const float64x2_t z6 = vzip1q_f64(out_r[k3][3], out_i[k3][3]);
                const float64x2_t z7 = vzip2q_f64(out_r[k3][3], out_i[k3][3]);
                if constexpr (UseStnp) {
                    stnp_64_f64(dst + 0, z0, z1, z2, z3);
                    stnp_64_f64(dst + 8, z4, z5, z6, z7);
                } else {
                    vst1q_f64(dst + 0, z0); vst1q_f64(dst + 2, z1);
                    vst1q_f64(dst + 4, z2); vst1q_f64(dst + 6, z3);
                    vst1q_f64(dst + 8, z4); vst1q_f64(dst + 10, z5);
                    vst1q_f64(dst + 12, z6); vst1q_f64(dst + 14, z7);
                }
            }
        }
    }
}

// ---- 1024 = 2 * 8 * 8 * 8 (B = 32) ------------------------------------------
struct Tw1024 {
    alignas(64) double s0_c[512], s0_s[512];
    alignas(64) double s1_c[7][64], s1_s[7][64];
    alignas(64) double s2_c[7][8], s2_s[7][8];
    Tw1024() {
        std::vector<double> c, s;
        build_unity_roots(1024, 32, c, s);
        for (int i = 0; i < 512; ++i) { s0_c[i] = c[i & 1023]; s0_s[i] = s[i & 1023]; }
        for (int k = 1; k < 8; ++k) {
            for (int i = 0; i < 64; ++i) { s1_c[k - 1][i] = c[(k * i * 2) & 1023]; s1_s[k - 1][i] = s[(k * i * 2) & 1023]; }
            for (int i = 0; i < 8; ++i)  { s2_c[k - 1][i] = c[(k * i * 16) & 1023]; s2_s[k - 1][i] = s[(k * i * 16) & 1023]; }
        }
    }
};
inline const Tw1024& tw1024() noexcept {
    static const Tw1024 t;
    return t;
}

template<bool Fwd, bool FuseTwiddle, bool FuseScale>
void fft1024_row(const double* __restrict__ in, double* __restrict__ out, uint64_t row_idx, uint64_t m2,
                 const ExactTwiddle2Level* tw_tbl, double scale) noexcept {
    const Tw1024& tw = tw1024();
    alignas(64) double r0[512][2], i0[512][2];     // 16 KiB
    alignas(64) double r1[8][64][2], i1[8][64][2]; // 16 KiB
    alignas(64) double r2[8][8][2], i2[8][8][2];   // 2 KiB -> 34 KiB total!

    // Stage 0: radix-2, ido=512, l1=1
    for (int i = 0; i < 512; i += 2) {
        const float64x2x2_t a = vld2q_f64(in + i * 2);
        const float64x2x2_t b = vld2q_f64(in + (512 + i) * 2);
        const float64x2_t y0r = vaddq_f64(a.val[0], b.val[0]);
        const float64x2_t y0i = vaddq_f64(a.val[1], b.val[1]);
        const float64x2_t d1r = vsubq_f64(a.val[0], b.val[0]);
        const float64x2_t d1i = vsubq_f64(a.val[1], b.val[1]);
        float64x2_t y1r, y1i;
        cmul_vec<Fwd>(d1r, d1i, vld1q_f64(&tw.s0_c[i]), vld1q_f64(&tw.s0_s[i]), y1r, y1i);
        if (i == 0) {
            y1r = vsetq_lane_f64(vgetq_lane_f64(d1r, 0), y1r, 0);
            y1i = vsetq_lane_f64(vgetq_lane_f64(d1i, 0), y1i, 0);
        }
        vst1q_f64(&r0[i][0], vtrn1q_f64(y0r, y1r));
        vst1q_f64(&r0[i + 1][0], vtrn2q_f64(y0r, y1r));
        vst1q_f64(&i0[i][0], vtrn1q_f64(y0i, y1i));
        vst1q_f64(&i0[i + 1][0], vtrn2q_f64(y0i, y1i));
    }

    // Stage 1: radix-8, ido=64, l1=2 (k0=0,1 packed directly in float64x2_t!)
    for (int i = 0; i < 64; ++i) {
        float64x2_t xr[8], xi[8], yr[8], yi[8];
        for (int k = 0; k < 8; ++k) {
            xr[k] = vld1q_f64(&r0[k * 64 + i][0]);
            xi[k] = vld1q_f64(&i0[k * 64 + i][0]);
        }
        r8_vec<Fwd>(xr, xi, yr, yi);
        vst1q_f64(&r1[0][i][0], yr[0]);
        vst1q_f64(&i1[0][i][0], yi[0]);
        if (i == 0) {
            for (int k = 1; k < 8; ++k) {
                vst1q_f64(&r1[k][0][0], yr[k]);
                vst1q_f64(&i1[k][0][0], yi[k]);
            }
        } else {
            for (int k = 1; k < 8; ++k) {
                float64x2_t vr, vi;
                cmul_vec<Fwd>(yr[k], yi[k], vdupq_n_f64(tw.s1_c[k - 1][i]), vdupq_n_f64(tw.s1_s[k - 1][i]), vr, vi);
                vst1q_f64(&r1[k][i][0], vr);
                vst1q_f64(&i1[k][i][0], vi);
            }
        }
    }

    const uint64_t N = 1024u * m2;
    const uint64_t half_N = N >> 1;
    const unsigned shift = FuseTwiddle ? static_cast<unsigned>(std::countr_zero(m2)) : 0u;
    const uint64_t mask = m2 - 1u;
    const float64x2_t vscale = vdupq_n_f64(scale);

    // Stage 2 + Stage 3 fused per k1
    for (int k1 = 0; k1 < 8; ++k1) {
        for (int i = 0; i < 8; ++i) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r1[k1][k * 8 + i][0]);
                xi[k] = vld1q_f64(&i1[k1][k * 8 + i][0]);
            }
            r8_vec<Fwd>(xr, xi, yr, yi);
            vst1q_f64(&r2[0][i][0], yr[0]);
            vst1q_f64(&i2[0][i][0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) {
                    vst1q_f64(&r2[k][0][0], yr[k]);
                    vst1q_f64(&i2[k][0][0], yi[k]);
                }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<Fwd>(yr[k], yi[k], vdupq_n_f64(tw.s2_c[k - 1][i]), vdupq_n_f64(tw.s2_s[k - 1][i]), vr, vi);
                    vst1q_f64(&r2[k][i][0], vr);
                    vst1q_f64(&i2[k][i][0], vi);
                }
            }
        }
        for (int k2 = 0; k2 < 8; ++k2) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r2[k2][k][0]);
                xi[k] = vld1q_f64(&i2[k2][k][0]);
            }
            r8_vec<Fwd>(xr, xi, yr, yi);
            for (int k3 = 0; k3 < 8; ++k3) {
                const uint64_t r_base = static_cast<uint64_t>(k3 * 128 + k2 * 16 + k1 * 2);
                if constexpr (FuseTwiddle) {
                    apply_4step_twiddle_pair<Fwd>(yr[k3], yi[k3], r_base, row_idx, N, half_N, shift, mask, *tw_tbl);
                }
                if constexpr (FuseScale) {
                    yr[k3] = vmulq_f64(yr[k3], vscale);
                    yi[k3] = vmulq_f64(yi[k3], vscale);
                }
                double* dst = out + r_base * 2;
                vst1q_f64(dst + 0, vzip1q_f64(yr[k3], yi[k3]));
                vst1q_f64(dst + 2, vzip2q_f64(yr[k3], yi[k3]));
            }
        }
    }
}

// ---- 65536 = 256 x 256 4-step (shared UnityRoots(65536, B=256), DIF [8,8,4] cm=0 + 4-step twiddle cm=1 FMA) ----
struct Tw65536 {
    static constexpr size_t stride = 264; // padded 256+8 to eliminate L1D set aliasing
    alignas(64) double lo_c[256], lo_s[256];
    alignas(64) double hi_c[256], hi_s[256];
    alignas(64) double s0_c[7][32], s0_s[7][32];
    alignas(64) double s1_c[7][4], s1_s[7][4];
    Tw65536() {
        const double twopi_N = 2.0 * std::numbers::pi / 65536.0;
        for (size_t j = 0; j < 256; ++j) {
            const double a = static_cast<double>(j) * twopi_N;
            lo_c[j] = std::cos(a);
            lo_s[j] = std::sin(a);
        }
        const double twopi_M = 2.0 * std::numbers::pi / 256.0;
        hi_c[0] = 1.0;
        hi_s[0] = 0.0;
        for (size_t k = 1; k <= 32; ++k) {
            const double a = static_cast<double>(k) * twopi_M;
            const double cc = std::cos(a), ss = std::sin(a);
            hi_c[k] = cc; hi_s[k] = ss;
            hi_c[64 - k] = ss; hi_s[64 - k] = cc;
            hi_c[64 + k] = -ss; hi_s[64 + k] = cc;
            hi_c[128 - k] = -cc; hi_s[128 - k] = ss;
        }
        hi_c[64] = -0.0; hi_s[64] = 1.0;
        hi_c[128] = -1.0; hi_s[128] = 0.0;
        for (size_t k = 1; k < 128; ++k) {
            hi_c[256 - k] = hi_c[k];
            hi_s[256 - k] = -hi_s[k];
        }
        // step = 256 -> idx = k * 256 -> q = k, rem = 0 -> exact hi[k] (with FMA identity lo[0]=(1,0))!
        std::vector<double> c, s;
        build_unity_roots(65536, 256, c, s);
        for (int k = 1; k < 8; ++k) {
            for (int i = 0; i < 32; ++i) {
                const size_t idx = (static_cast<size_t>(k) * static_cast<size_t>(i) * 256u) & 65535u;
                s0_c[k - 1][i] = c[idx];
                s0_s[k - 1][i] = s[idx];
            }
            for (int i = 0; i < 4; ++i) {
                const size_t idx = (static_cast<size_t>(k) * static_cast<size_t>(i) * 8u * 256u) & 65535u;
                s1_c[k - 1][i] = c[idx];
                s1_s[k - 1][i] = s[idx];
            }
        }
    }
};
inline const Tw65536& tw65536() noexcept {
    static const Tw65536 t;
    return t;
}

template<bool Fwd>
__attribute__((always_inline)) static inline void apply_65536_twiddle_pair(
    float64x2_t& vr, float64x2_t& vi, uint32_t r, uint32_t j, const Tw65536& tw) noexcept {
    if (r == 0u) return;
    uint32_t k0 = r * j;
    uint32_t k1 = k0 + r;
    const bool neg0 = k0 > 32768u;
    const bool neg1 = k1 > 32768u;
    if (neg0) k0 = 65536u - k0;
    if (neg1) k1 = 65536u - k1;
    const uint32_t q0 = k0 >> 8, rem0 = k0 & 255u;
    const uint32_t q1 = k1 >> 8, rem1 = k1 & 255u;
    const float64x2_t lc = {tw.lo_c[rem0], tw.lo_c[rem1]};
    const float64x2_t ls = {tw.lo_s[rem0], tw.lo_s[rem1]};
    float64x2_t wc, ws;
    if (q0 == 0u && q1 == 0u) {
        wc = lc;
        ws = ls;
    } else {
        const float64x2_t hc = {tw.hi_c[q0], tw.hi_c[q1]};
        const float64x2_t hs = {tw.hi_s[q0], tw.hi_s[q1]};
        wc = vfmaq_f64(vnegq_f64(vmulq_f64(ls, hs)), lc, hc);
        ws = vfmaq_f64(vmulq_f64(ls, hc), lc, hs);
        if (q0 == 0u) {
            wc = vsetq_lane_f64(tw.lo_c[rem0], wc, 0);
            ws = vsetq_lane_f64(tw.lo_s[rem0], ws, 0);
        } else if (q1 == 0u) {
            wc = vsetq_lane_f64(tw.lo_c[rem1], wc, 1);
            ws = vsetq_lane_f64(tw.lo_s[rem1], ws, 1);
        }
    }
    const float64x2_t sgn = {neg0 ? -1.0 : 1.0, neg1 ? -1.0 : 1.0};
    ws = vmulq_f64(ws, sgn);
    float64x2_t or_, oi_;
    cmul_fma_vec<Fwd>(vr, vi, wc, ws, or_, oi_);
    if (j == 0u) {
        or_ = vsetq_lane_f64(vgetq_lane_f64(vr, 0), or_, 0);
        oi_ = vsetq_lane_f64(vgetq_lane_f64(vi, 0), oi_, 0);
    }
    vr = or_;
    vi = oi_;
}

// Step 1 of 65536: columns [j_begin, j_end) (multiples of 8) into res_r/res_i (256 x 264).
// Uses an 8-column (128-byte full cache-line) L1D panel to eliminate 128 KiB 8-way set aliasing!
template<bool Fwd>
inline void fft65536_step1_cols(const double* __restrict__ in, double* __restrict__ res_r, double* __restrict__ res_i,
                                uint32_t j_begin, uint32_t j_end) noexcept {
    const Tw65536& tw = tw65536();
    constexpr size_t S = Tw65536::stride;
    alignas(64) float64x2_t col_r[256][4], col_i[256][4]; // 32 KiB hot L1D panel!
    alignas(64) float64x2_t t0_r[32][8], t0_i[32][8];     // 8 KiB -> 40 KiB total!
    for (uint32_t j_blk = j_begin; j_blk < j_end; j_blk += 8u) {
        for (uint32_t r = 0; r < 256u; ++r) {
            const double* row = in + (static_cast<size_t>(r) * 256u + j_blk) * 2u;
            const float64x2x2_t v0 = vld2q_f64(row + 0);
            const float64x2x2_t v1 = vld2q_f64(row + 4);
            const float64x2x2_t v2 = vld2q_f64(row + 8);
            const float64x2x2_t v3 = vld2q_f64(row + 12);
            col_r[r][0] = v0.val[0]; col_i[r][0] = v0.val[1];
            col_r[r][1] = v1.val[0]; col_i[r][1] = v1.val[1];
            col_r[r][2] = v2.val[0]; col_i[r][2] = v2.val[1];
            col_r[r][3] = v3.val[0]; col_i[r][3] = v3.val[1];
        }
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t j = j_blk + p * 2u;
            for (int i = 0; i < 32; ++i) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) {
                    xr[k] = col_r[k * 32 + i][p];
                    xi[k] = col_i[k * 32 + i][p];
                }
                r8_vec<Fwd>(xr, xi, yr, yi);
                t0_r[i][0] = yr[0];
                t0_i[i][0] = yi[0];
                if (i == 0) {
                    for (int k = 1; k < 8; ++k) { t0_r[0][k] = yr[k]; t0_i[0][k] = yi[k]; }
                } else {
                    for (int k = 1; k < 8; ++k) {
                        cmul_vec<Fwd>(yr[k], yi[k], vdupq_n_f64(tw.s0_c[k - 1][i]), vdupq_n_f64(tw.s0_s[k - 1][i]),
                                      t0_r[i][k], t0_i[i][k]);
                    }
                }
            }
            for (int i = 0; i < 4; ++i) {
                float64x2_t wc[7], ws[7];
                if (i > 0) {
                    for (int k = 1; k < 8; ++k) {
                        wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]);
                        ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]);
                    }
                }
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[8], xi[8], yr[8], yi[8];
                    for (int k = 0; k < 8; ++k) {
                        xr[k] = t0_r[k * 4 + i][k0];
                        xi[k] = t0_i[k * 4 + i][k0];
                    }
                    r8_vec<Fwd>(xr, xi, yr, yi);
                    t0_r[i][k0] = yr[0];
                    t0_i[i][k0] = yi[0];
                    if (i == 0) {
                        for (int k = 1; k < 8; ++k) { t0_r[k * 4][k0] = yr[k]; t0_i[k * 4][k0] = yi[k]; }
                    } else {
                        for (int k = 1; k < 8; ++k) {
                            cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 4 + i][k0], t0_i[k * 4 + i][k0]);
                        }
                    }
                }
            }
            for (int k1 = 0; k1 < 8; ++k1) {
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[4], xi[4], yr[4], yi[4];
                    for (int k = 0; k < 4; ++k) {
                        xr[k] = t0_r[k1 * 4 + k][k0];
                        xi[k] = t0_i[k1 * 4 + k][k0];
                    }
                    r4_vec<Fwd>(xr, xi, yr, yi);
                    for (int k2 = 0; k2 < 4; ++k2) {
                        const uint32_t r = static_cast<uint32_t>(k2 * 64 + k1 * 8 + k0);
                        apply_65536_twiddle_pair<Fwd>(yr[k2], yi[k2], r, j, tw);
                        col_r[r][p] = yr[k2];
                        col_i[r][p] = yi[k2];
                    }
                }
            }
        }
        // Scatter 64-byte contiguous chunks into res_r/res_i
        for (uint32_t r = 0; r < 256u; ++r) {
            double* dr = res_r + static_cast<size_t>(r) * S + j_blk;
            double* di = res_i + static_cast<size_t>(r) * S + j_blk;
            vst1q_f64(dr + 0, col_r[r][0]); vst1q_f64(dr + 2, col_r[r][1]);
            vst1q_f64(dr + 4, col_r[r][2]); vst1q_f64(dr + 6, col_r[r][3]);
            vst1q_f64(di + 0, col_i[r][0]); vst1q_f64(di + 2, col_i[r][1]);
            vst1q_f64(di + 4, col_i[r][2]); vst1q_f64(di + 6, col_i[r][3]);
        }
    }
}

// Step 3 of 65536: rows [r_begin, r_end) (multiples of 8) from res_r/res_i -> transposed out[k2 * 256 + r].
template<bool Fwd, bool UseStnp, bool FuseScale>
inline void fft65536_step3_rows(const double* __restrict__ res_r, const double* __restrict__ res_i,
                                double* __restrict__ out, uint32_t r_begin, uint32_t r_end, double scale) noexcept {
    const Tw65536& tw = tw65536();
    constexpr size_t S = Tw65536::stride;
    const float64x2_t vscale = vdupq_n_f64(scale);
    alignas(64) float64x2_t t0_r[32][8], t0_i[32][8]; // 8 KiB
    alignas(64) float64x2_t blk_r[256][4], blk_i[256][4]; // 32 KiB
    for (uint32_t r_blk = r_begin; r_blk < r_end; r_blk += 8u) {
        for (uint32_t p = 0; p < 4u; ++p) {
            const uint32_t r0 = r_blk + p * 2u;
            const double* rr0 = res_r + static_cast<size_t>(r0) * S;
            const double* rr1 = rr0 + S;
            const double* ri0 = res_i + static_cast<size_t>(r0) * S;
            const double* ri1 = ri0 + S;
            for (int i = 0; i < 32; i += 2) {
                float64x2_t xr0[8], xi0[8], xr1[8], xi1[8];
                for (int k = 0; k < 8; ++k) {
                    const size_t off = static_cast<size_t>(k * 32 + i);
                    const float64x2_t a0 = vld1q_f64(rr0 + off), a1 = vld1q_f64(rr1 + off);
                    const float64x2_t b0 = vld1q_f64(ri0 + off), b1 = vld1q_f64(ri1 + off);
                    xr0[k] = vtrn1q_f64(a0, a1); xr1[k] = vtrn2q_f64(a0, a1);
                    xi0[k] = vtrn1q_f64(b0, b1); xi1[k] = vtrn2q_f64(b0, b1);
                }
                float64x2_t yr0[8], yi0[8], yr1[8], yi1[8];
                r8_vec<Fwd>(xr0, xi0, yr0, yi0);
                r8_vec<Fwd>(xr1, xi1, yr1, yi1);
                t0_r[i][0] = yr0[0]; t0_i[i][0] = yi0[0];
                t0_r[i + 1][0] = yr1[0]; t0_i[i + 1][0] = yi1[0];
                if (i == 0) {
                    for (int k = 1; k < 8; ++k) {
                        t0_r[0][k] = yr0[k]; t0_i[0][k] = yi0[k];
                        cmul_vec<Fwd>(yr1[k], yi1[k], vdupq_n_f64(tw.s0_c[k - 1][1]), vdupq_n_f64(tw.s0_s[k - 1][1]),
                                      t0_r[1][k], t0_i[1][k]);
                    }
                } else {
                    for (int k = 1; k < 8; ++k) {
                        cmul_vec<Fwd>(yr0[k], yi0[k], vdupq_n_f64(tw.s0_c[k - 1][i]), vdupq_n_f64(tw.s0_s[k - 1][i]),
                                      t0_r[i][k], t0_i[i][k]);
                        cmul_vec<Fwd>(yr1[k], yi1[k], vdupq_n_f64(tw.s0_c[k - 1][i + 1]), vdupq_n_f64(tw.s0_s[k - 1][i + 1]),
                                      t0_r[i + 1][k], t0_i[i + 1][k]);
                    }
                }
            }
            for (int i = 0; i < 4; ++i) {
                float64x2_t wc[7], ws[7];
                if (i > 0) {
                    for (int k = 1; k < 8; ++k) {
                        wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]);
                        ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]);
                    }
                }
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[8], xi[8], yr[8], yi[8];
                    for (int k = 0; k < 8; ++k) {
                        xr[k] = t0_r[k * 4 + i][k0];
                        xi[k] = t0_i[k * 4 + i][k0];
                    }
                    r8_vec<Fwd>(xr, xi, yr, yi);
                    t0_r[i][k0] = yr[0];
                    t0_i[i][k0] = yi[0];
                    if (i == 0) {
                        for (int k = 1; k < 8; ++k) { t0_r[k * 4][k0] = yr[k]; t0_i[k * 4][k0] = yi[k]; }
                    } else {
                        for (int k = 1; k < 8; ++k) {
                            cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 4 + i][k0], t0_i[k * 4 + i][k0]);
                        }
                    }
                }
            }
            for (int k1 = 0; k1 < 8; ++k1) {
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[4], xi[4], yr[4], yi[4];
                    for (int k = 0; k < 4; ++k) {
                        xr[k] = t0_r[k1 * 4 + k][k0];
                        xi[k] = t0_i[k1 * 4 + k][k0];
                    }
                    r4_vec<Fwd>(xr, xi, yr, yi);
                    for (int k2 = 0; k2 < 4; ++k2) {
                        const uint32_t kf = static_cast<uint32_t>(k2 * 64 + k1 * 8 + k0);
                        if constexpr (FuseScale) {
                            yr[k2] = vmulq_f64(yr[k2], vscale);
                            yi[k2] = vmulq_f64(yi[k2], vscale);
                        }
                        blk_r[kf][p] = yr[k2];
                        blk_i[kf][p] = yi[k2];
                    }
                }
            }
        }
        for (uint32_t kf = 0; kf < 256u; ++kf) {
            double* dst = out + (static_cast<size_t>(kf) * 256u + r_blk) * 2u;
            const float64x2_t z0 = vzip1q_f64(blk_r[kf][0], blk_i[kf][0]);
            const float64x2_t z1 = vzip2q_f64(blk_r[kf][0], blk_i[kf][0]);
            const float64x2_t z2 = vzip1q_f64(blk_r[kf][1], blk_i[kf][1]);
            const float64x2_t z3 = vzip2q_f64(blk_r[kf][1], blk_i[kf][1]);
            const float64x2_t z4 = vzip1q_f64(blk_r[kf][2], blk_i[kf][2]);
            const float64x2_t z5 = vzip2q_f64(blk_r[kf][2], blk_i[kf][2]);
            const float64x2_t z6 = vzip1q_f64(blk_r[kf][3], blk_i[kf][3]);
            const float64x2_t z7 = vzip2q_f64(blk_r[kf][3], blk_i[kf][3]);
            if constexpr (UseStnp) {
                stnp_64_f64(dst + 0, z0, z1, z2, z3);
                stnp_64_f64(dst + 8, z4, z5, z6, z7);
            } else {
                vst1q_f64(dst + 0, z0); vst1q_f64(dst + 2, z1);
                vst1q_f64(dst + 4, z2); vst1q_f64(dst + 6, z3);
                vst1q_f64(dst + 8, z4); vst1q_f64(dst + 10, z5);
                vst1q_f64(dst + 12, z6); vst1q_f64(dst + 14, z7);
            }
        }
    }
}

template<bool Fwd, bool UseStnp, bool FuseScale>
inline void fft65536_row(const double* __restrict__ in, double* __restrict__ out, double scale) noexcept {
    constexpr size_t S = Tw65536::stride;
    constexpr size_t buf_doubles = 256u * S;
    thread_local std::vector<double> scratch;
    if (scratch.size() < 2u * buf_doubles) scratch.resize(2u * buf_doubles);
    double* __restrict__ res_r = scratch.data();
    double* __restrict__ res_i = res_r + buf_doubles;

    // 1. Sequential linear DRAM read of 1 MiB input row into L2-hot res_r/res_i (256 x 264)
    for (uint32_t r = 0; r < 256u; ++r) {
        const double* row = in + static_cast<size_t>(r) * 512u;
        double* dr = res_r + static_cast<size_t>(r) * S;
        double* di = res_i + static_cast<size_t>(r) * S;
        for (uint32_t j = 0; j < 256u; j += 8u) {
            const float64x2x2_t v0 = vld2q_f64(row + j * 2u + 0u), v1 = vld2q_f64(row + j * 2u + 4u);
            const float64x2x2_t v2 = vld2q_f64(row + j * 2u + 8u), v3 = vld2q_f64(row + j * 2u + 12u);
            vst1q_f64(dr + j + 0u, v0.val[0]); vst1q_f64(dr + j + 2u, v1.val[0]);
            vst1q_f64(dr + j + 4u, v2.val[0]); vst1q_f64(dr + j + 6u, v3.val[0]);
            vst1q_f64(di + j + 0u, v0.val[1]); vst1q_f64(di + j + 2u, v1.val[1]);
            vst1q_f64(di + j + 4u, v2.val[1]); vst1q_f64(di + j + 6u, v3.val[1]);
        }
    }
    // 2. Column 256-pt FFTs + fused FMA 4-step twiddle IN-PLACE in L2-hot res_r/res_i
    const Tw65536& tw = tw65536();
    alignas(64) float64x2_t t0_r[32][8], t0_i[32][8];
    for (uint32_t j = 0; j < 256u; j += 2u) {
        for (int i = 0; i < 32; ++i) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(res_r + static_cast<size_t>(k * 32 + i) * S + j);
                xi[k] = vld1q_f64(res_i + static_cast<size_t>(k * 32 + i) * S + j);
            }
            r8_vec<Fwd>(xr, xi, yr, yi);
            t0_r[i][0] = yr[0]; t0_i[i][0] = yi[0];
            if (i == 0) {
                for (int k = 1; k < 8; ++k) { t0_r[0][k] = yr[k]; t0_i[0][k] = yi[k]; }
            } else {
                for (int k = 1; k < 8; ++k) {
                    cmul_vec<Fwd>(yr[k], yi[k], vdupq_n_f64(tw.s0_c[k - 1][i]), vdupq_n_f64(tw.s0_s[k - 1][i]),
                                  t0_r[i][k], t0_i[i][k]);
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            float64x2_t wc[7], ws[7];
            if (i > 0) {
                for (int k = 1; k < 8; ++k) {
                    wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]);
                    ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]);
                }
            }
            for (int k0 = 0; k0 < 8; ++k0) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k * 4 + i][k0]; xi[k] = t0_i[k * 4 + i][k0]; }
                r8_vec<Fwd>(xr, xi, yr, yi);
                t0_r[i][k0] = yr[0]; t0_i[i][k0] = yi[0];
                if (i == 0) {
                    for (int k = 1; k < 8; ++k) { t0_r[k * 4][k0] = yr[k]; t0_i[k * 4][k0] = yi[k]; }
                } else {
                    for (int k = 1; k < 8; ++k) {
                        cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 4 + i][k0], t0_i[k * 4 + i][k0]);
                    }
                }
            }
        }
        for (int k1 = 0; k1 < 8; ++k1) {
            for (int k0 = 0; k0 < 8; ++k0) {
                float64x2_t xr[4], xi[4], yr[4], yi[4];
                for (int k = 0; k < 4; ++k) { xr[k] = t0_r[k1 * 4 + k][k0]; xi[k] = t0_i[k1 * 4 + k][k0]; }
                r4_vec<Fwd>(xr, xi, yr, yi);
                for (int k2 = 0; k2 < 4; ++k2) {
                    const uint32_t r = static_cast<uint32_t>(k2 * 64 + k1 * 8 + k0);
                    apply_65536_twiddle_pair<Fwd>(yr[k2], yi[k2], r, j, tw);
                    vst1q_f64(res_r + static_cast<size_t>(r) * S + j, yr[k2]);
                    vst1q_f64(res_i + static_cast<size_t>(r) * S + j, yi[k2]);
                }
            }
        }
    }
    // 3. Row 256-pt FFTs + fused transposed 128-byte stnp output write
    fft65536_step3_rows<Fwd, UseStnp, FuseScale>(res_r, res_i, out, 0u, 256u, scale);
}

// ---- r2c(4096) 1-row L1D-resident NEON radf4 (64 KiB scratch + 11 KiB pre-packed twiddles, fused Stage 0 & Stage 5 -> 0/2049 bit diffs!) ----
struct TwR2C4096 {
    // Stage 1 (ido=4, l1=256): single complex twiddle idx=256,512,768 (constants!)
    double s1_c[3], s1_s[3];
    // Stages 2..5: pre-packed contiguous arrays (total 10.8 KiB -> 100% L1D-resident!)
    alignas(64) double s2_c[3][8], s2_s[3][8];       // ido=16, l1=64 (7 pairs: i=2..14)
    alignas(64) double s3_c[3][32], s3_s[3][32];     // ido=64, l1=16 (31 pairs: i=2..62)
    alignas(64) double s4_c[3][128], s4_s[3][128];   // ido=256, l1=4 (127 pairs: i=2..254)
    alignas(64) double s5_c[3][512], s5_s[3][512];   // ido=1024, l1=1 (511 pairs: i=2..1022)
    TwR2C4096() {
        std::vector<double> c, s;
        build_unity_roots(4096, 64, c, s);
        for (int l = 0; l < 3; ++l) {
            s1_c[l] = c[(l + 1) * 256];
            s1_s[l] = s[(l + 1) * 256];
            for (int p = 0; p < 7; ++p)   { const int idx = (l + 1) * (p + 1) * 64; s2_c[l][p] = c[idx]; s2_s[l][p] = s[idx]; }
            for (int p = 0; p < 31; ++p)  { const int idx = (l + 1) * (p + 1) * 16; s3_c[l][p] = c[idx]; s3_s[l][p] = s[idx]; }
            for (int p = 0; p < 127; ++p) { const int idx = (l + 1) * (p + 1) * 4;  s4_c[l][p] = c[idx]; s4_s[l][p] = s[idx]; }
            for (int p = 0; p < 511; ++p) { const int idx = (l + 1) * (p + 1);      s5_c[l][p] = c[idx]; s5_s[l][p] = s[idx]; }
        }
    }
};
inline const TwR2C4096& tw_r2c4096() noexcept {
    static const TwR2C4096 t;
    return t;
}

template<size_t Ido, size_t L1, size_t TwPairs>
inline void radf4_1row_stage(const double* __restrict__ cc, double* __restrict__ ch,
                             const double (&wc)[3][TwPairs], const double (&ws)[3][TwPairs]) noexcept {
    constexpr double hsqt2 = 0.707106781186547524400844362104849039;
    constexpr size_t ih = Ido - 1;
    constexpr size_t stride_l = Ido * L1; // 1024
    for (size_t k = 0; k < L1; ++k) {
        const double* __restrict__ c0 = cc + k * Ido;
        const double* __restrict__ c1 = c0 + stride_l;
        const double* __restrict__ c2 = c1 + stride_l;
        const double* __restrict__ c3 = c2 + stride_l;
        double* __restrict__ h0 = ch + 4u * k * Ido;
        double* __restrict__ h1 = h0 + Ido;
        double* __restrict__ h2 = h1 + Ido;
        double* __restrict__ h3 = h2 + Ido;

        // i == 0
        {
            const double tr1 = c1[0] + c3[0], tr2 = c0[0] + c2[0];
            h0[0] = tr1 + tr2;
            h3[ih] = tr2 - tr1;
            h1[ih] = c0[0] - c2[0];
            h2[0] = c3[0] - c1[0];
        }
        // i = 2..Ido-2 step 4 (2 complex pairs at a time via NEON float64x2_t!)
        size_t p = 0;
        for (; p + 2u <= (Ido / 2u - 1u); p += 2u) {
            const size_t i = 2u * (p + 1u); // i = 2, 6, 10, ... -> reads [i-1..i+2]
            const size_t ic = Ido - i;      // writes [ic-3..ic] reversed per pair!
            const float64x2x2_t v0 = vld2q_f64(c0 + i - 1u);
            const float64x2x2_t v1 = vld2q_f64(c1 + i - 1u);
            const float64x2x2_t v2 = vld2q_f64(c2 + i - 1u);
            const float64x2x2_t v3 = vld2q_f64(c3 + i - 1u);
            float64x2_t cr2, ci2, cr3, ci3, cr4, ci4;
            cmul_vec<true>(v1.val[0], v1.val[1], vld1q_f64(&wc[0][p]), vld1q_f64(&ws[0][p]), cr2, ci2);
            cmul_vec<true>(v2.val[0], v2.val[1], vld1q_f64(&wc[1][p]), vld1q_f64(&ws[1][p]), cr3, ci3);
            cmul_vec<true>(v3.val[0], v3.val[1], vld1q_f64(&wc[2][p]), vld1q_f64(&ws[2][p]), cr4, ci4);
            const float64x2_t tr1 = vaddq_f64(cr2, cr4), tr4 = vsubq_f64(cr4, cr2);
            const float64x2_t ti1 = vaddq_f64(ci2, ci4), ti4 = vsubq_f64(ci2, ci4);
            const float64x2_t tr2 = vaddq_f64(v0.val[0], cr3), tr3 = vsubq_f64(v0.val[0], cr3);
            const float64x2_t ti2 = vaddq_f64(v0.val[1], ci3), ti3 = vsubq_f64(v0.val[1], ci3);
            const float64x2x2_t o0 = {{vaddq_f64(tr1, tr2), vaddq_f64(ti1, ti2)}};
            const float64x2x2_t o2 = {{vaddq_f64(ti4, tr3), vaddq_f64(tr4, ti3)}};
            vst2q_f64(h0 + i - 1u, o0);
            vst2q_f64(h2 + i - 1u, o2);
            // Mirror writes: pair 0 -> (ic-1, ic), pair 1 -> (ic-3, ic-2)
            const float64x2_t o3r = vsubq_f64(tr2, tr1), o3i = vsubq_f64(ti1, ti2);
            const float64x2_t o1r = vsubq_f64(tr3, ti4), o1i = vsubq_f64(tr4, ti3);
            vst1q_f64(h3 + ic - 1u, vzip1q_f64(o3r, o3i));
            vst1q_f64(h3 + ic - 3u, vzip2q_f64(o3r, o3i));
            vst1q_f64(h1 + ic - 1u, vzip1q_f64(o1r, o1i));
            vst1q_f64(h1 + ic - 3u, vzip2q_f64(o1r, o1i));
        }
        // Final odd pair (p = Ido/2 - 2, i = Ido - 2, ic = 2)
        {
            const size_t i = Ido - 2u;
            const size_t ic = 2u;
            double cr2, ci2, cr3, ci3, cr4, ci4;
            {
#pragma clang fp contract(off)
                cr2 = c1[i - 1] * wc[0][p] + c1[i] * ws[0][p]; ci2 = c1[i] * wc[0][p] - c1[i - 1] * ws[0][p];
                cr3 = c2[i - 1] * wc[1][p] + c2[i] * ws[1][p]; ci3 = c2[i] * wc[1][p] - c2[i - 1] * ws[1][p];
                cr4 = c3[i - 1] * wc[2][p] + c3[i] * ws[2][p]; ci4 = c3[i] * wc[2][p] - c3[i - 1] * ws[2][p];
            }
            const double tr1 = cr2 + cr4, tr4 = cr4 - cr2, ti1 = ci2 + ci4, ti4 = ci2 - ci4;
            const double tr2 = c0[i - 1] + cr3, tr3 = c0[i - 1] - cr3;
            const double ti2 = c0[i] + ci3, ti3 = c0[i] - ci3;
            h0[i - 1] = tr1 + tr2; h3[ic - 1] = tr2 - tr1;
            h0[i] = ti1 + ti2;     h3[ic] = ti1 - ti2;
            h2[i - 1] = ti4 + tr3; h1[ic - 1] = tr3 - ti4;
            h2[i] = tr4 + ti3;     h1[ic] = tr4 - ti3;
        }
        // ih = Ido - 1
        {
            const double ti1 = -hsqt2 * (c1[ih] + c3[ih]);
            const double tr1 = hsqt2 * (c1[ih] - c3[ih]);
            h0[ih] = tr1 + c0[ih];
            h2[ih] = c0[ih] - tr1;
            h1[0] = ti1 - c2[ih];
            h3[0] = ti1 + c2[ih];
        }
    }
}

template<bool UseStnp, bool FuseScale>
inline void r2c_4096_1row(const double* __restrict__ in, double* __restrict__ out, double scale) noexcept {
    const TwR2C4096& tw = tw_r2c4096();
    // 64 KiB total stack (offset b by 16 doubles to eliminate 16 KiB L1D set aliasing!)
    alignas(64) double a[4096];
    alignas(64) double b_pad[4096 + 16];
    double* __restrict__ b = b_pad + 16;

    // Stage 0 (ido=1, l1=1024): NEON 2-wide directly from `in` -> `a`
    for (size_t k = 0; k < 1024u; k += 2u) {
        const float64x2_t c0 = vld1q_f64(in + k);
        const float64x2_t c1 = vld1q_f64(in + k + 1024u);
        const float64x2_t c2 = vld1q_f64(in + k + 2048u);
        const float64x2_t c3 = vld1q_f64(in + k + 3072u);
        const float64x2_t tr1 = vaddq_f64(c1, c3), tr2 = vaddq_f64(c0, c2);
        const float64x2_t y0 = vaddq_f64(tr1, tr2);
        const float64x2_t y1 = vsubq_f64(c0, c2);
        const float64x2_t y2 = vsubq_f64(c3, c1);
        const float64x2_t y3 = vsubq_f64(tr2, tr1);
        vst1q_f64(a + 4u * k + 0u, vtrn1q_f64(y0, y1));
        vst1q_f64(a + 4u * k + 2u, vtrn1q_f64(y2, y3));
        vst1q_f64(a + 4u * k + 4u, vtrn2q_f64(y0, y1));
        vst1q_f64(a + 4u * k + 6u, vtrn2q_f64(y2, y3));
    }

    // Stage 1 (ido=4, l1=256): constant twiddles hoisted outside loop!
    {
        constexpr double hsqt2 = 0.707106781186547524400844362104849039;
        const float64x2_t vh = vdupq_n_f64(hsqt2), vnh = vdupq_n_f64(-hsqt2);
        const float64x2_t wc1 = vdupq_n_f64(tw.s1_c[0]), ws1 = vdupq_n_f64(tw.s1_s[0]);
        const float64x2_t wc2 = vdupq_n_f64(tw.s1_c[1]), ws2 = vdupq_n_f64(tw.s1_s[1]);
        const float64x2_t wc3 = vdupq_n_f64(tw.s1_c[2]), ws3 = vdupq_n_f64(tw.s1_s[2]);
        for (size_t k = 0; k < 256u; k += 2u) {
            const double* p0 = a + 4u * k;
            const double* p1 = p0 + 1024u;
            const double* p2 = p1 + 1024u;
            const double* p3 = p2 + 1024u;
            auto load_lane = [](const double* base, size_t off) -> float64x2_t {
                return float64x2_t{base[off], base[off + 4u]};
            };
            // i = 0
            const float64x2_t c00 = load_lane(p0, 0), c10 = load_lane(p1, 0), c20 = load_lane(p2, 0), c30 = load_lane(p3, 0);
            const float64x2_t tr1_0 = vaddq_f64(c10, c30), tr2_0 = vaddq_f64(c00, c20);
            const float64x2_t h00 = vaddq_f64(tr1_0, tr2_0), h33 = vsubq_f64(tr2_0, tr1_0);
            const float64x2_t h13 = vsubq_f64(c00, c20), h20 = vsubq_f64(c30, c10);
            // i = 2 (ic = 2)
            float64x2_t cr2, ci2, cr3, ci3, cr4, ci4;
            cmul_vec<true>(load_lane(p1, 1), load_lane(p1, 2), wc1, ws1, cr2, ci2);
            cmul_vec<true>(load_lane(p2, 1), load_lane(p2, 2), wc2, ws2, cr3, ci3);
            cmul_vec<true>(load_lane(p3, 1), load_lane(p3, 2), wc3, ws3, cr4, ci4);
            const float64x2_t tr1 = vaddq_f64(cr2, cr4), tr4 = vsubq_f64(cr4, cr2);
            const float64x2_t ti1 = vaddq_f64(ci2, ci4), ti4 = vsubq_f64(ci2, ci4);
            const float64x2_t c01 = load_lane(p0, 1), c02 = load_lane(p0, 2);
            const float64x2_t tr2 = vaddq_f64(c01, cr3), tr3 = vsubq_f64(c01, cr3);
            const float64x2_t ti2 = vaddq_f64(c02, ci3), ti3 = vsubq_f64(c02, ci3);
            const float64x2_t h01 = vaddq_f64(tr1, tr2), h31 = vsubq_f64(tr2, tr1);
            const float64x2_t h02 = vaddq_f64(ti1, ti2), h32 = vsubq_f64(ti1, ti2);
            const float64x2_t h21 = vaddq_f64(ti4, tr3), h11 = vsubq_f64(tr3, ti4);
            const float64x2_t h22 = vaddq_f64(tr4, ti3), h12 = vsubq_f64(tr4, ti3);
            // ih = 3
            const float64x2_t c03 = load_lane(p0, 3), c13 = load_lane(p1, 3), c23 = load_lane(p2, 3), c33 = load_lane(p3, 3);
            const float64x2_t ti1h = vmulq_f64(vnh, vaddq_f64(c13, c33));
            const float64x2_t tr1h = vmulq_f64(vh, vsubq_f64(c13, c33));
            const float64x2_t h03 = vaddq_f64(tr1h, c03), h23 = vsubq_f64(c03, tr1h);
            const float64x2_t h10 = vsubq_f64(ti1h, c23), h30 = vaddq_f64(ti1h, c23);
            double* dst0 = b + 16u * k;
            double* dst1 = dst0 + 16u;
            vst1q_f64(dst0 + 0,  vtrn1q_f64(h00, h01)); vst1q_f64(dst0 + 2,  vtrn1q_f64(h02, h03));
            vst1q_f64(dst0 + 4,  vtrn1q_f64(h10, h11)); vst1q_f64(dst0 + 6,  vtrn1q_f64(h12, h13));
            vst1q_f64(dst0 + 8,  vtrn1q_f64(h20, h21)); vst1q_f64(dst0 + 10, vtrn1q_f64(h22, h23));
            vst1q_f64(dst0 + 12, vtrn1q_f64(h30, h31)); vst1q_f64(dst0 + 14, vtrn1q_f64(h32, h33));
            vst1q_f64(dst1 + 0,  vtrn2q_f64(h00, h01)); vst1q_f64(dst1 + 2,  vtrn2q_f64(h02, h03));
            vst1q_f64(dst1 + 4,  vtrn2q_f64(h10, h11)); vst1q_f64(dst1 + 6,  vtrn2q_f64(h12, h13));
            vst1q_f64(dst1 + 8,  vtrn2q_f64(h20, h21)); vst1q_f64(dst1 + 10, vtrn2q_f64(h22, h23));
            vst1q_f64(dst1 + 12, vtrn2q_f64(h30, h31)); vst1q_f64(dst1 + 14, vtrn2q_f64(h32, h33));
        }
    }

    radf4_1row_stage<16, 64, 8>(b, a, tw.s2_c, tw.s2_s);
    radf4_1row_stage<64, 16, 32>(a, b, tw.s3_c, tw.s3_s);
    radf4_1row_stage<256, 4, 128>(b, a, tw.s4_c, tw.s4_s);

    // Stage 5 (ido=1024, l1=1): FUSED directly into complex128 out[0..2048] (zero b write/unpack pass!)
    {
        constexpr double hsqt2 = 0.707106781186547524400844362104849039;
        const double* __restrict__ c0 = a;
        const double* __restrict__ c1 = a + 1024u;
        const double* __restrict__ c2 = a + 2048u;
        const double* __restrict__ c3 = a + 3072u;
        const float64x2_t vscale = vdupq_n_f64(scale);
        // Boundaries k = 0, 512, 1024, 1536, 2048
        {
            const double tr1 = c1[0] + c3[0], tr2 = c0[0] + c2[0];
            double o0 = tr1 + tr2, o2048 = tr2 - tr1;
            double o1024r = c0[0] - c2[0], o1024i = c3[0] - c1[0];
            const double ti1 = -hsqt2 * (c1[1023] + c3[1023]);
            const double tr1h = hsqt2 * (c1[1023] - c3[1023]);
            double o512r = tr1h + c0[1023], o512i = ti1 - c2[1023];
            double o1536r = c0[1023] - tr1h, o1536i = ti1 + c2[1023];
            if constexpr (FuseScale) {
                o0 *= scale; o2048 *= scale;
                o1024r *= scale; o1024i *= scale;
                o512r *= scale; o512i *= scale;
                o1536r *= scale; o1536i *= scale;
            }
            out[0] = o0; out[1] = 0.0;
            out[512u * 2u] = o512r; out[512u * 2u + 1u] = o512i;
            out[1024u * 2u] = o1024r; out[1024u * 2u + 1u] = o1024i;
            out[1536u * 2u] = o1536r; out[1536u * 2u + 1u] = o1536i;
            out[2048u * 2u] = o2048; out[2048u * 2u + 1u] = 0.0;
        }
        // Main NEON loop: process 4 complex pairs per step (p += 4) for 64B stnp cache-bypass stores!
        size_t p = 0;
        for (; p + 4u <= 511u; p += 4u) {
            float64x2_t z0[4], z1[4], z2[4], z3[4];
            for (size_t h = 0; h < 2u; ++h) {
                const size_t ph = p + 2u * h;
                const size_t i = 2u * (ph + 1u);
                const float64x2x2_t v0 = vld2q_f64(c0 + i - 1u);
                const float64x2x2_t v1 = vld2q_f64(c1 + i - 1u);
                const float64x2x2_t v2 = vld2q_f64(c2 + i - 1u);
                const float64x2x2_t v3 = vld2q_f64(c3 + i - 1u);
                float64x2_t cr2, ci2, cr3, ci3, cr4, ci4;
                cmul_vec<true>(v1.val[0], v1.val[1], vld1q_f64(&tw.s5_c[0][ph]), vld1q_f64(&tw.s5_s[0][ph]), cr2, ci2);
                cmul_vec<true>(v2.val[0], v2.val[1], vld1q_f64(&tw.s5_c[1][ph]), vld1q_f64(&tw.s5_s[1][ph]), cr3, ci3);
                cmul_vec<true>(v3.val[0], v3.val[1], vld1q_f64(&tw.s5_c[2][ph]), vld1q_f64(&tw.s5_s[2][ph]), cr4, ci4);
                const float64x2_t tr1 = vaddq_f64(cr2, cr4), tr4 = vsubq_f64(cr4, cr2);
                const float64x2_t ti1 = vaddq_f64(ci2, ci4), ti4 = vsubq_f64(ci2, ci4);
                const float64x2_t tr2 = vaddq_f64(v0.val[0], cr3), tr3 = vsubq_f64(v0.val[0], cr3);
                const float64x2_t ti2 = vaddq_f64(v0.val[1], ci3), ti3 = vsubq_f64(v0.val[1], ci3);
                float64x2_t q0r = vaddq_f64(tr1, tr2), q0i = vaddq_f64(ti1, ti2);
                float64x2_t q1r = vsubq_f64(tr3, ti4), q1i = vsubq_f64(tr4, ti3);
                float64x2_t q2r = vaddq_f64(ti4, tr3), q2i = vaddq_f64(tr4, ti3);
                float64x2_t q3r = vsubq_f64(tr2, tr1), q3i = vsubq_f64(ti1, ti2);
                if constexpr (FuseScale) {
                    q0r = vmulq_f64(q0r, vscale); q0i = vmulq_f64(q0i, vscale);
                    q1r = vmulq_f64(q1r, vscale); q1i = vmulq_f64(q1i, vscale);
                    q2r = vmulq_f64(q2r, vscale); q2i = vmulq_f64(q2i, vscale);
                    q3r = vmulq_f64(q3r, vscale); q3i = vmulq_f64(q3i, vscale);
                }
                z0[2u * h] = vzip1q_f64(q0r, q0i); z0[2u * h + 1u] = vzip2q_f64(q0r, q0i);
                z1[3u - 2u * h] = vzip1q_f64(q1r, q1i); z1[2u - 2u * h] = vzip2q_f64(q1r, q1i);
                z2[2u * h] = vzip1q_f64(q2r, q2i); z2[2u * h + 1u] = vzip2q_f64(q2r, q2i);
                z3[3u - 2u * h] = vzip1q_f64(q3r, q3i); z3[2u - 2u * h] = vzip2q_f64(q3r, q3i);
            }
            const size_t k = p + 1u;
            if constexpr (UseStnp) {
                stnp_64_f64(out + k * 2u,              z0[0], z0[1], z0[2], z0[3]);
                stnp_64_f64(out + (1021u - k) * 2u,    z1[0], z1[1], z1[2], z1[3]);
                stnp_64_f64(out + (1024u + k) * 2u,    z2[0], z2[1], z2[2], z2[3]);
                stnp_64_f64(out + (2045u - k) * 2u,    z3[0], z3[1], z3[2], z3[3]);
            } else {
                vst1q_f64(out + (k + 0u) * 2u, z0[0]); vst1q_f64(out + (k + 1u) * 2u, z0[1]);
                vst1q_f64(out + (k + 2u) * 2u, z0[2]); vst1q_f64(out + (k + 3u) * 2u, z0[3]);
                vst1q_f64(out + (1021u - k) * 2u, z1[0]); vst1q_f64(out + (1022u - k) * 2u, z1[1]);
                vst1q_f64(out + (1023u - k) * 2u, z1[2]); vst1q_f64(out + (1024u - k) * 2u, z1[3]);
                vst1q_f64(out + (1024u + k) * 2u, z2[0]); vst1q_f64(out + (1025u + k) * 2u, z2[1]);
                vst1q_f64(out + (1026u + k) * 2u, z2[2]); vst1q_f64(out + (1027u + k) * 2u, z2[3]);
                vst1q_f64(out + (2045u - k) * 2u, z3[0]); vst1q_f64(out + (2046u - k) * 2u, z3[1]);
                vst1q_f64(out + (2047u - k) * 2u, z3[2]); vst1q_f64(out + (2048u - k) * 2u, z3[3]);
            }
        }
        // Tail pairs p = 508, 509, 510 (k = 509, 510, 511)
        for (; p < 511u; ++p) {
            const size_t k = p + 1u, i = 2u * k;
            double cr2, ci2, cr3, ci3, cr4, ci4;
            {
#pragma clang fp contract(off)
                cr2 = c1[i - 1] * tw.s5_c[0][p] + c1[i] * tw.s5_s[0][p]; ci2 = c1[i] * tw.s5_c[0][p] - c1[i - 1] * tw.s5_s[0][p];
                cr3 = c2[i - 1] * tw.s5_c[1][p] + c2[i] * tw.s5_s[1][p]; ci3 = c2[i] * tw.s5_c[1][p] - c2[i - 1] * tw.s5_s[1][p];
                cr4 = c3[i - 1] * tw.s5_c[2][p] + c3[i] * tw.s5_s[2][p]; ci4 = c3[i] * tw.s5_c[2][p] - c3[i - 1] * tw.s5_s[2][p];
            }
            const double tr1 = cr2 + cr4, tr4 = cr4 - cr2, ti1 = ci2 + ci4, ti4 = ci2 - ci4;
            const double tr2 = c0[i - 1] + cr3, tr3 = c0[i - 1] - cr3;
            const double ti2 = c0[i] + ci3, ti3 = c0[i] - ci3;
            double q0r = tr1 + tr2, q0i = ti1 + ti2, q1r = tr3 - ti4, q1i = tr4 - ti3;
            double q2r = ti4 + tr3, q2i = tr4 + ti3, q3r = tr2 - tr1, q3i = ti1 - ti2;
            if constexpr (FuseScale) {
                q0r *= scale; q0i *= scale; q1r *= scale; q1i *= scale;
                q2r *= scale; q2i *= scale; q3r *= scale; q3i *= scale;
            }
            out[k * 2u] = q0r; out[k * 2u + 1u] = q0i;
            out[(1024u - k) * 2u] = q1r; out[(1024u - k) * 2u + 1u] = q1i;
            out[(1024u + k) * 2u] = q2r; out[(1024u + k) * 2u + 1u] = q2i;
            out[(2048u - k) * 2u] = q3r; out[(2048u - k) * 2u + 1u] = q3i;
        }
    }
}

// ---- Radix-5 butterfly matching ducc0 pass5 bit-for-bit (0/1000 diffs!) ----
template<bool Fwd>
__attribute__((always_inline)) static inline void r5_vec(
    const float64x2_t xr[5], const float64x2_t xi[5], float64x2_t yr[5], float64x2_t yi[5]) noexcept {
#pragma clang fp contract(off)
    const float64x2_t vtr11 = vdupq_n_f64(0.309016994374947424102293417182819059);
    const float64x2_t vtr12 = vdupq_n_f64(-0.809016994374947424102293417182819059);
    const float64x2_t vti11 = vdupq_n_f64(Fwd ? -0.951056516295153572116439333379382143
                                              :  0.951056516295153572116439333379382143);
    const float64x2_t vti12 = vdupq_n_f64(Fwd ? -0.587785252292473129168705954639072769
                                              :  0.587785252292473129168705954639072769);
    const float64x2_t t2r = vaddq_f64(xr[1], xr[4]), t2i = vaddq_f64(xi[1], xi[4]);
    const float64x2_t t5r = vsubq_f64(xr[1], xr[4]), t5i = vsubq_f64(xi[1], xi[4]);
    const float64x2_t t3r = vaddq_f64(xr[2], xr[3]), t3i = vaddq_f64(xi[2], xi[3]);
    const float64x2_t t4r = vsubq_f64(xr[2], xr[3]), t4i = vsubq_f64(xi[2], xi[3]);
    yr[0] = vaddq_f64(vaddq_f64(xr[0], t2r), t3r);
    yi[0] = vaddq_f64(vaddq_f64(xi[0], t2i), t3i);
    const float64x2_t cr2 = vaddq_f64(vaddq_f64(xr[0], vmulq_f64(vtr11, t2r)), vmulq_f64(vtr12, t3r));
    const float64x2_t ci2 = vaddq_f64(vaddq_f64(xi[0], vmulq_f64(vtr11, t2i)), vmulq_f64(vtr12, t3i));
    const float64x2_t cr3 = vaddq_f64(vaddq_f64(xr[0], vmulq_f64(vtr12, t2r)), vmulq_f64(vtr11, t3r));
    const float64x2_t ci3 = vaddq_f64(vaddq_f64(xi[0], vmulq_f64(vtr12, t2i)), vmulq_f64(vtr11, t3i));
    const float64x2_t cr5 = vaddq_f64(vmulq_f64(vti11, t5r), vmulq_f64(vti12, t4r));
    const float64x2_t ci5 = vaddq_f64(vmulq_f64(vti11, t5i), vmulq_f64(vti12, t4i));
    const float64x2_t cr4 = vsubq_f64(vmulq_f64(vti12, t5r), vmulq_f64(vti11, t4r));
    const float64x2_t ci4 = vsubq_f64(vmulq_f64(vti12, t5i), vmulq_f64(vti11, t4i));
    yr[1] = vsubq_f64(cr2, ci5); yi[1] = vaddq_f64(ci2, cr5);
    yr[4] = vaddq_f64(cr2, ci5); yi[4] = vsubq_f64(ci2, cr5);
    yr[2] = vsubq_f64(cr3, ci4); yi[2] = vaddq_f64(ci3, cr4);
    yr[3] = vaddq_f64(cr3, ci4); yi[3] = vsubq_f64(ci3, cr4);
}

// Inline 4-step twiddle for 2 adjacent columns (c, c+1) at frequency r_out (non-FMA cmul, matches ducc0 10^6 & 2^20!)
template<bool Fwd>
__attribute__((always_inline)) static inline void apply_4step_twiddle_colpair(
    float64x2_t& vr, float64x2_t& vi, uint64_t r_out, uint64_t c, uint64_t N, uint64_t half_N,
    const ExactTwiddle2Level& tbl) noexcept {
    uint64_t k0 = r_out * c;
    uint64_t k1 = k0 + r_out;
    const bool neg0 = k0 > half_N;
    const bool neg1 = k1 > half_N;
    if (neg0) k0 = N - k0;
    if (neg1) k1 = N - k1;
    const uint64_t q0 = k0 >> tbl.shift, rem0 = k0 & tbl.mask;
    const uint64_t q1 = k1 >> tbl.shift, rem1 = k1 & tbl.mask;
    const double* __restrict__ lo_r = tbl.lo_r.data();
    const double* __restrict__ lo_i = tbl.lo_i.data();
    const float64x2_t lr = {lo_r[rem0], lo_r[rem1]};
    const float64x2_t li = {lo_i[rem0], lo_i[rem1]};
    float64x2_t wr, wi;
    if (q0 == 0u && q1 == 0u) {
        wr = lr; wi = li;
    } else {
        const double* __restrict__ hi_r = tbl.hi_r.data();
        const double* __restrict__ hi_i = tbl.hi_i.data();
        const float64x2_t hr = {hi_r[q0], hi_r[q1]};
        const float64x2_t hi_ = {hi_i[q0], hi_i[q1]};
        wr = vfmaq_f64(vnegq_f64(vmulq_f64(li, hi_)), lr, hr);
        wi = vfmaq_f64(vmulq_f64(li, hr), lr, hi_);
        if (q0 == 0u) { wr = vsetq_lane_f64(lo_r[rem0], wr, 0); wi = vsetq_lane_f64(lo_i[rem0], wi, 0); }
        else if (q1 == 0u) { wr = vsetq_lane_f64(lo_r[rem1], wr, 1); wi = vsetq_lane_f64(lo_i[rem1], wi, 1); }
    }
    constexpr bool inv = !Fwd;
    const float64x2_t sgn = {static_cast<double>((neg0 ^ inv) ? -1.0 : 1.0),
                             static_cast<double>((neg1 ^ inv) ? -1.0 : 1.0)};
    wi = vmulq_f64(wi, sgn);
    float64x2_t or_, oi_;
    cmul_nofma_vec(vr, vi, wr, wi, or_, oi_);
    vr = or_; vi = oi_;
}

// ---- Fused 2-pass 1D 2^20 (1024 x 1024, ZERO separate transposes!) ----
template<bool Fwd>
inline void fft2p20_pass1_colblk(const double* __restrict__ in, double* __restrict__ tmp,
                                 uint64_t c_blk, const ExactTwiddle2Level& tw4) noexcept {
    const Tw1024& tw = tw1024();
    constexpr uint64_t N = uint64_t{1} << 20, half_N = N >> 1;
    thread_local std::vector<float64x2_t> panel_buf;
    if (panel_buf.size() < 1024u * 8u) panel_buf.resize(1024u * 8u);
    float64x2_t (*col_r)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data());
    float64x2_t (*col_i)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data() + 1024u * 4u);
    alignas(64) float64x2_t t0_r[512][2], t0_i[512][2]; // 32 KiB in L1D!

    for (uint64_t r = 0; r < 1024u; ++r) {
        const double* row = in + (r * 1024u + c_blk) * 2u;
        const float64x2x2_t v0 = vld2q_f64(row + 0), v1 = vld2q_f64(row + 4);
        const float64x2x2_t v2 = vld2q_f64(row + 8), v3 = vld2q_f64(row + 12);
        col_r[r][0] = v0.val[0]; col_i[r][0] = v0.val[1];
        col_r[r][1] = v1.val[0]; col_i[r][1] = v1.val[1];
        col_r[r][2] = v2.val[0]; col_i[r][2] = v2.val[1];
        col_r[r][3] = v3.val[0]; col_i[r][3] = v3.val[1];
    }
    for (uint64_t p = 0; p < 4u; ++p) {
        const uint64_t c = c_blk + p * 2u;
        for (int i = 0; i < 512; ++i) {
            const float64x2_t ar = col_r[i][p], ai = col_i[i][p];
            const float64x2_t br = col_r[512 + i][p], bi = col_i[512 + i][p];
            t0_r[i][0] = vaddq_f64(ar, br); t0_i[i][0] = vaddq_f64(ai, bi);
            const float64x2_t dr = vsubq_f64(ar, br), di = vsubq_f64(ai, bi);
            if (i == 0) { t0_r[0][1] = dr; t0_i[0][1] = di; }
            else cmul_vec<Fwd>(dr, di, vdupq_n_f64(tw.s0_c[i]), vdupq_n_f64(tw.s0_s[i]), t0_r[i][1], t0_i[i][1]);
        }
        for (int i = 0; i < 64; ++i) {
            float64x2_t wc[7], ws[7];
            if (i > 0) for (int k = 1; k < 8; ++k) { wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]); }
            for (int k0 = 0; k0 < 2; ++k0) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k * 64 + i][k0]; xi[k] = t0_i[k * 64 + i][k0]; }
                r8_vec<Fwd>(xr, xi, yr, yi);
                t0_r[i][k0] = yr[0]; t0_i[i][k0] = yi[0];
                if (i == 0) for (int k = 1; k < 8; ++k) { t0_r[k * 64][k0] = yr[k]; t0_i[k * 64][k0] = yi[k]; }
                else for (int k = 1; k < 8; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 64 + i][k0], t0_i[k * 64 + i][k0]);
            }
        }
        for (int k1 = 0; k1 < 8; ++k1) {
            for (int i = 0; i < 8; ++i) {
                float64x2_t wc[7], ws[7];
                if (i > 0) for (int k = 1; k < 8; ++k) { wc[k - 1] = vdupq_n_f64(tw.s2_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s2_s[k - 1][i]); }
                for (int k0 = 0; k0 < 2; ++k0) {
                    float64x2_t xr[8], xi[8], yr[8], yi[8];
                    for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k1 * 64 + k * 8 + i][k0]; xi[k] = t0_i[k1 * 64 + k * 8 + i][k0]; }
                    r8_vec<Fwd>(xr, xi, yr, yi);
                    t0_r[k1 * 64 + i][k0] = yr[0]; t0_i[k1 * 64 + i][k0] = yi[0];
                    if (i == 0) for (int k = 1; k < 8; ++k) { t0_r[k1 * 64 + k * 8][k0] = yr[k]; t0_i[k1 * 64 + k * 8][k0] = yi[k]; }
                    else for (int k = 1; k < 8; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k1 * 64 + k * 8 + i][k0], t0_i[k1 * 64 + k * 8 + i][k0]);
                }
            }
            for (int k2 = 0; k2 < 8; ++k2) {
                for (int k0 = 0; k0 < 2; ++k0) {
                    float64x2_t xr[8], xi[8], yr[8], yi[8];
                    for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k1 * 64 + k2 * 8 + k][k0]; xi[k] = t0_i[k1 * 64 + k2 * 8 + k][k0]; }
                    r8_vec<Fwd>(xr, xi, yr, yi);
                    for (int k3 = 0; k3 < 8; ++k3) {
                        const uint64_t r_out = static_cast<uint64_t>(k3 * 128 + k2 * 16 + k1 * 2 + k0);
                        apply_4step_twiddle_colpair<Fwd>(yr[k3], yi[k3], r_out, c, N, half_N, tw4);
                        col_r[r_out][p] = yr[k3];
                        col_i[r_out][p] = yi[k3];
                    }
                }
            }
        }
    }
    for (uint64_t r = 0; r < 1024u; ++r) {
        double* dst = tmp + (r * 1024u + c_blk) * 2u;
        vst1q_f64(dst + 0,  vzip1q_f64(col_r[r][0], col_i[r][0]));
        vst1q_f64(dst + 2,  vzip2q_f64(col_r[r][0], col_i[r][0]));
        vst1q_f64(dst + 4,  vzip1q_f64(col_r[r][1], col_i[r][1]));
        vst1q_f64(dst + 6,  vzip2q_f64(col_r[r][1], col_i[r][1]));
        vst1q_f64(dst + 8,  vzip1q_f64(col_r[r][2], col_i[r][2]));
        vst1q_f64(dst + 10, vzip2q_f64(col_r[r][2], col_i[r][2]));
        vst1q_f64(dst + 12, vzip1q_f64(col_r[r][3], col_i[r][3]));
        vst1q_f64(dst + 14, vzip2q_f64(col_r[r][3], col_i[r][3]));
    }
}

template<bool Fwd, bool FuseScale>
inline void fft2p20_pass2_rowblk(const double* __restrict__ tmp, double* __restrict__ out,
                                 uint64_t r_blk, double scale) noexcept {
    const Tw1024& tw = tw1024();
    const float64x2_t vscale = vdupq_n_f64(scale);
    thread_local std::vector<float64x2_t> panel_buf;
    if (panel_buf.size() < 1024u * 8u) panel_buf.resize(1024u * 8u);
    float64x2_t (*out_r)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data());
    float64x2_t (*out_i)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data() + 1024u * 4u);
    alignas(64) float64x2_t t0_r[512][2], t0_i[512][2];

    for (uint64_t p = 0; p < 4u; ++p) {
        const double* row0 = tmp + (r_blk + p * 2u) * 2048u;
        const double* row1 = row0 + 2048u;
        for (int i = 0; i < 512; ++i) {
            const float64x2_t a0 = vld1q_f64(row0 + i * 2), a1 = vld1q_f64(row1 + i * 2);
            const float64x2_t b0 = vld1q_f64(row0 + (512 + i) * 2), b1 = vld1q_f64(row1 + (512 + i) * 2);
            const float64x2_t ar = vtrn1q_f64(a0, a1), ai = vtrn2q_f64(a0, a1);
            const float64x2_t br = vtrn1q_f64(b0, b1), bi = vtrn2q_f64(b0, b1);
            t0_r[i][0] = vaddq_f64(ar, br); t0_i[i][0] = vaddq_f64(ai, bi);
            const float64x2_t dr = vsubq_f64(ar, br), di = vsubq_f64(ai, bi);
            if (i == 0) { t0_r[0][1] = dr; t0_i[0][1] = di; }
            else cmul_vec<Fwd>(dr, di, vdupq_n_f64(tw.s0_c[i]), vdupq_n_f64(tw.s0_s[i]), t0_r[i][1], t0_i[i][1]);
        }
        for (int i = 0; i < 64; ++i) {
            float64x2_t wc[7], ws[7];
            if (i > 0) for (int k = 1; k < 8; ++k) { wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]); }
            for (int k0 = 0; k0 < 2; ++k0) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k * 64 + i][k0]; xi[k] = t0_i[k * 64 + i][k0]; }
                r8_vec<Fwd>(xr, xi, yr, yi);
                t0_r[i][k0] = yr[0]; t0_i[i][k0] = yi[0];
                if (i == 0) for (int k = 1; k < 8; ++k) { t0_r[k * 64][k0] = yr[k]; t0_i[k * 64][k0] = yi[k]; }
                else for (int k = 1; k < 8; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 64 + i][k0], t0_i[k * 64 + i][k0]);
            }
        }
        for (int k1 = 0; k1 < 8; ++k1) {
            for (int i = 0; i < 8; ++i) {
                float64x2_t wc[7], ws[7];
                if (i > 0) for (int k = 1; k < 8; ++k) { wc[k - 1] = vdupq_n_f64(tw.s2_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s2_s[k - 1][i]); }
                for (int k0 = 0; k0 < 2; ++k0) {
                    float64x2_t xr[8], xi[8], yr[8], yi[8];
                    for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k1 * 64 + k * 8 + i][k0]; xi[k] = t0_i[k1 * 64 + k * 8 + i][k0]; }
                    r8_vec<Fwd>(xr, xi, yr, yi);
                    t0_r[k1 * 64 + i][k0] = yr[0]; t0_i[k1 * 64 + i][k0] = yi[0];
                    if (i == 0) for (int k = 1; k < 8; ++k) { t0_r[k1 * 64 + k * 8][k0] = yr[k]; t0_i[k1 * 64 + k * 8][k0] = yi[k]; }
                    else for (int k = 1; k < 8; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k1 * 64 + k * 8 + i][k0], t0_i[k1 * 64 + k * 8 + i][k0]);
                }
            }
            for (int k2 = 0; k2 < 8; ++k2) {
                for (int k0 = 0; k0 < 2; ++k0) {
                    float64x2_t xr[8], xi[8], yr[8], yi[8];
                    for (int k = 0; k < 8; ++k) { xr[k] = t0_r[k1 * 64 + k2 * 8 + k][k0]; xi[k] = t0_i[k1 * 64 + k2 * 8 + k][k0]; }
                    r8_vec<Fwd>(xr, xi, yr, yi);
                    for (int k3 = 0; k3 < 8; ++k3) {
                        const uint64_t kf = static_cast<uint64_t>(k3 * 128 + k2 * 16 + k1 * 2 + k0);
                        if constexpr (FuseScale) {
                            yr[k3] = vmulq_f64(yr[k3], vscale);
                            yi[k3] = vmulq_f64(yi[k3], vscale);
                        }
                        out_r[kf][p] = yr[k3];
                        out_i[kf][p] = yi[k3];
                    }
                }
            }
        }
    }
    const bool use_stnp = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    for (uint64_t kf = 0; kf < 1024u; ++kf) {
        double* dst = out + (kf * 1024u + r_blk) * 2u;
        const float64x2_t z0 = vzip1q_f64(out_r[kf][0], out_i[kf][0]);
        const float64x2_t z1 = vzip2q_f64(out_r[kf][0], out_i[kf][0]);
        const float64x2_t z2 = vzip1q_f64(out_r[kf][1], out_i[kf][1]);
        const float64x2_t z3 = vzip2q_f64(out_r[kf][1], out_i[kf][1]);
        const float64x2_t z4 = vzip1q_f64(out_r[kf][2], out_i[kf][2]);
        const float64x2_t z5 = vzip2q_f64(out_r[kf][2], out_i[kf][2]);
        const float64x2_t z6 = vzip1q_f64(out_r[kf][3], out_i[kf][3]);
        const float64x2_t z7 = vzip2q_f64(out_r[kf][3], out_i[kf][3]);
        if (use_stnp) {
            stnp_64_f64(dst + 0, z0, z1, z2, z3);
            stnp_64_f64(dst + 8, z4, z5, z6, z7);
        } else {
            vst1q_f64(dst + 0, z0); vst1q_f64(dst + 2, z1);
            vst1q_f64(dst + 4, z2); vst1q_f64(dst + 6, z3);
            vst1q_f64(dst + 8, z4); vst1q_f64(dst + 10, z5);
            vst1q_f64(dst + 12, z6); vst1q_f64(dst + 14, z7);
        }
    }
}

// ---- Fused 2-pass 1D 10^6 (1000 x 1000, DIF [8,5,5,5], B=32, ZERO separate transposes!) ----
struct Tw1000 {
    alignas(64) double s0_c[7][125], s0_s[7][125];
    alignas(64) double s1_c[4][25], s1_s[4][25];
    alignas(64) double s2_c[4][5], s2_s[4][5];
    Tw1000() {
        constexpr size_t N = 1000, B = 32, M_hi = (N / 2) / B + 1;
        C128 lo[B], hi[M_hi];
        for (size_t j = 0; j < B; ++j) { C128 w = ducc_sincos_general(j, N); lo[j] = {w.r, -w.i}; }
        for (size_t q = 0; q < M_hi; ++q) { C128 w = ducc_sincos_general(q * B, N); hi[q] = {w.r, -w.i}; }
        double c[N], s[N];
        for (size_t idx = 0; idx < N; ++idx) {
            size_t k = idx;
            const bool neg = k > N / 2;
            if (neg) k = N - k;
            const size_t q = k / B, rem = k % B;
            C128 w = (q == 0) ? lo[rem] : C128{std::fma(lo[rem].r, hi[q].r, -(lo[rem].i * hi[q].i)),
                                               std::fma(lo[rem].r, hi[q].i, lo[rem].i * hi[q].r)};
            if (neg) w.i = -w.i;
            c[idx] = w.r; s[idx] = w.i;
        }
        for (int k = 1; k < 8; ++k)
            for (int i = 0; i < 125; ++i) { s0_c[k - 1][i] = c[(k * i) % N]; s0_s[k - 1][i] = s[(k * i) % N]; }
        for (int k = 1; k < 5; ++k) {
            for (int i = 0; i < 25; ++i) { s1_c[k - 1][i] = c[(k * i * 8) % N]; s1_s[k - 1][i] = s[(k * i * 8) % N]; }
            for (int i = 0; i < 5; ++i)  { s2_c[k - 1][i] = c[(k * i * 40) % N]; s2_s[k - 1][i] = s[(k * i * 40) % N]; }
        }
    }
};
inline const Tw1000& tw1000() noexcept {
    static const Tw1000 t;
    return t;
}

template<bool Fwd>
inline void fft1e6_pass1_colblk(const double* __restrict__ in, double* __restrict__ tmp,
                                uint64_t c_blk, const ExactTwiddle2Level& tw4) noexcept {
    const Tw1000& tw = tw1000();
    constexpr uint64_t N = 1000000u, half_N = 500000u;
    thread_local std::vector<float64x2_t> panel_buf;
    if (panel_buf.size() < 1000u * 8u) panel_buf.resize(1000u * 8u);
    float64x2_t (*col_r)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data());
    float64x2_t (*col_i)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data() + 1000u * 4u);
    alignas(64) float64x2_t t0_r[125][8], t0_i[125][8]; // 32 KiB in L1D!

    for (uint64_t r = 0; r < 1000u; ++r) {
        const double* row = in + (r * 1000u + c_blk) * 2u;
        const float64x2x2_t v0 = vld2q_f64(row + 0), v1 = vld2q_f64(row + 4);
        const float64x2x2_t v2 = vld2q_f64(row + 8), v3 = vld2q_f64(row + 12);
        col_r[r][0] = v0.val[0]; col_i[r][0] = v0.val[1];
        col_r[r][1] = v1.val[0]; col_i[r][1] = v1.val[1];
        col_r[r][2] = v2.val[0]; col_i[r][2] = v2.val[1];
        col_r[r][3] = v3.val[0]; col_i[r][3] = v3.val[1];
    }
    for (uint64_t p = 0; p < 4u; ++p) {
        const uint64_t c = c_blk + p * 2u;
        for (int i = 0; i < 125; ++i) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) { xr[k] = col_r[k * 125 + i][p]; xi[k] = col_i[k * 125 + i][p]; }
            r8_vec<Fwd>(xr, xi, yr, yi);
            t0_r[i][0] = yr[0]; t0_i[i][0] = yi[0];
            if (i == 0) for (int k = 1; k < 8; ++k) { t0_r[0][k] = yr[k]; t0_i[0][k] = yi[k]; }
            else for (int k = 1; k < 8; ++k) cmul_vec<Fwd>(yr[k], yi[k], vdupq_n_f64(tw.s0_c[k - 1][i]), vdupq_n_f64(tw.s0_s[k - 1][i]), t0_r[i][k], t0_i[i][k]);
        }
        for (int i = 0; i < 25; ++i) {
            float64x2_t wc[4], ws[4];
            if (i > 0) for (int k = 1; k < 5; ++k) { wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]); }
            for (int k0 = 0; k0 < 8; ++k0) {
                float64x2_t xr[5], xi[5], yr[5], yi[5];
                for (int k = 0; k < 5; ++k) { xr[k] = t0_r[k * 25 + i][k0]; xi[k] = t0_i[k * 25 + i][k0]; }
                r5_vec<Fwd>(xr, xi, yr, yi);
                t0_r[i][k0] = yr[0]; t0_i[i][k0] = yi[0];
                if (i == 0) for (int k = 1; k < 5; ++k) { t0_r[k * 25][k0] = yr[k]; t0_i[k * 25][k0] = yi[k]; }
                else for (int k = 1; k < 5; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 25 + i][k0], t0_i[k * 25 + i][k0]);
            }
        }
        for (int k1 = 0; k1 < 5; ++k1) {
            for (int i = 0; i < 5; ++i) {
                float64x2_t wc[4], ws[4];
                if (i > 0) for (int k = 1; k < 5; ++k) { wc[k - 1] = vdupq_n_f64(tw.s2_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s2_s[k - 1][i]); }
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[5], xi[5], yr[5], yi[5];
                    for (int k = 0; k < 5; ++k) { xr[k] = t0_r[k1 * 25 + k * 5 + i][k0]; xi[k] = t0_i[k1 * 25 + k * 5 + i][k0]; }
                    r5_vec<Fwd>(xr, xi, yr, yi);
                    t0_r[k1 * 25 + i][k0] = yr[0]; t0_i[k1 * 25 + i][k0] = yi[0];
                    if (i == 0) for (int k = 1; k < 5; ++k) { t0_r[k1 * 25 + k * 5][k0] = yr[k]; t0_i[k1 * 25 + k * 5][k0] = yi[k]; }
                    else for (int k = 1; k < 5; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k1 * 25 + k * 5 + i][k0], t0_i[k1 * 25 + k * 5 + i][k0]);
                }
            }
            for (int k2 = 0; k2 < 5; ++k2) {
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[5], xi[5], yr[5], yi[5];
                    for (int k = 0; k < 5; ++k) { xr[k] = t0_r[k1 * 25 + k2 * 5 + k][k0]; xi[k] = t0_i[k1 * 25 + k2 * 5 + k][k0]; }
                    r5_vec<Fwd>(xr, xi, yr, yi);
                    for (int k3 = 0; k3 < 5; ++k3) {
                        const uint64_t r_out = static_cast<uint64_t>(k3 * 200 + k2 * 40 + k1 * 8 + k0);
                        apply_4step_twiddle_colpair<Fwd>(yr[k3], yi[k3], r_out, c, N, half_N, tw4);
                        col_r[r_out][p] = yr[k3];
                        col_i[r_out][p] = yi[k3];
                    }
                }
            }
        }
    }
    for (uint64_t r = 0; r < 1000u; ++r) {
        double* dst = tmp + (r * 1000u + c_blk) * 2u;
        vst1q_f64(dst + 0,  vzip1q_f64(col_r[r][0], col_i[r][0]));
        vst1q_f64(dst + 2,  vzip2q_f64(col_r[r][0], col_i[r][0]));
        vst1q_f64(dst + 4,  vzip1q_f64(col_r[r][1], col_i[r][1]));
        vst1q_f64(dst + 6,  vzip2q_f64(col_r[r][1], col_i[r][1]));
        vst1q_f64(dst + 8,  vzip1q_f64(col_r[r][2], col_i[r][2]));
        vst1q_f64(dst + 10, vzip2q_f64(col_r[r][2], col_i[r][2]));
        vst1q_f64(dst + 12, vzip1q_f64(col_r[r][3], col_i[r][3]));
        vst1q_f64(dst + 14, vzip2q_f64(col_r[r][3], col_i[r][3]));
    }
}

template<bool Fwd, bool FuseScale>
inline void fft1e6_pass2_rowblk(const double* __restrict__ tmp, double* __restrict__ out,
                                uint64_t r_blk, double scale) noexcept {
    const Tw1000& tw = tw1000();
    const float64x2_t vscale = vdupq_n_f64(scale);
    thread_local std::vector<float64x2_t> panel_buf;
    if (panel_buf.size() < 1000u * 8u) panel_buf.resize(1000u * 8u);
    float64x2_t (*out_r)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data());
    float64x2_t (*out_i)[4] = reinterpret_cast<float64x2_t (*)[4]>(panel_buf.data() + 1000u * 4u);
    alignas(64) float64x2_t t0_r[125][8], t0_i[125][8];

    for (uint64_t p = 0; p < 4u; ++p) {
        const double* row0 = tmp + (r_blk + p * 2u) * 2000u;
        const double* row1 = row0 + 2000u;
        for (int i = 0; i < 125; ++i) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                const float64x2_t a0 = vld1q_f64(row0 + (k * 125 + i) * 2);
                const float64x2_t a1 = vld1q_f64(row1 + (k * 125 + i) * 2);
                xr[k] = vtrn1q_f64(a0, a1); xi[k] = vtrn2q_f64(a0, a1);
            }
            r8_vec<Fwd>(xr, xi, yr, yi);
            t0_r[i][0] = yr[0]; t0_i[i][0] = yi[0];
            if (i == 0) for (int k = 1; k < 8; ++k) { t0_r[0][k] = yr[k]; t0_i[0][k] = yi[k]; }
            else for (int k = 1; k < 8; ++k) cmul_vec<Fwd>(yr[k], yi[k], vdupq_n_f64(tw.s0_c[k - 1][i]), vdupq_n_f64(tw.s0_s[k - 1][i]), t0_r[i][k], t0_i[i][k]);
        }
        for (int i = 0; i < 25; ++i) {
            float64x2_t wc[4], ws[4];
            if (i > 0) for (int k = 1; k < 5; ++k) { wc[k - 1] = vdupq_n_f64(tw.s1_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s1_s[k - 1][i]); }
            for (int k0 = 0; k0 < 8; ++k0) {
                float64x2_t xr[5], xi[5], yr[5], yi[5];
                for (int k = 0; k < 5; ++k) { xr[k] = t0_r[k * 25 + i][k0]; xi[k] = t0_i[k * 25 + i][k0]; }
                r5_vec<Fwd>(xr, xi, yr, yi);
                t0_r[i][k0] = yr[0]; t0_i[i][k0] = yi[0];
                if (i == 0) for (int k = 1; k < 5; ++k) { t0_r[k * 25][k0] = yr[k]; t0_i[k * 25][k0] = yi[k]; }
                else for (int k = 1; k < 5; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k * 25 + i][k0], t0_i[k * 25 + i][k0]);
            }
        }
        for (int k1 = 0; k1 < 5; ++k1) {
            for (int i = 0; i < 5; ++i) {
                float64x2_t wc[4], ws[4];
                if (i > 0) for (int k = 1; k < 5; ++k) { wc[k - 1] = vdupq_n_f64(tw.s2_c[k - 1][i]); ws[k - 1] = vdupq_n_f64(tw.s2_s[k - 1][i]); }
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[5], xi[5], yr[5], yi[5];
                    for (int k = 0; k < 5; ++k) { xr[k] = t0_r[k1 * 25 + k * 5 + i][k0]; xi[k] = t0_i[k1 * 25 + k * 5 + i][k0]; }
                    r5_vec<Fwd>(xr, xi, yr, yi);
                    t0_r[k1 * 25 + i][k0] = yr[0]; t0_i[k1 * 25 + i][k0] = yi[0];
                    if (i == 0) for (int k = 1; k < 5; ++k) { t0_r[k1 * 25 + k * 5][k0] = yr[k]; t0_i[k1 * 25 + k * 5][k0] = yi[k]; }
                    else for (int k = 1; k < 5; ++k) cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], t0_r[k1 * 25 + k * 5 + i][k0], t0_i[k1 * 25 + k * 5 + i][k0]);
                }
            }
            for (int k2 = 0; k2 < 5; ++k2) {
                for (int k0 = 0; k0 < 8; ++k0) {
                    float64x2_t xr[5], xi[5], yr[5], yi[5];
                    for (int k = 0; k < 5; ++k) { xr[k] = t0_r[k1 * 25 + k2 * 5 + k][k0]; xi[k] = t0_i[k1 * 25 + k2 * 5 + k][k0]; }
                    r5_vec<Fwd>(xr, xi, yr, yi);
                    for (int k3 = 0; k3 < 5; ++k3) {
                        const uint64_t kf = static_cast<uint64_t>(k3 * 200 + k2 * 40 + k1 * 8 + k0);
                        if constexpr (FuseScale) {
                            yr[k3] = vmulq_f64(yr[k3], vscale);
                            yi[k3] = vmulq_f64(yi[k3], vscale);
                        }
                        out_r[kf][p] = yr[k3];
                        out_i[kf][p] = yi[k3];
                    }
                }
            }
        }
    }
    const bool use_stnp = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    for (uint64_t kf = 0; kf < 1000u; ++kf) {
        double* dst = out + (kf * 1000u + r_blk) * 2u;
        const float64x2_t z0 = vzip1q_f64(out_r[kf][0], out_i[kf][0]);
        const float64x2_t z1 = vzip2q_f64(out_r[kf][0], out_i[kf][0]);
        const float64x2_t z2 = vzip1q_f64(out_r[kf][1], out_i[kf][1]);
        const float64x2_t z3 = vzip2q_f64(out_r[kf][1], out_i[kf][1]);
        const float64x2_t z4 = vzip1q_f64(out_r[kf][2], out_i[kf][2]);
        const float64x2_t z5 = vzip2q_f64(out_r[kf][2], out_i[kf][2]);
        const float64x2_t z6 = vzip1q_f64(out_r[kf][3], out_i[kf][3]);
        const float64x2_t z7 = vzip2q_f64(out_r[kf][3], out_i[kf][3]);
        if (use_stnp) {
            stnp_64_f64(dst + 0, z0, z1, z2, z3);
            stnp_64_f64(dst + 8, z4, z5, z6, z7);
        } else {
            vst1q_f64(dst + 0, z0); vst1q_f64(dst + 2, z1);
            vst1q_f64(dst + 4, z2); vst1q_f64(dst + 6, z3);
            vst1q_f64(dst + 8, z4); vst1q_f64(dst + 10, z5);
            vst1q_f64(dst + 12, z6); vst1q_f64(dst + 14, z7);
        }
    }
}

// ---- r2c(2^22) via cfft_multipass(2^21 = 2048x1024, B_c=2048, cm=(0,1,0)) + exact unpack_r2c(2^22, B=2048) ----
struct TwR2C2p22 {
    // UnityRoots(2^21, B_c=2048)
    alignas(64) double c_lo_c[2048], c_lo_s[2048];
    alignas(64) double c_hi_c[1024], c_hi_s[1024];
    // Tw2048 extracted from UnityRoots(2^21, 2048) at step=1024
    alignas(64) double t2048_s0_c[7][256], t2048_s0_s[7][256];
    alignas(64) double t2048_s1_c[7][32],  t2048_s1_s[7][32];
    alignas(64) double t2048_s2_c[7][4],   t2048_s2_s[7][4];
    // Tw1024 extracted from UnityRoots(2^21, 2048) at step=2048
    alignas(64) double t1024_s0_c[512],    t1024_s0_s[512];
    alignas(64) double t1024_s1_c[7][64],  t1024_s1_s[7][64];
    alignas(64) double t1024_s2_c[7][8],   t1024_s2_s[7][8];
    // UnityRoots(2^22, B_u=2048) for unpack_r2c (only k < 2^20 -> q < 512!)
    alignas(64) double u_lo_c[2048], u_lo_s[2048];
    alignas(64) double u_hi_c[512],  u_hi_s[512];

    TwR2C2p22() {
        auto build_lo_hi = [](size_t N, size_t B, double* lo_c, double* lo_s, double* hi_c, double* hi_s, size_t hi_keep) {
            const size_t M = N / B;
            const double twopi_N = 2.0 * std::numbers::pi / static_cast<double>(N);
            for (size_t j = 0; j < B; ++j) {
                const double a = static_cast<double>(j) * twopi_N;
                lo_c[j] = std::cos(a);
                lo_s[j] = std::sin(a);
            }
            std::vector<double> thc(M), ths(M);
            const double twopi_M = 2.0 * std::numbers::pi / static_cast<double>(M);
            thc[0] = 1.0; ths[0] = 0.0;
            for (size_t k = 1; k <= M / 8; ++k) {
                const double a = static_cast<double>(k) * twopi_M;
                const double cc = std::cos(a), ss = std::sin(a);
                thc[k] = cc; ths[k] = ss;
                thc[M / 4 - k] = ss; ths[M / 4 - k] = cc;
                thc[M / 4 + k] = -ss; ths[M / 4 + k] = cc;
                thc[M / 2 - k] = -cc; ths[M / 2 - k] = ss;
            }
            thc[M / 4] = -0.0; ths[M / 4] = 1.0;
            thc[M / 2] = -1.0; ths[M / 2] = 0.0;
            for (size_t k = 1; k < M / 2; ++k) { thc[M - k] = thc[k]; ths[M - k] = -ths[k]; }
            std::copy_n(thc.data(), hi_keep, hi_c);
            std::copy_n(ths.data(), hi_keep, hi_s);
        };
        build_lo_hi(size_t{1} << 21, 2048, c_lo_c, c_lo_s, c_hi_c, c_hi_s, 1024);
        build_lo_hi(size_t{1} << 22, 2048, u_lo_c, u_lo_s, u_hi_c, u_hi_s, 512);

        auto eval_c = [&](size_t idx, double& out_c, double& out_s) {
            constexpr size_t M = size_t{1} << 21;
            size_t k = idx & (M - 1u);
            const bool neg = k > (M >> 1);
            if (neg) k = M - k;
            const size_t q = k >> 11, rem = k & 2047u;
            double wc, ws;
            if (q == 0) {
                wc = c_lo_c[rem]; ws = c_lo_s[rem];
            } else {
                wc = std::fma(c_lo_c[rem], c_hi_c[q], -(c_lo_s[rem] * c_hi_s[q]));
                ws = std::fma(c_lo_c[rem], c_hi_s[q], c_lo_s[rem] * c_hi_c[q]);
            }
            if (neg) ws = -ws;
            out_c = wc; out_s = ws;
        };
        for (int k = 1; k < 8; ++k) {
            for (int i = 0; i < 256; ++i) eval_c(static_cast<size_t>(k) * static_cast<size_t>(i) * 1024u, t2048_s0_c[k - 1][i], t2048_s0_s[k - 1][i]);
            for (int i = 0; i < 32; ++i)  eval_c(static_cast<size_t>(k) * static_cast<size_t>(i) * 8u * 1024u, t2048_s1_c[k - 1][i], t2048_s1_s[k - 1][i]);
            for (int i = 0; i < 4; ++i)   eval_c(static_cast<size_t>(k) * static_cast<size_t>(i) * 64u * 1024u, t2048_s2_c[k - 1][i], t2048_s2_s[k - 1][i]);
        }
        for (int i = 0; i < 512; ++i) eval_c(static_cast<size_t>(i) * 2048u, t1024_s0_c[i], t1024_s0_s[i]);
        for (int k = 1; k < 8; ++k) {
            for (int i = 0; i < 64; ++i) eval_c(static_cast<size_t>(k) * static_cast<size_t>(i) * 2u * 2048u, t1024_s1_c[k - 1][i], t1024_s1_s[k - 1][i]);
            for (int i = 0; i < 8; ++i)  eval_c(static_cast<size_t>(k) * static_cast<size_t>(i) * 16u * 2048u, t1024_s2_c[k - 1][i], t1024_s2_s[k - 1][i]);
        }
    }
};
inline const TwR2C2p22& tw_r2c2p22() noexcept {
    static const TwR2C2p22 t;
    return t;
}

__attribute__((always_inline)) static inline void apply_2p21_twiddle_pair(
    float64x2_t& vr, float64x2_t& vi, uint64_t r, uint64_t j, const TwR2C2p22& tw) noexcept {
    if (j == 0u) return;
    uint64_t k0 = r * j;
    uint64_t k1 = k0 + j;
    constexpr uint64_t M = uint64_t{1} << 21;
    constexpr uint64_t half_M = M >> 1;
    const bool neg0 = k0 > half_M;
    const bool neg1 = k1 > half_M;
    if (neg0) k0 = M - k0;
    if (neg1) k1 = M - k1;
    const uint64_t q0 = k0 >> 11, rem0 = k0 & 2047u;
    const uint64_t q1 = k1 >> 11, rem1 = k1 & 2047u;
    const float64x2_t lc = {tw.c_lo_c[rem0], tw.c_lo_c[rem1]};
    const float64x2_t ls = {tw.c_lo_s[rem0], tw.c_lo_s[rem1]};
    float64x2_t wc, ws;
    if (q0 == 0u && q1 == 0u) {
        wc = lc; ws = ls;
    } else {
        const float64x2_t hc = {tw.c_hi_c[q0], tw.c_hi_c[q1]};
        const float64x2_t hs = {tw.c_hi_s[q0], tw.c_hi_s[q1]};
        wc = vfmaq_f64(vnegq_f64(vmulq_f64(ls, hs)), lc, hc);
        ws = vfmaq_f64(vmulq_f64(ls, hc), lc, hs);
        if (q0 == 0u) {
            wc = vsetq_lane_f64(tw.c_lo_c[rem0], wc, 0);
            ws = vsetq_lane_f64(tw.c_lo_s[rem0], ws, 0);
        } else if (q1 == 0u) {
            wc = vsetq_lane_f64(tw.c_lo_c[rem1], wc, 1);
            ws = vsetq_lane_f64(tw.c_lo_s[rem1], ws, 1);
        }
    }
    const float64x2_t sgn = {neg0 ? -1.0 : 1.0, neg1 ? -1.0 : 1.0};
    ws = vmulq_f64(ws, sgn);
    float64x2_t or_, oi_;
    cmul_fma_vec<true>(vr, vi, wc, ws, or_, oi_);
    if (r == 0u) {
        or_ = vsetq_lane_f64(vgetq_lane_f64(vr, 0), or_, 0);
        oi_ = vsetq_lane_f64(vgetq_lane_f64(vi, 0), oi_, 0);
    }
    vr = or_;
    vi = oi_;
}

// Forward 2048-pt row FFT with UnityRoots(2^21, 2048) + fused cm=1 FMA 4-step twiddle for r2c(2^22).
inline void fft2048_row_r2c2p22(const double* __restrict__ in, double* __restrict__ out, uint64_t j) noexcept {
    const TwR2C2p22& tw = tw_r2c2p22();
    alignas(64) double r0[256][8], i0[256][8];
    alignas(64) double r2[8][4][8], i2[8][4][8];

    for (int i = 0; i < 256; i += 2) {
        float64x2_t xr[8], xi[8], yr[8], yi[8], tr[8], ti[8];
        for (int k = 0; k < 8; ++k) {
            const float64x2x2_t v = vld2q_f64(in + (k * 256 + i) * 2);
            xr[k] = v.val[0]; xi[k] = v.val[1];
        }
        r8_vec<true>(xr, xi, yr, yi);
        tr[0] = yr[0]; ti[0] = yi[0];
        if (i == 0) {
            for (int k = 1; k < 8; ++k) {
                cmul_vec<true>(yr[k], yi[k], vld1q_f64(&tw.t2048_s0_c[k - 1][0]), vld1q_f64(&tw.t2048_s0_s[k - 1][0]), tr[k], ti[k]);
                tr[k] = vsetq_lane_f64(vgetq_lane_f64(yr[k], 0), tr[k], 0);
                ti[k] = vsetq_lane_f64(vgetq_lane_f64(yi[k], 0), ti[k], 0);
            }
        } else {
            for (int k = 1; k < 8; ++k) {
                cmul_vec<true>(yr[k], yi[k], vld1q_f64(&tw.t2048_s0_c[k - 1][i]), vld1q_f64(&tw.t2048_s0_s[k - 1][i]), tr[k], ti[k]);
            }
        }
        for (int k = 0; k < 8; k += 2) {
            vst1q_f64(&r0[i][k], vtrn1q_f64(tr[k], tr[k + 1]));
            vst1q_f64(&r0[i + 1][k], vtrn2q_f64(tr[k], tr[k + 1]));
            vst1q_f64(&i0[i][k], vtrn1q_f64(ti[k], ti[k + 1]));
            vst1q_f64(&i0[i + 1][k], vtrn2q_f64(ti[k], ti[k + 1]));
        }
    }
    for (int i = 0; i < 32; ++i) {
        float64x2_t wc[7], ws[7];
        if (i > 0) {
            for (int k = 1; k < 8; ++k) {
                wc[k - 1] = vdupq_n_f64(tw.t2048_s1_c[k - 1][i]);
                ws[k - 1] = vdupq_n_f64(tw.t2048_s1_s[k - 1][i]);
            }
        }
        for (int k0 = 0; k0 < 8; k0 += 2) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r0[k * 32 + i][k0]);
                xi[k] = vld1q_f64(&i0[k * 32 + i][k0]);
            }
            r8_vec<true>(xr, xi, yr, yi);
            vst1q_f64(&r0[i][k0], yr[0]);
            vst1q_f64(&i0[i][k0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) { vst1q_f64(&r0[k * 32][k0], yr[k]); vst1q_f64(&i0[k * 32][k0], yi[k]); }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<true>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                    vst1q_f64(&r0[k * 32 + i][k0], vr);
                    vst1q_f64(&i0[k * 32 + i][k0], vi);
                }
            }
        }
    }
    for (int k1 = 0; k1 < 8; ++k1) {
        for (int i = 0; i < 4; ++i) {
            float64x2_t wc[7], ws[7];
            if (i > 0) {
                for (int k = 1; k < 8; ++k) {
                    wc[k - 1] = vdupq_n_f64(tw.t2048_s2_c[k - 1][i]);
                    ws[k - 1] = vdupq_n_f64(tw.t2048_s2_s[k - 1][i]);
                }
            }
            for (int k0 = 0; k0 < 8; k0 += 2) {
                float64x2_t xr[8], xi[8], yr[8], yi[8];
                for (int k = 0; k < 8; ++k) {
                    xr[k] = vld1q_f64(&r0[k1 * 32 + k * 4 + i][k0]);
                    xi[k] = vld1q_f64(&i0[k1 * 32 + k * 4 + i][k0]);
                }
                r8_vec<true>(xr, xi, yr, yi);
                vst1q_f64(&r2[0][i][k0], yr[0]);
                vst1q_f64(&i2[0][i][k0], yi[0]);
                if (i == 0) {
                    for (int k = 1; k < 8; ++k) { vst1q_f64(&r2[k][0][k0], yr[k]); vst1q_f64(&i2[k][0][k0], yi[k]); }
                } else {
                    for (int k = 1; k < 8; ++k) {
                        float64x2_t vr, vi;
                        cmul_vec<true>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                        vst1q_f64(&r2[k][i][k0], vr);
                        vst1q_f64(&i2[k][i][k0], vi);
                    }
                }
            }
        }
        for (int k2 = 0; k2 < 8; ++k2) {
            float64x2_t out_r[4][4], out_i[4][4];
            for (int p = 0; p < 4; ++p) {
                const int k0 = p * 2;
                float64x2_t xr[4], xi[4], yr[4], yi[4];
                for (int k = 0; k < 4; ++k) {
                    xr[k] = vld1q_f64(&r2[k2][k][k0]);
                    xi[k] = vld1q_f64(&i2[k2][k][k0]);
                }
                r4_vec<true>(xr, xi, yr, yi);
                for (int k3 = 0; k3 < 4; ++k3) { out_r[k3][p] = yr[k3]; out_i[k3][p] = yi[k3]; }
            }
            for (int k3 = 0; k3 < 4; ++k3) {
                const uint64_t r_base = static_cast<uint64_t>(k3 * 512 + k2 * 64 + k1 * 8);
                for (int p = 0; p < 4; ++p) {
                    apply_2p21_twiddle_pair(out_r[k3][p], out_i[k3][p], r_base + static_cast<uint64_t>(p * 2), j, tw);
                }
                double* dst = out + r_base * 2;
                vst1q_f64(dst + 0,  vzip1q_f64(out_r[k3][0], out_i[k3][0]));
                vst1q_f64(dst + 2,  vzip2q_f64(out_r[k3][0], out_i[k3][0]));
                vst1q_f64(dst + 4,  vzip1q_f64(out_r[k3][1], out_i[k3][1]));
                vst1q_f64(dst + 6,  vzip2q_f64(out_r[k3][1], out_i[k3][1]));
                vst1q_f64(dst + 8,  vzip1q_f64(out_r[k3][2], out_i[k3][2]));
                vst1q_f64(dst + 10, vzip2q_f64(out_r[k3][2], out_i[k3][2]));
                vst1q_f64(dst + 12, vzip1q_f64(out_r[k3][3], out_i[k3][3]));
                vst1q_f64(dst + 14, vzip2q_f64(out_r[k3][3], out_i[k3][3]));
            }
        }
    }
}

// Forward 1024-pt row FFT with UnityRoots(2^21, 2048) at step=2048 for r2c(2^22).
inline void fft1024_row_r2c2p22(const double* __restrict__ in, double* __restrict__ out) noexcept {
    const TwR2C2p22& tw = tw_r2c2p22();
    alignas(64) double r0[512][2], i0[512][2];
    alignas(64) double r2[8][8][2], i2[8][8][2];

    for (int i = 0; i < 512; i += 2) {
        const float64x2x2_t a = vld2q_f64(in + i * 2);
        const float64x2x2_t b = vld2q_f64(in + (512 + i) * 2);
        const float64x2_t y0r = vaddq_f64(a.val[0], b.val[0]), y0i = vaddq_f64(a.val[1], b.val[1]);
        const float64x2_t d1r = vsubq_f64(a.val[0], b.val[0]), d1i = vsubq_f64(a.val[1], b.val[1]);
        float64x2_t y1r, y1i;
        cmul_vec<true>(d1r, d1i, vld1q_f64(&tw.t1024_s0_c[i]), vld1q_f64(&tw.t1024_s0_s[i]), y1r, y1i);
        if (i == 0) {
            y1r = vsetq_lane_f64(vgetq_lane_f64(d1r, 0), y1r, 0);
            y1i = vsetq_lane_f64(vgetq_lane_f64(d1i, 0), y1i, 0);
        }
        vst1q_f64(&r0[i][0], vtrn1q_f64(y0r, y1r));
        vst1q_f64(&r0[i + 1][0], vtrn2q_f64(y0r, y1r));
        vst1q_f64(&i0[i][0], vtrn1q_f64(y0i, y1i));
        vst1q_f64(&i0[i + 1][0], vtrn2q_f64(y0i, y1i));
    }
    for (int i = 0; i < 64; ++i) {
        float64x2_t xr[8], xi[8], yr[8], yi[8];
        for (int k = 0; k < 8; ++k) {
            xr[k] = vld1q_f64(&r0[k * 64 + i][0]);
            xi[k] = vld1q_f64(&i0[k * 64 + i][0]);
        }
        r8_vec<true>(xr, xi, yr, yi);
        vst1q_f64(&r0[i][0], yr[0]);
        vst1q_f64(&i0[i][0], yi[0]);
        if (i == 0) {
            for (int k = 1; k < 8; ++k) { vst1q_f64(&r0[k * 64][0], yr[k]); vst1q_f64(&i0[k * 64][0], yi[k]); }
        } else {
            for (int k = 1; k < 8; ++k) {
                float64x2_t vr, vi;
                cmul_vec<true>(yr[k], yi[k], vdupq_n_f64(tw.t1024_s1_c[k - 1][i]), vdupq_n_f64(tw.t1024_s1_s[k - 1][i]), vr, vi);
                vst1q_f64(&r0[k * 64 + i][0], vr);
                vst1q_f64(&i0[k * 64 + i][0], vi);
            }
        }
    }
    for (int k1 = 0; k1 < 8; ++k1) {
        for (int i = 0; i < 8; ++i) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r0[k1 * 64 + k * 8 + i][0]);
                xi[k] = vld1q_f64(&i0[k1 * 64 + k * 8 + i][0]);
            }
            r8_vec<true>(xr, xi, yr, yi);
            vst1q_f64(&r2[0][i][0], yr[0]);
            vst1q_f64(&i2[0][i][0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) { vst1q_f64(&r2[k][0][0], yr[k]); vst1q_f64(&i2[k][0][0], yi[k]); }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<true>(yr[k], yi[k], vdupq_n_f64(tw.t1024_s2_c[k - 1][i]), vdupq_n_f64(tw.t1024_s2_s[k - 1][i]), vr, vi);
                    vst1q_f64(&r2[k][i][0], vr);
                    vst1q_f64(&i2[k][i][0], vi);
                }
            }
        }
        for (int k2 = 0; k2 < 8; ++k2) {
            float64x2_t xr[8], xi[8], yr[8], yi[8];
            for (int k = 0; k < 8; ++k) {
                xr[k] = vld1q_f64(&r2[k2][k][0]);
                xi[k] = vld1q_f64(&i2[k2][k][0]);
            }
            r8_vec<true>(xr, xi, yr, yi);
            for (int k3 = 0; k3 < 8; ++k3) {
                const uint64_t r_base = static_cast<uint64_t>(k3 * 128 + k2 * 16 + k1 * 2);
                double* dst = out + r_base * 2;
                vst1q_f64(dst + 0, vzip1q_f64(yr[k3], yi[k3]));
                vst1q_f64(dst + 2, vzip2q_f64(yr[k3], yi[k3]));
            }
        }
    }
}

// Fused tiled transpose + exact r2c unpack (+ 0.5*scale at output) for strip k2_blk..k2_blk+7 of r2c(2^22).
template<bool UseStnp>
inline void unpack_r2c2p22_strip(const double* __restrict__ res, double* __restrict__ out,
                                 uint64_t k2_blk, double half_scale) noexcept {
    const TwR2C2p22& tw = tw_r2c2p22();
    const float64x2_t vhs_out = vdupq_n_f64(half_scale);
    alignas(64) double tile_a[8][16], tile_b[8][16];
    alignas(64) double out_lo[16], out_hi[16];
    const uint64_t k2p_base = 1023u - (k2_blk + 7u); // mirror k2' in [1016 - k2_blk, 1023 - k2_blk]

    // r_blk == 0 (r = 1..7, r' = 2041..2047)
    for (uint64_t dr = 1; dr < 8u; ++dr) {
        std::memcpy(tile_a[dr], res + (dr * 1024u + k2_blk) * 2u, 128u);
        std::memcpy(tile_b[dr], res + ((2048u - dr) * 1024u + k2p_base) * 2u, 128u);
    }
    for (uint64_t dk = 0; dk < 8u; ++dk) {
        const uint64_t k2 = k2_blk + dk;
        const uint64_t k2p = 1023u - k2;
        const uint64_t dkp = 7u - dk;
        const double hc = tw.u_hi_c[k2], hs = tw.u_hi_s[k2];
        double* dlo = out + (k2 * 2048u) * 2u;
        double* dhi = out + (k2p * 2048u) * 2u;
        for (uint64_t r = 1; r < 8u; ++r) {
            const double ar = tile_a[r][dk * 2u],      ai = tile_a[r][dk * 2u + 1u];
            const double br = tile_b[r][dkp * 2u],     bi = tile_b[r][dkp * 2u + 1u];
            const double er = ar + br, ei = ai - bi;
            const double ur = ai + bi, ui = br - ar;
            double c, s;
            if (k2 == 0u) {
                c = tw.u_lo_c[r]; s = tw.u_lo_s[r];
            } else {
                c = std::fma(tw.u_lo_c[r], hc, -(tw.u_lo_s[r] * hs));
                s = std::fma(tw.u_lo_c[r], hs, tw.u_lo_s[r] * hc);
            }
            const double or_ = std::fma(c, ur, s * ui);
            const double oi_ = std::fma(-s, ur, c * ui);
            dlo[r * 2u] = (er + or_) * half_scale;
            dlo[r * 2u + 1u] = (ei + oi_) * half_scale;
            dhi[(2048u - r) * 2u] = (er - or_) * half_scale;
            dhi[(2048u - r) * 2u + 1u] = (oi_ - ei) * half_scale;
        }
    }

    // r_blk = 8, 16, ..., 2040 (full 8x8 tiles -> vectorized NEON + 128B stnp!)
    for (uint64_t r_blk = 8u; r_blk < 2048u; r_blk += 8u) {
        for (uint64_t dr = 0; dr < 8u; ++dr) {
            const uint64_t r = r_blk + dr;
            std::memcpy(tile_a[dr], res + (r * 1024u + k2_blk) * 2u, 128u);
            std::memcpy(tile_b[dr], res + ((2048u - r) * 1024u + k2p_base) * 2u, 128u);
        }
        for (uint64_t dk = 0; dk < 8u; ++dk) {
            const uint64_t k2 = k2_blk + dk;
            const uint64_t k2p = 1023u - k2;
            const uint64_t dkp = 7u - dk;
            const float64x2_t vhc = vdupq_n_f64(tw.u_hi_c[k2]);
            const float64x2_t vhs = vdupq_n_f64(tw.u_hi_s[k2]);
            for (uint64_t dr = 0; dr < 8u; dr += 2u) {
                const uint64_t r = r_blk + dr;
                const float64x2_t ar = {tile_a[dr][dk * 2u],      tile_a[dr + 1u][dk * 2u]};
                const float64x2_t ai = {tile_a[dr][dk * 2u + 1u], tile_a[dr + 1u][dk * 2u + 1u]};
                const float64x2_t br = {tile_b[dr][dkp * 2u],      tile_b[dr + 1u][dkp * 2u]};
                const float64x2_t bi = {tile_b[dr][dkp * 2u + 1u], tile_b[dr + 1u][dkp * 2u + 1u]};
                const float64x2_t er = vaddq_f64(ar, br);
                const float64x2_t ei = vsubq_f64(ai, bi);
                const float64x2_t ur = vaddq_f64(ai, bi);
                const float64x2_t ui = vsubq_f64(br, ar);
                const float64x2_t lc = vld1q_f64(&tw.u_lo_c[r]);
                const float64x2_t ls = vld1q_f64(&tw.u_lo_s[r]);
                float64x2_t c, s;
                if (k2 == 0u) {
                    c = lc; s = ls;
                } else {
                    c = vfmaq_f64(vnegq_f64(vmulq_f64(ls, vhs)), lc, vhc);
                    s = vfmaq_f64(vmulq_f64(ls, vhc), lc, vhs);
                }
                const float64x2_t or_ = vfmaq_f64(vmulq_f64(s, ui), c, ur);
                const float64x2_t oi_ = vfmaq_f64(vmulq_f64(c, ui), vnegq_f64(s), ur);
                const float64x2_t lr = vmulq_f64(vaddq_f64(er, or_), vhs_out);
                const float64x2_t li = vmulq_f64(vaddq_f64(ei, oi_), vhs_out);
                const float64x2_t hr = vmulq_f64(vsubq_f64(er, or_), vhs_out);
                const float64x2_t hi = vmulq_f64(vsubq_f64(oi_, ei), vhs_out);
                vst1q_f64(out_lo + dr * 2u + 0u, vzip1q_f64(lr, li));
                vst1q_f64(out_lo + dr * 2u + 2u, vzip2q_f64(lr, li));
                // r' = 2048 - (r_blk + dr) -> reversed order inside out_hi[0..7]!
                // dr=0 -> slot 7, dr=1 -> slot 6, ..., dr=7 -> slot 0!
                vst1q_f64(out_hi + (7u - dr) * 2u, vzip1q_f64(hr, hi));
                vst1q_f64(out_hi + (6u - dr) * 2u, vzip2q_f64(hr, hi));
            }
            double* dlo = out + (k2 * 2048u + r_blk) * 2u;
            double* dhi = out + (k2p * 2048u + (2048u - r_blk - 7u)) * 2u;
            if constexpr (UseStnp) {
                stnp_64_f64(dlo + 0, vld1q_f64(out_lo + 0), vld1q_f64(out_lo + 2), vld1q_f64(out_lo + 4), vld1q_f64(out_lo + 6));
                stnp_64_f64(dlo + 8, vld1q_f64(out_lo + 8), vld1q_f64(out_lo + 10), vld1q_f64(out_lo + 12), vld1q_f64(out_lo + 14));
                stnp_64_f64(dhi + 0, vld1q_f64(out_hi + 0), vld1q_f64(out_hi + 2), vld1q_f64(out_hi + 4), vld1q_f64(out_hi + 6));
                stnp_64_f64(dhi + 8, vld1q_f64(out_hi + 8), vld1q_f64(out_hi + 10), vld1q_f64(out_hi + 12), vld1q_f64(out_hi + 14));
            } else {
                std::memcpy(dlo, out_lo, 128u);
                std::memcpy(dhi, out_hi, 128u);
            }
        }
    }
}
#endif // defined(__aarch64__)

} // namespace sm::detail::fft::exact_cpu
