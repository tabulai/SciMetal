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
#include <cstdint>
#include <cstring>
#include <numbers>
#include <vector>

namespace sm::detail::fft::exact_cpu {

struct C128 {
    double r, i;
};

struct ExactTwiddle2Level {
    std::vector<double> lo_r, lo_i;
    std::vector<double> hi_r, hi_i;
};

inline ExactTwiddle2Level make_twiddle_2level(uint64_t m1, uint64_t m2) {
    ExactTwiddle2Level tbl;
    tbl.lo_r.resize(m2);
    tbl.lo_i.resize(m2);
    tbl.hi_r.resize(m1);
    tbl.hi_i.resize(m1);
    const uint64_t N = m1 * m2;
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
    tbl.hi_r[n4] = 0.0;
    tbl.hi_i[n4] = -1.0;
    tbl.hi_r[n2] = -1.0;
    tbl.hi_i[n2] = 0.0;
    for (uint64_t k = 1; k < n2; ++k) {
        tbl.hi_r[m1 - k] = tbl.hi_r[k];
        tbl.hi_i[m1 - k] = -tbl.hi_i[k];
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

__attribute__((always_inline)) static inline void cmul_nofma_vec(
    float64x2_t ar, float64x2_t ai, float64x2_t wr, float64x2_t wi, float64x2_t& out_r, float64x2_t& out_i) noexcept {
#pragma clang fp contract(off)
    out_r = vsubq_f64(vmulq_f64(ar, wr), vmulq_f64(ai, wi));
    out_i = vaddq_f64(vmulq_f64(ar, wi), vmulq_f64(ai, wr));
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
        o3i = vnegq_f64(vmulq_f64(vh, vaddq_f64(o3ur, o3ui)));
    } else {
        o1r = vmulq_f64(vh, vsubq_f64(o1ur, o1ui));
        o1i = vmulq_f64(vh, vaddq_f64(o1ur, o1ui));
        o3r = vnegq_f64(vmulq_f64(vh, vaddq_f64(o3ur, o3ui)));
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
    hi[M / 4] = {0.0, 1.0};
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
    alignas(64) double r0[512][8], i0[512][8];
    alignas(64) double r1[8][64][8], i1[8][64][8];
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

    // Stage 1: radix-8, ido=64, l1=8 (vectorized over k0 pairs; twiddles hoisted across k0)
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
            vst1q_f64(&r1[0][i][k0], yr[0]);
            vst1q_f64(&i1[0][i][k0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) {
                    vst1q_f64(&r1[k][0][k0], yr[k]);
                    vst1q_f64(&i1[k][0][k0], yi[k]);
                }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                    vst1q_f64(&r1[k][i][k0], vr);
                    vst1q_f64(&i1[k][i][k0], vi);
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
                    xr[k] = vld1q_f64(&r1[k1][k * 8 + i][k0]);
                    xi[k] = vld1q_f64(&i1[k1][k * 8 + i][k0]);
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
    alignas(64) double r0[256][8], i0[256][8];   // 32 KiB
    alignas(64) double r1[8][32][8], i1[8][32][8]; // 32 KiB
    alignas(64) double r2[8][4][8], i2[8][4][8];   // 4 KiB -> 68 KiB total (fits L1D!)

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
            vst1q_f64(&r1[0][i][k0], yr[0]);
            vst1q_f64(&i1[0][i][k0], yi[0]);
            if (i == 0) {
                for (int k = 1; k < 8; ++k) {
                    vst1q_f64(&r1[k][0][k0], yr[k]);
                    vst1q_f64(&i1[k][0][k0], yi[k]);
                }
            } else {
                for (int k = 1; k < 8; ++k) {
                    float64x2_t vr, vi;
                    cmul_vec<Fwd>(yr[k], yi[k], wc[k - 1], ws[k - 1], vr, vi);
                    vst1q_f64(&r1[k][i][k0], vr);
                    vst1q_f64(&i1[k][i][k0], vi);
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
                    xr[k] = vld1q_f64(&r1[k1][k * 4 + i][k0]);
                    xi[k] = vld1q_f64(&i1[k1][k * 4 + i][k0]);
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
#endif // defined(__aarch64__)

} // namespace sm::detail::fft::exact_cpu
