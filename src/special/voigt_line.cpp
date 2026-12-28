#include "special/voigt_line.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sm::detail::special {
#if defined(__ARM_NEON)
namespace {
constexpr double inv_sqrt_pi = std::numbers::inv_sqrtpi;
constexpr double inv_sqrt_two_pi = 0.398942280401432677939946;
constexpr float position_limit = 1e8f;
constexpr double wings_from = 8;    // |z| from which the asymptotic series is used
constexpr uint32_t block_size = 64; // positions examined together

inline double fma(double a, double b, double c) { return __builtin_fma(a, b, c); } // a * b + c

// w on the real axis at the expansion centres u = (k + 1/2) / 32: exp(-u^2) and
// 2/sqrt(pi) times Dawson's integral. The latter follows its differential
// equation from centre to centre, along which errors shrink.
struct Axis {
    static constexpr uint32_t count = 344;
    double u[count], real[count], imaginary[count];
    Axis() noexcept {
        double value = 0, at = 0; // Im w(0) = 0
        for (uint32_t k = 0; k < count; ++k) {
            u[k] = (k + 0.5) / 32;
            const double h = u[k] - at;
            double before = value, term = (-2 * at * value + 2 * inv_sqrt_pi) * h, sum = value + term;
            for (int n = 1; n < 26; ++n) {
                const double next = (-2 * at * h * term - 2 * h * h * before) / (n + 1);
                before = term;
                term = next;
                sum += term;
            }
            value = sum;
            at = u[k];
            real[k] = std::exp(-at * at);
            imaginary[k] = value;
        }
    }
};
const Axis& axis() noexcept {
    static const Axis nodes;
    return nodes;
}

// The map from a Taylor polynomial of degree 7 around a centre, in units of the
// centres' distance, to the cubics of the four intervals between centres in
// units of their width: shifts to their midpoints, and drops degrees 4 and 5
// against Chebyshev polynomials (T4/8 and T5/16 of 2t) on [-1/2, 1/2].
struct Refine {
    double map[8][16] = {};
    constexpr Refine() {
        for (int part = 0; part < 4; ++part)
            for (int m = 0; m < 8; ++m) {
                double b[8] = {}; // the shifted t^m
                b[m] = 1;
                const double d = (part + 0.5) / 4 - 0.5;
                for (int i = 0; i < 7; ++i)
                    for (int j = 6; j >= i; --j) b[j] += b[j + 1] * d;
                for (int j = 0, unit = 1; j < 6; ++j, unit *= 4) b[j] /= unit;
                map[m][4 * part + 0] = b[0] - b[4] / 128;
                map[m][4 * part + 1] = b[1] - 5 * b[5] / 256;
                map[m][4 * part + 2] = b[2] + b[4] / 4;
                map[m][4 * part + 3] = b[3] + 5 * b[5] / 16;
            }
    }
};
constexpr Refine refine;

// Weideman (1994), N = 32: w(z) for Im z > 0 to about 1e-13. With M = 2N,
// L = sqrt(N / sqrt 2) and t = L tan(k pi / 2M), k = 1-M..M-1, the values are
// Re FFT(fftshift([0, (L^2 + t^2) exp(-t^2)])) / 2M at indices N..1.
constexpr double weideman_length = 4.756828460010884;
constexpr double weideman[] = {
    -1.303320609785923e-12, 3.7409788203448313e-12, 8.0303694175072182e-12, -2.1543619583769588e-11,
    -5.5442466086469422e-11, 1.1658233890236944e-10, 4.1537422296376427e-10, -5.2310225202800509e-10,
    -3.2080152761152562e-09, 8.1248891431402499e-10, 2.3797556660166511e-08, 2.2930438996923873e-08,
    -1.4813078930234888e-07, -4.1840763713336529e-07, 4.2558331368409926e-07, 4.4015317314210187e-06,
    6.8210319438830225e-06, -2.140961920192716e-05, -0.00013075449254624407, -0.00024532980270027232,
    0.00039259136070065914, 0.0045195411053492417, 0.019006155784845186, 0.057304403529837046,
    0.14060716226893757, 0.29544451071508704, 0.54601397206393409, 0.90192548936479955,
    1.3455441692345449, 1.8256696296324813, 2.2635372999002676, 2.5722534081245692,
};
} // namespace

bool VoigtLine::supports(float sigma, float gamma) noexcept {
    const auto width = [](float v) { return v == 0 || (v >= 1e-8f && v <= 1e8f); };
    return width(sigma) && width(gamma);
}

VoigtLine::VoigtLine(float sigma, float gamma) noexcept : sigma_(sigma) {
    if (sigma == 0 && gamma == 0) {
        kind_ = Kind::delta;
        return;
    }
    if (sigma == 0) { // Lorentzian: the leading term of the wings everywhere
        wing_scale_ = static_cast<float>(1 / static_cast<double>(gamma));
        wing_shift_ = 1;
        wings_[0] = static_cast<float>(1 / (std::numbers::pi * gamma));
        return;
    }
    const double inverse = std::numbers::sqrt2 / 2 / sigma_, amplitude = inv_sqrt_two_pi / sigma_;
    const double y = gamma * inverse, scale = split * per_unit * inverse;
    scale_ = static_cast<float>(scale);
    scale_low_ = static_cast<float>(scale - scale_);
    double reach = 0; // of the table, in units of u
    if (gamma == 0) {
        // Up to where the profile nears the end of float32's normal range;
        // finish() rounds the rest from double precision.
        kind_ = Kind::gaussian;
        reach = std::sqrt(85 + std::log(amplitude)) - 1.0 / per_unit;
    } else {
        reach = std::sqrt(std::max(wings_from * wings_from - y * y, 0.0));
        build_wings(y, amplitude);
    }
    const uint32_t centres = std::min(static_cast<uint32_t>(std::ceil(per_unit * reach)), max_centres);
    intervals_ = static_cast<float>(split * centres);
    if (centres) build_table(y, amplitude, centres);
}

// Taylor coefficients of the profile around each centre z = u + iy, from
// w' = -2 z w + 2i/sqrt(pi) and its derivatives, re-expanded over the
// intervals between the centres.
void VoigtLine::build_table(double y, double amplitude, uint32_t n) noexcept {
    const Axis& nodes = axis();
    const double* u = nodes.u;
    double re[max_centres], im[max_centres], re1[max_centres], im1[max_centres];
    if (y < 0.1) {
        // Re w is small next to Im w in the wings; expand from the axis, where
        // it is known to full relative accuracy: terms (iy)^m w^(m)(u) / m!.
        double a0[max_centres], b0[max_centres];
        for (uint32_t k = 0; k < n; ++k) {
            a0[k] = nodes.real[k];
            b0[k] = nodes.imaginary[k];
            re1[k] = -y * fma(-2 * u[k], b0[k], 2 * inv_sqrt_pi);
            im1[k] = y * (-2 * u[k] * a0[k]);
            re[k] = a0[k] + re1[k];
            im[k] = b0[k] + im1[k];
        }
        const int last = y < 1e-3 ? 4 : 12;
        for (int m = 1; m < last; ++m) {
            const double f = 2 * y / (m + 1), g = 2 * y * y / (m + 1);
            for (uint32_t k = 0; k < n; ++k) {
                const double v = f * u[k], a = fma(v, im1[k], g * a0[k]), b = fma(-v, re1[k], g * b0[k]);
                a0[k] = re1[k], b0[k] = im1[k], re1[k] = a, im1[k] = b;
                re[k] += a;
                im[k] += b;
            }
        }
    } else {
        double zr[max_centres], zi[max_centres], qr[max_centres], qi[max_centres];
        const double near = weideman_length + y, far = weideman_length - y;
        for (uint32_t k = 0; k < n; ++k) {
            const double norm = 1 / fma(u[k], u[k], near * near);
            qr[k] = near * norm; // 1 / (L - iz)
            qi[k] = u[k] * norm;
            zr[k] = fma(far, qr[k], -u[k] * qi[k]);
            zi[k] = fma(far, qi[k], u[k] * qr[k]);
            re[k] = im[k] = 0;
        }
        for (const double c : weideman)
            for (uint32_t k = 0; k < n; ++k) {
                const double t = fma(re[k], zr[k], fma(-im[k], zi[k], c));
                im[k] = fma(re[k], zi[k], im[k] * zr[k]);
                re[k] = t;
            }
        for (uint32_t k = 0; k < n; ++k) {
            const double a = 2 * fma(re[k], qr[k], -im[k] * qi[k]) + inv_sqrt_pi, b = 2 * fma(re[k], qi[k], im[k] * qr[k]);
            re[k] = fma(a, qr[k], -b * qi[k]);
            im[k] = fma(a, qi[k], b * qr[k]);
        }
    }
    constexpr uint32_t terms = 8;
    constexpr double h = 1.0 / per_unit;
    double c[terms][max_centres];
    for (uint32_t k = 0; k < n; ++k) {
        re1[k] = -2 * h * fma(u[k], re[k], -y * im[k]);
        im1[k] = fma(-2 * h, fma(u[k], im[k], y * re[k]), 2 * h * inv_sqrt_pi);
        c[0][k] = amplitude * re[k];
        c[1][k] = amplitude * re1[k];
    }
    for (uint32_t m = 1; m + 1 < terms; ++m) {
        const double f = -2 * h / (m + 1), g = f * h;
        for (uint32_t k = 0; k < n; ++k) {
            const double a = fma(f, fma(u[k], re1[k], -y * im1[k]), g * re[k]);
            const double b = fma(f, fma(u[k], im1[k], y * re1[k]), g * im[k]);
            re[k] = re1[k], im[k] = im1[k], re1[k] = a, im1[k] = b;
            c[m + 1][k] = amplitude * a;
        }
    }
    // Each interval's cubic is a fixed linear map of the expansion around its centre.
    for (uint32_t k = 0; k < n; ++k) {
        double cubic[4 * split] = {};
        for (uint32_t m = 0; m < terms; ++m)
            for (uint32_t j = 0; j < 4 * split; ++j) cubic[j] = fma(c[m][k], refine.map[m][j], cubic[j]);
        for (uint32_t j = 0; j < 4 * split; ++j) table_[split * k + j / 4][j % 4] = static_cast<float>(cubic[j]);
    }
}

// For |z| >= 8, w(z) = i/(sqrt(pi) z) (1 + 1/(2z^2) + 3/(2z^2)^2 + ...). With
// m = max(8, y)^2 and s = m / (u^2 + y^2) in (0, 1], Re w = y/(sqrt(pi) m) s P(s)
// where P is close to 1; interpolate it by a polynomial of degree 7.
void VoigtLine::build_wings(double y, double amplitude) noexcept {
    constexpr int count = 8;
    static constexpr double at[count] = { // Chebyshev points of [0, 1]
            0.0096073597983847847, 0.084265193848727382, 0.22221488349019886, 0.40245483899193585,
            0.5975451610080641, 0.77778511650980098, 0.91573480615127267, 0.99039264020161522
    };
    const double m = std::max(wings_from * wings_from, y * y);
    double value[count];
    for (int i = 0; i < count; ++i) {
        // 1/(2 z^2), and the real part divided by that of the leading term.
        const double r = at[i] / m, u = std::sqrt(std::max(m / at[i] - y * y, 0.0));
        const double qr = 0.5 * (u * u - y * y) * r * r, qi = -u * y * r * r;
        double tr = 1, ti = 0, sr = 1, si = 0;
        for (int k = 1; k <= 18; ++k) {
            const double a = (tr * qr - ti * qi) * (2 * k - 1);
            ti = (tr * qi + ti * qr) * (2 * k - 1);
            tr = a;
            sr += tr;
            si += ti;
        }
        value[i] = sr - u / y * si;
    }
    // Newton's divided differences, then powers of s.
    for (int j = 1; j < count; ++j)
        for (int i = count - 1; i >= j; --i) value[i] = (value[i] - value[i - 1]) / (at[i] - at[i - j]);
    double power[count] = {value[count - 1]};
    for (int i = count - 2; i >= 0; --i) {
        for (int j = count - 1; j > 0; --j) power[j] = power[j - 1] - at[i] * power[j];
        power[0] = value[i] - at[i] * power[0];
    }
    const double peak = amplitude * inv_sqrt_pi * y / m;
    for (int j = 0; j < count; ++j) wings_[j] = static_cast<float>(peak * power[j]);
    wing_scale_ = static_cast<float>(std::numbers::sqrt2 / 2 / sigma_ / std::sqrt(m));
    wing_shift_ = static_cast<float>(y * y / m);
}

// Positions the vector loops leave out: the Gaussian where float32 runs out of
// normal numbers (rounded from double precision, as SciPy does), and widths of zero.
void VoigtLine::finish(const float* x, uint32_t count, float* out) const noexcept {
    for (uint32_t i = 0; i < count; ++i) {
        if (kind_ == Kind::delta) {
            out[i] = x[i] == 0 ? std::numeric_limits<float>::infinity() : 0.0f;
        } else {
            const double v = x[i] / sigma_;
            out[i] = v * v > 400 ? 0.0f : static_cast<float>(inv_sqrt_two_pi / sigma_ * std::exp(-v * v / 2));
        }
    }
}

// One block with |x| in [lowest, highest], in whichever regions that spans.
void VoigtLine::block(const float* x, float* out, float lowest, float highest) const noexcept {
    const float32x4_t scale = vdupq_n_f32(scale_), low = vdupq_n_f32(scale_low_), minus_half = vdupq_n_f32(-0.5f);
    const auto lookup = [&](float32x4_t a, float32x4_t position) {
        const uint32x4_t k = vcvtq_u32_f32(position);
        const uint64_t k01 = vgetq_lane_u64(vreinterpretq_u64_u32(k), 0), k23 = vgetq_lane_u64(vreinterpretq_u64_u32(k), 1);
        const float32x4_t r0 = vld1q_f32(table_[static_cast<uint32_t>(k01)]), r1 = vld1q_f32(table_[k01 >> 32]);
        const float32x4_t r2 = vld1q_f32(table_[static_cast<uint32_t>(k23)]), r3 = vld1q_f32(table_[k23 >> 32]);
        const float64x2_t e01 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1)), o01 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
        const float64x2_t e23 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3)), o23 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));
        const float32x4_t c0 = vreinterpretq_f32_f64(vtrn1q_f64(e01, e23)), c1 = vreinterpretq_f32_f64(vtrn1q_f64(o01, o23));
        const float32x4_t c2 = vreinterpretq_f32_f64(vtrn2q_f64(e01, e23)), c3 = vreinterpretq_f32_f64(vtrn2q_f64(o01, o23));
        const float32x4_t t = vfmaq_f32(vfmaq_f32(vsubq_f32(minus_half, vcvtq_f32_u32(k)), a, scale), a, low);
        return vfmaq_f32(c0, t, vfmaq_f32(c1, t, vfmaq_f32(c2, t, c3)));
    };
    const float32x4_t wing_scale = vdupq_n_f32(wing_scale_), wing_shift = vdupq_n_f32(wing_shift_), one = vdupq_n_f32(1);
    const auto wing = [&](float32x4_t a) {
        const float32x4_t v = vmulq_f32(a, wing_scale);
        const float32x4_t s = vdivq_f32(one, vfmaq_f32(wing_shift, v, v));
        float32x4_t p = vdupq_n_f32(wings_[7]);
        for (int j = 6; j >= 0; --j) p = vfmaq_f32(vdupq_n_f32(wings_[j]), s, p);
        return vmulq_f32(s, p);
    };
    const float32x4_t end = vdupq_n_f32(intervals_);
    if (kind_ == Kind::delta) {
        finish(x, block_size, out);
    } else if (highest * scale_ < intervals_) {
        for (uint32_t i = 0; i < block_size; i += 4) {
            const float32x4_t a = vabsq_f32(vld1q_f32(x + i));
            vst1q_f32(out + i, lookup(a, vmulq_f32(a, scale)));
        }
    } else if (kind_ == Kind::gaussian) {
        for (uint32_t i = 0; i < block_size; i += 4) {
            const float32x4_t a = vabsq_f32(vld1q_f32(x + i)), position = vmulq_f32(a, scale);
            if (vmaxvq_f32(position) < intervals_) vst1q_f32(out + i, lookup(a, position));
            else finish(x + i, 4, out + i);
        }
    } else if (lowest * scale_ >= intervals_) {
        for (uint32_t i = 0; i < block_size; i += 4) vst1q_f32(out + i, wing(vabsq_f32(vld1q_f32(x + i))));
    } else {
        for (uint32_t i = 0; i < block_size; i += 4) {
            const float32x4_t a = vabsq_f32(vld1q_f32(x + i)), position = vmulq_f32(a, scale);
            const uint32x4_t inside = vcltq_f32(position, end);
            const float32x4_t safe = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(position), inside));
            vst1q_f32(out + i, vbslq_f32(inside, lookup(a, safe), wing(a)));
        }
    }
}

bool VoigtLine::evaluate(const float* x, uint64_t count, float* out) const noexcept {
    const float32x4_t scale = vdupq_n_f32(scale_), low = vdupq_n_f32(scale_low_);
    float padded[block_size], results[block_size];
    for (uint64_t first = 0; first < count; first += block_size) {
        const uint64_t n = std::min<uint64_t>(block_size, count - first);
        const float* in = x + first;
        float* to = out + first;
        if (n < block_size) { // the end runs through a padded copy
            std::copy_n(in, n, padded);
            std::fill(padded + n, padded + block_size, padded[0]);
            in = padded;
            to = results;
        }
        // Neighbouring positions usually share an interval. If the two ends do,
        // evaluate its cubic and confirm that every position belonged to it.
        bool done = false;
        const float start = std::fabs(in[0]) * scale_, stop = std::fabs(in[block_size - 1]) * scale_;
        if (start < intervals_ && stop < intervals_ && static_cast<uint32_t>(start) == static_cast<uint32_t>(stop)) {
            const uint32_t k = static_cast<uint32_t>(start);
            const float32x4_t row = vld1q_f32(table_[k]), centre = vdupq_n_f32(-(static_cast<float>(k) + 0.5f));
            const float32x4_t c0 = vdupq_laneq_f32(row, 0), c1 = vdupq_laneq_f32(row, 1);
            const float32x4_t c2 = vdupq_laneq_f32(row, 2), c3 = vdupq_laneq_f32(row, 3);
            float32x4_t far[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
            for (uint32_t i = 0; i < block_size; i += 16)
                for (uint32_t j = 0; j < 4; ++j) {
                    const float32x4_t a = vabsq_f32(vld1q_f32(in + i + 4 * j));
                    const float32x4_t t = vfmaq_f32(vfmaq_f32(centre, a, scale), a, low);
                    far[j] = vmaxq_f32(far[j], vabsq_f32(t)); // keeps NaN
                    vst1q_f32(to + i + 4 * j, vfmaq_f32(c0, t, vfmaq_f32(c1, t, vfmaq_f32(c2, t, c3))));
                }
            done = vmaxvq_f32(vmaxq_f32(vmaxq_f32(far[0], far[1]), vmaxq_f32(far[2], far[3]))) <= 0.501f;
        }
        if (!done) {
            float32x4_t small[2], large[2];
            small[0] = small[1] = large[0] = large[1] = vabsq_f32(vld1q_f32(in));
            for (uint32_t i = 0; i < block_size; i += 8)
                for (uint32_t j = 0; j < 2; ++j) {
                    const float32x4_t a = vabsq_f32(vld1q_f32(in + i + 4 * j));
                    small[j] = vminq_f32(small[j], a); // both keep NaN
                    large[j] = vmaxq_f32(large[j], a);
                }
            const float highest = vmaxvq_f32(vmaxq_f32(large[0], large[1]));
            if (!(highest <= position_limit)) return false;
            block(in, to, vminvq_f32(vminq_f32(small[0], small[1])), highest);
        }
        if (n < block_size) std::copy_n(results, n, out + first);
    }
    return true;
}
#else
bool VoigtLine::supports(float, float) noexcept { return false; }
VoigtLine::VoigtLine(float sigma, float) noexcept : sigma_(sigma) {}
bool VoigtLine::evaluate(const float*, uint64_t, float*) const noexcept { return false; }
#endif
} // namespace sm::detail::special
