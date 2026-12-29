#include "special/voigt_line.hpp"
#include "core/cpu_neon.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <mutex>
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
constexpr double wings_from = 8;        // |z| from which the asymptotic series is used (float32 line)
constexpr double exact_wings_from = 10; // |z| from which the asymptotic series is used (double exact line)
constexpr uint32_t block_size = 64;     // positions examined together (256B f32 / 512B f64)

template <bool Stream>
inline void store_f32_pair(float* dst, float32x4_t a, float32x4_t b) noexcept {
#if defined(__aarch64__)
    if constexpr (Stream) {
        asm volatile("stnp %q1, %q2, [%3]"
                     : "=m"(*reinterpret_cast<char (*)[32]>(dst))
                     : "w"(a), "w"(b), "r"(dst));
        return;
    }
#endif
    vst1q_f32(dst, a);
    vst1q_f32(dst + 4, b);
}

template <bool Stream>
inline void store_f64_pair(double* dst, float64x2_t a, float64x2_t b) noexcept {
#if defined(__aarch64__)
    if constexpr (Stream) {
        asm volatile("stnp %q1, %q2, [%3]"
                     : "=m"(*reinterpret_cast<char (*)[32]>(dst))
                     : "w"(a), "w"(b), "r"(dst));
        return;
    }
#endif
    vst1q_f64(dst, a);
    vst1q_f64(dst + 2, b);
}

inline double fma_d(double a, double b, double c) { return __builtin_fma(a, b, c); } // a * b + c

// w on the real axis at the expansion centres u = (k + 1/2) / 32: exp(-u^2) and
// 2/sqrt(pi) times Dawson's integral. The latter follows its differential
// equation from centre to centre, along which errors shrink.
struct Axis {
    static constexpr uint32_t count = 344;
    alignas(64) double u[count], real[count], imaginary[count];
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

// Map from a degree-9 Taylor polynomial around a centre (spacing 1/32) to
// degree-7 polynomials over the 2 sub-intervals of width 1/64, with Chebyshev
// economization of degrees 8 and 9 on [-1/2, 1/2].
struct RefineExact {
    double map[10][16] = {};
    constexpr RefineExact() {
        for (int part = 0; part < 2; ++part)
            for (int m = 0; m < 10; ++m) {
                double b[10] = {};
                b[m] = 1;
                const double d = (part + 0.5) / 2 - 0.5; // -0.25 or +0.25
                for (int i = 0; i < 9; ++i)
                    for (int j = 8; j >= i; --j) b[j] += b[j + 1] * d;
                for (int j = 0, unit = 1; j < 10; ++j, unit *= 2) b[j] /= unit;
                // T8(2t)/32768 = t^8 - (1/2)t^6 + (5/64)t^4 - (1/256)t^2 + 1/32768
                // T9(2t)/131072 = t^9 - (9/16)t^7 + (27/256)t^5 - (15/2048)t^3 + (9/65536)t
                const double b8 = b[8], b9 = b[9];
                map[m][8 * part + 0] = b[0] - b8 / 32768.0;
                map[m][8 * part + 1] = b[1] - 9.0 * b9 / 65536.0;
                map[m][8 * part + 2] = b[2] + b8 / 256.0;
                map[m][8 * part + 3] = b[3] + 15.0 * b9 / 2048.0;
                map[m][8 * part + 4] = b[4] - 5.0 * b8 / 64.0;
                map[m][8 * part + 5] = b[5] - 27.0 * b9 / 256.0;
                map[m][8 * part + 6] = b[6] + 0.5 * b8;
                map[m][8 * part + 7] = b[7] + 9.0 * b9 / 16.0;
            }
    }
};
constexpr RefineExact refine_exact;

// Weideman (1994), N = 32: w(z) for Im z > 0 to about 2e-14. With M = 2N,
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

// Weideman (1994), N = 40: w(z) for Im z >= 0.05 to < 8e-16 abs / < 6e-14 rel.
constexpr double weideman40_length = 5.3182958969449885;
constexpr double weideman40[] = {
    -1.7782104277376346e-15, 1.2442163732423919e-15, 1.1330330646562234e-14, -5.394808429316202e-15,
    -7.0794779778713792e-14, 1.3636041457690459e-14, 4.5307339276301687e-13, 1.2009598791424322e-13,
    -2.9076379707248684e-12, -2.7274182912151447e-12, 1.7714363309551116e-11, 3.4727332121065047e-11,
    -9.0551299791741255e-11, -3.5632341521818489e-10, 2.1085999613035256e-10, 3.0177804921649453e-09,
    3.2497465163316973e-09, -1.8315616800990142e-08, -6.3517734893991926e-08, 1.4198642359075642e-08,
    5.9121369529110952e-07, 1.4835661133546716e-06, -1.0660138983310546e-06, -1.8007447144659883e-05,
    -5.5913092642314872e-05, -3.9393631454787331e-05, 0.0004398070159869397, 0.0027054056330738348,
    0.010048186242783461, 0.029202916471241864, 0.071823617790743227, 0.15504263802479484,
    0.29989437996150048, 0.5266528988277086, 0.8472174576593815, 1.2563815675765131,
    1.7253830848179779, 2.2015137948783119, 2.6160541527618606, 2.8996245093897053,
};

// NEON-vectorized evaluation of w(u[k] + i*y) for k = 0..n-1 (even n or padded up to max_centres).
template <bool HighPrecision>
void eval_centres_neon(double y, uint32_t n, int small_y_terms, double* re, double* im) noexcept {
    const Axis& nodes = axis();
    const double* u = nodes.u;
    const uint32_t nv = (n + 1) & ~1u;
    if (y < 0.1) {
        alignas(64) double a0[Axis::count], b0[Axis::count], re1[Axis::count], im1[Axis::count];
        const float64x2_t vy = vdupq_n_f64(y), vneg_y = vdupq_n_f64(-y);
        const float64x2_t vneg2 = vdupq_n_f64(-2.0), v2inv = vdupq_n_f64(2.0 * inv_sqrt_pi);
        for (uint32_t k = 0; k < nv; k += 2) {
            const float64x2_t vu = vld1q_f64(u + k);
            const float64x2_t va = vld1q_f64(nodes.real + k), vb = vld1q_f64(nodes.imaginary + k);
            const float64x2_t vneg2u = vmulq_f64(vneg2, vu);
            const float64x2_t vr1 = vmulq_f64(vneg_y, vfmaq_f64(v2inv, vneg2u, vb));
            const float64x2_t vi1 = vmulq_f64(vy, vmulq_f64(vneg2u, va));
            vst1q_f64(a0 + k, va);
            vst1q_f64(b0 + k, vb);
            vst1q_f64(re1 + k, vr1);
            vst1q_f64(im1 + k, vi1);
            vst1q_f64(re + k, vaddq_f64(va, vr1));
            vst1q_f64(im + k, vaddq_f64(vb, vi1));
        }
        for (int m = 1; m < small_y_terms; ++m) {
            const float64x2_t vf = vdupq_n_f64(2.0 * y / (m + 1)), vg = vdupq_n_f64(2.0 * y * y / (m + 1));
            for (uint32_t k = 0; k < nv; k += 2) {
                const float64x2_t v = vmulq_f64(vf, vld1q_f64(u + k));
                const float64x2_t vr1 = vld1q_f64(re1 + k), vi1 = vld1q_f64(im1 + k);
                const float64x2_t va = vfmaq_f64(vmulq_f64(vg, vld1q_f64(a0 + k)), v, vi1);
                const float64x2_t vb = vfmsq_f64(vmulq_f64(vg, vld1q_f64(b0 + k)), v, vr1);
                vst1q_f64(a0 + k, vr1);
                vst1q_f64(b0 + k, vi1);
                vst1q_f64(re1 + k, va);
                vst1q_f64(im1 + k, vb);
                vst1q_f64(re + k, vaddq_f64(vld1q_f64(re + k), va));
                vst1q_f64(im + k, vaddq_f64(vld1q_f64(im + k), vb));
            }
        }
    } else {
        const double wlen = HighPrecision ? weideman40_length : weideman_length;
        const double* const wcoef = HighPrecision ? weideman40 : weideman;
        const size_t wcount = HighPrecision ? std::size(weideman40) : std::size(weideman);
        const float64x2_t near = vdupq_n_f64(wlen + y), far = vdupq_n_f64(wlen - y);
        const float64x2_t near2 = vmulq_f64(near, near), one = vdupq_n_f64(1.0);
        const float64x2_t two = vdupq_n_f64(2.0), vinv = vdupq_n_f64(inv_sqrt_pi);
        // Evaluate 4 centres (2 float64x2_t vectors) at a time completely in registers!
        uint32_t k = 0;
        for (; k + 4 <= nv; k += 4) {
            const float64x2_t u0 = vld1q_f64(u + k), u1 = vld1q_f64(u + k + 2);
            const float64x2_t n0 = vdivq_f64(one, vfmaq_f64(near2, u0, u0));
            const float64x2_t n1 = vdivq_f64(one, vfmaq_f64(near2, u1, u1));
            const float64x2_t qr0 = vmulq_f64(near, n0), qi0 = vmulq_f64(u0, n0);
            const float64x2_t qr1 = vmulq_f64(near, n1), qi1 = vmulq_f64(u1, n1);
            const float64x2_t zr0 = vfmsq_f64(vmulq_f64(far, qr0), u0, qi0);
            const float64x2_t zi0 = vfmaq_f64(vmulq_f64(far, qi0), u0, qr0);
            const float64x2_t zr1 = vfmsq_f64(vmulq_f64(far, qr1), u1, qi1);
            const float64x2_t zi1 = vfmaq_f64(vmulq_f64(far, qi1), u1, qr1);
            // Even/odd Horner using z^2 halves dependency chain latency!
            const float64x2_t z2r0 = vfmsq_f64(vmulq_f64(zr0, zr0), zi0, zi0);
            const float64x2_t z2i0 = vmulq_f64(two, vmulq_f64(zr0, zi0));
            const float64x2_t z2r1 = vfmsq_f64(vmulq_f64(zr1, zr1), zi1, zi1);
            const float64x2_t z2i1 = vmulq_f64(two, vmulq_f64(zr1, zi1));
            float64x2_t er0 = vdupq_n_f64(wcoef[0]), ei0 = vdupq_n_f64(0.0);
            float64x2_t or0 = vdupq_n_f64(wcoef[1]), oi0 = vdupq_n_f64(0.0);
            float64x2_t er1 = er0, ei1 = ei0, or1 = or0, oi1 = oi0;
            for (size_t j = 2; j < wcount; j += 2) {
                const float64x2_t ce = vdupq_n_f64(wcoef[j]), co = vdupq_n_f64(wcoef[j + 1]);
                const float64x2_t ter0 = vfmaq_f64(vfmsq_f64(ce, ei0, z2i0), er0, z2r0);
                ei0 = vfmaq_f64(vmulq_f64(ei0, z2r0), er0, z2i0);
                er0 = ter0;
                const float64x2_t tor0 = vfmaq_f64(vfmsq_f64(co, oi0, z2i0), or0, z2r0);
                oi0 = vfmaq_f64(vmulq_f64(oi0, z2r0), or0, z2i0);
                or0 = tor0;
                const float64x2_t ter1 = vfmaq_f64(vfmsq_f64(ce, ei1, z2i1), er1, z2r1);
                ei1 = vfmaq_f64(vmulq_f64(ei1, z2r1), er1, z2i1);
                er1 = ter1;
                const float64x2_t tor1 = vfmaq_f64(vfmsq_f64(co, oi1, z2i1), or1, z2r1);
                oi1 = vfmaq_f64(vmulq_f64(oi1, z2r1), or1, z2i1);
                or1 = tor1;
            }
            const float64x2_t pr0 = vfmaq_f64(vfmsq_f64(or0, ei0, zi0), er0, zr0);
            const float64x2_t pi0 = vfmaq_f64(vfmaq_f64(oi0, ei0, zr0), er0, zi0);
            const float64x2_t pr1 = vfmaq_f64(vfmsq_f64(or1, ei1, zi1), er1, zr1);
            const float64x2_t pi1 = vfmaq_f64(vfmaq_f64(oi1, ei1, zr1), er1, zi1);
            const float64x2_t a0 = vfmaq_f64(vinv, two, vfmsq_f64(vmulq_f64(pr0, qr0), pi0, qi0));
            const float64x2_t b0 = vmulq_f64(two, vfmaq_f64(vmulq_f64(pi0, qr0), pr0, qi0));
            const float64x2_t a1 = vfmaq_f64(vinv, two, vfmsq_f64(vmulq_f64(pr1, qr1), pi1, qi1));
            const float64x2_t b1 = vmulq_f64(two, vfmaq_f64(vmulq_f64(pi1, qr1), pr1, qi1));
            vst1q_f64(re + k, vfmsq_f64(vmulq_f64(a0, qr0), b0, qi0));
            vst1q_f64(im + k, vfmaq_f64(vmulq_f64(b0, qr0), a0, qi0));
            vst1q_f64(re + k + 2, vfmsq_f64(vmulq_f64(a1, qr1), b1, qi1));
            vst1q_f64(im + k + 2, vfmaq_f64(vmulq_f64(b1, qr1), a1, qi1));
        }
        for (; k < nv; k += 2) {
            const float64x2_t u0 = vld1q_f64(u + k);
            const float64x2_t n0 = vdivq_f64(one, vfmaq_f64(near2, u0, u0));
            const float64x2_t qr0 = vmulq_f64(near, n0), qi0 = vmulq_f64(u0, n0);
            const float64x2_t zr0 = vfmsq_f64(vmulq_f64(far, qr0), u0, qi0);
            const float64x2_t zi0 = vfmaq_f64(vmulq_f64(far, qi0), u0, qr0);
            float64x2_t r = vdupq_n_f64(0.0), imv = vdupq_n_f64(0.0);
            for (size_t j = 0; j < wcount; ++j) {
                const float64x2_t t = vfmaq_f64(vfmsq_f64(vdupq_n_f64(wcoef[j]), imv, zi0), r, zr0);
                imv = vfmaq_f64(vmulq_f64(imv, zr0), r, zi0);
                r = t;
            }
            const float64x2_t a0 = vfmaq_f64(vinv, two, vfmsq_f64(vmulq_f64(r, qr0), imv, qi0));
            const float64x2_t b0 = vmulq_f64(two, vfmaq_f64(vmulq_f64(imv, qr0), r, qi0));
            vst1q_f64(re + k, vfmsq_f64(vmulq_f64(a0, qr0), b0, qi0));
            vst1q_f64(im + k, vfmaq_f64(vmulq_f64(b0, qr0), a0, qi0));
        }
    }
}

template <class Entry, class WidthT>
class LineCache {
public:
    static std::shared_ptr<const Entry> get(WidthT sigma, WidthT gamma) {
        static LineCache cache;
        return cache.lookup(sigma, gamma);
    }

private:
    static constexpr size_t capacity = 16;
    struct Slot {
        uint64_t k0 = 0, k1 = 0;
        std::shared_ptr<const Entry> value;
    };
    static uint64_t bits_of(float v) noexcept { return std::bit_cast<uint32_t>(v); }
    static uint64_t bits_of(double v) noexcept { return std::bit_cast<uint64_t>(v); }
    std::shared_ptr<const Entry> lookup(WidthT sigma, WidthT gamma) {
        const uint64_t k0 = bits_of(sigma), k1 = bits_of(gamma);
        {
            std::lock_guard lock(mutex_);
            for (size_t i = 0; i < count_; ++i) {
                if (slots_[i].k0 == k0 && slots_[i].k1 == k1) return slots_[i].value;
            }
        }
        auto created = std::make_shared<const Entry>(sigma, gamma);
        std::lock_guard lock(mutex_);
        for (size_t i = 0; i < count_; ++i) {
            if (slots_[i].k0 == k0 && slots_[i].k1 == k1) return slots_[i].value;
        }
        const size_t idx = count_ < capacity ? count_++ : (cursor_++ % capacity);
        slots_[idx] = {k0, k1, created};
        return created;
    }

    std::mutex mutex_;
    std::array<Slot, capacity> slots_{};
    size_t count_ = 0;
    size_t cursor_ = 0;
};
} // namespace

// ---- VoigtLine (float32 fast/refined) ---------------------------------------

bool VoigtLine::supports(float sigma, float gamma) noexcept {
    const auto width = [](float v) { return v == 0 || (v >= 1e-8f && v <= 1e8f); };
    return width(sigma) && width(gamma);
}

std::shared_ptr<const VoigtLine> VoigtLine::get(float sigma, float gamma) {
    return LineCache<VoigtLine, float>::get(sigma, gamma);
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
    inv_scale_ = 1.0 / scale;
    prescaled_ = (sigma >= 1e-4f && sigma <= 1e4f);
    max_u2_ = static_cast<float>((0.501 * inv_scale_) * (0.501 * inv_scale_));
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

void VoigtLine::build_table(double y, double amplitude, uint32_t n) noexcept {
    const Axis& nodes = axis();
    const double* u = nodes.u;
    alignas(64) double re[max_centres], im[max_centres], re1[max_centres], im1[max_centres];
    eval_centres_neon<false>(y, n, y < 1e-3 ? 4 : 12, re, im);

    constexpr uint32_t terms = 8;
    constexpr double h = 1.0 / per_unit;
    alignas(64) double c[terms][max_centres];
    const uint32_t nv = (n + 1) & ~1u;
    const float64x2_t vy = vdupq_n_f64(y), vamp = vdupq_n_f64(amplitude);
    const float64x2_t vneg2h = vdupq_n_f64(-2.0 * h), v2hinv = vdupq_n_f64(2.0 * h * inv_sqrt_pi);
    for (uint32_t k = 0; k < nv; k += 2) {
        const float64x2_t vu = vld1q_f64(u + k), vr = vld1q_f64(re + k), vi = vld1q_f64(im + k);
        const float64x2_t vr1 = vmulq_f64(vneg2h, vfmsq_f64(vmulq_f64(vu, vr), vy, vi));
        const float64x2_t vi1 = vfmaq_f64(v2hinv, vneg2h, vfmaq_f64(vmulq_f64(vy, vr), vu, vi));
        vst1q_f64(re1 + k, vr1);
        vst1q_f64(im1 + k, vi1);
        vst1q_f64(c[0] + k, vmulq_f64(vamp, vr));
        vst1q_f64(c[1] + k, vmulq_f64(vamp, vr1));
    }
    for (uint32_t m = 1; m + 1 < terms; ++m) {
        const float64x2_t vf = vdupq_n_f64(-2.0 * h / (m + 1)), vg = vdupq_n_f64(-2.0 * h * h / (m + 1));
        for (uint32_t k = 0; k < nv; k += 2) {
            const float64x2_t vu = vld1q_f64(u + k), vr = vld1q_f64(re + k), vi = vld1q_f64(im + k);
            const float64x2_t vr1 = vld1q_f64(re1 + k), vi1 = vld1q_f64(im1 + k);
            const float64x2_t va = vfmaq_f64(vmulq_f64(vg, vr), vf, vfmsq_f64(vmulq_f64(vu, vr1), vy, vi1));
            const float64x2_t vb = vfmaq_f64(vmulq_f64(vg, vi), vf, vfmaq_f64(vmulq_f64(vy, vr1), vu, vi1));
            vst1q_f64(re + k, vr1);
            vst1q_f64(im + k, vi1);
            vst1q_f64(re1 + k, va);
            vst1q_f64(im1 + k, vb);
            vst1q_f64(c[m + 1] + k, vmulq_f64(vamp, va));
        }
    }
    for (uint32_t k = 0; k < n; ++k) {
        float64x2_t acc[8];
        const float64x2_t c0 = vdupq_n_f64(c[0][k]);
        for (uint32_t j = 0; j < 8; ++j) acc[j] = vmulq_f64(c0, vld1q_f64(refine.map[0] + 2 * j));
        for (uint32_t m = 1; m < terms; ++m) {
            const float64x2_t cm = vdupq_n_f64(c[m][k]);
            for (uint32_t j = 0; j < 8; ++j) acc[j] = vfmaq_f64(acc[j], cm, vld1q_f64(refine.map[m] + 2 * j));
        }
        const double scale_d = 1.0 / inv_scale_;
        for (uint32_t p = 0; p < split; ++p) {
            const uint32_t idx = split * k + p;
            vst1q_f32(table_[idx], vcvt_high_f32_f64(vcvt_f32_f64(acc[2 * p]), acc[2 * p + 1]));
            if (prescaled_) {
                const double c0 = vgetq_lane_f64(acc[2 * p], 0), c1 = vgetq_lane_f64(acc[2 * p], 1);
                const double c2 = vgetq_lane_f64(acc[2 * p + 1], 0), c3 = vgetq_lane_f64(acc[2 * p + 1], 1);
                const double x_exact = (static_cast<double>(idx) + 0.5) * inv_scale_;
                const float x_mid = static_cast<float>(x_exact);
                const double dt = (static_cast<double>(x_mid) - x_exact) * scale_d;
                const double p0 = c0 + dt * (c1 + dt * (c2 + dt * c3));
                const double p1 = c1 + dt * (2.0 * c2 + 3.0 * dt * c3);
                const double p2 = c2 + 3.0 * dt * c3;
                const double s2 = scale_d * scale_d, s3 = s2 * scale_d;
                const double d1 = p1 * scale_d, d2 = p2 * s2, d3 = c3 * s3;
                if ((scale_d < 1.0 && std::fabs(p0) * s3 < 1e-32) ||
                    (scale_d > 1.0 && !(std::fabs(d1) < 1e35 && std::fabs(d2) < 1e35 && std::fabs(d3) < 1e35))) {
                    prescaled_ = false;
                } else {
                    fast_table_[idx][0] = static_cast<float>(p0);
                    fast_table_[idx][1] = static_cast<float>(d1);
                    fast_table_[idx][2] = static_cast<float>(d2);
                    fast_table_[idx][3] = static_cast<float>(d3);
                    x_mid_[idx] = x_mid;
                }
            }
        }
    }
}

void VoigtLine::build_wings(double y, double amplitude) noexcept {
    constexpr int count = 8;
    static constexpr double at[count] = { // Chebyshev points of [0, 1]
            0.0096073597983847847, 0.084265193848727382, 0.22221488349019886, 0.40245483899193585,
            0.5975451610080641, 0.77778511650980098, 0.91573480615127267, 0.99039264020161522
    };
    const double m = std::max(wings_from * wings_from, y * y);
    double value[count];
    for (int i = 0; i < count; ++i) {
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
        const float32x4_t t2 = vmulq_f32(t, t);
        return vfmaq_f32(vfmaq_f32(c0, t, c1), t2, vfmaq_f32(c2, t, c3));
    };
    const float32x4_t wing_scale = vdupq_n_f32(wing_scale_), wing_shift = vdupq_n_f32(wing_shift_), one = vdupq_n_f32(1);
    const auto wing = [&](float32x4_t a) {
        const float32x4_t v = vmulq_f32(a, wing_scale);
        const float32x4_t s = vdivq_f32(one, vfmaq_f32(wing_shift, v, v));
        const float32x4_t s2 = vmulq_f32(s, s), s4 = vmulq_f32(s2, s2);
        const float32x4_t p01 = vfmaq_f32(vdupq_n_f32(wings_[0]), s, vdupq_n_f32(wings_[1]));
        const float32x4_t p23 = vfmaq_f32(vdupq_n_f32(wings_[2]), s, vdupq_n_f32(wings_[3]));
        const float32x4_t p45 = vfmaq_f32(vdupq_n_f32(wings_[4]), s, vdupq_n_f32(wings_[5]));
        const float32x4_t p67 = vfmaq_f32(vdupq_n_f32(wings_[6]), s, vdupq_n_f32(wings_[7]));
        return vmulq_f32(s, vfmaq_f32(vfmaq_f32(p01, s2, p23), s4, vfmaq_f32(p45, s2, p67)));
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

template <bool Stream>
bool VoigtLine::evaluate_impl(const float* x, uint64_t count, float* out) const noexcept {
    const float32x4_t scale = vdupq_n_f32(scale_), low = vdupq_n_f32(scale_low_);
    const float32x4_t half_vec = vdupq_n_f32(0.5f), one_vec = vdupq_n_f32(1.0f);
    const auto eval_same_k_fast = [&](const float* in, float* to, uint32_t begin, uint32_t end, uint32_t k,
                                      float32x4_t& far0, float32x4_t& far1, float32x4_t& far2,
                                      float32x4_t& far3) __attribute__((always_inline)) {
        const float32x4_t row = vld1q_f32(fast_table_[k]);
        const float32x4_t x_mid = vdupq_n_f32(x_mid_[k]);
        const float32x4_t d0 = vdupq_laneq_f32(row, 0), d2 = vdupq_laneq_f32(row, 2);
        for (uint32_t i = begin; i < end; i += 16) {
            const float32x4_t u0 = vsubq_f32(vabsq_f32(vld1q_f32(in + i)), x_mid);
            const float32x4_t u1 = vsubq_f32(vabsq_f32(vld1q_f32(in + i + 4)), x_mid);
            const float32x4_t u2 = vsubq_f32(vabsq_f32(vld1q_f32(in + i + 8)), x_mid);
            const float32x4_t u3 = vsubq_f32(vabsq_f32(vld1q_f32(in + i + 12)), x_mid);
            const float32x4_t u0_2 = vmulq_f32(u0, u0), u1_2 = vmulq_f32(u1, u1);
            const float32x4_t u2_2 = vmulq_f32(u2, u2), u3_2 = vmulq_f32(u3, u3);
            far0 = vmaxq_f32(far0, u0_2);
            far1 = vmaxq_f32(far1, u1_2);
            far2 = vmaxq_f32(far2, u2_2);
            far3 = vmaxq_f32(far3, u3_2);
            const float32x4_t s0 = vfmaq_f32(vfmaq_laneq_f32(d0, u0, row, 1), u0_2, vfmaq_laneq_f32(d2, u0, row, 3));
            const float32x4_t s1 = vfmaq_f32(vfmaq_laneq_f32(d0, u1, row, 1), u1_2, vfmaq_laneq_f32(d2, u1, row, 3));
            const float32x4_t s2 = vfmaq_f32(vfmaq_laneq_f32(d0, u2, row, 1), u2_2, vfmaq_laneq_f32(d2, u2, row, 3));
            const float32x4_t s3 = vfmaq_f32(vfmaq_laneq_f32(d0, u3, row, 1), u3_2, vfmaq_laneq_f32(d2, u3, row, 3));
            store_f32_pair<Stream>(to + i, s0, s1);
            store_f32_pair<Stream>(to + i + 8, s2, s3);
        }
    };
    const auto eval_same_k = [&](const float* in, float* to, uint32_t begin, uint32_t end, uint32_t k,
                                 float32x4_t& far0, float32x4_t& far1, float32x4_t& far2,
                                 float32x4_t& far3) __attribute__((always_inline)) {
        const float32x4_t row = vld1q_f32(table_[k]), centre = vdupq_n_f32(-(static_cast<float>(k) + 0.5f));
        const float32x4_t c0 = vdupq_laneq_f32(row, 0), c2 = vdupq_laneq_f32(row, 2);
        for (uint32_t i = begin; i < end; i += 16) {
            const float32x4_t a0 = vabsq_f32(vld1q_f32(in + i));
            const float32x4_t a1 = vabsq_f32(vld1q_f32(in + i + 4));
            const float32x4_t a2 = vabsq_f32(vld1q_f32(in + i + 8));
            const float32x4_t a3 = vabsq_f32(vld1q_f32(in + i + 12));
            const float32x4_t t0 = vfmaq_f32(vfmaq_f32(centre, a0, scale), a0, low);
            const float32x4_t t1 = vfmaq_f32(vfmaq_f32(centre, a1, scale), a1, low);
            const float32x4_t t2 = vfmaq_f32(vfmaq_f32(centre, a2, scale), a2, low);
            const float32x4_t t3 = vfmaq_f32(vfmaq_f32(centre, a3, scale), a3, low);
            const float32x4_t t0_2 = vmulq_f32(t0, t0), t1_2 = vmulq_f32(t1, t1);
            const float32x4_t t2_2 = vmulq_f32(t2, t2), t3_2 = vmulq_f32(t3, t3);
            far0 = vmaxq_f32(far0, t0_2);
            far1 = vmaxq_f32(far1, t1_2);
            far2 = vmaxq_f32(far2, t2_2);
            far3 = vmaxq_f32(far3, t3_2);
            const float32x4_t s0 = vfmaq_f32(vfmaq_laneq_f32(c0, t0, row, 1), t0_2, vfmaq_laneq_f32(c2, t0, row, 3));
            const float32x4_t s1 = vfmaq_f32(vfmaq_laneq_f32(c0, t1, row, 1), t1_2, vfmaq_laneq_f32(c2, t1, row, 3));
            const float32x4_t s2 = vfmaq_f32(vfmaq_laneq_f32(c0, t2, row, 1), t2_2, vfmaq_laneq_f32(c2, t2, row, 3));
            const float32x4_t s3 = vfmaq_f32(vfmaq_laneq_f32(c0, t3, row, 1), t3_2, vfmaq_laneq_f32(c2, t3, row, 3));
            store_f32_pair<Stream>(to + i, s0, s1);
            store_f32_pair<Stream>(to + i + 8, s2, s3);
        }
    };

    const uint64_t full = count & ~uint64_t{block_size - 1};
    for (uint64_t first = 0; first < full;) {
        const float* in = x + first;
        float* to = out + first;
        bool done = false;
        uint64_t step = block_size;
        const float start = std::fabs(in[0]) * scale_, stop = std::fabs(in[block_size - 1]) * scale_;
        if (start < intervals_ && stop < intervals_) {
            const uint32_t ks = static_cast<uint32_t>(start), ke = static_cast<uint32_t>(stop);
            if (ks == ke) {
                // Coalesce up to 8 consecutive 64-element blocks sharing interval ks to amortize
                // table loads and vmaxvq_f32 verification across smooth/monotonic grids.
                uint32_t span = block_size;
                constexpr uint32_t max_span = block_size * 8;
                while (span < max_span && first + span + block_size <= full) {
                    const float next_stop = std::fabs(in[span + block_size - 1]) * scale_;
                    if (!(next_stop < intervals_) || static_cast<uint32_t>(next_stop) != ks) break;
                    span += block_size;
                }
                float32x4_t far0 = vdupq_n_f32(0), far1 = vdupq_n_f32(0), far2 = vdupq_n_f32(0), far3 = vdupq_n_f32(0);
                if (prescaled_) {
                    eval_same_k_fast(in, to, 0, span, ks, far0, far1, far2, far3);
                    done = vmaxvq_f32(vmaxq_f32(vmaxq_f32(far0, far1), vmaxq_f32(far2, far3))) <= max_u2_;
                } else {
                    eval_same_k(in, to, 0, span, ks, far0, far1, far2, far3);
                    done = vmaxvq_f32(vmaxq_f32(vmaxq_f32(far0, far1), vmaxq_f32(far2, far3))) <= 0.251001f;
                }
                if (done) step = span;
            } else if (ks + 1 == ke || ke + 1 == ks) {
                const uint32_t k0 = ks < ke ? ks : ke;
                const float thr = static_cast<float>(k0 + 1);
                uint32_t m16 = 0;
                if (ks < ke) {
                    if (std::fabs(in[32]) * scale_ < thr) m16 += 32;
                    if (std::fabs(in[m16 + 16]) * scale_ < thr) m16 += 16;
                } else {
                    if (std::fabs(in[32]) * scale_ >= thr) m16 += 32;
                    if (std::fabs(in[m16 + 16]) * scale_ >= thr) m16 += 16;
                }
                float32x4_t far0 = vdupq_n_f32(0), far1 = vdupq_n_f32(0), far2 = vdupq_n_f32(0), far3 = vdupq_n_f32(0);
                if (prescaled_) {
                    if (m16 > 0) eval_same_k_fast(in, to, 0, m16, ks, far0, far1, far2, far3);
                    if (m16 + 16 < block_size) eval_same_k_fast(in, to, m16 + 16, block_size, ke, far0, far1, far2, far3);
                } else {
                    if (m16 > 0) eval_same_k(in, to, 0, m16, ks, far0, far1, far2, far3);
                    if (m16 + 16 < block_size) eval_same_k(in, to, m16 + 16, block_size, ke, far0, far1, far2, far3);
                }
                const float far_limit = prescaled_ ? max_u2_ : 0.251001f;
                const bool sides_ok = vmaxvq_f32(vmaxq_f32(vmaxq_f32(far0, far1), vmaxq_f32(far2, far3))) <= far_limit;
                if (sides_ok) {
                    const float32x4_t r0 = vld1q_f32(table_[k0]), r1 = vld1q_f32(table_[k0 + 1]);
                    const float32x4_t a0 = vdupq_laneq_f32(r0, 0), a1 = vdupq_laneq_f32(r0, 1);
                    const float32x4_t a2 = vdupq_laneq_f32(r0, 2), a3 = vdupq_laneq_f32(r0, 3);
                    const float32x4_t b0 = vdupq_laneq_f32(r1, 0), b1 = vdupq_laneq_f32(r1, 1);
                    const float32x4_t b2 = vdupq_laneq_f32(r1, 2), b3 = vdupq_laneq_f32(r1, 3);
                    const float32x4_t centre0 = vdupq_n_f32(-(static_cast<float>(k0) + 0.5f));
                    float32x4_t ft0 = vdupq_n_f32(0), ft1 = vdupq_n_f32(0);
                    for (uint32_t i = m16; i < m16 + 16; i += 8) {
                        const float32x4_t x0 = vabsq_f32(vld1q_f32(in + i));
                        const float32x4_t x1 = vabsq_f32(vld1q_f32(in + i + 4));
                        const float32x4_t u0 = vfmaq_f32(vfmaq_f32(centre0, x0, scale), x0, low);
                        const float32x4_t u1 = vfmaq_f32(vfmaq_f32(centre0, x1, scale), x1, low);
                        const uint32x4_t in0 = vcleq_f32(u0, half_vec), in1 = vcleq_f32(u1, half_vec);
                        const float32x4_t t0 = vbslq_f32(in0, u0, vsubq_f32(u0, one_vec));
                        const float32x4_t t1 = vbslq_f32(in1, u1, vsubq_f32(u1, one_vec));
                        const float32x4_t t0_2 = vmulq_f32(t0, t0), t1_2 = vmulq_f32(t1, t1);
                        ft0 = vmaxq_f32(ft0, t0_2);
                        ft1 = vmaxq_f32(ft1, t1_2);
                        const float32x4_t s0 = vfmaq_f32(vfmaq_f32(vbslq_f32(in0, a0, b0), t0, vbslq_f32(in0, a1, b1)),
                                                         t0_2, vfmaq_f32(vbslq_f32(in0, a2, b2), t0, vbslq_f32(in0, a3, b3)));
                        const float32x4_t s1 = vfmaq_f32(vfmaq_f32(vbslq_f32(in1, a0, b0), t1, vbslq_f32(in1, a1, b1)),
                                                         t1_2, vfmaq_f32(vbslq_f32(in1, a2, b2), t1, vbslq_f32(in1, a3, b3)));
                        store_f32_pair<Stream>(to + i, s0, s1);
                    }
                    done = vmaxvq_f32(vmaxq_f32(ft0, ft1)) <= 0.251001f;
                }
            }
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
        first += step;
    }
    if (full < count) {
        const uint64_t n = count - full;
        float padded[block_size], results[block_size];
        std::copy_n(x + full, n, padded);
        std::fill(padded + n, padded + block_size, padded[0]);
        float32x4_t small[2], large[2];
        small[0] = small[1] = large[0] = large[1] = vabsq_f32(vld1q_f32(padded));
        for (uint32_t i = 0; i < block_size; i += 8)
            for (uint32_t j = 0; j < 2; ++j) {
                const float32x4_t a = vabsq_f32(vld1q_f32(padded + i + 4 * j));
                small[j] = vminq_f32(small[j], a);
                large[j] = vmaxq_f32(large[j], a);
            }
        const float highest = vmaxvq_f32(vmaxq_f32(large[0], large[1]));
        if (!(highest <= position_limit)) return false;
        block(padded, results, vminvq_f32(vminq_f32(small[0], small[1])), highest);
        std::copy_n(results, n, out + full);
    }
    return true;
}

bool VoigtLine::evaluate(const float* x, uint64_t count, float* out, bool stream) const noexcept {
    if (stream && (reinterpret_cast<uintptr_t>(out) & 15u) == 0)
        return evaluate_impl<true>(x, count, out);
    return evaluate_impl<false>(x, count, out);
}

// ---- VoigtLineExact (bit-exact float32 verified from double precision + fast float64) ------

bool VoigtLineExact::supports(double sigma, double gamma) noexcept {
    const auto positive = [](double v) { return v >= 1e-7 && v <= 1e7; };
    if (sigma == 0.0) return positive(gamma);
    if (gamma == 0.0) return positive(sigma);
    return positive(sigma) && positive(gamma);
}

std::shared_ptr<const VoigtLineExact> VoigtLineExact::get(double sigma, double gamma) {
    return LineCache<VoigtLineExact, double>::get(sigma, gamma);
}

VoigtLineExact::VoigtLineExact(double sigma, double gamma) noexcept : sigma_(sigma), gamma_(gamma) {
    if (sigma == 0.0) {
        kind_ = Kind::lorentzian;
        wing_scale2_ = 1.0 / (gamma_ * gamma_);
        wing_shift_ = 1.0;
        wings_[0] = 1.0 / (std::numbers::pi * gamma_);
        eps_ = 1e-12;
        return;
    }
    const double inverse = std::numbers::sqrt2 / 2.0 / sigma_, amplitude = inv_sqrt_two_pi / sigma_;
    const double y = gamma_ * inverse;
    scale_ = split * per_unit * inverse;
    double reach = 0.0;
    if (gamma == 0.0) {
        kind_ = Kind::gaussian;
        reach = std::min(10.5, std::sqrt(std::max(0.0, 84.0 + std::log(amplitude))));
        eps_ = 1e-11;
    } else {
        kind_ = Kind::table;
        reach = std::sqrt(std::max(exact_wings_from * exact_wings_from - y * y, 0.0));
        build_wings(y, amplitude);
        // Weideman N=40 (y >= 0.1), small-y Taylor (y < 0.1), and 12-term wings all have
        // <= 1e-13 relative error vs SciPy wofz; 5e-12 leaves a >25x safety margin.
        eps_ = 5e-12;
    }
    const uint32_t centres = std::min(static_cast<uint32_t>(std::ceil(per_unit * reach)), max_centres);
    intervals_ = static_cast<double>(split * centres);
    if (centres) build_table(y, amplitude, centres);
}

void VoigtLineExact::build_table(double y, double amplitude, uint32_t n) noexcept {
    const Axis& nodes = axis();
    const double* u = nodes.u;
    alignas(64) double re[max_centres], im[max_centres], re1[max_centres], im1[max_centres];
    eval_centres_neon<true>(y, n, y < 1e-3 ? 10 : 28, re, im);

    constexpr uint32_t terms = 10;
    constexpr double h = 1.0 / per_unit;
    alignas(64) double c[terms][max_centres];
    const uint32_t nv = (n + 1) & ~1u;
    const float64x2_t vy = vdupq_n_f64(y), vamp = vdupq_n_f64(amplitude);
    const float64x2_t vneg2h = vdupq_n_f64(-2.0 * h), v2hinv = vdupq_n_f64(2.0 * h * inv_sqrt_pi);
    for (uint32_t k = 0; k < nv; k += 2) {
        const float64x2_t vu = vld1q_f64(u + k), vr = vld1q_f64(re + k), vi = vld1q_f64(im + k);
        const float64x2_t vr1 = vmulq_f64(vneg2h, vfmsq_f64(vmulq_f64(vu, vr), vy, vi));
        const float64x2_t vi1 = vfmaq_f64(v2hinv, vneg2h, vfmaq_f64(vmulq_f64(vy, vr), vu, vi));
        vst1q_f64(re1 + k, vr1);
        vst1q_f64(im1 + k, vi1);
        vst1q_f64(c[0] + k, vmulq_f64(vamp, vr));
        vst1q_f64(c[1] + k, vmulq_f64(vamp, vr1));
    }
    for (uint32_t m = 1; m + 1 < terms; ++m) {
        const float64x2_t vf = vdupq_n_f64(-2.0 * h / (m + 1)), vg = vdupq_n_f64(-2.0 * h * h / (m + 1));
        for (uint32_t k = 0; k < nv; k += 2) {
            const float64x2_t vu = vld1q_f64(u + k), vr = vld1q_f64(re + k), vi = vld1q_f64(im + k);
            const float64x2_t vr1 = vld1q_f64(re1 + k), vi1 = vld1q_f64(im1 + k);
            const float64x2_t va = vfmaq_f64(vmulq_f64(vg, vr), vf, vfmsq_f64(vmulq_f64(vu, vr1), vy, vi1));
            const float64x2_t vb = vfmaq_f64(vmulq_f64(vg, vi), vf, vfmaq_f64(vmulq_f64(vy, vr1), vu, vi1));
            vst1q_f64(re + k, vr1);
            vst1q_f64(im + k, vi1);
            vst1q_f64(re1 + k, va);
            vst1q_f64(im1 + k, vb);
            vst1q_f64(c[m + 1] + k, vmulq_f64(vamp, va));
        }
    }
    for (uint32_t k = 0; k < n; ++k) {
        float64x2_t acc[8];
        const float64x2_t c0 = vdupq_n_f64(c[0][k]);
        for (uint32_t j = 0; j < 8; ++j) acc[j] = vmulq_f64(c0, vld1q_f64(refine_exact.map[0] + 2 * j));
        for (uint32_t m = 1; m < terms; ++m) {
            const float64x2_t cm = vdupq_n_f64(c[m][k]);
            for (uint32_t j = 0; j < 8; ++j) acc[j] = vfmaq_f64(acc[j], cm, vld1q_f64(refine_exact.map[m] + 2 * j));
        }
        for (uint32_t j = 0; j < 4; ++j) {
            vst1q_f64(table_[split * k + 0] + 2 * j, acc[j]);
            vst1q_f64(table_[split * k + 1] + 2 * j, acc[4 + j]);
        }
    }
}

void VoigtLineExact::build_wings(double y, double amplitude) noexcept {
    constexpr int count = wing_terms;
    // Chebyshev points of [0, 1] for count = 12: 0.5 * (1 - cos((2*i + 1) * pi / 24))
    static constexpr double at[count] = {
        0.0042775692623750615, 0.03806023374435663, 0.10332332985438246, 0.19561928532885212,
        0.30865828381745514, 0.43473690392356137, 0.5652630960764386, 0.6913417161825449,
        0.8043807146711479, 0.8966766701456176, 0.9619397662556434, 0.9957224307376249
    };
    const double m = std::max(exact_wings_from * exact_wings_from, y * y);
    double value[count];
    for (int i = 0; i < count; ++i) {
        const double r = at[i] / m, u = std::sqrt(std::max(m / at[i] - y * y, 0.0));
        const double qr = 0.5 * (u * u - y * y) * r * r, qi = -u * y * r * r;
        double tr = 1, ti = 0, sr = 1, si = 0;
        for (int k = 1; k <= 24; ++k) {
            const double a = (tr * qr - ti * qi) * (2 * k - 1);
            ti = (tr * qi + ti * qr) * (2 * k - 1);
            tr = a;
            sr += tr;
            si += ti;
        }
        value[i] = sr - u / y * si;
    }
    for (int j = 1; j < count; ++j)
        for (int i = count - 1; i >= j; --i) value[i] = (value[i] - value[i - 1]) / (at[i] - at[i - j]);
    double power[count] = {value[count - 1]};
    for (int i = count - 2; i >= 0; --i) {
        for (int j = count - 1; j > 0; --j) power[j] = power[j - 1] - at[i] * power[j];
        power[0] = value[i] - at[i] * power[0];
    }
    const double peak = amplitude * inv_sqrt_pi * y / m;
    for (int j = 0; j < count; ++j) wings_[j] = peak * power[j];
    const double inv_s = std::numbers::sqrt2 / 2.0 / sigma_;
    wing_scale2_ = (inv_s * inv_s) / m;
    wing_shift_ = (y * y) / m;
}

void VoigtLineExact::fallback_block(const float* x, uint32_t n, float* out, sm_special_ternary kernel) const noexcept {
    const float64x2_t one_minus = vdupq_n_f64(1.0 - eps_), one_plus = vdupq_n_f64(1.0 + eps_);
    const float64x2_t min_val = vdupq_n_f64(1e-36), max_val = vdupq_n_f64(1e36);
    const float64x2_t ws2 = vdupq_n_f64(wing_scale2_), wsh = vdupq_n_f64(wing_shift_), one = vdupq_n_f64(1.0);
    const float64x2_t vscale = vdupq_n_f64(scale_), vhalf = vdupq_n_f64(0.5);

    const auto eval_poly7 = [](float64x2_t t, const double* c) __attribute__((always_inline)) {
        const float64x2_t t2 = vmulq_f64(t, t), t4 = vmulq_f64(t2, t2);
        const float64x2_t p01 = vfmaq_f64(vdupq_n_f64(c[0]), t, vdupq_n_f64(c[1]));
        const float64x2_t p23 = vfmaq_f64(vdupq_n_f64(c[2]), t, vdupq_n_f64(c[3]));
        const float64x2_t p45 = vfmaq_f64(vdupq_n_f64(c[4]), t, vdupq_n_f64(c[5]));
        const float64x2_t p67 = vfmaq_f64(vdupq_n_f64(c[6]), t, vdupq_n_f64(c[7]));
        return vfmaq_f64(vfmaq_f64(p01, t2, p23), t4, vfmaq_f64(p45, t2, p67));
    };
    const auto eval_wing = [&](float64x2_t a) __attribute__((always_inline)) {
        const float64x2_t s = vdivq_f64(one, vfmaq_f64(wsh, vmulq_f64(a, a), ws2));
        if (kind_ == Kind::lorentzian) return vmulq_f64(s, vdupq_n_f64(wings_[0]));
        const float64x2_t s2 = vmulq_f64(s, s), s4 = vmulq_f64(s2, s2), s8 = vmulq_f64(s4, s4);
        const float64x2_t p01 = vfmaq_f64(vdupq_n_f64(wings_[0]), s, vdupq_n_f64(wings_[1]));
        const float64x2_t p23 = vfmaq_f64(vdupq_n_f64(wings_[2]), s, vdupq_n_f64(wings_[3]));
        const float64x2_t p45 = vfmaq_f64(vdupq_n_f64(wings_[4]), s, vdupq_n_f64(wings_[5]));
        const float64x2_t p67 = vfmaq_f64(vdupq_n_f64(wings_[6]), s, vdupq_n_f64(wings_[7]));
        const float64x2_t p89 = vfmaq_f64(vdupq_n_f64(wings_[8]), s, vdupq_n_f64(wings_[9]));
        const float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(wings_[10]), s, vdupq_n_f64(wings_[11]));
        const float64x2_t lo = vfmaq_f64(vfmaq_f64(p01, s2, p23), s4, vfmaq_f64(p45, s2, p67));
        const float64x2_t hi = vfmaq_f64(p89, s2, p1011);
        return vmulq_f64(s, vfmaq_f64(lo, s8, hi));
    };
    const auto commit2 = [&](float64x2_t v, const float* src, float* dst) __attribute__((always_inline)) {
        const float32x2_t flo = vcvt_f32_f64(vmulq_f64(v, one_minus));
        const float32x2_t fhi = vcvt_f32_f64(vmulq_f64(v, one_plus));
        const uint64x2_t ok = vandq_u64(vcgeq_f64(v, min_val), vcleq_f64(v, max_val));
        const uint32x2_t ok32 = vmovn_u64(ok);
        const uint32x2_t same = vceq_u32(vreinterpret_u32_f32(flo), vreinterpret_u32_f32(fhi));
        const uint64_t bad = vget_lane_u64(vreinterpret_u64_u32(vmvn_u32(vand_u32(ok32, same))), 0);
        vst1_f32(dst, flo);
        if (bad) [[unlikely]] {
            if (static_cast<uint32_t>(bad)) dst[0] = static_cast<float>(kernel(src[0], sigma_, gamma_, 0));
            if (bad >> 32) dst[1] = static_cast<float>(kernel(src[1], sigma_, gamma_, 0));
        }
    };

    uint32_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2_t a = vabsq_f64(vcvt_f64_f32(vld1_f32(x + i)));
        if (kind_ == Kind::lorentzian) {
            commit2(eval_wing(a), x + i, out + i);
            continue;
        }
        const float64x2_t pos = vmulq_f64(a, vscale);
        const double p0 = vgetq_lane_f64(pos, 0), p1 = vgetq_lane_f64(pos, 1);
        if (p0 < intervals_ && p1 < intervals_) {
            const uint32_t k0 = static_cast<uint32_t>(p0), k1 = static_cast<uint32_t>(p1);
            if (k0 == k1) {
                const float64x2_t t = vsubq_f64(pos, vdupq_n_f64(static_cast<double>(k0) + 0.5));
                commit2(eval_poly7(t, table_[k0]), x + i, out + i);
            } else {
                const double t0 = p0 - (static_cast<double>(k0) + 0.5);
                const double t1 = p1 - (static_cast<double>(k1) + 0.5);
                const double* c0 = table_[k0];
                const double* c1 = table_[k1];
                const float64x2_t t = vcombine_f64(vdup_n_f64(t0), vdup_n_f64(t1));
                const float64x2_t t2 = vmulq_f64(t, t), t4 = vmulq_f64(t2, t2);
                const auto pair = [](double u, double v) { return vcombine_f64(vdup_n_f64(u), vdup_n_f64(v)); };
                const float64x2_t v01 = vfmaq_f64(pair(c0[0], c1[0]), t, pair(c0[1], c1[1]));
                const float64x2_t v23 = vfmaq_f64(pair(c0[2], c1[2]), t, pair(c0[3], c1[3]));
                const float64x2_t v45 = vfmaq_f64(pair(c0[4], c1[4]), t, pair(c0[5], c1[5]));
                const float64x2_t v67 = vfmaq_f64(pair(c0[6], c1[6]), t, pair(c0[7], c1[7]));
                commit2(vfmaq_f64(vfmaq_f64(v01, t2, v23), t4, vfmaq_f64(v45, t2, v67)), x + i, out + i);
            }
        } else if (kind_ == Kind::table && p0 >= intervals_ && p1 >= intervals_ &&
                   vgetq_lane_f64(a, 0) <= position_limit && vgetq_lane_f64(a, 1) <= position_limit) {
            commit2(eval_wing(a), x + i, out + i);
        } else {
            out[i] = static_cast<float>(kernel(x[i], sigma_, gamma_, 0));
            out[i + 1] = static_cast<float>(kernel(x[i + 1], sigma_, gamma_, 0));
        }
    }
    for (; i < n; ++i) out[i] = static_cast<float>(kernel(x[i], sigma_, gamma_, 0));
    (void)vhalf;
}

template <bool Stream>
void VoigtLineExact::evaluate_impl(const float* x, uint64_t count, float* out,
                                   sm_special_ternary kernel) const noexcept {
    if (kind_ == Kind::lorentzian) {
        const float64x2_t one_minus = vdupq_n_f64(1.0 - eps_), one_plus = vdupq_n_f64(1.0 + eps_);
        const float64x2_t min_val = vdupq_n_f64(1e-36), max_val = vdupq_n_f64(1e36);
        const float64x2_t ws2 = vdupq_n_f64(wing_scale2_), one = vdupq_n_f64(1.0), peak = vdupq_n_f64(wings_[0]);
        uint64_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const float32x4_t vx = vld1q_f32(x + i);
            const float64x2_t a0 = vcvt_f64_f32(vget_low_f32(vx)), a1 = vcvt_high_f64_f32(vx);
            const float64x2_t v0 = vdivq_f64(peak, vfmaq_f64(one, vmulq_f64(a0, a0), ws2));
            const float64x2_t v1 = vdivq_f64(peak, vfmaq_f64(one, vmulq_f64(a1, a1), ws2));
            const float32x4_t flo = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v0, one_minus)), vmulq_f64(v1, one_minus));
            const float32x4_t fhi = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v0, one_plus)), vmulq_f64(v1, one_plus));
            const uint64x2_t ok0 = vandq_u64(vcgeq_f64(v0, min_val), vcleq_f64(v0, max_val));
            const uint64x2_t ok1 = vandq_u64(vcgeq_f64(v1, min_val), vcleq_f64(v1, max_val));
            const uint32x4_t ok = vuzp1q_u32(vreinterpretq_u32_u64(ok0), vreinterpretq_u32_u64(ok1));
            const uint32x4_t bad = vmvnq_u32(vandq_u32(ok, vceqq_u32(vreinterpretq_u32_f32(flo), vreinterpretq_u32_f32(fhi))));
            vst1q_f32(out + i, flo);
            if (vmaxvq_u32(bad)) [[unlikely]] {
                uint32_t lanes[4];
                vst1q_u32(lanes, bad);
                for (int l = 0; l < 4; ++l)
                    if (lanes[l]) out[i + l] = static_cast<float>(kernel(x[i + l], sigma_, gamma_, 0));
            }
        }
        for (; i < count; ++i) out[i] = static_cast<float>(kernel(x[i], sigma_, gamma_, 0));
        return;
    }

    const float64x2_t vscale = vdupq_n_f64(scale_);
    const float64x2_t one_minus = vdupq_n_f64(1.0 - eps_), one_plus = vdupq_n_f64(1.0 + eps_);

    const auto eval_same_k = [&](const float* in, float* to, uint32_t begin, uint32_t end, uint32_t k,
                                 float64x2_t& far0, float64x2_t& far1,
                                 uint32x4_t& any_bad) __attribute__((always_inline)) {
        const double* c = table_[k];
        const float64x2_t c0 = vdupq_n_f64(c[0]), c1 = vdupq_n_f64(c[1]);
        const float64x2_t c2 = vdupq_n_f64(c[2]), c3 = vdupq_n_f64(c[3]);
        const float64x2_t c4 = vdupq_n_f64(c[4]), c5 = vdupq_n_f64(c[5]);
        const float64x2_t c6 = vdupq_n_f64(c[6]), c7 = vdupq_n_f64(c[7]);
        const float64x2_t centre = vdupq_n_f64(-(static_cast<double>(k) + 0.5));
        const auto eval4 = [&](const float* p) __attribute__((always_inline)) -> float32x4_t {
            const float32x4_t raw = vabsq_f32(vld1q_f32(p));
            const float64x2_t a0 = vcvt_f64_f32(vget_low_f32(raw)), a1 = vcvt_high_f64_f32(raw);
            const float64x2_t t0 = vfmaq_f64(centre, a0, vscale);
            const float64x2_t t1 = vfmaq_f64(centre, a1, vscale);
            const float64x2_t t0_2 = vmulq_f64(t0, t0), t0_4 = vmulq_f64(t0_2, t0_2);
            const float64x2_t t1_2 = vmulq_f64(t1, t1), t1_4 = vmulq_f64(t1_2, t1_2);
            far0 = vmaxq_f64(far0, t0_2);
            far1 = vmaxq_f64(far1, t1_2);
            const float64x2_t v0 = vfmaq_f64(
                vfmaq_f64(vfmaq_f64(c0, t0, c1), t0_2, vfmaq_f64(c2, t0, c3)), t0_4,
                vfmaq_f64(vfmaq_f64(c4, t0, c5), t0_2, vfmaq_f64(c6, t0, c7)));
            const float64x2_t v1 = vfmaq_f64(
                vfmaq_f64(vfmaq_f64(c0, t1, c1), t1_2, vfmaq_f64(c2, t1, c3)), t1_4,
                vfmaq_f64(vfmaq_f64(c4, t1, c5), t1_2, vfmaq_f64(c6, t1, c7)));
            const float32x4_t flo = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v0, one_minus)), vmulq_f64(v1, one_minus));
            const float32x4_t fhi = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(v0, one_plus)), vmulq_f64(v1, one_plus));
            any_bad = vorrq_u32(any_bad, veorq_u32(vreinterpretq_u32_f32(flo), vreinterpretq_u32_f32(fhi)));
            return flo;
        };
        if constexpr (Stream) {
            for (uint32_t i = begin; i < end; i += 8) {
                const float32x4_t r0 = eval4(in + i);
                const float32x4_t r1 = eval4(in + i + 4);
                store_f32_pair<true>(to + i, r0, r1);
            }
        } else {
            for (uint32_t i = begin; i < end; i += 4) vst1q_f32(to + i, eval4(in + i));
        }
    };

    const uint64_t full = count & ~uint64_t{block_size - 1};
    for (uint64_t first = 0; first < full; first += block_size) {
        const float* in = x + first;
        float* to = out + first;
        const double start = std::fabs(static_cast<double>(in[0])) * scale_;
        const double stop = std::fabs(static_cast<double>(in[block_size - 1])) * scale_;
        bool done = false;
        if (start < intervals_ && stop < intervals_) {
            const uint32_t ks = static_cast<uint32_t>(start), ke = static_cast<uint32_t>(stop);
            if (ks == ke) {
                if (table_[ks][0] >= 1e-20 && table_[ks][0] <= 1e30) {
                    float64x2_t far0 = vdupq_n_f64(0.0), far1 = vdupq_n_f64(0.0);
                    uint32x4_t any_bad = vdupq_n_u32(0);
                    eval_same_k(in, to, 0, block_size, ks, far0, far1, any_bad);
                    done = vmaxvq_f64(vmaxq_f64(far0, far1)) <= 0.251001 && !vmaxvq_u32(any_bad);
                }
            } else if ((ks + 1 == ke || ke + 1 == ks) &&
                       table_[ks][0] >= 1e-20 && table_[ks][0] <= 1e30 &&
                       table_[ke][0] >= 1e-20 && table_[ke][0] <= 1e30) {
                const uint32_t k0 = ks < ke ? ks : ke;
                const double thr = static_cast<double>(k0 + 1);
                uint32_t m8 = 0;
                if (ks < ke) {
                    if (std::fabs(static_cast<double>(in[32])) * scale_ < thr) m8 += 32;
                    if (std::fabs(static_cast<double>(in[m8 + 16])) * scale_ < thr) m8 += 16;
                    if (std::fabs(static_cast<double>(in[m8 + 8])) * scale_ < thr) m8 += 8;
                } else {
                    if (std::fabs(static_cast<double>(in[32])) * scale_ >= thr) m8 += 32;
                    if (std::fabs(static_cast<double>(in[m8 + 16])) * scale_ >= thr) m8 += 16;
                    if (std::fabs(static_cast<double>(in[m8 + 8])) * scale_ >= thr) m8 += 8;
                }
                float64x2_t far0 = vdupq_n_f64(0.0), far1 = vdupq_n_f64(0.0);
                uint32x4_t any_bad = vdupq_n_u32(0);
                if (m8 > 0) eval_same_k(in, to, 0, m8, ks, far0, far1, any_bad);
                if (m8 + 8 < block_size) eval_same_k(in, to, m8 + 8, block_size, ke, far0, far1, any_bad);
                if (vmaxvq_f64(vmaxq_f64(far0, far1)) <= 0.251001 && !vmaxvq_u32(any_bad)) {
                    fallback_block(in + m8, 8, to + m8, kernel);
                    done = true;
                }
            }
        }
        if (!done) fallback_block(in, block_size, to, kernel);
    }
    if (full < count) fallback_block(x + full, static_cast<uint32_t>(count - full), out + full, kernel);
}

void VoigtLineExact::evaluate(const float* x, uint64_t count, float* out, sm_special_ternary kernel,
                              bool stream) const noexcept {
    if (stream && (reinterpret_cast<uintptr_t>(out) & 15u) == 0)
        evaluate_impl<true>(x, count, out, kernel);
    else
        evaluate_impl<false>(x, count, out, kernel);
}

template <bool Stream>
bool VoigtLineExact::evaluate_f64_impl(const double* x, uint64_t count, double* out) const noexcept {
    if (kind_ == Kind::lorentzian) {
        const float64x2_t ws2 = vdupq_n_f64(wing_scale2_), one = vdupq_n_f64(1.0), peak = vdupq_n_f64(wings_[0]);
        uint64_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const float64x2_t a0 = vabsq_f64(vld1q_f64(x + i)), a1 = vabsq_f64(vld1q_f64(x + i + 2));
            if (!(vmaxvq_f64(vmaxq_f64(a0, a1)) <= 1e8)) return false;
            store_f64_pair<Stream>(out + i, vdivq_f64(peak, vfmaq_f64(one, vmulq_f64(a0, a0), ws2)),
                                   vdivq_f64(peak, vfmaq_f64(one, vmulq_f64(a1, a1), ws2)));
        }
        for (; i < count; ++i) {
            const double a = std::fabs(x[i]);
            if (!(a <= 1e8)) return false;
            out[i] = wings_[0] / (1.0 + a * a * wing_scale2_);
        }
        return true;
    }

    const float64x2_t vscale = vdupq_n_f64(scale_);
    const float64x2_t ws2 = vdupq_n_f64(wing_scale2_), wsh = vdupq_n_f64(wing_shift_), one = vdupq_n_f64(1.0);
    const auto eval_wing = [&](float64x2_t a) __attribute__((always_inline)) {
        const float64x2_t s = vdivq_f64(one, vfmaq_f64(wsh, vmulq_f64(a, a), ws2));
        const float64x2_t s2 = vmulq_f64(s, s), s4 = vmulq_f64(s2, s2), s8 = vmulq_f64(s4, s4);
        const float64x2_t p01 = vfmaq_f64(vdupq_n_f64(wings_[0]), s, vdupq_n_f64(wings_[1]));
        const float64x2_t p23 = vfmaq_f64(vdupq_n_f64(wings_[2]), s, vdupq_n_f64(wings_[3]));
        const float64x2_t p45 = vfmaq_f64(vdupq_n_f64(wings_[4]), s, vdupq_n_f64(wings_[5]));
        const float64x2_t p67 = vfmaq_f64(vdupq_n_f64(wings_[6]), s, vdupq_n_f64(wings_[7]));
        const float64x2_t p89 = vfmaq_f64(vdupq_n_f64(wings_[8]), s, vdupq_n_f64(wings_[9]));
        const float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(wings_[10]), s, vdupq_n_f64(wings_[11]));
        const float64x2_t lo = vfmaq_f64(vfmaq_f64(p01, s2, p23), s4, vfmaq_f64(p45, s2, p67));
        const float64x2_t hi = vfmaq_f64(p89, s2, p1011);
        return vmulq_f64(s, vfmaq_f64(lo, s8, hi));
    };
    const auto eval_same_k = [&](const double* in, double* to, uint32_t begin, uint32_t end, uint32_t k,
                                 float64x2_t& far0, float64x2_t& far1) __attribute__((always_inline)) {
        const double* c = table_[k];
        const float64x2_t c0 = vdupq_n_f64(c[0]), c1 = vdupq_n_f64(c[1]);
        const float64x2_t c2 = vdupq_n_f64(c[2]), c3 = vdupq_n_f64(c[3]);
        const float64x2_t c4 = vdupq_n_f64(c[4]), c5 = vdupq_n_f64(c[5]);
        const float64x2_t c6 = vdupq_n_f64(c[6]), c7 = vdupq_n_f64(c[7]);
        const float64x2_t centre = vdupq_n_f64(-(static_cast<double>(k) + 0.5));
        for (uint32_t i = begin; i < end; i += 4) {
            const float64x2_t a0 = vabsq_f64(vld1q_f64(in + i)), a1 = vabsq_f64(vld1q_f64(in + i + 2));
            const float64x2_t t0 = vfmaq_f64(centre, a0, vscale);
            const float64x2_t t1 = vfmaq_f64(centre, a1, vscale);
            const float64x2_t t0_2 = vmulq_f64(t0, t0), t0_4 = vmulq_f64(t0_2, t0_2);
            const float64x2_t t1_2 = vmulq_f64(t1, t1), t1_4 = vmulq_f64(t1_2, t1_2);
            far0 = vmaxq_f64(far0, t0_2);
            far1 = vmaxq_f64(far1, t1_2);
            const float64x2_t v0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(c0, t0, c1), t0_2, vfmaq_f64(c2, t0, c3)), t0_4,
                                             vfmaq_f64(vfmaq_f64(c4, t0, c5), t0_2, vfmaq_f64(c6, t0, c7)));
            const float64x2_t v1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(c0, t1, c1), t1_2, vfmaq_f64(c2, t1, c3)), t1_4,
                                             vfmaq_f64(vfmaq_f64(c4, t1, c5), t1_2, vfmaq_f64(c6, t1, c7)));
            store_f64_pair<Stream>(to + i, v0, v1);
        }
    };
    const auto eval_scalar_range = [&](const double* in, double* to, uint32_t n) __attribute__((always_inline)) -> bool {
        for (uint32_t i = 0; i < n; ++i) {
            const double a = std::fabs(in[i]);
            if (!(a <= 1e8)) return false;
            const double pos = a * scale_;
            if (pos < intervals_) {
                const uint32_t k = static_cast<uint32_t>(pos);
                const double t = pos - (static_cast<double>(k) + 0.5);
                const double* c = table_[k];
                const double t2 = t * t, t4 = t2 * t2;
                to[i] = fma_d(fma_d(fma_d(c[7], t, c[6]), t2, fma_d(c[5], t, c[4])), t4,
                              fma_d(fma_d(c[3], t, c[2]), t2, fma_d(c[1], t, c[0])));
            } else if (kind_ == Kind::table) {
                to[i] = vgetq_lane_f64(eval_wing(vdupq_n_f64(a)), 0);
            } else {
                const double v = a / sigma_;
                to[i] = v * v > 1500.0 ? 0.0 : inv_sqrt_two_pi / sigma_ * std::exp(-v * v / 2.0);
            }
        }
        return true;
    };

    const uint64_t full = count & ~uint64_t{block_size - 1};
    for (uint64_t first = 0; first < full; first += block_size) {
        const double* in = x + first;
        double* to = out + first;
        bool done = false;
        const double start = std::fabs(in[0]) * scale_, stop = std::fabs(in[block_size - 1]) * scale_;
        if (start < intervals_ && stop < intervals_) {
            const uint32_t ks = static_cast<uint32_t>(start), ke = static_cast<uint32_t>(stop);
            if (ks == ke) {
                float64x2_t far0 = vdupq_n_f64(0.0), far1 = vdupq_n_f64(0.0);
                eval_same_k(in, to, 0, block_size, ks, far0, far1);
                done = vmaxvq_f64(vmaxq_f64(far0, far1)) <= 0.251001;
            } else if (ks + 1 == ke || ke + 1 == ks) {
                const uint32_t k0 = ks < ke ? ks : ke;
                const double thr = static_cast<double>(k0 + 1);
                uint32_t m4 = 0;
                if (ks < ke) {
                    if (std::fabs(in[32]) * scale_ < thr) m4 += 32;
                    if (std::fabs(in[m4 + 16]) * scale_ < thr) m4 += 16;
                    if (std::fabs(in[m4 + 8]) * scale_ < thr) m4 += 8;
                    if (std::fabs(in[m4 + 4]) * scale_ < thr) m4 += 4;
                } else {
                    if (std::fabs(in[32]) * scale_ >= thr) m4 += 32;
                    if (std::fabs(in[m4 + 16]) * scale_ >= thr) m4 += 16;
                    if (std::fabs(in[m4 + 8]) * scale_ >= thr) m4 += 8;
                    if (std::fabs(in[m4 + 4]) * scale_ >= thr) m4 += 4;
                }
                float64x2_t far0 = vdupq_n_f64(0.0), far1 = vdupq_n_f64(0.0);
                if (m4 > 0) eval_same_k(in, to, 0, m4, ks, far0, far1);
                if (m4 + 4 < block_size) eval_same_k(in, to, m4 + 4, block_size, ke, far0, far1);
                if (vmaxvq_f64(vmaxq_f64(far0, far1)) <= 0.251001) {
                    if (!eval_scalar_range(in + m4, to + m4, 4)) return false;
                    done = true;
                }
            }
        } else if (kind_ == Kind::table && start >= intervals_ && stop >= intervals_) {
            float64x2_t lo0 = vabsq_f64(vld1q_f64(in)), hi0 = lo0;
            float64x2_t lo1 = lo0, hi1 = lo0;
            for (uint32_t i = 0; i < block_size; i += 4) {
                const float64x2_t a0 = vabsq_f64(vld1q_f64(in + i)), a1 = vabsq_f64(vld1q_f64(in + i + 2));
                lo0 = vminq_f64(lo0, a0);
                hi0 = vmaxq_f64(hi0, a0);
                lo1 = vminq_f64(lo1, a1);
                hi1 = vmaxq_f64(hi1, a1);
                store_f64_pair<Stream>(to + i, eval_wing(a0), eval_wing(a1));
            }
            const double highest = vmaxvq_f64(vmaxq_f64(hi0, hi1));
            const double lowest = vminvq_f64(vminq_f64(lo0, lo1));
            if (!(highest <= 1e8)) return false;
            done = lowest * scale_ >= intervals_;
        }
        if (!done) {
            if (!eval_scalar_range(in, to, block_size)) return false;
        }
    }
    if (full < count) {
        if (!eval_scalar_range(x + full, out + full, static_cast<uint32_t>(count - full))) return false;
    }
    return true;
}

bool VoigtLineExact::evaluate_f64(const double* x, uint64_t count, double* out, bool stream) const noexcept {
    if (stream && (reinterpret_cast<uintptr_t>(out) & 15u) == 0)
        return evaluate_f64_impl<true>(x, count, out);
    return evaluate_f64_impl<false>(x, count, out);
}

// ---- VoigtF64Exact: bit-exact NEON float64x2_t Faddeeva::w_re --------------
namespace {
constexpr double f64_a = 0x1.09616ede85e66p-1;         // pi / sqrt(-ln(DBL_EPSILON / 2))
constexpr double f64_a2 = 0x1.131adc9de5dc6p-2;        // a * a
constexpr double f64_2a_pi = 0x1.51e4a059b7cf9p-2;     // 2 * a / pi
constexpr double f64_inv_sqrt_pi = 0x1.20dd750429b6dp-1;
constexpr double f64_inv_sqrt_2pi = 0x1.9884533d43651p-2;
constexpr double f64_sqrt_2pi = 0x1.40d931ff62705p+1;
constexpr double f64_inv_sqrt2 = 0x1.6a09e667f3bcdp-1; // M_SQRT1_2
constexpr double f64_eps = 0x1.0p-52;                  // DBL_EPSILON

alignas(64) constexpr double f64_expa2n2[51] = {
    0x1.8760210b55cb1p-1, 0x1.5d9e6428ee2bdp-2, 0x1.6cfbbd3b133e6p-4,
    0x1.bd468744ed7a9p-7, 0x1.3d6b12d03a6b7p-10, 0x1.086e557e9a2cdp-14,
    0x1.016fbffe7131dp-19, 0x1.24e3f9788debbp-25, 0x1.856b6cc9e6b46p-32,
    0x1.2e89550a0e965p-39, 0x1.12ac1efbefbdep-47, 0x1.236d443f8a4f3p-56,
    0x1.69583198eee7dp-66, 0x1.05cb6d89da034p-76, 0x1.bb4f533803effp-88,
    0x1.b6a21284275efp-100, 0x1.fb3142439a0c8p-113, 0x1.56aea08493e03p-126,
    0x1.0e932dc885e06p-140, 0x1.f35572fe06ce5p-156, 0x1.0d390531d4156p-171,
    0x1.5344003a1033ep-188, 0x1.f3a05963baec9p-206, 0x1.adee30eed7127p-224,
    0x1.b057cbd704695p-243, 0x1.fc15a102eb958p-263, 0x1.5ce45157234fep-283,
    0x1.17fa3c6deae6cp-304, 0x1.069000feb1fe6p-326, 0x1.1fc0bd6bedb3dp-349,
    0x1.708a1b6351791p-373, 0x1.13cd08be384c2p-397, 0x1.e26883ad67380p-423,
    0x1.ed09f0de9ff25p-449, 0x1.26704de556541p-475, 0x1.9af9bcea901ccp-503,
    0x1.4f2f54dbc52f0p-531, 0x1.3f7859a3c0f0dp-560, 0x1.63d6c14a0c7bep-590,
    0x1.cf2f34fca726dp-621, 0x1.604a8c8a23b6ep-652, 0x1.3921b70c9409ep-684,
    0x1.45425c71686a7p-717, 0x1.8ad45812a9b96p-751, 0x1.180d02e80292ap-785,
    0x1.d0455c973a307p-821, 0x1.c1bb515a27296p-857, 0x1.fd1c8866a73b5p-894,
    0x1.50c260f6457f7p-931, 0x1.045153440ee7cp-969, 0x1.d6525f7f37ed7p-1009,
};

constexpr uint32_t f64_block = 64;

inline bool is_pow2_normal(double v) noexcept {
    if (!(v >= 1e-100 && v <= 1e100)) return false;
    return (std::bit_cast<uint64_t>(v) & ((uint64_t{1} << 52) - 1)) == 0;
}

inline bool is_neg_block(const double* a, const double* b_rev_end, uint32_t n) noexcept {
    // Check a[k] == -b_rev_end[-1 - k] bitwise and non-NaN for k in [0, n), where n is a multiple of 4.
    const uint64x2_t sign = vdupq_n_u64(uint64_t{1} << 63);
    uint64x2_t diff = vdupq_n_u64(0);
    uint64x2_t not_nan = vdupq_n_u64(~uint64_t{0});
    for (uint32_t k = 0; k < n; k += 2) {
        const float64x2_t fa = vld1q_f64(a + k);
        const uint64x2_t va = vreinterpretq_u64_f64(fa);
        const uint64x2_t vb_raw = vld1q_u64(reinterpret_cast<const uint64_t*>(b_rev_end - k - 2));
        const uint64x2_t vb = vextq_u64(vb_raw, vb_raw, 1); // swap lanes to reverse
        diff = vorrq_u64(diff, veorq_u64(veorq_u64(va, sign), vb));
        not_nan = vandq_u64(not_nan, vceqq_f64(fa, fa));
    }
    return (vgetq_lane_u64(diff, 0) | vgetq_lane_u64(diff, 1)) == 0 &&
           (vgetq_lane_u64(not_nan, 0) & vgetq_lane_u64(not_nan, 1)) == ~uint64_t{0};
}

inline void mirror_copy_f64(const double* src, double* dst_rev_end, uint32_t n) noexcept {
    for (uint32_t k = 0; k < n; k += 4) {
        const float64x2_t v0 = vld1q_f64(src + k);
        const float64x2_t v1 = vld1q_f64(src + k + 2);
        vst1q_f64(dst_rev_end - k - 2, vextq_f64(v0, v0, 1));
        vst1q_f64(dst_rev_end - k - 4, vextq_f64(v1, v1, 1));
    }
}
} // namespace

bool VoigtF64Exact::supports(double sigma, double gamma, sm_special_unary erfcx_fn) noexcept {
    if (!(std::isfinite(sigma) && std::isfinite(gamma) && sigma >= 0.0 && gamma >= 0.0)) return false;
    if (sigma == 0.0 && gamma == 0.0) return false;
    if (sigma == 0.0) {
        const double g2 = gamma * gamma;
        return std::isfinite(g2) && g2 > 0.0 && std::isfinite(gamma / std::numbers::pi);
    }
    if (gamma == 0.0) return sigma >= 1e-300 && sigma <= 1e300;
    const double y = (gamma / sigma) * f64_inv_sqrt2;
    const double y2 = y * y;
    if (!(std::isfinite(y) && y > 0.0 && std::isfinite(y2) && y <= 3999.0)) return false;
    return y > 7.0 || erfcx_fn != nullptr;
}

VoigtF64Exact::VoigtF64Exact(double sigma, double gamma, sm_special_unary erfcx_fn) noexcept
    : sigma_(sigma), gamma_(gamma) {
    if (!supports(sigma, gamma, erfcx_fn)) return;
    if (sigma == 0.0) {
        kind_ = Kind::lorentzian;
        num_ = gamma / std::numbers::pi;
        g2_ = gamma * gamma;
        return;
    }
    if (gamma == 0.0) {
        kind_ = Kind::gaussian;
        amp_ = f64_inv_sqrt_2pi / sigma;
        return;
    }
    y_ = (gamma / sigma) * f64_inv_sqrt2;
    y2_ = y_ * y_;
    if (y_ <= 7.0) {
        erfcx_y_ = erfcx_fn(y_, 0);
        if (!std::isfinite(erfcx_y_)) return;
        neg_2a_pi_y_ = y_ * (-f64_2a_pi);
        half_2a_pi_y_ = y_ * (f64_2a_pi * 0.5);
        for (int n = 1; n <= 51; ++n) {
            denom_[n - 1] = fma_d(f64_a2, static_cast<double>(n * n), y2_);
            an_[n - 1] = f64_a * static_cast<double>(n);
        }
    }
    kind_ = Kind::voigt;
}

void VoigtF64Exact::eval_alg916_block(const double* src, const double* u, const double* ax, uint32_t n,
                                      double* dst, sm_special_ternary kernel) const noexcept {
    // Separate tight scalar libm loops over the L1-resident block (vectorize(disable) prevents
    // clang from spilling q0 around _exp/_sin/_cos!), followed by a pure register-resident 2-vec NEON sum.
    alignas(64) double ex2[f64_block], e2ax[f64_block], sxy[f64_block], c2xy[f64_block];
    const double two_a = f64_a + f64_a;
    const double y = y_;
    const double* const ux = (y <= 5.0) ? u : ax;
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; ++i) ex2[i] = std::exp((-ax[i]) * ax[i]);
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; ++i) e2ax[i] = std::exp(ax[i] * two_a);
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; ++i) sxy[i] = std::sin(ux[i] * y);
#pragma clang loop vectorize(disable)
    for (uint32_t i = 0; i < n; ++i) c2xy[i] = std::cos(y * (ux[i] + ux[i]));

    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t veps = vdupq_n_f64(f64_eps);
    const float64x2_t vy = vdupq_n_f64(y);
    const float64x2_t verfcx = vdupq_n_f64(erfcx_y_);
    const float64x2_t vneg = vdupq_n_f64(neg_2a_pi_y_);
    const float64x2_t v2api = vdupq_n_f64(f64_2a_pi);
    const float64x2_t vthr = vdupq_n_f64(1e-4);
    const float64x2_t vm16 = vdupq_n_f64(-1.0 / 6.0);
    const float64x2_t vhalf = vdupq_n_f64(half_2a_pi_y_);
    const bool pow2_sig = is_pow2_normal(sigma_);
    const float64x2_t vsigma = vdupq_n_f64(sigma_);
    const float64x2_t vinv_sigma = vdupq_n_f64(pow2_sig ? (1.0 / sigma_) : 1.0);
    const float64x2_t vs2pi = vdupq_n_f64(f64_sqrt_2pi);

    const auto finish = [&](float64x2_t vux, float64x2_t vex2, float64x2_t s1, float64x2_t s2, float64x2_t s4,
                            float64x2_t vsin, float64x2_t vcos) __attribute__((always_inline)) {
        const float64x2_t xy = vmulq_f64(vux, vy);
        const float64x2_t c0 = vmulq_f64(vex2, verfcx);
        const float64x2_t part1 = vfmaq_f64(c0, vneg, s1);
        const float64x2_t t3 = vmulq_f64(vmulq_f64(vux, v2api), vex2);
        const float64x2_t t4 = vmulq_f64(vsin, t3);
        const uint64x2_t big = vcgeq_f64(vabsq_f64(xy), vthr);
        const float64x2_t sinc = vbslq_f64(big, vdivq_f64(vsin, xy), vfmaq_f64(one, vmulq_f64(xy, vm16), xy));
        const float64x2_t d6 = vfmaq_f64(vmulq_f64(t4, sinc), part1, vcos);
        const float64x2_t wre = vaddq_f64(d6, vmulq_f64(vhalf, vaddq_f64(s4, s2)));
        const float64x2_t scaled = pow2_sig ? vmulq_f64(wre, vinv_sigma) : vdivq_f64(wre, vsigma);
        return vdivq_f64(scaled, vs2pi);
    };

    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float64x2_t ex0 = vld1q_f64(ex2 + i), ex1 = vld1q_f64(ex2 + i + 2);
        const float64x2_t e2_0 = vld1q_f64(e2ax + i), e2_1 = vld1q_f64(e2ax + i + 2);
        const float64x2_t em2_0 = vdivq_f64(one, e2_0), em2_1 = vdivq_f64(one, e2_1);
        float64x2_t s1_0 = vdupq_n_f64(0.0), s1_1 = vdupq_n_f64(0.0);
        float64x2_t s2_0 = vdupq_n_f64(0.0), s2_1 = vdupq_n_f64(0.0);
        float64x2_t s4_0 = vdupq_n_f64(0.0), s4_1 = vdupq_n_f64(0.0);
        float64x2_t s5_0 = vdupq_n_f64(0.0), s5_1 = vdupq_n_f64(0.0);
        float64x2_t ep0 = one, ep1 = one, em0 = one, em1 = one;

        // For |u| <= 6 and y <= 7, terms 0..9 always exceed 1e-11 * s5 >> DBL_EPSILON * s5.
        for (int k = 0; k < 10; ++k) {
            const float64x2_t ea = vdupq_n_f64(f64_expa2n2[k]);
            const float64x2_t den = vdupq_n_f64(denom_[k]);
            const float64x2_t van = vdupq_n_f64(an_[k]);
            const float64x2_t d0 = vdivq_f64(vmulq_f64(ex0, ea), den);
            const float64x2_t d1 = vdivq_f64(vmulq_f64(ex1, ea), den);
            ep0 = vmulq_f64(e2_0, ep0);
            ep1 = vmulq_f64(e2_1, ep1);
            em0 = vmulq_f64(em2_0, em0);
            em1 = vmulq_f64(em2_1, em1);
            s1_0 = vaddq_f64(s1_0, d0);
            s1_1 = vaddq_f64(s1_1, d1);
            s2_0 = vfmaq_f64(s2_0, d0, em0);
            s2_1 = vfmaq_f64(s2_1, d1, em1);
            s4_0 = vfmaq_f64(s4_0, d0, ep0);
            s4_1 = vfmaq_f64(s4_1, d1, ep1);
            s5_0 = vfmaq_f64(s5_0, vmulq_f64(ep0, d0), van);
            s5_1 = vfmaq_f64(s5_1, vmulq_f64(ep1, d1), van);
        }
        int k = 10;
        uint64x2_t act0 = vdupq_n_u64(~0ull), act1 = vdupq_n_u64(~0ull);
        for (; k < 51; ++k) {
            const float64x2_t ea = vdupq_n_f64(f64_expa2n2[k]);
            const float64x2_t den = vdupq_n_f64(denom_[k]);
            const float64x2_t van = vdupq_n_f64(an_[k]);
            const float64x2_t d0 = vdivq_f64(vmulq_f64(ex0, ea), den);
            const float64x2_t d1 = vdivq_f64(vmulq_f64(ex1, ea), den);
            ep0 = vmulq_f64(e2_0, ep0);
            ep1 = vmulq_f64(e2_1, ep1);
            em0 = vmulq_f64(em2_0, em0);
            em1 = vmulq_f64(em2_1, em1);
            s1_0 = vaddq_f64(s1_0, d0);
            s1_1 = vaddq_f64(s1_1, d1);
            s2_0 = vfmaq_f64(s2_0, d0, em0);
            s2_1 = vfmaq_f64(s2_1, d1, em1);
            s4_0 = vfmaq_f64(s4_0, d0, ep0);
            s4_1 = vfmaq_f64(s4_1, d1, ep1);
            const float64x2_t t0 = vmulq_f64(ep0, d0), t1 = vmulq_f64(ep1, d1);
            s5_0 = vfmaq_f64(s5_0, t0, van);
            s5_1 = vfmaq_f64(s5_1, t1, van);
            act0 = vcgeq_f64(vmulq_f64(van, t0), vmulq_f64(s5_0, veps));
            act1 = vcgeq_f64(vmulq_f64(van, t1), vmulq_f64(s5_1, veps));
            const uint64x2_t both = vandq_u64(act0, act1);
            if (!(vgetq_lane_u64(both, 0) & vgetq_lane_u64(both, 1))) {
                ++k;
                break;
            }
        }
        for (; k < 51 && ((vgetq_lane_u64(act0, 0) | vgetq_lane_u64(act0, 1) |
                           vgetq_lane_u64(act1, 0) | vgetq_lane_u64(act1, 1)) != 0); ++k) {
            const float64x2_t ea = vdupq_n_f64(f64_expa2n2[k]);
            const float64x2_t den = vdupq_n_f64(denom_[k]);
            const float64x2_t van = vdupq_n_f64(an_[k]);
            const float64x2_t d0 = vdivq_f64(vmulq_f64(ex0, ea), den);
            const float64x2_t d1 = vdivq_f64(vmulq_f64(ex1, ea), den);
            ep0 = vmulq_f64(e2_0, ep0);
            ep1 = vmulq_f64(e2_1, ep1);
            em0 = vmulq_f64(em2_0, em0);
            em1 = vmulq_f64(em2_1, em1);
            s1_0 = vbslq_f64(act0, vaddq_f64(s1_0, d0), s1_0);
            s1_1 = vbslq_f64(act1, vaddq_f64(s1_1, d1), s1_1);
            s2_0 = vbslq_f64(act0, vfmaq_f64(s2_0, d0, em0), s2_0);
            s2_1 = vbslq_f64(act1, vfmaq_f64(s2_1, d1, em1), s2_1);
            s4_0 = vbslq_f64(act0, vfmaq_f64(s4_0, d0, ep0), s4_0);
            s4_1 = vbslq_f64(act1, vfmaq_f64(s4_1, d1, ep1), s4_1);
            const float64x2_t t0 = vmulq_f64(ep0, d0), t1 = vmulq_f64(ep1, d1);
            s5_0 = vbslq_f64(act0, vfmaq_f64(s5_0, t0, van), s5_0);
            s5_1 = vbslq_f64(act1, vfmaq_f64(s5_1, t1, van), s5_1);
            act0 = vandq_u64(act0, vcgeq_f64(vmulq_f64(van, t0), vmulq_f64(s5_0, veps)));
            act1 = vandq_u64(act1, vcgeq_f64(vmulq_f64(van, t1), vmulq_f64(s5_1, veps)));
        }
        if ((vgetq_lane_u64(act0, 0) | vgetq_lane_u64(act0, 1) |
             vgetq_lane_u64(act1, 0) | vgetq_lane_u64(act1, 1)) != 0) [[unlikely]] {
            for (uint32_t l = 0; l < 4; ++l) dst[i + l] = kernel(src[i + l], sigma_, gamma_, 0);
            continue;
        }
        vst1q_f64(dst + i, finish(vld1q_f64(ux + i), ex0, s1_0, s2_0, s4_0, vld1q_f64(sxy + i), vld1q_f64(c2xy + i)));
        vst1q_f64(dst + i + 2,
                  finish(vld1q_f64(ux + i + 2), ex1, s1_1, s2_1, s4_1, vld1q_f64(sxy + i + 2), vld1q_f64(c2xy + i + 2)));
    }
    for (; i < n; ++i) dst[i] = kernel(src[i], sigma_, gamma_, 0);
}

void VoigtF64Exact::eval_cf_block(const double* u, const double* ax, uint32_t n, double* dst) const noexcept {
    const float64x2_t vy = vdupq_n_f64(y_);
    const float64x2_t cy0 = vdupq_n_f64(0.1421 * y_), c2 = vdupq_n_f64(0.08254), c3 = vdupq_n_f64(0.2023);
    const float64x2_t c4 = vdupq_n_f64(11.398), c5 = vdupq_n_f64(3.9);
    const float64x2_t half = vdupq_n_f64(0.5), mhalf = vdupq_n_f64(-0.5), m1 = vdupq_n_f64(-1.0);
    const float64x2_t thr = vdupq_n_f64(0.4);
    const float64x2_t inv_sp = vdupq_n_f64(f64_inv_sqrt_pi);
    const bool pow2_sig = is_pow2_normal(sigma_);
    const float64x2_t vsigma = vdupq_n_f64(sigma_);
    const float64x2_t vinv_sigma = vdupq_n_f64(pow2_sig ? (1.0 / sigma_) : 1.0);
    const float64x2_t vs2pi = vdupq_n_f64(f64_sqrt_2pi);

    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float64x2_t x0 = vld1q_f64(u + i), x1 = vld1q_f64(u + i + 2);
        const float64x2_t a0 = vld1q_f64(ax + i), a1 = vld1q_f64(ax + i + 2);
        const float64x2_t nu0 = vrndmq_f64(vaddq_f64(vdivq_f64(c4, vaddq_f64(vfmaq_f64(cy0, a0, c2), c3)), c5));
        const float64x2_t nu1 = vrndmq_f64(vaddq_f64(vdivq_f64(c4, vaddq_f64(vfmaq_f64(cy0, a1, c2), c3)), c5));
        float64x2_t nh0 = vmulq_f64(vaddq_f64(nu0, m1), half);
        float64x2_t nh1 = vmulq_f64(vaddq_f64(nu1, m1), half);
        float64x2_t dr0 = x0, di0 = vy, dr1 = x1, di1 = vy;
        for (;;) {
            const uint64x2_t m0 = vcgtq_f64(nh0, thr), m1_ = vcgtq_f64(nh1, thr);
            if ((vgetq_lane_u64(m0, 0) | vgetq_lane_u64(m0, 1) |
                 vgetq_lane_u64(m1_, 0) | vgetq_lane_u64(m1_, 1)) == 0) break;
            const float64x2_t den0 = vfmaq_f64(vmulq_f64(di0, di0), dr0, dr0);
            const float64x2_t den1 = vfmaq_f64(vmulq_f64(di1, di1), dr1, dr1);
            const float64x2_t t0 = vdivq_f64(nh0, den0), t1 = vdivq_f64(nh1, den1);
            dr0 = vbslq_f64(m0, vfmsq_f64(x0, dr0, t0), dr0);
            di0 = vbslq_f64(m0, vfmaq_f64(vy, di0, t0), di0);
            dr1 = vbslq_f64(m1_, vfmsq_f64(x1, dr1, t1), dr1);
            di1 = vbslq_f64(m1_, vfmaq_f64(vy, di1, t1), di1);
            nh0 = vaddq_f64(nh0, mhalf);
            nh1 = vaddq_f64(nh1, mhalf);
        }
        const float64x2_t w0 = vmulq_f64(di0, vdivq_f64(inv_sp, vfmaq_f64(vmulq_f64(di0, di0), dr0, dr0)));
        const float64x2_t w1 = vmulq_f64(di1, vdivq_f64(inv_sp, vfmaq_f64(vmulq_f64(di1, di1), dr1, dr1)));
        const float64x2_t s0 = pow2_sig ? vmulq_f64(w0, vinv_sigma) : vdivq_f64(w0, vsigma);
        const float64x2_t s1 = pow2_sig ? vmulq_f64(w1, vinv_sigma) : vdivq_f64(w1, vsigma);
        vst1q_f64(dst + i, vdivq_f64(s0, vs2pi));
        vst1q_f64(dst + i + 2, vdivq_f64(s1, vs2pi));
    }
    for (; i < n; ++i) {
        const double ux = u[i], au = ax[i];
        const double nu = std::floor(3.9 + 11.398 / (fma_d(au, 0.08254, 0.1421 * y_) + 0.2023));
        double nh = 0.5 * (nu - 1.0), dr = ux, di = y_;
        while (nh > 0.4) {
            const double t = nh / fma_d(dr, dr, di * di);
            dr = fma_d(-dr, t, ux);
            di = fma_d(di, t, y_);
            nh -= 0.5;
        }
        const double w = di * (f64_inv_sqrt_pi / fma_d(dr, dr, di * di));
        dst[i] = (w / sigma_) / f64_sqrt_2pi;
    }
}

void VoigtF64Exact::eval_block(const double* src, uint32_t n, double* dst, sm_special_ternary kernel) const noexcept {
    if (kind_ == Kind::lorentzian) {
        const float64x2_t vnum = vdupq_n_f64(num_), vg2 = vdupq_n_f64(g2_);
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float64x2_t x0 = vld1q_f64(src + i), x1 = vld1q_f64(src + i + 2);
            vst1q_f64(dst + i, vdivq_f64(vnum, vfmaq_f64(vg2, x0, x0)));
            vst1q_f64(dst + i + 2, vdivq_f64(vnum, vfmaq_f64(vg2, x1, x1)));
        }
        for (; i < n; ++i) dst[i] = num_ / fma_d(src[i], src[i], g2_);
        return;
    }
    if (kind_ == Kind::gaussian) {
        alignas(64) double arg[f64_block];
        const bool pow2_sig = is_pow2_normal(sigma_);
        const float64x2_t vsigma = vdupq_n_f64(sigma_), vinv_sig = vdupq_n_f64(pow2_sig ? (1.0 / sigma_) : 1.0);
        const float64x2_t mhalf = vdupq_n_f64(-0.5), vamp = vdupq_n_f64(amp_);
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float64x2_t t0 = pow2_sig ? vmulq_f64(vld1q_f64(src + i), vinv_sig)
                                            : vdivq_f64(vld1q_f64(src + i), vsigma);
            const float64x2_t t1 = pow2_sig ? vmulq_f64(vld1q_f64(src + i + 2), vinv_sig)
                                            : vdivq_f64(vld1q_f64(src + i + 2), vsigma);
            vst1q_f64(arg + i, vmulq_f64(vmulq_f64(t0, t0), mhalf));
            vst1q_f64(arg + i + 2, vmulq_f64(vmulq_f64(t1, t1), mhalf));
        }
        for (; i < n; ++i) {
            const double t = src[i] / sigma_;
            arg[i] = (t * t) * -0.5;
        }
#pragma clang loop vectorize(disable)
        for (uint32_t k = 0; k < n; ++k) arg[k] = std::exp(arg[k]);
        i = 0;
        for (; i + 4 <= n; i += 4) {
            vst1q_f64(dst + i, vmulq_f64(vamp, vld1q_f64(arg + i)));
            vst1q_f64(dst + i + 2, vmulq_f64(vamp, vld1q_f64(arg + i + 2)));
        }
        for (; i < n; ++i) dst[i] = amp_ * arg[i];
        return;
    }
    if (kind_ != Kind::voigt) {
        for (uint32_t i = 0; i < n; ++i) dst[i] = kernel(src[i], sigma_, gamma_, 0);
        return;
    }
    alignas(64) double u[f64_block], ax[f64_block];
    const bool pow2_sig = is_pow2_normal(sigma_);
    const float64x2_t vsigma = vdupq_n_f64(sigma_), vinv_sig = vdupq_n_f64(pow2_sig ? (1.0 / sigma_) : 1.0);
    const float64x2_t vinv_s2 = vdupq_n_f64(f64_inv_sqrt2);
    const float64x2_t vcap = vdupq_n_f64(4000.0 - y_);
    uint64x2_t all_valid = vdupq_n_u64(~0ull);
    float64x2_t lo = vdupq_n_f64(1e300), hi = vdupq_n_f64(0.0);
    uint32_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2_t x_over_s = pow2_sig ? vmulq_f64(vld1q_f64(src + i), vinv_sig)
                                              : vdivq_f64(vld1q_f64(src + i), vsigma);
        const float64x2_t uv = vmulq_f64(x_over_s, vinv_s2);
        const float64x2_t av = vabsq_f64(uv);
        vst1q_f64(u + i, uv);
        vst1q_f64(ax + i, av);
        // vceqq_f64 explicitly catches NaNs (vminnm/vmaxnm ignore NaNs on ARM64!).
        all_valid = vandq_u64(all_valid, vandq_u64(vceqq_f64(uv, uv), vcleq_f64(av, vcap)));
        lo = vminq_f64(lo, av);
        hi = vmaxq_f64(hi, av);
    }
    bool ok = (vgetq_lane_u64(all_valid, 0) & vgetq_lane_u64(all_valid, 1)) == ~0ull;
    double umin = vminvq_f64(lo), umax = vmaxvq_f64(hi);
    for (; i < n; ++i) {
        const double uv = (src[i] / sigma_) * f64_inv_sqrt2, av = std::fabs(uv);
        u[i] = uv;
        ax[i] = av;
        if (!(av <= 4000.0 - y_)) ok = false;
        if (av < umin) umin = av;
        if (av > umax) umax = av;
    }
    if (ok) {
        if (y_ <= 7.0 && umin >= 5e-4 && umax <= 6.0) {
            eval_alg916_block(src, u, ax, n, dst, kernel);
            return;
        }
        if (umin > 0.0 && (y_ > 7.0 || (y_ > 0.1 && umin > 6.0))) {
            eval_cf_block(u, ax, n, dst);
            return;
        }
    }
    // Mixed/random block: compact into separate contiguous Alg916 and CF buffers so random inputs
    // still evaluate 100% vectorized in NEON instead of falling back to scalar kernel!
    alignas(64) double alg_src[f64_block], alg_u[f64_block], alg_ax[f64_block], alg_out[f64_block];
    alignas(64) double cf_u[f64_block], cf_ax[f64_block], cf_out[f64_block];
    uint8_t alg_pos[f64_block], cf_pos[f64_block];
    uint32_t alg_n = 0, cf_n = 0;
    const double cap = 4000.0 - y_;
    for (uint32_t k = 0; k < n; ++k) {
        const double av = ax[k];
        if (av <= cap) {
            if (y_ <= 7.0 && av >= 5e-4 && av <= 6.0) {
                alg_src[alg_n] = src[k];
                alg_u[alg_n] = u[k];
                alg_ax[alg_n] = av;
                alg_pos[alg_n++] = static_cast<uint8_t>(k);
                continue;
            }
            if (av > 0.0 && (y_ > 7.0 || (y_ > 0.1 && av > 6.0))) {
                cf_u[cf_n] = u[k];
                cf_ax[cf_n] = av;
                cf_pos[cf_n++] = static_cast<uint8_t>(k);
                continue;
            }
        }
        dst[k] = kernel(src[k], sigma_, gamma_, 0);
    }
    if (alg_n) {
        const uint32_t padded = (alg_n + 3u) & ~3u;
        for (uint32_t p = alg_n; p < padded; ++p) {
            alg_src[p] = alg_src[0];
            alg_u[p] = alg_u[0];
            alg_ax[p] = alg_ax[0];
        }
        eval_alg916_block(alg_src, alg_u, alg_ax, padded, alg_out, kernel);
        for (uint32_t k = 0; k < alg_n; ++k) dst[alg_pos[k]] = alg_out[k];
    }
    if (cf_n) {
        eval_cf_block(cf_u, cf_ax, cf_n, cf_out);
        for (uint32_t k = 0; k < cf_n; ++k) dst[cf_pos[k]] = cf_out[k];
    }
}

void VoigtF64Exact::evaluate(const double* x, uint64_t count, double* out, sm_special_ternary kernel) const noexcept {
    uint64_t i = 0;
    for (; i + f64_block <= count; i += f64_block) eval_block(x + i, f64_block, out + i, kernel);
    if (i < count) eval_block(x + i, static_cast<uint32_t>(count - i), out + i, kernel);
}

void VoigtF64Exact::evaluate_symmetric(const double* x, uint64_t len, uint64_t begin, uint64_t end, double* out,
                                       sm_special_ternary kernel) const noexcept {
    // Accumulate non-matching right-half elements across multiple 64-element blocks so eval_block
    // runs on full 64-element blocks even when only ~58% of linspace elements match bitwise negation!
    alignas(64) double todo_x[f64_block], todo_out[f64_block];
    double* todo_dst[f64_block];
    uint32_t todo_n = 0;
    const auto flush_todo = [&]() __attribute__((always_inline)) {
        if (!todo_n) return;
        eval_block(todo_x, todo_n, todo_out, kernel);
        for (uint32_t t = 0; t < todo_n; ++t) *todo_dst[t] = todo_out[t];
        todo_n = 0;
    };

    uint64_t i = begin;
    for (; i + f64_block <= end; i += f64_block) {
        const double* const lhs_x = x + i;
        double* const lhs_out = out + i;
        const double* const rhs_x_end = x + len - i;
        double* const rhs_out_end = out + len - i;
        eval_block(lhs_x, f64_block, lhs_out, kernel);
        if (is_neg_block(lhs_x, rhs_x_end, f64_block)) {
            mirror_copy_f64(lhs_out, rhs_out_end, f64_block);
        } else {
            for (uint32_t k = 0; k < f64_block; ++k) {
                const double xr = rhs_x_end[-1 - static_cast<int32_t>(k)];
                if (!std::isnan(lhs_x[k]) &&
                    (std::bit_cast<uint64_t>(lhs_x[k]) ^ (uint64_t{1} << 63)) == std::bit_cast<uint64_t>(xr)) {
                    rhs_out_end[-1 - static_cast<int32_t>(k)] = lhs_out[k];
                } else {
                    todo_x[todo_n] = xr;
                    todo_dst[todo_n++] = rhs_out_end - 1 - k;
                    if (todo_n == f64_block) flush_todo();
                }
            }
        }
    }
    flush_todo();
    if (i < end) {
        const uint32_t rem = static_cast<uint32_t>(end - i);
        eval_block(x + i, rem, out + i, kernel);
        eval_block(x + len - i - rem, rem, out + len - i - rem, kernel);
    }
}
#else
bool VoigtLine::supports(float, float) noexcept { return false; }
std::shared_ptr<const VoigtLine> VoigtLine::get(float sigma, float gamma) {
    return std::make_shared<const VoigtLine>(sigma, gamma);
}
VoigtLine::VoigtLine(float sigma, float) noexcept : sigma_(sigma) {}
bool VoigtLine::evaluate(const float*, uint64_t, float*, bool) const noexcept { return false; }

bool VoigtLineExact::supports(double, double) noexcept { return false; }
std::shared_ptr<const VoigtLineExact> VoigtLineExact::get(double sigma, double gamma) {
    return std::make_shared<const VoigtLineExact>(sigma, gamma);
}
VoigtLineExact::VoigtLineExact(double, double) noexcept {}
void VoigtLineExact::evaluate(const float*, uint64_t, float*, sm_special_ternary, bool) const noexcept {}
bool VoigtLineExact::evaluate_f64(const double*, uint64_t, double*, bool) const noexcept { return false; }

bool VoigtF64Exact::supports(double, double, sm_special_unary) noexcept { return false; }
VoigtF64Exact::VoigtF64Exact(double, double, sm_special_unary) noexcept {}
void VoigtF64Exact::evaluate(const double*, uint64_t, double*, sm_special_ternary) const noexcept {}
void VoigtF64Exact::evaluate_symmetric(const double*, uint64_t, uint64_t, uint64_t, double*,
                                       sm_special_ternary) const noexcept {}
#endif
} // namespace sm::detail::special
