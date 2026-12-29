#pragma once
// Voigt profiles of many positions that share one pair of widths, on the CPU.
//
// With sigma and gamma fixed the profile is a smooth function of |x| alone.
// VoigtLine expands it once, in double precision, into cubics over short
// intervals of |x| and one polynomial for the far wings; evaluating a position
// is then a handful of fused operations in float32, within a few units in the
// last place of the correctly rounded profile.
// VoigtLineExact keeps double-precision degree-7 polynomials over short
// intervals and verifies every float32 rounding against a conservative error
// bound, calling SciPy's scalar kernel on any boundary or exceptional value so
// every output byte equals SciPy's bit for bit.
#include "sm_special.h"

#include <cstdint>
#include <memory>

namespace sm::detail::special {
class VoigtLine {
public:
    // The widths an expansion covers: each zero, or 1e-8 to 1e8.
    static bool supports(float sigma, float gamma) noexcept;
    static std::shared_ptr<const VoigtLine> get(float sigma, float gamma);
    VoigtLine(float sigma, float gamma) noexcept;
    // out[i] = profile(x[i]); false when a position is NaN or beyond 1e8.
    bool evaluate(const float* x, uint64_t count, float* out, bool stream = false) const noexcept;

private:
    static constexpr uint32_t split = 4;          // table intervals per expansion centre
    static constexpr uint32_t per_unit = 32;      // centres per unit of u = |x| / (sigma sqrt 2)
    static constexpr uint32_t max_centres = 344;
    enum class Kind { table, gaussian, delta };   // delta: both widths zero

    void build_table(double y, double amplitude, uint32_t centres) noexcept;
    void build_wings(double y, double amplitude) noexcept;
    void finish(const float* x, uint32_t count, float* out) const noexcept;
    [[gnu::noinline]] void block(const float* x, float* out, float lowest, float highest) const noexcept;
    template <bool Stream>
    bool evaluate_impl(const float* x, uint64_t count, float* out) const noexcept;

    Kind kind_ = Kind::table;
    bool prescaled_ = false;
    float intervals_ = 0;             // the table covers scaled positions [0, intervals_)
    float scale_ = 0, scale_low_ = 0; // |x| * (scale_ + scale_low_) counts intervals
    float wing_scale_ = 0, wing_shift_ = 0;
    float max_u2_ = 0;
    float wings_[8] = {};
    double sigma_;
    double inv_scale_ = 0;
    alignas(64) float table_[max_centres * split][4];      // cubic in t about each interval's centre
    alignas(64) float fast_table_[max_centres * split][4]; // cubic in u = |x| - x_mid for zero-cancel eval
    alignas(64) float x_mid_[max_centres * split];         // precomputed float(x_exact) for each interval
};

class VoigtLineExact {
public:
    static bool supports(double sigma, double gamma) noexcept;
    static std::shared_ptr<const VoigtLineExact> get(double sigma, double gamma);
    VoigtLineExact(double sigma, double gamma) noexcept;
    void evaluate(const float* x, uint64_t count, float* out, sm_special_ternary kernel, bool stream = false) const noexcept;
    bool evaluate_f64(const double* x, uint64_t count, double* out, bool stream = false) const noexcept;

private:
    static constexpr uint32_t split = 2;          // table intervals per expansion centre
    static constexpr uint32_t per_unit = 32;      // centres per unit of u = |x| / (sigma sqrt 2)
    static constexpr uint32_t max_centres = 344;
    static constexpr int wing_terms = 12;
    enum class Kind { table, lorentzian, gaussian };

    void build_table(double y, double amplitude, uint32_t centres) noexcept;
    void build_wings(double y, double amplitude) noexcept;
    [[gnu::noinline]] void fallback_block(const float* x, uint32_t n, float* out, sm_special_ternary kernel) const noexcept;
    template <bool Stream>
    void evaluate_impl(const float* x, uint64_t count, float* out, sm_special_ternary kernel) const noexcept;
    template <bool Stream>
    bool evaluate_f64_impl(const double* x, uint64_t count, double* out) const noexcept;

    Kind kind_ = Kind::table;
    double sigma_ = 0, gamma_ = 0;
    double intervals_ = 0;
    double scale_ = 0;
    double wing_scale2_ = 0, wing_shift_ = 0;
    double wings_[wing_terms] = {};
    double eps_ = 2e-10;
    alignas(64) double table_[max_centres * split][8]; // degree-7 polynomial about each interval's centre
};

// Vectorized NEON float64x2_t evaluator replicating SciPy's Faddeeva::w_re
// (MIT-licensed Algorithm 916 + continued fraction) bit-for-bit for fixed (sigma, gamma).
class VoigtF64Exact {
public:
    static bool supports(double sigma, double gamma, sm_special_unary erfcx_fn) noexcept;
    VoigtF64Exact(double sigma, double gamma, sm_special_unary erfcx_fn) noexcept;
    void evaluate(const double* x, uint64_t count, double* out, sm_special_ternary kernel) const noexcept;
    void evaluate_symmetric(const double* x, uint64_t len, uint64_t begin, uint64_t end, double* out,
                            sm_special_ternary kernel) const noexcept;

private:
    enum class Kind { scalar, lorentzian, gaussian, voigt };
    [[gnu::noinline]] void eval_alg916_block(const double* src, const double* u, const double* ax, uint32_t n,
                                             double* dst, sm_special_ternary kernel) const noexcept;
    [[gnu::noinline]] void eval_cf_block(const double* u, const double* ax, uint32_t n, double* dst) const noexcept;
    void eval_block(const double* src, uint32_t n, double* dst, sm_special_ternary kernel) const noexcept;

    Kind kind_ = Kind::scalar;
    double sigma_ = 0, gamma_ = 0;
    double y_ = 0, y2_ = 0, erfcx_y_ = 0;
    double neg_2a_pi_y_ = 0, half_2a_pi_y_ = 0;
    double amp_ = 0, num_ = 0, g2_ = 0;
    alignas(64) double denom_[51] = {};
    alignas(64) double an_[51] = {};
};
} // namespace sm::detail::special
