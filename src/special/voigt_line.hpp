#pragma once
// Voigt profiles of many positions that share one pair of widths, on the CPU.
//
// With sigma and gamma fixed the profile is a smooth function of |x| alone.
// VoigtLine expands it once, in double precision, into cubics over short
// intervals of |x| and one polynomial for the far wings; evaluating a position
// is then a handful of fused operations in float32, within a few units in the
// last place of the correctly rounded profile.
#include <cstdint>

namespace sm::detail::special {
class VoigtLine {
public:
    // The widths an expansion covers: each zero, or 1e-8 to 1e8.
    static bool supports(float sigma, float gamma) noexcept;
    VoigtLine(float sigma, float gamma) noexcept;
    // out[i] = profile(x[i]); false when a position is NaN or beyond 1e8.
    bool evaluate(const float* x, uint64_t count, float* out) const noexcept;

private:
    static constexpr uint32_t split = 4;          // table intervals per expansion centre
    static constexpr uint32_t per_unit = 32;      // centres per unit of u = |x| / (sigma sqrt 2)
    static constexpr uint32_t max_centres = 344;
    enum class Kind { table, gaussian, delta };   // delta: both widths zero

    void build_table(double y, double amplitude, uint32_t centres) noexcept;
    void build_wings(double y, double amplitude) noexcept;
    void finish(const float* x, uint32_t count, float* out) const noexcept;
    void block(const float* x, float* out, float lowest, float highest) const noexcept;

    Kind kind_ = Kind::table;
    float intervals_ = 0;             // the table covers scaled positions [0, intervals_)
    float scale_ = 0, scale_low_ = 0; // |x| * (scale_ + scale_low_) counts intervals
    float wing_scale_ = 0, wing_shift_ = 0;
    float wings_[8] = {};
    double sigma_;
    alignas(64) float table_[max_centres * split][4]; // cubic about each interval's centre
};
} // namespace sm::detail::special
