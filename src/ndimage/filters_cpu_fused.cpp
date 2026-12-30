// Fused CPU engine of the correlation filters (arm64). See filters_cpu_fused.hpp.
//
// The array is a set of sections, each an image of rows; one pass runs along a
// row ("across"), the other from row to row ("down"). Lanes claim runs of rows.
// Within a run, tiles of columns are narrow enough for the window of rows the
// down pass reads (the ring) to stay in L1: every source row enters a tile
// once, converted to double, and every output row leaves it once.
//
// For 3-D separable filters (Z -> Y -> X), run_fused_3d streams all three axes
// in a single trip through memory, keeping Z-slabs in L1 and Y-rings in L2 so
// no full-volume intermediate buffer is allocated or written to DRAM.
#include "filters_cpu_fused.hpp"
#include "filters_cpu_kernels.hpp"
#include "filters_cpu_rows.hpp"
#include "core/cpu_tiles.hpp"

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::ndimage {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using namespace kernels;
using cpu::RowOps;

// Prefetch into L1/L2 cleanly via cpu::prefetch.
inline void prefetch_l2(const void* address, size_t bytes) noexcept {
    cpu::prefetch(address, bytes);
}

// ---- kernels by weights and destination -------------------------------------
using OneRow = void (*)(const Taps&, const double* const*, size_t, void*, size_t) noexcept;
using TwoRows = void (*)(const Taps&, const double* const*, size_t, void*, void*, size_t, const Fresh*) noexcept;
using Line = void (*)(const Taps&, const double*, void*, size_t, Along) noexcept;
using TwoRowsDual = void (*)(const Taps&, const Taps&, const double* const*, size_t, void*, void*, void*, void*, size_t, const Fresh*) noexcept;
using LineDualCombine = void (*)(const Taps&, const Taps&, const double*, const double*, void*, size_t) noexcept;
using Laplace3TwoRows = void (*)(const double* const*, size_t, const double*, const double*, void*, void*, size_t, size_t) noexcept;

struct Kernels {
    OneRow one = nullptr;
    TwoRows two = nullptr;
    TwoRows two_fresh = nullptr;
    Line line = nullptr;
    TwoRows two_bounded = nullptr;
    Line line_bounded = nullptr;
};
template<Symmetry S, class Sink>
Kernels kernels_of() noexcept {
    return {&one_row<S, Sink>, &two_rows<S, Sink, false>, &two_rows<S, Sink, true>, &line<S, Sink>};
}
template<class Sink>
Kernels kernels_of(Symmetry symmetry) noexcept {
    switch (symmetry) {
    case Symmetry::even: return kernels_of<Symmetry::even, Sink>();
    case Symmetry::odd: return kernels_of<Symmetry::odd, Sink>();
    default: return kernels_of<Symmetry::none, Sink>();
    }
}
template<class Sink>
Kernels with_bounded(Kernels kernels, const Taps& taps) noexcept {
    if (!taps.unfused) return kernels;
    const bool odd = taps.symmetry == Symmetry::odd;
    kernels.two_bounded = odd ? &two_rows<Symmetry::odd, Sink, false> : &two_rows<Symmetry::even, Sink, false>;
    kernels.line_bounded = odd ? &line<Symmetry::odd, Sink> : &line<Symmetry::even, Sink>;
    return kernels;
}

template<class Sink, bool Refill>
TwoRowsDual two_rows_dual_of(Symmetry s0, Symmetry s1) noexcept {
    if (s0 == Symmetry::even && s1 == Symmetry::even) return &two_rows_dual<Symmetry::even, Symmetry::even, Sink, Refill>;
    if (s0 == Symmetry::even && s1 == Symmetry::odd) return &two_rows_dual<Symmetry::even, Symmetry::odd, Sink, Refill>;
    if (s0 == Symmetry::odd && s1 == Symmetry::even) return &two_rows_dual<Symmetry::odd, Symmetry::even, Sink, Refill>;
    return &two_rows_dual<Symmetry::odd, Symmetry::odd, Sink, Refill>;
}

template<bool Norm, class OutT, bool Stream, bool IsBounded>
LineDualCombine line_dual_of(Symmetry s0, Symmetry s1) noexcept {
    if (s0 == Symmetry::even && s1 == Symmetry::even) return &line_dual_combine<Symmetry::even, Symmetry::even, Norm, OutT, Stream, IsBounded>;
    if (s0 == Symmetry::even && s1 == Symmetry::odd) return &line_dual_combine<Symmetry::even, Symmetry::odd, Norm, OutT, Stream, IsBounded>;
    if (s0 == Symmetry::odd && s1 == Symmetry::even) return &line_dual_combine<Symmetry::odd, Symmetry::even, Norm, OutT, Stream, IsBounded>;
    return &line_dual_combine<Symmetry::odd, Symmetry::odd, Norm, OutT, Stream, IsBounded>;
}

// ---- the work ---------------------------------------------------------------
struct Layout {
    uint64_t sections = 0;
    int64_t rows = 0, columns = 0;
    uint64_t stride = 0;
    uint64_t offset(uint64_t section) const noexcept {
        const uint64_t side_by_side = stride / static_cast<uint64_t>(columns);
        return section / side_by_side * static_cast<uint64_t>(rows) * stride +
               section % side_by_side * static_cast<uint64_t>(columns);
    }
};

struct Axis {
    const Pass* pass = nullptr;
    Taps taps;
    int64_t before = 0, after = 0, length = 0;
    double norm = 0, slack = 0;
    int64_t source(int64_t p) const noexcept { return repeated(p, *pass, static_cast<int64_t>(taps.spacing)); }
    bool constant() const noexcept { return pass->mode == SM_NDIMAGE_CONSTANT; }
};
Axis axis_of(const Pass& pass) {
    Axis axis;
    axis.pass = &pass;
    axis.taps.weights = pass.weights;
    axis.taps.size = static_cast<size_t>(pass.size);
    axis.taps.half = static_cast<size_t>(pass.size / 2);
    axis.taps.unfused = pass.symmetry != Symmetry::none && axis.taps.half >= 10 ? axis.taps.half & ~size_t{7} : 0;
    axis.taps.symmetry = pass.symmetry;
    if (across_pass(pass)) axis.taps.spacing = static_cast<size_t>(pass.inner);
    axis.before = static_cast<int64_t>(pass.before * axis.taps.spacing);
    axis.after = static_cast<int64_t>(pass.after * axis.taps.spacing);
    axis.length = static_cast<int64_t>(pass.length * axis.taps.spacing);
    for (size_t j = 0; j < axis.taps.size; ++j) axis.norm += std::fabs(pass.weights[j]);
    axis.norm *= 1.0 + 0x1p-20;
    axis.slack = 2.05 * static_cast<double>(axis.taps.half + 8) * 0x1p-53 * axis.norm;
    return axis;
}
Taps bounded_taps(const Axis& axis, double peak) noexcept {
    Taps taps = axis.taps;
    constexpr double most = 0x1p+127;
    if (taps.unfused && peak > 0 && peak * axis.norm < most && axis.norm < most) taps.slack = axis.slack * peak + 0x1p-1000;
    return taps;
}

double correlate_scalar_exact(const Taps& taps, const auto& get) noexcept {
    const double* w = taps.weights;
    const size_t size = taps.size;
    if (taps.symmetry == Symmetry::none) {
        double s = get(size - 1) * w[size - 1];
        for (size_t j = 0; j + 1 < size; ++j) s = __builtin_fma(get(j), w[j], s);
        return s;
    }
    const size_t half = taps.half;
    double s = get(half) * w[half];
    const bool odd = taps.symmetry == Symmetry::odd;
    size_t k = 0;
    for (; k < taps.unfused; ++k) {
        const double p = odd ? (get(k) - get(2 * half - k)) : (get(k) + get(2 * half - k));
        s = s + p * w[k];
    }
    for (; k < half; ++k) {
        const double p = odd ? (get(k) - get(2 * half - k)) : (get(k) + get(2 * half - k));
        s = __builtin_fma(p, w[k], s);
    }
    return s;
}

constexpr size_t most_chains = 8;
struct Chain {
    Axis down, across;
    bool has_down = false, has_across = false, across_first = false;
    Kernels middle;
    Kernels last;
    int64_t keep = 0;
};

struct Stage {
    Layout layout;
    std::vector<Chain> chains;
    std::vector<Combine> combine;
    rows::CombineRows combine_rows = nullptr;
    uint32_t out_dtype = 0;
    RowOps in, out;
    const uint8_t* source = nullptr;
    uint8_t* target = nullptr;
    bool direct = false;
    bool middle_settled = false; // middle kernel already settles to out_dtype
    bool stream = false;
    bool doubles_in = false;
    bool dual_fused = false;
    TwoRowsDual dual_down = nullptr;
    TwoRowsDual dual_down_fresh = nullptr;
    TwoRowsDual dual_down_bounded = nullptr;
    LineDualCombine dual_across = nullptr;
    LineDualCombine dual_across_bounded = nullptr;
    LineDualCombine dual_across_tail = nullptr;
    bool laplace3_fused = false;
    Laplace3TwoRows laplace3 = nullptr;
    Laplace3TwoRows laplace3_tail = nullptr;
    int64_t before = 0, after = 0, before_lines = 0;
    std::vector<int64_t> left_of_rows, right_of_rows;
    bool lines = false;
    bool lockstep = false;
    bool bounded = false;
    double fixed_peak = 0.0;
    const Axis* down = nullptr;
    const Axis* across = nullptr;
    std::vector<int64_t> cuts;
    int64_t widest = 0;
    size_t ring_rows = 0, pitch = 0;
    int64_t max_run = 0;
    int64_t prefetch_rows = 0;
    uint64_t sec_begin = 0, sec_end = 0;
    int64_t row_begin = 0, row_end = 0;
    uint64_t src_sec_base = 0, dst_sec_base = 0;
    int64_t dst_row_base = 0;
};

struct SliceRange {
    uint64_t first_outer = 0;
    uint64_t end_outer = UINT64_MAX;
    uint64_t src_outer_base = 0;
    uint64_t dst_outer_base = 0;
};

constexpr int64_t up8(int64_t n) noexcept { return (n + 7) & ~int64_t{7}; }
double magnitude(double x) noexcept { return std::isfinite(x) ? std::fabs(x) : std::numeric_limits<double>::infinity(); }

// ---- AMX cblas_dgemm exact path for overhanging float32 -> float32 1-D correlations ----
#if defined(__APPLE__)
bool try_run_overhang_f32_amx(const Axis& across, const void* input, void* output) {
    if (across.taps.spacing != 1) return false;
    const size_t L = static_cast<size_t>(across.pass->length);
    const size_t R = static_cast<size_t>(across.pass->outer);
    const size_t K = across.taps.size;
    if (L < 8 || L > 256 || K <= 2 * L || R < 64) return false;
    if (!std::isfinite(across.norm) || across.norm >= 0x1p+100) return false;
    if (across.constant() && (!std::isfinite(across.pass->cval) || std::fabs(across.pass->cval) >= 0x1p+100))
        return false;
    for (size_t j = 0; j < K; ++j)
        if (!std::isfinite(across.taps.weights[j])) return false;

    std::vector<double> W(L * L, 0.0);
    std::vector<double> bias(L, 0.0);
    const int64_t before = across.before;
    const double cval = across.pass->cval;
    for (size_t out_x = 0; out_x < L; ++out_x) {
        for (size_t k = 0; k < K; ++k) {
            const int64_t q = across.source(static_cast<int64_t>(out_x) - before + static_cast<int64_t>(k));
            const double wk = across.taps.weights[k];
            if (q < 0) bias[out_x] += cval * wk;
            else W[static_cast<size_t>(q) * L + out_x] += wk;
        }
    }

    const bool has_const = across.constant();
    const double cval_mag = has_const ? std::fabs(cval) : 0.0;
    const double slack_coeff = 2.5 * static_cast<double>(K + L + 8) * 0x1p-53 * across.norm;
    constexpr double most = 0x1p+127;

    // Process in a single pooled Workspace::Of::call (zero mmap!) + ONE Accelerate cblas_dgemm call
    // (0.12 ms on M1 Ultra AMX!), and per-element exact fallback (64x less fallback work than whole-row!).
    cpu::Workspace ws(cpu::Workspace::room(R * L) + cpu::Workspace::room(R * L) + cpu::Workspace::room(R),
                      cpu::Workspace::Of::call);
    double* X = ws.carve(R * L);
    double* Y = ws.carve(R * L);
    double* peaks = ws.carve(R);
    const auto* src = static_cast<const float*>(input);
    auto* dst = static_cast<float*>(output);

    parallel::parallel_ranges(R, 256, 1, [&](unsigned, uint64_t r0, uint64_t r1) {
        for (uint64_t r = r0; r < r1; ++r)
            peaks[r] = cpu::load_floats_bounded(src + r * L, X + r * L, L);
    });

    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(R), static_cast<int>(L), static_cast<int>(L),
                1.0, X, static_cast<int>(L), W.data(), static_cast<int>(L),
                0.0, Y, static_cast<int>(L));

    std::atomic<uint64_t> any_fix{0};
    parallel::parallel_ranges(R, 256, 1, [&](unsigned, uint64_t r0, uint64_t r1) {
        for (uint64_t r = r0; r < r1; ++r) {
            const double p = std::max(peaks[r], cval_mag);
            const bool row_ok = peaks[r] > 0.0 && std::isfinite(p) && p * across.norm < most;
            if (!row_ok) {
                peaks[r] = -std::numeric_limits<double>::infinity();
                any_fix.store(1, std::memory_order_relaxed);
                continue;
            }
            const double slack = slack_coeff * p + 0x1p-1000;
            const Vec vneg = vdupq_n_f64(-slack), vspan = vdupq_n_f64(2.0 * slack);
            const double* yr = Y + r * L;
            float* dr = dst + r * L;
            uint32x4_t doubt = vdupq_n_u32(0);
            size_t x = 0;
            for (; x + 4 <= L; x += 4) {
                Vec a = load(yr + x), b = load(yr + x + 2);
                if (has_const) {
                    a = add(a, load(bias.data() + x));
                    b = add(b, load(bias.data() + x + 2));
                }
                float32x4_t rounded;
                doubt = vorrq_u32(doubt, cpu::round_bounded(add(a, vneg), add(b, vneg), vspan, rounded));
                vst1q_f32(dr + x, rounded);
            }
            bool need = any(doubt);
            for (; x < L; ++x) {
                const double val = has_const ? yr[x] + bias[x] : yr[x];
                const float lo = static_cast<float>(val - slack);
                const float hi = static_cast<float>(val + slack);
                uint32_t bl, bh;
                std::memcpy(&bl, &lo, 4);
                std::memcpy(&bh, &hi, 4);
                dr[x] = lo;
                if (bl != bh) need = true;
            }
            if (need) {
                peaks[r] = -slack;
                any_fix.store(1, std::memory_order_relaxed);
            }
        }
    });

    if (any_fix.load(std::memory_order_relaxed)) [[unlikely]] {
        std::vector<int64_t> ext_idx(L + K);
        for (size_t i = 0; i < L + K; ++i)
            ext_idx[i] = across.source(static_cast<int64_t>(i) - before);
        parallel::parallel_ranges(R, 256, 1, [&](unsigned, uint64_t r0, uint64_t r1) {
            for (uint64_t r = r0; r < r1; ++r) {
                if (!(peaks[r] < 0.0)) continue;
                const double* xr = X + r * L;
                const double* yr = Y + r * L;
                float* dr = dst + r * L;
                const bool whole_row = !std::isfinite(peaks[r]);
                const double slack = whole_row ? 0.0 : -peaks[r];
                for (size_t x = 0; x < L; ++x) {
                    if (!whole_row) {
                        const double val = has_const ? yr[x] + bias[x] : yr[x];
                        const double lo_d = val - slack;
                        const float lo = static_cast<float>(lo_d);
                        const float hi = static_cast<float>(lo_d + 2.0 * slack);
                        uint32_t bl, bh;
                        std::memcpy(&bl, &lo, 4);
                        std::memcpy(&bh, &hi, 4);
                        if (bl == bh) continue;
                    }
                    const auto get = [&](size_t j) -> double {
                        const int64_t q = ext_idx[x + j];
                        return q < 0 ? cval : xr[q];
                    };
                    dr[x] = static_cast<float>(correlate_scalar_exact(across.taps, get));
                }
            }
        });
    }
    return true;
}
#endif

// ---- Bounded float32 NEON exact-rounding engine for 8-bit integer strict (u8/i8) ----
// 8-bit integers have 16 guard bits in float32 (>99.8% of 16-pixel blocks pass with zero fallback!).
bool is_byte_int_dtype(uint32_t dt) noexcept { return dt == SM_UINT8 || dt == SM_INT8; }

struct ByteIntPass {
    const Axis* axis = nullptr;
    std::vector<float> wf;
    float margin = 0.0f;
    float cval_f = 0.0f;
};

bool build_byte_int_pass(const Axis& axis, uint32_t src_dtype, ByteIntPass& out) {
    if (!std::isfinite(axis.norm) || axis.norm == 0.0) return false;
    double max_in = src_dtype == SM_INT8 ? 128.0 : 255.0;
    if (axis.constant()) {
        if (!std::isfinite(axis.pass->cval) || std::fabs(axis.pass->cval) > 65536.0) return false;
        if (static_cast<double>(static_cast<float>(axis.pass->cval)) != axis.pass->cval) return false;
        max_in = std::max(max_in, std::fabs(axis.pass->cval));
    }
    const size_t size = axis.taps.size;
    out.wf.resize(size + 4, 0.0f);
    double eps_w = 0.0;
    for (size_t j = 0; j < size; ++j) {
        const double wd = axis.taps.weights[j];
        if (!std::isfinite(wd)) return false;
        const float wf = static_cast<float>(wd);
        out.wf[j] = wf;
        eps_w += std::fabs(wd - static_cast<double>(wf));
    }
    const double max_out = axis.norm * max_in;
    if (max_out >= 1e7) return false;
    const double eps_d = (eps_w + (static_cast<double>(size) + 6.0) * 0x1p-24 * axis.norm) * max_in * 1.002 +
                         0x1p-21 * max_out + 0x1p-20;
    if (eps_d >= 0.02) return false; // only run when >96% of pixels pass with zero fallback
    out.axis = &axis;
    out.margin = std::nextafter(static_cast<float>(eps_d), std::numeric_limits<float>::infinity());
    out.cval_f = static_cast<float>(axis.pass->cval);
    return true;
}

template<class T>
SM_INLINE void load_byte_int_to_f32(const uint8_t* raw, float* dst, size_t n) noexcept {
    const T* in = reinterpret_cast<const T*>(raw);
    size_t i = 0;
    if constexpr (std::is_same_v<T, uint8_t>) {
        for (; i + 32 <= n; i += 32) {
            const auto p = cpu::stream_load<uint8x16_t>(in + i);
            const uint16x8_t a0 = vmovl_u8(vget_low_u8(p.a)), a1 = vmovl_high_u8(p.a);
            const uint16x8_t b0 = vmovl_u8(vget_low_u8(p.b)), b1 = vmovl_high_u8(p.b);
            vst1q_f32(dst + i,      vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0))));
            vst1q_f32(dst + i + 4,  vcvtq_f32_u32(vmovl_high_u16(a0)));
            vst1q_f32(dst + i + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(a1))));
            vst1q_f32(dst + i + 12, vcvtq_f32_u32(vmovl_high_u16(a1)));
            vst1q_f32(dst + i + 16, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b0))));
            vst1q_f32(dst + i + 20, vcvtq_f32_u32(vmovl_high_u16(b0)));
            vst1q_f32(dst + i + 24, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b1))));
            vst1q_f32(dst + i + 28, vcvtq_f32_u32(vmovl_high_u16(b1)));
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const auto p = cpu::stream_load<int8x16_t>(in + i);
            const int16x8_t a0 = vmovl_s8(vget_low_s8(p.a)), a1 = vmovl_high_s8(p.a);
            const int16x8_t b0 = vmovl_s8(vget_low_s8(p.b)), b1 = vmovl_high_s8(p.b);
            vst1q_f32(dst + i,      vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))));
            vst1q_f32(dst + i + 4,  vcvtq_f32_s32(vmovl_high_s16(a0)));
            vst1q_f32(dst + i + 8,  vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))));
            vst1q_f32(dst + i + 12, vcvtq_f32_s32(vmovl_high_s16(a1)));
            vst1q_f32(dst + i + 16, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))));
            vst1q_f32(dst + i + 20, vcvtq_f32_s32(vmovl_high_s16(b0)));
            vst1q_f32(dst + i + 24, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))));
            vst1q_f32(dst + i + 28, vcvtq_f32_s32(vmovl_high_s16(b1)));
        }
    }
    for (; i < n; ++i) dst[i] = static_cast<float>(in[i]);
}

template<class OutT>
SM_INLINE float32x4_t settle_byte_i32_to_f32(int32x4_t v) noexcept {
    if constexpr (std::is_signed_v<OutT>) return vcvtq_f32_s32(vshrq_n_s32(vshlq_n_s32(v, 24), 24));
    else return vcvtq_f32_u32(vandq_u32(vreinterpretq_u32_s32(v), vdupq_n_u32(0xffu)));
}

template<class OutT>
SM_INLINE void store_byte16(OutT* dst, int32x4_t v0, int32x4_t v1, int32x4_t v2, int32x4_t v3) noexcept {
    const int16x8_t lo = vuzp1q_s16(vreinterpretq_s16_s32(v0), vreinterpretq_s16_s32(v1));
    const int16x8_t hi = vuzp1q_s16(vreinterpretq_s16_s32(v2), vreinterpretq_s16_s32(v3));
    vst1q_u8(reinterpret_cast<uint8_t*>(dst), vuzp1q_u8(vreinterpretq_u8_s16(lo), vreinterpretq_u8_s16(hi)));
}

template<class OutT, bool ToTarget>
[[gnu::noinline]] void fix_byte_down_16(const Taps& taps, const float* const* win, size_t r_idx, size_t c_base,
                                        uint32x4_t b0, uint32x4_t b1, uint32x4_t b2, uint32x4_t b3,
                                        float* fdst, OutT* odst) noexcept {
    const uint32x4_t bad[4] = {b0, b1, b2, b3};
    for (size_t i = 0; i < 4; ++i) {
        if (vmaxvq_u32(bad[i]) == 0) continue;
        alignas(16) uint32_t mask[4];
        vst1q_u32(mask, bad[i]);
        for (size_t m = 0; m < 4; ++m) {
            if (!mask[m]) continue;
            const size_t col = c_base + 4 * i + m;
            const OutT ex = array::cast_double_ndimage<OutT>(
                correlate_scalar_exact(taps, [&](size_t j) { return static_cast<double>(win[j + r_idx][col]); }), false);
            if constexpr (ToTarget) odst[4 * i + m] = ex;
            else fdst[4 * i + m] = static_cast<float>(ex);
        }
    }
}

template<class OutT>
[[gnu::noinline]] void fix_byte_across_16(const Taps& taps, const float* x,
                                          uint32x4_t b0, uint32x4_t b1, uint32x4_t b2, uint32x4_t b3,
                                          OutT* dst) noexcept {
    const uint32x4_t bad[4] = {b0, b1, b2, b3};
    for (size_t i = 0; i < 4; ++i) {
        if (vmaxvq_u32(bad[i]) == 0) continue;
        alignas(16) uint32_t mask[4];
        vst1q_u32(mask, bad[i]);
        for (size_t m = 0; m < 4; ++m) {
            if (!mask[m]) continue;
            const size_t pos = 4 * i + m;
            dst[pos] = array::cast_double_ndimage<OutT>(
                correlate_scalar_exact(taps, [&](size_t j) { return static_cast<double>(x[pos + j]); }), false);
        }
    }
}

template<Symmetry Sym, bool ToTarget, class OutT>
void f32_down_two_t(const ByteIntPass& p, const float* const* win, size_t skip,
                    float* u_out, float* l_out, size_t n_rows, size_t count,
                    OutT* t_u, OutT* t_l) noexcept {
    const Taps& taps = p.axis->taps;
    const float* wf = p.wf.data();
    const size_t size = taps.size, half = taps.half;
    const float32x4_t vmargin = vdupq_n_f32(p.margin), vlim = vdupq_n_f32(1e7f);
    size_t done = 0;
    for (; done + 16 <= count; done += 16) {
        const size_t c = skip + done;
        float32x4_t s[4], t[4];
        if constexpr (Sym == Symmetry::none) {
            const float32x4_t wl = vdupq_n_f32(wf[size - 1]);
            for (size_t i = 0; i < 4; ++i) {
                s[i] = vmulq_f32(vld1q_f32(win[size - 1] + c + 4 * i), wl);
                t[i] = vmulq_f32(vld1q_f32(win[size] + c + 4 * i), wl);
            }
            if (size > 1) {
                float32x4_t b[4];
                for (size_t i = 0; i < 4; ++i) b[i] = vld1q_f32(win[0] + c + 4 * i);
                for (size_t j = 0; j + 1 < size; ++j) {
                    const float32x4_t wj = vdupq_n_f32(wf[j]);
                    const float* nxt = win[j + 1] + c;
                    for (size_t i = 0; i < 4; ++i) {
                        const float32x4_t nv = vld1q_f32(nxt + 4 * i);
                        s[i] = vfmaq_f32(s[i], b[i], wj);
                        t[i] = vfmaq_f32(t[i], nv, wj);
                        b[i] = nv;
                    }
                }
            }
        } else {
            const float32x4_t wc = vdupq_n_f32(wf[half]);
            for (size_t i = 0; i < 4; ++i) {
                s[i] = vmulq_f32(vld1q_f32(win[half] + c + 4 * i), wc);
                t[i] = vmulq_f32(vld1q_f32(win[half + 1] + c + 4 * i), wc);
            }
            float32x4_t b[4], a[4];
            for (size_t i = 0; i < 4; ++i) {
                b[i] = vld1q_f32(win[0] + c + 4 * i);
                a[i] = vld1q_f32(win[2 * half + 1] + c + 4 * i);
            }
            size_t k = 0;
            const auto kstep = [&]<int L>(size_t kk, float32x4_t wv) SM_INLINE_LAMBDA {
                const float *pl = win[kk + 1] + c, *pu = win[2 * half - kk] + c;
                for (size_t i = 0; i < 4; ++i) {
                    const float32x4_t nb = vld1q_f32(pl + 4 * i), na = vld1q_f32(pu + 4 * i);
                    if constexpr (Sym == Symmetry::odd) {
                        s[i] = vfmaq_laneq_f32(s[i], vsubq_f32(b[i], na), wv, L);
                        t[i] = vfmaq_laneq_f32(t[i], vsubq_f32(nb, a[i]), wv, L);
                    } else {
                        s[i] = vfmaq_laneq_f32(s[i], vaddq_f32(b[i], na), wv, L);
                        t[i] = vfmaq_laneq_f32(t[i], vaddq_f32(nb, a[i]), wv, L);
                    }
                    b[i] = nb; a[i] = na;
                }
            };
            for (; k + 4 <= half; k += 4) {
                const float32x4_t wv = vld1q_f32(wf + k);
                kstep.template operator()<0>(k, wv);
                kstep.template operator()<1>(k + 1, wv);
                kstep.template operator()<2>(k + 2, wv);
                kstep.template operator()<3>(k + 3, wv);
            }
            for (; k < half; ++k) {
                const float32x4_t wv = vdupq_n_f32(wf[k]);
                kstep.template operator()<0>(k, wv);
            }
        }
        const auto finish16 = [&](const float32x4_t* v, size_t r_idx, float* fdst, OutT* odst) SM_INLINE_LAMBDA {
            int32x4_t lo[4];
            uint32x4_t bad[4];
            for (size_t i = 0; i < 4; ++i) {
                lo[i] = vcvtq_s32_f32(vsubq_f32(v[i], vmargin));
                const int32x4_t hi = vcvtq_s32_f32(vaddq_f32(v[i], vmargin));
                bad[i] = vorrq_u32(vmvnq_u32(vceqq_s32(lo[i], hi)), vcgtq_f32(vabsq_f32(v[i]), vlim));
            }
            if constexpr (ToTarget) store_byte16<OutT>(odst + done, lo[0], lo[1], lo[2], lo[3]);
            else for (size_t i = 0; i < 4; ++i) vst1q_f32(fdst + done + 4 * i, settle_byte_i32_to_f32<OutT>(lo[i]));
            const uint32x4_t bad_all = vorrq_u32(vorrq_u32(bad[0], bad[1]), vorrq_u32(bad[2], bad[3]));
            if (vmaxvq_u32(bad_all) != 0) [[unlikely]]
                fix_byte_down_16<OutT, ToTarget>(taps, win, r_idx, c, bad[0], bad[1], bad[2], bad[3],
                                                 fdst ? fdst + done : nullptr, odst ? odst + done : nullptr);
        };
        finish16(s, 0, u_out, t_u);
        if (n_rows == 2) finish16(t, 1, l_out, t_l);
    }
    for (; done < count; ++done) {
        const size_t col = skip + done;
        const OutT vu = array::cast_double_ndimage<OutT>(
            correlate_scalar_exact(taps, [&](size_t j) { return static_cast<double>(win[j][col]); }), false);
        if constexpr (ToTarget) t_u[done] = vu; else u_out[done] = static_cast<float>(vu);
        if (n_rows == 2) {
            const OutT vl = array::cast_double_ndimage<OutT>(
                correlate_scalar_exact(taps, [&](size_t j) { return static_cast<double>(win[j + 1][col]); }), false);
            if constexpr (ToTarget) t_l[done] = vl; else l_out[done] = static_cast<float>(vl);
        }
    }
}

// 16-wide across kernel using vextq_f32 register sliding (3.5x fewer vector loads!) + noinline cold fallback.
template<Symmetry Sym, class OutT>
void f32_across_t(const ByteIntPass& p, const float* x, OutT* dst, size_t count) noexcept {
    const Taps& taps = p.axis->taps;
    const float* wf = p.wf.data();
    const size_t size = taps.size, half = taps.half;
    const float32x4_t vmargin = vdupq_n_f32(p.margin), vlim = vdupq_n_f32(1e7f);
    size_t done = 0;
    for (; done + 16 <= count; done += 16) {
        float32x4_t s[4];
        if constexpr (Sym == Symmetry::none) {
            const float32x4_t wl = vdupq_n_f32(wf[size - 1]);
            for (size_t i = 0; i < 4; ++i) s[i] = vmulq_f32(vld1q_f32(x + done + size - 1 + 4 * i), wl);
            size_t j = 0;
            for (; j + 4 < size; j += 4) {
                const float32x4_t wv = vld1q_f32(wf + j);
                const float* p0 = x + done + j;
                float32x4_t v0 = vld1q_f32(p0), v1 = vld1q_f32(p0 + 4), v2 = vld1q_f32(p0 + 8),
                            v3 = vld1q_f32(p0 + 12), v4 = vld1q_f32(p0 + 16);
                s[0] = vfmaq_laneq_f32(s[0], v0, wv, 0);
                s[1] = vfmaq_laneq_f32(s[1], v1, wv, 0);
                s[2] = vfmaq_laneq_f32(s[2], v2, wv, 0);
                s[3] = vfmaq_laneq_f32(s[3], v3, wv, 0);
                s[0] = vfmaq_laneq_f32(s[0], vextq_f32(v0, v1, 1), wv, 1);
                s[1] = vfmaq_laneq_f32(s[1], vextq_f32(v1, v2, 1), wv, 1);
                s[2] = vfmaq_laneq_f32(s[2], vextq_f32(v2, v3, 1), wv, 1);
                s[3] = vfmaq_laneq_f32(s[3], vextq_f32(v3, v4, 1), wv, 1);
                s[0] = vfmaq_laneq_f32(s[0], vextq_f32(v0, v1, 2), wv, 2);
                s[1] = vfmaq_laneq_f32(s[1], vextq_f32(v1, v2, 2), wv, 2);
                s[2] = vfmaq_laneq_f32(s[2], vextq_f32(v2, v3, 2), wv, 2);
                s[3] = vfmaq_laneq_f32(s[3], vextq_f32(v3, v4, 2), wv, 2);
                s[0] = vfmaq_laneq_f32(s[0], vextq_f32(v0, v1, 3), wv, 3);
                s[1] = vfmaq_laneq_f32(s[1], vextq_f32(v1, v2, 3), wv, 3);
                s[2] = vfmaq_laneq_f32(s[2], vextq_f32(v2, v3, 3), wv, 3);
                s[3] = vfmaq_laneq_f32(s[3], vextq_f32(v3, v4, 3), wv, 3);
            }
            for (; j + 1 < size; ++j) {
                const float32x4_t wj = vdupq_n_f32(wf[j]);
                for (size_t i = 0; i < 4; ++i) s[i] = vfmaq_f32(s[i], vld1q_f32(x + done + j + 4 * i), wj);
            }
        } else {
            const float32x4_t wc = vdupq_n_f32(wf[half]);
            for (size_t i = 0; i < 4; ++i) s[i] = vmulq_f32(vld1q_f32(x + done + half + 4 * i), wc);
            const auto fp = [](float32x4_t lo, float32x4_t hi) SM_INLINE_LAMBDA {
                if constexpr (Sym == Symmetry::odd) return vsubq_f32(lo, hi);
                else return vaddq_f32(lo, hi);
            };
            size_t k = 0;
            for (; k + 4 <= half; k += 4) {
                const float32x4_t wv = vld1q_f32(wf + k);
                const float *pa = x + done + k, *pb = x + done + 2 * half - k - 3;
                const float32x4_t a0 = vld1q_f32(pa), a1 = vld1q_f32(pa + 4), a2 = vld1q_f32(pa + 8),
                                  a3 = vld1q_f32(pa + 12), a4 = vld1q_f32(pa + 16);
                const float32x4_t b0 = vld1q_f32(pb), b1 = vld1q_f32(pb + 4), b2 = vld1q_f32(pb + 8),
                                  b3 = vld1q_f32(pb + 12), b4 = vld1q_f32(pb + 16);
                // lane 0: a[0..3] with b+3 = vext(b[i], b[i+1], 3)
                s[0] = vfmaq_laneq_f32(s[0], fp(a0, vextq_f32(b0, b1, 3)), wv, 0);
                s[1] = vfmaq_laneq_f32(s[1], fp(a1, vextq_f32(b1, b2, 3)), wv, 0);
                s[2] = vfmaq_laneq_f32(s[2], fp(a2, vextq_f32(b2, b3, 3)), wv, 0);
                s[3] = vfmaq_laneq_f32(s[3], fp(a3, vextq_f32(b3, b4, 3)), wv, 0);
                // lane 1: a+1 with b+2
                s[0] = vfmaq_laneq_f32(s[0], fp(vextq_f32(a0, a1, 1), vextq_f32(b0, b1, 2)), wv, 1);
                s[1] = vfmaq_laneq_f32(s[1], fp(vextq_f32(a1, a2, 1), vextq_f32(b1, b2, 2)), wv, 1);
                s[2] = vfmaq_laneq_f32(s[2], fp(vextq_f32(a2, a3, 1), vextq_f32(b2, b3, 2)), wv, 1);
                s[3] = vfmaq_laneq_f32(s[3], fp(vextq_f32(a3, a4, 1), vextq_f32(b3, b4, 2)), wv, 1);
                // lane 2: a+2 with b+1
                s[0] = vfmaq_laneq_f32(s[0], fp(vextq_f32(a0, a1, 2), vextq_f32(b0, b1, 1)), wv, 2);
                s[1] = vfmaq_laneq_f32(s[1], fp(vextq_f32(a1, a2, 2), vextq_f32(b1, b2, 1)), wv, 2);
                s[2] = vfmaq_laneq_f32(s[2], fp(vextq_f32(a2, a3, 2), vextq_f32(b2, b3, 1)), wv, 2);
                s[3] = vfmaq_laneq_f32(s[3], fp(vextq_f32(a3, a4, 2), vextq_f32(b3, b4, 1)), wv, 2);
                // lane 3: a+3 with b+0
                s[0] = vfmaq_laneq_f32(s[0], fp(vextq_f32(a0, a1, 3), b0), wv, 3);
                s[1] = vfmaq_laneq_f32(s[1], fp(vextq_f32(a1, a2, 3), b1), wv, 3);
                s[2] = vfmaq_laneq_f32(s[2], fp(vextq_f32(a2, a3, 3), b2), wv, 3);
                s[3] = vfmaq_laneq_f32(s[3], fp(vextq_f32(a3, a4, 3), b3), wv, 3);
            }
            for (; k < half; ++k) {
                const float32x4_t wk = vdupq_n_f32(wf[k]);
                const float *a = x + done + k, *b = x + done + 2 * half - k;
                for (size_t i = 0; i < 4; ++i) s[i] = vfmaq_f32(s[i], fp(vld1q_f32(a + 4 * i), vld1q_f32(b + 4 * i)), wk);
            }
        }
        int32x4_t lo[4];
        uint32x4_t bad[4];
        for (size_t i = 0; i < 4; ++i) {
            lo[i] = vcvtq_s32_f32(vsubq_f32(s[i], vmargin));
            const int32x4_t hi = vcvtq_s32_f32(vaddq_f32(s[i], vmargin));
            bad[i] = vorrq_u32(vmvnq_u32(vceqq_s32(lo[i], hi)), vcgtq_f32(vabsq_f32(s[i]), vlim));
        }
        store_byte16<OutT>(dst + done, lo[0], lo[1], lo[2], lo[3]);
        const uint32x4_t bad_all = vorrq_u32(vorrq_u32(bad[0], bad[1]), vorrq_u32(bad[2], bad[3]));
        if (vmaxvq_u32(bad_all) != 0) [[unlikely]]
            fix_byte_across_16<OutT>(taps, x + done, bad[0], bad[1], bad[2], bad[3], dst + done);
    }
    for (; done < count; ++done) {
        dst[done] = array::cast_double_ndimage<OutT>(
            correlate_scalar_exact(taps, [&](size_t j) { return static_cast<double>(x[done + j]); }), false);
    }
}

template<class InT, class OutT>
void run_byte_int_f32_impl(const Stage& st, const ByteIntPass& down_p, const ByteIntPass& across_p) {
    const bool has_down = down_p.axis != nullptr;
    const bool has_across = across_p.axis != nullptr;
    const Layout& layout = st.layout;
    const size_t ring_rows = has_down ? down_p.axis->taps.size + 1 : 0;
    const int64_t before = has_across ? across_p.axis->before : 0;
    const int64_t after = has_across ? across_p.axis->after : 0;
    const bool overlap = has_down && has_across;

    using DownFn = void (*)(const ByteIntPass&, const float* const*, size_t, float*, float*, size_t, size_t, OutT*, OutT*) noexcept;
    using AcrossFn = void (*)(const ByteIntPass&, const float*, OutT*, size_t) noexcept;
    DownFn f32_down_two = nullptr;
    if (has_down) {
        const Symmetry sd = down_p.axis->taps.symmetry;
        if (!has_across)
            f32_down_two = sd == Symmetry::even ? &f32_down_two_t<Symmetry::even, true, OutT>
                         : sd == Symmetry::odd  ? &f32_down_two_t<Symmetry::odd, true, OutT>
                                                : &f32_down_two_t<Symmetry::none, true, OutT>;
        else
            f32_down_two = sd == Symmetry::even ? &f32_down_two_t<Symmetry::even, false, OutT>
                         : sd == Symmetry::odd  ? &f32_down_two_t<Symmetry::odd, false, OutT>
                                                : &f32_down_two_t<Symmetry::none, false, OutT>;
    }
    AcrossFn f32_across = nullptr;
    if (has_across) {
        const Symmetry sa = across_p.axis->taps.symmetry;
        f32_across = sa == Symmetry::even ? &f32_across_t<Symmetry::even, OutT>
                   : sa == Symmetry::odd  ? &f32_across_t<Symmetry::odd, OutT>
                                          : &f32_across_t<Symmetry::none, OutT>;
    }

    std::vector<int64_t> cuts = {0};
    if (has_down) {
        constexpr int64_t ring_bytes = 96 << 10;
        const int64_t max_pitch = ring_bytes / static_cast<int64_t>(4 * ring_rows);
        const int64_t halo = overlap ? before + after : 0;
        const int64_t fit = (max_pitch - halo) & ~int64_t{15};
        const int64_t tile = std::clamp<int64_t>(fit, 128, 2048);
        int64_t next = overlap ? std::max<int64_t>(32, (tile - halo) & ~int64_t{15}) : tile;
        for (; next + 16 < layout.columns; next += tile) cuts.push_back(next);
    } else {
        for (int64_t next = 4096; next + 1024 < layout.columns; next += 4096) cuts.push_back(next);
    }
    cuts.push_back(layout.columns);
    int64_t widest = 0;
    for (size_t k = 0; k + 1 < cuts.size(); ++k) widest = std::max(widest, cuts[k + 1] - cuts[k]);
    size_t pitch = static_cast<size_t>(((widest + (overlap ? before + after : 0) + 15) & ~int64_t{15}) + 16);
    if (pitch % 512 == 0) pitch += 16;
    const int64_t keep = overlap ? before + after : 1;
    const int64_t max_run = overlap ? std::clamp<int64_t>((int64_t{1} << 16) / keep, 64, 1024) : layout.rows;
    const int64_t prefetch_rows = cpu::rows_ahead(widest * static_cast<int64_t>(sizeof(InT)));

    const uint64_t num_secs = st.sec_end - st.sec_begin;
    const int64_t num_rows = st.row_end - st.row_begin;
    const uint64_t ops_per = (has_down ? (down_p.axis->taps.symmetry == Symmetry::none ? down_p.axis->taps.size : down_p.axis->taps.half + 1) : 0) +
                             (has_across ? (across_p.axis->taps.symmetry == Symmetry::none ? across_p.axis->taps.size : across_p.axis->taps.half + 1) : 0);
    uint64_t work = 0;
    if (sm_checked_mul(num_secs * static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(layout.columns), ops_per, &work) != SM_OK)
        work = UINT64_MAX;
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(work / (uint64_t{1} << 17), 1, parallel::hardware_lanes()));
    cpu::Grid grid;
    grid.sections = num_secs;
    grid.rows = static_cast<uint64_t>(num_rows);
    grid.tiles = cuts.size() - 1;
    grid.columns = layout.columns;
    grid.overlap = overlap ? keep : 0;
    grid.operations = 2 * ops_per;
    grid.neighbours = has_down;
    cpu::Schedule schedule(grid, lanes);

    parallel::run_lanes(lanes, [&](unsigned) {
        const size_t bpitch = static_cast<size_t>(((widest + before + after + 31) & ~int64_t{15}) + 16);
        const size_t ring_d = (ring_rows * pitch + 1) / 2;
        const size_t bw_d = (2 * bpitch + 1) / 2;
        const size_t cy_d = overlap ? (static_cast<size_t>(keep * max_run) + 1) / 2 : 0;
        cpu::Workspace ws(cpu::Workspace::room(ring_d) + cpu::Workspace::room(bw_d) + cpu::Workspace::room(cy_d));
        float* ring = reinterpret_cast<float*>(ws.carve(ring_d));
        float* between = reinterpret_cast<float*>(ws.carve(bw_d));
        float* carry = overlap ? reinterpret_cast<float*>(ws.carve(cy_d)) : nullptr;
        std::vector<const float*> table(2 * ring_rows);
        for (size_t i = 0; i < table.size(); ++i) table[i] = ring + (i % ring_rows) * pitch;

        const auto load_cols = [&](const uint8_t* row, int64_t from, int64_t to, float* vals) {
            const int64_t cols = layout.columns;
            const int64_t b = std::max<int64_t>(from, 0), e = std::max(b, std::min(to, cols));
            if (b < e) load_byte_int_to_f32<InT>(row + static_cast<size_t>(b), vals + (b - from), static_cast<size_t>(e - b));
            const auto outside = [&](int64_t pos, int64_t src_c) {
                float& dst_v = vals[pos - from];
                if (src_c >= b && src_c < e) { dst_v = vals[src_c - from]; return; }
                if (src_c < 0) dst_v = across_p.cval_f;
                else dst_v = static_cast<float>(reinterpret_cast<const InT*>(row)[src_c]);
            };
            for (int64_t p = from; p < std::min<int64_t>(to, 0); ++p) outside(p, st.left_of_rows[static_cast<size_t>(-1 - p)]);
            for (int64_t p = std::max(from, cols); p < to; ++p) outside(p, st.right_of_rows[static_cast<size_t>(p - cols)]);
        };

        for (cpu::Schedule::Block block; schedule.next(block);) {
            for (uint64_t begin = block.begin; begin < block.end;) {
                const uint64_t section = st.sec_begin + begin / grid.rows;
                const int64_t rel_y0 = static_cast<int64_t>(begin % grid.rows);
                const int64_t rel_y1 = static_cast<int64_t>(std::min({begin % grid.rows + (block.end - begin), grid.rows,
                                                                      begin % grid.rows + static_cast<uint64_t>(max_run)}));
                const int64_t y0 = st.row_begin + rel_y0;
                const int64_t y1 = st.row_begin + rel_y1;
                const uint8_t* src_sec = st.source + layout.offset(section - st.src_sec_base);
                auto* dst_sec = reinterpret_cast<OutT*>(st.target) + layout.offset(section - st.dst_sec_base);

                if (!has_down) {
                    for (int64_t y = y0; y < y1; ++y) {
                        const uint8_t* row = src_sec + static_cast<uint64_t>(y) * layout.stride;
                        for (size_t k = block.k0; k < block.k1; ++k) {
                            const int64_t o0 = cuts[k], o1 = cuts[k + 1];
                            load_cols(row, o0 - before, o1 + after, between);
                            f32_across(across_p, between, dst_sec + static_cast<uint64_t>(y - st.dst_row_base) * layout.stride + o0,
                                       static_cast<size_t>(o1 - o0));
                        }
                    }
                } else {
                    const Axis& down = *down_p.axis;
                    for (size_t k = block.k0; k < block.k1; ++k) {
                        const bool first = k == block.k0;
                        const int64_t o0 = cuts[k], o1 = cuts[k + 1];
                        const int64_t p0 = o0 + after, p1 = o1 + after;
                        const int64_t lo = overlap ? (first ? o0 - before : p0) : o0;
                        const int64_t hi = overlap ? p1 : o1;
                        const size_t wload = static_cast<size_t>(hi - lo);
                        const int64_t ahead = std::max<int64_t>(lo, 0), ahead_end = std::min(hi, layout.columns);
                        const auto fill = [&](int64_t pos, float* sl) {
                            const int64_t ry = down.source(pos);
                            if (ry < 0) { std::fill_n(sl, wload, down_p.cval_f); return; }
                            const uint8_t* row = src_sec + static_cast<uint64_t>(ry) * layout.stride;
                            if (ry + prefetch_rows < down.length && ahead < ahead_end)
                                prefetch_l2(src_sec + static_cast<uint64_t>(ry + prefetch_rows) * layout.stride + static_cast<uint64_t>(ahead),
                                            static_cast<size_t>(ahead_end - ahead));
                            if (overlap) load_cols(row, lo, hi, sl);
                            else load_byte_int_to_f32<InT>(row + static_cast<size_t>(lo), sl, wload);
                        };
                        const size_t kept_r = ring_rows - 2;
                        for (size_t i = 0; i < kept_r; ++i) fill(y0 - down.before + static_cast<int64_t>(i), ring + i * pitch);
                        size_t head = kept_r;
                        for (int64_t y = y0; y < y1; y += 2) {
                            const size_t n = y + 1 < y1 ? 2 : 1;
                            for (size_t i = 0; i < 2; ++i) {
                                fill(y + down.after + static_cast<int64_t>(i), ring + head * pitch);
                                head = head + 1 == ring_rows ? 0 : head + 1;
                            }
                            const float* const* win = table.data() + head;
                            OutT* out0 = dst_sec + static_cast<uint64_t>(y - st.dst_row_base) * layout.stride + o0;
                            OutT* out1 = n == 2 ? dst_sec + static_cast<uint64_t>(y + 1 - st.dst_row_base) * layout.stride + o0 : nullptr;
                            if (!has_across) {
                                f32_down_two(down_p, win, 0, nullptr, nullptr, n, static_cast<size_t>(o1 - o0), out0, out1);
                            } else {
                                float* bw[2] = {between, between + bpitch};
                                float* cy[2] = {carry + (y - y0) * keep, carry + (y - y0 + 1) * keep};
                                if (!first)
                                    for (size_t r = 0; r < n; ++r) std::memcpy(bw[r], cy[r], static_cast<size_t>(keep) * sizeof(float));
                                const int64_t base = o0 - before;
                                const int64_t from = first ? base : p0;
                                const size_t at = static_cast<size_t>(from - base);
                                const size_t skip = static_cast<size_t>(from - lo);
                                const size_t added = static_cast<size_t>(p1 - from);
                                f32_down_two(down_p, win, skip, bw[0] + at, bw[1] + at, n, added, nullptr, nullptr);
                                for (size_t r = 0; r < n; ++r) {
                                    float* vals = bw[r];
                                    if (across_p.axis->constant()) {
                                        if (from < 0) std::fill(vals, vals - from, across_p.cval_f);
                                        if (p1 > layout.columns)
                                            std::fill(vals + (std::max(from, layout.columns) - base), vals + (p1 - base), across_p.cval_f);
                                    }
                                    if (k + 1 < block.k1) std::memcpy(cy[r], vals + (p1 - keep - base), static_cast<size_t>(keep) * sizeof(float));
                                    f32_across(across_p, vals, r == 0 ? out0 : out1, static_cast<size_t>(o1 - o0));
                                }
                            }
                        }
                    }
                }
                begin += static_cast<uint64_t>(y1 - y0);
            }
        }
    });
}

bool try_run_byte_int_f32(const Stage& st, uint32_t in_dtype, uint32_t out_dtype) {
    if (!is_byte_int_dtype(in_dtype) || !is_byte_int_dtype(out_dtype)) return false;
    if (st.chains.size() != 1 || st.combine[0] != Combine::write || st.lines) return false;
    const Chain& chain = st.chains[0];
    if (chain.across_first) return false;
    if (chain.has_across && chain.across.taps.spacing != 1) return false;
    ByteIntPass down_p, across_p;
    if (chain.has_down && !build_byte_int_pass(chain.down, in_dtype, down_p)) return false;
    if (chain.has_across && !build_byte_int_pass(chain.across, chain.has_down ? out_dtype : in_dtype, across_p))
        return false;
    if (in_dtype == SM_UINT8 && out_dtype == SM_UINT8) run_byte_int_f32_impl<uint8_t, uint8_t>(st, down_p, across_p);
    else if (in_dtype == SM_UINT8 && out_dtype == SM_INT8) run_byte_int_f32_impl<uint8_t, int8_t>(st, down_p, across_p);
    else if (in_dtype == SM_INT8 && out_dtype == SM_UINT8) run_byte_int_f32_impl<int8_t, uint8_t>(st, down_p, across_p);
    else run_byte_int_f32_impl<int8_t, int8_t>(st, down_p, across_p);
    return true;
}

class Lane {
public:
    explicit Lane(const Stage& stage);
    void run(uint64_t section, int64_t y0, int64_t y1, size_t k0, size_t k1) {
        source_ = st_.source + st_.layout.offset(section - st_.src_sec_base) * st_.in.size;
        target_ = st_.target + st_.layout.offset(section - st_.dst_sec_base) * st_.out.size;
        if (st_.lines) short_lines(y0, y1);
        else if (!st_.down) across_only(y0, y1, k0, k1);
        else if (st_.chains.size() == 1 && (!st_.across || st_.chains[0].across_first)) ring_then_down(y0, y1, k0, k1);
        else down_then_across(y0, y1, k0, k1);
    }

private:
    void down_then_across(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void ring_then_down(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void across_only(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void short_lines(int64_t y0, int64_t y1);

    const uint8_t* source_row(int64_t y) const noexcept {
        return source_ + static_cast<uint64_t>(y) * st_.layout.stride * st_.in.size;
    }
    uint8_t* target_at(int64_t y, int64_t x) const noexcept {
        return target_ + (static_cast<uint64_t>(y - st_.dst_row_base) * st_.layout.stride + static_cast<uint64_t>(x)) * st_.out.size;
    }
    double load_inside(const uint8_t* source, double* values, size_t count) const {
        if (st_.bounded && st_.fixed_peak == 0.0) return cpu::load_floats_bounded(source, values, count);
        st_.in.load(source, values, count);
        return st_.fixed_peak;
    }
    double load_columns(const uint8_t* row, int64_t from, int64_t to, double* values) const;
    double across_row(const Chain&, const uint8_t* row, int64_t from, int64_t to, double* values);
    void last_line(const Chain&, const double* x, uint8_t* out, int64_t count, size_t chain, size_t row, double peak,
                   Along);
    void last_down(const Chain&, size_t first, uint8_t* const* out, size_t n, int64_t count, size_t chain,
                   const Fresh*, double peak);
    void finish(uint8_t* out, int64_t count, size_t row);

    double* slot(size_t i) const noexcept { return ring_ + i * st_.pitch; }
    template<class Fill>
    void ring_begin(int64_t y, Fill&& fill) {
        const size_t kept = st_.ring_rows - 2;
        for (size_t i = 0; i < kept; ++i) peaks_[i] = fill(y - st_.down->before + static_cast<int64_t>(i), slot(i), false);
        head_ = kept;
    }
    template<class Fill>
    bool ring_step(int64_t y, size_t n, int64_t lo, size_t fresh_begin, size_t fresh_end, Fill&& fill) {
        const Axis& down = *st_.down;
        const int64_t entering[2] = {y + down.after, y + down.after + 1};
        const int64_t from[2] = {down.source(entering[0]), down.source(entering[1])};
        const bool fresh = n == 2 && fresh_begin < fresh_end && from[0] >= 0 && from[1] >= 0;
        for (size_t i = 0; i < 2; ++i) {
            double* row = slot(head_);
            peaks_[head_] = fill(entering[i], row, fresh);
            if (fresh) {
                fresh_.source[i] = reinterpret_cast<const double*>(source_row(from[i])) + lo;
                fresh_.slot[i] = row;
            }
            head_ = head_ + 1 == st_.ring_rows ? 0 : head_ + 1;
        }
        return fresh;
    }
    const double* const* window() const noexcept { return table_ + head_; }
    double ring_peak() const noexcept { return st_.bounded ? *std::max_element(peaks_.begin(), peaks_.end()) : 0; }
    double* values(size_t chain, size_t row) const noexcept { return values_ + (2 * chain + row) * values_pitch_; }

    const Stage& st_;
    std::unique_ptr<cpu::Workspace> workspace_;
    const uint8_t* source_ = nullptr;
    uint8_t* target_ = nullptr;
    double* ring_ = nullptr;
    const double** table_ = nullptr;
    size_t head_ = 0;
    Fresh fresh_;
    double* values_ = nullptr;
    size_t values_pitch_ = 0;
    double* between_ = nullptr;
    size_t between_pitch_ = 0;
    double* line_ = nullptr;
    std::vector<double*> carry_;
    std::vector<double> peaks_;
    std::vector<double> carry_peaks_;
};

Lane::Lane(const Stage& stage)
    : st_(stage), peaks_(st_.ring_rows),
      carry_peaks_(st_.bounded ? static_cast<size_t>(st_.max_run / 2 + 1) * st_.chains.size() : 0) {
    const size_t reach = static_cast<size_t>(st_.before + st_.after);
    const size_t widest = static_cast<size_t>(up8(st_.widest)) + 8;
    values_pitch_ = widest;
    between_pitch_ = static_cast<size_t>(up8(static_cast<int64_t>(widest + reach))) + 8;
    const size_t chains = st_.chains.size();
    const size_t ring = st_.ring_rows * st_.pitch;
    const size_t values = 2 * chains * values_pitch_;
    const size_t between = 2 * chains * between_pitch_;
    const Axis* const lines = st_.lines ? st_.across : nullptr;
    const size_t line_entries = lines ? static_cast<size_t>(lines->pass->length) + lines->taps.size : 0;
    const size_t entries = lines ? lines->taps.spacing * line_entries : 2 * st_.ring_rows;
    using cpu::Workspace;
    size_t total = Workspace::room(ring) + Workspace::room(values) + Workspace::room(between) +
                   Workspace::room(between_pitch_) + Workspace::room(entries);
    for (const Chain& chain : st_.chains) total += Workspace::room(static_cast<size_t>(chain.keep * st_.max_run));
    workspace_ = std::make_unique<Workspace>(total);
    ring_ = workspace_->carve(ring);
    values_ = workspace_->carve(values);
    between_ = workspace_->carve(between);
    line_ = workspace_->carve(between_pitch_);
    for (const Chain& chain : st_.chains)
        carry_.push_back(workspace_->carve(static_cast<size_t>(chain.keep * st_.max_run)));
    table_ = reinterpret_cast<const double**>(workspace_->carve(entries));
    if (lines) {
        std::fill_n(slot(st_.ring_rows - 1), st_.pitch, lines->pass->cval);
        for (size_t i = 0; i < entries; ++i) {
            const size_t line = i / line_entries, position = i % line_entries;
            const int64_t from = lines->source(static_cast<int64_t>(position * lines->taps.spacing + line) - lines->before);
            table_[i] = slot(from < 0 ? st_.ring_rows - 1 : static_cast<size_t>(from));
        }
        return;
    }
    for (size_t i = 0; i < entries; ++i) table_[i] = ring_ + i % st_.ring_rows * st_.pitch;
}

double Lane::load_columns(const uint8_t* row, int64_t from, int64_t to, double* values) const {
    const int64_t columns = st_.layout.columns;
    const size_t width = st_.in.size;
    const int64_t begin = std::max<int64_t>(from, 0), end = std::max(begin, std::min(to, columns));
    double peak = 0;
    if (begin < end)
        peak = load_inside(row + static_cast<size_t>(begin) * width, values + (begin - from), static_cast<size_t>(end - begin));
    const auto outside = [&](int64_t position, int64_t source) {
        double& value = values[position - from];
        if (source >= begin && source < end) {
            value = values[source - from];
            return;
        }
        if (source < 0) value = st_.across->pass->cval;
        else st_.in.load(row + static_cast<size_t>(source) * width, &value, 1);
        peak = std::max(peak, magnitude(value));
    };
    for (int64_t p = from; p < std::min<int64_t>(to, 0); ++p) outside(p, st_.left_of_rows[static_cast<size_t>(-1 - p)]);
    for (int64_t p = std::max(from, columns); p < to; ++p) outside(p, st_.right_of_rows[static_cast<size_t>(p - columns)]);
    return st_.bounded ? peak : 0;
}

double Lane::across_row(const Chain& chain, const uint8_t* row, int64_t from, int64_t to, double* values) {
    const Axis& across = chain.across;
    const size_t count = static_cast<size_t>(up8(to - from));
    const double* x = line_;
    double peak = 0;
    if (st_.doubles_in && from >= across.before && to + across.after <= st_.layout.columns && (to - from) % 8 == 0)
        x = reinterpret_cast<const double*>(row) + (from - across.before);
    else peak = load_columns(row, from - across.before, to + across.after, line_);
    const Taps taps = bounded_taps(across, peak);
    (taps.slack > 0 ? chain.middle.line_bounded : chain.middle.line)(taps, x, values, count, Along::nothing(x));
    if (st_.out.settle && !st_.middle_settled) st_.out.settle(values, count);
    return across.norm * peak;
}

void Lane::last_line(const Chain& chain, const double* x, uint8_t* out, int64_t count, size_t index, size_t row,
                     double peak, Along along) {
    const Taps taps = bounded_taps(chain.across, peak);
    const Line line = taps.slack > 0 ? chain.last.line_bounded : chain.last.line;
    if (!st_.direct) {
        line(taps, x, values(index, row), static_cast<size_t>(up8(count)), along);
        return;
    }
    const int64_t whole = count & ~int64_t{7};
    if (whole) line(taps, x, out, static_cast<size_t>(whole), along);
    if (whole < count) {
        alignas(16) double tail[8];
        line(taps, x + whole, tail, 8, Along::nothing(x));
        std::memcpy(out + static_cast<size_t>(whole) * st_.out.size, tail,
                    static_cast<size_t>(count - whole) * st_.out.size);
    }
}

void Lane::last_down(const Chain& chain, size_t first, uint8_t* const* out, size_t n, int64_t count, size_t index,
                     const Fresh* fresh, double peak) {
    const Taps taps = bounded_taps(chain.down, peak);
    const TwoRows two = taps.slack > 0 ? chain.last.two_bounded : chain.last.two;
    const auto kernel = [&](size_t column, void* upper, void* lower, size_t length, const Fresh* refill) {
        if (n != 2) chain.last.one(taps, window(), column, upper, length);
        else (refill ? chain.last.two_fresh : two)(taps, window(), column, upper, lower, length, refill);
    };
    const size_t whole = static_cast<size_t>(count & ~int64_t{7}), rest = static_cast<size_t>(count) - whole;
    uint8_t *upper = out[0], *lower = out[1];
    size_t width = st_.out.size;
    if (!st_.direct) {
        upper = reinterpret_cast<uint8_t*>(values(index, 0));
        lower = reinterpret_cast<uint8_t*>(values(index, 1));
        width = sizeof(double);
    }
    if (whole) kernel(first, upper, lower, whole, fresh);
    if (rest) {
        alignas(16) double tail[2][8];
        kernel(first + whole, tail[0], tail[1], 8, nullptr);
        std::memcpy(upper + whole * width, tail[0], rest * width);
        if (n == 2) std::memcpy(lower + whole * width, tail[1], rest * width);
    }
}

void Lane::finish(uint8_t* out, int64_t count, size_t row) {
    if (st_.direct) return;
    const size_t chains = st_.chains.size();
    const size_t n = static_cast<size_t>(count);
    if (chains == 1 && st_.combine[0] == Combine::write && !st_.stream) {
        st_.out.store(values(0, row), out, n);
        return;
    }
    const double* sources[most_chains];
    for (size_t c = 0; c < chains; ++c) sources[c] = values(c, row);
    if (st_.combine_rows) st_.combine_rows(st_.combine.data(), sources, chains, out, n, st_.stream);
    else
        for (size_t c = 0; c < chains; ++c) store_combined(st_.out_dtype, st_.combine[c], sources[c], out, n);
}

void Lane::down_then_across(int64_t y0, int64_t y1, size_t k0, size_t k1) {
    const Axis& down = *st_.down;
    const int64_t columns = st_.layout.columns;
    for (size_t k = k0; k < k1; ++k) {
        const bool first = k == k0;
        const int64_t o0 = st_.cuts[k], o1 = st_.cuts[k + 1];
        const int64_t p0 = o0 + st_.after, p1 = o1 + st_.after;
        const int64_t lo = first ? o0 - st_.before : st_.lockstep ? p0 : o0 - st_.before_lines;
        const size_t width = static_cast<size_t>(p1 - lo);
        size_t fresh_begin = 0, fresh_end = 0;
        if (st_.lockstep && st_.doubles_in) {
            fresh_begin = lo < 0 ? static_cast<size_t>(up8(-lo)) : 0;
            const int64_t inside = std::min(p1, columns) - lo - static_cast<int64_t>(fresh_begin);
            fresh_end = fresh_begin + (inside > 0 ? static_cast<size_t>(inside & ~int64_t{7}) : 0);
        }
        const int64_t ahead = std::max<int64_t>(lo, 0), ahead_end = std::min(p1, columns);
        const auto fill = [&](int64_t position, double* slot, bool partly) -> double {
            const int64_t y = down.source(position);
            if (y < 0) {
                std::fill_n(slot, width, down.pass->cval);
                return magnitude(down.pass->cval);
            }
            const uint8_t* row = source_row(y);
            if (y + st_.prefetch_rows < down.length && ahead < ahead_end)
                prefetch_l2(source_row(y + st_.prefetch_rows) + static_cast<size_t>(ahead) * st_.in.size,
                            static_cast<size_t>(ahead_end - ahead) * st_.in.size);
            if (!partly) return load_columns(row, lo, p1, slot);
            if (fresh_begin) load_columns(row, lo, lo + static_cast<int64_t>(fresh_begin), slot);
            if (fresh_end < width) load_columns(row, lo + static_cast<int64_t>(fresh_end), p1, slot + fresh_end);
            return 0;
        };
        ring_begin(y0, fill);
        for (int64_t y = y0; y < y1; y += 2) {
            const size_t n = y + 1 < y1 ? 2 : 1;
            bool fresh = ring_step(y, n, lo, fresh_begin, fresh_end, fill);
            uint8_t* out[2] = {target_at(y, o0), n == 2 ? target_at(y + 1, o0) : nullptr};
            const double ring_peak = this->ring_peak();

            if (st_.laplace3_fused) {
                const int64_t count = o1 - o0;
                const size_t whole = static_cast<size_t>(count & ~int64_t{7}), rest = static_cast<size_t>(count) - whole;
                const size_t col0 = static_cast<size_t>(o0 - lo);
                const double *wy = st_.chains[0].down.taps.weights, *wx = st_.chains[1].across.taps.weights;
                if (whole) st_.laplace3(window(), col0, wy, wx, out[0], out[1], whole, n);
                if (rest) {
                    alignas(16) double t0[8], t1[8];
                    st_.laplace3_tail(window(), col0 + whole, wy, wx, t0, t1, 8, n);
                    std::memcpy(out[0] + whole * st_.out.size, t0, rest * st_.out.size);
                    if (n == 2) std::memcpy(out[1] + whole * st_.out.size, t1, rest * st_.out.size);
                }
                continue;
            }

            if (st_.dual_fused) {
                const Chain &c0 = st_.chains[0], &c1 = st_.chains[1];
                const Axis &a0 = c0.across, &a1 = c1.across;
                double* bw0[2] = {between_, between_ + between_pitch_};
                double* bw1[2] = {between_ + 2 * between_pitch_, between_ + 3 * between_pitch_};
                double* cy0[2] = {carry_[0] + (y - y0) * c0.keep, carry_[0] + (y - y0 + 1) * c0.keep};
                double* cy1[2] = {carry_[1] + (y - y0) * c1.keep, carry_[1] + (y - y0 + 1) * c1.keep};
                const size_t kept0 = static_cast<size_t>(c0.keep) * sizeof(double);
                const size_t kept1 = static_cast<size_t>(c1.keep) * sizeof(double);
                if (!first) {
                    for (size_t r = 0; r < n; ++r) {
                        std::memcpy(bw0[r], cy0[r], kept0);
                        std::memcpy(bw1[r], cy1[r], kept1);
                    }
                }
                const int64_t base = o0 - a0.before;
                const int64_t from = first ? base : p0;
                const size_t at = static_cast<size_t>(from - base), skip = static_cast<size_t>(from - lo);
                const size_t added = static_cast<size_t>(p1 - from);
                const Taps td0 = bounded_taps(c0.down, ring_peak), td1 = bounded_taps(c1.down, ring_peak);
                const bool bd = td0.slack > 0 && td1.slack > 0 && st_.dual_down_bounded;
                const auto down_dual = [&](size_t b, size_t e, const Fresh* refill) {
                    if (b >= e) return;
                    const size_t cnt = static_cast<size_t>(up8(static_cast<int64_t>(e - b)));
                    if (n != 2) {
                        c0.middle.one(td0, window(), skip + b, bw0[0] + at + b, cnt);
                        c1.middle.one(td1, window(), skip + b, bw1[0] + at + b, cnt);
                    } else {
                        const TwoRowsDual fn = refill ? st_.dual_down_fresh : (bd ? st_.dual_down_bounded : st_.dual_down);
                        fn(td0, td1, window(), skip + b, bw0[0] + at + b, bw0[1] + at + b, bw1[0] + at + b, bw1[1] + at + b, cnt, refill);
                    }
                };
                if (fresh) {
                    down_dual(0, fresh_begin, nullptr);
                    down_dual(fresh_begin, fresh_end, &fresh_);
                    down_dual(fresh_end, added, nullptr);
                } else {
                    down_dual(0, added, nullptr);
                }
                double pk0 = c0.down.norm * ring_peak, pk1 = c1.down.norm * ring_peak;
                if (st_.bounded) {
                    double& cr0 = carry_peaks_[static_cast<size_t>((y - y0) / 2) * 2];
                    double& cr1 = carry_peaks_[static_cast<size_t>((y - y0) / 2) * 2 + 1];
                    if (!first) { pk0 = std::max(pk0, cr0); pk1 = std::max(pk1, cr1); }
                    cr0 = pk0; cr1 = pk1;
                    if (a0.constant()) pk0 = std::max(pk0, magnitude(a0.pass->cval));
                    if (a1.constant()) pk1 = std::max(pk1, magnitude(a1.pass->cval));
                }
                const Taps ta0 = bounded_taps(a0, pk0), ta1 = bounded_taps(a1, pk1);
                const bool ba = ta0.slack > 0 && ta1.slack > 0 && st_.dual_across_bounded;
                const LineDualCombine ac_fn = ba ? st_.dual_across_bounded : st_.dual_across;
                const int64_t count = o1 - o0;
                const size_t whole = static_cast<size_t>(count & ~int64_t{7}), rest = static_cast<size_t>(count) - whole;
                for (size_t r = 0; r < n; ++r) {
                    if (a0.constant()) {
                        if (from < 0) std::fill(bw0[r], bw0[r] - from, a0.pass->cval);
                        if (p1 > columns) std::fill(bw0[r] + (std::max(from, columns) - base), bw0[r] + (p1 - base), a0.pass->cval);
                    }
                    if (a1.constant()) {
                        if (from < 0) std::fill(bw1[r], bw1[r] - from, a1.pass->cval);
                        if (p1 > columns) std::fill(bw1[r] + (std::max(from, columns) - base), bw1[r] + (p1 - base), a1.pass->cval);
                    }
                    if (k + 1 < k1) {
                        std::memcpy(cy0[r], bw0[r] + (p1 - c0.keep - base), kept0);
                        std::memcpy(cy1[r], bw1[r] + (p1 - c1.keep - base), kept1);
                    }
                    if (whole) ac_fn(ta0, ta1, bw0[r], bw1[r], out[r], whole);
                    if (rest) {
                        alignas(16) double tail[8];
                        st_.dual_across_tail(ta0, ta1, bw0[r] + whole, bw1[r] + whole, tail, 8);
                        std::memcpy(out[r] + whole * st_.out.size, tail, rest * st_.out.size);
                    }
                }
                continue;
            }

            for (size_t c = 0; c < st_.chains.size(); ++c) {
                const Chain& chain = st_.chains[c];
                if (!chain.has_across) {
                    last_down(chain, static_cast<size_t>(o0 - lo), out, n, o1 - o0, c, nullptr, ring_peak);
                    continue;
                }
                const Axis& across = chain.across;
                if (!chain.has_down) {
                    for (size_t row = 0; row < n; ++row) {
                        const double* x = window()[static_cast<size_t>(down.before) + row] + (o0 - across.before - lo);
                        last_line(chain, x, out[row], o1 - o0, c, row, ring_peak, Along::nothing(x));
                    }
                    continue;
                }
                double* between[2] = {between_ + 2 * c * between_pitch_, between_ + (2 * c + 1) * between_pitch_};
                double* carry[2] = {carry_[c] + (y - y0) * chain.keep, carry_[c] + (y - y0 + 1) * chain.keep};
                const size_t kept = static_cast<size_t>(chain.keep) * sizeof(double);
                if (!first)
                    for (size_t row = 0; row < n; ++row) std::memcpy(between[row], carry[row], kept);
                const int64_t base = o0 - across.before;
                const int64_t from = first ? base : p0;
                const size_t at = static_cast<size_t>(from - base), skip = static_cast<size_t>(from - lo);
                const size_t added = static_cast<size_t>(p1 - from);
                const Taps taps = bounded_taps(chain.down, ring_peak);
                const TwoRows two = taps.slack > 0 ? chain.middle.two_bounded : chain.middle.two;
                const auto columns_down = [&](size_t begin, size_t end, const Fresh* refill) {
                    if (begin >= end) return;
                    const size_t count = static_cast<size_t>(up8(static_cast<int64_t>(end - begin)));
                    double *upper = between[0] + at + begin, *lower = between[1] + at + begin;
                    if (n != 2) chain.middle.one(taps, window(), skip + begin, upper, count);
                    else (refill ? chain.middle.two_fresh : two)(taps, window(), skip + begin, upper, lower, count, refill);
                };
                double peak = chain.down.norm * ring_peak;
                if (st_.bounded) {
                    double& carried = carry_peaks_[static_cast<size_t>((y - y0) / 2) * st_.chains.size() + c];
                    if (!first) peak = std::max(peak, carried);
                    carried = peak;
                    if (across.constant()) peak = std::max(peak, magnitude(across.pass->cval));
                }
                if (fresh) {
                    columns_down(0, fresh_begin, nullptr);
                    columns_down(fresh_begin, fresh_end, &fresh_);
                    columns_down(fresh_end, added, nullptr);
                    fresh = false;
                } else {
                    columns_down(0, added, nullptr);
                }
                for (size_t row = 0; row < n; ++row) {
                    double* values = between[row];
                    if (st_.out.settle && !st_.middle_settled) st_.out.settle(values + at, added);
                    if (across.constant()) {
                        if (from < 0) std::fill(values, values - from, across.pass->cval);
                        if (p1 > columns)
                            std::fill(values + (std::max(from, columns) - base), values + (p1 - base),
                                      across.pass->cval);
                    }
                    if (k + 1 < k1) std::memcpy(carry[row], values + (p1 - chain.keep - base), kept);
                    last_line(chain, values, out[row], o1 - o0, c, row, peak, Along::nothing(values));
                }
            }
            for (size_t row = 0; row < n; ++row) finish(out[row], o1 - o0, row);
        }
    }
}

void Lane::ring_then_down(int64_t y0, int64_t y1, size_t k0, size_t k1) {
    const Chain& chain = st_.chains[0];
    const Axis& down = chain.down;
    for (size_t k = k0; k < k1; ++k) {
        const int64_t o0 = st_.cuts[k], o1 = st_.cuts[k + 1];
        const size_t width = static_cast<size_t>(o1 - o0), start = static_cast<size_t>(o0) * st_.in.size;
        const size_t fresh_end = st_.doubles_in && !chain.has_across ? width & ~size_t{7} : 0;
        const auto fill = [&](int64_t position, double* slot, bool partly) -> double {
            const int64_t y = down.source(position);
            if (y < 0) {
                std::fill_n(slot, width, down.pass->cval);
                return magnitude(down.pass->cval);
            }
            const uint8_t* row = source_row(y);
            if (y + st_.prefetch_rows < down.length)
                prefetch_l2(source_row(y + st_.prefetch_rows) + start, width * st_.in.size);
            if (chain.has_across) return across_row(chain, row, o0, o1, slot);
            if (!partly) return load_inside(row + start, slot, width);
            if (fresh_end < width)
                st_.in.load(row + start + fresh_end * st_.in.size, slot + fresh_end, width - fresh_end);
            return 0;
        };
        ring_begin(y0, fill);
        for (int64_t y = y0; y < y1; y += 2) {
            const size_t n = y + 1 < y1 ? 2 : 1;
            const bool fresh = ring_step(y, n, o0, 0, fresh_end, fill);
            uint8_t* out[2] = {target_at(y, o0), n == 2 ? target_at(y + 1, o0) : nullptr};
            last_down(chain, 0, out, n, o1 - o0, 0, fresh ? &fresh_ : nullptr, ring_peak());
            for (size_t row = 0; row < n; ++row) finish(out[row], o1 - o0, row);
        }
    }
}

void Lane::across_only(int64_t y0, int64_t y1, size_t k0, size_t k1) {
    const Chain& chain = st_.chains[0];
    const int64_t before = chain.across.before, after = chain.across.after, columns = st_.layout.columns;
    double* const slot = line_ + before + after;
    for (int64_t y = y0; y < y1; ++y) {
        const uint8_t* row = source_row(y);
        for (size_t k = k0; k < k1; ++k) {
            int64_t from = st_.cuts[k];
            const int64_t to = st_.cuts[k + 1];
            Along along = Along::nothing(line_);
            if (y + 2 < st_.layout.rows) {
                along.ahead = row + static_cast<size_t>(to + 64) * st_.in.size;
                along.step = st_.in.size;
            }
            const double* x = line_;
            int64_t copied = 0;
            if (st_.doubles_in && st_.direct && to - from >= 256) copied = (std::min(to, columns - after) - from) & ~int64_t{31};
            if (copied > 0) {
                load_columns(row, from - before, from + after, line_);
                along.source = reinterpret_cast<const double*>(row) + from + after;
                along.slot = slot;
                last_line(chain, line_, target_at(y, from), copied, 0, 0, 0, along);
                along.source = nullptr;
                along.ahead += static_cast<size_t>(copied) * along.step;
                load_columns(row, from + after + copied, to + after, slot + copied);
                x += copied;
                from += copied;
            }
            uint8_t* out = target_at(y, from);
            const double peak = copied > 0 ? 0 : load_columns(row, from - before, to + after, line_);
            last_line(chain, x, out, to - from, 0, 0, peak, along);
            finish(out, to - from, 0);
        }
    }
}

void Lane::short_lines(int64_t y0, int64_t y1) {
    const Chain& chain = st_.chains[0];
    const Axis& across = chain.across;
    const size_t columns = static_cast<size_t>(st_.layout.columns), length = static_cast<size_t>(across.pass->length);
    const size_t spacing = across.taps.spacing, pitch = st_.pitch;
    for (int64_t y = y0; y < y1; y += static_cast<int64_t>(pitch)) {
        const size_t lines = static_cast<size_t>(std::min(y1 - y, static_cast<int64_t>(pitch)));
        const size_t whole = static_cast<size_t>(up8(static_cast<int64_t>(lines)));
        double peak = load_inside(source_row(y), line_, lines * columns);
        if (st_.bounded && across.constant()) peak = std::max(peak, magnitude(across.pass->cval));
        cpu::transpose(line_, columns, ring_, pitch, lines, columns);
        const Taps taps = bounded_taps(across, peak);
        const TwoRows two = taps.slack > 0 ? chain.last.two_bounded : chain.last.two;
        for (size_t line = 0; line < spacing; ++line) {
            const double* const* window = table_ + line * (length + taps.size);
            for (size_t x = 0; x < length; x += 2) {
                double* out = between_ + (x * spacing + line) * pitch;
                if (x + 1 < length) two(taps, window + x, 0, out, out + spacing * pitch, whole, nullptr);
                else chain.last.one(taps, window + x, 0, out, whole);
            }
        }
        cpu::transpose(between_, pitch, values(0, 0), columns, columns, lines);
        finish(target_at(y, 0), static_cast<int64_t>(lines * columns), 0);
    }
}

// ---- planning ---------------------------------------------------------------
constexpr uint64_t max_taps = 1024;
constexpr uint64_t min_work_per_lane = uint64_t{1} << 17;

bool covers(const Pass& pass) noexcept {
    return pass.kind == SM_NDIMAGE_CORRELATE && pass.size && pass.size <= max_taps && pass.length && pass.outer && pass.inner;
}
bool pairs(const Pass& first, const Pass& second) noexcept {
    if (across_pass(first) == across_pass(second)) return false;
    const Pass& across = across_pass(first) ? first : second;
    if (across.length * across.inner < short_row) return false;
    return across_pass(first) ? second.size <= 9 : second.size - 1 <= second.length;
}
// Direct-input single-pass 3x3 engine for sobel, prewitt, 3x3 separable, and 2D laplace (f64/f32):
// zero ring copy, zero between buffer, zero carry — reads input directly and streams output via stnp!
template<class InT, class OutT, bool IsLaplace>
void run_direct_3x3_impl(const Stage& st, const Axis& down, const Axis& across) {
    const Layout& layout = st.layout;
    const int64_t H = layout.rows, W = layout.columns;
    const uint64_t stride = layout.stride, sections = layout.sections;
    const double *wy = down.taps.weights, *wx = across.taps.weights;
    const Symmetry sy = down.taps.symmetry, sx = across.taps.symmetry;
    const bool stream = st.stream;
    const int64_t whole = (W - 2) & ~int64_t{7};

    using KernelFn = void (*)(const InT*, const InT*, const InT*, const InT*, const double*, const double*, OutT*, OutT*, size_t) noexcept;
    KernelFn kern = nullptr;
    if constexpr (IsLaplace) {
        kern = stream ? &laplace3_direct_interior<InT, OutT, true> : &laplace3_direct_interior<InT, OutT, false>;
    } else {
        if (sy == Symmetry::even && sx == Symmetry::even)
            kern = stream ? &sep3x3_direct_interior<InT, OutT, true, Symmetry::even, Symmetry::even> : &sep3x3_direct_interior<InT, OutT, false, Symmetry::even, Symmetry::even>;
        else if (sy == Symmetry::even && sx == Symmetry::odd)
            kern = stream ? &sep3x3_direct_interior<InT, OutT, true, Symmetry::even, Symmetry::odd> : &sep3x3_direct_interior<InT, OutT, false, Symmetry::even, Symmetry::odd>;
        else if (sy == Symmetry::odd && sx == Symmetry::even)
            kern = stream ? &sep3x3_direct_interior<InT, OutT, true, Symmetry::odd, Symmetry::even> : &sep3x3_direct_interior<InT, OutT, false, Symmetry::odd, Symmetry::even>;
        else
            kern = stream ? &sep3x3_direct_interior<InT, OutT, true, Symmetry::odd, Symmetry::odd> : &sep3x3_direct_interior<InT, OutT, false, Symmetry::odd, Symmetry::odd>;
    }

    const auto eval_y = [&](const InT* src_sec, int64_t y, int64_t x) SM_INLINE_LAMBDA -> double {
        const int64_t r0 = down.source(y - 1), r1 = y, r2 = down.source(y + 1);
        const double v0 = r0 < 0 ? down.pass->cval : static_cast<double>(src_sec[static_cast<uint64_t>(r0) * stride + static_cast<uint64_t>(x)]);
        const double v1 = static_cast<double>(src_sec[static_cast<uint64_t>(r1) * stride + static_cast<uint64_t>(x)]);
        const double v2 = r2 < 0 ? down.pass->cval : static_cast<double>(src_sec[static_cast<uint64_t>(r2) * stride + static_cast<uint64_t>(x)]);
        const double p = sy == Symmetry::odd ? (v0 - v2) : (v0 + v2);
        return __builtin_fma(p, wy[0], v1 * wy[1]);
    };
    const auto eval_pixel = [&](const InT* src_sec, int64_t y, int64_t x) SM_INLINE_LAMBDA -> OutT {
        if constexpr (IsLaplace) {
            const double dy = eval_y(src_sec, y, x);
            const InT* row = src_sec + static_cast<uint64_t>(y) * stride;
            const int64_t c0 = across.source(x - 1), c2 = across.source(x + 1);
            const double a0 = c0 < 0 ? across.pass->cval : static_cast<double>(row[c0]);
            const double a1 = static_cast<double>(row[x]);
            const double a2 = c2 < 0 ? across.pass->cval : static_cast<double>(row[c2]);
            const double dx = __builtin_fma(a0 + a2, wx[0], a1 * wx[1]);
            if constexpr (std::is_same_v<OutT, float>) return static_cast<float>(dy) + static_cast<float>(dx);
            else return dy + dx;
        } else {
            const auto get_d = [&](int64_t cx) SM_INLINE_LAMBDA -> double {
                const int64_t q = across.source(cx);
                if (q < 0) return across.pass->cval;
                const double d = eval_y(src_sec, y, q);
                return std::is_same_v<OutT, float> ? static_cast<double>(static_cast<float>(d)) : d;
            };
            const double d0 = get_d(x - 1), d1 = get_d(x), d2 = get_d(x + 1);
            const double p = sx == Symmetry::odd ? (d0 - d2) : (d0 + d2);
            return static_cast<OutT>(__builtin_fma(p, wx[0], d1 * wx[1]));
        }
    };

    const uint64_t total_items = sections * static_cast<uint64_t>((H + 1) / 2);
    const unsigned lanes = static_cast<unsigned>(
        std::min<uint64_t>(total_items, std::clamp<uint64_t>((sections * static_cast<uint64_t>(H) * static_cast<uint64_t>(W) * 6) / min_work_per_lane, 1, parallel::hardware_lanes())));
    const uint64_t pairs_per_sec = static_cast<uint64_t>((H + 1) / 2);
    const uint64_t grain = std::max<uint64_t>(1, std::min<uint64_t>(16, total_items / (4 * lanes) + 1));
    std::atomic<uint64_t> next{0};

    parallel::run_lanes(lanes, [&](unsigned) {
        for (;;) {
            const uint64_t b = next.fetch_add(grain, std::memory_order_relaxed);
            if (b >= total_items) return;
            const uint64_t e = std::min(total_items, b + grain);
            for (uint64_t item = b; item < e; ++item) {
                const uint64_t sec = item / pairs_per_sec;
                const int64_t y = static_cast<int64_t>((item % pairs_per_sec) * 2);
                const uint64_t off = layout.offset(sec);
                const InT* src_sec = reinterpret_cast<const InT*>(st.source) + off;
                OutT* dst_sec = reinterpret_cast<OutT*>(st.target) + off;
                if (y >= 1 && y + 2 < H && whole > 0) {
                    const InT* r0 = src_sec + static_cast<uint64_t>(y - 1) * stride;
                    const InT* r1 = src_sec + static_cast<uint64_t>(y) * stride;
                    const InT* r2 = src_sec + static_cast<uint64_t>(y + 1) * stride;
                    const InT* r3 = src_sec + static_cast<uint64_t>(y + 2) * stride;
                    OutT* o0 = dst_sec + static_cast<uint64_t>(y) * stride;
                    OutT* o1 = dst_sec + static_cast<uint64_t>(y + 1) * stride;
                    o0[0] = eval_pixel(src_sec, y, 0);
                    o1[0] = eval_pixel(src_sec, y + 1, 0);
                    kern(r0 + 1, r1 + 1, r2 + 1, r3 + 1, wy, wx, o0 + 1, o1 + 1, static_cast<size_t>(whole));
                    for (int64_t x = 1 + whole; x < W; ++x) {
                        o0[x] = eval_pixel(src_sec, y, x);
                        o1[x] = eval_pixel(src_sec, y + 1, x);
                    }
                } else {
                    const int64_t ny = std::min<int64_t>(2, H - y);
                    for (int64_t dy = 0; dy < ny; ++dy) {
                        const int64_t cy = y + dy;
                        OutT* o = dst_sec + static_cast<uint64_t>(cy) * stride;
                        for (int64_t x = 0; x < W; ++x) o[x] = eval_pixel(src_sec, cy, x);
                    }
                }
            }
        }
    });
}

bool try_run_direct_3x3(const Stage& st, uint32_t in_dtype, uint32_t out_dtype) {
    if (st.sec_begin != 0 || st.sec_end != st.layout.sections || st.row_begin != 0 || st.row_end != st.layout.rows ||
        st.src_sec_base != 0 || st.dst_sec_base != 0 || st.dst_row_base != 0)
        return false;
    if ((in_dtype != SM_FLOAT64 && in_dtype != SM_FLOAT32) || (out_dtype != SM_FLOAT64 && out_dtype != SM_FLOAT32))
        return false;
    if (st.lines || st.layout.rows < 4 || st.layout.columns < 16) return false;
    const bool is_sep3 = st.chains.size() == 1 && st.combine[0] == Combine::write &&
                         st.chains[0].has_down && st.chains[0].has_across && !st.chains[0].across_first &&
                         st.chains[0].down.taps.size == 3 && st.chains[0].across.taps.size == 3 &&
                         st.chains[0].down.before == 1 && st.chains[0].across.before == 1 &&
                         st.chains[0].down.taps.symmetry != Symmetry::none &&
                         st.chains[0].across.taps.symmetry != Symmetry::none &&
                         st.chains[0].across.taps.spacing == 1;
    const bool is_lap3 = st.chains.size() == 2 && st.combine[0] == Combine::write && st.combine[1] == Combine::add &&
                         st.chains[0].has_down && !st.chains[0].has_across &&
                         !st.chains[1].has_down && st.chains[1].has_across &&
                         st.chains[0].down.taps.size == 3 && st.chains[0].down.taps.symmetry == Symmetry::even &&
                         st.chains[1].across.taps.size == 3 && st.chains[1].across.taps.symmetry == Symmetry::even &&
                         st.chains[1].across.taps.spacing == 1 &&
                         st.chains[0].down.before == 1 && st.chains[1].across.before == 1;
    if (!is_sep3 && !is_lap3) return false;
    const Axis& down = st.chains[0].down;
    const Axis& across = is_sep3 ? st.chains[0].across : st.chains[1].across;
    if (is_lap3) {
        if (in_dtype == SM_FLOAT64 && out_dtype == SM_FLOAT64) run_direct_3x3_impl<double, double, true>(st, down, across);
        else if (in_dtype == SM_FLOAT64 && out_dtype == SM_FLOAT32) run_direct_3x3_impl<double, float, true>(st, down, across);
        else if (in_dtype == SM_FLOAT32 && out_dtype == SM_FLOAT64) run_direct_3x3_impl<float, double, true>(st, down, across);
        else run_direct_3x3_impl<float, float, true>(st, down, across);
    } else {
        if (in_dtype == SM_FLOAT64 && out_dtype == SM_FLOAT64) run_direct_3x3_impl<double, double, false>(st, down, across);
        else if (in_dtype == SM_FLOAT64 && out_dtype == SM_FLOAT32) run_direct_3x3_impl<double, float, false>(st, down, across);
        else if (in_dtype == SM_FLOAT32 && out_dtype == SM_FLOAT64) run_direct_3x3_impl<float, double, false>(st, down, across);
        else run_direct_3x3_impl<float, float, false>(st, down, across);
    }
    return true;
}

uint64_t operations(const Chain& chain) {
    const auto of = [](const Taps& taps) { return taps.symmetry == Symmetry::none ? taps.size : taps.half + 1; };
    return (chain.has_down ? of(chain.down.taps) : 0) + (chain.has_across ? of(chain.across.taps) : 0);
}

Chain chain_of(const Pass* passes, size_t count) {
    Chain chain;
    for (size_t i = 0; i < count; ++i) {
        if (across_pass(passes[i])) {
            chain.across = axis_of(passes[i]);
            chain.has_across = true;
            chain.across_first = i + 1 < count;
        } else {
            chain.down = axis_of(passes[i]);
            chain.has_down = true;
        }
    }
    return chain;
}

void run_stage(const array::Shape& shape, std::vector<Chain> chains, std::vector<Combine> combine, uint32_t in_dtype,
               uint32_t out_dtype, const void* input, void* output, SliceRange range = {}) {
    const bool full_range = range.end_outer == UINT64_MAX;
#if defined(__APPLE__)
    if (full_range && chains.size() == 1 && !chains[0].has_down && chains[0].has_across &&
        combine[0] == Combine::write && in_dtype == SM_FLOAT32 && out_dtype == SM_FLOAT32) {
        if (try_run_overhang_f32_amx(chains[0].across, input, output)) return;
    }
#endif
    Stage st;
    st.chains = std::move(chains);
    st.combine = std::move(combine);
    st.out_dtype = out_dtype;
    st.combine_rows = rows::combine_rows_for(out_dtype);
    st.in = cpu::ops_of(in_dtype);
    st.out = cpu::ops_of(out_dtype);
    st.source = static_cast<const uint8_t*>(input);
    st.target = static_cast<uint8_t*>(output);
    st.doubles_in = in_dtype == SM_FLOAT64;
    const bool floats = out_dtype == SM_FLOAT64 || out_dtype == SM_FLOAT32;
    const bool direct_16 = out_dtype == SM_UINT16 || out_dtype == SM_INT16;
    st.lines = st.chains.size() == 1 && !st.chains[0].has_down && st.chains[0].across.length < static_cast<int64_t>(short_row);
    st.direct = st.chains.size() == 1 && st.combine[0] == Combine::write && (floats || direct_16) && !st.lines;
    st.middle_settled = out_dtype == SM_FLOAT32 || direct_16;
    st.stream = floats && shape.elements * st.out.size >= cpu::least_streamed;
    uint64_t work_per_element = 0;
    for (Chain& chain : st.chains) {
        if (chain.has_down) st.down = &chain.down;
        if (chain.has_across) {
            st.across = &chain.across;
            st.before = std::max(st.before, chain.across.before);
            st.after = std::max(st.after, chain.across.after);
            if (!chain.has_down) st.before_lines = std::max(st.before_lines, chain.across.before);
        }
        const Symmetry first = (chain.across_first ? chain.across : chain.down).taps.symmetry;
        const Symmetry last = (chain.has_across && !chain.across_first ? chain.across : chain.down).taps.symmetry;
        chain.middle = out_dtype == SM_FLOAT32 ? kernels_of<DoublesViaFloat>(first)
                     : out_dtype == SM_UINT16  ? kernels_of<DoublesViaU16>(first)
                     : out_dtype == SM_INT16   ? kernels_of<DoublesViaI16>(first)
                                               : kernels_of<Doubles>(first);
        if (!st.direct) chain.last = kernels_of<Doubles>(last);
        else if (out_dtype == SM_FLOAT64)
            chain.last = st.stream ? kernels_of<DoublesStreamed>(last) : kernels_of<Doubles>(last);
        else if (out_dtype == SM_FLOAT32)
            chain.last = st.stream ? kernels_of<FloatsStreamed>(last) : kernels_of<Floats>(last);
        else if (out_dtype == SM_UINT16)
            chain.last = kernels_of<U16Direct>(last);
        else
            chain.last = kernels_of<I16Direct>(last);
        if (in_dtype == SM_FLOAT32 && out_dtype == SM_FLOAT32) {
            const auto bound = [&](Axis& axis, bool is_last) {
                Kernels& kernels = is_last ? chain.last : chain.middle;
                if (!is_last) kernels = with_bounded<BoundedDoubles<DoublesViaFloat>>(kernels, axis.taps);
                else if (!st.direct) kernels = with_bounded<BoundedDoubles<Doubles>>(kernels, axis.taps);
                else if (st.stream) kernels = with_bounded<BoundedFloats<FloatsStreamed>>(kernels, axis.taps);
                else kernels = with_bounded<BoundedFloats<Floats>>(kernels, axis.taps);
                st.bounded = st.bounded || axis.taps.unfused;
            };
            if (chain.has_across) bound(chain.across, !chain.across_first);
            if (chain.has_down) bound(chain.down, !chain.has_across || chain.across_first);
        } else if ((in_dtype == SM_UINT16 || in_dtype == SM_INT16) && direct_16 && st.direct) {
            // Bounded 16-bit truncation check pays off only when >= 16 unfused pairs are converted to FMA (e.g. s >= 5).
            const auto bound16 = [&](Axis& axis, bool is_last) {
                if (axis.taps.unfused < 16) return;
                Kernels& kernels = is_last ? chain.last : chain.middle;
                if (!is_last) {
                    if (out_dtype == SM_UINT16) kernels = with_bounded<BoundedDoublesVia16<DoublesViaU16, false>>(kernels, axis.taps);
                    else kernels = with_bounded<BoundedDoublesVia16<DoublesViaI16, true>>(kernels, axis.taps);
                } else {
                    if (out_dtype == SM_UINT16) kernels = with_bounded<Bounded16Direct<U16Direct>>(kernels, axis.taps);
                    else kernels = with_bounded<Bounded16Direct<I16Direct>>(kernels, axis.taps);
                }
                st.bounded = true;
            };
            if (chain.has_across) bound16(chain.across, !chain.across_first);
            if (chain.has_down) bound16(chain.down, !chain.has_across || chain.across_first);
            if (st.bounded) st.fixed_peak = in_dtype == SM_INT16 ? 32768.0 : 65535.0;
        }
        work_per_element += operations(chain);
    }
    Layout& layout = st.layout;
    if (st.down) {
        layout.rows = st.down->length;
        layout.stride = st.down->pass->inner;
        layout.columns = st.across ? st.across->length : static_cast<int64_t>(st.down->pass->inner);
        layout.sections = shape.elements / static_cast<uint64_t>(layout.rows) / static_cast<uint64_t>(layout.columns);
    } else {
        layout.columns = st.across->length;
        layout.rows = static_cast<int64_t>(st.across->pass->outer);
        layout.stride = static_cast<uint64_t>(layout.columns);
        layout.sections = 1;
    }
    for (int64_t p = 0; p < st.before; ++p) st.left_of_rows.push_back(st.across->source(-1 - p));
    for (int64_t p = 0; p < st.after; ++p) st.right_of_rows.push_back(st.across->source(layout.columns + p));

    st.sec_begin = 0;
    st.sec_end = layout.sections;
    st.row_begin = 0;
    st.row_end = layout.rows;
    if (!full_range) {
        const uint64_t outer_dim = shape.dims[0];
        if (st.down && st.down->pass->outer == 1 && st.down->pass->length == outer_dim) {
            st.row_begin = static_cast<int64_t>(range.first_outer);
            st.row_end = static_cast<int64_t>(range.end_outer);
            st.dst_row_base = static_cast<int64_t>(range.dst_outer_base);
        } else if (st.down && layout.sections % outer_dim == 0) {
            const uint64_t per = layout.sections / outer_dim;
            st.sec_begin = range.first_outer * per;
            st.sec_end = range.end_outer * per;
            st.src_sec_base = range.src_outer_base * per;
            st.dst_sec_base = range.dst_outer_base * per;
        } else if (!st.down && static_cast<uint64_t>(layout.rows) % outer_dim == 0) {
            const uint64_t per = static_cast<uint64_t>(layout.rows) / outer_dim;
            st.row_begin = static_cast<int64_t>(range.first_outer * per);
            st.row_end = static_cast<int64_t>(range.end_outer * per);
            st.dst_row_base = static_cast<int64_t>(range.dst_outer_base * per);
        }
        if (st.sec_begin >= st.sec_end || st.row_begin >= st.row_end) return;
    }

    // Direct-input zero-copy 3x3 separable (sobel/prewitt) and additive (laplace) fast paths!
    if (try_run_direct_3x3(st, in_dtype, out_dtype)) return;

    // Bounded float32 NEON exact-rounding fast path for u8/i8 strict!
    if (try_run_byte_int_f32(st, in_dtype, out_dtype)) return;

    st.lockstep = true;
    int64_t keep = 1;
    for (Chain& chain : st.chains) {
        if (chain.has_down && chain.has_across && !chain.across_first) {
            chain.keep = st.after + chain.across.before;
            keep = std::max(keep, chain.keep);
        } else {
            st.lockstep = false;
        }
        st.lockstep = st.lockstep && chain.across.before == st.before;
    }

    // Fused 2-chain composite (gaussian_laplace / gaussian_gradient_magnitude).
    if (st.chains.size() == 2 && st.lockstep && floats &&
        st.chains[0].down.taps.symmetry != Symmetry::none && st.chains[1].down.taps.symmetry != Symmetry::none &&
        st.chains[0].across.taps.symmetry != Symmetry::none && st.chains[1].across.taps.symmetry != Symmetry::none &&
        st.chains[0].across.taps.spacing == 1 && st.chains[1].across.taps.spacing == 1 &&
        st.chains[0].down.taps.size == st.chains[1].down.taps.size &&
        st.chains[0].across.taps.size == st.chains[1].across.taps.size) {
        const bool is_sum = st.combine[0] == Combine::write && st.combine[1] == Combine::add;
        const bool is_norm = st.combine[0] == Combine::square && st.combine[1] == Combine::square_add_sqrt;
        if (is_sum || is_norm) {
            st.dual_fused = true;
            const Symmetry sd0 = st.chains[0].down.taps.symmetry, sd1 = st.chains[1].down.taps.symmetry;
            const Symmetry sa0 = st.chains[0].across.taps.symmetry, sa1 = st.chains[1].across.taps.symmetry;
            if (out_dtype == SM_FLOAT32) {
                st.dual_down = two_rows_dual_of<DoublesViaFloat, false>(sd0, sd1);
                st.dual_down_fresh = two_rows_dual_of<DoublesViaFloat, true>(sd0, sd1);
                if (in_dtype == SM_FLOAT32 && st.chains[0].down.taps.unfused && st.chains[1].down.taps.unfused)
                    st.dual_down_bounded = two_rows_dual_of<BoundedDoubles<DoublesViaFloat>, false>(sd0, sd1);
                if (is_norm) {
                    st.dual_across = st.stream ? line_dual_of<true, float, true, false>(sa0, sa1) : line_dual_of<true, float, false, false>(sa0, sa1);
                    st.dual_across_tail = line_dual_of<true, float, false, false>(sa0, sa1);
                    if (in_dtype == SM_FLOAT32 && st.chains[0].across.taps.unfused && st.chains[1].across.taps.unfused)
                        st.dual_across_bounded = st.stream ? line_dual_of<true, float, true, true>(sa0, sa1) : line_dual_of<true, float, false, true>(sa0, sa1);
                } else {
                    st.dual_across = st.stream ? line_dual_of<false, float, true, false>(sa0, sa1) : line_dual_of<false, float, false, false>(sa0, sa1);
                    st.dual_across_tail = line_dual_of<false, float, false, false>(sa0, sa1);
                    if (in_dtype == SM_FLOAT32 && st.chains[0].across.taps.unfused && st.chains[1].across.taps.unfused)
                        st.dual_across_bounded = st.stream ? line_dual_of<false, float, true, true>(sa0, sa1) : line_dual_of<false, float, false, true>(sa0, sa1);
                }
            } else {
                st.dual_down = two_rows_dual_of<Doubles, false>(sd0, sd1);
                st.dual_down_fresh = two_rows_dual_of<Doubles, true>(sd0, sd1);
                if (is_norm) {
                    st.dual_across = st.stream ? line_dual_of<true, double, true, false>(sa0, sa1) : line_dual_of<true, double, false, false>(sa0, sa1);
                    st.dual_across_tail = line_dual_of<true, double, false, false>(sa0, sa1);
                } else {
                    st.dual_across = st.stream ? line_dual_of<false, double, true, false>(sa0, sa1) : line_dual_of<false, double, false, false>(sa0, sa1);
                    st.dual_across_tail = line_dual_of<false, double, false, false>(sa0, sa1);
                }
            }
        }
    }

    // Fused 2-D 3-tap additive filter (laplace).
    if (!st.dual_fused && st.chains.size() == 2 && floats &&
        st.chains[0].has_down && !st.chains[0].has_across &&
        !st.chains[1].has_down && st.chains[1].has_across &&
        st.chains[0].down.taps.size == 3 && st.chains[0].down.taps.symmetry == Symmetry::even &&
        st.chains[1].across.taps.size == 3 && st.chains[1].across.taps.symmetry == Symmetry::even &&
        st.chains[1].across.taps.spacing == 1 &&
        st.chains[0].down.before == 1 && st.chains[1].across.before == 1 &&
        st.combine[0] == Combine::write && st.combine[1] == Combine::add) {
        st.laplace3_fused = true;
        if (out_dtype == SM_FLOAT64) {
            st.laplace3 = st.stream ? &laplace3_two_rows<double, true> : &laplace3_two_rows<double, false>;
            st.laplace3_tail = &laplace3_two_rows<double, false>;
        } else {
            st.laplace3 = st.stream ? &laplace3_two_rows<float, true> : &laplace3_two_rows<float, false>;
            st.laplace3_tail = &laplace3_two_rows<float, false>;
        }
    }

    const bool overlap = st.down && st.across && !st.chains[0].across_first;
    st.ring_rows = st.down ? st.down->taps.size + 1 : 0;
    st.cuts = {0};
    if (st.down) {
        // Leave L1 space for entering rows on single vertical FIR passes.
        // Unpaired taps read every row of the ring for each output pair.
        const bool vertical = !st.across && st.chains.size() == 1 && floats &&
                              st.down->taps.symmetry == Symmetry::none;
        const int64_t ring_bytes = (vertical ? 96 : 112) << 10;
        const int64_t max_pitch = ring_bytes / static_cast<int64_t>(8 * st.ring_rows);
        const int64_t halo = overlap ? st.before + st.after : 0;
        const int64_t fit = (max_pitch - halo) & ~int64_t{15};
        const int64_t tile = std::clamp<int64_t>(fit, 64, 2048);
        int64_t next = tile;
        if (overlap) next = std::max<int64_t>(16, (tile - st.before - st.after) & ~int64_t{15});
        for (; next + 8 < layout.columns; next += tile) st.cuts.push_back(next);
    } else {
        constexpr int64_t segment = 4096;
        for (int64_t next = segment; next + segment / 4 < layout.columns; next += segment) st.cuts.push_back(next);
    }
    st.cuts.push_back(layout.columns);
    for (size_t k = 0; k + 1 < st.cuts.size(); ++k) st.widest = std::max(st.widest, st.cuts[k + 1] - st.cuts[k]);
    st.pitch = static_cast<size_t>(up8(st.widest + (overlap ? st.before + st.after : 0)) + 8);
    if (st.pitch % 256 == 0) st.pitch += 8;
    if (st.lines) {
        st.pitch = 128;
        st.ring_rows = static_cast<size_t>(layout.columns) + 1;
        st.widest = layout.columns * static_cast<int64_t>(st.pitch);
    }
    st.prefetch_rows = cpu::rows_ahead(st.widest * static_cast<int64_t>(st.in.size));

    st.max_run = overlap ? std::clamp<int64_t>((int64_t{1} << 16) / keep, 64, 1024) : layout.rows;

    const uint64_t num_secs = st.sec_end - st.sec_begin;
    const uint64_t num_rows = static_cast<uint64_t>(st.row_end - st.row_begin);
    const uint64_t slice_elems = num_secs * num_rows * static_cast<uint64_t>(layout.columns);
    uint64_t work = 0;
    if (sm_checked_mul(slice_elems, work_per_element, &work) != SM_OK) work = UINT64_MAX;
    const unsigned lanes =
        static_cast<unsigned>(std::clamp<uint64_t>(work / min_work_per_lane, 1, parallel::hardware_lanes()));
    cpu::Grid grid;
    grid.sections = num_secs;
    grid.rows = num_rows;
    grid.tiles = st.cuts.size() - 1;
    grid.columns = layout.columns;
    grid.overlap = overlap ? keep : 0;
    grid.operations = 2 * work_per_element;
    grid.neighbours = st.down != nullptr;
    cpu::Schedule schedule(grid, lanes);
    parallel::run_lanes(lanes, [&](unsigned) {
        Lane lane(st);
        for (cpu::Schedule::Block block; schedule.next(block);) {
            for (uint64_t begin = block.begin; begin < block.end;) {
                const uint64_t row = begin % grid.rows;
                const uint64_t end =
                    std::min({row + (block.end - begin), grid.rows, row + static_cast<uint64_t>(st.max_run)});
                lane.run(st.sec_begin + begin / grid.rows, st.row_begin + static_cast<int64_t>(row),
                         st.row_begin + static_cast<int64_t>(end), block.k0, block.k1);
                begin += end - row;
            }
        }
    });
}
} // namespace

size_t fused_stages(const array::Shape& shape, const std::vector<Pass>& passes) {
    if (!shape.elements || passes.empty()) return 0;
    size_t stages = 0;
    for (size_t i = 0; i < passes.size(); ++stages) {
        if (!covers(passes[i])) return 0;
        const bool pair = i + 1 < passes.size() && covers(passes[i + 1]) && pairs(passes[i], passes[i + 1]);
        i += pair ? 2 : 1;
    }
    return stages;
}

void run_fused(const array::Shape& shape, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
               const void* input, void* output, void* scratch) {
    const size_t stages = fused_stages(shape, passes);
    size_t i = 0;
    for (size_t stage = 0; stage < stages; ++stage) {
        const size_t count = i + 1 < passes.size() && pairs(passes[i], passes[i + 1]) ? 2 : 1;
        void* target = (stages - 1 - stage) % 2 == 0 ? output : scratch;
        run_stage(shape, {chain_of(&passes[i], count)}, {Combine::write}, in_dtype, out_dtype, input, target);
        input = target;
        in_dtype = out_dtype;
        i += count;
    }
}

void run_fused_range(const array::Shape& shape, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
                     const void* input, void* output, void* scratch, uint64_t first_outer, uint64_t end_outer) {
    if (first_outer >= end_outer) return;
    if (first_outer == 0 && end_outer == shape.dims[0]) {
        run_fused(shape, passes, in_dtype, out_dtype, input, output, scratch);
        return;
    }
    const size_t stages = fused_stages(shape, passes);
    size_t i = 0;
    uint64_t src_base = 0;
    for (size_t stage = 0; stage < stages; ++stage) {
        const size_t count = i + 1 < passes.size() && pairs(passes[i], passes[i + 1]) ? 2 : 1;
        const bool to_output = (stages - 1 - stage) % 2 == 0;
        void* target = to_output ? output : scratch;
        const uint64_t dst_base = to_output ? 0 : first_outer;
        run_stage(shape, {chain_of(&passes[i], count)}, {Combine::write}, in_dtype, out_dtype, input, target,
                  SliceRange{first_outer, end_outer, src_base, dst_base});
        input = target;
        src_base = dst_base;
        in_dtype = out_dtype;
        i += count;
    }
}

namespace {
size_t last_trip(const std::vector<Pass>& passes) {
    size_t last = 0;
    for (size_t i = 0; i < passes.size();) {
        last = i;
        i += i + 1 < passes.size() && pairs(passes[i], passes[i + 1]) ? 2 : 1;
    }
    return last;
}
bool same_line(const Pass& a, const Pass& b) {
    return a.mode == b.mode && a.length == b.length && a.inner == b.inner && a.outer == b.outer &&
           std::memcmp(&a.cval, &b.cval, sizeof(double)) == 0;
}
bool same_pass(const Pass& a, const Pass& b) {
    return same_line(a, b) && a.size == b.size && a.before == b.before && a.symmetry == b.symmetry &&
           std::memcmp(a.weights, b.weights, static_cast<size_t>(a.size) * sizeof(double)) == 0;
}
bool one_trip(const std::vector<std::vector<Pass>>& tails) {
    const Pass *down = nullptr, *across = nullptr;
    for (const auto& tail : tails) {
        if (tail.size() == 2 && across_pass(tail[0])) return false;
        for (const Pass& pass : tail) {
            const Pass*& seen = across_pass(pass) ? across : down;
            if (!seen) seen = &pass;
            if (!same_line(pass, *seen)) return false;
            if (!across_pass(pass) && (pass.size != seen->size || pass.before != seen->before)) return false;
        }
    }
    return down && (!across || down->inner % (across->length * across->inner) == 0);
}
} // namespace

bool run_fused_composite(const array::Shape& shape, const std::vector<std::vector<Pass>>& chains,
                         const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype, const void* input,
                         void* output, const std::function<void*(size_t)>& scratch) {
    return run_fused_composite_range(shape, chains, combine, in_dtype, out_dtype, input, output, scratch, 0,
                                     shape.ndim ? shape.dims[0] : 0);
}

bool run_fused_composite_range(const array::Shape& shape, const std::vector<std::vector<Pass>>& chains,
                               const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype,
                               const void* input, void* output, const std::function<void*(size_t)>& scratch,
                               uint64_t first_outer, uint64_t end_outer) {
    if (!shape.elements || chains.empty()) return false;
    if (first_outer >= end_outer) return true;
    const bool full = first_outer == 0 && end_outer == shape.dims[0];
    for (const auto& chain : chains)
        if (chain.empty() || !std::all_of(chain.begin(), chain.end(), covers)) return false;
    for (size_t k = 0; k < chains.size();) {
        const size_t shared = last_trip(chains[k]);
        std::vector<std::vector<Pass>> tails;
        for (size_t c = k; c < chains.size() && tails.size() < most_chains; ++c) {
            const auto& chain = chains[c];
            if (last_trip(chain) != shared || !std::equal(chain.begin(), chain.begin() + static_cast<ptrdiff_t>(shared), chains[k].begin(), same_pass))
                break;
            tails.emplace_back(chain.begin() + static_cast<ptrdiff_t>(shared), chain.end());
            if (tails.size() > 1 && !one_trip(tails)) {
                tails.pop_back();
                break;
            }
        }
        const void* source = input;
        uint32_t dtype = in_dtype;
        if (shared) {
            if (!full) return false;
            const std::vector<Pass> passes(chains[k].begin(), chains[k].begin() + static_cast<ptrdiff_t>(shared));
            void* between = scratch(0);
            run_fused(shape, passes, in_dtype, out_dtype, input, between,
                      fused_stages(shape, passes) > 1 ? scratch(1) : nullptr);
            source = between;
            dtype = out_dtype;
        }
        std::vector<Chain> converted;
        for (const auto& tail : tails) converted.push_back(chain_of(tail.data(), tail.size()));
        const auto first = combine.begin() + static_cast<ptrdiff_t>(k);
        SliceRange sr = full ? SliceRange{} : SliceRange{first_outer, end_outer, 0, 0};
        run_stage(shape, std::move(converted), {first, first + static_cast<ptrdiff_t>(tails.size())}, dtype, out_dtype,
                  source, output, sr);
        k += tails.size();
    }
    return true;
}
#else
size_t fused_stages(const array::Shape&, const std::vector<Pass>&) { return 0; }
void run_fused(const array::Shape&, const std::vector<Pass>&, uint32_t, uint32_t, const void*, void*, void*) {}
void run_fused_range(const array::Shape&, const std::vector<Pass>&, uint32_t, uint32_t, const void*, void*, void*, uint64_t, uint64_t) {}
bool run_fused_composite(const array::Shape&, const std::vector<std::vector<Pass>>&, const std::vector<Combine>&,
                         uint32_t, uint32_t, const void*, void*, const std::function<void*(size_t)>&) {
    return false;
}
bool run_fused_composite_range(const array::Shape&, const std::vector<std::vector<Pass>>&, const std::vector<Combine>&,
                               uint32_t, uint32_t, const void*, void*, const std::function<void*(size_t)>&,
                               uint64_t, uint64_t) {
    return false;
}
#endif
} // namespace sm::detail::ndimage
