// Planner and encoder of the fused FFT convolution (kernels: fused_conv.metal).
//
// One axis and a short second input: overlap-save. A threadgroup transforms a
// block, multiplies it by the stored spectrum of the second input, transforms
// it back and writes the samples that are valid: one pass over memory.
// One axis and two long inputs: transforms of up to 2^22 points in two steps.
// Split both inputs into columns, convolve the rows, join the columns.
// Two axes: rows of both inputs to spectra (rows of zeros are never computed),
// one pass over the columns that transforms, multiplies and transforms back,
// and the rows that are kept back to samples. Overlap-save along either axis if
// that is cheaper; up to 8192 points per row and 16384 per column without it.
#include "fused_conv.hpp"
#include "fused_conv_kernels.h"
#include "core/cpu_neon.hpp"
#include "kernels/sm_kernels.h"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"
#if defined(__ARM_NEON)
#include "lane_fft.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sm::detail::signal::fused {
namespace {

constexpr int64_t group_points = SM_FCONV_POINTS;
constexpr uint32_t lengths = SM_FCONV_MAX_LOG_W + 1; // transforms of 4096, 2048, ... 256 points
constexpr int64_t max_long_points = int64_t{1} << (SM_FCONV_ROOT_LOG - 2);
// Smaller inputs load in less time than another command buffer takes.
constexpr uint64_t min_banded_elements = uint64_t{1} << 22;

// ---------------------------------------------------------------------------
// Costs in ns of GPU time per threadgroup, by log_w, measured on an M1 Ultra
// with 64 cores; [1] stores float64.

constexpr double line_ns[2][lengths] = {{200, 146, 140, 138, 121}, {264, 220, 209, 208, 214}};
constexpr double rows_ns[lengths] = {91, 130, 170, 169, 200};
constexpr double rows_inverse_ns[2][lengths] = {{159, 159, 207, 209, 260}, {255, 259, 266, 330, 400}};
constexpr double cols_ns[lengths] = {360, 320, 280, 330, 400};
constexpr double cols_stored_ns[lengths] = {200, 200, 200, 230, 280};
constexpr double split_ns[lengths] = {327, 250, 214, 207, 169};
constexpr double middle_ns[lengths] = {316, 287, 266, 257, 281};
constexpr double join_ns[2][lengths] = {{415, 266, 224, 186, 175}, {617, 288, 268, 256, 226}};
constexpr double pass_ns = 15e3;
constexpr double general_element_ns = 0.30; // the general engine, per real element of its transforms

// How one axis is cut into transforms.
struct Cut {
    uint32_t log_w = 0;  // of 4096 >> log_w points
    int64_t blocks = 1;
    int64_t step = 0;    // overlap-save: samples from block to block; 0 for a single block
    int64_t fold = 1;    // a single block of `fold` times 4096 points, as so many interleaved transforms
    bool overlap() const { return step != 0; }
    int64_t points() const { return group_points >> log_w; } // of a transform
    int64_t length() const { return points() * fold; }       // of a block
};
struct Plan {
    enum Kind { Line, Long, Plane } kind = Line;
    Cut x, y; // Long: x.log_w and y.log_w are the split's and the middle's, blocks and step those of x
    double cost = INFINITY;
};

// The ways to cut an axis into blocks of `scalars` samples per point.
std::vector<Cut> cuts(const Axis& axis, int64_t scalars, int64_t max_fold) {
    std::vector<Cut> found;
    for (int32_t log_w = SM_FCONV_MAX_LOG_W; log_w >= 0; --log_w) {
        Cut cut;
        cut.log_w = static_cast<uint32_t>(log_w);
        const int64_t block = cut.points() * scalars;
        if (axis.single_block() <= block) {
            found.push_back(cut);
            return found; // longer transforms only cost more
        }
        cut.step = block - axis.n2 + 1;
        if (cut.step < block / 4) continue;
        cut.blocks = ceil_div(axis.out, cut.step);
        found.push_back(cut);
    }
    for (int64_t fold = 2; fold <= max_fold; fold *= 2) {
        if (axis.single_block() > fold * group_points * scalars) continue;
        Cut cut;
        cut.fold = fold;
        found.push_back(cut);
        break;
    }
    return found;
}

Plan plan_line(const Problem& p) {
    Plan best;
    for (const Cut& cut : cuts(p.cols, p.scalars(), 1)) {
        const double groups = static_cast<double>(ceil_div(cut.blocks, int64_t{1} << cut.log_w));
        const double cost = 2 * pass_ns + groups * line_ns[p.wide][cut.log_w];
        if (cost < best.cost) best = {Plan::Line, cut, {}, cost};
    }
    for (uint32_t split = 0; split < lengths; ++split) {
        for (uint32_t middle = 0; middle < lengths; ++middle) {
            const int64_t points = (group_points >> split) * (group_points >> middle), block = points * p.scalars();
            if (points > max_long_points) continue;
            Cut x, y;
            x.log_w = split;
            y.log_w = middle;
            if (p.cols.single_block() > block) {
                x.step = block - p.cols.n2 + 1;
                if (x.step < block / 4) continue;
                x.blocks = ceil_div(p.cols.out, x.step);
            }
            const double groups = static_cast<double>(points / group_points), blocks = static_cast<double>(x.blocks);
            const double cost = pass_ns + groups * split_ns[split] +
                                blocks * (3 * pass_ns + groups * (split_ns[split] + middle_ns[middle] + join_ns[p.wide][split]));
            if (cost < best.cost) best = {Plan::Long, x, y, cost};
        }
    }
    return best;
}

// Whether the second spectrum is transformed along its columns once, for all
// blocks. Interleaved transforms are always done on the spot.
bool stores_kernel(const Cut& x, const Cut& y) { return y.fold == 1 && (y.overlap() || x.blocks > 1); }

Plan plan_plane(const Problem& p) {
    Plan best;
    // The kernels read at most 8192 rows of an input into interleaved transforms.
    const std::vector<Cut> ys = cuts(p.rows, 1, std::max(p.rows.n1, p.rows.n2) <= 2 * group_points ? 4 : 1);
    for (const Cut& x : cuts(p.cols, p.scalars(), 2)) {
        for (const Cut& y : ys) {
            const auto row_groups = [&](int64_t rows) { return static_cast<double>(ceil_div(rows, int64_t{1} << x.log_w) * x.fold); };
            const double col_groups = static_cast<double>(x.length() >> y.log_w), x_blocks = static_cast<double>(x.blocks);
            const double y_blocks = static_cast<double>(y.fold * y.blocks);
            const bool stored = stores_kernel(x, y);
            double cost = 4 * pass_ns + (x_blocks * row_groups(p.rows.n1) + row_groups(p.rows.n2)) * rows_ns[x.log_w] +
                          x_blocks * row_groups(p.rows.out) * rows_inverse_ns[p.wide][x.log_w];
            if (stored) cost += pass_ns + col_groups * (100 + x_blocks * y_blocks * cols_stored_ns[y.log_w]);
            else cost += col_groups * x_blocks * y_blocks * cols_ns[y.log_w];
            if (cost < best.cost) best = {Plan::Plane, x, y, cost};
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Constant tables (layout: fused_conv_kernels.h).

struct Tables {
    std::array<float, 2 * SM_FCONV_TABLE_VALUES> twiddles{};
    std::array<float, 2 * SM_FCONV_ROOT_VALUES> roots{};
};
const Tables& tables() {
    static const std::unique_ptr<const Tables> built = [] {
        auto t = std::make_unique<Tables>();
        const auto store = [](float* at, double turns) { // exp(-2 pi i turns)
            const double angle = -2.0 * std::numbers::pi * turns;
            at[0] = static_cast<float>(std::cos(angle));
            at[1] = static_cast<float>(std::sin(angle));
        };
        const auto fill = [&](uint32_t offset, uint32_t length, double shift) {
            for (uint32_t j = 0; j < length / 16; ++j) {
                float* row = t->twiddles.data() + 2 * (offset + 8 * j);
                for (uint32_t a = 0; a < 4; ++a) store(row + 2 * a, j * (a + shift) / length);
                for (uint32_t b = 1; b < 4; ++b) store(row + 2 * (3 + b), 4.0 * j * b / length);
            }
        };
        fill(SM_FCONV_TABLE_PLAIN, SM_FCONV_POINTS, 0.0);
        fill(SM_FCONV_TABLE_REAL, SM_FCONV_POINTS, -0.25);
        fill(SM_FCONV_TABLE_ODD, SM_FCONV_POINTS, 0.5);
        fill(SM_FCONV_TABLE_INNER, SM_FCONV_POINTS / 16, 0.0);
        fill(SM_FCONV_TABLE_QUARTER, SM_FCONV_POINTS, 0.25);
        fill(SM_FCONV_TABLE_REAL_EVEN, SM_FCONV_POINTS, -0.125);
        fill(SM_FCONV_TABLE_REAL_ODD, SM_FCONV_POINTS, 0.375);
        constexpr uint32_t half = SM_FCONV_ROOT_VALUES / 2;
        for (uint32_t e = 0; e < half; ++e) {
            store(t->roots.data() + 2 * e, e * 0x1p-24);
            store(t->roots.data() + 2 * (half + e), e * 0x1p-12);
        }
        return t;
    }();
    return *built;
}
// scale * exp(-2 pi i shift q / 16) for q < 16
void fill_edge(float (&edge)[32], double shift, double scale) {
    for (int q = 0; q < 16; ++q) {
        const double angle = -2.0 * std::numbers::pi * shift * q / 16.0;
        edge[2 * q] = static_cast<float>(scale * std::cos(angle));
        edge[2 * q + 1] = static_cast<float>(scale * std::sin(angle));
    }
}

// ---------------------------------------------------------------------------
// Encoding.

struct Variant {
    uint32_t log_w = 0;
    bool wide = false;
    uint32_t tile_rows = 0, tile_cols = 0;
    uint32_t kernel = SM_FCONV_KERNEL_TRANSFORM;
    uint32_t fold = 1; // of the columns
    bool short_in = false, inside = false, pieces = false, long_rows = false;
};
MTL::ComputePipelineState* pipeline_for(const char* kernel, const Variant& v, bool complex) {
    char key[48];
    std::snprintf(key, sizeof(key), "%u%d%d%u%u%u%u%d%d%d%d", v.log_w, complex, v.wide, v.tile_rows, v.tile_cols, v.kernel,
                  v.fold, v.short_in, v.inside, v.pieces, v.long_rows);
    using gpu::Constant;
    const gpu::Specialization specialization{
        key,
        {Constant::of(SM_FCONV_FC_LOG_W, v.log_w), Constant::of(SM_FCONV_FC_COMPLEX, complex),
         Constant::of(SM_FCONV_FC_WIDEN, v.wide), Constant::of(SM_FCONV_FC_TILE_ROWS, v.tile_rows),
         Constant::of(SM_FCONV_FC_TILE_COLS, v.tile_cols), Constant::of(SM_FCONV_FC_KERNEL, v.kernel),
         Constant::of(SM_FCONV_FC_FOLD, v.fold), Constant::of(SM_FCONV_FC_SHORT_IN, v.short_in),
         Constant::of(SM_FCONV_FC_INSIDE, v.inside), Constant::of(SM_FCONV_FC_PIECES, v.pieces),
         Constant::of(SM_FCONV_FC_LONG_ROWS, v.long_rows)}};
    return gpu::resolve_pipeline(kernel, &specialization);
}

bool fconv_can_wait_flag() noexcept {
    static const bool ok = []() noexcept {
        const char* val = std::getenv("MTL_SHADER_VALIDATION");
        if (val && *val && std::strcmp(val, "0") != 0) return false;
        const char* dbg = std::getenv("MTL_DEBUG_LAYER");
        if (dbg && *dbg && std::strcmp(dbg, "0") != 0) return false;
        const char* sync = std::getenv("SCIMETAL_GPU_SYNC");
        if (sync && std::strcmp(sync, "wait") == 0) return false;
        const char* tr = std::getenv("SCIMETAL_GPU_TRACE");
        if (tr && *tr && std::strcmp(tr, "0") != 0) return false;
        return true;
    }();
    return ok;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
// Permutation from GPU sm_fconv_rows (log_w=0, shift=-1/4) digit-reversed bin
// index -> lane_fft<float> 4096-point paired_table bin index.
const std::array<uint16_t, SM_FCONV_POINTS>& cpu_of_gpu_4096() {
    static const std::array<uint16_t, SM_FCONV_POINTS> inv_perm = [] {
        std::array<uint16_t, SM_FCONV_POINTS> gpu_of_freq{};
        for (uint32_t b = 0; b < SM_FCONV_POINTS; ++b) {
            const uint32_t k0 = b >> 8;
            const uint32_t k1 = (b >> 4) & 15u;
            const uint32_t r = b & 15u;
            const uint32_t k2 = (r >> 2) | ((r & 3u) << 2);
            const uint32_t k = k0 + 16u * k1 + 256u * k2;
            gpu_of_freq[k] = static_cast<uint16_t>(b);
        }
        const auto& turns = lane_fft::paired_table<float>().turns[6];
        std::array<uint16_t, SM_FCONV_POINTS> out{};
        for (uint32_t p = 0; p < SM_FCONV_POINTS; ++p) {
            const uint32_t m = static_cast<uint32_t>(std::llround(turns[p] * 4096.0 - 0.25)) & 4095u;
            const uint32_t k = (4096u - m) & 4095u;
            out[gpu_of_freq[k]] = static_cast<uint16_t>(p);
        }
        return out;
    }();
    return inv_perm;
}

void cpu_store_4rows_4096(const float* __restrict buf, int64_t r0, int64_t rows_out, int64_t cols_out,
                          float scale, bool wide, uint8_t* __restrict out_raw) noexcept {
    constexpr int64_t M = SM_FCONV_POINTS;
    const float32x4_t vscale = vdupq_n_f32(scale);
    const int64_t active = std::min<int64_t>(4, rows_out - r0);
    if (active <= 0) return;

    auto write_half = [&](int64_t col_base, int64_t half_len, bool imag) SM_INLINE_LAMBDA {
        const int64_t vec_end = (half_len / 8) * 8;
        const int64_t part_off = imag ? 4 : 0;
        for (int64_t j = 0; j < vec_end; j += 8) {
            float32x4_t a0[4] = {
                vld1q_f32(buf + (j + 0) * 8 + part_off), vld1q_f32(buf + (j + 1) * 8 + part_off),
                vld1q_f32(buf + (j + 2) * 8 + part_off), vld1q_f32(buf + (j + 3) * 8 + part_off)};
            float32x4_t a1[4] = {
                vld1q_f32(buf + (j + 4) * 8 + part_off), vld1q_f32(buf + (j + 5) * 8 + part_off),
                vld1q_f32(buf + (j + 6) * 8 + part_off), vld1q_f32(buf + (j + 7) * 8 + part_off)};
            lane_fft::transpose(a0);
            lane_fft::transpose(a1);
            for (int64_t l = 0; l < active; ++l) {
                const float32x4_t u0 = vmulq_f32(a0[l], vscale);
                const float32x4_t u1 = vmulq_f32(a1[l], vscale);
                const int64_t idx = (r0 + l) * cols_out + col_base + j;
                if (wide) {
                    auto* dst = reinterpret_cast<double*>(out_raw) + idx;
                    cpu::stream_pair(dst, vcvt_f64_f32(vget_low_f32(u0)), vcvt_high_f64_f32(u0));
                    cpu::stream_pair(dst + 4, vcvt_f64_f32(vget_low_f32(u1)), vcvt_high_f64_f32(u1));
                } else {
                    auto* dst = reinterpret_cast<float*>(out_raw) + idx;
                    cpu::stream_pair(dst, vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u1));
                }
            }
        }
        for (int64_t j = vec_end; j < half_len; ++j) {
            const float* pt = buf + j * 8 + part_off;
            for (int64_t l = 0; l < active; ++l) {
                const float val = pt[l] * scale;
                const int64_t idx = (r0 + l) * cols_out + col_base + j;
                if (wide) reinterpret_cast<double*>(out_raw)[idx] = static_cast<double>(val);
                else reinterpret_cast<float*>(out_raw)[idx] = val;
            }
        }
    };
    write_half(0, std::min<int64_t>(M, cols_out), false);
    if (cols_out > M) write_half(M, std::min<int64_t>(M, cols_out - M), true);
}

// Compute paired inverse rows [pair_begin, 4096) and [pair_begin + 4096, rows_out)
// directly from GPU's fold=2 product_ buffer onto result_ on 16 P-cores!
// Reads 16 consecutive rows (= 1 exact 128-byte cache line per bin) in strictly
// sequential bin order b = 0..4095 for 100% cacheline utilization and prefetching.
void cpu_rows_inverse_fold2(const float* __restrict src, uint8_t* __restrict out_raw,
                            int64_t pair_begin, int64_t rows_out, int64_t cols_out,
                            int64_t stride1, float scale, bool wide) {
    constexpr int64_t M = SM_FCONV_POINTS;
    const auto& inv_perm = cpu_of_gpu_4096();
    const auto& tbl = lane_fft::paired_table<float>();
    const lane_fft::Length len = lane_fft::Length::of(12);
    const int64_t halves = (M - pair_begin) / 16;
    if (halves <= 0) return;
    std::atomic<int64_t> next{0};
    parallel::run_lanes(parallel::hardware_lanes(), [&](unsigned) {
        alignas(64) static thread_local float buf_lo[4][M * 8];
        alignas(64) static thread_local float buf_hi[4][M * 8];
        for (;;) {
            const int64_t h = next.fetch_add(1, std::memory_order_relaxed);
            if (h >= halves) break;
            const int64_t r0 = pair_begin + h * 16;
            const int64_t rt = r0 >> 5;
            const int64_t rl = r0 & 31; // 0 or 16 -> 128B cacheline aligned!
            const float* __restrict base = src + 2 * (rt * (2 * stride1) + rl);
            const bool need_hi = (r0 + M < rows_out);
            if (need_hi) {
                for (int64_t b = 0; b < M; ++b) {
                    const uint64_t p_off = static_cast<uint64_t>(inv_perm[static_cast<size_t>(b)]) * 8;
                    const float* __restrict p0 = base + (static_cast<uint64_t>(b) << 7);
                    const float* __restrict p1 = p0 + 64;
#pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        const float32x4x2_t a = vld2q_f32(p0 + q * 8);
                        const float32x4x2_t bv = vld2q_f32(p1 + q * 8);
                        vst1q_f32(buf_lo[q] + p_off, vaddq_f32(a.val[0], bv.val[0]));
                        vst1q_f32(buf_lo[q] + p_off + 4, vaddq_f32(a.val[1], bv.val[1]));
                        vst1q_f32(buf_hi[q] + p_off, vsubq_f32(a.val[0], bv.val[0]));
                        vst1q_f32(buf_hi[q] + p_off + 4, vsubq_f32(a.val[1], bv.val[1]));
                    }
                }
            } else {
                for (int64_t b = 0; b < M; ++b) {
                    const uint64_t p_off = static_cast<uint64_t>(inv_perm[static_cast<size_t>(b)]) * 8;
                    const float* __restrict p0 = base + (static_cast<uint64_t>(b) << 7);
                    const float* __restrict p1 = p0 + 64;
#pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        const float32x4x2_t a = vld2q_f32(p0 + q * 8);
                        const float32x4x2_t bv = vld2q_f32(p1 + q * 8);
                        vst1q_f32(buf_lo[q] + p_off, vaddq_f32(a.val[0], bv.val[0]));
                        vst1q_f32(buf_lo[q] + p_off + 4, vaddq_f32(a.val[1], bv.val[1]));
                    }
                }
            }
            for (int q = 0; q < 4; ++q) {
                lane_fft::inverse<float>(buf_lo[q], len, tbl);
                cpu_store_4rows_4096(buf_lo[q], r0 + q * 4, rows_out, cols_out, scale, wide, out_raw);
                if (r0 + q * 4 + M < rows_out) {
                    lane_fft::inverse<float>(buf_hi[q], len, tbl);
                    cpu_store_4rows_4096(buf_hi[q], r0 + q * 4 + M, rows_out, cols_out, scale, wide, out_raw);
                }
            }
        }
    });
    std::atomic_thread_fence(std::memory_order_release);
}

// Compute fold==2 column convolutions for columns [col_begin, width) directly
// from GPU's spectrum1_/spectrum2_ into product_[0]/product_[1] on 16 P-cores!
// Uses two L1-resident 4096-pt transforms (cyclic u=0 -> product_[0],
// negacyclic u=2 -> product_[1]) instead of one 8192-pt transform, keeping
// each active 4-lane FFT buffer at 128 KiB (fits Apple M1 Firestorm L1D!).
const std::array<float, 2 * SM_FCONV_POINTS>& negacyclic_twiddles_4096() {
    static const std::array<float, 2 * SM_FCONV_POINTS> tw = [] {
        std::array<float, 2 * SM_FCONV_POINTS> out{};
        constexpr double step = -std::numbers::pi / static_cast<double>(SM_FCONV_POINTS);
        for (uint32_t r = 0; r < SM_FCONV_POINTS; ++r) {
            const double ang = step * static_cast<double>(r);
            out[2 * r] = static_cast<float>(std::cos(ang));
            out[2 * r + 1] = static_cast<float>(std::sin(ang));
        }
        return out;
    }();
    return tw;
}

void cpu_cols_fold2(const float* __restrict s1, const float* __restrict s2, float* __restrict prod,
                    int64_t col_begin, int64_t width, int64_t rows1, int64_t rows2,
                    int64_t stride1, int64_t stride2) {
    constexpr int64_t M = SM_FCONV_POINTS;
    const auto& tbl = lane_fft::plain_table<float>();
    const lane_fft::Length len = lane_fft::Length::of(12); // 4096-pt -> 128 KiB L1D resident!
    const float* const tw = negacyclic_twiddles_4096().data();
    const int64_t groups = (width - col_begin) / 4;
    if (groups <= 0) return;
    std::atomic<int64_t> next{0};
    parallel::run_lanes(parallel::hardware_lanes(), [&](unsigned) {
        alignas(64) static thread_local float raw1[M * 8];
        alignas(64) static thread_local float raw2[M * 8];
        alignas(64) static thread_local float buf1[M * 8];
        alignas(64) static thread_local float buf2[M * 8];
        auto load_col_4 = [&](const float* __restrict src, int64_t rows, int64_t stride, int64_t c0, float* __restrict dst) SM_INLINE_LAMBDA {
            const int64_t rtiles = (rows + 31) >> 5;
            for (int64_t rt = 0; rt < rtiles; ++rt) {
                if (rt + 2 < rtiles) {
                    const float* pf = src + 2 * ((rt + 2) * stride + (c0 << 5));
                    __builtin_prefetch(pf, 0, 1);
                    __builtin_prefetch(pf + 32, 0, 1);
                    __builtin_prefetch(pf + 64, 0, 1);
                    __builtin_prefetch(pf + 96, 0, 1);
                    __builtin_prefetch(pf + 128, 0, 1);
                    __builtin_prefetch(pf + 160, 0, 1);
                    __builtin_prefetch(pf + 192, 0, 1);
                    __builtin_prefetch(pf + 224, 0, 1);
                }
                const int64_t r_base = rt << 5;
                const int64_t r_cnt = std::min<int64_t>(32, rows - r_base);
                const float* __restrict tbase = src + 2 * (rt * stride + (c0 << 5));
                int64_t rl = 0;
                for (; rl + 4 <= r_cnt; rl += 4) {
                    float32x4_t re[4], im[4];
#pragma clang loop unroll(full)
                    for (int l = 0; l < 4; ++l) {
                        const float32x4x2_t v = vld2q_f32(tbase + l * 64 + rl * 2);
                        re[l] = v.val[0];
                        im[l] = v.val[1];
                    }
                    lane_fft::transpose(re);
                    lane_fft::transpose(im);
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        vst1q_f32(dst + (r_base + rl + k) * 8, re[k]);
                        vst1q_f32(dst + (r_base + rl + k) * 8 + 4, im[k]);
                    }
                }
                for (; rl < r_cnt; ++rl) {
                    float* d = dst + (r_base + rl) * 8;
                    for (int l = 0; l < 4; ++l) {
                        d[l] = tbase[l * 64 + rl * 2];
                        d[l + 4] = tbase[l * 64 + rl * 2 + 1];
                    }
                }
            }
            if (rows < M) std::memset(dst + rows * 8, 0, static_cast<size_t>((M - rows) * 8) * sizeof(float));
        };
        auto twist_copy = [&](const float* __restrict src, int64_t rows, float* __restrict dst) SM_INLINE_LAMBDA {
            for (int64_t r = 0; r < rows; ++r) {
                const float32x4_t c = vdupq_n_f32(tw[2 * r]);
                const float32x4_t s = vdupq_n_f32(tw[2 * r + 1]);
                const float32x4_t xr = vld1q_f32(src + r * 8);
                const float32x4_t xi = vld1q_f32(src + r * 8 + 4);
                vst1q_f32(dst + r * 8, vfmsq_f32(vmulq_f32(xr, c), xi, s));
                vst1q_f32(dst + r * 8 + 4, vfmaq_f32(vmulq_f32(xr, s), xi, c));
            }
            if (rows < M) std::memset(dst + rows * 8, 0, static_cast<size_t>((M - rows) * 8) * sizeof(float));
        };
        auto store_fold = [&](const float* __restrict src, float* __restrict dst_base, int64_t c0, int64_t blk_g, bool untwist) SM_INLINE_LAMBDA {
            for (int64_t rt = 0; rt < (M >> 5); ++rt) {
                const int64_t r_base = rt << 5;
                float* __restrict dst = dst_base + 2 * (rt * (2 * stride1) + (c0 << 6) + (blk_g << 5));
                for (int64_t rl = 0; rl < 32; rl += 4) {
                    float32x4_t rr[4], ii[4];
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        const int64_t r = r_base + rl + k;
                        const float32x4_t xr = vld1q_f32(src + r * 8);
                        const float32x4_t xi = vld1q_f32(src + r * 8 + 4);
                        if (untwist) {
                            const float32x4_t c = vdupq_n_f32(tw[2 * r]);
                            const float32x4_t s = vdupq_n_f32(tw[2 * r + 1]);
                            rr[k] = vfmaq_f32(vmulq_f32(xr, c), xi, s);
                            ii[k] = vfmsq_f32(vmulq_f32(xi, c), xr, s);
                        } else {
                            rr[k] = xr;
                            ii[k] = xi;
                        }
                    }
                    lane_fft::transpose(rr);
                    lane_fft::transpose(ii);
#pragma clang loop unroll(full)
                    for (int l = 0; l < 4; ++l) {
                        const float32x4_t za = vzip1q_f32(rr[l], ii[l]);
                        const float32x4_t zb = vzip2q_f32(rr[l], ii[l]);
                        cpu::stream_pair(dst + l * 128 + rl * 2, vreinterpretq_f64_f32(za), vreinterpretq_f64_f32(zb));
                    }
                }
            }
        };
        for (;;) {
            const int64_t g = next.fetch_add(1, std::memory_order_relaxed);
            if (g >= groups) break;
            const int64_t c0 = col_begin + g * 4;
            load_col_4(s1, rows1, stride1, c0, raw1);
            load_col_4(s2, rows2, stride2, c0, raw2);
            // u = 2: negacyclic 4096-pt convolution -> blk_g=1 (reads raw1/raw2 into buf1/buf2)
            twist_copy(raw1, rows1, buf1);
            twist_copy(raw2, rows2, buf2);
            lane_fft::forward<float>(buf2, len, tbl);
            lane_fft::convolve<float>(buf1, len, tbl, lane_fft::LaneSpectrum<float>{buf2}, [] {});
            store_fold(buf1, prod, c0, 1, /*untwist=*/true);
            // u = 0: cyclic 4096-pt convolution -> blk_g=0 (in-place on raw1/raw2, zero memcpy!)
            lane_fft::forward<float>(raw2, len, tbl);
            lane_fft::convolve<float>(raw1, len, tbl, lane_fft::LaneSpectrum<float>{raw2}, [] {});
            store_fold(raw1, prod, c0, 0, /*untwist=*/false);
        }
    });
    std::atomic_thread_fence(std::memory_order_release);
}

// Compute forward 4096-pt real right-angle row FFTs for rows [row_begin, rows_in)
// directly from float64/float32 input into GPU's tiled spectrum1_ (tile_rows=5, tile_cols=0),
// skipping the first_ copy buffer completely and tracking input peak/nonfinite for A5!
void cpu_rows_forward_4096(const void* __restrict in_raw, bool wide, int64_t row_begin, int64_t rows_in,
                           int64_t cols_in, int64_t stride1, float* __restrict spec_dst,
                           array::ConvertReport& report) {
    constexpr int64_t M = SM_FCONV_POINTS;
    const auto& inv_perm = cpu_of_gpu_4096();
    const auto& tbl = lane_fft::paired_table<float>();
    const lane_fft::Length len = lane_fft::Length::of(12);
    const int64_t halves = (rows_in - row_begin + 15) / 16;
    if (halves <= 0) return;
    std::array<array::ConvertReport, parallel::max_lanes> seen{};
    std::atomic<int64_t> next{0};
    parallel::run_lanes(parallel::hardware_lanes(), [&](unsigned lane) {
        alignas(64) static thread_local float buf[4][M * 8];
        double peak = 0.0;
        bool nonfinite = false;
        const float64x2_t dzero = vdupq_n_f64(0.0);
        const float32x4_t fzero = vdupq_n_f32(0.0f);
        for (;;) {
            const int64_t h = next.fetch_add(1, std::memory_order_relaxed);
            if (h >= halves) break;
            const int64_t r0 = row_begin + h * 16;
            const int64_t r_cnt = std::min<int64_t>(16, rows_in - r0);
            const int64_t rt = r0 >> 5;
            const int64_t rl = r0 & 31; // 0 or 16 -> 128B cacheline aligned!
            const int64_t nq = (r_cnt + 3) / 4;
            for (int64_t q = 0; q < nq; ++q) {
                const int64_t rq0 = r0 + q * 4;
                const int64_t active = std::min<int64_t>(4, rows_in - rq0);
                float* __restrict b = buf[q];
                const int64_t vec_end = (cols_in / 4) * 4;
                const float32x4_t zf = vdupq_n_f32(0.0f);
                if (wide) {
                    float64x2_t p0 = dzero, p1 = dzero;
                    const double* ptrs[4];
                    for (int64_t l = 0; l < 4; ++l)
                        ptrs[l] = static_cast<const double*>(in_raw) + (rq0 + std::min(l, active - 1)) * cols_in;
                    for (int64_t j = 0; j < vec_end; j += 4) {
                        float32x4_t v[4];
#pragma clang loop unroll(full)
                        for (int l = 0; l < 4; ++l) {
                            if (l < active) {
                                const auto a = cpu::stream_load<float64x2_t>(ptrs[l] + j);
                                p0 = vmaxq_f64(p0, vabdq_f64(a.a, dzero));
                                p1 = vmaxq_f64(p1, vabdq_f64(a.b, dzero));
                                v[l] = vcvt_high_f32_f64(vcvt_f32_f64(a.a), a.b);
                            } else {
                                v[l] = zf;
                            }
                        }
                        lane_fft::transpose(v);
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            vst1q_f32(b + (j + k) * 8, v[k]);
                            vst1q_f32(b + (j + k) * 8 + 4, zf);
                        }
                    }
                    const float64x2_t pm = vmaxq_f64(p0, p1);
                    const double l0 = vgetq_lane_f64(pm, 0), l1 = vgetq_lane_f64(pm, 1);
                    if (!std::isfinite(l0) || !std::isfinite(l1)) nonfinite = true;
                    else peak = std::max(peak, std::max(l0, l1));
                    for (int64_t j = vec_end; j < cols_in; ++j) {
                        for (int64_t l = 0; l < 4; ++l) {
                            const double x = (l < active) ? ptrs[l][j] : 0.0;
                            const double ax = std::fabs(x);
                            if (!std::isfinite(ax)) nonfinite = true;
                            else if (ax > peak) peak = ax;
                            b[j * 8 + l] = static_cast<float>(x);
                            b[j * 8 + 4 + l] = 0.0f;
                        }
                    }
                } else {
                    float32x4_t pf = fzero;
                    const float* ptrs[4];
                    for (int64_t l = 0; l < 4; ++l)
                        ptrs[l] = static_cast<const float*>(in_raw) + (rq0 + std::min(l, active - 1)) * cols_in;
                    for (int64_t j = 0; j < vec_end; j += 4) {
                        float32x4_t v[4];
#pragma clang loop unroll(full)
                        for (int l = 0; l < 4; ++l) {
                            if (l < active) {
                                v[l] = vld1q_f32(ptrs[l] + j);
                                pf = vmaxq_f32(pf, vabdq_f32(v[l], fzero));
                            } else {
                                v[l] = zf;
                            }
                        }
                        lane_fft::transpose(v);
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            vst1q_f32(b + (j + k) * 8, v[k]);
                            vst1q_f32(b + (j + k) * 8 + 4, zf);
                        }
                    }
                    const float mv = vmaxvq_f32(pf);
                    if (!std::isfinite(mv)) nonfinite = true;
                    else peak = std::max(peak, static_cast<double>(mv));
                    for (int64_t j = vec_end; j < cols_in; ++j) {
                        for (int64_t l = 0; l < 4; ++l) {
                            const float x = (l < active) ? ptrs[l][j] : 0.0f;
                            const double ax = std::fabs(static_cast<double>(x));
                            if (!std::isfinite(ax)) nonfinite = true;
                            else if (ax > peak) peak = ax;
                            b[j * 8 + l] = x;
                            b[j * 8 + 4 + l] = 0.0f;
                        }
                    }
                }
                if (cols_in < M) std::memset(b + cols_in * 8, 0, static_cast<size_t>((M - cols_in) * 8) * sizeof(float));
                lane_fft::forward<float>(b, len, tbl);
            }
            float* __restrict base = spec_dst + 2 * (rt * stride1 + rl);
            if (r_cnt == 16) {
                for (int64_t bin = 0; bin < M; ++bin) {
                    const uint32_t p = inv_perm[static_cast<size_t>(bin)];
                    const uint64_t p_off = static_cast<uint64_t>(p) * 8;
                    const uint32x4_t sgn = vdupq_n_u32(static_cast<uint32_t>(__builtin_parity(p)) << 31);
                    float* __restrict dst = base + (static_cast<uint64_t>(bin) << 6);
#pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        const float32x4_t re = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(buf[q] + p_off)), sgn));
                        const float32x4_t im = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(buf[q] + p_off + 4)), sgn));
                        cpu::stream_pair(dst + q * 8, vreinterpretq_f64_f32(vzip1q_f32(re, im)),
                                         vreinterpretq_f64_f32(vzip2q_f32(re, im)));
                    }
                }
            } else {
                for (int64_t bin = 0; bin < M; ++bin) {
                    const uint32_t p = inv_perm[static_cast<size_t>(bin)];
                    const uint64_t p_off = static_cast<uint64_t>(p) * 8;
                    const float sgn = __builtin_parity(p) ? -1.0f : 1.0f;
                    float* __restrict dst = base + (static_cast<uint64_t>(bin) << 6);
                    for (int64_t l = 0; l < r_cnt; ++l) {
                        dst[2 * l] = sgn * buf[l >> 2][p_off + (l & 3)];
                        dst[2 * l + 1] = sgn * buf[l >> 2][p_off + 4 + (l & 3)];
                    }
                }
            }
        }
        seen[lane].has_nonfinite = nonfinite;
        seen[lane].max_finite = peak;
        seen[lane].max_magnitude = peak;
    });
    std::atomic_thread_fence(std::memory_order_release);
    for (const auto& s : seen) {
        report.has_nonfinite |= s.has_nonfinite;
        report.max_finite = std::max(report.max_finite, s.max_finite);
        report.max_magnitude = std::max(report.max_magnitude, s.max_magnitude);
    }
}
#endif

class Run {
public:
    Run(sm_context* context, const Problem& problem, const Plan& plan, bool allow_hetero)
        : context_(context), p_(problem), plan_(plan), allow_hetero_(allow_hetero),
          use_flag_(fconv_can_wait_flag()) {
        const bool longer = plan.kind == Plan::Plane && (plan.x.fold > 1 || plan.y.fold > 1);
        twiddles_ = table(tables().twiddles.data(), (longer ? SM_FCONV_TABLE_VALUES : SM_FCONV_TABLE_BASIC_VALUES) * 2 * sizeof(float));
        if (use_flag_) {
            static std::atomic<uint32_t> ticket_seq{1};
            ticket_ = ticket_seq.fetch_add(1, std::memory_order_relaxed);
            if (!ticket_) ticket_ = ticket_seq.fetch_add(1, std::memory_order_relaxed);
            // 3 cacheline-separated flag slots (slots 0..2) for multi-stage sync!
            flag_buf_ = allocate_scratch(context_, 3 * 128, Fill::unfilled);
            uint8_t* raw = mutable_data(flag_buf_.get());
            for (int s = 0; s < 3; ++s) {
                flag_slots_[s] = reinterpret_cast<volatile uint32_t*>(raw + s * 128);
                *flag_slots_[s] = 0;
            }
            flag_ptr_ = flag_slots_[0];
        }
    }
    // The result, or null if the values do not allow it.
    BufferPtr run() {
        switch (plan_.kind) {
        case Plan::Line: line(); break;
        case Plan::Long: long_line(); break;
        case Plan::Plane: plane(); break;
        }
        trace_mark("loaded");
        const bool fine = values_fit();
        if (!fine) {
            batches_.clear(); // waits
        } else if (signaled_ && !batches_.empty()) {
            batches_.back()->wait_flag(flag_ptr_, ticket_);
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            for (size_t i = 0; i + 1 < batches_.size(); ++i) batches_[i]->wait_flag(flag_ptr_, ticket_);
        } else {
            for (auto& batch : batches_) batch->wait();
        }
        trace_mark("waited");
        return fine ? std::move(result_) : BufferPtr{};
    }

private:
    uint64_t sample_bytes() const { return (p_.complex ? 2 : 1) * (p_.wide ? 8 : 4); }
    double shift() const { return p_.complex ? 0.0 : -0.25; }
    BufferPtr table(const float* values, size_t bytes) {
        BufferPtr buffer = allocate_scratch(context_, bytes, Fill::scratch);
        std::memcpy(mutable_data(buffer.get()), values, bytes);
        return buffer;
    }
    // The largest buffers come first and the result after them, so that none
    // takes the storage which the last call of this size left for another.
    BufferPtr spectrum(int64_t values) { return allocate_scratch(context_, static_cast<uint64_t>(values) * 8, Fill::scratch); }
    void allocate_result() {
        result_ = array::allocate(context_, static_cast<uint64_t>(p_.rows.out * p_.cols.out) * sample_bytes());
    }
    gpu::Binding bind(const BufferPtr& buffer) const { return gpu::bind(buffer.get(), context_); }

    template <class Params>
    void dispatch(gpu::Batch& batch, const char* kernel, const Variant& variant, const Params& params,
                  std::initializer_list<gpu::Binding> buffers, int64_t groups_x, int64_t groups_y = 1) {
        gpu::Grid grid;
        grid.groups[0] = static_cast<uint64_t>(groups_x);
        grid.groups[1] = static_cast<uint64_t>(groups_y);
        grid.threads[0] = SM_FCONV_THREADS;
        batch.dispatch(pipeline_for(kernel, variant, p_.complex), &params, sizeof(Params), buffers.begin(),
                       buffers.size(), grid);
    }
    gpu::Batch& new_batch() {
        batches_.push_back(std::make_unique<gpu::Batch>(context_));
        if (use_flag_) batches_.back()->keep_resources();
        return *batches_.back();
    }
    void append_signal_slot(gpu::Batch& batch, int slot) {
        if (!use_flag_) return;
        static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
        const SMGateParams gp{ticket_, 0};
        gpu::Binding gb = gpu::bind(flag_buf_.get(), context_);
        gb.offset += static_cast<uint64_t>(slot) * 128;
        batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
    }
    void append_signal(gpu::Batch& batch) {
        if (!use_flag_ || signaled_) return;
        if (plan_.cost >= 3.5e6) return; // avoid 4ms busy-poll timeout on huge non-split calls
        append_signal_slot(batch, 0);
        flag_ptr_ = flag_slots_[0];
        signaled_ = true;
    }

    static void stream_convert_f64_f32(const double* __restrict in, float* __restrict out, uint64_t count,
                                       bool use_stream, array::ConvertReport& report) noexcept {
        uint64_t i = 0;
        double peak = 0.0;
        bool nonfinite = false;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float64x2_t zero = vdupq_n_f64(0.0);
        float64x2_t p0 = zero, p1 = zero, p2 = zero, p3 = zero;
        if (use_stream) {
            for (; i + 8 <= count; i += 8) {
                const auto a = cpu::stream_load<float64x2_t>(in + i);
                const auto b = cpu::stream_load<float64x2_t>(in + i + 4);
                const float32x4_t f0 = vcvt_high_f32_f64(vcvt_f32_f64(a.a), a.b);
                const float32x4_t f1 = vcvt_high_f32_f64(vcvt_f32_f64(b.a), b.b);
                cpu::stream_pair(out + i, vreinterpretq_f64_f32(f0), vreinterpretq_f64_f32(f1));
                p0 = vmaxq_f64(p0, vabdq_f64(a.a, zero));
                p1 = vmaxq_f64(p1, vabdq_f64(a.b, zero));
                p2 = vmaxq_f64(p2, vabdq_f64(b.a, zero));
                p3 = vmaxq_f64(p3, vabdq_f64(b.b, zero));
            }
        } else {
            for (; i + 8 <= count; i += 8) {
                const float64x2_t v0 = vld1q_f64(in + i), v1 = vld1q_f64(in + i + 2);
                const float64x2_t v2 = vld1q_f64(in + i + 4), v3 = vld1q_f64(in + i + 6);
                vst1q_f32(out + i, vcvt_high_f32_f64(vcvt_f32_f64(v0), v1));
                vst1q_f32(out + i + 4, vcvt_high_f32_f64(vcvt_f32_f64(v2), v3));
                p0 = vmaxq_f64(p0, vabdq_f64(v0, zero));
                p1 = vmaxq_f64(p1, vabdq_f64(v1, zero));
                p2 = vmaxq_f64(p2, vabdq_f64(v2, zero));
                p3 = vmaxq_f64(p3, vabdq_f64(v3, zero));
            }
        }
        const float64x2_t pm = vmaxq_f64(vmaxq_f64(p0, p1), vmaxq_f64(p2, p3));
        const double l0 = vgetq_lane_f64(pm, 0), l1 = vgetq_lane_f64(pm, 1);
        if (!std::isfinite(l0) || !std::isfinite(l1)) nonfinite = true;
        else peak = std::max(l0, l1);
#endif
        for (; i < count; ++i) {
            const double x = in[i];
            out[i] = static_cast<float>(x);
            const double ax = std::fabs(x);
            if (!std::isfinite(ax)) nonfinite = true;
            else if (ax > peak) peak = ax;
        }
        report.has_nonfinite |= nonfinite;
        if (peak > report.max_finite) report.max_finite = peak;
        if (peak > report.max_magnitude) report.max_magnitude = peak;
    }

    static void stream_copy_f32(const float* __restrict in, float* __restrict out, uint64_t count,
                                bool use_stream, array::ConvertReport& report) noexcept {
        uint64_t i = 0;
        double peak = 0.0;
        bool nonfinite = false;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        float32x4_t p0 = zero, p1 = zero, p2 = zero, p3 = zero;
        if (use_stream) {
            for (; i + 16 <= count; i += 16) {
                const auto a = cpu::stream_load<float32x4_t>(in + i);
                const auto b = cpu::stream_load<float32x4_t>(in + i + 8);
                cpu::stream_pair(out + i, vreinterpretq_f64_f32(a.a), vreinterpretq_f64_f32(a.b));
                cpu::stream_pair(out + i + 8, vreinterpretq_f64_f32(b.a), vreinterpretq_f64_f32(b.b));
                p0 = vmaxq_f32(p0, vabdq_f32(a.a, zero));
                p1 = vmaxq_f32(p1, vabdq_f32(a.b, zero));
                p2 = vmaxq_f32(p2, vabdq_f32(b.a, zero));
                p3 = vmaxq_f32(p3, vabdq_f32(b.b, zero));
            }
        } else {
            for (; i + 16 <= count; i += 16) {
                const float32x4_t v0 = vld1q_f32(in + i), v1 = vld1q_f32(in + i + 4);
                const float32x4_t v2 = vld1q_f32(in + i + 8), v3 = vld1q_f32(in + i + 12);
                vst1q_f32(out + i, v0);
                vst1q_f32(out + i + 4, v1);
                vst1q_f32(out + i + 8, v2);
                vst1q_f32(out + i + 12, v3);
                p0 = vmaxq_f32(p0, vabdq_f32(v0, zero));
                p1 = vmaxq_f32(p1, vabdq_f32(v1, zero));
                p2 = vmaxq_f32(p2, vabdq_f32(v2, zero));
                p3 = vmaxq_f32(p3, vabdq_f32(v3, zero));
            }
        }
        const float32x4_t pm = vmaxq_f32(vmaxq_f32(p0, p1), vmaxq_f32(p2, p3));
        const float mv = vmaxvq_f32(pm);
        if (!std::isfinite(mv)) nonfinite = true;
        else peak = static_cast<double>(mv);
#endif
        for (; i < count; ++i) {
            const float x = in[i];
            out[i] = x;
            const double ax = std::fabs(static_cast<double>(x));
            if (!std::isfinite(ax)) nonfinite = true;
            else if (ax > peak) peak = ax;
        }
        report.has_nonfinite |= nonfinite;
        if (peak > report.max_finite) report.max_finite = peak;
        if (peak > report.max_magnitude) report.max_magnitude = peak;
    }

    static void scan_only_f32(const float* __restrict in, uint64_t count, array::ConvertReport& report) noexcept {
        uint64_t i = 0;
        double peak = 0.0;
        bool nonfinite = false;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        float32x4_t p0 = zero, p1 = zero, p2 = zero, p3 = zero;
        for (; i + 16 <= count; i += 16) {
            const auto a = cpu::stream_load<float32x4_t>(in + i);
            const auto b = cpu::stream_load<float32x4_t>(in + i + 8);
            p0 = vmaxq_f32(p0, vabdq_f32(a.a, zero));
            p1 = vmaxq_f32(p1, vabdq_f32(a.b, zero));
            p2 = vmaxq_f32(p2, vabdq_f32(b.a, zero));
            p3 = vmaxq_f32(p3, vabdq_f32(b.b, zero));
        }
        const float mv = vmaxvq_f32(vmaxq_f32(vmaxq_f32(p0, p1), vmaxq_f32(p2, p3)));
        if (!std::isfinite(mv)) nonfinite = true;
        else peak = static_cast<double>(mv);
#endif
        for (; i < count; ++i) {
            const double ax = std::fabs(static_cast<double>(in[i]));
            if (!std::isfinite(ax)) nonfinite = true;
            else if (ax > peak) peak = ax;
        }
        report.has_nonfinite |= nonfinite;
        if (peak > report.max_finite) report.max_finite = peak;
        if (peak > report.max_magnitude) report.max_magnitude = peak;
    }

    // One input in single precision. encode(batch, source, rows) runs, on this
    // thread or another, whenever the first `rows` of its `total` rows are
    // there; each batch is committed at once.
    template <class Encode>
    void load(BufferPtr& buffer, const sm_array& input, const array::Shape& shape, array::ConvertReport& report, int64_t total,
              uint32_t bands, Encode&& encode, bool even_bands = false, uint64_t min_band0 = 0) {
        const uint32_t single = array::single_of(input.dtype);
        const uint64_t per_elem = array::is_complex(input.dtype) ? 2 : 1;
        const uint64_t scalars = shape.elements * per_elem;
        const bool is_double = array::is_double(input.dtype);
        // Zero-copy fast path for inputs already in owned single-precision Metal storage.
        if (!is_double) {
            if (BufferPtr owned = find_owned(context_, input.data, scalars * sizeof(float));
                owned && !buffer_residency(owned.get()).async_in_flight) {
                buffer = std::move(owned);
                gpu::Batch& batch = new_batch();
                encode(batch, bind(buffer), total);
                if (!batch.committed()) batch.commit();
                // Scan magnitudes on CPU while the GPU is already executing!
                std::array<array::ConvertReport, parallel::max_lanes> seen{};
                parallel::parallel_for(scalars, uint64_t{1} << 18, [&](unsigned lane, uint64_t b, uint64_t e) {
                    scan_only_f32(static_cast<const float*>(input.data) + b, e - b, seen[lane]);
                });
                report = {};
                for (const auto& s : seen) add(report, s);
                return;
            }
        }
        const uint64_t out_bytes = scalars * sizeof(float);
        const bool use_stream = out_bytes >= (uint64_t{2} << 20);
        if (bands > 1 && shape.elements >= min_banded_elements && total >= 512) {
            constexpr uint32_t max_bands = 16;
            bands = static_cast<uint32_t>(std::clamp<uint64_t>(bands, 1, std::min<uint64_t>(static_cast<uint64_t>(total), max_bands)));
            buffer = allocate_scratch(context_, out_bytes, Fill::scratch);
            float* const target = reinterpret_cast<float*>(mutable_data(buffer.get()));
            const uint64_t row_scalars = scalars / static_cast<uint64_t>(total);
            const uint64_t band_align = (row_scalars % 16 == 0) ? 1u : 16u;
            const auto band_begin = [&](uint64_t band) -> uint64_t {
                if (band == 0) return 0;
                if (band >= bands) return static_cast<uint64_t>(total);
                uint64_t raw = static_cast<uint64_t>(total) * band / bands;
                // Smaller Band 0 wakes GPU sooner and starts pipelining while CPU converts the rest.
                if (min_band0 > 0 && min_band0 < static_cast<uint64_t>(total)) {
                    if (band == 1) {
                        raw = min_band0;
                    } else {
                        const uint64_t rem = static_cast<uint64_t>(total) - min_band0;
                        raw = min_band0 + rem * (band - 1) / (bands - 1);
                    }
                    const uint64_t aligned = ((raw + band_align - 1) / band_align) * band_align;
                    return std::min<uint64_t>(static_cast<uint64_t>(total), aligned);
                }
                if (!even_bands && bands == 4) {
                    static constexpr uint64_t pct[5] = {0, 16, 44, 72, 100};
                    raw = static_cast<uint64_t>(total) * pct[band] / 100;
                } else if (!even_bands && bands == 3) {
                    static constexpr uint64_t pct[4] = {0, 22, 61, 100};
                    raw = static_cast<uint64_t>(total) * pct[band] / 100;
                }
                return std::min<uint64_t>(static_cast<uint64_t>(total), (raw / band_align) * band_align);
            };
            const uint64_t chunk_scalars = uint64_t{1} << 16;
            std::array<uint64_t, max_bands + 1> first_chunk{};
            std::array<std::atomic<uint64_t>, max_bands> left{};
            for (uint32_t b = 0; b < bands; ++b) {
                const uint64_t b_scalars = (band_begin(b + 1) - band_begin(b)) * row_scalars;
                const uint64_t chunks = (b_scalars + chunk_scalars - 1) / chunk_scalars;
                first_chunk[b + 1] = first_chunk[b] + chunks;
                left[b].store(chunks, std::memory_order_relaxed);
            }
            std::array<array::ConvertReport, parallel::max_lanes> seen{};
            std::atomic<uint64_t> next{0};
            std::mutex ready_mutex;
            uint32_t announced = 0;
            std::atomic<bool> failed{false};
            parallel::run_lanes(parallel::choose_lanes(scalars, uint64_t{1} << 17), [&](unsigned lane) {
                uint32_t band = 0;
                for (;;) {
                    const uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
                    if (index >= first_chunk[bands] || failed.load(std::memory_order_relaxed)) return;
                    while (index >= first_chunk[band + 1]) ++band;
                    const uint64_t begin = band_begin(band) * row_scalars + (index - first_chunk[band]) * chunk_scalars;
                    const uint64_t end = std::min(begin + chunk_scalars, band_begin(band + 1) * row_scalars);
                    if (is_double)
                        stream_convert_f64_f32(static_cast<const double*>(input.data) + begin, target + begin,
                                               end - begin, use_stream, seen[lane]);
                    else
                        stream_copy_f32(static_cast<const float*>(input.data) + begin, target + begin,
                                        end - begin, use_stream, seen[lane]);
                    if (use_stream) std::atomic_thread_fence(std::memory_order_release);
                    if (left[band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
                    std::lock_guard lock(ready_mutex);
                    uint32_t complete = announced;
                    while (complete < bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
                    if (complete == announced) continue;
                    announced = complete;
                    try {
                        gpu::Batch& batch = new_batch();
                        encode(batch, gpu::bind(buffer.get(), context_), static_cast<int64_t>(band_begin(complete)));
                        if (!batch.committed()) batch.commit();
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        throw;
                    }
                }
            });
            report = {};
            for (const auto& s : seen) add(report, s);
            return;
        }
        buffer = allocate_scratch(context_, out_bytes, Fill::scratch);
        float* const target = reinterpret_cast<float*>(mutable_data(buffer.get()));
        std::array<array::ConvertReport, parallel::max_lanes> seen{};
        parallel::parallel_for(scalars, uint64_t{1} << 17, [&](unsigned lane, uint64_t b, uint64_t e) {
            if (is_double)
                stream_convert_f64_f32(static_cast<const double*>(input.data) + b, target + b, e - b, use_stream, seen[lane]);
            else
                stream_copy_f32(static_cast<const float*>(input.data) + b, target + b, e - b, use_stream, seen[lane]);
        });
        if (use_stream) std::atomic_thread_fence(std::memory_order_release);
        report = {};
        for (const auto& s : seen) add(report, s);
        (void)single;
        gpu::Batch& batch = new_batch();
        encode(batch, bind(buffer), total);
        if (!batch.committed()) batch.commit();
    }
    void load_second() { second_ = array::load_single(context_, *p_.in2, p_.s2, &report2_); }
    // Both inputs on all lanes; first_ready() runs as soon as in1 is complete.
    template <class Ready>
    void load_both(Ready&& first_ready) {
        constexpr uint64_t chunk = uint64_t{1} << 14, min_elements_per_lane = uint64_t{1} << 16; // convert() stays on its lane
        struct Side {
            const uint8_t* source;
            uint8_t* target;
            uint32_t dtype, single;
            uint64_t elements, chunks;
            array::ConvertReport* report;
        };
        const auto side = [&](const sm_array& input, const array::Shape& shape, BufferPtr& buffer, array::ConvertReport& report) {
            const uint32_t single = array::single_of(input.dtype);
            buffer = allocate_scratch(context_, shape.elements * array::dtype_size(single), Fill::scratch);
            return Side{static_cast<const uint8_t*>(input.data), mutable_data(buffer.get()), input.dtype, single,
                        shape.elements, (shape.elements + chunk - 1) / chunk, &report};
        };
        const Side sides[2] = {side(*p_.in1, p_.s1, first_, report1_), side(*p_.in2, p_.s2, second_, report2_)};
        std::atomic<uint64_t> next{0}, left{sides[0].chunks};
        std::mutex merge;
        parallel::run_lanes(parallel::choose_lanes(sides[0].elements + sides[1].elements, min_elements_per_lane), [&](unsigned) {
            array::ConvertReport seen[2];
            for (;;) {
                uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= sides[0].chunks + sides[1].chunks) break;
                const bool second = index >= sides[0].chunks;
                const Side& from = sides[second];
                if (second) index -= sides[0].chunks;
                const uint64_t begin = index * chunk, count = std::min(chunk, from.elements - begin);
                array::ConvertReport part;
                array::convert(from.source + begin * array::dtype_size(from.dtype), from.dtype,
                               from.target + begin * array::dtype_size(from.single), from.single, count, &part);
                add(seen[second], part);
                if (!second && left.fetch_sub(1, std::memory_order_acq_rel) == 1) first_ready();
            }
            std::lock_guard lock(merge);
            add(report1_, seen[0]);
            add(report2_, seen[1]);
        });
    }
    static void add(array::ConvertReport& sum, const array::ConvertReport& part) {
        sum.overflowed |= part.overflowed;
        sum.has_nonfinite |= part.has_nonfinite;
        sum.max_finite = std::max(sum.max_finite, part.max_finite);
        sum.max_magnitude = std::max(sum.max_magnitude, part.max_magnitude);
    }

    bool values_fit() const {
        return !report1_.has_nonfinite && !report2_.has_nonfinite && in_range(p_, report1_.max_finite, report2_.max_finite);
    }

    // --- one axis, overlap-save ---------------------------------------------
    void line() {
        const Cut& cut = plan_.x;
        const Axis& axis = p_.cols;
        const int64_t lanes = int64_t{1} << cut.log_w, block = cut.points() * p_.scalars();
        const int64_t step = cut.overlap() ? cut.step : block, lead = cut.overlap() ? axis.n2 - 1 : 0;
        const int64_t first = cut.overlap() ? axis.crop - lead : 0;
        spectrum2_ = spectrum(cut.points());
        allocate_result();
        load_second();

        // Heterogeneous CPU+GPU split: GPU takes the leading ~66% of blocks while
        // the 16 performance cores compute the tail directly from in1 -> result_.
        const int64_t split_align = std::max<int64_t>(lanes, 32);
        int64_t gpu_blocks = cut.blocks;
        int64_t gpu_in_end = axis.n1;
        int64_t split_out = axis.out;
        int64_t cpu_in_begin = axis.n1;
        bool hetero = false;
        if (allow_hetero_ && cut.overlap() && !p_.reverse_out && axis.out >= (int64_t{1} << 22) &&
            axis.n2 <= (int64_t{1} << 13) && axis.crop + axis.out >= axis.n1) {
            const int64_t cand_blocks = (cut.blocks * 81 / 100) / split_align * split_align;
            const int64_t cand_out = cand_blocks * step;
            const int64_t cand_in_end = std::min(axis.n1, first + (cand_blocks - 1) * step + block);
            const int64_t cand_cpu_begin = std::max<int64_t>(0, axis.crop + cand_out - (axis.n2 - 1));
            if (cand_blocks >= split_align && cand_blocks < cut.blocks && cand_out > 0 && cand_out < axis.out &&
                cand_in_end > 0 && cand_cpu_begin <= cand_in_end && cand_cpu_begin < axis.n1) {
                gpu_blocks = cand_blocks;
                gpu_in_end = cand_in_end;
                split_out = cand_out;
                cpu_in_begin = cand_cpu_begin;
                hetero = true;
            }
        }

        SMFusedLineParams params{};
        fill_edge(params.edge_in, shift(), 1.0);
        fill_edge(params.edge_out, shift(), 1.0 / static_cast<double>(cut.points()));
        params.first = static_cast<int32_t>(first);
        params.step = static_cast<int32_t>(step);
        params.lead = static_cast<int32_t>(cut.overlap() ? lead : axis.crop);
        params.in_count = static_cast<int32_t>(gpu_in_end);
        params.out_count = static_cast<int32_t>(split_out);
        params.reverse = p_.reverse_out;
        // Blocks whose samples all exist, in whole threadgroups: they need no bounds checks.
        int64_t inside_begin = ceil_div(std::max<int64_t>(0, ceil_div(-first, step)), lanes) * lanes;
        int64_t inside_end = std::min({gpu_blocks, (gpu_in_end - block - first) / step + 1, split_out / step}) / lanes * lanes;
        if (p_.reverse_out || !cut.overlap() || gpu_in_end < block + first || inside_end - inside_begin < 4 * lanes)
            inside_begin = inside_end = 0;

        sm_array gpu_in1 = *p_.in1;
        array::Shape gpu_s1 = p_.s1;
        if (hetero) {
            gpu_s1.ndim = 1;
            gpu_s1.dims[0] = static_cast<uint64_t>(gpu_in_end);
            gpu_s1.elements = static_cast<uint64_t>(gpu_in_end);
        }
        int64_t done = 0;
        load(first_, gpu_in1, gpu_s1, report1_, gpu_in_end, 4u,
             [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
            if (batches_.size() == 1) {
                SMFusedLineParams kernel{};
                std::memcpy(kernel.edge_in, params.edge_in, sizeof(kernel.edge_in));
                kernel.in_count = static_cast<int32_t>(axis.n2);
                kernel.reverse = p_.reverse2 ? SM_FCONV_REVERSE_COLS : 0u;
                Variant variant{.log_w = cut.log_w};
                variant.short_in = !p_.complex && axis.n2 <= cut.points();
                dispatch(batch, "sm_fconv_line_spectrum", variant, kernel, {bind(second_), bind(spectrum2_), bind(twiddles_)}, 1);
            }
            int64_t end = gpu_blocks;
            if (loaded < gpu_in_end) end = std::clamp<int64_t>(floor_div(loaded - block - first, step) + 1, 0, gpu_blocks) / lanes * lanes;
            const auto blocks = [&](int64_t begin, int64_t stop, bool inside) {
                begin = std::max(begin, done);
                stop = std::min(stop, end);
                if (begin >= stop) return;
                params.first_block = static_cast<uint32_t>(begin);
                Variant variant{.log_w = cut.log_w, .wide = p_.wide};
                variant.inside = inside;
                dispatch(batch, "sm_fconv_line", variant, params,
                         {source, bind(spectrum2_), bind(result_), bind(twiddles_)}, ceil_div(stop - begin, lanes));
            };
            blocks(0, inside_begin, false);
            blocks(inside_begin, inside_end, true);
            blocks(inside_end, gpu_blocks, false);
            done = std::max(done, end);
            if (loaded == gpu_in_end) append_signal(batch);
        });
        if (hetero) {
            Problem cpu_sub = p_;
            sm_array cpu_in1 = *p_.in1;
            cpu_in1.data = static_cast<const uint8_t*>(p_.in1->data) +
                           static_cast<uint64_t>(cpu_in_begin) * array::dtype_size(p_.in1->dtype);
            cpu_sub.in1 = &cpu_in1;
            cpu_sub.s1.ndim = 1;
            cpu_sub.s1.dims[0] = static_cast<uint64_t>(axis.n1 - cpu_in_begin);
            cpu_sub.s1.elements = cpu_sub.s1.dims[0];
            cpu_sub.cols.n1 = axis.n1 - cpu_in_begin;
            cpu_sub.cols.crop = axis.crop + split_out - cpu_in_begin;
            cpu_sub.cols.out = axis.out - split_out;
            void* const cpu_dst = mutable_data(result_.get()) + static_cast<uint64_t>(split_out) * sample_bytes();
            array::ConvertReport cpu_rep1{}, cpu_rep2{};
            if (!run_cpu_slice(context_, cpu_sub, cpu_dst, /*stream_out=*/true, cpu_rep1, cpu_rep2)) {
                report1_.has_nonfinite = true;
            } else {
                add(report1_, cpu_rep1);
                add(report2_, cpu_rep2);
            }
        }
    }

    // --- one axis, two long inputs ------------------------------------------
    void long_line() {
        const Cut& cut = plan_.x;
        const Axis& axis = p_.cols;
        const int64_t rows = cut.points(), length = plan_.y.points(), points = rows * length, block = points * p_.scalars();
        roots_ = table(tables().roots.data(), sizeof(Tables::roots));
        spectrum1_ = spectrum(points);
        spectrum2_ = spectrum(points);
        allocate_result();
        SMFusedSplitParams params{};
        params.length = params.stride = static_cast<uint32_t>(length);
        params.block = static_cast<uint32_t>(points);
        params.root_scale = static_cast<uint32_t>((int64_t{1} << SM_FCONV_ROOT_LOG) / (4 * points));
        params.rows = static_cast<uint32_t>(rows);
        const auto split = [&](gpu::Batch& batch, const gpu::Binding& source, const BufferPtr& target, int64_t first,
                               int64_t count, bool reverse) {
            SMFusedSplitParams q = params;
            fill_edge(q.edge, shift(), 1.0);
            q.first = static_cast<int32_t>(first);
            q.count = static_cast<int32_t>(count);
            q.reverse = reverse;
            Variant variant{.log_w = cut.log_w};
            variant.short_in = !p_.complex && first >= 0 && count - first <= points;
            variant.inside = !reverse && first >= 0 && first + (variant.short_in ? points : block) <= count;
            dispatch(batch, "sm_fconv_split", variant, q, {source, bind(target), bind(twiddles_), bind(roots_)},
                     length >> cut.log_w);
        };
        const int64_t lead = cut.overlap() ? axis.n2 - 1 : 0, start = cut.overlap() ? axis.crop - lead : 0;
        // The first input's transform can start while the second one loads.
        const bool ahead = p_.s1.elements + p_.s2.elements >= min_banded_elements;
        load_both([&] {
            if (!ahead) return;
            gpu::Batch& batch = new_batch();
            split(batch, bind(first_), spectrum1_, start, axis.n1, false);
            batch.commit();
        });
        gpu::Batch& batch = new_batch();
        split(batch, bind(second_), spectrum2_, 0, axis.n2, p_.reverse2);
        for (int64_t b = 0; b < cut.blocks; ++b) {
            if (b || !ahead) split(batch, bind(first_), spectrum1_, start + b * cut.step, axis.n1, false);
            Variant middle{.log_w = plan_.y.log_w};
            dispatch(batch, "sm_fconv_middle", middle, params, {bind(spectrum1_), bind(spectrum2_), bind(twiddles_)},
                     rows >> plan_.y.log_w);
            // The block's samples go to a window of the result.
            const int64_t begin = b * cut.step, count = cut.overlap() ? std::min(cut.step, axis.out - begin) : axis.out;
            SMFusedSplitParams q = params;
            fill_edge(q.edge, shift(), 1.0 / static_cast<double>(points));
            q.first = static_cast<int32_t>(cut.overlap() ? -lead : -axis.crop);
            q.count = static_cast<int32_t>(count);
            q.reverse = p_.reverse_out;
            Variant variant{.log_w = cut.log_w, .wide = p_.wide};
            variant.inside = q.first == 0 && count >= block && !p_.reverse_out;
            gpu::Binding target = bind(result_);
            target.offset += static_cast<uint64_t>(p_.reverse_out ? axis.out - begin - count : begin) * sample_bytes();
            dispatch(batch, "sm_fconv_join", variant, q, {bind(spectrum1_), target, bind(twiddles_), bind(roots_)},
                     length >> cut.log_w);
        }
        append_signal(batch);
        batch.commit();
    }

    // --- two axes -----------------------------------------------------------
    // Values between rows of tiles. An odd number of pages keeps the pages of a
    // column from sharing a few cache sets, which power-of-two distances do.
    int64_t tile_stride(int64_t columns) const {
        constexpr int64_t page = 16384 / 8;
        const int64_t values = columns << tile_rows_;
        return values >= page ? (ceil_div(values, page) | 1) * page : values;
    }
    void rows_forward(gpu::Batch& batch, const gpu::Binding& source, const gpu::Binding& target, int64_t rows, int64_t cols,
                      int64_t begin, int64_t end, int64_t blocks, int64_t first, int64_t step, int64_t stride, bool reverse) {
        if (begin >= end) return;
        const Cut& x = plan_.x;
        const int64_t lanes = int64_t{1} << x.log_w;
        Variant variant{.log_w = x.log_w};
        variant.tile_rows = tile_rows_;
        variant.tile_cols = tile_cols_;
        variant.long_rows = x.fold > 1;
        variant.short_in = !p_.complex && blocks == 1 && first == 0 && cols <= x.length();
        const int64_t reach = variant.short_in ? x.length() : x.length() * p_.scalars();
        variant.inside = !reverse && first >= 0 && first + (blocks - 1) * step + reach <= cols && end % lanes == 0;
        SMFusedRowsParams params{};
        fill_edge(params.edge, variant.long_rows ? shift() / 2 : shift(), 1.0);
        fill_edge(params.edge_odd, (1.0 + shift()) / 2, 1.0);
        params.first = static_cast<int32_t>(first);
        params.step = static_cast<int32_t>(step);
        params.rows = static_cast<int32_t>(rows);
        params.cols = static_cast<int32_t>(cols);
        params.first_group = static_cast<uint32_t>(begin / lanes);
        params.tile_stride = static_cast<uint32_t>(stride);
        params.reverse = reverse ? SM_FCONV_REVERSE_ROWS | SM_FCONV_REVERSE_COLS : 0u;
        dispatch(batch, "sm_fconv_rows", variant, params, {source, target, bind(twiddles_)}, blocks * x.fold,
                 ceil_div(end - begin, lanes));
    }
    void plane() {
        const Cut &x = plan_.x, &y = plan_.y;
        const Axis &rows = p_.rows, &cols = p_.cols;
        const int64_t lanes_x = int64_t{1} << x.log_w, points_x = x.length(), points_y = y.length();
        tile_cols_ = std::min(y.log_w, 4u);
        tile_rows_ = 5u - tile_cols_;
        const bool stored = stores_kernel(x, y);
        const int64_t lead_y = y.overlap() ? rows.n2 - 1 : rows.crop, first_y = y.overlap() ? rows.crop - lead_y : 0;

        int64_t gpu_y_blocks = y.blocks;
        int64_t gpu_in_rows = rows.n1;
        int64_t gpu_out_rows = rows.out;
        int64_t cpu_in_row_begin = rows.n1;
        bool hetero = false;
        int64_t cpu_y_blks = 0;
        if (allow_hetero_ && y.overlap() && !p_.reverse_out && p_.s2.elements * 4 <= p_.s1.elements &&
            rows.out >= 1024 && rows.out * cols.out >= (int64_t{1} << 22) && rows.n2 <= 1024 && cols.n2 <= 1024 &&
            rows.crop + rows.out >= rows.n1 && y.blocks >= 4) {
            // Give CPU a single-block slice that fits cleanly in ONE points_y FFT
            // (cpu_in_rows + rows.n2 - 1 <= points_y -> zero CPU overlap-save overhead & SLC-resident!).
            const int64_t row_align = std::max<int64_t>(lanes_x, 16);
            const int64_t max_single_cpu = points_y - 2 * (rows.n2 - 1);
            int64_t cand_cpu_rows = 0;
            // Snap GPU to exact full y-blocks when the trailing partial block fits in a tiny
            // SLC-friendly CPU pass (eliminates partial GPU block + prevents CPU/GPU SLC thrash!).
            const int64_t tail_rem = rows.out % y.step;
            if (tail_rem >= 64 && tail_rem <= y.step / 2 && tail_rem + 2 * (rows.n2 - 1) <= points_y / 2 &&
                tail_rem % row_align == 0) {
                cand_cpu_rows = tail_rem;
            } else if (max_single_cpu >= 256 && max_single_cpu >= rows.out / 6) {
                cand_cpu_rows = (std::min(y.step, max_single_cpu) / row_align) * row_align;
            } else {
                const int64_t cpu_blks = std::clamp<int64_t>(y.blocks / 4, 1, 2);
                cand_cpu_rows = rows.out - (y.blocks - cpu_blks) * y.step;
            }
            const int64_t cand_split = ((rows.out - cand_cpu_rows) / row_align) * row_align;
            const int64_t cand_blocks = ceil_div(cand_split, y.step);
            const int64_t cand_in_rows = std::min(rows.n1, rows.crop + cand_split);
            const int64_t cand_cpu_begin = std::max<int64_t>(0, rows.crop + cand_split - (rows.n2 - 1));
            if (cand_split > 0 && cand_split < rows.out && cand_split % lanes_x == 0 &&
                (static_cast<uint64_t>(cand_split * cols.out) * sample_bytes()) % 128 == 0 &&
                cand_blocks >= 2 && cand_blocks <= y.blocks &&
                cand_in_rows > 0 && cand_cpu_begin <= cand_in_rows && cand_cpu_begin < rows.n1) {
                gpu_y_blocks = cand_blocks;
                gpu_in_rows = cand_in_rows;
                gpu_out_rows = cand_split;
                cpu_in_row_begin = cand_cpu_begin;
                cpu_y_blks = ceil_div(rows.out - cand_split, y.step);
                hetero = true;
            }
        }

        const int64_t width = x.blocks * points_x, stride1 = tile_stride(width), stride2 = tile_stride(points_x);
        const auto plane_values = [&](int64_t count, int64_t stride) { return ceil_div(count, int64_t{1} << tile_rows_) * stride; };
        const bool slc_ring = y.overlap() && y.fold == 1 && !p_.reverse_out && p_.s2.elements * 4 <= p_.s1.elements &&
                              gpu_y_blocks >= 2 && gpu_in_rows > points_y &&
                              static_cast<uint64_t>(plane_values(gpu_in_rows, stride1)) * 8 >= (uint64_t{48} << 20);
        const int64_t fold_offset = plane_values(y.fold > 1 ? group_points : (slc_ring ? y.step : gpu_out_rows), stride1) + 1024;
        if (!slc_ring) product_ = spectrum(y.fold * fold_offset);
        spectrum1_ = spectrum(plane_values(slc_ring ? points_y : gpu_in_rows, stride1));
        spectrum2_ = spectrum(plane_values(rows.n2, stride2));
        if (stored) kernel_ = spectrum(points_x * points_y);
        allocate_result();

        SMFusedColsParams columns{};
        const double shifts[3] = {0.25, 0.5, -0.25};
        for (int k = 0; k < 3; ++k) fill_edge(columns.edge_fold[k], shifts[k], 1.0);
        columns.first = static_cast<int32_t>(first_y);
        columns.step = static_cast<int32_t>(y.step);
        columns.lead = static_cast<int32_t>(lead_y);
        columns.rows1 = static_cast<int32_t>(gpu_in_rows);
        columns.rows2 = static_cast<int32_t>(rows.n2);
        columns.out_rows = static_cast<int32_t>(gpu_out_rows);
        columns.tile_stride1 = columns.tile_stride_out = static_cast<uint32_t>(stride1);
        columns.tile_stride2 = static_cast<uint32_t>(stride2);
        columns.fold_offset = static_cast<uint32_t>(fold_offset);
        columns.kernel_groups = static_cast<uint32_t>(points_x >> y.log_w);
        Variant column_variant{.log_w = y.log_w};
        column_variant.tile_rows = tile_rows_;
        column_variant.tile_cols = tile_cols_;

        const auto encode_second = [&](gpu::Batch& batch, const gpu::Binding& source, int64_t begin, int64_t end) {
            rows_forward(batch, source, bind(spectrum2_), rows.n2, cols.n2, begin, end, 1, 0, 0, stride2, p_.reverse2);
            if (stored && end == rows.n2)
                dispatch(batch, "sm_fconv_cols_spectrum", column_variant, columns,
                         {bind(spectrum2_), bind(kernel_), bind(twiddles_)}, points_x >> y.log_w);
        };
        const auto encode_columns = [&](gpu::Batch& batch, int64_t begin, int64_t end) {
            SMFusedColsParams params = columns;
            params.first_block = static_cast<uint32_t>(begin);
            Variant variant = column_variant;
            variant.kernel = stored ? SM_FCONV_KERNEL_STORED : SM_FCONV_KERNEL_TRANSFORM;
            variant.fold = static_cast<uint32_t>(y.fold);
            variant.pieces = y.fold > 1 && std::max(gpu_in_rows, rows.n2) > group_points;
            const int64_t reach = variant.pieces ? 2 * group_points : y.points();
            variant.inside = !y.overlap() && gpu_in_rows >= reach && rows.n2 >= reach;
            if (y.fold > 1) {
                dispatch(batch, "sm_fconv_cols", variant, params,
                         {bind(spectrum1_), stored ? bind(kernel_) : bind(spectrum2_), bind(product_), bind(twiddles_)},
                         y.fold, width >> y.log_w);
            } else if (stored) {
                dispatch(batch, "sm_fconv_cols", variant, params,
                         {bind(spectrum1_), bind(kernel_), bind(product_), bind(twiddles_)},
                         end - begin, width >> y.log_w);
            } else {
                dispatch(batch, "sm_fconv_cols", variant, params,
                         {bind(spectrum1_), bind(spectrum2_), bind(product_), bind(twiddles_)},
                         width >> y.log_w, end - begin);
            }
        };
        const auto encode_inverse = [&](gpu::Batch& batch, int64_t begin, int64_t end) {
            if (begin >= end) return;
            SMFusedRowsParams params{};
            fill_edge(params.edge, shift(), 1.0 / static_cast<double>(points_x * points_y));
            for (int q = 0; q < 16; ++q) {
                const double angle = -2.0 * std::numbers::pi * (256.0 * q + shift()) / static_cast<double>(2 * group_points);
                params.edge_odd[2 * q] = static_cast<float>(std::cos(angle));
                params.edge_odd[2 * q + 1] = static_cast<float>(std::sin(angle));
            }
            const int64_t lead = x.overlap() ? cols.n2 - 1 : 0;
            params.first = static_cast<int32_t>(x.overlap() ? -lead : -cols.crop);
            params.step = static_cast<int32_t>(x.step);
            params.lead = static_cast<int32_t>(lead);
            params.rows = static_cast<int32_t>(gpu_out_rows);
            params.cols = static_cast<int32_t>(cols.out);
            params.first_row = static_cast<int32_t>(rows.crop);
            params.first_group = static_cast<uint32_t>(begin / lanes_x);
            params.tile_stride = static_cast<uint32_t>(stride1);
            params.fold_offset = static_cast<uint32_t>(fold_offset);
            params.reverse = p_.reverse_out ? SM_FCONV_REVERSE_ROWS | SM_FCONV_REVERSE_COLS : 0u;
            Variant variant{.log_w = x.log_w, .wide = p_.wide};
            variant.tile_rows = tile_rows_;
            variant.tile_cols = tile_cols_;
            variant.fold = static_cast<uint32_t>(y.fold);
            variant.inside = !p_.reverse_out && !x.overlap() && cols.crop == 0 && !p_.complex && cols.out >= x.length();
            const std::initializer_list<gpu::Binding> buffers = {bind(product_), bind(result_), bind(twiddles_)};
            if (x.fold > 1) {
                dispatch(batch, "sm_fconv_long_rows_inverse", variant, params, buffers, end - begin);
            } else if (y.fold == 2 && x.log_w == 0 && x.blocks == 1 && rows.crop == 0 && begin == 0 && end == gpu_out_rows &&
                       gpu_out_rows > group_points && !p_.reverse_out && tile_cols_ == 0) {
                dispatch(batch, "sm_fconv_rows_inverse_fold2_pair", variant, params, buffers, group_points);
            } else {
                dispatch(batch, "sm_fconv_rows_inverse", variant, params, buffers, x.blocks, ceil_div(end - begin, lanes_x));
            }
        };

        // Rows, blocks of columns and rows of the result follow the input as it loads.
        int64_t rows_done = 0, blocks_done = 0, out_done = 0;
        const auto advance = [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded, bool columns_too) {
            const int64_t ready = loaded == gpu_in_rows ? loaded : loaded / lanes_x * lanes_x;
            const int64_t first_x = x.overlap() ? cols.crop - (cols.n2 - 1) : 0;
            rows_forward(batch, source, bind(spectrum1_), gpu_in_rows, cols.n1, rows_done, ready, x.blocks, first_x, x.step, stride1, false);
            rows_done = std::max(rows_done, ready);
            if (!columns_too) return;
            int64_t blocks = gpu_y_blocks;
            if (ready < gpu_in_rows) blocks = y.overlap() ? std::clamp<int64_t>(floor_div(ready - points_y - first_y, y.step) + 1, 0, gpu_y_blocks) : 0;
            if (blocks <= blocks_done) return;
            encode_columns(batch, blocks_done, blocks);
            blocks_done = blocks;
            const int64_t kept = blocks == gpu_y_blocks ? gpu_out_rows : std::min(gpu_out_rows, blocks * y.step / lanes_x * lanes_x);
            encode_inverse(batch, out_done, kept);
            out_done = std::max(out_done, kept);
        };
        if (p_.s2.elements * 4 <= p_.s1.elements) { // the second input is there at once
            load_second();
            sm_array gpu_in1 = *p_.in1;
            array::Shape gpu_s1 = p_.s1;
            if (hetero) {
                gpu_s1.ndim = 2;
                gpu_s1.dims[0] = static_cast<uint64_t>(gpu_in_rows);
                gpu_s1.dims[1] = static_cast<uint64_t>(cols.n1);
                gpu_s1.elements = gpu_s1.dims[0] * gpu_s1.dims[1];
            }
            // 2 bands: Band 0 wakes GPU on Block 0 as soon as its input rows are staged;
            // Band 1 commits all remaining blocks in ONE command buffer (zero inter-block GPU gaps!).
            const uint32_t oa_bands = 2u;
            const uint64_t single_in_bytes = p_.complex ? 8u : 4u;
            const uint64_t min_b0 = (y.overlap() && gpu_y_blocks >= 2)
                                        ? static_cast<uint64_t>(std::clamp<int64_t>(first_y + points_y, 0, gpu_in_rows))
                                        : 0u;
            load(first_, gpu_in1, gpu_s1, report1_, gpu_in_rows, oa_bands, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
                if (batches_.size() == 1) encode_second(batch, bind(second_), 0, rows.n2);
                if (slc_ring) {
                    const int64_t first_x = x.overlap() ? cols.crop - (cols.n2 - 1) : 0;
                    const int64_t lead_x = x.overlap() ? cols.n2 - 1 : 0;
                    const gpu::Binding ring_prod = bind(spectrum1_);
                    while (blocks_done < gpu_y_blocks) {
                        const int64_t blk = blocks_done;
                        const int64_t need_start = first_y + blk * y.step;
                        const int64_t need_end = need_start + points_y;
                        const int64_t in_lo = std::clamp<int64_t>(need_start, 0, gpu_in_rows);
                        const int64_t in_hi = std::clamp<int64_t>(need_end, in_lo, gpu_in_rows);
                        if (loaded < in_hi) break;
                        const int64_t in_cnt = in_hi - in_lo;
                        const int64_t out0 = blk * y.step;
                        const int64_t take_out = std::min(y.step, gpu_out_rows - out0);
                        // 1. Forward rows of this block into reusable SLC-resident spectrum1_ (<=35 MiB)
                        gpu::Binding src_blk = source;
                        src_blk.offset += static_cast<uint64_t>(in_lo * cols.n1) * single_in_bytes;
                        rows_forward(batch, src_blk, bind(spectrum1_), in_cnt, cols.n1, 0, in_cnt,
                                     x.blocks, first_x, x.step, stride1, false);
                        // 2. Column convolution in-place into SLC-resident spectrum1_ (fits <=68 MiB in 96 MiB SLC!)
                        SMFusedColsParams cp = columns;
                        cp.first = static_cast<int32_t>(need_start - in_lo);
                        cp.rows1 = static_cast<int32_t>(in_cnt);
                        cp.out_rows = static_cast<int32_t>(take_out);
                        cp.first_block = 0;
                        Variant cv = column_variant;
                        cv.kernel = stored ? SM_FCONV_KERNEL_STORED : SM_FCONV_KERNEL_TRANSFORM;
                        cv.fold = 1;
                        cv.pieces = false;
                        cv.inside = (cp.first == 0 && in_cnt >= points_y);
                        dispatch(batch, "sm_fconv_cols", cv, cp,
                                 {bind(spectrum1_), stored ? bind(kernel_) : bind(spectrum2_), ring_prod, bind(twiddles_)},
                                 stored ? 1 : (width >> y.log_w), stored ? (width >> y.log_w) : 1);
                        // 3. Inverse rows from SLC-resident buffer directly into result_[out0..out0+take_out)
                        SMFusedRowsParams rp{};
                        fill_edge(rp.edge, shift(), 1.0 / static_cast<double>(points_x * points_y));
                        rp.first = static_cast<int32_t>(x.overlap() ? -lead_x : -cols.crop);
                        rp.step = static_cast<int32_t>(x.step);
                        rp.lead = static_cast<int32_t>(lead_x);
                        rp.rows = static_cast<int32_t>(take_out);
                        rp.cols = static_cast<int32_t>(cols.out);
                        rp.first_row = 0;
                        rp.first_group = 0;
                        rp.tile_stride = static_cast<uint32_t>(stride1);
                        rp.fold_offset = static_cast<uint32_t>(fold_offset);
                        rp.reverse = 0;
                        Variant rv{.log_w = x.log_w, .wide = p_.wide};
                        rv.tile_rows = tile_rows_;
                        rv.tile_cols = tile_cols_;
                        rv.fold = 1;
                        rv.inside = !x.overlap() && cols.crop == 0 && !p_.complex && cols.out >= x.length();
                        gpu::Binding dst_blk = bind(result_);
                        dst_blk.offset += static_cast<uint64_t>(out0 * cols.out) * sample_bytes();
                        if (x.fold > 1) {
                            for (int q = 0; q < 16; ++q) {
                                const double angle = -2.0 * std::numbers::pi * (256.0 * q + shift()) / static_cast<double>(2 * group_points);
                                rp.edge_odd[2 * q] = static_cast<float>(std::cos(angle));
                                rp.edge_odd[2 * q + 1] = static_cast<float>(std::sin(angle));
                            }
                            dispatch(batch, "sm_fconv_long_rows_inverse", rv, rp,
                                     {ring_prod, dst_blk, bind(twiddles_)}, take_out);
                        } else {
                            dispatch(batch, "sm_fconv_rows_inverse", rv, rp,
                                     {ring_prod, dst_blk, bind(twiddles_)}, x.blocks, ceil_div(take_out, lanes_x));
                        }
                        ++blocks_done;
                    }
                } else {
                    advance(batch, source, loaded, true);
                }
                if (loaded == gpu_in_rows) append_signal(batch);
            }, /*even_bands=*/y.overlap(), min_b0);
            if (hetero) {
                // Chunk CPU work into <=2-block strips so intermediate CPU spectra stay L2-resident!
                const int64_t strip_rows = std::max<int64_t>(2 * y.step, 512);
                int64_t out_pos = gpu_out_rows;
                bool ok = true;
                while (out_pos < rows.out) {
                    const int64_t take_out = (cpu_y_blks <= 2) ? (rows.out - out_pos)
                                                               : std::min(strip_rows, rows.out - out_pos);
                    const int64_t in_begin = std::max<int64_t>(0, rows.crop + out_pos - (rows.n2 - 1));
                    const int64_t in_end = std::min<int64_t>(rows.n1, rows.crop + out_pos + take_out);
                    Problem cpu_sub = p_;
                    sm_array cpu_in1 = *p_.in1;
                    cpu_in1.data = static_cast<const uint8_t*>(p_.in1->data) +
                                   static_cast<uint64_t>(in_begin * cols.n1) * array::dtype_size(p_.in1->dtype);
                    cpu_sub.in1 = &cpu_in1;
                    cpu_sub.s1.ndim = 2;
                    cpu_sub.s1.dims[0] = static_cast<uint64_t>(in_end - in_begin);
                    cpu_sub.s1.dims[1] = static_cast<uint64_t>(cols.n1);
                    cpu_sub.s1.elements = cpu_sub.s1.dims[0] * cpu_sub.s1.dims[1];
                    cpu_sub.rows.n1 = in_end - in_begin;
                    cpu_sub.rows.crop = rows.crop + out_pos - in_begin;
                    cpu_sub.rows.out = take_out;
                    void* const cpu_dst =
                        mutable_data(result_.get()) + static_cast<uint64_t>(out_pos * cols.out) * sample_bytes();
                    array::ConvertReport cpu_rep1{}, cpu_rep2{};
                    if (!run_cpu_slice(context_, cpu_sub, cpu_dst, /*stream_out=*/true, cpu_rep1, cpu_rep2)) {
                        ok = false;
                        break;
                    }
                    add(report1_, cpu_rep1);
                    add(report2_, cpu_rep2);
                    out_pos += take_out;
                }
                if (!ok) report1_.has_nonfinite = true;
                (void)cpu_in_row_begin;
            }
            return;
        }
        if (p_.s1.elements < min_banded_elements) {
            load_both([] {});
            gpu::Batch& batch = new_batch();
            encode_second(batch, bind(second_), 0, rows.n2);
            advance(batch, bind(first_), rows.n1, true);
            append_signal(batch);
            batch.commit();
            return;
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        // Heterogeneous CPU+GPU pipeline for large fold==2 planes (e.g. fftconvolve 4096^2 x 4096^2):
        // 1. Load in2 first -> GPU rows_forward(in2) -> GPU sm_fconv_cols_spectrum(fold=2, 0..gpu_cols),
        //    overlapping in2's column FFT with CPU loading in1!
        // 2. Load in1 -> GPU rows_forward(in1), then GPU sm_fconv_cols(STORED, 2x occupancy) on 0..gpu_cols
        //    concurrently with L1-resident 4096-pt cpu_cols_fold2 on gpu_cols..width!
        // 3. GPU sm_fconv_rows_inverse on 0..gpu_pairs concurrently with cpu_rows_inverse_fold2 on gpu_pairs..4096!
        const bool hetero_inv = allow_hetero_ && y.fold == 2 && x.log_w == 0 && x.fold == 1 && x.blocks == 1 &&
                                y.log_w == 0 && !p_.complex && !p_.reverse_out && rows.crop == 0 && cols.crop == 0 &&
                                rows.out > group_points && rows.out <= 2 * group_points &&
                                cols.out > group_points && cols.out <= 2 * group_points;
#else
        const bool hetero_inv = false;
#endif
        if (hetero_inv) {
            const int64_t gpu_pairs = p_.wide ? 2944 : 3136; // multiple of 32
            constexpr int64_t gpu_cols = 3808;               // ~93.0% GPU / 7.0% CPU (multiple of 4)
            const bool hetero_cols = !stored && rows.n1 <= group_points && rows.n2 <= group_points &&
                                     gpu_cols < width;
            bool stored_fold2 = false;
            if (hetero_cols) {
                try {
                    kernel_ = spectrum(2 * gpu_cols * group_points);
                    stored_fold2 = true;
                } catch (const Error& err) {
                    if (err.status != SM_EOOM) throw;
                }
            }
            const float* const s1_host = reinterpret_cast<const float*>(mutable_data(spectrum1_.get()));
            const float* const s2_host = reinterpret_cast<const float*>(mutable_data(spectrum2_.get()));
            float* const prod_host = reinterpret_cast<float*>(mutable_data(product_.get()));
            uint8_t* const res_host = mutable_data(result_.get());
            gpu::Batch* rows_batch = nullptr;
            gpu::Batch* cols_batch = nullptr;

            auto enqueue_inv = [&] {
                if (gpu_pairs <= 0) return;
                gpu::Batch& inv_batch = new_batch();
                SMFusedRowsParams params{};
                fill_edge(params.edge, shift(), 1.0 / static_cast<double>(points_x * points_y));
                params.first = 0;
                params.step = 0;
                params.lead = 0;
                params.rows = static_cast<int32_t>(gpu_out_rows);
                params.cols = static_cast<int32_t>(cols.out);
                params.first_row = 0;
                params.first_group = 0;
                params.tile_stride = static_cast<uint32_t>(stride1);
                params.fold_offset = static_cast<uint32_t>(fold_offset);
                params.reverse = 0;
                Variant variant{.log_w = 0, .wide = p_.wide};
                variant.tile_rows = tile_rows_;
                variant.tile_cols = tile_cols_;
                variant.fold = 2;
                variant.inside = true;
                dispatch(inv_batch, "sm_fconv_rows_inverse_fold2_pair", variant, params,
                         {bind(product_), bind(result_), bind(twiddles_)}, gpu_pairs);
                if (use_flag_) {
                    append_signal_slot(inv_batch, 2);
                    flag_ptr_ = flag_slots_[2];
                    signaled_ = true;
                }
                inv_batch.commit();
            };

            int64_t second_done = 0;
            if (stored_fold2) {
                // Phase 1: Load in2 -> rows_forward(in2) -> cols_spectrum(in2, 0..gpu_cols),
                // overlapping in2's column FFT with CPU loading & transforming in1!
                load(second_, *p_.in2, p_.s2, report2_, rows.n2, p_.reverse2 ? 1 : 3,
                     [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
                    const int64_t ready = loaded == rows.n2 ? loaded : loaded / lanes_x * lanes_x;
                    encode_second(batch, source, second_done, ready);
                    second_done = ready;
                    if (loaded == rows.n2) {
                        SMFusedColsParams sp = columns;
                        sp.first_block = 0;
                        Variant sv = column_variant;
                        sv.fold = 2;
                        sv.pieces = false;
                        sv.inside = (rows.n2 >= group_points);
                        dispatch(batch, "sm_fconv_cols_spectrum", sv, sp,
                                 {bind(spectrum2_), bind(kernel_), bind(twiddles_)}, 2, gpu_cols);
                    }
                });
                // Phase 2: Split in1 forward rows across GPU [0, gpu_r1) and CPU [gpu_r1, rows.n1)!
                // CPU transforms its tail rows directly from in1 -> spectrum1_ (zero first_ copy!)
                // while GPU finishes cols_spectrum(in2) + rows_forward(in1, 0..gpu_r1)!
                const bool hetero_rows1 = cols.n1 <= group_points && rows.n1 >= 2048;
                const int64_t gpu_r1 = hetero_rows1 ? ((rows.n1 * 44 / 100) & ~int64_t{31}) : rows.n1;
                sm_array gpu_in1 = *p_.in1;
                array::Shape gpu_s1 = p_.s1;
                if (gpu_r1 < rows.n1) {
                    gpu_s1.ndim = 2;
                    gpu_s1.dims[0] = static_cast<uint64_t>(gpu_r1);
                    gpu_s1.dims[1] = static_cast<uint64_t>(cols.n1);
                    gpu_s1.elements = gpu_s1.dims[0] * gpu_s1.dims[1];
                }
                load(first_, gpu_in1, gpu_s1, report1_, gpu_r1, 2,
                     [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
                    const int64_t ready = loaded == gpu_r1 ? loaded : loaded / lanes_x * lanes_x;
                    rows_forward(batch, source, bind(spectrum1_), gpu_r1, cols.n1, rows_done, ready,
                                 x.blocks, 0, x.step, stride1, false);
                    rows_done = std::max(rows_done, ready);
                    if (loaded == gpu_r1) {
                        if (use_flag_) append_signal_slot(batch, 0);
                        rows_batch = &batch;
                        batch.commit();
                    }
                });
#if defined(__aarch64__) && defined(__ARM_NEON)
                if (gpu_r1 < rows.n1) {
                    cpu_rows_forward_4096(p_.in1->data, array::is_double(p_.in1->dtype), gpu_r1, rows.n1, cols.n1,
                                          stride1, reinterpret_cast<float*>(mutable_data(spectrum1_.get())), report1_);
                    __builtin_arm_dmb(0xF);
                }
#endif
                if (values_fit()) {
                    gpu::Batch& cb = new_batch();
                    SMFusedColsParams sp = columns;
                    sp.first_block = 0;
                    Variant cv = column_variant;
                    cv.kernel = SM_FCONV_KERNEL_STORED;
                    cv.fold = 2;
                    cv.pieces = false;
                    cv.inside = (gpu_in_rows >= group_points);
                    dispatch(cb, "sm_fconv_cols", cv, sp,
                             {bind(spectrum1_), bind(kernel_), bind(product_), bind(twiddles_)},
                             2, gpu_cols);
                    if (use_flag_) append_signal_slot(cb, 1);
                    cols_batch = &cb;
                    cb.commit();
                }
            } else {
                load(first_, *p_.in1, p_.s1, report1_, rows.n1, 2, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
                    advance(batch, source, loaded, false);
                });
                load(second_, *p_.in2, p_.s2, report2_, rows.n2, p_.reverse2 ? 1 : 3,
                     [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
                    const int64_t ready = loaded == rows.n2 ? loaded : loaded / lanes_x * lanes_x;
                    encode_second(batch, source, second_done, ready);
                    second_done = ready;
                    if (loaded == rows.n2) {
                        const int64_t first_x = x.overlap() ? cols.crop - (cols.n2 - 1) : 0;
                        rows_forward(batch, bind(first_), bind(spectrum1_), gpu_in_rows, cols.n1, rows_done, gpu_in_rows,
                                     x.blocks, first_x, x.step, stride1, false);
                        rows_done = gpu_in_rows;
                        if (hetero_cols) {
                            if (use_flag_) append_signal_slot(batch, 0);
                            rows_batch = &batch;
                            batch.commit();
                            gpu::Batch& cb = new_batch();
                            SMFusedColsParams params = columns;
                            params.first_block = 0;
                            Variant variant = column_variant;
                            variant.kernel = SM_FCONV_KERNEL_TRANSFORM;
                            variant.fold = 2;
                            variant.pieces = false;
                            variant.inside = (gpu_in_rows >= group_points && rows.n2 >= group_points);
                            dispatch(cb, "sm_fconv_cols", variant, params,
                                     {bind(spectrum1_), bind(spectrum2_), bind(product_), bind(twiddles_)},
                                     2, gpu_cols);
                            if (use_flag_) append_signal_slot(cb, 1);
                            cols_batch = &cb;
                            cb.commit();
                        } else {
                            encode_columns(batch, 0, gpu_y_blocks);
                            if (use_flag_) append_signal_slot(batch, 1);
                            cols_batch = &batch;
                            batch.commit();
                            enqueue_inv();
                        }
                    }
                });
            }
            if (values_fit()) {
                if (hetero_cols && rows_batch) {
                    if (use_flag_) {
                        rows_batch->wait_flag(flag_slots_[0], ticket_);
#if defined(__aarch64__)
                        __builtin_arm_dmb(0xF);
#endif
                    } else {
                        rows_batch->wait();
                    }
#if defined(__aarch64__) && defined(__ARM_NEON)
                    cpu_cols_fold2(s1_host, s2_host, prod_host, gpu_cols, width, gpu_in_rows, rows.n2,
                                   stride1, stride2);
                    __builtin_arm_dmb(0xF);
#endif
                    enqueue_inv();
                }
                if (cols_batch && gpu_pairs < group_points) {
                    if (use_flag_) {
                        cols_batch->wait_flag(flag_slots_[1], ticket_);
#if defined(__aarch64__)
                        __builtin_arm_dmb(0xF);
#endif
                    } else {
                        cols_batch->wait();
                    }
#if defined(__aarch64__) && defined(__ARM_NEON)
                    cpu_rows_inverse_fold2(
                        prod_host, res_host, gpu_pairs, rows.out, cols.out, stride1,
                        static_cast<float>(1.0 / static_cast<double>(points_x * points_y)), p_.wide);
#endif
                }
            }
            return;
        }
        load(first_, *p_.in1, p_.s1, report1_, rows.n1, 2, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
            advance(batch, source, loaded, false);
        });
        int64_t second_done = 0;
        load(second_, *p_.in2, p_.s2, report2_, rows.n2, p_.reverse2 ? 1 : 2, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
            const int64_t ready = loaded == rows.n2 ? loaded : loaded / lanes_x * lanes_x;
            encode_second(batch, source, second_done, ready);
            second_done = ready;
            if (loaded == rows.n2) {
                advance(batch, source, rows.n1, true);
                append_signal(batch);
            }
        });
    }

    sm_context* context_;
    const Problem& p_;
    const Plan& plan_;
    bool allow_hetero_ = false;
    bool use_flag_ = false;
    bool signaled_ = false;
    uint32_t ticket_ = 0;
    array::ConvertReport report1_, report2_;
    BufferPtr first_, second_, result_, twiddles_, roots_, flag_buf_;
    volatile uint32_t* flag_ptr_ = nullptr;
    volatile uint32_t* flag_slots_[3] = {};
    BufferPtr spectrum1_, spectrum2_, product_, kernel_;
    uint32_t tile_rows_ = 0, tile_cols_ = 0;
    std::vector<std::unique_ptr<gpu::Batch>> batches_; // after the buffers they bind
};

} // namespace

namespace {
Plan make_plan(const Problem& problem) {
    Plan best = problem.plane ? plan_plane(problem) : plan_line(problem);
    if (problem.plane) { // indices into the spectra are 32-bit too
        const int64_t width = best.x.blocks * best.x.length() + 4096;
        const int64_t rows = std::max({problem.rows.n1, problem.rows.n2, problem.rows.out, best.y.length()}) + 64;
        if (width > (int64_t{1} << 31) / rows) best.cost = INFINITY;
    }
    return best;
}
} // namespace

namespace {
// Of the general engine with transforms of so many elements, without loading.
double general_cost(const Problem& problem, uint64_t elements) {
    return 60e3 + general_element_ns * static_cast<double>(elements) * (problem.complex ? 2.0 : 1.0);
}
} // namespace

double gpu_time(const Problem& problem, uint64_t general_elements) {
    const double bytes = static_cast<double>(problem.s1.elements + problem.s2.elements) * (problem.complex ? 8 : 4);
    return 450e3 + bytes * 0.012 + std::min(make_plan(problem).cost, general_cost(problem, general_elements));
}

BufferPtr run_gpu(sm_context* context, const Problem& problem, uint64_t general_elements, bool allow_hetero) {
    const Plan best = make_plan(problem);
    if (!std::isfinite(best.cost) || (only_engine() != Only::gpu && best.cost > general_cost(problem, general_elements))) return {};
    gpu::doorbell();
    try {
        GpuOperationScope operation(context, true);
        Run run(context, problem, best, allow_hetero && only_engine() != Only::gpu);
        BufferPtr result = run.run();
        if (result) operation.complete();
        return result;
    } catch (const Error& error) {
        // Too little memory, or a pipeline that holds too few threads (shader validation).
        if (error.status == SM_EOOM || error.status == SM_ENOTSUP) return {};
        throw;
    }
}

} // namespace sm::detail::signal::fused
