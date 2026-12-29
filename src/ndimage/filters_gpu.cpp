// GPU engine of the separable filters: every pass in float32, one dispatch per
// pass, all in one command buffer.
//
// The input is narrowed (or copied) once into pooled storage on the
// performance cores; passes then alternate between two pooled float32
// buffers. Only the last pass differs for float64 arrays: its kernel stores
// the widened result directly, so no pass ever reads a float64 and no separate
// conversion pass runs (probes/README.md, rules 1 and 2).
#include "filters.hpp"
#include "filters_gpu_fir.hpp"
#include "linear_times.hpp"
#include "minmax_tiles.hpp"
#include "ndimage_kernels.h"
#include "single_reader.hpp"
#include "core/device_io.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace sm::detail::ndimage {
namespace {
constexpr const char nonfinite_reason[] = "NaN and infinities do not spread like in the exact engine; re-routed to CPU";

// One kernel per summation order (ndimage_kernels.h) and destination type.
constexpr const char* kernels[2][3] = {
    {"sm_ndimage_correlate1d_any_f32", "sm_ndimage_correlate1d_even_f32", "sm_ndimage_correlate1d_odd_f32"},
    {"sm_ndimage_correlate1d_any_f64", "sm_ndimage_correlate1d_even_f64", "sm_ndimage_correlate1d_odd_f64"},
};
constexpr const char* minmax_kernels[2][2] = {
    {"sm_ndimage_minmax1d_min_f32", "sm_ndimage_minmax1d_max_f32"},
    {"sm_ndimage_minmax1d_min_f64", "sm_ndimage_minmax1d_max_f64"},
};
constexpr const char* minmax_vh_pass1_kernels[2] = {
    "sm_ndimage_minmax1d_vh_pass1_min", "sm_ndimage_minmax1d_vh_pass1_max",
};
constexpr const char* minmax_vh_pass2_kernels[2][2] = {
    {"sm_ndimage_minmax1d_vh_pass2_min_f32", "sm_ndimage_minmax1d_vh_pass2_max_f32"},
    {"sm_ndimage_minmax1d_vh_pass2_min_f64", "sm_ndimage_minmax1d_vh_pass2_max_f64"},
};

// The largest power-of-two threadgroup a kernel's pipeline accepts, at most
// 1024 (shader validation lowers a pipeline's capacity to 512).
uint32_t threadgroup_capacity(const char* kernel, std::atomic<uint32_t>& cached) {
    if (const uint32_t known = cached.load(std::memory_order_relaxed)) return known;
    const uint32_t limit = gpu::max_threads_per_group(kernel);
    uint32_t capacity = 1024;
    while (capacity > 1 && capacity > limit) capacity >>= 1;
    cached.store(capacity, std::memory_order_relaxed);
    return capacity;
}

// The smallest power of two that covers `extent`, at most `limit` (a power of two).
uint32_t covering(uint64_t extent, uint32_t limit) {
    uint32_t threads = 1;
    while (threads < extent && threads < limit) threads <<= 1;
    return threads;
}

// The dispatch grid of one pass and the matching kernel extents.
//
// Probe E4 measured the threadgroup shapes on 4096 x 4096: along the
// contiguous axis flat groups of 256-1024 threads are best (0.85 ms against
// 1.37 ms for 32 x 32); along a strided axis 32 x 32 is best (0.86 ms against
// 1.45 ms flat, and 7.4 ms for one column of 1024 rows). What those shapes
// share is that a group's reads cover a compact run of whole cache lines.
// Extents smaller than the measured shapes keep that property by growing the
// group along the next slower direction instead, so no group is mostly idle.
gpu::Grid grid_for_extents(const uint64_t extent[3], bool contiguous, uint32_t capacity, sm_u32 out_extent[3],
                           sm_u32& axis_in_y) {
    gpu::Grid grid;
    if (contiguous) {
        grid.threads[0] = covering(extent[0], capacity);
        grid.threads[1] = covering(extent[1], capacity / grid.threads[0]);
    } else {
        grid.threads[0] = covering(extent[0], std::min<uint32_t>(32, capacity));
        grid.threads[1] = covering(extent[1], capacity / grid.threads[0]);
        // A short axis leaves room: widen the group along the rows instead.
        grid.threads[0] = covering(extent[0], capacity / grid.threads[1]);
        grid.threads[2] = covering(extent[2], capacity / (grid.threads[0] * grid.threads[1]));
    }
    for (int axis = 0; axis < 3; ++axis) {
        grid.groups[axis] = (extent[axis] + grid.threads[axis] - 1) / grid.threads[axis];
        out_extent[axis] = static_cast<uint32_t>(extent[axis]);
    }
    axis_in_y = contiguous ? 0u : 1u;
    return grid;
}

gpu::Grid grid_for(const Pass& pass, uint32_t capacity, SMNdimageCorrelateParams& params) {
    const uint64_t extent[3] = {pass.inner == 1 ? pass.length : pass.inner,
                                pass.inner == 1 ? pass.outer : pass.length,
                                pass.inner == 1 ? 1 : pass.outer};
    return grid_for_extents(extent, pass.inner == 1, capacity, params.extent, params.axis_in_y);
}

gpu::Grid grid_for_minmax(const Pass& pass, uint32_t capacity, SMNdimageMinMax1DParams& params) {
    const uint64_t extent[3] = {pass.inner == 1 ? pass.length : pass.inner,
                                pass.inner == 1 ? pass.outer : pass.length,
                                pass.inner == 1 ? 1 : pass.outer};
    return grid_for_extents(extent, pass.inner == 1, capacity, params.extent, params.axis_in_y);
}

gpu::Grid grid_for_minmax_vh_pass1(const Pass& pass, uint64_t blocks_per_line, uint32_t capacity,
                                   SMNdimageMinMax1DParams& params) {
    const uint64_t extent[3] = {pass.inner == 1 ? blocks_per_line : pass.inner,
                                pass.inner == 1 ? pass.outer : blocks_per_line,
                                pass.inner == 1 ? 1 : pass.outer};
    return grid_for_extents(extent, pass.inner == 1, capacity, params.extent, params.axis_in_y);
}

uint64_t pass_vh_ext_elems(const Pass& pass) noexcept {
    if (!gpu_minmax_use_vanherk(pass)) return 0;
    return pass.outer * (pass.length + pass.size - 1) * pass.inner;
}

// A run of grid rows of one pass. `first` is a multiple of the threadgroup height.
struct RowBand {
    uint64_t first = 0, end = UINT64_MAX;
};
void clip_to_band(gpu::Grid& grid, const RowBand& band, uint64_t rows, sm_u32& first_y) {
    if (band.end == UINT64_MAX) return;
    first_y = static_cast<sm_u32>(band.first);
    grid.groups[1] = (std::min(band.end, rows) - band.first + grid.threads[1] - 1) / grid.threads[1];
}

void encode_minmax_pass(sm_context* context, gpu::Batch& batch, const Pass& pass, const sm_buffer* src,
                        const sm_buffer* dst, bool widen_store, const sm_buffer* vh_prefix,
                        const sm_buffer* vh_suffix, const RowBand& band = {}) {
    static std::atomic<uint32_t> direct_caps[2][2] = {};
    static std::atomic<uint32_t> vh1_caps[2] = {};
    static std::atomic<uint32_t> vh2_caps[2][2] = {};
    const uint32_t is_max = pass.kind == SM_NDIMAGE_MAXIMUM ? 1u : 0u;
    const uint32_t wide_idx = widen_store ? 1u : 0u;
    if (gpu_minmax_use_vanherk(pass) && vh_prefix && vh_suffix) {
        const uint64_t ext_len = pass.length + pass.size - 1;
        const uint64_t blocks = (ext_len + pass.size - 1) / pass.size;
        SMNdimageMinMax1DParams p1{};
        const char* k1 = minmax_vh_pass1_kernels[is_max];
        const gpu::Grid g1 = grid_for_minmax_vh_pass1(pass, blocks, threadgroup_capacity(k1, vh1_caps[is_max]), p1);
        p1.length = static_cast<uint32_t>(pass.length);
        p1.stride = static_cast<uint32_t>(pass.inner);
        p1.taps = static_cast<uint32_t>(pass.size);
        p1.before = static_cast<uint32_t>(pass.before);
        p1.mode = pass.mode;
        p1.ext_len = static_cast<uint32_t>(ext_len);
        p1.cval = static_cast<float>(pass.cval);
        batch.dispatch(k1, p1,
                       {gpu::bind(src, context), gpu::bind(vh_prefix, context), gpu::bind(vh_suffix, context)}, g1);

        SMNdimageMinMax1DParams p2{};
        const char* k2 = minmax_vh_pass2_kernels[wide_idx][is_max];
        const gpu::Grid g2 = grid_for_minmax(pass, threadgroup_capacity(k2, vh2_caps[wide_idx][is_max]), p2);
        p2.length = static_cast<uint32_t>(pass.length);
        p2.stride = static_cast<uint32_t>(pass.inner);
        p2.taps = static_cast<uint32_t>(pass.size);
        p2.before = static_cast<uint32_t>(pass.before);
        p2.mode = pass.mode;
        p2.ext_len = static_cast<uint32_t>(ext_len);
        p2.cval = static_cast<float>(pass.cval);
        batch.dispatch(k2, p2,
                       {gpu::bind(vh_prefix, context), gpu::bind(vh_suffix, context), gpu::bind(dst, context)}, g2);
        return;
    }
    SMNdimageMinMax1DParams params{};
    const char* kernel = minmax_kernels[wide_idx][is_max];
    gpu::Grid grid = grid_for_minmax(pass, threadgroup_capacity(kernel, direct_caps[wide_idx][is_max]), params);
    clip_to_band(grid, band, params.extent[1], params.first_y);
    params.length = static_cast<uint32_t>(pass.length);
    params.stride = static_cast<uint32_t>(pass.inner);
    params.taps = static_cast<uint32_t>(pass.size);
    params.before = static_cast<uint32_t>(pass.before);
    params.mode = pass.mode;
    params.ext_len = 0u;
    params.cval = static_cast<float>(pass.cval);
    batch.dispatch(kernel, params, {gpu::bind(src, context), gpu::bind(dst, context)}, grid);
}

uint32_t symmetry_index(Symmetry symmetry) {
    switch (symmetry) {
    case Symmetry::even: return SM_NDIMAGE_SYMMETRY_EVEN;
    case Symmetry::odd: return SM_NDIMAGE_SYMMETRY_ODD;
    default: return SM_NDIMAGE_SYMMETRY_NONE;
    }
}
constexpr double float32_overflow_threshold = 0x1.ffffffp127;

// The end of a run_gpu_fir call: true when it settled the call, one way or the other.
bool settled_by_fir(const BufferPtr& result, const std::string& refusal, bool bad_input, bool allow_cpu_fallback) {
    if (!result && !refusal.empty() && !allow_cpu_fallback) {
        throw Error(SM_ENOTSUP, bad_input ? refusal
                                          : "values exceed single-precision range; forced GPU cannot fall back to CPU");
    }
    return result || !refusal.empty();
}

bool overflows_float32(double value) noexcept {
    return std::isfinite(value) && std::fabs(value) >= float32_overflow_threshold;
}

std::string check_passes_parameters_range(const std::vector<Pass>& passes) {
    for (const Pass& pass : passes) {
        if (pass.mode == SM_NDIMAGE_CONSTANT && overflows_float32(pass.cval)) {
            return "constant cval exceeds single-precision range; re-routed to CPU";
        }
        if (pass.kind == SM_NDIMAGE_CORRELATE) {
            for (uint64_t j = 0; j < pass.size; ++j) {
                if (overflows_float32(pass.weights[j])) {
                    return "filter weights exceed single-precision range; re-routed to CPU";
                }
            }
        }
    }
    return {};
}

std::string check_parameters_range(const Plan& plan) {
    return check_passes_parameters_range(plan.passes);
}

// SciPy stores every stage of a minimum, maximum or grey-morphology filter of an
// integer array in that integer type, fill values included. Kernels that keep
// float32 between stages agree only if the type holds the fill value: exactly
// where the stages are added or subtracted (`combined`), after truncation where
// they are only compared.
std::string check_integer_fill(const std::vector<Pass>& passes, uint32_t dtype, bool combined) {
    double low = 0.0, high = 16777216.0; // beyond 2^24 float32 skips integers
    switch (dtype) {
    case SM_BOOL:
    case SM_UINT8: high = 255.0; break;
    case SM_INT8: low = -128.0; high = 127.0; break;
    case SM_UINT16: high = 65535.0; break;
    case SM_INT16: low = -32768.0; high = 32767.0; break;
    case SM_UINT32:
    case SM_UINT64: break;
    case SM_INT32:
    case SM_INT64: low = -high; break;
    default: return {};
    }
    for (const Pass& pass : passes) {
        if (pass.mode != SM_NDIMAGE_CONSTANT || (pass.kind != SM_NDIMAGE_MINIMUM && pass.kind != SM_NDIMAGE_MAXIMUM)) continue;
        const double whole = std::trunc(pass.cval);
        if (!(whole >= low && whole <= high) || (combined && whole != pass.cval))
            return "the integer input type does not hold the constant cval; re-routed to CPU";
    }
    return {};
}

// A product below 2^-126 is lost in float32, a square of anything below 2^-63.
// Next to values of ordinary size nobody misses them. But where not even the
// largest result (times taps) could reach these bounds, they would cost more than
// single precision's own rounding does, and SM_EXECUTION_AUTO keeps the CPU.
constexpr double least_result = 0x1p-100, least_norm = 0x1p-40;
constexpr const char* too_small = "values too small for the digits of single precision; re-routed to CPU";

// out_least: the smallest bound of a pass's results, by the taps they sum.
std::string check_chain_gain_range(const std::vector<Pass>& passes, const array::ConvertReport& report,
                                   bool input_is_double, double& out_m, double& out_e, double& out_least) {
    constexpr double u = 0x1p-24;
    out_least = INFINITY;
    double m = std::fabs(static_cast<double>(static_cast<float>(report.max_finite)));
    double e = u * m;
    for (const Pass& pass : passes) {
        if (pass.mode == SM_NDIMAGE_CONSTANT && std::isfinite(pass.cval)) {
            const double c = std::fabs(static_cast<double>(static_cast<float>(pass.cval)));
            if (c > m) {
                m = c;
            }
            e = std::max(e, u * c);
        }
        if (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) {
            continue;
        }
        // Symmetric and antisymmetric kernels (including odd-sized uniform passes)
        // evaluate (below +- above) in float32 before multiplying by the tap weight.
        if (pass.size > 1 && pass.symmetry != Symmetry::none &&
            (!std::isfinite(m + e) || 2.0 * (m + e) >= float32_overflow_threshold)) {
            return input_is_double
                       ? "float64 symmetric filter pair sum overflowed float32; re-routed to CPU"
                       : "mixed-precision symmetric filter pair sum overflowed float32; re-routed to CPU";
        }
        double gain = 0.0;
        if (pass.kind == SM_NDIMAGE_UNIFORM) {
            const double w = std::fabs(static_cast<double>(static_cast<float>(1.0 / static_cast<double>(pass.size))));
            gain = static_cast<double>(pass.size) * w;
        } else if (pass.symmetry != Symmetry::none) {
            // Symmetric/antisymmetric kernels read weights[0..half] and multiply
            // weights[j] (j < half) by (below +- above), even if weights[size-1-j] is NaN.
            const uint64_t half = pass.size / 2;
            const double center = std::fabs(static_cast<double>(static_cast<float>(pass.weights[half])));
            if (std::isfinite(center)) gain += center;
            for (uint64_t j = 0; j < half; ++j) {
                const double aw = std::fabs(static_cast<double>(static_cast<float>(pass.weights[j])));
                if (std::isfinite(aw)) gain += 2.0 * aw;
            }
        } else {
            for (uint64_t j = 0; j < pass.size; ++j) {
                const double aw = std::fabs(static_cast<double>(static_cast<float>(pass.weights[j])));
                if (std::isfinite(aw)) gain += aw;
            }
        }
        e = gain * e + static_cast<double>(pass.size + 3) * u * gain * m;
        m *= gain;
        if (m > 0.0) out_least = std::min(out_least, m / static_cast<double>(pass.size));
        if (!std::isfinite(m + e) || m + e >= float32_overflow_threshold) {
            return input_is_double
                       ? "float64 filter gain overflowed float32; re-routed to CPU"
                       : "mixed-precision filter gain overflowed float32; re-routed to CPU";
        }
    }
    out_m = m;
    out_e = e;
    return {};
}

std::string check_gain_range(const Plan& plan, const array::ConvertReport& report, bool input_is_double, bool automatic) {
    double m = 0.0, e = 0.0, least = 0.0;
    std::string error = check_chain_gain_range(plan.passes, report, input_is_double, m, e, least);
    if (error.empty() && automatic && least < least_result) error = too_small;
    return error;
}

std::string check_composite_gain_range(const CompositePlan& plan, const array::ConvertReport& report,
                                       bool input_is_double, bool automatic) {
    constexpr double u = 0x1p-24;
    const size_t k_count = plan.chains.size();
    double sum_m = 0.0, sum_e = 0.0, sq_sum = 0.0;
    for (size_t k = 0; k < k_count; ++k) {
        double mk = 0.0, ek = 0.0, least = 0.0;
        std::string err = check_chain_gain_range(plan.chains[k], report, input_is_double, mk, ek, least);
        if (err.empty() && automatic && least < least_result) err = too_small;
        if (!err.empty()) return err;
        sum_m += mk;
        sum_e += ek;
        const double bound_k = mk + ek;
        sq_sum += bound_k * bound_k;
    }
    if (plan.combine_op == SM_NDIMAGE_COMBINE_SUM || plan.combine_op == SM_NDIMAGE_COMBINE_SUB) {
        sum_e += static_cast<double>(k_count > 0 ? k_count - 1 : 0) * u * sum_m;
        if (!std::isfinite(sum_m + sum_e) || sum_m + sum_e >= float32_overflow_threshold) {
            return input_is_double
                       ? "float64 composite filter sum overflowed float32; re-routed to CPU"
                       : "mixed-precision composite filter sum overflowed float32; re-routed to CPU";
        }
        if (plan.combine_op == SM_NDIMAGE_COMBINE_SUB && array::is_integer(plan.out_dtype) &&
            sum_m >= static_cast<double>(uint64_t{1} << 24)) {
            return "integer composite subtraction exceeds exact float32 range; re-routed to CPU";
        }
    } else if (plan.combine_op == SM_NDIMAGE_COMBINE_MORPH_LAPLACE) {
        const double in_m = std::fabs(static_cast<double>(static_cast<float>(report.max_finite)));
        const double total_m = sum_m + 2.0 * in_m;
        const double total_e = sum_e + 3.0 * u * total_m;
        if (!std::isfinite(total_m + total_e) || total_m + total_e >= float32_overflow_threshold) {
            return input_is_double
                       ? "float64 morphological laplace overflowed float32; re-routed to CPU"
                       : "mixed-precision morphological laplace overflowed float32; re-routed to CPU";
        }
        if (array::is_integer(plan.out_dtype) && total_m >= static_cast<double>(uint64_t{1} << 24)) {
            return "integer morphological laplace exceeds exact float32 range; re-routed to CPU";
        }
    } else {
        if (!std::isfinite(sq_sum) ||
            sq_sum * (1.0 + static_cast<double>(k_count + 1) * u) >= float32_overflow_threshold) {
            return input_is_double
                       ? "float64 composite gradient square sum overflowed float32; re-routed to CPU"
                       : "mixed-precision composite gradient square sum overflowed float32; re-routed to CPU";
        }
        if (automatic && sum_m > 0.0 && std::sqrt(sq_sum) < least_norm) return too_small;
    }
    return {};
}
} // namespace

BufferPtr run_gpu(sm_context* context, const Plan& plan, const sm_array& input, bool allow_cpu_fallback,
                  std::string& overflow_reason, bool dense_safe, uint32_t* engine, bool finite_only) {
    static std::atomic<uint32_t> capacities[2][3] = {};
    trace_mark("enter");
    overflow_reason = check_parameters_range(plan);
    if (!overflow_reason.empty()) {
        if (!allow_cpu_fallback) {
            throw Error(SM_ENOTSUP, "values exceed single-precision range; forced GPU cannot fall back to CPU");
        }
        return BufferPtr{};
    }

    const size_t count = plan.passes.size();
    const uint64_t elements = plan.shape.elements;
    const bool input_is_double = plan.dtype == SM_FLOAT64;
    if (blocks_pay({plan.shape, plan.dtype, plan.out_dtype ? plan.out_dtype : plan.dtype, {plan.passes}})) {
        bool bad_input = false;
        const auto check = [&](const array::ConvertReport& report) -> std::string {
            const char* error = report.filter_input_range_error();
            bad_input = error != nullptr;
            if (!error && finite_only && report.has_nonfinite) return nonfinite_reason;
            return error ? error : check_gain_range(plan, report, input_is_double, allow_cpu_fallback);
        };
        BufferPtr result = run_gpu_fir(context, plan, input, check, overflow_reason, dense_safe, engine);
        if (settled_by_fir(result, overflow_reason, bad_input, allow_cpu_fallback)) return result;
    }

    // Overhanging 1-D linear pass along contiguous short rows (e.g. 8192 x 64, 513 taps):
    // Fold the boundary-extended tap sum into an L x L matrix M (accumulated in double)
    // and evaluate Y = X @ M (+ bias) via Accelerate AMX cblas_sgemm!
    if (allow_cpu_fallback && count == 1 && engine) {
        const Pass& pass = plan.passes[0];
        const uint32_t out_dtype = plan.out_dtype ? plan.out_dtype : plan.dtype;
        if ((pass.kind == SM_NDIMAGE_CORRELATE || pass.kind == SM_NDIMAGE_UNIFORM) &&
            pass.inner == 1 && pass.size > 2 * pass.length && pass.length >= 4 && pass.length <= 256 &&
            pass.outer >= 64 && array::is_real(input.dtype) && array::is_real(out_dtype)) {
            bool weights_finite = !(pass.mode == SM_NDIMAGE_CONSTANT && !std::isfinite(pass.cval));
            if (weights_finite && pass.kind == SM_NDIMAGE_CORRELATE) {
                for (uint64_t j = 0; j < pass.size; ++j) {
                    if (!std::isfinite(pass.weights[j])) { weights_finite = false; break; }
                }
            }
            if (weights_finite) {
                const uint64_t M_rows = pass.outer, L = pass.length;
                const int64_t n = static_cast<int64_t>(L), before = static_cast<int64_t>(pass.before);
                std::vector<double> mat_d(L * L, 0.0), bias_d(L, 0.0);
                const double uni_w = pass.kind == SM_NDIMAGE_UNIFORM ? 1.0 / static_cast<double>(pass.size) : 0.0;
                for (uint64_t x = 0; x < L; ++x) {
                    for (uint64_t j = 0; j < pass.size; ++j) {
                        const double wj = pass.kind == SM_NDIMAGE_UNIFORM ? uni_w : pass.weights[j];
                        const int64_t p = static_cast<int64_t>(x) - before + static_cast<int64_t>(j);
                        const int64_t q = (p >= 0 && p < n) ? p : extend(p, n, pass.mode);
                        if (q < 0) bias_d[x] += wj * pass.cval;
                        else mat_d[static_cast<size_t>(q) * L + x] += wj;
                    }
                }
                std::vector<float> mat_f(L * L), bias_f(L);
                bool has_bias = false, finite_folded = true;
                for (size_t i = 0; i < L * L; ++i) {
                    mat_f[i] = static_cast<float>(mat_d[i]);
                    finite_folded &= std::isfinite(mat_f[i]);
                }
                for (size_t i = 0; i < L; ++i) {
                    bias_f[i] = static_cast<float>(bias_d[i]);
                    finite_folded &= std::isfinite(bias_f[i]);
                    has_bias |= (bias_f[i] != 0.0f);
                }
                if (!finite_folded) {
                    // Folded weights/bias overflow float32: fall through to standard range check.
                } else {
                    // Convert input to float32 in parallel and validate range.
                    BufferPtr x_buf = array::allocate(context, elements * sizeof(float));
                    float* const x_ptr = reinterpret_cast<float*>(mutable_data(x_buf.get()));
                    const unsigned lanes = std::min<unsigned>(parallel::hardware_lanes(),
                                                              std::max<unsigned>(1u, static_cast<unsigned>(elements >> 15)));
                    std::vector<fir::SingleReader> readers(lanes, fir::SingleReader(input));
                    parallel::run_lanes(lanes, [&](unsigned lane) {
                        const uint64_t r0 = M_rows * lane / lanes, r1 = M_rows * (lane + 1) / lanes;
                        if (r0 < r1) readers[lane].read(r0 * L, x_ptr + r0 * L, (r1 - r0) * L);
                    });
                    array::ConvertReport report;
                    for (const auto& r : readers) r.merge_into(report);
                    const char* err = report.filter_input_range_error();
                    if (!report.has_nonfinite) {
                        overflow_reason = err ? std::string(err) : check_gain_range(plan, report, input_is_double, allow_cpu_fallback);
                        if (!overflow_reason.empty()) return BufferPtr{};
                        BufferPtr y_buf = array::allocate(context, elements * sizeof(float));
                        float* const y_ptr = reinterpret_cast<float*>(mutable_data(y_buf.get()));
                        // Split rows across 4 P-core clusters (4 AMX units) for peak AMX throughput!
                        const unsigned gemm_lanes = std::min<unsigned>(4u, std::max<unsigned>(1u, static_cast<unsigned>(M_rows / 512)));
                        parallel::run_lanes(gemm_lanes, [&](unsigned lane) {
                            const uint64_t r0 = M_rows * lane / gemm_lanes, r1 = M_rows * (lane + 1) / gemm_lanes;
                            if (r0 >= r1) return;
                            float* const y_sub = y_ptr + r0 * L;
                            if (has_bias) {
                                for (uint64_t r = 0; r < r1 - r0; ++r) std::memcpy(y_sub + r * L, bias_f.data(), L * sizeof(float));
                            }
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                        static_cast<int>(r1 - r0), static_cast<int>(L), static_cast<int>(L),
                                        1.0f, x_ptr + r0 * L, static_cast<int>(L),
                                        mat_f.data(), static_cast<int>(L),
                                        has_bias ? 1.0f : 0.0f, y_sub, static_cast<int>(L));
                        });
                        *engine = SM_EXECUTION_CPU;
                        if (out_dtype == SM_FLOAT32) return y_buf;
                        BufferPtr out_buf = array::allocate(context, elements * array::dtype_size(out_dtype));
                        uint8_t* const out_ptr = mutable_data(out_buf.get());
                        if (out_dtype == SM_FLOAT64) {
                            double* const dst_d = reinterpret_cast<double*>(out_ptr);
                            parallel::run_lanes(lanes, [&](unsigned lane) {
                                const uint64_t e0 = elements * lane / lanes, e1 = elements * (lane + 1) / lanes;
                                uint64_t i = e0;
                                for (; i + 8 <= e1; i += 8) {
                                    const float32x4_t a = vld1q_f32(y_ptr + i), b = vld1q_f32(y_ptr + i + 4);
                                    vst1q_f64(dst_d + i, vcvt_f64_f32(vget_low_f32(a)));
                                    vst1q_f64(dst_d + i + 2, vcvt_high_f64_f32(a));
                                    vst1q_f64(dst_d + i + 4, vcvt_f64_f32(vget_low_f32(b)));
                                    vst1q_f64(dst_d + i + 6, vcvt_high_f64_f32(b));
                                }
                                for (; i < e1; ++i) dst_d[i] = static_cast<double>(y_ptr[i]);
                            });
                        } else {
                            const uint64_t esize = array::dtype_size(out_dtype);
                            parallel::parallel_ranges(elements, uint64_t{1} << 16, 64, [&](unsigned, uint64_t begin, uint64_t end) {
                                fir::cast_run(y_ptr + begin, out_dtype, out_ptr + begin * esize, end - begin, dense_safe);
                            });
                        }
                        return out_buf;
                    }
                }
            }
        }
    }
    const uint32_t out_dtype = plan.out_dtype ? plan.out_dtype : plan.dtype;
    const bool direct_f64_store = out_dtype == SM_FLOAT64;
    const bool needs_post_cast = array::is_int_or_bool(out_dtype);
    const auto tiles = plan_minmax_tiles(plan);
    if (needs_post_cast && !(tiles && tiles->element != SM_FLOAT32)) {
        overflow_reason = check_integer_fill(plan.passes, plan.dtype, /*combined=*/false);
        if (!overflow_reason.empty()) {
            if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
            return BufferPtr{};
        }
    }
    if (tiles) {
        const auto refuse = [&](const array::ConvertReport& report) { return check_gain_range(plan, report, input_is_double, /*automatic=*/false); };
        BufferPtr result = run_minmax_tiles(context, *tiles, input, refuse, allow_cpu_fallback, finite_only, overflow_reason);
        if (result || !overflow_reason.empty()) return result;
    }

    GpuOperationScope operation(context, true);
    gpu::doorbell();

    // All correlate/uniform passes' weights in one small buffer, narrowed like the data.
    uint64_t total_taps = 0;
    uint64_t max_vh_elems = 0;
    for (const Pass& pass : plan.passes) {
        if (pass.kind == SM_NDIMAGE_CORRELATE || pass.kind == SM_NDIMAGE_UNIFORM) total_taps += pass.size;
        max_vh_elems = std::max(max_vh_elems, pass_vh_ext_elems(pass));
    }
    BufferPtr weights = total_taps ? array::allocate(context, total_taps * sizeof(float)) : BufferPtr();
    std::vector<uint32_t> weight_offsets(count, 0);
    if (total_taps) {
        float* const all = reinterpret_cast<float*>(mutable_data(weights.get()));
        float* w = all;
        for (size_t i = 0; i < count; ++i) {
            const Pass& pass = plan.passes[i];
            weight_offsets[i] = static_cast<uint32_t>(w - all);
            if (pass.kind == SM_NDIMAGE_UNIFORM) {
                std::fill_n(w, pass.size, static_cast<float>(1.0 / static_cast<double>(pass.size)));
                w += pass.size;
            } else if (pass.kind == SM_NDIMAGE_CORRELATE) {
                for (uint64_t j = 0; j < pass.size; ++j) w[j] = static_cast<float>(pass.weights[j]);
                w += pass.size;
            }
        }
    }
    BufferPtr vh_prefix = max_vh_elems ? array::allocate(context, max_vh_elems * sizeof(float)) : BufferPtr();
    BufferPtr vh_suffix = max_vh_elems ? array::allocate(context, max_vh_elems * sizeof(float)) : BufferPtr();

    // Pass i reads buffer i % 2 and writes the other one; a float64 result has
    // its own buffer, written by the last pass. Integer/bool results write
    // float32 then post-cast on P-cores.
    BufferPtr single[2];
    if (count > 1 || !direct_f64_store) single[1] = array::allocate(context, elements * sizeof(float));
    BufferPtr wide = direct_f64_store ? array::allocate(context, elements * sizeof(double)) : BufferPtr();
    trace_mark("encode0");

    const sm_buffer* slots[2] = {nullptr, single[1].get()}; // slot 0, the input, exists once loading has begun
    const auto encode = [&](gpu::Batch& batch, size_t i, const RowBand& band) {
        const sm_buffer* source = slots[i % 2];
        const Pass& pass = plan.passes[i];
        const bool last = i + 1 == count;
        const sm_buffer* destination = last && direct_f64_store ? wide.get() : slots[(i + 1) % 2];
        if (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) {
            encode_minmax_pass(context, batch, pass, source, destination, last && direct_f64_store,
                               vh_prefix.get(), vh_suffix.get(), band);
            return;
        }
        const uint32_t wide_store = last && direct_f64_store, order = symmetry_index(pass.symmetry);
        const char* kernel = kernels[wide_store][order];
        const uint32_t capacity = threadgroup_capacity(kernel, capacities[wide_store][order]);
        SMNdimageCorrelateParams params{};
        gpu::Grid grid = grid_for(pass, capacity, params);
        clip_to_band(grid, band, params.extent[1], params.first_y);
        params.length = static_cast<uint32_t>(pass.length);
        params.stride = static_cast<uint32_t>(pass.inner);
        params.taps = static_cast<uint32_t>(pass.size);
        params.weight_offset = weight_offsets[i];
        params.before = static_cast<uint32_t>(pass.before);
        params.mode = pass.mode;
        params.cval = static_cast<float>(pass.cval);
        batch.dispatch(kernel, params,
                       {gpu::bind(source, context), gpu::bind(destination, context),
                        gpu::bind(weights.get(), context)},
                       grid);
    };

    // The first pass starts on the leading rows while the rest of the input is
    // still being narrowed. Its lines are rows (contiguous axis) or it steps
    // along the rows (axis 0); a band then needs `reach` more rows than it
    // writes. Wrapped edges read the far end of the array: no bands for them.
    const Pass& head = plan.passes.front();
    const bool contiguous = head.inner == 1;
    const uint64_t rows = contiguous ? head.outer : head.length;
    const uint64_t reach = contiguous ? 0 : std::max(head.before, head.size - 1 - head.before);
    constexpr uint64_t row_step = 32; // a multiple of every threadgroup height grid_for_extents picks here
    constexpr uint32_t bands = 4;
    const uint64_t row_threads = contiguous ? head.length : head.inner; // 32 or more: groups are at most 32 rows high
    const bool banded = elements >= (uint64_t{1} << 20) && rows >= 512 && 4 * reach < rows &&
                        row_threads >= 32 &&
                        (contiguous || (head.outer == 1 && head.mode != SM_NDIMAGE_WRAP)) &&
                        !pass_vh_ext_elems(head);
    array::ConvertReport report;
    BufferPtr typed;
    std::unique_ptr<gpu::Input> direct;
    if (array::is_small_int(input.dtype) || find_owned(context, input.data, elements * array::dtype_size(input.dtype)))
        direct = std::make_unique<gpu::Input>(context, input, plan.shape, /*raw_bool=*/true);
    std::vector<std::unique_ptr<gpu::Batch>> batches;
    const auto encode_cast = [&](gpu::Batch& batch) {
        if (needs_post_cast)
            typed = gpu::encode_store(context, batch, slots[count % 2], out_dtype, elements, dense_safe);
    };
    if (direct) {
        slots[0] = direct->get();
        // An input bound in place is the caller's array: later passes must not write to it.
        if (count > 1) {
            single[0] = array::allocate(context, elements * sizeof(float));
            batches.push_back(std::make_unique<gpu::Batch>(context));
            direct->encode(*batches.back());
            encode(*batches.back(), 0, {});
            slots[0] = single[0].get();
            for (size_t i = 1; i < count; ++i) encode(*batches.back(), i, {});
        } else {
            batches.push_back(std::make_unique<gpu::Batch>(context));
            direct->encode(*batches.back());
            encode(*batches.back(), 0, {});
        }
        encode_cast(*batches.back());
    } else if (banded) {
        uint64_t done = 0;
        array::load_single_banded(
            context, input, plan.shape, single[0], &report, /*raw_bool=*/true, rows, bands,
            [&](const sm_buffer* source, uint64_t loaded) {
                const uint64_t end = loaded == rows ? rows : (loaded - std::min(loaded, reach)) / row_step * row_step;
                if (end <= done) return;
                slots[0] = source;
                batches.push_back(std::make_unique<gpu::Batch>(context));
                encode(*batches.back(), 0, {done, end});
                done = end;
                if (loaded == rows) {
                    for (size_t i = 1; i < count; ++i) encode(*batches.back(), i, {});
                    encode_cast(*batches.back());
                }
                batches.back()->commit();
            });
    } else {
        single[0] = array::load_single(context, input, plan.shape, &report, /*raw_bool=*/true);
    }
    // The values decide last whether single precision can carry this call. By
    // then the GPU may be at work on it: a refused result is dropped.
    bool bad_input = false;
    const auto check_values = [&](const array::ConvertReport& values) -> std::string {
        const char* error = values.filter_input_range_error();
        bad_input = error != nullptr;
        if (!error && finite_only && values.has_nonfinite) return nonfinite_reason;
        return error ? error : check_gain_range(plan, values, input_is_double, allow_cpu_fallback);
    };
    overflow_reason = direct ? direct->run(*batches.back(), check_values) : check_values(report);
    if (!overflow_reason.empty()) {
        batches.clear(); // waits
        if (!allow_cpu_fallback) {
            throw Error(SM_ENOTSUP, bad_input
                                        ? overflow_reason
                                        : "values exceed single-precision range; forced GPU cannot fall back to CPU");
        }
        return BufferPtr{};
    }
    if (batches.empty()) {
        batches.push_back(std::make_unique<gpu::Batch>(context));
        slots[0] = single[0].get();
        for (size_t i = 0; i < count; ++i) encode(*batches.back(), i, {});
        encode_cast(*batches.back());
        batches.back()->commit();
    }
    trace_mark("loaded");
    if (!direct) for (auto& batch : batches) batch->wait();
    trace_mark("waited");
    operation.complete();
    if (direct_f64_store) return wide;
    return needs_post_cast ? std::move(typed) : std::move(single[count % 2]);
}

BufferPtr run_gpu_composite(sm_context* context, const CompositePlan& plan, const sm_array& input,
                            bool allow_cpu_fallback, std::string& overflow_reason, uint32_t* engine, bool finite_only) {
    static std::atomic<uint32_t> capacities[2][3] = {};
    for (const auto& chain : plan.chains) {
        overflow_reason = check_passes_parameters_range(chain);
        if (!overflow_reason.empty()) {
            if (!allow_cpu_fallback) {
                throw Error(SM_ENOTSUP, "values exceed single-precision range; forced GPU cannot fall back to CPU");
            }
            return BufferPtr{};
        }
    }

    const uint64_t elements = plan.shape.elements;
    const bool input_is_double = plan.in_dtype == SM_FLOAT64;
    if (blocks_pay({plan.shape, plan.in_dtype, plan.out_dtype, plan.chains})) {
        bool bad_input = false;
        const auto check = [&](const array::ConvertReport& report) -> std::string {
            const char* error = report.filter_input_range_error();
            bad_input = error != nullptr;
            if (!error && finite_only && report.has_nonfinite) return nonfinite_reason;
            return error ? error : check_composite_gain_range(plan, report, input_is_double, allow_cpu_fallback);
        };
        BufferPtr result = run_gpu_fir(context, plan, input, check, overflow_reason, engine);
        if (settled_by_fir(result, overflow_reason, bad_input, allow_cpu_fallback)) return result;
    }
    const bool direct_f64_store = plan.out_dtype == SM_FLOAT64;
    const bool needs_post_cast = array::is_int_or_bool(plan.out_dtype);
    const auto tiles = plan_minmax_tiles(plan);
    for (const auto& chain : plan.chains) {
        if (tiles && tiles->element != SM_FLOAT32) break; // works in the integer type itself
        overflow_reason = check_integer_fill(chain, plan.in_dtype, /*combined=*/true);
        if (overflow_reason.empty()) continue;
        if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
        return BufferPtr{};
    }
    if (tiles) {
        const auto refuse = [&](const array::ConvertReport& report) {
            return check_composite_gain_range(plan, report, input_is_double, /*automatic=*/false);
        };
        BufferPtr result = run_minmax_tiles(context, *tiles, input, refuse, allow_cpu_fallback, finite_only, overflow_reason);
        if (result || !overflow_reason.empty()) return result;
    }

    gpu::doorbell();
    const gpu::Input single_in(context, input, plan.shape, /*raw_bool=*/true);

    GpuOperationScope operation(context, true);

    uint64_t total_taps = 0;
    uint64_t max_vh_elems = 0;
    size_t max_passes = 0;
    for (const auto& chain : plan.chains) {
        max_passes = std::max(max_passes, chain.size());
        for (const Pass& pass : chain) {
            if (pass.kind == SM_NDIMAGE_CORRELATE || pass.kind == SM_NDIMAGE_UNIFORM) total_taps += pass.size;
            max_vh_elems = std::max(max_vh_elems, pass_vh_ext_elems(pass));
        }
    }
    BufferPtr weights = total_taps ? array::allocate(context, total_taps * sizeof(float)) : BufferPtr();
    if (total_taps) {
        float* w = reinterpret_cast<float*>(mutable_data(weights.get()));
        for (const auto& chain : plan.chains) {
            for (const Pass& pass : chain) {
                if (pass.kind == SM_NDIMAGE_UNIFORM) {
                    std::fill_n(w, pass.size, static_cast<float>(1.0 / static_cast<double>(pass.size)));
                    w += pass.size;
                } else if (pass.kind == SM_NDIMAGE_CORRELATE) {
                    for (uint64_t j = 0; j < pass.size; ++j) w[j] = static_cast<float>(pass.weights[j]);
                    w += pass.size;
                }
            }
        }
    }
    BufferPtr vh_prefix = max_vh_elems ? array::allocate(context, max_vh_elems * sizeof(float)) : BufferPtr();
    BufferPtr vh_suffix = max_vh_elems ? array::allocate(context, max_vh_elems * sizeof(float)) : BufferPtr();

    const size_t k_count = plan.chains.size();
    const bool is_grad = plan.combine_op == SM_NDIMAGE_COMBINE_SQRT_SUM_SQ;
    const uint64_t f32_bytes = elements * sizeof(float);

    BufferPtr ping = (max_passes >= 2) ? array::allocate(context, f32_bytes) : BufferPtr();
    BufferPtr pong = (max_passes >= 3) ? array::allocate(context, f32_bytes) : BufferPtr();
    BufferPtr res0 = ((k_count >= 2 || (k_count == 1 && is_grad)) && !plan.chains[0].empty())
                         ? array::allocate(context, f32_bytes)
                         : BufferPtr();
    BufferPtr res1;
    if (k_count >= 2) {
        bool need_res1 = false;
        for (size_t k = 1; k < k_count; ++k) {
            if (!plan.chains[k].empty()) {
                need_res1 = true;
                break;
            }
        }
        if (need_res1) res1 = array::allocate(context, f32_bytes);
    }
    BufferPtr acc = (k_count >= 3) ? array::allocate(context, f32_bytes) : BufferPtr();
    const uint64_t gpu_out_bytes = needs_post_cast ? f32_bytes : elements * array::dtype_size(plan.out_dtype);
    BufferPtr out_buf = array::allocate(context, gpu_out_bytes);

    BufferPtr typed_out;
    gpu::Batch batch(context);
    single_in.encode(batch);
    uint32_t weight_offset = 0;

    auto encode_chain = [&](const std::vector<Pass>& chain, const sm_buffer* dst_buf, bool widen_last) -> const sm_buffer* {
        if (chain.empty()) return single_in.get();
        const size_t count = chain.size();
        const sm_buffer* src = single_in.get();
        for (size_t i = 0; i < count; ++i) {
            const Pass& pass = chain[i];
            const bool last = (i + 1 == count);
            const sm_buffer* dst = last ? dst_buf : (((count - 1 - i) % 2 == 1) ? ping.get() : pong.get());
            if (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) {
                encode_minmax_pass(context, batch, pass, src, dst, last && widen_last, vh_prefix.get(), vh_suffix.get());
                src = dst;
                continue;
            }
            const uint32_t wide_store = (last && widen_last) ? 1u : 0u;
            const uint32_t order = symmetry_index(pass.symmetry);
            const char* kernel = kernels[wide_store][order];
            const uint32_t capacity = threadgroup_capacity(kernel, capacities[wide_store][order]);
            SMNdimageCorrelateParams params{};
            const gpu::Grid grid = grid_for(pass, capacity, params);
            params.length = static_cast<uint32_t>(pass.length);
            params.stride = static_cast<uint32_t>(pass.inner);
            params.taps = static_cast<uint32_t>(pass.size);
            params.weight_offset = weight_offset;
            params.before = static_cast<uint32_t>(pass.before);
            params.mode = pass.mode;
            params.cval = static_cast<float>(pass.cval);
            batch.dispatch(kernel, params,
                           {gpu::bind(src, context), gpu::bind(dst, context), gpu::bind(weights.get(), context)},
                           grid);
            weight_offset += params.taps;
            src = dst;
        }
        return dst_buf;
    };

    auto encode_combine = [&](uint32_t op, const sm_buffer* a, const sm_buffer* b, const sm_buffer* dst, bool widen_store) {
        const char* kernel = widen_store ? "sm_ndimage_combine_f64" : "sm_ndimage_combine_f32";
        SMNdimageCombineParams params{};
        params.elements = static_cast<sm_u32>(elements);
        params.op = op;
        const uint64_t groups = (elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS;
        batch.dispatch(kernel, params,
                       {gpu::bind(a, context), gpu::bind(b, context), gpu::bind(dst, context)}, groups);
    };

    if (plan.combine_op == SM_NDIMAGE_COMBINE_SUB) {
        const sm_buffer* buf0 = encode_chain(plan.chains[0], res0.get(), false);
        const sm_buffer* buf1 = encode_chain(plan.chains[1], res1.get(), false);
        encode_combine(SM_NDIMAGE_COMBINE_OP_SUB2, buf0, buf1, out_buf.get(), direct_f64_store);
    } else if (plan.combine_op == SM_NDIMAGE_COMBINE_MORPH_LAPLACE) {
        const sm_buffer* buf0 = encode_chain(plan.chains[0], res0.get(), false);
        const sm_buffer* buf1 = encode_chain(plan.chains[1], res1.get(), false);
        const char* kernel = direct_f64_store ? "sm_ndimage_combine_morph_laplace_f64"
                                              : "sm_ndimage_combine_morph_laplace_f32";
        SMNdimageCombineParams params{};
        params.elements = static_cast<sm_u32>(elements);
        params.op = 0u;
        const uint64_t groups = (elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS;
        batch.dispatch(kernel, params,
                       {gpu::bind(buf0, context), gpu::bind(buf1, context), gpu::bind(single_in.get(), context),
                        gpu::bind(out_buf.get(), context)},
                       groups);
    } else if (k_count == 1) {
        if (plan.chains[0].empty()) {
            const uint32_t op = is_grad ? SM_NDIMAGE_COMBINE_OP_SQRT_SQ1 : SM_NDIMAGE_COMBINE_OP_COPY;
            encode_combine(op, single_in.get(), single_in.get(), out_buf.get(), direct_f64_store);
        } else if (!is_grad) {
            encode_chain(plan.chains[0], out_buf.get(), direct_f64_store);
        } else {
            const sm_buffer* buf0 = encode_chain(plan.chains[0], res0.get(), false);
            encode_combine(SM_NDIMAGE_COMBINE_OP_SQRT_SQ1, buf0, buf0, out_buf.get(), direct_f64_store);
        }
    } else if (k_count == 2) {
        const sm_buffer* buf0 = encode_chain(plan.chains[0], res0.get(), false);
        const sm_buffer* buf1 = encode_chain(plan.chains[1], res1.get(), false);
        const uint32_t op = is_grad ? SM_NDIMAGE_COMBINE_OP_SQRT_SUM_SQ2 : SM_NDIMAGE_COMBINE_OP_SUM2;
        encode_combine(op, buf0, buf1, out_buf.get(), direct_f64_store);
    } else {
        const sm_buffer* buf0 = encode_chain(plan.chains[0], res0.get(), false);
        const sm_buffer* buf1 = encode_chain(plan.chains[1], res1.get(), false);
        encode_combine(is_grad ? SM_NDIMAGE_COMBINE_OP_SUM_SQ2 : SM_NDIMAGE_COMBINE_OP_SUM2,
                       buf0, buf1, acc.get(), false);
        for (size_t k = 2; k < k_count; ++k) {
            const sm_buffer* bufk = encode_chain(plan.chains[k], res1.get(), false);
            if (k + 1 < k_count) {
                encode_combine(is_grad ? SM_NDIMAGE_COMBINE_OP_ADD_SQ : SM_NDIMAGE_COMBINE_OP_SUM2,
                               acc.get(), bufk, acc.get(), false);
            } else {
                encode_combine(is_grad ? SM_NDIMAGE_COMBINE_OP_SQRT_ADD_SQ : SM_NDIMAGE_COMBINE_OP_SUM2,
                               acc.get(), bufk, out_buf.get(), direct_f64_store);
            }
        }
    }

    if (needs_post_cast)
        typed_out = gpu::encode_store(context, batch, out_buf.get(), plan.out_dtype, elements, /*dense_safe=*/false);
    bool bad_input = false;
    overflow_reason = single_in.run(batch, [&](const array::ConvertReport& values) -> std::string {
        const char* error = values.filter_input_range_error();
        bad_input = error != nullptr;
        if (!error && finite_only && values.has_nonfinite) return nonfinite_reason;
        return error ? error : check_composite_gain_range(plan, values, input_is_double, allow_cpu_fallback);
    });
    if (!overflow_reason.empty()) {
        if (!allow_cpu_fallback) {
            throw Error(SM_ENOTSUP, bad_input
                                        ? overflow_reason
                                        : "values exceed single-precision range; forced GPU cannot fall back to CPU");
        }
        return BufferPtr{};
    }
    operation.complete();
    return needs_post_cast ? std::move(typed_out) : std::move(out_buf);
}
} // namespace sm::detail::ndimage
