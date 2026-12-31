// Metal GPU engines for dense N-D min/max morphology and rank/median/percentile filters.
// Single precision on GPU, one command buffer per call, direct float64 widening on store.
#include "morphology.hpp"
#include "morphology_kernels.h"
#include "core/device_io.hpp"
#include "tile_network_gpu.hpp"
#include "runtime/metal_compute.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace sm::detail::ndimage {
namespace {

constexpr double float32_overflow_threshold = 0x1.ffffffp127;

bool overflows_float32(double value) noexcept {
    return std::isfinite(value) && std::fabs(value) >= float32_overflow_threshold;
}

// Compute effective cval cast to input dtype (matching NI_MinOrMaxFilter & NI_RankFilter),
// returning false if the effective cval cannot be represented cleanly in float32.
bool effective_cval_f32(uint32_t in_dtype, double cval, float& out_f32, double& out_abs, std::string& reason) {
    double eff = cval;
    switch (in_dtype) {
    case SM_FLOAT64:
        if (overflows_float32(cval)) {
            reason = "constant cval exceeds single-precision range; re-routed to CPU";
            return false;
        }
        eff = cval;
        break;
    case SM_FLOAT32:
        eff = static_cast<double>(static_cast<float>(cval));
        break;
    case SM_BOOL:
        eff = array::cast_double_ndimage<uint8_t>(cval, /*dense_safe=*/false) != 0 ? 1.0 : 0.0;
        break;
    case SM_UINT8: eff = static_cast<double>(array::cast_double_ndimage<uint8_t>(cval, false)); break;
    case SM_UINT16: eff = static_cast<double>(array::cast_double_ndimage<uint16_t>(cval, false)); break;
    case SM_UINT32: eff = static_cast<double>(array::cast_double_ndimage<uint32_t>(cval, false)); break;
    case SM_UINT64: eff = static_cast<double>(array::cast_double_ndimage<uint64_t>(cval, false)); break;
    case SM_INT8: eff = static_cast<double>(array::cast_double_ndimage<int8_t>(cval, false)); break;
    case SM_INT16: eff = static_cast<double>(array::cast_double_ndimage<int16_t>(cval, false)); break;
    case SM_INT32: eff = static_cast<double>(array::cast_double_ndimage<int32_t>(cval, false)); break;
    case SM_INT64: eff = static_cast<double>(array::cast_double_ndimage<int64_t>(cval, false)); break;
    default: break;
    }
    if (array::is_integer(in_dtype) && std::fabs(eff) >= 16777216.0) {
        reason = "integer constant cval exceeds exact float32 range (|x| >= 2^24); re-routed to CPU";
        return false;
    }
    out_f32 = static_cast<float>(eff);
    out_abs = std::isfinite(eff) ? std::fabs(eff) : 0.0;
    return true;
}

// Checks whether non-flat integer addition `x + s` stays strictly within `in_dtype` range (no wrap).
bool integer_nonflat_safe(uint32_t in_dtype, double max_in_abs, double max_struct_abs, bool non_integral) noexcept {
    if (non_integral) return false;
    if (in_dtype == SM_BOOL) return false;
    double lo = 0.0, hi = 0.0;
    switch (in_dtype) {
    case SM_UINT8: lo = 0.0; hi = 255.0; break;
    case SM_UINT16: lo = 0.0; hi = 65535.0; break;
    case SM_UINT32: lo = 0.0; hi = 16777215.0; break;
    case SM_UINT64: lo = 0.0; hi = 16777215.0; break;
    case SM_INT8: lo = -128.0; hi = 127.0; break;
    case SM_INT16: lo = -32768.0; hi = 32767.0; break;
    case SM_INT32: lo = -16777215.0; hi = 16777215.0; break;
    case SM_INT64: lo = -16777215.0; hi = 16777215.0; break;
    default: return true;
    }
    // Conservative check: unsigned with negative offset (e.g. erosion) could underflow below 0.
    if (array::is_unsigned_int(in_dtype)) {
        return max_struct_abs == 0.0;
    }
    return (max_in_abs + max_struct_abs) <= std::min(-lo, hi);
}

BufferPtr upload_taps(sm_context* context, const MorphTapTable& table) {
    const uint64_t bytes = table.taps.size() * sizeof(SMNdimageMorphTap);
    BufferPtr buf = array::allocate(context, bytes);
    auto* dst = reinterpret_cast<SMNdimageMorphTap*>(mutable_data(buf.get()));
    for (size_t i = 0; i < table.taps.size(); ++i) {
        SMNdimageMorphTap t{};
        for (uint32_t d = 0; d < SM_MAX_NDIM; ++d) t.coord[d] = static_cast<sm_i32>(table.taps[i].coord[d]);
        t.linear_offset = static_cast<sm_i32>(table.taps[i].linear_offset);
        t.struct_offset = table.taps[i].struct_offset_f32;
        dst[i] = t;
    }
    return buf;
}

gpu::Grid grid_for_nd(const array::Shape& shape) {
    gpu::Grid grid;
    if (shape.ndim == 2) {
        grid.threads[0] = 16;
        grid.threads[1] = 16;
        grid.threads[2] = 1;
        grid.groups[0] = (shape.dims[1] + 15) / 16;
        grid.groups[1] = (shape.dims[0] + 15) / 16;
        grid.groups[2] = 1;
    } else {
        grid = gpu::Grid::linear((shape.elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS);
    }
    return grid;
}

} // namespace

namespace {
// Warm strict auto vs CPU on M1 Ultra, 512² through 4096². Compact 2-D
// windows benefit from the NEON row kernels long after the general Metal
// minimum. Check before starting a GPU operation or compiling a network.
constexpr uint64_t megapixel = uint64_t{1} << 20;
constexpr uint64_t network_min_elements = megapixel / 4;

uint64_t strict_min_elements(const DenseMinMaxPlan& plan) noexcept {
    const size_t taps = plan.taps.taps.size();
    if (plan.shape.ndim != 2 || plan.shape.dims[1] < 64 ||
        plan.fshape[0] > 9 || plan.fshape[1] > 9 || taps > 49)
        return network_min_elements;
    // Flat min/max is cheaper than rank selection. Larger footprints use
    // the CPU engine that reuses partial extrema across neighboring rows.
    if (plan.in_dtype == SM_FLOAT64) return (taps <= 29 ? 12 : 20) * megapixel;
    if (taps <= 13) return 12 * megapixel;
    // For larger float32 disks the crossover is just below UHD (3840×2160).
    return taps <= 29 ? 5 * megapixel : 15 * megapixel / 2;
}

uint64_t strict_min_elements(const RankPlan& plan) noexcept {
    if (plan.shape.ndim != 2 || plan.shape.dims[1] < 64 ||
        !plan.all_true_footprint || plan.fshape[0] != plan.fshape[1])
        return network_min_elements;
    const bool f64 = plan.in_dtype == SM_FLOAT64;
    switch (plan.fshape[0]) {
    case 3: return (gpu_median_side(plan) ? 12 : 5) * megapixel;
    case 5:
        // The quartile merges in rank_network.hpp prune both column pairs.
        if (plan.rank == 6 || plan.rank == 18) return 3 * megapixel;
        return (f64 && !gpu_median_side(plan) ? 2 : 3) * megapixel;
    case 7:
        // The float64 median breaks even around 1152² on M1 Ultra. Nearby
        // ranks lack its partial merges and still benefit from Metal earlier.
        if (!f64) return 3 * megapixel / 2;
        return gpu_median_side(plan) ? 5 * megapixel / 4 : megapixel;
    default: return network_min_elements;
    }
}

bool network_ready(const auto& plan, uint32_t rank, std::chrono::microseconds patience) {
    float cval = 0.0f;
    double magnitude = 0.0;
    std::string reason;
    if (plan.mode == SM_NDIMAGE_CONSTANT && !effective_cval_f32(plan.in_dtype, plan.cval, cval, magnitude, reason)) return false;
    return gpu_network_ready(NetworkFilter{plan.shape, plan.taps, plan.in_dtype, plan.out_dtype, rank, plan.mode, cval}, patience);
}
} // namespace

static constexpr const char* nonfinite_reason = "NaNs or infinities in the array; re-routed to CPU";

bool gpu_network_ready(const DenseMinMaxPlan& plan, std::chrono::microseconds patience) {
    return network_ready(plan, plan.is_max ? static_cast<uint32_t>(plan.taps.taps.size()) - 1u : 0u, patience);
}
bool gpu_network_ready(const RankPlan& plan, std::chrono::microseconds patience) {
    return network_ready(plan, plan.rank, patience);
}

BufferPtr run_gpu_dense_minmax_strict(sm_context* context, const DenseMinMaxPlan& plan, const sm_array& input) {
    if (plan.in_dtype != plan.out_dtype || (plan.in_dtype != SM_FLOAT64 && plan.in_dtype != SM_FLOAT32)) return {};
    if (plan.taps.has_structure || plan.shape.ndim < 2 || plan.shape.ndim > 3) return {};
    if (plan.shape.elements < strict_min_elements(plan) || storage_kind(context) != SM_BUFFER_METAL) return {};
    const size_t k = plan.taps.taps.size();
    const size_t min_taps = plan.in_dtype == SM_FLOAT64 ? 17u : 13u;
    if (k < min_taps) return {};
    if (plan.mode == SM_NDIMAGE_CONSTANT && std::isnan(plan.cval)) return {};
    GpuOperationScope operation(context, true);
    const uint32_t rank = plan.is_max ? static_cast<uint32_t>(k) - 1u : 0u;
    const NetworkFilter filter{plan.shape, plan.taps, plan.in_dtype, plan.out_dtype, rank, plan.mode,
                               static_cast<float>(plan.cval), /*loose=*/false, /*specials=*/false,
                               /*exact_strict=*/true, /*cval_f64=*/plan.cval};
    if (BufferPtr output = run_gpu_network(context, filter, input)) {
        operation.complete();
        return output;
    }
    return {};
}

BufferPtr run_gpu_rank_strict(sm_context* context, const RankPlan& plan, const sm_array& input) {
    if (plan.in_dtype != plan.out_dtype || (plan.in_dtype != SM_FLOAT64 && plan.in_dtype != SM_FLOAT32)) return {};
    if (plan.taps.has_structure || plan.shape.ndim < 2 || plan.shape.ndim > 3) return {};
    if (plan.shape.elements < strict_min_elements(plan) || storage_kind(context) != SM_BUFFER_METAL) return {};
    const size_t k = plan.taps.taps.size();
    const size_t min_taps = plan.in_dtype == SM_FLOAT64 ? 9u : 13u;
    if (k < min_taps) return {};
    if (plan.mode == SM_NDIMAGE_CONSTANT && std::isnan(plan.cval)) return {};
    GpuOperationScope operation(context, true);
    const NetworkFilter filter{plan.shape, plan.taps, plan.in_dtype, plan.out_dtype, plan.rank, plan.mode,
                               static_cast<float>(plan.cval), /*loose=*/false, /*specials=*/false,
                               /*exact_strict=*/true, /*cval_f64=*/plan.cval};
    if (BufferPtr output = run_gpu_network(context, filter, input)) {
        operation.complete();
        return output;
    }
    return {};
}

BufferPtr run_gpu_dense_minmax(sm_context* context, const DenseMinMaxPlan& plan, const sm_array& input,
                               const GpuMorphOptions& options, std::string& overflow_reason) {
    const bool allow_cpu_fallback = options.allow_cpu_fallback;
    float cval_f32 = 0.0f;
    double cval_abs = 0.0;
    if (plan.mode == SM_NDIMAGE_CONSTANT) {
        if (!effective_cval_f32(plan.in_dtype, plan.cval, cval_f32, cval_abs, overflow_reason)) {
            if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
            return BufferPtr{};
        }
    }
    if (plan.taps.has_structure && plan.taps.structure_overflow_f32) {
        overflow_reason = "morphology structure offsets exceed single-precision range; re-routed to CPU";
        if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
        return BufferPtr{};
    }

    GpuOperationScope operation(context, true);
    const uint32_t rank = plan.is_max ? static_cast<uint32_t>(plan.taps.taps.size()) - 1u : 0u;
    bool refused = false;
    if (BufferPtr output = run_gpu_network(
            context, {plan.shape, plan.taps, plan.in_dtype, plan.out_dtype, rank, plan.mode, cval_f32, options.loose}, input, &refused)) {
        operation.complete();
        return output;
    }
    if (refused && options.finite_only) {
        overflow_reason = nonfinite_reason;
        return BufferPtr{};
    }

    gpu::doorbell();
    const gpu::Input single_in(context, input, plan.shape, /*raw_bool=*/true);
    const auto check_values = [&](const array::ConvertReport& report) -> std::string {
        if (const char* err = report.filter_input_range_error()) return err;
        if (options.finite_only && report.has_nonfinite) return nonfinite_reason;
        if (!plan.taps.has_structure) return {};
        const double peak = std::max(report.max_finite, cval_abs);
        if (array::is_int_or_bool(plan.in_dtype)) {
            if (!integer_nonflat_safe(plan.in_dtype, peak, plan.taps.structure_max_abs,
                                      plan.taps.structure_non_integral))
                return "non-flat integer morphology structure may wrap or truncate; re-routed to CPU";
        } else if (peak + plan.taps.structure_max_abs >= float32_overflow_threshold) {
            return "non-flat morphology sum exceeds single-precision range; re-routed to CPU";
        }
        return {};
    };

    const uint64_t elements = plan.shape.elements;
    const bool direct_f64 = plan.out_dtype == SM_FLOAT64;
    const bool needs_post_cast = array::is_int_or_bool(plan.out_dtype);

    BufferPtr tap_buf = upload_taps(context, plan.taps);
    const uint64_t gpu_out_bytes = direct_f64 ? elements * sizeof(double) : elements * sizeof(float);
    BufferPtr out_buf = array::allocate(context, gpu_out_bytes);

    SMNdimageDenseMinMaxParams params{};
    params.ndim = plan.shape.ndim;
    params.num_taps = static_cast<sm_u32>(plan.taps.taps.size());
    params.elements = static_cast<sm_u32>(elements);
    params.mode = plan.mode;
    params.all_interior = plan.taps.all_interior ? 1u : 0u;
    params.cval = cval_f32;

    uint64_t stride = 1;
    for (int32_t d = static_cast<int32_t>(plan.shape.ndim) - 1; d >= 0; --d) {
        params.in_shape[d] = static_cast<sm_u32>(plan.shape.dims[d]);
        params.in_stride[d] = static_cast<sm_u32>(stride);
        params.interior_lo[d] = static_cast<sm_i32>(plan.taps.interior_lo[d]);
        params.interior_hi[d] = static_cast<sm_i32>(plan.taps.interior_hi[d]);
        stride *= plan.shape.dims[d];
    }

    static constexpr const char* kKernels[2][2][2] = {
        {{"sm_ndimage_dense_minmax_min_flat_f32", "sm_ndimage_dense_minmax_min_nonflat_f32"},
         {"sm_ndimage_dense_minmax_max_flat_f32", "sm_ndimage_dense_minmax_max_nonflat_f32"}},
        {{"sm_ndimage_dense_minmax_min_flat_f64", "sm_ndimage_dense_minmax_min_nonflat_f64"},
         {"sm_ndimage_dense_minmax_max_flat_f64", "sm_ndimage_dense_minmax_max_nonflat_f64"}},
    };
    const char* kernel = kKernels[direct_f64 ? 1 : 0][plan.is_max ? 1 : 0][plan.taps.has_structure ? 1 : 0];

    BufferPtr typed_out;
    gpu::Batch batch(context);
    single_in.encode(batch);
    batch.dispatch(kernel, params,
                   {gpu::bind(single_in.get(), context), gpu::bind(out_buf.get(), context),
                    gpu::bind(tap_buf.get(), context)},
                   grid_for_nd(plan.shape));
    if (needs_post_cast)
        typed_out = gpu::encode_store(context, batch, out_buf.get(), plan.out_dtype, elements, /*dense_safe=*/true);
    overflow_reason = single_in.run(batch, check_values);
    if (!overflow_reason.empty()) {
        if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
        return BufferPtr{};
    }
    operation.complete();
    return needs_post_cast ? std::move(typed_out) : std::move(out_buf);
}

BufferPtr run_gpu_rank(sm_context* context, const RankPlan& plan, const sm_array& input,
                       const GpuMorphOptions& options, std::string& overflow_reason) {
    const bool allow_cpu_fallback = options.allow_cpu_fallback;
    float cval_f32 = 0.0f;
    double cval_abs = 0.0;
    if (plan.mode == SM_NDIMAGE_CONSTANT) {
        if (!effective_cval_f32(plan.in_dtype, plan.cval, cval_f32, cval_abs, overflow_reason)) {
            if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
            return BufferPtr{};
        }
    }

    GpuOperationScope operation(context, true);
    if (options.network_only || !prefers_median_kernel(plan)) {
        const NetworkFilter filter{plan.shape, plan.taps, plan.in_dtype, plan.out_dtype, plan.rank, plan.mode, cval_f32,
                                   options.loose, /*specials=*/options.finite_only};
        if (BufferPtr output = run_gpu_network(context, filter, input)) {
            operation.complete();
            return output;
        }
        if (options.network_only) return BufferPtr{};
    }

    gpu::doorbell();
    const gpu::Input single_in(context, input, plan.shape, /*raw_bool=*/true);
    const auto check_values = [&](const array::ConvertReport& report) -> std::string {
        const char* err = report.filter_input_range_error();
        return err ? err : options.finite_only && report.has_nonfinite ? nonfinite_reason : "";
    };

    const uint64_t elements = plan.shape.elements;
    const bool direct_f64 = plan.out_dtype == SM_FLOAT64;
    const bool needs_post_cast = array::is_int_or_bool(plan.out_dtype);

    const uint64_t gpu_out_bytes = direct_f64 ? elements * sizeof(double) : elements * sizeof(float);
    BufferPtr out_buf = array::allocate(context, gpu_out_bytes);

    // Check dedicated tiled register-only 2-D median fast paths (3x3, 5x5, 7x7).
    const char* fast_median_kernel = nullptr;
    switch (gpu_median_side(plan)) {
    case 3: fast_median_kernel = direct_f64 ? "sm_ndimage_median_3x3_f64" : "sm_ndimage_median_3x3_f32"; break;
    case 5: fast_median_kernel = direct_f64 ? "sm_ndimage_median_5x5_f64" : "sm_ndimage_median_5x5_f32"; break;
    case 7: fast_median_kernel = direct_f64 ? "sm_ndimage_median_7x7_f64" : "sm_ndimage_median_7x7_f32"; break;
    default: break;
    }

    BufferPtr tap_buf, typed_out;
    gpu::Batch batch(context);
    single_in.encode(batch);
    if (fast_median_kernel) {
        SMNdimageMedian2DParams params{};
        params.height = static_cast<sm_u32>(plan.shape.dims[0]);
        params.width = static_cast<sm_u32>(plan.shape.dims[1]);
        params.start_y = static_cast<sm_i32>(plan.start[0]);
        params.start_x = static_cast<sm_i32>(plan.start[1]);
        params.mode = plan.mode;
        params.cval = cval_f32;
        batch.dispatch(fast_median_kernel, params,
                       {gpu::bind(single_in.get(), context), gpu::bind(out_buf.get(), context)},
                       grid_for_nd(plan.shape));
    } else {
        tap_buf = upload_taps(context, plan.taps);
        SMNdimageRankParams params{};
        params.ndim = plan.shape.ndim;
        params.num_taps = static_cast<sm_u32>(plan.taps.taps.size());
        params.elements = static_cast<sm_u32>(elements);
        params.rank = plan.rank;
        params.mode = plan.mode;
        params.all_interior = plan.taps.all_interior ? 1u : 0u;
        params.cval = cval_f32;

        uint64_t stride = 1;
        for (int32_t d = static_cast<int32_t>(plan.shape.ndim) - 1; d >= 0; --d) {
            params.in_shape[d] = static_cast<sm_u32>(plan.shape.dims[d]);
            params.in_stride[d] = static_cast<sm_u32>(stride);
            params.interior_lo[d] = static_cast<sm_i32>(plan.taps.interior_lo[d]);
            params.interior_hi[d] = static_cast<sm_i32>(plan.taps.interior_hi[d]);
            stride *= plan.shape.dims[d];
        }

        const uint32_t s = std::min<uint32_t>(plan.rank, static_cast<uint32_t>(plan.taps.taps.size()) - 1u - plan.rank) + 2u;
        const char* kernel = (s <= SM_NDIMAGE_RANK_SMALL_MAX_S)
                                 ? (direct_f64 ? "sm_ndimage_rank_small_f64" : "sm_ndimage_rank_small_f32")
                                 : (direct_f64 ? "sm_ndimage_rank_medium_f64" : "sm_ndimage_rank_medium_f32");
        batch.dispatch(kernel, params,
                       {gpu::bind(single_in.get(), context), gpu::bind(out_buf.get(), context),
                        gpu::bind(tap_buf.get(), context)},
                       grid_for_nd(plan.shape));
    }
    if (needs_post_cast)
        typed_out = gpu::encode_store(context, batch, out_buf.get(), plan.out_dtype, elements, /*dense_safe=*/true);
    overflow_reason = single_in.run(batch, check_values);
    if (!overflow_reason.empty()) {
        if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, overflow_reason);
        return BufferPtr{};
    }
    operation.complete();
    return needs_post_cast ? std::move(typed_out) : std::move(out_buf);
}

} // namespace sm::detail::ndimage
