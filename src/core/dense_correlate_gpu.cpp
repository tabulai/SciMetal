// GPU engine of the shared dense N-D correlation primitive.
#include "dense_correlate.hpp"
#include "dense_correlate_kernels.h"
#include "dense_tile.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sm::detail::dense_correlate {
namespace {

constexpr double float32_overflow_threshold = 0x1.ffffffp127;
// Cap tap-elements so one command buffer does not hold the GPU too long.
constexpr uint64_t gpu_max_tap_elements = uint64_t{1} << 38;

bool overflows_float32(double value) noexcept {
    return std::isfinite(value) && std::fabs(value) >= float32_overflow_threshold;
}

std::string check_parameters_range(const StencilSpec& spec, const TapTable& taps) {
    bool has_constant_boundary = false;
    for (uint32_t d = 0; d < spec.out_shape.ndim; ++d) {
        if (spec.mode[d] == Constant) {
            has_constant_boundary = true;
            break;
        }
    }
    if (has_constant_boundary &&
        (overflows_float32(spec.cval_real) ||
         (array::is_complex(spec.in_dtype) && overflows_float32(spec.cval_imag)))) {
        return "constant cval exceeds single-precision range; re-routed to CPU";
    }
    if (taps.weights_overflow_f32) {
        return "filter weights exceed single-precision range; re-routed to CPU";
    }
    return {};
}

std::string check_gain_range(const StencilSpec& spec, const TapTable& taps, const array::ConvertReport& report) {
    constexpr double u = 0x1p-24;
    double m = std::fabs(static_cast<double>(static_cast<float>(report.max_finite)));
    double e = u * m;
    bool has_constant_boundary = false;
    for (uint32_t d = 0; d < spec.out_shape.ndim; ++d) {
        if (spec.mode[d] == Constant) {
            has_constant_boundary = true;
            break;
        }
    }
    if (has_constant_boundary) {
        if (std::isfinite(spec.cval_real)) {
            const double cr = std::fabs(static_cast<double>(static_cast<float>(spec.cval_real)));
            if (cr > m) m = cr;
            e = std::max(e, u * cr);
        }
        if (array::is_complex(spec.in_dtype) && std::isfinite(spec.cval_imag)) {
            const double ci = std::fabs(static_cast<double>(static_cast<float>(spec.cval_imag)));
            if (ci > m) m = ci;
            e = std::max(e, u * ci);
        }
    }

    double gain = 0.0;
    for (const Tap& t : taps.taps) {
        const double awr = std::fabs(static_cast<double>(t.weight_re_f32));
        if (std::isfinite(awr)) gain += awr;
        if (taps.is_complex_weights) {
            const double awi = std::fabs(static_cast<double>(t.weight_im_f32));
            if (std::isfinite(awi)) gain += awi;
        }
    }
    e = gain * e + static_cast<double>(taps.taps.size() + 3) * u * gain * m;
    m *= gain;
    if (!std::isfinite(m + e) || m + e >= float32_overflow_threshold) {
        return array::is_double(spec.in_dtype)
                   ? "float64 dense filter gain overflowed float32; re-routed to CPU"
                   : "mixed-precision dense filter gain overflowed float32; re-routed to CPU";
    }
    return {};
}

// The report of an 8- or 16-bit integer input, from its type alone.
array::ConvertReport small_integer_report(uint32_t dtype) {
    array::ConvertReport report;
    report.max_finite = dtype == SM_INT8 ? 128.0 : dtype == SM_INT16 ? 32768.0 : dtype == SM_UINT16 ? 65535.0 : 255.0;
    report.max_magnitude = report.max_finite;
    return report;
}

using Ready = std::function<void(const sm_buffer*, uint64_t)>;

// array::load_single_banded for inputs the kernels read in their own type.
BufferPtr copy_banded(sm_context* ctx, const sm_array& input, const array::Shape& shape, uint64_t rows,
                      uint32_t bands, const Ready& ready) {
    const uint64_t bytes = shape.elements * array::dtype_size(input.dtype), row = bytes / rows;
    BufferPtr buffer = array::allocate(ctx, bytes);
    uint8_t* const target = mutable_data(buffer.get()); // before the first commit: afterwards it would wait for the GPU
    const auto* source = static_cast<const uint8_t*>(input.data);
    constexpr uint64_t chunk_bytes = uint64_t{1} << 18;
    const uint64_t chunk = std::max<uint64_t>(1, chunk_bytes / std::max<uint64_t>(1, row)); // rows
    const uint64_t chunks = (rows + chunk - 1) / chunk;
    std::vector<uint8_t> done(chunks, 0);
    std::mutex mutex;
    uint64_t complete = 0, announced = 0; // leading chunks copied; rows passed to ready
    std::atomic<uint64_t> next{0};
    parallel::run_lanes(parallel::choose_lanes(bytes, 4 * chunk_bytes), [&](unsigned) {
        for (;;) {
            const uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= chunks) return;
            const uint64_t begin = index * chunk, end = std::min(rows, begin + chunk);
            std::memcpy(target + begin * row, source + begin * row, (end - begin) * row);
            std::lock_guard lock(mutex);
            done[index] = 1;
            while (complete < chunks && done[complete]) ++complete;
            const uint64_t loaded = std::min(rows, complete * chunk);
            // The next band boundary is at least rows / bands beyond the last one.
            if (loaded == rows ? announced < rows : loaded >= announced + (rows + bands - 1) / bands) {
                announced = loaded;
                ready(buffer.get(), loaded);
            }
        }
    });
    return buffer;
}

const char* kernel_for(const StencilSpec& spec) {
    const bool in_c = array::is_complex(spec.in_dtype);
    const bool out_d = array::is_double(spec.out_dtype);
    if (!in_c) {
        return out_d ? "sm_dense_correlate_f32_f64" : "sm_dense_correlate_f32_f32";
    }
    return out_d ? "sm_dense_correlate_c64_c128" : "sm_dense_correlate_c64_c64";
}

} // namespace

bool gpu_supports(const StencilSpec& spec, const TapTable& taps) noexcept {
    if (spec.in_shape.ndim < 1 || spec.in_shape.ndim > SM_MAX_NDIM || spec.out_shape.ndim != spec.in_shape.ndim)
        return false;
    if (taps.is_complex_weights && !array::is_complex(spec.in_dtype)) return false;
    if (array::is_complex(spec.in_dtype) != array::is_complex(spec.out_dtype)) return false;
    if ((spec.in_shape.elements == 0 && spec.out_shape.elements > 0) || spec.in_shape.elements > INT32_MAX ||
        spec.out_shape.elements > INT32_MAX)
        return false;
    if (taps.taps.size() > SM_DENSE_GPU_MAX_TAPS) return false;
    for (uint32_t d = 0; d < spec.in_shape.ndim; ++d) {
        if (spec.in_shape.dims[d] > SM_DENSE_GPU_MAX_EXTENT || spec.out_shape.dims[d] > SM_DENSE_GPU_MAX_EXTENT)
            return false;
    }
    for (const Tap& tap : taps.taps) {
        if (tap.linear_offset < INT32_MIN || tap.linear_offset > INT32_MAX) return false;
        for (uint32_t d = 0; d < spec.in_shape.ndim; ++d) {
            if (tap.coord[d] < -static_cast<int64_t>(SM_DENSE_GPU_MAX_EXTENT) ||
                tap.coord[d] > static_cast<int64_t>(SM_DENSE_GPU_MAX_EXTENT))
                return false;
        }
    }
    uint64_t tap_elements = 0;
    if (sm_checked_mul(spec.out_shape.elements, static_cast<uint64_t>(taps.taps.size()), &tap_elements) != SM_OK)
        return false;
    return tap_elements <= gpu_max_tap_elements;
}

BufferPtr encode_gpu(sm_context* ctx, gpu::Batch& batch, const StencilSpec& spec,
                     const TapTable& taps, const sm_buffer* single_input, const sm_buffer* output_buf) {
    if (spec.out_shape.elements == 0) return BufferPtr{};
    if (taps.taps.empty()) {
        batch.fill(output_buf, 0, spec.out_shape.elements * array::dtype_size(spec.out_dtype), 0);
        return BufferPtr{};
    }

    BufferPtr tap_buf = array::allocate(ctx, taps.taps.size() * sizeof(SMDenseTap));
    {
        SMDenseTap* dst = reinterpret_cast<SMDenseTap*>(mutable_data(tap_buf.get()));
        for (size_t i = 0; i < taps.taps.size(); ++i) {
            const Tap& t = taps.taps[i];
            SMDenseTap& dt = dst[i];
            dt = SMDenseTap{};
            for (uint32_t d = 0; d < spec.in_shape.ndim; ++d) dt.coord[d] = static_cast<sm_i32>(t.coord[d]);
            dt.linear_offset = static_cast<sm_i32>(t.linear_offset);
            dt.weight_re = t.weight_re_f32;
            dt.weight_im = t.weight_im_f32;
        }
    }

    const uint32_t ndim = spec.out_shape.ndim;
    SMDenseCorrelateParams params{};
    params.ndim = ndim;
    params.num_taps = static_cast<sm_u32>(taps.taps.size());
    params.out_elements = static_cast<sm_u32>(spec.out_shape.elements);
    params.all_interior = taps.all_interior ? 1u : 0u;
    params.cval_re = static_cast<float>(spec.cval_real);
    params.cval_im = static_cast<float>(spec.cval_imag);

    uint32_t out_s = 1, in_s = 1;
    for (int32_t d = static_cast<int32_t>(ndim) - 1; d >= 0; --d) {
        params.out_shape[d] = static_cast<sm_u32>(spec.out_shape.dims[d]);
        params.in_shape[d] = static_cast<sm_u32>(spec.in_shape.dims[d]);
        params.out_stride[d] = out_s;
        params.in_stride[d] = in_s;
        params.mode[d] = spec.mode[d];
        params.interior_lo[d] = static_cast<sm_i32>(taps.interior_lo[d]);
        params.interior_hi[d] = static_cast<sm_i32>(taps.interior_hi[d]);
        out_s *= static_cast<uint32_t>(spec.out_shape.dims[d]);
        in_s *= static_cast<uint32_t>(spec.in_shape.dims[d]);
    }

    if (!array::is_complex(spec.in_dtype) && ndim == 2) {
        const char* kernel = array::is_double(spec.out_dtype) ? "sm_dense_correlate2d_f32_f64"
                                                              : "sm_dense_correlate2d_f32_f32";
        const uint32_t w = static_cast<uint32_t>(spec.out_shape.dims[1]);
        const uint32_t h = static_cast<uint32_t>(spec.out_shape.dims[0]);
        gpu::Grid grid;
        grid.threads[0] = std::min<uint32_t>(32, std::max<uint32_t>(1, w));
        grid.threads[1] = std::min<uint32_t>(8, std::max<uint32_t>(1, h));
        grid.threads[2] = 1;
        grid.groups[0] = (w + grid.threads[0] - 1) / grid.threads[0];
        grid.groups[1] = (h + grid.threads[1] - 1) / grid.threads[1];
        grid.groups[2] = 1;
        batch.dispatch(kernel, params,
                       {gpu::bind(single_input, ctx), gpu::bind(output_buf, ctx), gpu::bind(tap_buf.get(), ctx)},
                       grid);
        return tap_buf;
    }

    const char* kernel = kernel_for(spec);
    const uint64_t threadgroups = (spec.out_shape.elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS;
    batch.dispatch(kernel, params,
                   {gpu::bind(single_input, ctx), gpu::bind(output_buf, ctx), gpu::bind(tap_buf.get(), ctx)},
                   threadgroups);
    return tap_buf;
}

namespace {
// Correlates with the tiled kernels, starting on the leading rows of the
// output while the rest of the input is still being converted. `raw` inputs
// are read in their own type. Returns null, or throws, as run_gpu does.
BufferPtr run_tiled(sm_context* ctx, const StencilSpec& spec, const TapTable& taps, const TilePlan& plan,
                    const sm_array& input, bool raw, bool need_report, uint64_t out_bytes, bool allow_cpu_fallback,
                    std::string& overflow_reason) {
    BufferPtr output = array::allocate(ctx, out_bytes);
    BufferPtr source;
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after the buffers they bind
    const auto begin_batch = [&]() -> gpu::Batch& {
        batches.push_back(std::make_unique<gpu::Batch>(ctx));
        return *batches.back();
    };

    // Axis 0 in input rows `in_rows` and output rows `rows`. Output rows whose
    // window wraps around the top read the far end of the input: `head` of
    // them are computed last.
    const uint64_t rows = plan.rows(), step = plan.row_step(), in_rows = spec.in_shape.dims[0];
    const uint64_t above = static_cast<uint64_t>(std::max<int64_t>(0, -plan.first_row_read()));
    const uint64_t below = static_cast<uint64_t>(std::max<int64_t>(0, plan.last_row_read()));
    const uint64_t reach = std::max(above, below);
    const uint64_t head = spec.mode[0] == Wrap ? std::min(rows, (above + step - 1) / step * step) : 0;
    static const int band_setting = [] { const char* v = std::getenv("SM_DENSE_BANDS"); return v ? std::atoi(v) : 4; }();
    const uint32_t bands = static_cast<uint32_t>(band_setting);
    const bool banded = bands > 1 && spec.in_shape.ndim >= 2 && spec.in_shape.elements >= (uint64_t{1} << 20) &&
                        in_rows >= 8 * bands && in_rows > 2 * uint64_t{bands} * reach;

    array::ConvertReport report;
    if (banded) {
        uint64_t next = head;
        const Ready ready = [&](const sm_buffer* buffer, uint64_t loaded) {
            const bool last = loaded == in_rows;
            uint64_t end = rows;
            if (!last) end = std::min<uint64_t>(rows, loaded - std::min(loaded, below)) / step * step;
            if (end <= next && !last) return;
            gpu::Batch& batch = begin_batch();
            plan.encode(batch, buffer, output.get(), next, end);
            if (last) plan.encode(batch, buffer, output.get(), 0, head);
            next = std::max(next, end);
            batch.commit();
        };
        source = raw ? copy_banded(ctx, input, spec.in_shape, in_rows, bands, ready)
                     : array::load_single_banded(ctx, input, spec.in_shape, need_report ? &report : nullptr,
                                                 /*raw_bool=*/true, in_rows, bands, ready);
    } else if (raw) {
        source = copy_banded(ctx, input, spec.in_shape, in_rows, 1, [](const sm_buffer*, uint64_t) {});
    } else {
        source = array::load_single(ctx, input, spec.in_shape, need_report ? &report : nullptr, /*raw_bool=*/true);
    }
    trace_mark("loaded");

    // The values decide last whether single precision can carry this call. By
    // then the GPU may be at work on it: a refused result is dropped.
    if (need_report && !raw) {
        const char* range_error = report.filter_input_range_error();
        overflow_reason = range_error ? range_error : check_gain_range(spec, taps, report);
        if (!overflow_reason.empty()) {
            batches.clear(); // waits
            if (!allow_cpu_fallback)
                throw Error(SM_ENOTSUP, range_error ? overflow_reason
                                                    : "values exceed single-precision range; forced GPU cannot fall "
                                                      "back to CPU");
            return BufferPtr{};
        }
    }
    if (!banded) {
        gpu::Batch& batch = begin_batch();
        plan.encode(batch, source.get(), output.get(), 0, rows);
        batch.commit();
    }
    for (auto& batch : batches) batch->wait();
    trace_mark("waited");
    return output;
}
} // namespace

BufferPtr run_gpu(sm_context* ctx, const StencilSpec& spec, const TapTable& taps,
                  const sm_array& input, bool allow_cpu_fallback, std::string& overflow_reason) {
    trace_mark("enter");
    overflow_reason = check_parameters_range(spec, taps);
    if (!overflow_reason.empty()) {
        if (!allow_cpu_fallback) {
            throw Error(SM_ENOTSUP, "values exceed single-precision range; forced GPU cannot fall back to CPU");
        }
        return BufferPtr{};
    }

    const bool output_is_double = array::is_double(spec.out_dtype);
    const bool needs_post_cast = array::is_int_or_bool(spec.out_dtype);
    const bool need_report = (spec.in_dtype != SM_FLOAT32 && spec.in_dtype != SM_COMPLEX64);
    const bool need_gain_check =
        need_report || output_is_double || needs_post_cast || spec.cpu_accum == AccumMode::Double;

    StencilSpec gpu_spec = spec;
    if (needs_post_cast) gpu_spec.out_dtype = SM_FLOAT32;

    uint64_t gpu_out_bytes = 0;
    if (sm_checked_mul(gpu_spec.out_shape.elements, array::dtype_size(gpu_spec.out_dtype), &gpu_out_bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "dense_correlate: output byte size overflows");
    uint64_t final_out_bytes = gpu_out_bytes;
    if (needs_post_cast &&
        sm_checked_mul(spec.out_shape.elements, array::dtype_size(spec.out_dtype), &final_out_bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "dense_correlate: output byte size overflows");
    const auto cast_result = [&](BufferPtr single) {
        BufferPtr typed_out = array::allocate(ctx, final_out_bytes);
        array::ndimage_cast_from_float(
            reinterpret_cast<const float*>(read(single.get(), ctx).data),
            spec.out_dtype, mutable_data(typed_out.get()), spec.out_shape.elements, /*dense_safe=*/true);
        return typed_out;
    };

    GpuOperationScope operation(ctx, true);
    gpu::doorbell();
    {
        // The tiled kernels read and write small integers directly; the largest
        // value of the type stands in for the largest one present.
        const uint32_t own_type = tile_source_type(spec.in_dtype);
        const bool raw = own_type != SM_TILE_TYPES && own_type != SM_TILE_F32 &&
                         check_gain_range(spec, taps, small_integer_report(spec.in_dtype)).empty();
        const uint32_t target = tile_target_type(spec.out_dtype);
        const TilePlan plan(ctx, spec, taps, raw ? own_type : SM_TILE_F32,
                            target == SM_TILE_TYPES ? SM_TILE_F32 : target);
        if (plan.valid()) {
            BufferPtr output = run_tiled(ctx, spec, taps, plan, input, raw, need_gain_check,
                                         target == SM_TILE_TYPES ? gpu_out_bytes : final_out_bytes,
                                         allow_cpu_fallback, overflow_reason);
            if (!output) return output;
            operation.complete();
            return target == SM_TILE_TYPES ? cast_result(std::move(output)) : std::move(output);
        }
    }

    array::ConvertReport report;
    BufferPtr single_in = array::load_single(ctx, input, spec.in_shape, need_gain_check ? &report : nullptr,
                                             /*raw_bool=*/true);
    if (const char* error = report.filter_input_range_error()) {
        if (!allow_cpu_fallback) throw Error(SM_ENOTSUP, error);
        overflow_reason = error;
        return BufferPtr{};
    }
    if (need_gain_check) {
        overflow_reason = check_gain_range(spec, taps, report);
        if (!overflow_reason.empty()) {
            single_in.reset();
            if (!allow_cpu_fallback) {
                throw Error(SM_ENOTSUP, "values exceed single-precision range; forced GPU cannot fall back to CPU");
            }
            return BufferPtr{};
        }
    }

    BufferPtr output = array::allocate(ctx, gpu_out_bytes);
    gpu::Batch batch(ctx);
    BufferPtr tap_buf = encode_gpu(ctx, batch, gpu_spec, taps, single_in.get(), output.get());
    batch.commit_and_wait();
    operation.complete();
    if (needs_post_cast) return cast_result(std::move(output));
    return output;
}

} // namespace sm::detail::dense_correlate
