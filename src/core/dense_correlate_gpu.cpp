// GPU engine of the shared dense N-D correlation primitive.
#include "dense_correlate.hpp"
#include "dense_correlate_kernels.h"
#include "dense_tile.hpp"
#include "dense_tile_kernels.h"
#include "device_io.hpp"
#include "runtime/metal_compute.hpp"
#include "kernels/sm_kernels.h"
#include "sm/detail/parallel.hpp"
#include "sm/detail/storage.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sm::detail::dense_correlate {
namespace {
bool dense_can_wait_flag() noexcept {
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
uint32_t next_dense_ticket() noexcept {
    static std::atomic<uint32_t> seq{1};
    uint32_t t = seq.fetch_add(1, std::memory_order_relaxed);
    if (!t) t = seq.fetch_add(1, std::memory_order_relaxed);
    return t;
}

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
void copy_banded(sm_context* ctx, const sm_array& input, const array::Shape& shape, BufferPtr& buffer, uint64_t rows,
                 uint32_t bands, const Ready& ready) {
    const uint64_t bytes = shape.elements * array::dtype_size(input.dtype), row = bytes / rows;
    buffer = array::allocate(ctx, bytes);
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
// are read in their own type; `cast` results are stored in spec.out_dtype by a
// last dispatch. `overflow_reason` is what check() says about the input.
// When `allow_cpu_split` is true on a 2-D host-memory array, splits output rows
// between 64 GPU cores and 16 P-cores (zero-copy float32 NEON in exact GPU raster
// FMA order) to eliminate full-image narrowing and overlap GPU latency with compute.
BufferPtr run_tiled(sm_context* ctx, const StencilSpec& spec, const TapTable& taps, const TilePlan& plan,
                    const sm_array& input, bool raw, bool cast, bool allow_cpu_split, uint64_t out_bytes,
                    bool need_report, const std::function<std::string(const array::ConvertReport&)>& check,
                    std::string& overflow_reason) {
    BufferPtr output = array::allocate(ctx, out_bytes), typed;
    BufferPtr source;
    std::unique_ptr<gpu::Input> direct; // an earlier result, or integers the GPU expands
    const uint64_t in_bytes = spec.in_shape.elements * array::dtype_size(input.dtype);
    if (raw) source = find_owned(ctx, input.data, in_bytes);
    else if (array::is_small_int(input.dtype) || find_owned(ctx, input.data, in_bytes))
        direct = std::make_unique<gpu::Input>(ctx, input, spec.in_shape, /*raw_bool=*/true);
    const bool use_flag = dense_can_wait_flag() && spec.out_shape.elements >= (uint64_t{1} << 18);
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    uint32_t ticket = 0;
    if (use_flag) {
        ticket = next_dense_ticket();
        flag_buf = allocate_scratch(ctx, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }
    bool signaled = false;
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after the buffers they bind
    const auto store = [&](gpu::Batch& batch) {
        if (cast)
            typed = gpu::encode_store(ctx, batch, output.get(), spec.out_dtype, spec.out_shape.elements, /*dense_safe=*/true);
    };
    const auto begin_batch = [&]() -> gpu::Batch& {
        batches.push_back(std::make_unique<gpu::Batch>(ctx));
        if (use_flag) batches.back()->keep_resources();
        return *batches.back();
    };
    const auto signal_done = [&](gpu::Batch& batch) {
        if (!use_flag) return;
        static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
        const SMGateParams gp{ticket, 0};
        const gpu::Binding gb = gpu::bind(flag_buf.get(), ctx);
        batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
        signaled = true;
    };
    const auto wait_batches = [&] {
        if (signaled && !batches.empty()) {
            batches.back()->wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            for (size_t i = 0; i + 1 < batches.size(); ++i) batches[i]->wait_flag(flag_ptr, ticket);
        } else {
            for (auto& batch : batches) batch->wait();
        }
    };

    // Axis 0 in input rows `in_rows` and output rows `rows`. Output rows whose
    // window wraps around the top read the far end of the input: `head` of
    // them are computed last.
    const uint64_t rows = plan.rows(), step = plan.row_step(), in_rows = spec.in_shape.dims[0];
    const uint64_t above = static_cast<uint64_t>(std::max<int64_t>(0, -plan.first_row_read()));
    const uint64_t below = static_cast<uint64_t>(std::max<int64_t>(0, plan.last_row_read()));
    const uint64_t reach = std::max(above, below);
    const uint64_t head = spec.mode[0] == Wrap ? std::min(rows, (above + step - 1) / step * step) : 0;
    constexpr uint32_t bands = 4; // the best count found for banded loads
    const bool in_place = source || direct;

    // Heterogeneous 16P + 64GPU co-execution for 2-D host-memory arrays when allowed (SM_EXECUTION_AUTO).
    if (allow_cpu_split && !in_place && !cast && spec.in_shape.ndim == 2 && spec.out_shape.ndim == 2 &&
        spec.in_shape.dims[0] == spec.out_shape.dims[0] && spec.in_shape.dims[1] == spec.out_shape.dims[1] &&
        spec.mode[0] != Wrap && rows >= 128 && spec.out_shape.dims[1] >= 16 &&
        (raw || spec.in_dtype == SM_FLOAT64 || spec.in_dtype == SM_FLOAT32) &&
        (spec.in_dtype == SM_FLOAT64 || spec.in_dtype == SM_FLOAT32 || spec.in_dtype == SM_BOOL ||
         spec.in_dtype == SM_UINT8 || spec.in_dtype == SM_INT8 || spec.in_dtype == SM_UINT16 || spec.in_dtype == SM_INT16) &&
        (spec.out_dtype == SM_FLOAT64 || spec.out_dtype == SM_FLOAT32 || spec.out_dtype == SM_UINT8 ||
         spec.out_dtype == SM_INT8 || spec.out_dtype == SM_UINT16 || spec.out_dtype == SM_INT16)) {
        const double elems_k = static_cast<double>(spec.out_shape.elements) * 1e-3;
        const double in_w = static_cast<double>(array::dtype_size(spec.in_dtype));
        const double out_w = static_cast<double>(array::dtype_size(spec.out_dtype));
        const double K = static_cast<double>(taps.taps.size());
        // Measured M1 Ultra zero-spill rates (scaled by Crowding::factor() for CPU contention):
        // - CPU zero-copy 16-acc float32 NEON: max(5.5*(in+out), 18 + 1.85*K) ps/elem
        // - GPU load (CPU->shared buf, 2-band async commit): f64=24, f32=13, u16=7, u8=4 ps/elem
        // - GPU kernel: 14 + 0.65*K + 2.2*out_w ps/elem; wakeup late ~ 340 us (overlapped with band 1 load!)
        const double crowding = parallel::Crowding::factor();
        const double cpu_work = elems_k * std::max(5.5 * (in_w + out_w), 18.0 + 1.85 * K) * crowding;
        const double load_ps = (in_w == 8 ? 24.0 : in_w == 4 ? 13.0 : in_w == 2 ? 7.0 : 4.0) * crowding;
        const double gpu_kernel = elems_k * (14.0 + 0.50 * K + 2.2 * out_w);
        constexpr double gpu_late = 340e3;
        // Band 0 (half of gpu_rows) wakes the GPU while band 1 loads, then CPU runs (1-g) while GPU finishes:
        // gpu_late + (gpu_kernel - 0.5*load) * g == cpu_work * (1 - g)
        const double load_all = elems_k * load_ps;
        double g_frac = std::clamp((cpu_work - gpu_late) / std::max(1.0, cpu_work + gpu_kernel - 0.5 * load_all), 0.0, 0.88);
        const double split_ns = std::max(gpu_late + (gpu_kernel + 0.5 * load_all) * g_frac,
                                         load_all * g_frac + cpu_work * (1.0 - g_frac));
        const double gpu_only_ns = gpu_late + 0.5 * load_all + gpu_kernel;
        if (gpu_only_ns + 40e3 < split_ns) {
            g_frac = 1.0;
        } else if (cpu_work + 40e3 <= split_ns || g_frac < 0.15) {
            g_frac = 0.0;
        }
        uint64_t gpu_rows = g_frac >= 1.0 ? rows : static_cast<uint64_t>(std::llround(g_frac * static_cast<double>(rows)));
        gpu_rows = (gpu_rows / step) * step;
        if (gpu_rows > 0 && gpu_rows < rows && (gpu_rows <= above || gpu_rows + below > in_rows)) gpu_rows = rows;

        if (gpu_rows < rows) {
            uint8_t* const out_ptr = mutable_data(output.get()); // grab before batch.commit() so CPU runs concurrently!
            if (gpu_rows == 0) {
                array::ConvertReport cpu_report;
                if (run_single_rows(spec, taps, input.data, out_ptr, 0, rows,
                                    (!raw && need_report) ? &cpu_report : nullptr)) {
                    if (!raw) overflow_reason = check(cpu_report);
                    return output;
                }
            } else {
                const uint64_t gpu_in_rows = gpu_rows + below;
                array::Shape sub_shape = spec.in_shape;
                sub_shape.dims[0] = gpu_in_rows;
                sub_shape.elements = gpu_in_rows * spec.in_shape.dims[1];
                array::ConvertReport gpu_report;
                const bool two_band = gpu_rows >= 8 * step && gpu_in_rows > 4 * reach && sub_shape.elements >= (uint64_t{1} << 20);
                uint64_t next_row = 0;
                const Ready split_ready = [&](const sm_buffer* buf, uint64_t loaded) {
                    const bool last = loaded == gpu_in_rows;
                    uint64_t end = gpu_rows;
                    if (!last) end = std::min<uint64_t>(gpu_rows, loaded - std::min(loaded, below)) / step * step;
                    if (end <= next_row) return;
                    gpu::Batch& batch = begin_batch();
                    plan.encode(batch, buf, output.get(), next_row, end);
                    if (last) signal_done(batch);
                    next_row = std::max(next_row, end);
                    batch.commit();
                };
                if (two_band) {
                    if (raw) copy_banded(ctx, input, sub_shape, source, gpu_in_rows, 2, split_ready);
                    else array::load_single_banded(ctx, input, sub_shape, source, need_report ? &gpu_report : nullptr,
                                                   /*raw_bool=*/true, gpu_in_rows, 2, split_ready);
                    if (!raw && need_report && gpu_report.overflowed) {
                        overflow_reason = check(gpu_report);
                        if (!overflow_reason.empty()) return output;
                    }
                } else {
                    if (raw) {
                        copy_banded(ctx, input, sub_shape, source, gpu_in_rows, 1, [](const sm_buffer*, uint64_t) {});
                    } else {
                        source = array::load_single(ctx, input, sub_shape, need_report ? &gpu_report : nullptr, /*raw_bool=*/true);
                        if (need_report && gpu_report.overflowed) {
                            overflow_reason = check(gpu_report);
                            if (!overflow_reason.empty()) return output;
                        }
                    }
                    gpu::Batch& batch = begin_batch();
                    plan.encode(batch, source.get(), output.get(), 0, gpu_rows);
                    signal_done(batch);
                    batch.commit();
                }
                // GPU is already running [0, gpu_rows); 16 P-cores now concurrently run [gpu_rows, rows)!
                array::ConvertReport cpu_report;
                const bool cpu_ok = run_single_rows(spec, taps, input.data, out_ptr, gpu_rows, rows,
                                                    (!raw && need_report) ? &cpu_report : nullptr);
                wait_batches();
                if (!cpu_ok) {
                    if (raw) copy_banded(ctx, input, spec.in_shape, source, in_rows, 1, [](const sm_buffer*, uint64_t) {});
                    else source = array::load_single(ctx, input, spec.in_shape, need_report ? &gpu_report : nullptr, /*raw_bool=*/true);
                    gpu::Batch& tail = begin_batch();
                    plan.encode(tail, source.get(), output.get(), gpu_rows, rows);
                    tail.commit_and_wait();
                    if (!raw) overflow_reason = check(gpu_report);
                    return output;
                }
                if (!raw) {
                    array::ConvertReport combined = gpu_report;
                    combined.overflowed |= cpu_report.overflowed;
                    combined.inexact_int |= cpu_report.inexact_int;
                    combined.has_nonfinite |= cpu_report.has_nonfinite;
                    combined.max_finite = std::max(combined.max_finite, cpu_report.max_finite);
                    combined.max_magnitude = std::max(combined.max_magnitude, cpu_report.max_magnitude);
                    overflow_reason = check(combined);
                }
                return output;
            }
        }
    }

    const bool banded = !in_place && bands > 1 && spec.in_shape.ndim >= 2 && spec.in_shape.elements >= (uint64_t{1} << 20) &&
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
            if (last) {
                plan.encode(batch, buffer, output.get(), 0, head);
                store(batch);
                signal_done(batch);
            }
            next = std::max(next, end);
            batch.commit();
        };
        if (raw) copy_banded(ctx, input, spec.in_shape, source, in_rows, bands, ready);
        else array::load_single_banded(ctx, input, spec.in_shape, source, need_report ? &report : nullptr,
                                       /*raw_bool=*/true, in_rows, bands, ready);
    } else if (in_place) {
    } else if (raw) {
        copy_banded(ctx, input, spec.in_shape, source, in_rows, 1, [](const sm_buffer*, uint64_t) {});
    } else {
        source = array::load_single(ctx, input, spec.in_shape, need_report ? &report : nullptr, /*raw_bool=*/true);
    }
    trace_mark("loaded");

    if (!raw && !direct) overflow_reason = check(report);
    if (!overflow_reason.empty()) return output; // the batches wait before it goes
    if (!banded) {
        gpu::Batch& batch = begin_batch();
        if (direct) direct->encode(batch);
        plan.encode(batch, direct ? direct->get() : source.get(), output.get(), 0, rows);
        store(batch);
        if (direct) overflow_reason = direct->run(batch, check);
        else {
            signal_done(batch);
            batch.commit();
        }
        if (!overflow_reason.empty()) return output; // refused, perhaps before the batch was submitted
    }
    wait_batches();
    trace_mark("waited");
    return cast ? std::move(typed) : std::move(output);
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

    // The values decide last whether single precision can carry this call. By
    // then the GPU may be at work on it: a refused result is dropped.
    bool bad_input = false;
    const auto check = [&](const array::ConvertReport& values) -> std::string {
        if (!need_gain_check) return {};
        const char* error = values.filter_input_range_error();
        bad_input = error != nullptr;
        return error ? error : check_gain_range(spec, taps, values);
    };
    const auto refused = [&]() {
        if (!allow_cpu_fallback) {
            throw Error(SM_ENOTSUP, bad_input
                                        ? overflow_reason
                                        : "values exceed single-precision range; forced GPU cannot fall back to CPU");
        }
        return BufferPtr{};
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
        StencilSpec joined = spec;
        TapTable joined_taps;
        uint32_t channels = 1;
        if (spec.in_shape.ndim > 2) joined_taps = taps, channels = join_axes(joined, joined_taps);
        const TilePlan plan(ctx, joined, spec.in_shape.ndim > 2 ? joined_taps : taps, channels, raw ? own_type : SM_TILE_F32,
                            target == SM_TILE_TYPES ? SM_TILE_F32 : target);
        if (plan.valid()) {
            const TapTable& active_taps = spec.in_shape.ndim > 2 ? joined_taps : taps;
            BufferPtr output = run_tiled(ctx, joined, active_taps, plan, input, raw, target == SM_TILE_TYPES,
                                         allow_cpu_fallback && channels == 1,
                                         target == SM_TILE_TYPES ? gpu_out_bytes : final_out_bytes, need_gain_check, check,
                                         overflow_reason);
            if (!overflow_reason.empty()) return refused();
            operation.complete();
            return output;
        }
    }

    const gpu::Input single_in(ctx, input, spec.in_shape, /*raw_bool=*/true);
    BufferPtr output = array::allocate(ctx, gpu_out_bytes), tap_buf, typed_out;
    gpu::Batch batch(ctx);
    single_in.encode(batch);
    tap_buf = encode_gpu(ctx, batch, gpu_spec, taps, single_in.get(), output.get());
    if (needs_post_cast)
        typed_out = gpu::encode_store(ctx, batch, output.get(), spec.out_dtype, spec.out_shape.elements, /*dense_safe=*/true);
    overflow_reason = single_in.run(batch, check);
    if (!overflow_reason.empty()) return refused();
    operation.complete();
    return needs_post_cast ? std::move(typed_out) : std::move(output);
}

namespace {
bool dense_valid_fp64_scalar(double v) noexcept {
    if (!std::isfinite(v)) return false;
    const double a = std::fabs(v);
    return a == 0.0 || (a >= 0x1p-1020 && a <= 0x1p+1000);
}

SMDenseStrictW64Tap pack_dense_w64(int32_t cy, int32_t cx, double w) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &w, 8);
    SMDenseStrictW64Tap out{};
    out.coord_y = cy;
    out.coord_x = cx;
    out.sign = static_cast<uint32_t>((bits >> 32) & 0x80000000u);
    const int32_t exp = static_cast<int32_t>((bits >> 52) & 0x7FFu);
    out.exp = exp;
    if (exp != 0) {
        out.mh = static_cast<uint32_t>(((bits >> 32) & 0xFFFFFu) | 0x100000u);
        out.ml = static_cast<uint32_t>(bits & 0xFFFFFFFFu);
    }
    return out;
}

MTL::ComputePipelineState* dense_strict_df_pso(uint32_t src_type, uint32_t dst_type, bool wide) {
    static std::atomic<MTL::ComputePipelineState*> known[2][SM_TILE_TYPES][SM_TILE_TYPES] = {};
    auto& slot = known[wide ? 1 : 0][src_type][dst_type];
    if (auto* st = slot.load(std::memory_order_acquire)) return st;
    gpu::Specialization sp;
    sp.key = std::string(wide ? "dsdfw s=" : "dsdf s=") + std::to_string(src_type) + " d=" + std::to_string(dst_type);
    sp.constants = {gpu::Constant::of(0, src_type), gpu::Constant::of(1, dst_type)};
    auto* st = gpu::resolve_pipeline(wide ? "sm_dense_strict_df_wide" : "sm_dense_strict_df", &sp);
    slot.store(st, std::memory_order_release);
    return st;
}

MTL::ComputePipelineState* dense_strict_fixup_pso(uint32_t src_type, uint32_t dst_type) {
    static std::atomic<MTL::ComputePipelineState*> known[SM_TILE_TYPES][SM_TILE_TYPES] = {};
    auto& slot = known[src_type][dst_type];
    if (auto* st = slot.load(std::memory_order_acquire)) return st;
    gpu::Specialization sp;
    sp.key = "dsfix s=" + std::to_string(src_type) + " d=" + std::to_string(dst_type);
    sp.constants = {gpu::Constant::of(0, src_type), gpu::Constant::of(1, dst_type)};
    auto* st = gpu::resolve_pipeline("sm_dense_strict_fixup", &sp);
    slot.store(st, std::memory_order_release);
    return st;
}

MTL::ComputePipelineState* dense_strict_fp64_pso() {
    static std::atomic<MTL::ComputePipelineState*> known{nullptr};
    if (auto* st = known.load(std::memory_order_acquire)) return st;
    auto* st = gpu::resolve_pipeline("sm_dense_strict_fp64");
    known.store(st, std::memory_order_release);
    return st;
}
} // namespace

BufferPtr run_strict_gpu(sm_context* ctx, const StencilSpec& spec, const TapTable& taps, const sm_array& input) {
    if (spec.in_shape.ndim != 2 || spec.out_shape.ndim != 2 || taps.is_complex_weights || taps.taps.empty())
        return BufferPtr{};
    if (spec.omit_oob && !taps.all_interior) return BufferPtr{};
    const uint64_t out_h = spec.out_shape.dims[0], out_w = spec.out_shape.dims[1];
    const uint64_t in_h = spec.in_shape.dims[0], in_w = spec.in_shape.dims[1];
    const uint64_t elements = spec.out_shape.elements;
    if (elements < (uint64_t{1} << 19) || elements > INT32_MAX || spec.in_shape.elements > INT32_MAX)
        return BufferPtr{};
    if (out_h < 64 || out_w < 32 || taps.taps.size() < 9 || taps.taps.size() > 255) return BufferPtr{};

    const bool is_f64 = spec.in_dtype == SM_FLOAT64 && spec.out_dtype == SM_FLOAT64;
    const uint32_t src_code = tile_source_type(spec.in_dtype);
    const uint32_t dst_code = tile_target_type(spec.out_dtype);
    const bool is_df = !is_f64 && src_code != SM_TILE_TYPES && dst_code != SM_TILE_TYPES &&
                       spec.out_dtype != SM_FLOAT64 && spec.out_dtype != SM_INT32 && spec.out_dtype != SM_UINT32;
    if (!is_f64 && !is_df) return BufferPtr{};

    int64_t min_y = taps.taps[0].coord[0], max_y = min_y;
    int64_t min_x = taps.taps[0].coord[1], max_x = min_x;
    double norm = 0.0;
    for (const Tap& t : taps.taps) {
        if (!dense_valid_fp64_scalar(t.weight_re_f64)) return BufferPtr{};
        norm += std::fabs(t.weight_re_f64);
        min_y = std::min(min_y, t.coord[0]);
        max_y = std::max(max_y, t.coord[0]);
        min_x = std::min(min_x, t.coord[1]);
        max_x = std::max(max_x, t.coord[1]);
    }
    const uint64_t win_h = static_cast<uint64_t>(max_y - min_y + 1);
    const uint64_t win_w = static_cast<uint64_t>(max_x - min_x + 1);
    if (win_h > 15 || win_w > 17 || !std::isfinite(norm) || norm > 1e14) return BufferPtr{};
    const bool has_const = spec.mode[0] == Constant || spec.mode[1] == Constant;
    if (has_const) {
        if (!std::isfinite(spec.cval_real)) return BufferPtr{};
        if (is_f64) {
            if (!dense_valid_fp64_scalar(spec.cval_real)) return BufferPtr{};
        } else {
            if (static_cast<double>(static_cast<float>(spec.cval_real)) != spec.cval_real ||
                std::fabs(spec.cval_real) > 1e14)
                return BufferPtr{};
        }
    }

    const uint64_t K = taps.taps.size();
    // 16-core NEON double-precision dense kernel already saturates 5x5 float32/float64;
    // GPU DF wins strongly on integer inputs (u8/i8/u16/i16) and >= 7x7 float32, and GPU FP64 on >= 7x7 large float64.
    if ((is_f64 || spec.in_dtype == SM_FLOAT32) && K < 49) return BufferPtr{};
    uint64_t work = 0;
    if (sm_checked_mul(elements, K, &work) != SM_OK) work = UINT64_MAX;
    if (work < (is_f64 ? (uint64_t{800} << 20) : (uint64_t{100} << 20))) return BufferPtr{};

    const uint64_t in_es = array::dtype_size(spec.in_dtype);
    const uint64_t out_es = array::dtype_size(spec.out_dtype);
    const uint64_t above = static_cast<uint64_t>(std::max<int64_t>(0, -min_y));
    const uint64_t below = static_cast<uint64_t>(std::max<int64_t>(0, max_y));

    BufferPtr owned_src = find_owned(ctx, input.data, spec.in_shape.elements * in_es);
    const double crowding = parallel::Crowding::factor();
    const double elems_k = static_cast<double>(elements) * 1e-3;
    const double copy_ps = owned_src ? 0.0 : (in_es == 8 ? 24.0 : in_es == 4 ? 18.0 : in_es == 2 ? 10.0 : 5.0) * crowding;
    double cpu_ps = 0.0, gpu_ps = 0.0;
    if (is_f64) {
        cpu_ps = (35.0 + 4.8 * static_cast<double>(K)) * crowding;
        gpu_ps = 50.0 + 88.0 * static_cast<double>(K);
    } else {
        const bool byte_int = (spec.in_dtype == SM_UINT8 || spec.in_dtype == SM_INT8) &&
                              (spec.out_dtype == SM_UINT8 || spec.out_dtype == SM_INT8);
        cpu_ps = (byte_int ? (28.0 + 6.4 * static_cast<double>(K)) : (30.0 + 5.2 * static_cast<double>(K))) * crowding;
        gpu_ps = 35.0 + 4.4 * static_cast<double>(K);
    }
    constexpr double wakeup_ns = 300e3;
    const double cpu_ns = elems_k * cpu_ps;
    const double gpu_ns = elems_k * gpu_ps;
    const double copy_ns = elems_k * copy_ps;
    const double g = std::clamp((cpu_ns - wakeup_ns) / std::max(1.0, cpu_ns + gpu_ns + copy_ns), 0.0, is_f64 ? 0.20 : 0.72);
    if (g < (is_f64 ? 0.09 : 0.18)) return BufferPtr{};

    constexpr uint64_t row_align = 8;
    uint64_t gpu_rows = static_cast<uint64_t>(std::llround(g * static_cast<double>(out_h)));
    gpu_rows = (gpu_rows / row_align) * row_align;
    if (gpu_rows == 0) return BufferPtr{};
    if (gpu_rows > out_h) gpu_rows = out_h;

    const bool wrap_y = spec.mode[0] == Wrap;
    const uint64_t gpu_in_rows = (gpu_rows == out_h || wrap_y || in_h != out_h)
                                     ? in_h
                                     : std::min(in_h, std::max(gpu_rows + below, above + 1));

    // Resolve pipelines up front.
    const bool wide_df = win_h > 9 || win_w > 9;
    MTL::ComputePipelineState* main_pso = is_f64 ? dense_strict_fp64_pso() : dense_strict_df_pso(src_code, dst_code, wide_df);
    MTL::ComputePipelineState* fix_pso = is_f64 ? nullptr : dense_strict_fixup_pso(src_code, dst_code);

    GpuOperationScope operation(ctx, true);
    gpu::doorbell();

    BufferPtr result = array::allocate(ctx, elements * out_es);
    uint8_t* const result_ptr = mutable_data(result.get());

    const uint64_t copy_bytes = gpu_in_rows * in_w * in_es;
    BufferPtr src_scratch;
    const sm_buffer* gpu_src = owned_src.get();
    if (!gpu_src) {
        src_scratch = allocate_scratch(ctx, copy_bytes, Fill::scratch);
        uint8_t* const dst_s = mutable_data(src_scratch.get());
        const uint8_t* const src_s = static_cast<const uint8_t*>(input.data);
        parallel::parallel_ranges(copy_bytes, uint64_t{1} << 18, 64, [&](unsigned, uint64_t b, uint64_t e) {
            std::memcpy(dst_s + b, src_s + b, e - b);
        });
        gpu_src = src_scratch.get();
    }

    BufferPtr df_tap_buf, w64_tap_buf;
    if (is_df) {
        df_tap_buf = allocate_scratch(ctx, K * sizeof(SMDenseStrictDFTap), Fill::scratch);
        auto* dt = reinterpret_cast<SMDenseStrictDFTap*>(mutable_data(df_tap_buf.get()));
        for (size_t k = 0; k < K; ++k) {
            const Tap& t = taps.taps[k];
            const float hi = static_cast<float>(t.weight_re_f64);
            const float lo = static_cast<float>(t.weight_re_f64 - static_cast<double>(hi));
            dt[k] = {static_cast<int32_t>(t.coord[0] - min_y), static_cast<int32_t>(t.coord[1] - min_x), hi, lo};
        }
    }
    w64_tap_buf = allocate_scratch(ctx, K * sizeof(SMDenseStrictW64Tap), Fill::scratch);
    {
        auto* wt = reinterpret_cast<SMDenseStrictW64Tap*>(mutable_data(w64_tap_buf.get()));
        for (size_t k = 0; k < K; ++k) {
            const Tap& t = taps.taps[k];
            wt[k] = pack_dense_w64(static_cast<int32_t>(t.coord[0]), static_cast<int32_t>(t.coord[1]), t.weight_re_f64);
        }
    }

    BufferPtr fixup_hdr_buf = allocate_scratch(ctx, sizeof(SMDenseStrictFixupHeader), Fill::unfilled);
    auto* fixup_hdr_ptr = reinterpret_cast<SMDenseStrictFixupHeader*>(mutable_data(fixup_hdr_buf.get()));
    std::memset(fixup_hdr_ptr, 0, sizeof(SMDenseStrictFixupHeader));
    BufferPtr fixup_coords_buf;
    if (is_df) fixup_coords_buf = allocate_scratch(ctx, SM_DENSE_STRICT_MAX_FIXUPS * 8u, Fill::scratch);

    SMDenseStrictParams p{};
    p.out_h = static_cast<uint32_t>(out_h);
    p.out_w = static_cast<uint32_t>(out_w);
    p.in_h = static_cast<uint32_t>(in_h);
    p.in_w = static_cast<uint32_t>(in_w);
    p.mode_y = spec.mode[0];
    p.mode_x = spec.mode[1];
    p.first_row = 0u;
    p.end_row = static_cast<uint32_t>(gpu_rows);
    p.win_h = static_cast<uint32_t>(win_h);
    p.win_w = static_cast<uint32_t>(win_w);
    p.start_y = static_cast<int32_t>(min_y);
    p.start_x = static_cast<int32_t>(min_x);
    p.num_taps = static_cast<uint32_t>(K);
    p.max_fixups = SM_DENSE_STRICT_MAX_FIXUPS;
    p.cval_hi = static_cast<float>(spec.cval_real);
    p.cval_lo = static_cast<float>(spec.cval_real - static_cast<double>(p.cval_hi));
    p.norm = static_cast<float>(norm);
    p.slack_coeff = static_cast<float>((8.0 * static_cast<double>(K) + 16.0) * 0x1p-48 * norm);
    p.slack_floor = 0x1p-115f;
    p.cval_mag = has_const ? static_cast<float>(std::fabs(spec.cval_real)) : 0.0f;
    uint64_t cb = 0;
    std::memcpy(&cb, &spec.cval_real, 8);
    p.cval_bits[0] = static_cast<uint32_t>(cb & 0xFFFFFFFFu);
    p.cval_bits[1] = static_cast<uint32_t>(cb >> 32);

    const bool use_flag = dense_can_wait_flag();
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    uint32_t ticket = 0;
    if (use_flag) {
        ticket = next_dense_ticket();
        flag_buf = allocate_scratch(ctx, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }

    gpu::Batch batch(ctx);
    if (use_flag) batch.keep_resources();
    if (is_f64) {
        gpu::Grid grid{{(out_w + 31) / 32, (gpu_rows + 7) / 8, 1}, {32, 8, 1}};
        const gpu::Binding binds[4] = {
            gpu::bind(gpu_src, ctx), gpu::bind(result.get(), ctx),
            gpu::bind(w64_tap_buf.get(), ctx), gpu::bind(fixup_hdr_buf.get(), ctx),
        };
        batch.dispatch(main_pso, &p, sizeof(p), binds, 4, grid);
    } else {
        gpu::Grid grid{{(out_w + 63) / 64, (gpu_rows + 7) / 8, 1}, {32, 8, 1}};
        const gpu::Binding binds_df[5] = {
            gpu::bind(gpu_src, ctx), gpu::bind(result.get(), ctx),
            gpu::bind(df_tap_buf.get(), ctx), gpu::bind(fixup_hdr_buf.get(), ctx),
            gpu::bind(fixup_coords_buf.get(), ctx),
        };
        batch.dispatch(main_pso, &p, sizeof(p), binds_df, 5, grid);
        const gpu::Binding binds_fix[5] = {
            gpu::bind(gpu_src, ctx), gpu::bind(result.get(), ctx),
            gpu::bind(w64_tap_buf.get(), ctx), gpu::bind(fixup_hdr_buf.get(), ctx),
            gpu::bind(fixup_coords_buf.get(), ctx),
        };
        batch.dispatch(fix_pso, &p, sizeof(p), binds_fix, 5, gpu::Grid{{64, 1, 1}, {128, 1, 1}});
    }
    if (use_flag) {
        static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
        const SMGateParams gp{ticket, 0};
        const gpu::Binding gb = gpu::bind(flag_buf.get(), ctx);
        batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
    }
    batch.commit();

    bool cpu_tail_ok = true;
    if (gpu_rows < out_h) {
        cpu_tail_ok = run_blocks_rows(spec, taps, input.data, result_ptr, gpu_rows, out_h);
    }
    if (use_flag) {
        batch.wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
        __builtin_arm_dmb(0xF);
#endif
    } else {
        batch.wait();
    }
    if (!cpu_tail_ok) return BufferPtr{};
    if (fixup_hdr_ptr->overflow != 0u) {
        if (!run_blocks_rows(spec, taps, input.data, result_ptr, 0, gpu_rows)) return BufferPtr{};
    }
    operation.complete();
    return result;
}

} // namespace sm::detail::dense_correlate
