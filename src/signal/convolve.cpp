// scipy.signal convolution and correlation: validation, routing, direct path
// (reusing sm::detail::dense_correlate), OA/FFT planning, and choose_conv_method.
#include "fft_conv.hpp"
#include "fir_cpu.hpp"
#include "fused_conv.hpp"
#include "signal_kernels.h"
#include "core/cpu_neon.hpp"
#include "core/dense_correlate.hpp"
#include "core/dense_correlate_kernels.h"
#include "core/router.hpp"
#include "fft/plan.hpp"
#include "sm/detail/parallel.hpp"
#if defined(SM_ENABLE_METAL)
#include "fft/engine.hpp"
#include "kernels/sm_kernels.h"
#include "runtime/metal_compute.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
#include <string>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sm::detail::signal {
namespace {

// Calibrated via bench/signal_convolve.py --calibrate on applegpu_g13d (M1 Ultra).
constexpr router::Family direct_family{"signal.convolve.direct", uint64_t{128} << 20};
constexpr uint64_t fft_gpu_min_elements = uint64_t{1} << 15;
#if defined(SM_ENABLE_METAL)
constexpr double float32_overflow_threshold = 0x1.ffffffp127;

bool overflows_float32(double value) noexcept {
    return std::isfinite(value) && std::fabs(value) >= float32_overflow_threshold;
}

bool conv2d_can_wait_flag() noexcept {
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

void conv2d_stream_convert_f64_f32(const double* __restrict in, float* __restrict out, uint64_t count,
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
    if (peak >= float32_overflow_threshold) report.overflowed = true;
    if (peak > report.max_finite) report.max_finite = peak;
    if (peak > report.max_magnitude) report.max_magnitude = peak;
}

void conv2d_stream_copy_f32(const float* __restrict in, float* __restrict out, uint64_t count,
                            bool use_stream) noexcept {
    uint64_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (use_stream) {
        for (; i + 16 <= count; i += 16) {
            const auto a = cpu::stream_load<float32x4_t>(in + i);
            const auto b = cpu::stream_load<float32x4_t>(in + i + 8);
            cpu::stream_pair(out + i, vreinterpretq_f64_f32(a.a), vreinterpretq_f64_f32(a.b));
            cpu::stream_pair(out + i + 8, vreinterpretq_f64_f32(b.a), vreinterpretq_f64_f32(b.b));
        }
    } else {
        for (; i + 16 <= count; i += 16) {
            vst1q_f32(out + i, vld1q_f32(in + i));
            vst1q_f32(out + i + 4, vld1q_f32(in + i + 4));
            vst1q_f32(out + i + 8, vld1q_f32(in + i + 8));
            vst1q_f32(out + i + 12, vld1q_f32(in + i + 12));
        }
    }
#endif
    if (i < count) std::memcpy(out + i, in + i, static_cast<size_t>(count - i) * sizeof(float));
}

// Fast 2-D direct GPU / Heterogeneous GPU+CPU tiled correlation engine for
// real float32/float64 inputs with kh, kw <= 9. Returns true if handled
// (either completed into out_result or overflowed and needs CPU fallback
// via out_overflow_reason). Returns false to fall back to dense_correlate.
bool try_run_conv2d_gpu_hetero(sm_context* context, const dense_correlate::StencilSpec& spec,
                               const sm_array& in_arr, const void* corr_weights,
                               const sm_route_options& route_options,
                               BufferPtr& out_result, std::string& out_overflow_reason) {
    const int64_t in_h = static_cast<int64_t>(spec.in_shape.dims[0]);
    const int64_t in_w = static_cast<int64_t>(spec.in_shape.dims[1]);
    const int64_t out_h = static_cast<int64_t>(spec.out_shape.dims[0]);
    const int64_t out_w = static_cast<int64_t>(spec.out_shape.dims[1]);
    const int64_t kh = static_cast<int64_t>(spec.wshape[0]);
    const int64_t kw = static_cast<int64_t>(spec.wshape[1]);
    if (kh <= 0 || kw <= 0 || kh > SM_SIGNAL_CONV2D_MAX_K || kw > SM_SIGNAL_CONV2D_MAX_K) return false;
    if (in_h > INT32_MAX || in_w > INT32_MAX || out_h > INT32_MAX || out_w > INT32_MAX ||
        spec.in_shape.elements > INT32_MAX || spec.out_shape.elements > INT32_MAX)
        return false;

    const bool is_f64 = (spec.out_dtype == SM_FLOAT64);
    const bool has_const = (spec.mode[0] == dense_correlate::Constant || spec.mode[1] == dense_correlate::Constant);
    if (has_const) {
        if (!std::isfinite(spec.cval_real)) return false;
        if (is_f64 && overflows_float32(spec.cval_real)) {
            out_overflow_reason = "constant cval exceeds single-precision range; re-routed to CPU";
            return true;
        }
    }

    SMSignalConv2DTileParams base{};
    base.in_h = static_cast<sm_u32>(in_h);
    base.in_w = static_cast<sm_u32>(in_w);
    base.out_h = static_cast<sm_u32>(out_h);
    base.out_w = static_cast<sm_u32>(out_w);
    base.kh = static_cast<sm_u32>(kh);
    base.kw = static_cast<sm_u32>(kw);
    base.start_y = static_cast<sm_i32>(spec.start[0]);
    base.start_x = static_cast<sm_i32>(spec.start[1]);
    base.mode_y = spec.mode[0];
    base.mode_x = spec.mode[1];
    base.cval = static_cast<float>(spec.cval_real);

    double gain = 0.0;
    const int64_t nweights = kh * kw;
    if (is_f64) {
        const auto* wd = static_cast<const double*>(corr_weights);
        for (int64_t i = 0; i < nweights; ++i) {
            if (!std::isfinite(wd[i])) return false;
            if (overflows_float32(wd[i])) {
                out_overflow_reason = "filter weights exceed single-precision range; re-routed to CPU";
                return true;
            }
            const float wf = static_cast<float>(wd[i]);
            base.weights[i] = wf;
            gain += std::fabs(static_cast<double>(wf));
        }
    } else {
        const auto* wf = static_cast<const float*>(corr_weights);
        for (int64_t i = 0; i < nweights; ++i) {
            if (!std::isfinite(wf[i])) return false;
            base.weights[i] = wf[i];
            gain += std::fabs(static_cast<double>(wf[i]));
        }
    }

    const bool allow_hetero = (route_options.execution == SM_EXECUTION_AUTO) &&
                              spec.out_shape.elements >= (uint64_t{1} << 21) &&
                              out_h >= 256 && in_h >= kh + 64;
    BufferPtr owned_f32;
    if (!is_f64) {
        owned_f32 = find_owned(context, in_arr.data, spec.in_shape.elements * sizeof(float));
        if (owned_f32 && buffer_residency(owned_f32.get()).async_in_flight) owned_f32.reset();
    }

    int64_t gpu_r0 = 0, gpu_r1 = out_h, gpu_in_rows = in_h;
    bool hetero = false;
    const int gpu_pct = is_f64 ? (nweights <= 25 ? 80 : static_cast<int>(std::min<int64_t>(95, 100 - 375 / nweights)))
                               : (nweights <= 25 ? 82 : 94);
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (allow_hetero && !owned_f32 && gpu_pct > 0 && gpu_pct < 100) {
        const int64_t wrap_top = (spec.mode[0] == dense_correlate::Wrap && spec.start[0] < 0)
                                     ? ((-spec.start[0] + 31) & ~int64_t{31})
                                     : 0;
        const int64_t max_nonwrap = std::min(out_h, in_h - spec.start[0] - (kh - 1));
        const int64_t target_end = ((out_h * gpu_pct / 100) & ~int64_t{31});
        const int64_t cand_end = std::min(target_end, max_nonwrap & ~int64_t{31});
        if (cand_end >= wrap_top + 128 && cand_end < out_h - 64) {
            gpu_r0 = wrap_top;
            gpu_r1 = cand_end;
            gpu_in_rows = std::min(in_h, gpu_r1 + spec.start[0] + kh - 1);
            if (gpu_in_rows > 0 && gpu_in_rows <= in_h) hetero = true;
            else { gpu_r0 = 0; gpu_r1 = out_h; gpu_in_rows = in_h; }
        }
    }
#endif

    const uint64_t out_bytes = spec.out_shape.elements * array::dtype_size(spec.out_dtype);
    const bool use_flag = conv2d_can_wait_flag();
    static std::atomic<uint32_t> ticket_seq{1};
    const uint32_t ticket = use_flag ? [&] {
        uint32_t t = ticket_seq.fetch_add(1, std::memory_order_relaxed);
        return t ? t : ticket_seq.fetch_add(1, std::memory_order_relaxed);
    }() : 0u;

    gpu::doorbell();
    GpuOperationScope operation(context, true);

    BufferPtr result = array::allocate(context, out_bytes);
    BufferPtr single_in = std::move(owned_f32);
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    if (use_flag) {
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }

    const char* kernel = is_f64 ? "sm_signal_conv2d_tile_f64" : "sm_signal_conv2d_tile_f32";
    MTL::ComputePipelineState* const pso = gpu::resolve_pipeline(kernel);
    MTL::ComputePipelineState* const sig_pso = use_flag ? gpu::resolve_pipeline("sm_gate_signal") : nullptr;

    std::vector<std::unique_ptr<gpu::Batch>> batches;
    auto dispatch_rows = [&](gpu::Batch& batch, const sm_buffer* src_buf, int64_t r0, int64_t r1) {
        if (r0 >= r1) return;
        SMSignalConv2DTileParams p = base;
        p.row_begin = static_cast<sm_u32>(r0);
        p.row_end = static_cast<sm_u32>(r1);
        gpu::Grid grid;
        grid.threads[0] = 16;
        grid.threads[1] = 16;
        grid.threads[2] = 1;
        grid.groups[0] = static_cast<uint64_t>((out_w + 63) / 64);
        grid.groups[1] = static_cast<uint64_t>((r1 - r0 + 31) / 32);
        grid.groups[2] = 1;
        const gpu::Binding binds[] = {gpu::bind(src_buf, context), gpu::bind(result.get(), context)};
        batch.dispatch(pso, &p, sizeof(p), binds, 2, grid);
    };
    auto append_signal = [&](gpu::Batch& batch) {
        if (!use_flag) return;
        batch.keep_resources();
        const SMGateParams gp{ticket, 0};
        const gpu::Binding gb[] = {gpu::bind(flag_buf.get(), context)};
        batch.dispatch(sig_pso, &gp, sizeof(gp), gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
    };

    array::ConvertReport report{};
    if (single_in) {
        batches.push_back(std::make_unique<gpu::Batch>(context));
        dispatch_rows(*batches.back(), single_in.get(), 0, out_h);
        append_signal(*batches.back());
        batches.back()->commit();
    } else {
        const uint64_t load_elems = static_cast<uint64_t>(gpu_in_rows) * static_cast<uint64_t>(in_w);
        const uint64_t load_bytes = load_elems * sizeof(float);
        const bool use_stream = load_bytes >= (uint64_t{2} << 20);
        single_in = allocate_scratch(context, load_bytes, Fill::scratch);
        float* const target = reinterpret_cast<float*>(mutable_data(single_in.get()));

        const int64_t wrap_head = (!hetero && spec.mode[0] == dense_correlate::Wrap && spec.start[0] < 0)
                                      ? std::min(out_h, ((-spec.start[0] + 31) & ~int64_t{31}))
                                      : 0;
        const uint32_t bands = (load_elems >= (uint64_t{1} << 22) && gpu_in_rows >= 512)
                                   ? 3u
                                   : ((load_elems >= (uint64_t{1} << 21) && gpu_in_rows >= 256) ? 2u : 1u);

        bool fir_fused = false;
        if (bands > 1) {
            constexpr uint32_t max_bands = 4;
            std::array<uint64_t, max_bands + 1> band_row{};
            if (bands == 3) {
                band_row[0] = 0;
                band_row[1] = static_cast<uint64_t>(gpu_in_rows) * 22 / 100;
                band_row[2] = static_cast<uint64_t>(gpu_in_rows) * 76 / 100;
                band_row[3] = static_cast<uint64_t>(gpu_in_rows);
            } else if (bands == 2) {
                band_row[0] = 0;
                band_row[1] = static_cast<uint64_t>(gpu_in_rows) * 52 / 100;
                band_row[2] = static_cast<uint64_t>(gpu_in_rows);
            } else {
                for (uint32_t b = 0; b <= bands; ++b) {
                    band_row[b] = (b == bands) ? static_cast<uint64_t>(gpu_in_rows)
                                               : (static_cast<uint64_t>(gpu_in_rows) * b / bands);
                }
            }
            const uint64_t chunk_rows = std::max<uint64_t>(1, (uint64_t{1} << 16) / std::max<uint64_t>(1, static_cast<uint64_t>(in_w)));
            std::array<uint64_t, max_bands + 1> first_chunk{};
            std::array<std::atomic<uint64_t>, max_bands> left{};
            for (uint32_t b = 0; b < bands; ++b) {
                const uint64_t rows_b = band_row[b + 1] - band_row[b];
                const uint64_t chunks = (rows_b + chunk_rows - 1) / chunk_rows;
                first_chunk[b + 1] = first_chunk[b] + chunks;
                left[b].store(chunks, std::memory_order_relaxed);
            }
            // Fuse trailing CPU FIR tiles into the SAME parallel::run_lanes dispatch so
            // threads transition straight from staging to CPU FIR while the last staging
            // thread commits Band 2 (zero inter-phase barrier or threadpool re-wake!).
            Fir2DFastTileCtx fir_ctx{};
            uint64_t fir_tiles = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (hetero && gpu_r1 < out_h) {
                const Fir2D fir2d{in_h, in_w, out_h, out_w, kh, kw, spec.start[0], spec.start[1],
                                  spec.mode[0], spec.cval_real, true};
                fir2d_fast_tile_init(fir_ctx, fir2d, in_arr.data, base.weights, mutable_data(result.get()),
                                     gpu_r1, out_h, is_f64);
                fir_tiles = static_cast<uint64_t>(fir_ctx.total_tiles);
                fir_fused = true;
            }
#endif
            const uint64_t total_work = first_chunk[bands] + fir_tiles;
            const int64_t ring_rows = kh + 2;
            const int64_t ring_stride = ((fir_ctx.col_tile + kw + 15) & ~int64_t{15}) + 16;

            std::array<array::ConvertReport, parallel::max_lanes> seen{};
            std::atomic<uint64_t> next{0};
            std::mutex ready_mutex;
            uint32_t announced = 0;
            int64_t dispatched_end = hetero ? gpu_r0 : wrap_head;
            std::atomic<bool> failed{false};

            parallel::run_lanes(parallel::choose_lanes(load_elems, uint64_t{1} << 17), [&](unsigned lane) {
                uint32_t band = 0;
                alignas(64) float stack_ring[11 * 1072];
                double fir_max = 0.0;
                bool fir_nf = false;
                for (;;) {
                    const uint64_t idx = next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total_work || failed.load(std::memory_order_relaxed)) break;
                    if (idx >= first_chunk[bands]) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                        fir2d_fast_run_tile(fir_ctx, static_cast<int64_t>(idx - first_chunk[bands]),
                                            stack_ring, ring_rows, ring_stride, fir_max, fir_nf);
#endif
                        continue;
                    }
                    while (idx >= first_chunk[band + 1]) ++band;
                    const uint64_t r0 = band_row[band] + (idx - first_chunk[band]) * chunk_rows;
                    const uint64_t r1 = std::min(r0 + chunk_rows, band_row[band + 1]);
                    const uint64_t off = r0 * static_cast<uint64_t>(in_w);
                    const uint64_t cnt = (r1 - r0) * static_cast<uint64_t>(in_w);
                    if (is_f64)
                        conv2d_stream_convert_f64_f32(static_cast<const double*>(in_arr.data) + off, target + off, cnt,
                                                      use_stream, seen[lane]);
                    else
                        conv2d_stream_copy_f32(static_cast<const float*>(in_arr.data) + off, target + off, cnt, use_stream);
                    if (use_stream) std::atomic_thread_fence(std::memory_order_release);
                    if (left[band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
                    std::lock_guard lock(ready_mutex);
                    uint32_t complete = announced;
                    while (complete < bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
                    if (complete == announced) continue;
                    announced = complete;
                    const bool is_last = (complete == bands);
                    const int64_t loaded_rows = static_cast<int64_t>(band_row[complete]);
                    int64_t ready_end = gpu_r1;
                    if (!is_last) {
                        const int64_t max_r = loaded_rows - spec.start[0] - kh + 1;
                        ready_end = std::clamp<int64_t>(
                            gpu_r0 + ((std::max<int64_t>(0, max_r - gpu_r0)) / 32) * 32, dispatched_end, gpu_r1);
                    }
                    if (!is_last && ready_end <= dispatched_end) continue;
                    try {
                        batches.push_back(std::make_unique<gpu::Batch>(context));
                        gpu::Batch& batch = *batches.back();
                        if (use_flag) batch.keep_resources();
                        dispatch_rows(batch, single_in.get(), dispatched_end, ready_end);
                        if (is_last && wrap_head > 0) dispatch_rows(batch, single_in.get(), 0, wrap_head);
                        dispatched_end = std::max(dispatched_end, ready_end);
                        if (is_last) append_signal(batch);
                        batch.commit();
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        throw;
                    }
                }
                if (is_f64 && fir_fused) {
                    seen[lane].max_finite = std::max(seen[lane].max_finite, fir_max);
                    seen[lane].max_magnitude = std::max(seen[lane].max_magnitude, fir_max);
                    seen[lane].has_nonfinite |= fir_nf;
                    if (fir_max >= float32_overflow_threshold) seen[lane].overflowed = true;
                }
            });
            if (fir_fused && fir_ctx.stream_out) std::atomic_thread_fence(std::memory_order_release);
            if (is_f64) {
                for (const auto& s : seen) {
                    report.overflowed |= s.overflowed;
                    report.has_nonfinite |= s.has_nonfinite;
                    report.max_finite = std::max(report.max_finite, s.max_finite);
                    report.max_magnitude = std::max(report.max_magnitude, s.max_magnitude);
                }
            }
        } else {
            std::array<array::ConvertReport, parallel::max_lanes> seen{};
            parallel::parallel_for(load_elems, uint64_t{1} << 17, [&](unsigned lane, uint64_t b, uint64_t e) {
                if (is_f64)
                    conv2d_stream_convert_f64_f32(static_cast<const double*>(in_arr.data) + b, target + b, e - b,
                                                  use_stream, seen[lane]);
                else
                    conv2d_stream_copy_f32(static_cast<const float*>(in_arr.data) + b, target + b, e - b, use_stream);
            });
            if (use_stream) std::atomic_thread_fence(std::memory_order_release);
            if (is_f64) {
                for (const auto& s : seen) {
                    report.overflowed |= s.overflowed;
                    report.has_nonfinite |= s.has_nonfinite;
                    report.max_finite = std::max(report.max_finite, s.max_finite);
                    report.max_magnitude = std::max(report.max_magnitude, s.max_magnitude);
                }
            }
            batches.push_back(std::make_unique<gpu::Batch>(context));
            dispatch_rows(*batches.back(), single_in.get(), gpu_r0, gpu_r1);
            append_signal(*batches.back());
            batches.back()->commit();
        }
        // Any non-fused CPU FIR rows (wrap_top > 0 or bands == 1).
        if (hetero && (gpu_r0 > 0 || !fir_fused)) {
            const Fir2D fir2d{in_h, in_w, out_h, out_w, kh, kw, spec.start[0], spec.start[1],
                              spec.mode[0], spec.cval_real, true};
            void* const out_ptr = mutable_data(result.get());
            if (is_f64) {
                if (gpu_r0 > 0)
                    run_fir2d_fast_f64_range(fir2d, static_cast<const double*>(in_arr.data), base.weights,
                                             static_cast<double*>(out_ptr), 0, gpu_r0,
                                             report.max_finite, report.has_nonfinite, report.overflowed);
                if (!fir_fused)
                    run_fir2d_fast_f64_range(fir2d, static_cast<const double*>(in_arr.data), base.weights,
                                             static_cast<double*>(out_ptr), gpu_r1, out_h,
                                             report.max_finite, report.has_nonfinite, report.overflowed);
                report.max_magnitude = std::max(report.max_magnitude, report.max_finite);
            } else {
                if (gpu_r0 > 0)
                    run_fir2d_fast_f32_range(fir2d, static_cast<const float*>(in_arr.data), base.weights,
                                             static_cast<float*>(out_ptr), 0, gpu_r0);
                if (!fir_fused)
                    run_fir2d_fast_f32_range(fir2d, static_cast<const float*>(in_arr.data), base.weights,
                                             static_cast<float*>(out_ptr), gpu_r1, out_h);
            }
        }
    }

    if (use_flag && !batches.empty()) {
        batches.back()->wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
        __builtin_arm_dmb(0xF);
#endif
        for (size_t i = 0; i + 1 < batches.size(); ++i) batches[i]->wait_flag(flag_ptr, ticket);
    } else {
        for (auto& b : batches) b->wait();
    }

    if (is_f64) {
        if (report.has_nonfinite) return false; // fall back to dense::run_gpu for exact NaN/Inf handling
        if (const char* err = report.filter_input_range_error()) {
            out_overflow_reason = err;
            return true;
        }
        double m = std::fabs(static_cast<double>(static_cast<float>(report.max_finite)));
        constexpr double u = 0x1p-24;
        double e = u * m;
        if (has_const && std::isfinite(spec.cval_real)) {
            const double cr = std::fabs(static_cast<double>(static_cast<float>(spec.cval_real)));
            if (cr > m) m = cr;
            e = std::max(e, u * cr);
        }
        e = gain * e + static_cast<double>(nweights + 3) * u * gain * m;
        m *= gain;
        if (!std::isfinite(m + e) || m + e >= float32_overflow_threshold) {
            out_overflow_reason = "float64 dense filter gain overflowed float32; re-routed to CPU";
            return true;
        }
    }

    operation.complete();
    out_result = std::move(result);
    return true;
}
#endif

uint64_t saturating_mul(uint64_t a, uint64_t b) noexcept {
    uint64_t prod = 0;
    return sm_checked_mul(a, b, &prod) == SM_OK ? prod : UINT64_MAX;
}

uint64_t checked_full_len(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    if (sm_checked_add(a, b - 1, &out) != SM_OK)
        throw Error(SM_EOVERFLOW, "convolution output dimension overflows");
    return out;
}

uint64_t oa_step_count(uint64_t s_d, uint64_t st_d, uint64_t eff_step, uint64_t full_d) {
    if (s_d <= st_d) return 1;
    // ceil((s_d + 1) / st_d) without s_d + st_d wraparound: 1 + s_d / st_d.
    uint64_t n = 1 + s_d / st_d;
    uint64_t covered = 0;
    if (sm_checked_mul(eff_step, n, &covered) == SM_OK && covered < full_d) ++n;
    return n;
}

double lambert_wm1(double y) noexcept {
    double w;
    if (y < -0.15) {
        const double p = std::sqrt(std::max(0.0, 2.0 * (std::numbers::e * y + 1.0)));
        w = -1.0 - p;
    } else {
        const double l1 = std::log(-y);
        const double l2 = std::log(-l1);
        w = l1 - l2 + l2 / l1;
    }
    for (int iter = 0; iter < 8; ++iter) {
        const double ew = std::exp(w);
        const double f = w * ew - y;
        const double wp1 = w + 1.0;
        const double denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        const double delta = f / denom;
        w -= delta;
        if (std::fabs(delta) <= 1e-14 * std::fabs(w)) break;
    }
    return w;
}

void calc_oa_lens(uint64_t s1, uint64_t s2, bool real_last, bool is_last, const fft::Limits& limits,
                  uint64_t& out_block, uint64_t& out_overlap, uint64_t& out_step1, uint64_t& out_step2) {
    if (s1 == s2 || s1 <= 1 || s2 <= 1) {
        out_block = checked_full_len(s1, s2);
        out_overlap = 0;
        out_step1 = s1;
        out_step2 = s2;
        return;
    }
    const bool swapped = s2 > s1;
    const uint64_t big = swapped ? s2 : s1;
    const uint64_t small = swapped ? s1 : s2;
    // Overflow-free equivalent of small >= ceil(big / 2.0): small >= big - big / 2.
    if (small >= big - big / 2) {
        out_block = checked_full_len(s1, s2);
        out_overlap = 0;
        out_step1 = s1;
        out_step2 = s2;
        return;
    }
    const uint64_t overlap = small - 1;
    const double y = -1.0 / (2.0 * std::numbers::e * static_cast<double>(overlap));
    const double opt_size = -static_cast<double>(overlap) * lambert_wm1(y);
    if (!std::isfinite(opt_size) || opt_size >= static_cast<double>(big) ||
        opt_size > static_cast<double>(uint64_t{1} << 62)) {
        out_block = checked_full_len(s1, s2);
        out_overlap = 0;
        out_step1 = s1;
        out_step2 = s2;
        return;
    }
    const uint64_t target = std::max<uint64_t>(small, static_cast<uint64_t>(std::ceil(opt_size)));
    const uint64_t block_size = fft::next_fast_len(target, real_last, is_last, limits);
    if (block_size >= big || block_size < small) {
        out_block = checked_full_len(s1, s2);
        out_overlap = 0;
        out_step1 = s1;
        out_step2 = s2;
        return;
    }
    out_block = block_size;
    out_overlap = overlap;
    if (!swapped) {
        out_step1 = block_size - small + 1;
        out_step2 = small;
    } else {
        out_step1 = small;
        out_step2 = block_size - small + 1;
    }
}

uint32_t to_dense_mode(uint32_t boundary) {
    switch (boundary) {
    case SM_SIGNAL_BOUNDARY_FILL: return dense_correlate::Constant;
    case SM_SIGNAL_BOUNDARY_WRAP: return dense_correlate::Wrap;
    case SM_SIGNAL_BOUNDARY_SYMM: return dense_correlate::Reflect;
    default: throw Error(SM_EINVAL, "unknown signal boundary mode");
    }
}

void copy_kernel_weights(const sm_array& k_arr, const array::Shape& k_sh, bool correlate,
                         std::vector<uint8_t>& out_buf) {
    const uint64_t elems = k_sh.elements;
    const uint64_t esize = array::dtype_size(k_arr.dtype);
    out_buf.resize(elems * esize);
    const uint8_t* src = static_cast<const uint8_t*>(k_arr.data);
    uint8_t* dst = out_buf.data();

    if (!correlate) {
        // Convolution reverses the kernel along all axes (no conjugation).
        if (k_arr.dtype == SM_FLOAT32) {
            const auto* s = reinterpret_cast<const float*>(src);
            auto* d = reinterpret_cast<float*>(dst);
            for (uint64_t i = 0; i < elems; ++i) d[i] = s[(elems - 1) - i];
        } else if (k_arr.dtype == SM_FLOAT64) {
            const auto* s = reinterpret_cast<const double*>(src);
            auto* d = reinterpret_cast<double*>(dst);
            for (uint64_t i = 0; i < elems; ++i) d[i] = s[(elems - 1) - i];
        } else if (k_arr.dtype == SM_COMPLEX64) {
            // SM_COMPLEX64 is aligned to alignof(float) (4 bytes), not 8 bytes.
            const auto* s = reinterpret_cast<const float*>(src);
            auto* d = reinterpret_cast<float*>(dst);
            for (uint64_t i = 0; i < elems; ++i) {
                const uint64_t j = (elems - 1) - i;
                d[2 * i] = s[2 * j];
                d[2 * i + 1] = s[2 * j + 1];
            }
        } else {
            const auto* s = reinterpret_cast<const double*>(src);
            auto* d = reinterpret_cast<double*>(dst);
            for (uint64_t i = 0; i < elems; ++i) {
                const uint64_t j = (elems - 1) - i;
                d[2 * i] = s[2 * j];
                d[2 * i + 1] = s[2 * j + 1];
            }
        }
        return;
    }

    if (!array::is_complex(k_arr.dtype)) {
        std::memcpy(dst, src, elems * esize);
    } else if (k_arr.dtype == SM_COMPLEX64) {
        const auto* s = reinterpret_cast<const float*>(src);
        auto* d = reinterpret_cast<float*>(dst);
        for (uint64_t i = 0; i < elems; ++i) {
            d[2 * i] = s[2 * i];
            d[2 * i + 1] = -s[2 * i + 1];
        }
    } else {
        const auto* s = reinterpret_cast<const double*>(src);
        auto* d = reinterpret_cast<double*>(dst);
        for (uint64_t i = 0; i < elems; ++i) {
            d[2 * i] = s[2 * i];
            d[2 * i + 1] = -s[2 * i + 1];
        }
    }
}

void reverse_conj_cpu(void* data, uint64_t elements, uint32_t dtype, bool do_conj) {
    if (elements == 0) return;
    const uint64_t half = elements / 2;
    if (dtype == SM_FLOAT32) {
        auto* p = static_cast<float*>(data);
        parallel::parallel_for(half, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) std::swap(p[i], p[(elements - 1) - i]);
        });
    } else if (dtype == SM_FLOAT64) {
        auto* p = static_cast<double*>(data);
        parallel::parallel_for(half, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) std::swap(p[i], p[(elements - 1) - i]);
        });
    } else if (dtype == SM_COMPLEX64) {
        auto* p = static_cast<float*>(data);
        parallel::parallel_for(half, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                const uint64_t j = (elements - 1) - i;
                const float ar = p[2 * i], ai = p[2 * i + 1];
                const float br = p[2 * j], bi = p[2 * j + 1];
                p[2 * i] = br;
                p[2 * i + 1] = do_conj ? -bi : bi;
                p[2 * j] = ar;
                p[2 * j + 1] = do_conj ? -ai : ai;
            }
        });
        if (do_conj && (elements & 1u)) p[2 * half + 1] = -p[2 * half + 1];
    } else {
        auto* p = static_cast<double*>(data);
        parallel::parallel_for(half, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
            for (uint64_t i = b; i < e; ++i) {
                const uint64_t j = (elements - 1) - i;
                const double ar = p[2 * i], ai = p[2 * i + 1];
                const double br = p[2 * j], bi = p[2 * j + 1];
                p[2 * i] = br;
                p[2 * i + 1] = do_conj ? -bi : bi;
                p[2 * j] = ar;
                p[2 * j + 1] = do_conj ? -ai : ai;
            }
        });
        if (do_conj && (elements & 1u)) p[2 * half + 1] = -p[2 * half + 1];
    }
}

bool gpu_available(sm_context* context) {
#if defined(SM_ENABLE_METAL)
    return storage_kind(context) == SM_BUFFER_METAL;
#else
    (void)context;
    return false;
#endif
}

// Expected times in ns of the engines for direct sums on an M1 Ultra. The GPU's
// allow for tiled kernels, which take well under a picosecond per tap.
double fir_time(uint64_t taps, bool wide) { // one axis, on all cores: fir_cpu.hpp
    return 40e3 + static_cast<double>(taps) * (wide ? 0.0040 : 0.0020);
}
double dense_gpu_time(uint64_t taps, uint64_t outputs, bool wide) {
    return (wide ? 550e3 : 450e3) + static_cast<double>(outputs) * (wide ? 0.075 : 0.04) + static_cast<double>(taps) * 0.00035;
}
// Whether the CPU sums one axis in the inputs' own precision in little more
// time than the GPU takes in single precision.
bool prefer_fir(uint64_t taps, uint64_t outputs, bool wide) {
    return fir_time(taps, wide) <= (wide ? 1.5 : 1.0) * dense_gpu_time(taps, outputs, wide);
}
// More than one axis, on all cores: outputs near the ends of an axis cost a lot more.
[[maybe_unused]] double dense_cpu_time(const array::Shape& s1, const array::Shape& s2, const array::Shape& out, bool wide, bool complex) {
    double inner = 1.0;
    for (uint32_t d = 0; d < out.ndim; ++d) {
        const uint64_t n1 = s1.dims[d], n2 = s2.dims[d];
        inner *= static_cast<double>(std::min(out.dims[d], (n1 > n2 ? n1 - n2 : n2 - n1) + 1));
    }
    const double taps = static_cast<double>(std::min(s1.elements, s2.elements)), outputs = static_cast<double>(out.elements);
    const double per_inner = wide ? 0.0045 : 0.0025, per_outer = wide ? 0.05 : 0.04;
    return 60e3 + taps * (inner * per_inner + (outputs - inner) * per_outer) * (complex ? 3.0 : 1.0);
}

uint32_t choose_conv_method_impl(sm_context* context, uint32_t out_dtype, const array::Shape& s1,
                                 const array::Shape& s2, uint32_t mode, uint32_t host_threads,
                                 const sm_route_options& route_options) {
    const uint32_t ndim = s1.ndim;
    bool ok1 = true, ok2 = true;
    for (uint32_t d = 0; d < ndim; ++d) {
        if (s1.dims[d] < s2.dims[d]) ok1 = false;
        if (s2.dims[d] < s1.dims[d]) ok2 = false;
    }
    if (mode == SM_SIGNAL_VALID && !ok1 && !ok2) {
        throw Error(SM_EINVAL, "for valid mode, one input must be at least as large as the other in every dimension");
    }

    uint64_t out_elems = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        uint64_t od = 0;
        if (mode == SM_SIGNAL_FULL) od = checked_full_len(s1.dims[d], s2.dims[d]);
        else if (mode == SM_SIGNAL_SAME) od = s1.dims[d];
        else od = ok1 ? (s1.dims[d] - s2.dims[d] + 1) : (s2.dims[d] - s1.dims[d] + 1);
        out_elems = saturating_mul(out_elems, od);
    }

    // For 'same' mode, inputs cannot swap so kernel is s2; otherwise smaller input is kernel.
    const uint64_t tap_elems = (mode == SM_SIGNAL_SAME) ? s2.elements : std::min(s1.elements, s2.elements);
    const uint64_t direct_work = saturating_mul(out_elems, tap_elems);

    const bool is_c = array::is_complex(out_dtype);
    const bool is_d = array::is_double(out_dtype);
    const bool policy_gpu = !is_d || route_options.precision != SM_PRECISION_STRICT;
    const bool can_gpu = gpu_available(context) && policy_gpu && route_options.execution != SM_EXECUTION_CPU;

    // Direct cost model (ns), calibrated on M1 Ultra (applegpu_g13d, 16 P-cores):
    // - CPU: ~0.015 ns/tap-op multi-threaded real (~0.045 complex), ~0.12 ns/tap-op single-threaded.
    // - GPU: ~350 us fixed + ~0.005 ns/tap-op real (~0.010 complex).
    const double cpu_tap_ns = (direct_work >= (uint64_t{1} << 17))
                                  ? (is_c ? 0.045 : (is_d ? 0.018 : 0.014))
                                  : (is_c ? 0.30 : 0.14);
    double direct_cost_ns = 15e3 + static_cast<double>(direct_work) * cpu_tap_ns;
    if (can_gpu && direct_work >= direct_family.gpu_min_work &&
        tap_elems <= SM_DENSE_GPU_MAX_TAPS && out_elems <= INT32_MAX) {
        const double gpu_direct_ns = 350e3 + static_cast<double>(direct_work) * (is_c ? 0.010 : 0.005);
        direct_cost_ns = std::min(direct_cost_ns, gpu_direct_ns);
    }

    // FFT / OA cost model (ns):
    fft::Limits limits{};
#if defined(SM_ENABLE_METAL)
    if (can_gpu) limits = fft::device_limits();
#endif
    const FftConvPlan fft_plan = plan_fft_conv(s1, s2, out_dtype, mode, false, true, false, nullptr, 0, limits);
    if (fft_plan.axis_count == 0) return SM_SIGNAL_METHOD_DIRECT;

    double fft_cost_ns = 0.0;
    const double eff_elems = static_cast<double>(fft_plan.effective_fft_elements);
    const double log2n = std::log2(std::max(eff_elems, 2.0));
    if (can_gpu && fft_plan.effective_fft_elements >= fft_gpu_min_elements &&
        fft_plan.effective_fft_elements <= INT32_MAX) {
        // GPU FFT/OA: ~400 us fixed + ~0.6-1.5 ns/effective_element.
        const double per_elem = (is_d ? 1.3 : 0.7) * (is_c ? 1.5 : 1.0);
        fft_cost_ns = 400e3 + eff_elems * per_elem;
    } else {
        // SciPy pocketfft (threaded via set_workers for large calls).
        const uint32_t threads = std::max<uint32_t>(host_threads, 1);
        const double single_elems = static_cast<double>(fft_plan.single_fft_elements);
        const double single_log = std::log2(std::max(single_elems, 2.0));
        const double eff_threads = (fft_plan.single_fft_elements >= (uint64_t{1} << 17))
                                       ? std::min<double>(threads, 12.0)
                                       : 1.0;
        const double pocket_factor = (is_d ? 2.2 : 1.3) * (is_c ? 1.6 : 1.0);
        fft_cost_ns = 150e3 + single_elems * single_log * 0.25 * pocket_factor / eff_threads;
#if defined(__ARM_NEON)
        // Native multi-threaded double-precision CPU fused FFT / overlap-save (1-D & 2-D).
        if (is_d && ndim <= 2 && fft_plan.effective_fft_elements >= (uint64_t{1} << 16)) {
            const double native_cpu_fft_ns = 60e3 + eff_elems * (is_c ? 0.90 : 0.45);
            fft_cost_ns = std::min(fft_cost_ns, native_cpu_fft_ns);
        }
#endif
        (void)log2n;
    }

    return (fft_cost_ns < direct_cost_ns) ? SM_SIGNAL_METHOD_FFT : SM_SIGNAL_METHOD_DIRECT;
}

} // namespace

uint32_t promote_dtype(uint32_t d1, uint32_t d2) {
    (void)array::dtype_size(d1);
    (void)array::dtype_size(d2);
    if (array::is_int_or_bool(d1) || array::is_int_or_bool(d2)) {
        throw Error(SM_ENOTSUP, "signal convolution takes floating-point or complex arrays");
    }
    const bool c = array::is_complex(d1) || array::is_complex(d2);
    const bool dbl = array::is_double(d1) || array::is_double(d2);
    if (c) return dbl ? SM_COMPLEX128 : SM_COMPLEX64;
    return dbl ? SM_FLOAT64 : SM_FLOAT32;
}

FftConvPlan plan_fft_conv(const array::Shape& s1_in, const array::Shape& s2_in,
                          uint32_t out_dtype, uint32_t mode, bool correlate,
                          bool allow_oa, bool force_oa,
                          const uint32_t* axes_in, uint32_t axis_count_in,
                          const fft::Limits& limits, uint32_t center) {
    const uint32_t ndim = s1_in.ndim;
    if (ndim < 1 || ndim > SM_MAX_NDIM || s2_in.ndim != ndim) {
        throw Error(SM_EINVAL, "signal convolution inputs must have the same rank (1..8)");
    }
    if (mode > SM_SIGNAL_VALID) throw Error(SM_EINVAL, "unknown convolution mode");

    uint32_t raw_mask = 0;
    if (axis_count_in == 0) {
        raw_mask = (uint32_t{1} << ndim) - 1u;
    } else {
        if (!axes_in || axis_count_in > ndim) throw Error(SM_EINVAL, "invalid axes");
        for (uint32_t i = 0; i < axis_count_in; ++i) {
            if (axes_in[i] >= ndim) throw Error(SM_EINVAL, "axis out of range");
            if (raw_mask & (1u << axes_in[i])) throw Error(SM_EINVAL, "duplicate axis");
            raw_mask |= (1u << axes_in[i]);
        }
    }

    FftConvPlan plan;
    plan.ndim = ndim;
    plan.out_dtype = out_dtype;
    plan.is_complex = array::is_complex(out_dtype);
    plan.correlate = correlate;
    plan.raw_axis_mask = raw_mask;

    // Eliminate axes where s1[d] == 1 or s2[d] == 1 (SciPy _init_freq_conv_axes).
    for (uint32_t d = 0; d < ndim; ++d) {
        if ((raw_mask & (1u << d)) && s1_in.dims[d] != 1 && s2_in.dims[d] != 1) {
            plan.axis_mask |= (1u << d);
            plan.axes[plan.axis_count++] = d;
        } else {
            const uint64_t a = s1_in.dims[d], b = s2_in.dims[d];
            if (a != b && a != 1 && b != 1) {
                throw Error(SM_EINVAL, "incompatible non-transformed shapes for broadcasting");
            }
        }
    }

    bool ok1 = true, ok2 = true;
    for (uint32_t i = 0; i < plan.axis_count; ++i) {
        const uint32_t d = plan.axes[i];
        if (s1_in.dims[d] < s2_in.dims[d]) ok1 = false;
        if (s2_in.dims[d] < s1_in.dims[d]) ok2 = false;
    }
    if (mode == SM_SIGNAL_VALID) {
        if (!ok1 && !ok2) {
            throw Error(SM_EINVAL, "for valid mode, one input must be at least as large as the other along axes");
        }
        plan.swapped = !ok1;
    }

    plan.s1 = plan.swapped ? s2_in : s1_in;
    plan.s2 = plan.swapped ? s1_in : s2_in;

    const uint32_t last = ndim - 1;
    plan.real_last_axis = !plan.is_complex && ((plan.axis_mask & (1u << last)) != 0);

    uint64_t full_shape[SM_MAX_NDIM] = {};
    plan.out_shape.ndim = ndim;
    plan.out_shape.elements = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        const uint64_t a = plan.s1.dims[d];
        const uint64_t b = plan.s2.dims[d];
        if (plan.axis_mask & (1u << d)) {
            full_shape[d] = checked_full_len(a, b);
            if (mode == SM_SIGNAL_FULL) plan.out_shape.dims[d] = full_shape[d];
            else if (mode == SM_SIGNAL_SAME) plan.out_shape.dims[d] = a;
            else plan.out_shape.dims[d] = a - b + 1;
            plan.overlap_elements = saturating_mul(plan.overlap_elements, std::min(a, b));
        } else {
            full_shape[d] = std::max(a, b);
            plan.out_shape.dims[d] = (mode == SM_SIGNAL_SAME) ? a : full_shape[d];
        }
        if (mode == SM_SIGNAL_SAME && correlate && center == SM_SIGNAL_CENTER_2D_CORR) {
            plan.crop_start[d] = (full_shape[d] - plan.out_shape.dims[d] + 1) / 2;
        } else {
            plan.crop_start[d] = (full_shape[d] - plan.out_shape.dims[d]) / 2;
        }
        if (sm_checked_mul(plan.out_shape.elements, plan.out_shape.dims[d], &plan.out_shape.elements) != SM_OK) {
            throw Error(SM_EOVERFLOW, "output shape overflows");
        }
    }

    uint64_t single_len[SM_MAX_NDIM] = {};
    plan.single_fft_elements = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        if (plan.axis_mask & (1u << d)) {
            const bool is_last = (d == last);
            single_len[d] = fft::next_fast_len(full_shape[d], !plan.is_complex && is_last, is_last, limits);
            plan.single_fft_elements = saturating_mul(plan.single_fft_elements, single_len[d]);
        } else {
            single_len[d] = std::max(plan.s1.dims[d], plan.s2.dims[d]);
            plan.single_fft_elements = saturating_mul(plan.single_fft_elements, single_len[d]);
        }
    }

    // Evaluate OA decomposition if allowed.
    bool any_oa = false;
    uint64_t oa_block[SM_MAX_NDIM] = {}, oa_overlap[SM_MAX_NDIM] = {};
    uint64_t oa_step1[SM_MAX_NDIM] = {}, oa_step2[SM_MAX_NDIM] = {};
    uint64_t oa_n1[SM_MAX_NDIM] = {}, oa_n2[SM_MAX_NDIM] = {}, oa_nout[SM_MAX_NDIM] = {};
    uint64_t oa_total_elems = 1;

    if (allow_oa && plan.axis_count > 0) {
        for (uint32_t d = 0; d < ndim; ++d) {
            if (!(plan.axis_mask & (1u << d))) {
                oa_block[d] = std::max(plan.s1.dims[d], plan.s2.dims[d]);
                oa_step1[d] = plan.s1.dims[d];
                oa_step2[d] = plan.s2.dims[d];
                oa_n1[d] = oa_n2[d] = oa_nout[d] = 1;
                oa_total_elems = saturating_mul(oa_total_elems, oa_block[d]);
                continue;
            }
            const bool is_last = (d == last);
            uint64_t bsize = 0, ov = 0, st1 = 0, st2 = 0;
            calc_oa_lens(plan.s1.dims[d], plan.s2.dims[d], !plan.is_complex && is_last, is_last, limits,
                         bsize, ov, st1, st2);
            if (ov > 0) {
                any_oa = true;
                oa_block[d] = bsize;
                oa_overlap[d] = ov;
                oa_step1[d] = st1;
                oa_step2[d] = st2;
                const uint64_t eff_step = bsize - ov;
                oa_n1[d] = oa_step_count(plan.s1.dims[d], st1, eff_step, full_shape[d]);
                oa_n2[d] = oa_step_count(plan.s2.dims[d], st2, eff_step, full_shape[d]);
                oa_nout[d] = std::max(oa_n1[d], oa_n2[d]);
            } else {
                oa_block[d] = single_len[d];
                oa_overlap[d] = 0;
                oa_step1[d] = plan.s1.dims[d];
                oa_step2[d] = plan.s2.dims[d];
                oa_n1[d] = oa_n2[d] = oa_nout[d] = 1;
            }
            oa_total_elems = saturating_mul(oa_total_elems, saturating_mul(oa_nout[d], oa_block[d]));
        }
    }

    plan.oa_fft_elements = any_oa ? oa_total_elems : plan.single_fft_elements;
    plan.use_oa = any_oa && (force_oa || plan.oa_fft_elements < plan.single_fft_elements);
    plan.effective_fft_elements = plan.use_oa ? plan.oa_fft_elements : plan.single_fft_elements;

    for (uint32_t d = 0; d < ndim; ++d) {
        if (plan.use_oa) {
            plan.fft_len[d] = oa_block[d];
            plan.overlap[d] = oa_overlap[d];
            plan.step1[d] = oa_step1[d];
            plan.step2[d] = oa_step2[d];
            plan.nsteps1[d] = oa_n1[d];
            plan.nsteps2[d] = oa_n2[d];
            plan.nsteps_out[d] = oa_nout[d];
        } else {
            plan.fft_len[d] = single_len[d];
            plan.overlap[d] = 0;
            plan.step1[d] = plan.s1.dims[d];
            plan.step2[d] = plan.s2.dims[d];
            plan.nsteps1[d] = 1;
            plan.nsteps2[d] = 1;
            plan.nsteps_out[d] = 1;
        }
    }
    return plan;
}

} // namespace sm::detail::signal

using sm::detail::Error;
namespace array = sm::detail::array;
namespace dense = sm::detail::dense_correlate;
namespace router = sm::detail::router;
namespace sig = sm::detail::signal;

sm_status sm_signal_fftconvolve(sm_context* context, const sm_array* in1, const sm_array* in2,
                                const sm_signal_fftconv_options* options, const sm_route_options* route_options,
                                sm_array_result* out, sm_route_info* info) {
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(route_options);
        if (!options) throw Error(SM_EINVAL, "null fftconvolve options");
        if (options->struct_size != sizeof(sm_signal_fftconv_options) ||
            options->abi_version != SM_SIGNAL_ABI_VERSION)
            throw Error(SM_EINVAL, "fftconvolve options size or ABI version mismatch");
        if (options->reserved0 || options->reserved[0] || options->reserved[1])
            throw Error(SM_EINVAL, "fftconvolve options reserved fields must be zero");
        if (options->mode > SM_SIGNAL_VALID) throw Error(SM_EINVAL, "unknown convolution mode");

        const array::Shape s1 = array::checked_shape(in1);
        const array::Shape s2 = array::checked_shape(in2);
        if (s1.ndim != s2.ndim) throw Error(SM_EINVAL, "in1 and in2 must have the same dimensionality");
        if (s1.elements == 0 || s2.elements == 0) throw Error(SM_ENOTSUP, "empty signal input");

        const uint32_t out_dtype = sig::promote_dtype(in1->dtype, in2->dtype);
#if defined(SM_ENABLE_METAL)
        const sm::detail::fft::Limits limits = sm::detail::fft::device_limits();
#else
        const sm::detail::fft::Limits limits{};
#endif
        const bool allow_oa = options->overlap_add != 0;
        const sig::FftConvPlan plan = sig::plan_fft_conv(
            s1, s2, out_dtype, options->mode, options->correlate != 0,
            allow_oa, allow_oa, options->axes, options->axis_count, limits);

        // Strict double-precision FFT / overlap-add convolution on CPU performance cores.
        // Small 1-D non-OA calls stay with SciPy's threaded fallback per API/test contract.
        if (route_options->precision == SM_PRECISION_STRICT && array::is_double(out_dtype) &&
            route_options->execution == SM_EXECUTION_AUTO && plan.axis_count > 0) {
            uint64_t full_est = 1;
            for (uint32_t d = 0; d < plan.ndim; ++d) {
                const uint64_t ext = (plan.axis_mask & (1u << d)) ? (plan.s1.dims[d] + plan.s2.dims[d] - 1)
                                                                  : std::max(plan.s1.dims[d], plan.s2.dims[d]);
                full_est = sig::saturating_mul(full_est, ext);
            }
            const bool eligible = allow_oa || (plan.ndim == 2 && plan.axis_count == 2) ||
                                  full_est >= (uint64_t{1} << 20);
            if (eligible) {
                const auto problem = plan.swapped ? sig::fused::describe(*in2, *in1, plan)
                                                  : sig::fused::describe(*in1, *in2, plan);
                if (problem) {
                    uint32_t compute_dtype = out_dtype;
                    sm::detail::BufferPtr result =
                        sig::fused::run_cpu(context, *problem, INFINITY, /*exact=*/true, compute_dtype);
                    if (result) {
                        array::publish(out, std::move(result), out_dtype, plan.out_shape);
                        array::report(info, SM_EXECUTION_CPU, compute_dtype, "");
                        return;
                    }
                }
            }
            throw Error(SM_ENOTSUP, "strict precision keeps this double-precision FFT convolution on SciPy");
        }
#if defined(SM_ENABLE_METAL)
        uint32_t engine = SM_EXECUTION_GPU, compute_dtype = array::single_of(out_dtype);
        sm::detail::BufferPtr result = sig::run_fft_conv(context, *in1, *in2, plan, *route_options, engine, compute_dtype);
        array::publish(out, std::move(result), out_dtype, plan.out_shape);
        array::report(info, engine, compute_dtype, "");
#else
        throw Error(SM_ENOTSUP, "this build has no GPU engine and there is no native CPU FFT convolution");
#endif
    });
}

// The dtype SciPy's 2-D filters compute in: NumPy's promotion of two real
// dtypes, which must be a floating-point one. That includes a signed integer
// with a uint64.
static uint32_t fir_dtype(uint32_t dtype1, uint32_t dtype2) {
    const bool wide = (array::is_signed_int(dtype1) && dtype2 == SM_UINT64) ||
                      (dtype1 == SM_UINT64 && array::is_signed_int(dtype2));
    if (!array::is_real(dtype1) || !array::is_real(dtype2) ||
        !(wide || array::is_float(dtype1) || array::is_float(dtype2)))
        throw Error(SM_ENOTSUP, "strict FIR requires real inputs and a floating-point result");
    const auto fits_single = [](uint32_t dtype) {
        return dtype == SM_FLOAT32 || (array::is_int_or_bool(dtype) && array::dtype_size(dtype) <= 2);
    };
    return fits_single(dtype1) && fits_single(dtype2) ? SM_FLOAT32 : SM_FLOAT64;
}

static sm_status signal_convolve(sm_context* context, const sm_array* in1, const sm_array* in2,
                                const sm_signal_conv_options* options, const sm_route_options* route_options,
                                sm_array_result* out, sm_route_info* info, bool scipy_fir) {
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(route_options);
        if (!options) throw Error(SM_EINVAL, "null signal conv options");
        if (options->struct_size != sizeof(sm_signal_conv_options) ||
            options->abi_version != SM_SIGNAL_ABI_VERSION)
            throw Error(SM_EINVAL, "signal conv options size or ABI version mismatch");
        if (options->reserved[0] || options->reserved[1])
            throw Error(SM_EINVAL, "signal conv options reserved fields must be zero");
        if (options->mode > SM_SIGNAL_VALID) throw Error(SM_EINVAL, "unknown convolution mode");
        if (options->method > SM_SIGNAL_METHOD_FFT) throw Error(SM_EINVAL, "unknown convolution method");
        if (options->boundary > SM_SIGNAL_BOUNDARY_SYMM) throw Error(SM_EINVAL, "unknown boundary mode");
        if (options->center > SM_SIGNAL_CENTER_2D_CORR) throw Error(SM_EINVAL, "unknown same-mode center");

        const array::Shape s1 = array::checked_shape(in1);
        const array::Shape s2 = array::checked_shape(in2);
        if (s1.ndim != s2.ndim) throw Error(SM_EINVAL, "in1 and in2 must have the same dimensionality");
        if (s1.elements == 0 || s2.elements == 0) throw Error(SM_ENOTSUP, "empty signal input");

        const uint32_t ndim = s1.ndim;
        const uint32_t out_dtype =
            scipy_fir ? fir_dtype(in1->dtype, in2->dtype) : sig::promote_dtype(in1->dtype, in2->dtype);
        if (scipy_fir &&
            (ndim != 2 || options->center != SM_SIGNAL_CENTER_2D_CORR || options->method != SM_SIGNAL_METHOD_DIRECT ||
             route_options->precision != SM_PRECISION_STRICT ||
             route_options->execution == SM_EXECUTION_GPU)) {
            throw Error(SM_ENOTSUP, "strict FIR requires direct CPU execution for 2-D inputs");
        }

        if (options->boundary == SM_SIGNAL_BOUNDARY_FILL && !array::is_complex(out_dtype) &&
            options->fillvalue_imag != 0.0) {
            throw Error(SM_EINVAL, "real convolution cannot use a complex fillvalue");
        }
        const bool has_custom_boundary =
            options->boundary != SM_SIGNAL_BOUNDARY_FILL ||
            options->fillvalue_real != 0.0 || options->fillvalue_imag != 0.0;
        if (has_custom_boundary && options->method == SM_SIGNAL_METHOD_FFT) {
            throw Error(SM_EINVAL, "FFT method requires zero-fill boundary");
        }

        // Validate all-dimension dominance for VALID mode ahead of method dispatch
        // (for both Metal and CPU-only builds, and both FFT and direct methods).
        bool ok1 = true, ok2 = true;
        for (uint32_t d = 0; d < ndim; ++d) {
            if (s1.dims[d] < s2.dims[d]) ok1 = false;
            if (s2.dims[d] < s1.dims[d]) ok2 = false;
        }
        if (options->mode == SM_SIGNAL_VALID && !ok1 && !ok2) {
            throw Error(SM_EINVAL, "for valid mode, one input must be at least as large as the other in every dimension");
        }

        uint32_t method = options->method;
        if (method == SM_SIGNAL_METHOD_AUTO) {
            if (has_custom_boundary) {
                method = SM_SIGNAL_METHOD_DIRECT;
            } else {
                method = sig::choose_conv_method_impl(context, out_dtype, s1, s2, options->mode,
                                                      options->host_threads, *route_options);
            }
        }

#if defined(SM_ENABLE_METAL)
        // SM_SIGNAL_METHOD_AUTO leaves the engine open: where direct sums were
        // chosen, a transform may still be faster. It has to be as exact as the
        // sums would be, and finite: in a transform one NaN spreads everywhere.
        if (options->method == SM_SIGNAL_METHOD_AUTO && method == SM_SIGNAL_METHOD_DIRECT && !has_custom_boundary &&
            route_options->execution == SM_EXECUTION_AUTO && route_options->precision != SM_PRECISION_STRICT) {
            const sig::FftConvPlan plan = sig::plan_fft_conv(
                s1, s2, out_dtype, options->mode, options->correlate != 0,
                /*allow_oa=*/true, /*force_oa=*/false, nullptr, 0, sm::detail::fft::device_limits(), options->center);
            const bool wide = array::is_double(out_dtype), complex = array::is_complex(out_dtype);
            const bool same = options->mode == SM_SIGNAL_SAME; // where in2 is the kernel even if it is larger
            const uint64_t taps = sig::saturating_mul(plan.out_shape.elements, same ? s2.elements : std::min(s1.elements, s2.elements));
            const bool on_gpu = router::decide(context, sig::direct_family, *route_options, out_dtype, taps).engine == SM_EXECUTION_GPU;
            const bool fir = ndim == 1 && !complex && in1->dtype == in2->dtype && !(same && s1.elements < s2.elements);
            double limit = on_gpu ? sig::dense_gpu_time(taps, plan.out_shape.elements, wide)
                                  : sig::dense_cpu_time(s1, s2, plan.out_shape, wide, complex) / 1.15;
            if (fir) limit = on_gpu ? std::min(limit, sig::fir_time(taps, wide)) : sig::fir_time(taps, wide) / 1.15;
            uint32_t engine = 0, compute_dtype = 0;
            sm::detail::BufferPtr result = sig::run_fft_conv_within(
                context, *in1, *in2, plan, limit, wide && !on_gpu, engine, compute_dtype);
            if (result) {
                array::publish(out, std::move(result), out_dtype, plan.out_shape);
                array::report(info, engine, compute_dtype, "");
                if (info) info->reserved[0] = SM_SIGNAL_ROUTE_FFT;
                return;
            }
        }
#endif

        if (method == SM_SIGNAL_METHOD_FFT) {
            if (route_options->precision == SM_PRECISION_STRICT && array::is_double(out_dtype) &&
                route_options->execution != SM_EXECUTION_GPU) {
#if defined(SM_ENABLE_METAL)
                const sm::detail::fft::Limits limits = sm::detail::fft::device_limits();
#else
                const sm::detail::fft::Limits limits{};
#endif
                const bool allow_oa = (options->method == SM_SIGNAL_METHOD_AUTO);
                const sig::FftConvPlan plan = sig::plan_fft_conv(
                    s1, s2, out_dtype, options->mode, options->correlate != 0,
                    allow_oa, /*force_oa=*/false, nullptr, 0, limits, options->center);
                if (plan.axis_count == 0) {
                    throw Error(SM_ENOTSUP, "no axes to transform with FFT; SciPy is used");
                }
                const auto problem = plan.swapped ? sig::fused::describe(*in2, *in1, plan)
                                                  : sig::fused::describe(*in1, *in2, plan);
                if (problem) {
                    uint32_t compute_dtype = out_dtype;
                    sm::detail::BufferPtr result =
                        sig::fused::run_cpu(context, *problem, INFINITY, /*exact=*/true, compute_dtype);
                    if (result) {
                        array::publish(out, std::move(result), out_dtype, plan.out_shape);
                        array::report(info, SM_EXECUTION_CPU, compute_dtype, "");
                        if (info) info->reserved[0] = SM_SIGNAL_ROUTE_FFT;
                        return;
                    }
                }
                throw Error(SM_ENOTSUP, "strict double-precision FFT convolution delegates to SciPy");
            }
#if defined(SM_ENABLE_METAL)
            const sm::detail::fft::Limits limits = sm::detail::fft::device_limits();
            const bool allow_oa = (options->method == SM_SIGNAL_METHOD_AUTO);
            sig::FftConvPlan plan = sig::plan_fft_conv(
                s1, s2, out_dtype, options->mode, options->correlate != 0,
                allow_oa, /*force_oa=*/false, nullptr, 0, limits, options->center);
            if (plan.axis_count == 0) {
                throw Error(SM_ENOTSUP, "no axes to transform with FFT; SciPy is used");
            }
            uint32_t engine = SM_EXECUTION_GPU, compute_dtype = array::single_of(out_dtype);
            uint32_t nf_flags = 0;
            sm::detail::BufferPtr result = sig::run_fft_conv(
                context, *in1, *in2, plan, *route_options, engine, compute_dtype, &nf_flags);
            if (nf_flags != 0 && plan.use_oa) {
                // SciPy convolve/correlate(..., method='auto') routes to single-FFT,
                // propagating NaN/Inf across the full output rather than isolating to an OA block.
                result.reset();
                plan = sig::plan_fft_conv(
                    s1, s2, out_dtype, options->mode, options->correlate != 0,
                    /*allow_oa=*/false, /*force_oa=*/false, nullptr, 0, limits, options->center);
                nf_flags = 0;
                result = sig::run_fft_conv(
                    context, *in1, *in2, plan, *route_options, engine, compute_dtype, &nf_flags);
            }
            const bool out_nonfinite = (nf_flags & 4u) != 0;
            array::publish(out, std::move(result), out_dtype, plan.out_shape);
            array::report(info, engine, compute_dtype, "");
            if (info) {
                info->reserved[0] = SM_SIGNAL_ROUTE_FFT | (out_nonfinite ? SM_SIGNAL_ROUTE_NONFINITE : 0ull);
            }
            return;
#else
            throw Error(SM_ENOTSUP, "this build has no GPU engine and there is no native CPU FFT convolution");
#endif
        }

        // Direct path via shared dense_correlate primitive.
        bool swap = false;
        if (options->mode == SM_SIGNAL_VALID) {
            swap = !ok1;
        } else if (options->center == SM_SIGNAL_CENTER_ND && options->mode == SM_SIGNAL_FULL &&
                   !has_custom_boundary && s2.elements > s1.elements) {
            swap = true;
        }

        const sm_array& in_arr = swap ? *in2 : *in1;
        const sm_array& k_arr = swap ? *in1 : *in2;
        const array::Shape& in_sh = swap ? s2 : s1;
        const array::Shape& k_sh = swap ? s1 : s2;
        const bool rev_conj_out = swap && (options->correlate != 0);

        array::Shape out_shape;
        out_shape.ndim = ndim;
        out_shape.elements = 1;

        dense::StencilSpec spec;
        spec.in_shape = in_sh;
        spec.in_dtype = in_arr.dtype;
        spec.out_dtype = out_dtype;
        spec.set_mode(sig::to_dense_mode(options->boundary));
        spec.cval_real = options->fillvalue_real;
        spec.cval_imag = options->fillvalue_imag;
        spec.cpu_accum = dense::AccumMode::InputDtype;
        spec.prune_zeros = false; // preserve 0.0 * NaN = NaN per SciPy _correlate_nd.cc
        // SciPy 1-D convolve/correlate (full, valid, and same when len(in1) >= len(in2))
        // dispatches to np.convolve/np.correlate, summing only in-bounds overlapping pairs
        // without computing 0.0 * out_of_bounds_in2.
        spec.omit_oob = (ndim == 1) && !has_custom_boundary &&
                        options->center == SM_SIGNAL_CENTER_ND &&
                        (options->mode == SM_SIGNAL_FULL ||
                         (options->mode == SM_SIGNAL_SAME && s1.dims[0] >= s2.dims[0]));
        spec.weights_dtype = k_arr.dtype;

        for (uint32_t d = 0; d < ndim; ++d) {
            if (k_sh.dims[d] > UINT32_MAX) {
                throw Error(SM_ENOTSUP, "kernel dimension exceeds 32 bits");
            }
            spec.wshape[d] = static_cast<uint32_t>(k_sh.dims[d]);
            if (options->mode == SM_SIGNAL_FULL) {
                out_shape.dims[d] = sig::checked_full_len(in_sh.dims[d], k_sh.dims[d]);
                spec.start[d] = -static_cast<int64_t>(k_sh.dims[d] - 1);
            } else if (options->mode == SM_SIGNAL_VALID) {
                out_shape.dims[d] = in_sh.dims[d] - k_sh.dims[d] + 1;
                spec.start[d] = 0;
            } else {
                out_shape.dims[d] = in_sh.dims[d];
                if (options->correlate != 0 && options->center == SM_SIGNAL_CENTER_2D_CORR) {
                    spec.start[d] = -static_cast<int64_t>((k_sh.dims[d] - 1) / 2);
                } else {
                    spec.start[d] = -static_cast<int64_t>(k_sh.dims[d] / 2);
                }
            }
            if (sm_checked_mul(out_shape.elements, out_shape.dims[d], &out_shape.elements) != SM_OK) {
                throw Error(SM_EOVERFLOW, "output element count overflows");
            }
        }
        spec.out_shape = out_shape;

        if (scipy_fir) {
            spec.weights = k_arr.data;
            sm::detail::BufferPtr result = dense::run_scipy_fir(context, spec, in_arr.data, options->correlate != 0);
            if (rev_conj_out)
                sig::reverse_conj_cpu(sm::detail::mutable_data(result.get()), out_shape.elements, out_dtype, false);
            array::publish(out, std::move(result), out_dtype, out_shape);
            array::report(info, SM_EXECUTION_CPU, out_dtype, "verified SciPy arm64 FIR accumulation order");
            return;
        }

        std::vector<uint8_t> weight_buf;
        sig::copy_kernel_weights(k_arr, k_sh, options->correlate != 0, weight_buf);
        spec.weights = weight_buf.data();

#if defined(__aarch64__) && defined(__ARM_NEON)
        // Small/medium float32 2-D direct convolution on CPU beats GPU launch overhead.
        if (ndim == 2 && !rev_conj_out && route_options->execution == SM_EXECUTION_AUTO &&
            route_options->precision != SM_PRECISION_STRICT &&
            out_dtype == SM_FLOAT32 && in_arr.dtype == SM_FLOAT32 && k_arr.dtype == SM_FLOAT32 &&
            k_sh.dims[0] <= 9 && k_sh.dims[1] <= 9 &&
            out_shape.elements >= (uint64_t{1} << 15) && out_shape.elements <= (uint64_t{1} << 20)) {
            const sig::Fir2D fir2d{
                static_cast<int64_t>(in_sh.dims[0]), static_cast<int64_t>(in_sh.dims[1]),
                static_cast<int64_t>(out_shape.dims[0]), static_cast<int64_t>(out_shape.dims[1]),
                static_cast<int64_t>(k_sh.dims[0]), static_cast<int64_t>(k_sh.dims[1]),
                spec.start[0], spec.start[1], spec.mode[0], spec.cval_real, true};
            sm::detail::BufferPtr result = array::allocate(context, out_shape.elements * sizeof(float));
            sig::run_fir2d_fast_f32(fir2d, static_cast<const float*>(in_arr.data),
                                    reinterpret_cast<const float*>(weight_buf.data()),
                                    reinterpret_cast<float*>(sm::detail::mutable_data(result.get())));
            array::publish(out, std::move(result), out_dtype, out_shape);
            array::report(info, SM_EXECUTION_CPU, SM_FLOAT32, "");
            return;
        }
#endif

#if defined(SM_ENABLE_METAL)
        // Fast GPU / Heterogeneous GPU+CPU tiled 2-D direct engine for real
        // float32/float64 convolutions with kh, kw <= 9.
        if (ndim == 2 && !rev_conj_out && sig::gpu_available(context) &&
            route_options->execution != SM_EXECUTION_CPU &&
            route_options->precision != SM_PRECISION_STRICT &&
            in_arr.dtype == out_dtype && k_arr.dtype == out_dtype &&
            (out_dtype == SM_FLOAT32 || out_dtype == SM_FLOAT64) &&
            k_sh.dims[0] <= SM_SIGNAL_CONV2D_MAX_K && k_sh.dims[1] <= SM_SIGNAL_CONV2D_MAX_K &&
            (route_options->execution == SM_EXECUTION_GPU ||
             sig::saturating_mul(out_shape.elements, k_sh.elements) >= (uint64_t{1} << 22))) {
            sm::detail::BufferPtr fast_res;
            std::string overflow_reason;
            if (sig::try_run_conv2d_gpu_hetero(context, spec, in_arr, weight_buf.data(), *route_options,
                                               fast_res, overflow_reason)) {
                if (fast_res) {
                    array::publish(out, std::move(fast_res), out_dtype, out_shape);
                    array::report(info, SM_EXECUTION_GPU, SM_FLOAT32, "");
                    return;
                }
                if (route_options->execution != SM_EXECUTION_AUTO) {
                    throw Error(SM_ENOTSUP, overflow_reason.empty()
                                                ? "values exceed single-precision range; forced GPU cannot fall back to CPU"
                                                : overflow_reason);
                }
                const dense::TapTable taps = dense::build_taps(spec);
                fast_res = dense::run_cpu(context, spec, taps, in_arr.data);
                array::publish(out, std::move(fast_res), out_dtype, out_shape);
                array::report(info, SM_EXECUTION_CPU, out_dtype, overflow_reason.c_str());
                return;
            }
        }
#endif

        // One axis, one real dtype, only samples that exist: an engine of its own.
        const bool fir_applies = ndim == 1 && (out_dtype == SM_FLOAT32 || out_dtype == SM_FLOAT64) &&
                                 in_arr.dtype == out_dtype && k_arr.dtype == out_dtype && !has_custom_boundary &&
                                 (spec.omit_oob || options->mode == SM_SIGNAL_VALID);
        const auto run_fir = [&] {
            const sig::Fir fir{static_cast<int64_t>(in_sh.dims[0]), static_cast<int64_t>(k_sh.dims[0]), spec.start[0],
                               static_cast<int64_t>(out_shape.dims[0])};
            sm::detail::BufferPtr result = array::allocate(context, out_shape.elements * array::dtype_size(out_dtype));
            void* target = sm::detail::mutable_data(result.get());
            if (out_dtype == SM_FLOAT32) {
                sig::run_fir(fir, static_cast<const float*>(in_arr.data), reinterpret_cast<const float*>(weight_buf.data()),
                             static_cast<float*>(target));
            } else {
                sig::run_fir(fir, static_cast<const double*>(in_arr.data), reinterpret_cast<const double*>(weight_buf.data()),
                             static_cast<double*>(target));
            }
            return result;
        };
        if (fir_applies) {
            const uint64_t work = sig::saturating_mul(out_shape.elements, k_sh.elements);
            const router::Decision usual = router::decide(context, sig::direct_family, *route_options, out_dtype, work);
            const bool faster = route_options->execution == SM_EXECUTION_AUTO && route_options->precision != SM_PRECISION_STRICT &&
                                sig::prefer_fir(work, out_shape.elements, out_dtype == SM_FLOAT64);
            if (usual.engine == SM_EXECUTION_CPU || faster) {
                sm::detail::BufferPtr result = run_fir();
                if (rev_conj_out) sig::reverse_conj_cpu(sm::detail::mutable_data(result.get()), out_shape.elements, out_dtype, true);
                array::publish(out, std::move(result), out_dtype, out_shape);
                array::report(info, SM_EXECUTION_CPU, out_dtype,
                              usual.engine == SM_EXECUTION_CPU ? "" : "one real axis: the CPU filter is faster than the GPU");
                return;
            }
        }
        const dense::TapTable taps = dense::build_taps(spec);
        // If complex output with real input, GPU path converts real input -> complex64;
        // CPU path also needs complex input if fillvalue has non-zero imaginary part.
        const bool real_in_complex_out = array::is_complex(out_dtype) && !array::is_complex(in_arr.dtype);
        std::vector<uint8_t> promoted_in_buf;
        sm_array cpu_in_arr = in_arr;
        if (options->boundary == SM_SIGNAL_BOUNDARY_FILL && real_in_complex_out && options->fillvalue_imag != 0.0) {
            const uint32_t target_in_dtype = array::is_double(in_arr.dtype) ? SM_COMPLEX128 : SM_COMPLEX64;
            promoted_in_buf.resize(in_sh.elements * array::dtype_size(target_in_dtype));
            if (in_arr.dtype == SM_FLOAT32) {
                const auto* src = static_cast<const float*>(in_arr.data);
                auto* dst = reinterpret_cast<float*>(promoted_in_buf.data());
                for (uint64_t i = 0; i < in_sh.elements; ++i) {
                    dst[2 * i] = src[i];
                    dst[2 * i + 1] = 0.0f;
                }
            } else {
                const auto* src = static_cast<const double*>(in_arr.data);
                auto* dst = reinterpret_cast<double*>(promoted_in_buf.data());
                for (uint64_t i = 0; i < in_sh.elements; ++i) {
                    dst[2 * i] = src[i];
                    dst[2 * i + 1] = 0.0;
                }
            }
            cpu_in_arr.dtype = target_in_dtype;
            cpu_in_arr.data = promoted_in_buf.data();
            spec.in_dtype = target_in_dtype;
        }
        dense::StencilSpec gpu_spec = spec;
        if (real_in_complex_out) gpu_spec.in_dtype = SM_COMPLEX64;

        sm_route_options route = *route_options;
        if (!dense::gpu_supports(gpu_spec, taps)) {
            if (route.execution == SM_EXECUTION_GPU)
                throw Error(SM_ENOTSUP, "the array or kernel is too large for the direct GPU engine");
            route.execution = SM_EXECUTION_CPU;
        }
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_AUTO &&
            array::is_double(out_dtype)) {
            route.execution = SM_EXECUTION_CPU;
        }

        const uint64_t work = sig::saturating_mul(out_shape.elements, std::max<uint64_t>(1, taps.taps.size()));
        const router::Decision decision = router::decide(context, sig::direct_family, route, out_dtype, work);

        const auto run_dense_cpu = [&] { return fir_applies ? run_fir() : dense::run_cpu(context, spec, taps, cpu_in_arr.data); };

        sm::detail::BufferPtr result;
        uint32_t engine = decision.engine;
        const bool cpu_uses_f32 = (spec.in_dtype == SM_FLOAT32 || spec.in_dtype == SM_COMPLEX64) &&
                                  (out_dtype == SM_FLOAT32 || out_dtype == SM_COMPLEX64);
        uint32_t compute_dtype = cpu_uses_f32 ? out_dtype : (array::is_complex(out_dtype) ? SM_COMPLEX128 : SM_FLOAT64);
        std::string reason;

        if (decision.engine == SM_EXECUTION_GPU) {
#if defined(SM_ENABLE_METAL)
            const bool allow_fallback = route_options->execution == SM_EXECUTION_AUTO;
            bool has_nonfinite_tap = false;
            if (spec.omit_oob) {
                for (const dense::Tap& t : taps.taps) {
                    if (!std::isfinite(t.weight_re_f32) ||
                        (taps.is_complex_weights && !std::isfinite(t.weight_im_f32))) {
                        has_nonfinite_tap = true;
                        break;
                    }
                }
            }
            if (spec.omit_oob && has_nonfinite_tap) {
                reason = "signal direct convolution with non-finite kernel omits out-of-bounds taps; re-routed to CPU";
                if (!allow_fallback) throw Error(SM_ENOTSUP, reason);
                engine = SM_EXECUTION_CPU;
                result = run_dense_cpu();
                if (rev_conj_out) sig::reverse_conj_cpu(sm::detail::mutable_data(result.get()), out_shape.elements, out_dtype, true);
            } else {
            // Check mixed-dtype (float32 input * float64 kernel) overflow before GPU dispatch.
            bool mixed_overflow = false;
            if (!array::is_double(in_arr.dtype) && array::is_double(out_dtype)) {
                const bool has_fill = (options->boundary == SM_SIGNAL_BOUNDARY_FILL);
                const bool in_is_complex = array::is_complex(in_arr.dtype);
                const bool cval_is_complex = array::is_complex(gpu_spec.in_dtype);
                if (taps.weights_overflow_f32 ||
                    (has_fill && (sig::overflows_float32(spec.cval_real) ||
                                  (cval_is_complex && sig::overflows_float32(spec.cval_imag))))) {
                    mixed_overflow = true;
                } else {
                    double max_in = 0.0;
                    const float* p = static_cast<const float*>(in_arr.data);
                    const uint64_t nscal = in_sh.elements * (in_is_complex ? 2 : 1);
                    for (uint64_t i = 0; i < nscal; ++i) {
                        const double v = std::fabs(static_cast<double>(p[i]));
                        if (std::isfinite(v) && v > max_in) max_in = v;
                    }
                    if (has_fill && std::isfinite(spec.cval_real))
                        max_in = std::max(max_in, std::fabs(static_cast<double>(static_cast<float>(spec.cval_real))));
                    if (has_fill && cval_is_complex && std::isfinite(spec.cval_imag))
                        max_in = std::max(max_in, std::fabs(static_cast<double>(static_cast<float>(spec.cval_imag))));
                    double gain = 0.0;
                    for (const dense::Tap& t : taps.taps) {
                        const double ar = std::fabs(static_cast<double>(t.weight_re_f32));
                        if (std::isfinite(ar)) gain += ar;
                        if (taps.is_complex_weights) {
                            const double ai = std::fabs(static_cast<double>(t.weight_im_f32));
                            if (std::isfinite(ai)) gain += ai;
                        }
                    }
                    constexpr double u = 0x1p-24;
                    const double e = gain * u * max_in + static_cast<double>(taps.taps.size() + 3) * u * gain * max_in;
                    const double bound = max_in * gain + e;
                    if (!std::isfinite(bound) || bound >= sig::float32_overflow_threshold) {
                        mixed_overflow = true;
                    }
                }
                if (mixed_overflow) {
                    reason = "mixed-precision direct filter gain overflowed float32; re-routed to CPU";
                }
            }

            if (mixed_overflow) {
                if (!allow_fallback) throw Error(SM_ENOTSUP, reason);
                engine = SM_EXECUTION_CPU;
                result = run_dense_cpu();
                if (rev_conj_out) sig::reverse_conj_cpu(sm::detail::mutable_data(result.get()), out_shape.elements, out_dtype, true);
            } else if (!real_in_complex_out && !rev_conj_out) {
                result = dense::run_gpu(context, spec, taps, in_arr, allow_fallback, reason);
                if (result) {
                    compute_dtype = array::single_of(out_dtype);
                } else {
                    engine = SM_EXECUTION_CPU;
                    result = run_dense_cpu();
                }
            } else {
                // Handle real-input+complex-kernel or swapped-correlate rev+conj in one gpu::Batch.
                sm::detail::BufferPtr single_in;
                array::ConvertReport report;
                const bool in_is_double = array::is_double(in_arr.dtype);
                if (!real_in_complex_out) {
                    single_in = array::load_single(context, in_arr, in_sh, in_is_double ? &report : nullptr);
                } else {
                    sm::detail::BufferPtr tmp_real =
                        array::load_single(context, in_arr, in_sh, in_is_double ? &report : nullptr);
                    single_in = array::allocate(context, in_sh.elements * 2 * sizeof(float));
                    const float* rptr = reinterpret_cast<const float*>(sm::detail::read(tmp_real.get(), context).data);
                    float* cptr = reinterpret_cast<float*>(sm::detail::mutable_data(single_in.get()));
                    sm::detail::parallel::parallel_for(in_sh.elements, uint64_t{1} << 17, [&](unsigned, uint64_t b, uint64_t e) {
                        for (uint64_t i = b; i < e; ++i) {
                            cptr[2 * i] = rptr[i];
                            cptr[2 * i + 1] = 0.0f;
                        }
                    });
                }

                // A5 range checks.
                bool overflowed = taps.weights_overflow_f32 || (in_is_double && report.overflowed);
                if (!overflowed && options->boundary == SM_SIGNAL_BOUNDARY_FILL &&
                    (sig::overflows_float32(spec.cval_real) ||
                     (array::is_complex(gpu_spec.in_dtype) && sig::overflows_float32(spec.cval_imag)))) {
                    overflowed = true;
                }
                if (!overflowed && (in_is_double || array::is_double(out_dtype))) {
                    double m = in_is_double ? std::fabs(static_cast<double>(static_cast<float>(report.max_finite))) : 0.0;
                    if (!in_is_double) {
                        const float* p = reinterpret_cast<const float*>(sm::detail::read(single_in.get(), context).data);
                        const uint64_t nscal = in_sh.elements * (array::is_complex(gpu_spec.in_dtype) ? 2 : 1);
                        for (uint64_t i = 0; i < nscal; ++i) {
                            const double v = std::fabs(static_cast<double>(p[i]));
                            if (std::isfinite(v) && v > m) m = v;
                        }
                    }
                    if (options->boundary == SM_SIGNAL_BOUNDARY_FILL && std::isfinite(spec.cval_real))
                        m = std::max(m, std::fabs(static_cast<double>(static_cast<float>(spec.cval_real))));
                    if (options->boundary == SM_SIGNAL_BOUNDARY_FILL && array::is_complex(gpu_spec.in_dtype) &&
                        std::isfinite(spec.cval_imag))
                        m = std::max(m, std::fabs(static_cast<double>(static_cast<float>(spec.cval_imag))));
                    double gain = 0.0;
                    for (const dense::Tap& t : taps.taps) {
                        const double ar = std::fabs(static_cast<double>(t.weight_re_f32));
                        if (std::isfinite(ar)) gain += ar;
                        if (taps.is_complex_weights) {
                            const double ai = std::fabs(static_cast<double>(t.weight_im_f32));
                            if (std::isfinite(ai)) gain += ai;
                        }
                    }
                    constexpr double u = 0x1p-24;
                    const double e = gain * u * m + static_cast<double>(taps.taps.size() + 3) * u * gain * m;
                    const double bound = m * gain + e;
                    if (!std::isfinite(bound) || bound >= sig::float32_overflow_threshold) overflowed = true;
                }

                if (overflowed) {
                    reason = "float64 values exceed single-precision range; re-routed to CPU";
                    if (!allow_fallback) throw Error(SM_ENOTSUP, reason);
                    single_in.reset();
                    engine = SM_EXECUTION_CPU;
                    result = run_dense_cpu();
                    if (rev_conj_out)
                        sig::reverse_conj_cpu(sm::detail::mutable_data(result.get()), out_shape.elements, out_dtype, true);
                } else {
                    sm::detail::GpuOperationScope operation(context, true);
                    sm::detail::gpu::Batch batch(context);
                    const uint64_t out_bytes = out_shape.elements * array::dtype_size(out_dtype);
                    if (!rev_conj_out) {
                        result = array::allocate(context, out_bytes);
                        sm::detail::BufferPtr tap_buf =
                            dense::encode_gpu(context, batch, gpu_spec, taps, single_in.get(), result.get());
                        batch.commit_and_wait();
                        operation.complete();
                    } else {
                        sm::detail::BufferPtr tmp = array::allocate(context, out_bytes);
                        result = array::allocate(context, out_bytes);
                        sm::detail::BufferPtr tap_buf =
                            dense::encode_gpu(context, batch, gpu_spec, taps, single_in.get(), tmp.get());
                        SMSignalRevConjParams rp{};
                        rp.elements = static_cast<sm_u32>(out_shape.elements);
                        rp.conj = array::is_complex(out_dtype) ? 1u : 0u;
                        const char* rkernel = out_dtype == SM_FLOAT32 ? "sm_signal_rev_conj_f32"
                                              : out_dtype == SM_FLOAT64 ? "sm_signal_rev_conj_f64"
                                              : out_dtype == SM_COMPLEX64 ? "sm_signal_rev_conj_c64"
                                              : "sm_signal_rev_conj_c128";
                        batch.dispatch(rkernel, rp,
                                       {sm::detail::gpu::bind(tmp.get(), context),
                                        sm::detail::gpu::bind(result.get(), context)},
                                       (out_shape.elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS);
                        batch.commit_and_wait();
                        operation.complete();
                    }
                    compute_dtype = array::single_of(out_dtype);
                }
            }
            }
#else
            throw Error(SM_ENOTSUP, "GPU execution needs a Metal build");
#endif
        } else {
            result = run_dense_cpu();
            if (rev_conj_out) {
                sig::reverse_conj_cpu(sm::detail::mutable_data(result.get()), out_shape.elements, out_dtype, true);
            }
        }
        array::publish(out, std::move(result), out_dtype, out_shape);
        array::report(info, engine, compute_dtype, reason.c_str());
    });
}

sm_status sm_signal_convolve(sm_context* context, const sm_array* in1, const sm_array* in2,
                             const sm_signal_conv_options* options, const sm_route_options* route_options,
                             sm_array_result* out, sm_route_info* info) {
    return signal_convolve(context, in1, in2, options, route_options, out, info, false);
}

sm_status sm_signal_convolve_scipy_fir(sm_context* context, const sm_array* in1, const sm_array* in2,
                                       const sm_signal_conv_options* options, const sm_route_options* route_options,
                                       sm_array_result* out, sm_route_info* info) {
    return signal_convolve(context, in1, in2, options, route_options, out, info, true);
}

sm_status sm_signal_choose_conv_method(sm_context* context, uint32_t dtype1, uint32_t ndim1, const uint64_t* shape1,
                                       uint32_t dtype2, uint32_t ndim2, const uint64_t* shape2, uint32_t mode,
                                       uint32_t host_threads, const sm_route_options* route_options,
                                       uint32_t* out_method) {
    return sm::detail::api(context, [&] {
        if (!out_method) throw Error(SM_EINVAL, "null out_method");
        array::check_options(route_options);
        if (mode > SM_SIGNAL_VALID) throw Error(SM_EINVAL, "unknown convolution mode");
        if (ndim1 < 1 || ndim1 > SM_MAX_NDIM || ndim1 != ndim2 || !shape1 || !shape2)
            throw Error(SM_EINVAL, "signal inputs must have matching rank 1..8");
        const uint32_t out_dtype = sig::promote_dtype(dtype1, dtype2);

        array::Shape s1, s2;
        s1.ndim = ndim1;
        s2.ndim = ndim2;
        s1.elements = 1;
        s2.elements = 1;
        for (uint32_t d = 0; d < ndim1; ++d) {
            s1.dims[d] = shape1[d];
            s2.dims[d] = shape2[d];
            if (sm_checked_mul(s1.elements, shape1[d], &s1.elements) != SM_OK ||
                sm_checked_mul(s2.elements, shape2[d], &s2.elements) != SM_OK) {
                throw Error(SM_EOVERFLOW, "array element count overflows");
            }
        }
        if (s1.elements == 0 || s2.elements == 0) throw Error(SM_ENOTSUP, "empty signal input");
        *out_method = sig::choose_conv_method_impl(context, out_dtype, s1, s2, mode, host_threads, *route_options);
    });
}
