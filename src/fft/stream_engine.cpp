#include "stream_engine.hpp"
#include "core/array.hpp"
#include "runtime/metal_compute.hpp"
#include "runtime/rendezvous.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sm::detail::fft::stream {
namespace {
// ---- Pipelines ---------------------------------------------------------------
gpu::Specialization specialization(const Pass& pass) {
    gpu::Specialization result;
    const uint32_t values[] = {pass.radix[0], pass.radix[1], pass.radix[2],  pass.radix[3], pass.a,    pass.b,
                               pass.threads,  pass.in_kind,  pass.out_kind, pass.flags,    pass.prior};
    for (uint32_t i = 0; i < std::size(values); ++i) {
        result.key += std::to_string(values[i]);
        result.key += ' ';
        result.constants.push_back(gpu::Constant::of(i, values[i]));
    }
    return result;
}

struct Pipeline {
    MTL::ComputePipelineState* state = nullptr;
    uint32_t threads = 1;
};
Pipeline resolve(Pass pass) {
    // Which kind a process uses never changes, so programs need not remember it.
    const std::string family = gpu::rendezvous_available() ? "sm_fft_shared_" : "sm_fft_";
    const std::string kernel = family + (pass.split ? "split" : (pass.exact ? "exact_" : "pass_") + std::to_string(pass.elements));
    for (;;) {
        const gpu::Specialization constants = specialization(pass);
        MTL::ComputePipelineState* state = gpu::resolve_pipeline(kernel.c_str(), &constants);
        const uint32_t granted = static_cast<uint32_t>(state->maxTotalThreadsPerThreadgroup());
        if (pass.threads <= granted) return {state, pass.threads};
        // Any number of threads computes the same: they share out the butterflies.
        if (pass.split) throw Error(SM_ENOTSUP, "this Metal device's threadgroup capacity is too small for the kernel");
        pass.threads = granted;
    }
}
} // namespace

struct Program {
    Request request;
    std::shared_ptr<const Plan> plan;
    std::vector<std::vector<Pipeline>> bands;
    std::vector<Pipeline> rest;
};
const std::shared_ptr<const Plan>& plan_of(const Program& program) { return program.plan; }

namespace {
std::shared_ptr<const Program> make_program(const Request& request, const Limits& limits, const Tuning* tuning,
                                            const std::function<Exact()>& passes) {
    auto result = std::make_shared<Program>();
    result->request = request;
    if (request.exact) {
        const Exact exact = passes ? passes() : Exact{};
        if (!exact.empty()) result->plan = build(request, limits, tuning, &exact);
    } else {
        result->plan = build(request, limits, tuning);
    }
    if (!result->plan) return result;
    // Building a pipeline takes tens of milliseconds, so build them side by side.
    std::vector<std::pair<const Pass*, Pipeline*>> jobs;
    result->bands.resize(result->plan->bands.size());
    for (size_t i = 0; i < result->bands.size(); ++i) {
        const std::vector<Pass>& passes = result->plan->bands[i].passes;
        result->bands[i].resize(passes.size());
        for (size_t j = 0; j < passes.size(); ++j) jobs.emplace_back(&passes[j], &result->bands[i][j]);
    }
    result->rest.resize(result->plan->rest.size());
    for (size_t j = 0; j < result->rest.size(); ++j) jobs.emplace_back(&result->plan->rest[j], &result->rest[j]);
    std::vector<std::string> keys;
    std::vector<size_t> distinct, owner(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        const Pass& pass = *jobs[i].first;
        std::string key = std::to_string(pass.elements) + (pass.split ? "s " : pass.exact ? "e " : " ") + specialization(pass).key;
        const auto found = std::find(keys.begin(), keys.end(), key);
        owner[i] = static_cast<size_t>(found - keys.begin());
        if (found == keys.end()) {
            keys.push_back(std::move(key));
            distinct.push_back(i);
        }
    }
    std::atomic<size_t> next{0};
    std::vector<Pipeline> built(distinct.size());
    const unsigned builders = static_cast<unsigned>(std::clamp<size_t>(distinct.size(), 1, parallel::hardware_lanes()));
    parallel::run_lanes(builders, [&](unsigned) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < distinct.size();) built[i] = resolve(*jobs[distinct[i]].first);
    });
    for (size_t i = 0; i < jobs.size(); ++i) *jobs[i].second = built[owner[i]];
    return result;
}
} // namespace

std::shared_ptr<const Program> program(const Request& request, const Limits& limits, const Tuning* tuning,
                                       const std::function<Exact()>& passes) {
    if (tuning) {
        std::shared_ptr<const Program> made = make_program(request, limits, tuning, passes);
        return made->plan ? made : nullptr;
    }
    // Most recently used first. Requests that are not covered are remembered too.
    static std::mutex mutex;
    static std::list<std::shared_ptr<const Program>> cache;
    constexpr size_t capacity = 128;
    {
        std::lock_guard lock(mutex);
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if ((*it)->request == request) {
                cache.splice(cache.begin(), cache, it);
                return cache.front()->plan ? cache.front() : nullptr;
            }
        }
    }
    std::shared_ptr<const Program> made = make_program(request, limits, nullptr, passes);
    std::lock_guard lock(mutex);
    cache.push_front(made);
    if (cache.size() > capacity) cache.pop_back();
    return made->plan ? made : nullptr;
}

namespace {
// ---- Loading -----------------------------------------------------------------
// Narrows and returns the largest magnitude among the results. NaN is larger
// than everything.
float narrow(const double* __restrict__ in, float* __restrict__ out, uint64_t count, float peak) {
    float32x4_t peaks[4] = {vdupq_n_f32(peak), vdupq_n_f32(peak), vdupq_n_f32(peak), vdupq_n_f32(peak)};
    uint64_t i = 0;
    for (; i + 16 <= count; i += 16) {
        for (int lane = 0; lane < 4; ++lane) {
            const float64x2x2_t two = vld1q_f64_x2(in + i + 4 * lane);
            const float32x4_t values = vcvt_high_f32_f64(vcvt_f32_f64(two.val[0]), two.val[1]);
            vst1q_f32(out + i + 4 * lane, values);
            peaks[lane] = vmaxq_f32(peaks[lane], vabsq_f32(values));
        }
    }
    float result = vmaxvq_f32(vmaxq_f32(vmaxq_f32(peaks[0], peaks[1]), vmaxq_f32(peaks[2], peaks[3])));
    for (; i < count; ++i) {
        out[i] = static_cast<float>(in[i]);
        const float magnitude = std::fabs(out[i]);
        if (!(magnitude <= result)) result = std::isnan(result) ? result : magnitude;
    }
    return result;
}
float narrow_to_complex(const double* __restrict__ in, float* __restrict__ out, uint64_t count, float peak) {
    for (uint64_t i = 0; i < count; ++i) {
        const float value = static_cast<float>(in[i]), magnitude = std::fabs(value);
        out[2 * i] = value;
        out[2 * i + 1] = 0.0f;
        if (!(magnitude <= peak)) peak = std::isnan(peak) ? peak : magnitude;
    }
    return peak;
}

class Loader {
public:
    Loader(const Load& load, const Source& source, float* device) : load_(load), source_(source), device_(device) {
        scalars_ = source.complex_points ? 2 : 1;
        dense_ = load.overlap == 0 && source.have == source.used && source.used == load.row * scalars_;
    }

    // Copies the staged points [first, last), counted row by row.
    float copy(uint64_t first, uint64_t last, float peak) const {
        while (first < last) {
            const Span span = span_at(first, last);
            peak = copy_points(span, peak);
            first += span.count;
        }
        return peak;
    }

    // Asks for the lines a later copy(first, last) begins with. The hardware's
    // prefetchers need a few misses to notice every short piece.
    void prefetch(uint64_t first, uint64_t last) const {
        const Span span = span_at(first, last);
        const uint64_t scalar_bytes = source_.wide ? 8 : 4;
        const char* from = static_cast<const char*>(source_.data) + source_of(span) * scalar_bytes;
        const char* to = reinterpret_cast<const char*>(device_ + 2 * span.offset);
        for (uint64_t at = 0; at < span.count * scalars_ * scalar_bytes; at += 128) __builtin_prefetch(from + at, 0, 2);
        for (uint64_t at = 0; at < span.count * 8; at += 128) __builtin_prefetch(to + at, 1, 2);
    }

    // Exact magnitudes, for the inputs whose narrowed ones leave a doubt.
    bool within(double floor, double ceiling, uint64_t rows) const {
        const double* in = static_cast<const double*>(source_.data);
        double peak = 0.0;
        for (uint64_t row = 0; row < rows; ++row, in += source_.have) {
            for (uint64_t i = 0; i < source_.used; ++i) {
                const double magnitude = std::fabs(in[i]);
                if (!(magnitude <= ceiling)) return false;
                peak = std::max(peak, magnitude);
            }
        }
        return peak == 0.0 || peak >= floor;
    }

private:
    // Points that are neighbours on both sides.
    struct Span {
        uint64_t row = 0, point = 0; // in the caller's rows; row 0 counts on if they are dense
        uint64_t count = 0, extra = 0;
        uint64_t offset = 0;         // in the staging buffer
    };
    Span span_at(uint64_t first, uint64_t last) const {
        const uint64_t within = first % load_.run;
        Span span;
        span.point = first;
        span.count = std::min(load_.run - within, last - first);
        if (!dense_) {
            span.row = first / load_.row;
            span.point = first % load_.row;
            span.count = std::min(span.count, load_.row - span.point);
            if (within + span.count == load_.run) span.extra = load_.overlap;
        }
        span.offset = within;
        uint64_t rest = first / load_.run;
        for (size_t i = load_.levels.size(); i-- > 0;) {
            span.offset += rest % load_.levels[i].count * load_.levels[i].stride;
            rest /= load_.levels[i].count;
        }
        return span;
    }
    uint64_t source_of(const Span& span) const { return (dense_ ? 0 : span.row * source_.have) + span.point * scalars_; }

    float copy_points(const Span& span, float peak) const {
        const uint64_t from = source_of(span), wanted = (span.count + span.extra) * scalars_;
        const uint64_t left = dense_ ? wanted : source_.used > span.point * scalars_ ? source_.used - span.point * scalars_ : 0;
        const uint64_t present = std::min(wanted, left);
        float* out = device_ + 2 * span.offset;
        if (source_.wide) {
            const double* in = static_cast<const double*>(source_.data) + from;
            peak = scalars_ == 2 ? narrow(in, out, present, peak) : narrow_to_complex(in, out, present, peak);
        } else {
            const float* in = static_cast<const float*>(source_.data) + from;
            if (scalars_ == 2) {
                std::memcpy(out, in, present * sizeof(float));
            } else {
                for (uint64_t i = 0; i < present; ++i) {
                    out[2 * i] = in[i];
                    out[2 * i + 1] = 0.0f;
                }
            }
        }
        if (present < wanted) std::memset(out + present * (2 / scalars_), 0, (wanted - present) * (2 / scalars_) * sizeof(float));
        return peak;
    }

    const Load& load_;
    const Source& source_;
    float* device_;
    uint64_t scalars_;
    bool dense_;
};

// Loads band after band on the performance cores; first() runs before the
// first lane joins in, ready(i) once band i is complete, on whichever core
// finished it. Returns the largest magnitude of a narrowed input.
template<class First, class Ready>
float load_bands(const Loader& loader, const Plan& plan, uint64_t point_bytes, First&& first, Ready&& ready) {
    const Load& load = plan.load;
    const uint64_t total = load.outer * load.extent * load.inner;
    constexpr uint64_t lane_bytes = 192 << 10, task_bytes = 192 << 10;
    constexpr uint64_t short_piece = 512; // points
    // The GPU's driver needs a core as well: with all of them loading, the
    // command buffer starts 50-80 us later. The memory's bandwidth is the limit anyway.
    const unsigned cores = parallel::hardware_lanes();
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(total * point_bytes / lane_bytes, 1, cores - cores / 8));
    const uint64_t task = std::max<uint64_t>(1, lanes == 1 ? total : task_bytes / point_bytes);

    struct Work {
        uint64_t piece = 0;    // points of a contiguous piece
        uint64_t points = 0;
        uint64_t first_task = 0;
    };
    std::vector<Work> work(plan.bands.size());
    std::vector<std::atomic<uint64_t>> open(plan.bands.size());
    uint64_t tasks = 0;
    for (size_t i = 0; i < work.size(); ++i) {
        work[i].piece = (plan.bands[i].end - plan.bands[i].begin) * load.inner;
        work[i].points = work[i].piece * load.outer;
        work[i].first_task = tasks;
        const uint64_t count = (work[i].points + task - 1) / task;
        open[i].store(count, std::memory_order_relaxed);
        tasks += count;
    }
    std::atomic<uint64_t> next{0};
    struct alignas(128) Peak {
        float value = 0.0f;
    } peaks[parallel::max_lanes];
    parallel::run_lanes(lanes, [&](unsigned lane) {
        if (lane == 0) first();
        size_t band = 0;
        for (uint64_t index; (index = next.fetch_add(1, std::memory_order_relaxed)) < tasks;) {
            while (band + 1 < work.size() && index >= work[band + 1].first_task) ++band;
            const Work& w = work[band];
            uint64_t at = (index - w.first_task) * task;
            const uint64_t stop = std::min(at + task, w.points);
            while (at < stop) {
                const uint64_t piece = at / w.piece, within = at % w.piece;
                const uint64_t count = std::min(w.piece - within, stop - at);
                const uint64_t start = (piece * load.extent + plan.bands[band].begin) * load.inner;
                if (w.piece <= short_piece && piece + 1 < load.outer) {
                    const uint64_t following = start + load.extent * load.inner;
                    loader.prefetch(following, following + w.piece);
                }
                peaks[lane].value = loader.copy(start + within, start + within + count, peaks[lane].value);
                at += count;
            }
            if (open[band].fetch_sub(1, std::memory_order_acq_rel) == 1) ready(static_cast<uint32_t>(band));
        }
    });
    float peak = 0.0f;
    for (const Peak& each : peaks) {
        if (!(each.value <= peak)) peak = std::isnan(peak) ? peak : each.value;
    }
    return peak;
}

// ---- Exact plans -------------------------------------------------------------
// The roots of unity that exact passes read (sm_fft_exact_roots), computed on
// first use.
MTL::Buffer* exact_roots(sm_context* context) {
    static std::mutex mutex;
    static MTL::Buffer* roots = nullptr;
    std::lock_guard lock(mutex);
    if (roots) return roots;
    constexpr uint32_t entries = 2 * SM_FFT_ROOTS, threads = 256;
    MTL::Buffer* made = shared_device()->device->newBuffer(NS::UInteger{2} * entries * 8, MTL::ResourceStorageModeShared);
    if (!made) throw Error(SM_EOOM, "the table of FFT twiddle factors does not fit in memory");
    try {
        gpu::Batch batch(context);
        const gpu::IndexedBuffer bound[] = {{0, {made, 0, nullptr}}};
        batch.dispatch_indexed(gpu::resolve_pipeline("sm_fft_exact_roots"), bound, 1, nullptr, 0, {{entries / threads, 1, 1}, {threads, 1, 1}});
        batch.commit_and_wait();
    } catch (...) {
        made->release();
        throw;
    }
    return roots = made;
}

// The factor an exact plan's passes multiply by, and the axis whose last pass
// does (-1: the call's last pass), as the older engine has them (encode in
// gpu_engine.cpp): the last axis whose plan can, but not a factor above one
// ahead of a division, which could overflow.
struct ExactScale {
    float factor = 1.0f;
    int32_t axis = -1;
};
ExactScale exact_scale(const Exact& axes, double scale) {
    double applied = 1.0;
    for (const ExactAxis& axis : axes) {
        if (axis.divides) applied /= static_cast<double>(axis.length);
    }
    ExactScale result;
    result.factor = static_cast<float>(scale / applied);
    if (result.factor == 1.0f) return result;
    const bool amplifies = std::fabs(result.factor) > 1.0f;
    bool later_divides = false;
    for (size_t i = axes.size(); i-- > 0;) {
        if (axes[i].takes_scale && !(amplifies && later_divides)) {
            result.axis = static_cast<int32_t>(i);
            break;
        }
        if (axes[i].divides) later_divides = true;
    }
    return result;
}
} // namespace

BufferPtr run(sm_context* context, const Program& program, const Source& source, double scale, double floor,
              double ceiling, Profile* profile) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](Clock::time_point start) -> uint64_t {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    };
    const Plan& plan = *program.plan;
    const bool wide = program.request.wide;
    trace_mark("allocate");
    const Clock::time_point entered = Clock::now();
    BufferPtr buffers[3];
    buffers[static_cast<size_t>(Slot::staging)] = array::allocate(context, plan.staging_points * 8);
    if (plan.scratch_points) buffers[static_cast<size_t>(Slot::scratch)] = array::allocate(context, plan.scratch_points * 8);
    buffers[static_cast<size_t>(Slot::result)] = array::allocate(context, plan.result_points * (wide ? 16 : 8));
    gpu::Binding bindings[3];
    for (size_t i = 0; i < 3; ++i) {
        if (!buffers[i]) continue;
        bindings[i] = gpu::bind(buffers[i].get(), context);
        bindings[i].offset = device_view(buffers[i].get(), context).offset;
    }
    if (profile) {
        profile->alloc_in_ns = elapsed_ns(entered);
        profile->narrowed = source.wide;
    }

    // A double result takes the scale's power of two in its exponent, which
    // keeps results exact that single precision could not hold.
    int exponent = 0;
    double factor = scale;
    if (wide) {
        factor = 2.0 * std::frexp(scale, &exponent);
        --exponent;
    }
    const ExactScale exact = program.request.exact ? exact_scale(plan.axes, scale) : ExactScale{};
    const gpu::Binding roots{program.request.exact ? exact_roots(context) : nullptr, 0, nullptr};
    const auto encode = [&](gpu::Batch& batch, const std::vector<Pass>& passes, const std::vector<Pipeline>& pipelines) {
        for (size_t i = 0; i < passes.size(); ++i) {
            const Pass& pass = passes[i];
            MSFFTPassParams params = pass.params;
            if (pass.exact) {
                if (exact.axis < 0 ? pass.last : pass.ends == exact.axis) params.scale = exact.factor;
            } else if (pass.last) {
                params.scale = static_cast<float>(factor);
                params.exponent = exponent;
            }
            const gpu::IndexedBuffer bound[] = {{0, bindings[static_cast<size_t>(pass.source)]},
                                                {1, bindings[static_cast<size_t>(pass.target)]},
                                                {3, roots}};
            const gpu::IndexedBytes bytes[] = {{2, &params, sizeof(params)}};
            gpu::Grid grid;
            std::copy(std::begin(pass.groups), std::end(pass.groups), std::begin(grid.groups));
            grid.threads[0] = pipelines[i].threads;
            batch.dispatch_indexed(pipelines[i].state, bound, pass.exact ? 3 : 2, bytes, 1, grid);
        }
    };
    const Loader loader(plan.load, source, reinterpret_cast<float*>(mutable_data(buffers[0].get())));
    const auto check = [&](float peak) {
        if (!source.wide) return;
        const bool doubtful = peak == 0.0f || peak == static_cast<float>(floor) || peak == static_cast<float>(ceiling);
        const bool fits = doubtful ? loader.within(floor, ceiling, plan.load.rows)
                                   : peak >= static_cast<float>(floor) && peak <= static_cast<float>(ceiling);
        if (!fits) throw Error(SM_ENOTSUP, "the input's magnitudes do not fit single precision; SciPy's FFT is used");
    };
    const uint64_t point_bytes = (source.wide ? 8 : 4) * (source.complex_points ? 2 : 1);

    if (gpu::rendezvous_available()) {
        gpu::Batch batch(context);
        gpu::Rendezvous meeting(context, batch, static_cast<uint32_t>(plan.bands.size()));
        const auto submit = [&] {
            for (size_t i = 0; i < plan.bands.size(); ++i) {
                meeting.encode_gate(static_cast<uint32_t>(i));
                encode(batch, plan.bands[i].passes, program.bands[i]);
            }
            encode(batch, plan.rest, program.rest);
            meeting.encode_done();
            batch.commit();
            if (profile) profile->encode_ns = elapsed_ns(entered);
        };
        // The GPU takes 0.1 ms to start, so it goes first. A long load does
        // not wait for the encoding, though.
        constexpr uint64_t long_load_bytes = uint64_t{32} << 20;
        const bool together = plan.load.rows * source.used * (source.wide ? 8 : 4) >= long_load_bytes;
        if (!together) submit();
        const float peak = load_bands(
            loader, plan, point_bytes, [&] { if (together) submit(); }, [&](uint32_t band) { meeting.open(band); });
        trace_mark("loaded");
        const Clock::time_point loaded = Clock::now();
        if (profile) profile->copy_in_ns = elapsed_ns(entered);
        check(peak);
        const bool complete = meeting.finish();
        if (profile) profile->wait_overhead_ns = elapsed_ns(loaded);
        if (complete) return std::move(buffers[static_cast<size_t>(Slot::result)]);
    }

    // Without gates, or after one expired. Bands are complete in any order; a
    // command buffer takes the leading ones whenever another fifth of the input
    // is among them. What needs all of the input comes last.
    gpu::doorbell();
    const size_t bands = plan.bands.size();
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after the buffers they bind: destroyed first, waiting
    std::mutex order;
    std::vector<char> loaded(bands, 0);
    size_t leading = 0, sent = 0;
    const auto send = [&] {
        auto batch = std::make_unique<gpu::Batch>(context);
        for (; sent < leading; ++sent) encode(*batch, plan.bands[sent].passes, program.bands[sent]);
        if (leading == bands) encode(*batch, plan.rest, program.rest);
        batches.push_back(std::move(batch));
        batches.back()->commit();
    };
    const float peak = load_bands(loader, plan, point_bytes, [] {}, [&](uint32_t band) {
        std::lock_guard lock(order);
        loaded[band] = 1;
        while (leading < bands && loaded[leading]) ++leading;
        if (leading > sent && (leading == bands || leading * 5 / bands > sent * 5 / bands)) send();
    });
    trace_mark("loaded");
    check(peak);
    for (const auto& batch : batches) batch->wait();
    return std::move(buffers[static_cast<size_t>(Slot::result)]);
}
} // namespace sm::detail::fft::stream
