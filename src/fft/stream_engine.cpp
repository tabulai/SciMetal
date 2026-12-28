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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>

namespace sm::detail::fft::stream {
namespace {
// ---- Pipelines ---------------------------------------------------------------
gpu::Specialization specialization(const Pass& pass) {
    gpu::Specialization result;
    const uint32_t values[] = {pass.radix[0], pass.radix[1], pass.radix[2], pass.radix[3], pass.a,    pass.b,
                               pass.threads,  pass.in_kind,  pass.out_kind, pass.flags};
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
    const std::string kernel = family + (pass.split ? "split" : "pass_" + std::to_string(pass.elements));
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
const Plan& plan_of(const Program& program) { return *program.plan; }

namespace {
std::shared_ptr<const Program> make_program(const Request& request, const Limits& limits, const Tuning* tuning) {
    auto result = std::make_shared<Program>();
    result->request = request;
    result->plan = build(request, limits, tuning);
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
        std::string key = std::to_string(pass.elements) + (pass.split ? "s " : " ") + specialization(pass).key;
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

std::shared_ptr<const Program> program(const Request& request, const Limits& limits, const Tuning* tuning) {
    if (tuning) {
        std::shared_ptr<const Program> made = make_program(request, limits, tuning);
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
    std::shared_ptr<const Program> made = make_program(request, limits, nullptr);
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

// Loads band after band on the performance cores; ready(i) runs once band i is
// complete, on whichever core finished it.
template<class Ready>
float load_bands(const Loader& loader, const Plan& plan, uint64_t point_bytes, Ready&& ready) {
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
        size_t band = 0;
        for (uint64_t index; (index = next.fetch_add(1, std::memory_order_relaxed)) < tasks;) {
            while (band + 1 < work.size() && index >= work[band + 1].first_task) ++band;
            const Work& w = work[band];
            uint64_t at = (index - w.first_task) * task;
            const uint64_t stop = std::min(at + task, w.points);
            while (at < stop) {
                const uint64_t piece = at / w.piece, within = at % w.piece;
                const uint64_t count = std::min(w.piece - within, stop - at);
                const uint64_t first = (piece * load.extent + plan.bands[band].begin) * load.inner + within;
                if (w.piece <= short_piece && piece + 1 < load.outer) {
                    const uint64_t next_piece = first - within + load.extent * load.inner;
                    loader.prefetch(next_piece, next_piece + w.piece);
                }
                peaks[lane].value = loader.copy(first, first + count, peaks[lane].value);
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
    if (profile) profile->alloc_in_ns = elapsed_ns(entered);

    trace_mark("allocated");
    // A double result takes the scale's power of two in its exponent, which
    // keeps results exact that single precision could not hold.
    int exponent = 0;
    double factor = scale;
    if (wide) {
        factor = 2.0 * std::frexp(scale, &exponent);
        --exponent;
    }
    const auto encode = [&](gpu::Batch& batch, const Pass& pass, const Pipeline& pipeline) {
        MSFFTPassParams params = pass.params;
        if (pass.last) {
            params.scale = static_cast<float>(factor);
            params.exponent = exponent;
        }
        const gpu::IndexedBuffer bound[] = {{0, bindings[static_cast<size_t>(pass.source)]},
                                            {1, bindings[static_cast<size_t>(pass.target)]}};
        const gpu::IndexedBytes bytes[] = {{2, &params, sizeof(params)}};
        gpu::Grid grid;
        std::copy(std::begin(pass.groups), std::end(pass.groups), std::begin(grid.groups));
        grid.threads[0] = pipeline.threads;
        batch.dispatch_indexed(pipeline.state, bound, 2, bytes, 1, grid);
    };
    const auto check = [&](const Loader& loader, float peak) {
        if (!source.wide) return;
        const bool doubtful = peak == 0.0f || peak == static_cast<float>(floor) || peak == static_cast<float>(ceiling);
        const bool fits = doubtful ? loader.within(floor, ceiling, plan.load.rows)
                                   : peak >= static_cast<float>(floor) && peak <= static_cast<float>(ceiling);
        if (!fits) throw Error(SM_ENOTSUP, "the input's magnitudes do not fit single precision; SciPy's FFT is used");
    };
    const Loader loader(plan.load, source, reinterpret_cast<float*>(mutable_data(buffers[0].get())));
    const uint64_t point_bytes = (source.wide ? 8 : 4) * (source.complex_points ? 2 : 1);
    if (profile) profile->narrowed = source.wide;

    if (std::getenv("SCIMETAL_FFT_PASSES")) { // TEMPORARY: one command buffer per pass
        const float peak = load_bands(loader, plan, point_bytes, [](uint32_t) {});
        check(loader, peak);
        std::fprintf(stderr, "plan %s; predicted %.0f us; staging %llu scratch %llu\n", plan.description.c_str(), plan.predicted_ns / 1e3,
                     (unsigned long long)plan.staging_points, (unsigned long long)plan.scratch_points);
        const auto one = [&](const Pass& pass, const Pipeline& pipeline, const char* where, size_t index) {
            gpu::Batch batch(context);
            encode(batch, pass, pipeline);
            gpu::Batch::Timing timing;
            batch.commit_and_wait(&timing);
            const MSFFTPassParams& p = pass.params;
            std::fprintf(stderr, "  %s%zu %s %ux%ux%ux%u a%u b%u T%u/%u e%u in%u out%u f%u %d>%d groups %ux%ux%u step %u>%u: %.1f us\n", where, index,
                         pass.split ? "split" : "pass", pass.radix[0], pass.radix[1], pass.radix[2], pass.radix[3], pass.a, pass.b, pipeline.threads,
                         (unsigned)pipeline.state->maxTotalThreadsPerThreadgroup(), pass.elements, pass.in_kind, pass.out_kind, pass.flags, (int)pass.source, (int)pass.target,
                         pass.groups[0], pass.groups[1], pass.groups[2], p.in_step, p.out_step, timing.gpu_ns / 1e3);
        };
        for (size_t i = 0; i < plan.bands.size(); ++i)
            for (size_t j = 0; j < plan.bands[i].passes.size(); ++j) one(plan.bands[i].passes[j], program.bands[i][j], "band", i);
        for (size_t j = 0; j < plan.rest.size(); ++j) one(plan.rest[j], program.rest[j], "rest", j);
        return std::move(buffers[static_cast<size_t>(Slot::result)]);
    }

    if (gpu::rendezvous_available()) {
        gpu::Batch batch(context);
        trace_mark("batch");
        const uint32_t gates = static_cast<uint32_t>(plan.bands.size());
        static const bool watch = std::getenv("SCIMETAL_FFT_WATCH"); // TEMPORARY
        uint32_t total = gates + static_cast<uint32_t>(plan.rest.size()), mark = gates;
        for (const Band& b : plan.bands) total += static_cast<uint32_t>(b.passes.size());
        gpu::Rendezvous meeting(context, batch, watch ? total : gates);
        std::vector<std::string> names;
        std::vector<double> times(total), opened(gates);
        const auto since = [&] { return static_cast<double>(elapsed_ns(entered)) / 1e3; };
        const auto encoded = [&](const std::string& name) {
            if (!watch) return;
            meeting.encode_mark(mark++);
            names.push_back(name);
        };
        std::atomic<bool> committed{false};
        std::thread watcher;
        if (watch) watcher = std::thread([&] {
            while (!committed.load()) {}
            for (uint32_t i = gates; i < total; ++i) {
                while (!meeting.marked(i)) {}
                times[i] = since();
            }
        });
        trace_mark("meeting");
        const auto submit = [&] {
            trace_mark("lanes");
            for (uint32_t i = 0; i < gates; ++i) {
                meeting.encode_gate(i);
                for (size_t j = 0; j < plan.bands[i].passes.size(); ++j) {
                    encode(batch, plan.bands[i].passes[j], program.bands[i][j]);
                    encoded("band" + std::to_string(i) + "." + std::to_string(j));
                }
            }
            for (size_t j = 0; j < plan.rest.size(); ++j) {
                encode(batch, plan.rest[j], program.rest[j]);
                encoded("rest" + std::to_string(j));
            }
            committed = true;
            meeting.encode_done();
            trace_mark("encoded");
            batch.commit();
            trace_mark("committed");
            if (profile) profile->encode_ns = elapsed_ns(entered);
        };
        submit();
        const float peak = load_bands(loader, plan, point_bytes, [&](uint32_t band) { meeting.open(band); opened[band] = since(); trace_mark("band"); });
        trace_mark("loaded");
        const Clock::time_point loaded = Clock::now();
        if (profile) profile->copy_in_ns = elapsed_ns(entered);
        check(loader, peak);
        const bool complete = meeting.finish();
        if (watch) {
            const double finished = since();
            watcher.join();
            std::fprintf(stderr, "W load");
            for (double t : opened) std::fprintf(stderr, " %.0f", t);
            for (uint32_t i = gates; i < total; ++i) std::fprintf(stderr, " | %s %.0f", names[i - gates].c_str(), times[i]);
            std::fprintf(stderr, " | finished %.0f\n", finished);
        }
        trace_mark("finished");
        if (profile) profile->wait_overhead_ns = elapsed_ns(loaded);
        if (complete) return std::move(buffers[static_cast<size_t>(Slot::result)]);
    }

    // Bands complete in any order; whenever enough of the leading ones have, a
    // command buffer takes them. What needs all of the input comes last.
    gpu::doorbell();
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after the buffers they bind: destroyed first, waiting
    std::mutex order;
    std::vector<char> loaded(plan.bands.size(), 0);
    size_t leading = 0, sent = 0;
    static const std::vector<double> schedule = [] {
        std::vector<double> parts;
        const char* text = std::getenv("SM_FFT_PARTS");
        for (const char* at = text ? text : "0.2,0.4,0.6,0.8"; *at;) {
            char* end = nullptr;
            parts.push_back(std::strtod(at, &end));
            if (end == at) break;
            at = *end ? end + 1 : end;
        }
        return parts;
    }();
    size_t step = 0;
    const auto commit = [&] {
        auto batch = std::make_unique<gpu::Batch>(context);
        for (; sent < leading; ++sent)
            for (size_t j = 0; j < plan.bands[sent].passes.size(); ++j) encode(*batch, plan.bands[sent].passes[j], program.bands[sent][j]);
        if (leading == loaded.size())
            for (size_t j = 0; j < plan.rest.size(); ++j) encode(*batch, plan.rest[j], program.rest[j]);
        batches.push_back(std::move(batch));
        batches.back()->commit();
        trace_mark("part");
    };
    const float peak = load_bands(loader, plan, point_bytes, [&](uint32_t band) {
        std::lock_guard lock(order);
        loaded[band] = 1;
        while (leading < loaded.size() && loaded[leading]) ++leading;
        const bool last = leading == loaded.size();
        const double share = static_cast<double>(leading) / static_cast<double>(loaded.size());
        if (last ? sent < leading : step < schedule.size() && share >= schedule[step]) {
            while (step < schedule.size() && share >= schedule[step]) ++step;
            commit();
        }
    });
    trace_mark("loaded");
    check(loader, peak);
    for (const auto& batch : batches) batch->wait();
    trace_mark("finished");
    return std::move(buffers[static_cast<size_t>(Slot::result)]);
}
} // namespace sm::detail::fft::stream
