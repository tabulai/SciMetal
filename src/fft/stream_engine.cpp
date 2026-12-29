#include "stream_engine.hpp"
#include "core/array.hpp"
#include "kernels/sm_kernels.h"
#include "runtime/metal_compute.hpp"
#include "runtime/rendezvous.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <arm_neon.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <numbers>
#include <string>
#include <unordered_map>
#include <vector>

namespace sm::detail::fft::stream {
namespace {
bool metal_validation_active() noexcept {
    static const bool active = []() noexcept {
        for (const char* name : {"MTL_SHADER_VALIDATION", "MTL_DEBUG_LAYER"}) {
            const char* val = std::getenv(name);
            if (val && *val && std::strcmp(val, "0") != 0) return true;
        }
        return false;
    }();
    return active;
}

uint64_t uptime_ns() noexcept { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// ---- Single-CB MTL::SharedEvent streaming queue ------------------------------
// Uses official documented Metal MTLSharedEvent encodeWait/encodeSignalEvent
// so one command buffer overlaps CPU band loading with GPU band compute, and
// returns as soon as the GPU signals completion via signaledValue().
struct StreamQueue {
    std::shared_ptr<DeviceOwner> device;
    MTL::CommandQueue* queue = nullptr;
    std::mutex mutex;
    struct EventSlot {
        MTL::SharedEvent* event = nullptr;
        uint64_t counter = 0;
    };
    std::vector<EventSlot> free_events;

    ~StreamQueue() {
        if (::getpid() != metal_process) return;
        for (auto& slot : free_events) {
            if (slot.event) slot.event->release();
        }
        if (queue) queue->release();
    }
};

StreamQueue& stream_queue() {
    require_original_process();
    static StreamQueue* const instance = [] {
        AutoreleasePool pool;
        auto q = std::make_unique<StreamQueue>();
        q->device = shared_device();
        q->queue = q->device->device->newCommandQueue();
        if (!q->queue) throw Error(SM_EBACKEND, "Metal FFT command queue creation failed");
        return q.release();
    }();
    return *instance;
}

struct EventLease {
    StreamQueue* owner = nullptr;
    StreamQueue::EventSlot slot{};
    bool active = false;

    explicit EventLease(StreamQueue& q) : owner(&q) {
        {
            std::lock_guard lock(q.mutex);
            if (!q.free_events.empty()) {
                slot = q.free_events.back();
                q.free_events.pop_back();
                active = true;
                return;
            }
        }
        AutoreleasePool pool;
        slot.event = q.device->device->newSharedEvent();
        if (!slot.event) throw Error(SM_EBACKEND, "Metal FFT shared event creation failed");
        slot.counter = 0;
        active = true;
    }
    ~EventLease() noexcept {
        if (!active || !owner || ::getpid() != metal_process) return;
        try {
            std::lock_guard lock(owner->mutex);
            owner->free_events.push_back(slot);
        } catch (...) {
            if (slot.event) slot.event->release();
        }
    }
    EventLease(const EventLease&) = delete;
    EventLease& operator=(const EventLease&) = delete;
};

struct StreamCommandGuard {
    MTL::CommandBuffer* cmd = nullptr;
    MTL::SharedEvent* event = nullptr;
    uint64_t unblock_ticket = 0;
    PreparedGpuBatch* rollback = nullptr;
    bool committed = false;
    bool waited = false;

    ~StreamCommandGuard() noexcept {
        if (rollback) rollback_gpu_batch(*rollback);
        if (::getpid() != metal_process) return;
        if (committed && !waited) {
            if (event && unblock_ticket) event->setSignaledValue(unblock_ticket);
            if (cmd) {
                AutoreleasePool pool;
                cmd->waitUntilCompleted();
            }
        }
        if (cmd) cmd->release();
    }
};

std::string metal_error(NS::Error* error) {
    const NS::String* text = error ? error->localizedDescription() : nullptr;
    const char* bytes = text ? text->utf8String() : nullptr;
    return bytes ? bytes : "no Metal error description";
}

// Wait for `done_ticket` on `event` (fast lock-free poll on signaledValue,
// falling back to waitUntilCompleted under validation/trace or long runs).
void wait_stream_command(sm_context* context, StreamCommandGuard& guard, PreparedGpuBatch& prepared,
                         uint64_t submitted_ns, uint64_t done_ticket, uint64_t dispatches,
                         Profile* profile, uint64_t encode_ns) {
    const bool must_wait_cb = metal_validation_active() || trace_enabled();
    bool polled_ok = false;
    if (!must_wait_cb) {
        constexpr uint64_t poll_cap_ns = 25'000'000; // 25 ms
        const uint64_t entered = uptime_ns();
        for (uint32_t spins = 0;; ++spins) {
            if (guard.event->signaledValue() >= done_ticket) {
                polled_ok = true;
                break;
            }
            for (int pause = 0; pause < 8; ++pause) __builtin_arm_yield();
            if ((spins & 1023u) == 1023u) {
                if (guard.cmd->status() >= MTL::CommandBufferStatusCompleted || uptime_ns() - entered > poll_cap_ns)
                    break;
            }
        }
    }
    if (polled_ok) {
        guard.waited = true;
        const uint64_t waited = uptime_ns();
        const uint64_t wait_ns = waited > submitted_ns ? waited - submitted_ns : 0;
        record_host_wait(context, wait_ns);
        record_gpu(context, 0, 1, dispatches, wait_ns);
        complete_sync_gpu_batch(context, prepared);
        if (profile) {
            profile->encode_ns = encode_ns;
            profile->gpu_ns = wait_ns;
            profile->wait_overhead_ns = uptime_ns() - waited;
        }
        return;
    }
    AutoreleasePool pool;
    guard.cmd->waitUntilCompleted();
    guard.waited = true;
    const uint64_t waited = uptime_ns();
    const uint64_t wait_ns = waited > submitted_ns ? waited - submitted_ns : 0;
    record_host_wait(context, wait_ns);
    const double seconds = guard.cmd->GPUEndTime() - guard.cmd->GPUStartTime();
    const uint64_t gpu_ns = seconds > 0.0 ? static_cast<uint64_t>(seconds * 1e9) : 0;
    record_gpu(context, 0, 1, dispatches, gpu_ns);
    if (guard.cmd->status() != MTL::CommandBufferStatusCompleted)
        throw Error(SM_EBACKEND, "Metal FFT command buffer failed: " + metal_error(guard.cmd->error()));
    complete_sync_gpu_batch(context, prepared);
    if (profile) {
        profile->encode_ns = encode_ns;
        profile->gpu_ns = gpu_ns;
        profile->wait_overhead_ns = (wait_ns > gpu_ns ? wait_ns - gpu_ns : 0) + (uptime_ns() - waited);
    }
}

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

enum class KernelVariant : uint8_t { standard, direct_0, simd32, simd64 };

KernelVariant choose_variant(const Pass& pass) {
    if (pass.split) return KernelVariant::standard;
    if (pass.exact) {
        const uint32_t q2 = SM_FFT_GROUP_POINTS(pass.radix[1]);
        const uint32_t q3 = SM_FFT_GROUP_POINTS(pass.radix[2]);
        const uint32_t q4 = SM_FFT_GROUP_POINTS(pass.radix[3]);
        if (pass.out_kind == SM_FFT_OUT_SPECTRUM_PAIR) return KernelVariant::standard;
        if (q2 == 1u && q3 == 1u && q4 == 1u) return KernelVariant::direct_0;
        return KernelVariant::standard;
    }
    if (pass.radix[1] == 1 && pass.radix[2] == 1 && pass.radix[3] == 1 && !(pass.flags & SM_FFT_PASS_HALF)) {
        return KernelVariant::direct_0;
    }
    if (pass.radix[1] == 1 && pass.radix[2] == 1 &&
        !(pass.flags & (SM_FFT_PASS_ROWS | SM_FFT_PASS_HALF | SM_FFT_PASS_IN_B))) {
        const uint32_t w = pass.a * pass.b;
        if (pass.radix[0] == 16 && pass.radix[3] == 2 && (w % 16u == 0u) && pass.threads >= 32u) {
            return KernelVariant::simd32;
        }
        if (pass.radix[0] == 16 && pass.radix[3] == 4 && (w % 8u == 0u) && pass.threads >= 32u) {
            return KernelVariant::simd64;
        }
    }
    return KernelVariant::standard;
}

struct Pipeline {
    MTL::ComputePipelineState* state = nullptr;
    uint32_t threads = 1;
};

Pipeline resolve(Pass pass) {
    // Which kind a process uses never changes, so programs need not remember it.
    const std::string family = gpu::rendezvous_available() ? "sm_fft_shared_" : "sm_fft_";
    KernelVariant variant = choose_variant(pass);
    const auto is_simd = [](KernelVariant v) { return v == KernelVariant::simd32 || v == KernelVariant::simd64; };
    if (is_simd(variant)) {
        pass.threads = std::max(32u, (pass.threads + 31u) & ~31u);
    }
    for (;;) {
        std::string kernel = family;
        if (pass.split) {
            kernel += "split";
        } else if (pass.exact) {
            if (variant == KernelVariant::direct_0) kernel += "exact_0";
            else kernel += "exact_" + std::to_string(pass.elements);
        } else if (variant == KernelVariant::direct_0) {
            kernel += "pass_0";
        } else if (variant == KernelVariant::simd32) {
            kernel += "simd32";
        } else if (variant == KernelVariant::simd64) {
            kernel += "simd64";
        } else {
            kernel += "pass_" + std::to_string(pass.elements);
        }
        const gpu::Specialization constants = specialization(pass);
        MTL::ComputePipelineState* state = gpu::resolve_pipeline(kernel.c_str(), &constants);
        const uint32_t granted = static_cast<uint32_t>(state->maxTotalThreadsPerThreadgroup());
        if (pass.threads <= granted) return {state, pass.threads};
        // Any number of threads computes the same: they share out the butterflies.
        if (pass.split) throw Error(SM_ENOTSUP, "this Metal device's threadgroup capacity is too small for the kernel");
        if (is_simd(variant)) {
            const uint32_t aligned = granted & ~31u;
            if (aligned >= 32u) {
                pass.threads = aligned;
            } else {
                variant = KernelVariant::standard;
                pass.threads = granted;
            }
        } else {
            pass.threads = granted;
        }
    }
}

struct RequestHash {
    size_t operator()(const Request& r) const noexcept {
        size_t h = static_cast<size_t>(r.transform);
        const auto mix = [&](uint64_t v) { h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
        mix((uint64_t{r.inverse} << 0) | (uint64_t{r.wide} << 1) | (uint64_t{r.packed} << 2) | (uint64_t{r.last} << 3) |
            (uint64_t{r.exact} << 4) | (uint64_t{r.direct} << 5) | (uint64_t{r.axes} << 8));
        mix(r.n);
        mix(r.outer.size());
        for (const uint64_t ext : r.outer) mix(ext);
        return h;
    }
};
} // namespace

struct Program {
    Request request;
    Limits limits;
    std::shared_ptr<const Plan> plan;
    std::vector<std::vector<Pipeline>> bands;
    std::vector<Pipeline> rest;
    bool tuned = false;
    mutable std::once_flag direct_once;
    mutable std::shared_ptr<const Program> direct_prog;
};
const std::shared_ptr<const Plan>& plan_of(const Program& program) { return program.plan; }

namespace {
std::shared_ptr<const Program> make_program(const Request& request, const Limits& limits, const Tuning* tuning,
                                            const std::function<Exact()>& passes) {
    auto result = std::make_shared<Program>();
    result->request = request;
    result->limits = limits;
    result->tuned = tuning != nullptr;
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
        const std::vector<Pass>& band_passes = result->plan->bands[i].passes;
        result->bands[i].resize(band_passes.size());
        for (size_t j = 0; j < band_passes.size(); ++j) jobs.emplace_back(&band_passes[j], &result->bands[i][j]);
    }
    result->rest.resize(result->plan->rest.size());
    for (size_t j = 0; j < result->rest.size(); ++j) jobs.emplace_back(&result->plan->rest[j], &result->rest[j]);
    std::vector<std::string> keys;
    std::vector<size_t> distinct, owner(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        const Pass& pass = *jobs[i].first;
        const KernelVariant v = choose_variant(pass);
        const char* tag = pass.split ? "s "
                        : pass.exact ? (v == KernelVariant::direct_0 ? "e0 " : "e ")
                        : v == KernelVariant::direct_0 ? "0 "
                        : v == KernelVariant::simd32 ? "32 "
                        : v == KernelVariant::simd64 ? "64 " : " ";
        std::string key = std::to_string(pass.elements) + tag + specialization(pass).key;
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
    // O(1) LRU cache: most recently used first. Requests that are not covered are remembered too.
    static std::mutex mutex;
    static std::list<std::shared_ptr<const Program>> lru;
    static std::unordered_map<Request, std::list<std::shared_ptr<const Program>>::iterator, RequestHash> index;
    constexpr size_t capacity = 256;
    {
        std::lock_guard lock(mutex);
        const auto it = index.find(request);
        if (it != index.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return lru.front()->plan ? lru.front() : nullptr;
        }
    }
    std::shared_ptr<const Program> made = make_program(request, limits, nullptr, passes);
    std::lock_guard lock(mutex);
    const auto [it, inserted] = index.emplace(request, lru.end());
    if (!inserted) {
        lru.splice(lru.begin(), lru, it->second);
        return lru.front()->plan ? lru.front() : nullptr;
    }
    lru.push_front(made);
    it->second = lru.begin();
    if (lru.size() > capacity) {
        index.erase(lru.back()->request);
        lru.pop_back();
    }
    return made->plan ? made : nullptr;
}

namespace {
// ---- Loading -----------------------------------------------------------------
// Narrows and returns the largest magnitude among the results. NaN is larger
// than everything.
float narrow(const double* __restrict__ in, float* __restrict__ out, uint64_t count, float peak) {
    float32x4_t peaks[4] = {vdupq_n_f32(peak), vdupq_n_f32(peak), vdupq_n_f32(peak), vdupq_n_f32(peak)};
    uint64_t i = 0;
    if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        for (; i + 16 <= count; i += 16) {
            const float64x2_t a0 = vld1q_f64(in + i + 0), a1 = vld1q_f64(in + i + 2);
            const float64x2_t b0 = vld1q_f64(in + i + 4), b1 = vld1q_f64(in + i + 6);
            const float64x2_t c0 = vld1q_f64(in + i + 8), c1 = vld1q_f64(in + i + 10);
            const float64x2_t d0 = vld1q_f64(in + i + 12), d1 = vld1q_f64(in + i + 14);
            const float32x4_t v0 = vcvt_high_f32_f64(vcvt_f32_f64(a0), a1);
            const float32x4_t v1 = vcvt_high_f32_f64(vcvt_f32_f64(b0), b1);
            const float32x4_t v2 = vcvt_high_f32_f64(vcvt_f32_f64(c0), c1);
            const float32x4_t v3 = vcvt_high_f32_f64(vcvt_f32_f64(d0), d1);
            __builtin_nontemporal_store(v0, reinterpret_cast<float32x4_t*>(out + i + 0));
            __builtin_nontemporal_store(v1, reinterpret_cast<float32x4_t*>(out + i + 4));
            __builtin_nontemporal_store(v2, reinterpret_cast<float32x4_t*>(out + i + 8));
            __builtin_nontemporal_store(v3, reinterpret_cast<float32x4_t*>(out + i + 12));
            peaks[0] = vmaxq_f32(peaks[0], vabsq_f32(v0));
            peaks[1] = vmaxq_f32(peaks[1], vabsq_f32(v1));
            peaks[2] = vmaxq_f32(peaks[2], vabsq_f32(v2));
            peaks[3] = vmaxq_f32(peaks[3], vabsq_f32(v3));
        }
    } else {
        for (; i + 16 <= count; i += 16) {
            for (int lane = 0; lane < 4; ++lane) {
                const float64x2x2_t two = vld1q_f64_x2(in + i + 4 * lane);
                const float32x4_t values = vcvt_high_f32_f64(vcvt_f32_f64(two.val[0]), two.val[1]);
                vst1q_f32(out + i + 4 * lane, values);
                peaks[lane] = vmaxq_f32(peaks[lane], vabsq_f32(values));
            }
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
    float32x4_t p0 = vdupq_n_f32(peak), p1 = vdupq_n_f32(peak);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    uint64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const float32x4_t v0 = vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(in + i + 0)), vld1q_f64(in + i + 2));
        const float32x4_t v1 = vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(in + i + 4)), vld1q_f64(in + i + 6));
        vst1q_f32(out + 2 * i + 0, vzip1q_f32(v0, zero));
        vst1q_f32(out + 2 * i + 4, vzip2q_f32(v0, zero));
        vst1q_f32(out + 2 * i + 8, vzip1q_f32(v1, zero));
        vst1q_f32(out + 2 * i + 12, vzip2q_f32(v1, zero));
        p0 = vmaxq_f32(p0, vabsq_f32(v0));
        p1 = vmaxq_f32(p1, vabsq_f32(v1));
    }
    float result = vmaxvq_f32(vmaxq_f32(p0, p1));
    for (; i < count; ++i) {
        const float value = static_cast<float>(in[i]), magnitude = std::fabs(value);
        out[2 * i] = value;
        out[2 * i + 1] = 0.0f;
        if (!(magnitude <= result)) result = std::isnan(result) ? result : magnitude;
    }
    return result;
}

class Loader {
public:
    Loader(const Load& load, const Source& source, float* device, uint64_t offset_bias = 0)
        : load_(load), source_(source), device_(device), offset_bias_(offset_bias) {
        scalars_ = source.complex_points ? 2 : 1;
        dense_ = load.overlap == 0 && source.have == source.used && source.used == load.row * scalars_;
    }

    uint64_t staging_offset(uint64_t point) const {
        uint64_t offset = point % load_.run;
        uint64_t rest = point / load_.run;
        for (size_t i = load_.levels.size(); i-- > 0;) {
            offset += rest % load_.levels[i].count * load_.levels[i].stride;
            rest /= load_.levels[i].count;
        }
        return offset;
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
        float* out = device_ + 2 * (span.offset - offset_bias_);
        if (source_.wide) {
            const double* in = static_cast<const double*>(source_.data) + from;
            peak = scalars_ == 2 ? narrow(in, out, present, peak) : narrow_to_complex(in, out, present, peak);
        } else {
            const float* in = static_cast<const float*>(source_.data) + from;
            if (scalars_ == 2) {
                if (present >= 2048u && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
                    uint64_t i = 0;
                    for (; i + 16 <= present; i += 16) {
                        const float32x4_t v0 = vld1q_f32(in + i + 0);
                        const float32x4_t v1 = vld1q_f32(in + i + 4);
                        const float32x4_t v2 = vld1q_f32(in + i + 8);
                        const float32x4_t v3 = vld1q_f32(in + i + 12);
                        __builtin_nontemporal_store(v0, reinterpret_cast<float32x4_t*>(out + i + 0));
                        __builtin_nontemporal_store(v1, reinterpret_cast<float32x4_t*>(out + i + 4));
                        __builtin_nontemporal_store(v2, reinterpret_cast<float32x4_t*>(out + i + 8));
                        __builtin_nontemporal_store(v3, reinterpret_cast<float32x4_t*>(out + i + 12));
                    }
                    if (i < present) std::memcpy(out + i, in + i, (present - i) * sizeof(float));
                } else {
                    std::memcpy(out, in, present * sizeof(float));
                }
            } else {
                const float32x4_t zero = vdupq_n_f32(0.0f);
                uint64_t i = 0;
                for (; i + 8 <= present; i += 8) {
                    const float32x4_t v0 = vld1q_f32(in + i + 0);
                    const float32x4_t v1 = vld1q_f32(in + i + 4);
                    vst1q_f32(out + 2 * i + 0, vzip1q_f32(v0, zero));
                    vst1q_f32(out + 2 * i + 4, vzip2q_f32(v0, zero));
                    vst1q_f32(out + 2 * i + 8, vzip1q_f32(v1, zero));
                    vst1q_f32(out + 2 * i + 12, vzip2q_f32(v1, zero));
                }
                for (; i < present; ++i) {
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
    uint64_t offset_bias_;
    uint64_t scalars_;
    bool dense_;
};

// Loads all points linearly across all performance cores when the run uses a
// single command buffer (avoids fragmented strided band reads when load.outer > 1).
float load_linear(const Loader& loader, const Plan& plan, uint64_t point_bytes) {
    const Load& load = plan.load;
    const uint64_t total = load.rows * load.row;
    if (!total) return 0.0f;
    constexpr uint64_t lane_bytes = 192 << 10, task_bytes = 256 << 10;
    const unsigned cores = parallel::hardware_lanes();
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(total * point_bytes / lane_bytes, 1, cores));
    const uint64_t task = std::max<uint64_t>(1, lanes == 1 ? total : task_bytes / point_bytes);
    const uint64_t tasks = (total + task - 1) / task;
    std::atomic<uint64_t> next{0};
    struct alignas(128) Peak {
        float value = 0.0f;
    } peaks[parallel::max_lanes];
    parallel::run_lanes(lanes, [&](unsigned lane) {
        float local_peak = 0.0f;
        for (uint64_t idx; (idx = next.fetch_add(1, std::memory_order_relaxed)) < tasks;) {
            const uint64_t begin = idx * task;
            const uint64_t end = std::min(begin + task, total);
            local_peak = loader.copy(begin, end, local_peak);
        }
        peaks[lane].value = local_peak;
    });
    float peak = 0.0f;
    for (const Peak& each : peaks) {
        if (!(each.value <= peak)) peak = std::isnan(peak) ? peak : each.value;
    }
    return peak;
}

// Loads band after band on the performance cores; first() runs before the
// first lane joins in, ready(i) once band i is complete, on whichever core
// finished it. Returns the largest magnitude of a narrowed input.
template<class First, class Ready>
float load_bands(const Loader& loader, const Plan& plan, uint64_t point_bytes, First&& first, Ready&& ready) {
    const Load& load = plan.load;
    const uint64_t total = load.outer * load.extent * load.inner;
    constexpr uint64_t lane_bytes = 192 << 10, task_bytes = 192 << 10;
    constexpr uint64_t short_piece = 512; // points
    // The GPU's driver needs a core on small loads; on large loads (>= 16 MiB),
    // use all performance cores for maximum memory throughput without stragglers.
    const unsigned p_cores = parallel::hardware_lanes();
    const unsigned max_lanes =
        total * point_bytes >= (uint64_t{16} << 20) || plan.bands.size() <= 1 ? p_cores : p_cores - p_cores / 8;
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(total * point_bytes / lane_bytes, 1, max_lanes));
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
    };
    std::vector<Peak> peaks(lanes);
    auto body = [&](unsigned lane) {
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
    };
    parallel::run_lanes(lanes, body);
    float peak = 0.0f;
    for (const Peak& each : peaks) {
        if (!(each.value <= peak)) peak = std::isnan(peak) ? peak : each.value;
    }
    return peak;
}

// ---- Twiddle tables & dummy peaks --------------------------------------------
// Precomputed exact double->float power-of-two roots of unity for sm_fft_pass:
// entry p + k holds exp(-2 pi i k / p) for p = 2, 4, ..., SM_FFT_ROOTS.
// Computed once on CPU (0 GPU command buffers, ~0.3 ms one-time cost).
MTL::Buffer* fast_roots() {
    static std::mutex mutex;
    static MTL::Buffer* roots = nullptr;
    std::lock_guard lock(mutex);
    if (roots) return roots;
    constexpr uint32_t entries = 2 * SM_FFT_ROOTS;
    MTL::Buffer* made = shared_device()->device->newBuffer(NS::UInteger{entries} * 8, MTL::ResourceStorageModeShared);
    if (!made) throw Error(SM_EOOM, "the table of FFT twiddle factors does not fit in memory");
    auto* out = reinterpret_cast<float*>(made->contents());
    out[0] = 1.0f; out[1] = 0.0f;
    out[2] = 1.0f; out[3] = 0.0f;
    for (uint32_t p = 2; p <= SM_FFT_ROOTS; p <<= 1) {
        const double step = -2.0 * std::numbers::pi / static_cast<double>(p);
        for (uint32_t k = 0; k < p; ++k) {
            const double angle = step * static_cast<double>(k);
            out[2 * (p + k)] = static_cast<float>(std::cos(angle));
            out[2 * (p + k) + 1] = static_cast<float>(std::sin(angle));
        }
    }
    return roots = made;
}

MTL::Buffer* dummy_peaks() {
    static std::mutex mutex;
    static MTL::Buffer* buf = nullptr;
    std::lock_guard lock(mutex);
    if (buf) return buf;
    MTL::Buffer* made = shared_device()->device->newBuffer(NS::UInteger{16}, MTL::ResourceStorageModeShared);
    if (!made) throw Error(SM_EOOM, "peaks buffer allocation failed");
    std::memset(made->contents(), 0, 16);
    return buf = made;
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

BufferPtr acquire_direct_input(sm_context* context, const void* data, uint64_t bytes) {
    if (!data || !bytes) return {};
    return find_owned(context, data, bytes);
}

std::shared_ptr<const Program> direct_program_of(const Program& base) {
    if (base.tuned || base.request.direct) return nullptr;
    if (base.request.exact && (base.request.transform != Transform::c2c || !base.request.packed)) return nullptr;
    std::call_once(base.direct_once, [&] {
        Request req = base.request;
        req.direct = true;
        const Exact axes = base.plan ? base.plan->axes : Exact{};
        base.direct_prog = program(req, base.limits, nullptr, [&] { return axes; });
    });
    return base.direct_prog;
}
} // namespace

BufferPtr run(sm_context* context, const Program& program, const Source& source, double scale, double floor,
              double ceiling, Profile* profile) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](Clock::time_point start) -> uint64_t {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    };
    const Plan& base_plan = *program.plan;
    const bool wide = program.request.wide;
    const uint64_t scalars = source.complex_points ? 2 : 1;
    const uint64_t scalar_bytes = source.wide ? 8 : 4;
    const bool dense = base_plan.load.overlap == 0 && source.have == source.used &&
                       source.used == base_plan.load.row * scalars;

    // Try zero-copy direct GPU input for owned Metal buffers (zero CPU copy, fused double->float narrowing).
    // Skip when base_plan relies on multi-level slab padding for a huge 1D single-precision array,
    // or when a huge >= 256 MiB batch benefits from Rendezvous SLC Ring Staging over unpadded GPU TLB reads.
    const bool direct_loses_pad =
        (!source.wide && base_plan.load.rows == 1 && base_plan.load.levels.size() >= 2 &&
         base_plan.staging_points * 8 >= (uint64_t{64} << 20)) ||
        (base_plan.load.outer == 1 && base_plan.staging_points * 8 >= (uint64_t{256} << 20));
    if (dense && !program.tuned && !direct_loses_pad) {
        const uint64_t input_bytes = base_plan.load.rows * source.used * scalar_bytes;
        const uint64_t required_align = scalar_bytes * scalars;
        if (BufferPtr direct_buf = acquire_direct_input(context, source.data, input_bytes)) {
            gpu::Binding in_binding = gpu::bind(direct_buf.get(), context);
            in_binding.offset = device_view(direct_buf.get(), context).offset;
            if (in_binding.offset % required_align == 0) {
                if (const auto dprog = direct_program_of(program)) {
                    const Plan& dplan = *dprog->plan;
                    trace_mark("allocate");
                    const Clock::time_point entered = Clock::now();
                    BufferPtr buffers[3];
                    if (dplan.uses_staging && dplan.staging_points)
                        buffers[static_cast<size_t>(Slot::staging)] = allocate_scratch(context, dplan.staging_points * 8, Fill::scratch);
                    if (dplan.scratch_points)
                        buffers[static_cast<size_t>(Slot::scratch)] = allocate_scratch(context, dplan.scratch_points * 8, Fill::scratch);
                    buffers[static_cast<size_t>(Slot::result)] = array::allocate(context, dplan.result_points * (wide ? 16 : 8));
                    BufferPtr peaks_buf;
                    if (source.wide) {
                        peaks_buf = allocate_scratch(context, 16, Fill::scratch);
                        std::memset(mutable_data(peaks_buf.get()), 0, 16);
                    }
                    gpu::Binding bindings[3];
                    for (size_t i = 0; i < 3; ++i) {
                        if (!buffers[i]) continue;
                        bindings[i] = gpu::bind(buffers[i].get(), context);
                        bindings[i].offset = device_view(buffers[i].get(), context).offset;
                    }
                    gpu::Binding peaks_binding = peaks_buf ? gpu::bind(peaks_buf.get(), context)
                                                           : gpu::Binding{dummy_peaks(), 0, nullptr};
                    if (peaks_buf) peaks_binding.offset = device_view(peaks_buf.get(), context).offset;
                    if (profile) {
                        profile->alloc_in_ns = elapsed_ns(entered);
                        profile->narrowed = source.wide;
                    }

                    int exponent = 0;
                    double factor = scale;
                    if (wide) {
                        factor = 2.0 * std::frexp(scale, &exponent);
                        --exponent;
                    }
                    const ExactScale exact = dprog->request.exact ? exact_scale(dplan.axes, scale) : ExactScale{};
                    const gpu::Binding roots{dprog->request.exact ? exact_roots(context) : fast_roots(), 0, nullptr};
                    const auto& passes = dplan.rest;
                    const auto& pipelines = dprog->rest;

                    gpu::Batch batch(context);
                    for (size_t i = 0; i < passes.size(); ++i) {
                        const Pass& pass = passes[i];
                        const gpu::Binding& src_bind = pass.direct_in ? in_binding : bindings[static_cast<size_t>(pass.source)];
                        const gpu::Binding& dst_bind = bindings[static_cast<size_t>(pass.target)];
                        gpu::Grid grid;
                        std::copy(std::begin(pass.groups), std::end(pass.groups), std::begin(grid.groups));
                        grid.threads[0] = pipelines[i].threads;
                        MSFFTPassParams params = pass.params;
                        if (pass.exact) {
                            if (exact.axis < 0 ? pass.last : pass.ends == exact.axis) params.scale = exact.factor;
                        } else if (pass.last) {
                            params.scale = static_cast<float>(factor);
                            params.exponent = exponent;
                        }
                        const gpu::IndexedBytes bytes[] = {{2, &params, sizeof(params)}};
                        if (pass.exact || pass.split) {
                            const gpu::IndexedBuffer bound[] = {{0, src_bind}, {1, dst_bind}, {3, roots}};
                            batch.dispatch_indexed(pipelines[i].state, bound, 3, bytes, 1, grid);
                        } else {
                            const gpu::IndexedBuffer bound[] = {{0, src_bind}, {1, dst_bind}, {3, roots}, {4, peaks_binding}};
                            batch.dispatch_indexed(pipelines[i].state, bound, 4, bytes, 1, grid);
                        }
                    }
                    gpu::Batch::Timing timing;
                    batch.commit_and_wait(profile ? &timing : nullptr);
                    if (profile) {
                        profile->encode_ns = timing.encode_ns;
                        profile->gpu_ns = timing.gpu_ns;
                        profile->wait_overhead_ns =
                            (timing.host_wait_ns > timing.gpu_ns ? timing.host_wait_ns - timing.gpu_ns : 0) + timing.complete_ns;
                    }
                    if (source.wide) {
                        uint32_t peak_hi = 0;
                        std::memcpy(&peak_hi, read(peaks_buf.get(), context).data, sizeof(peak_hi));
                        const uint32_t floor_hi = static_cast<uint32_t>(std::bit_cast<uint64_t>(floor) >> 32);
                        const uint32_t ceil_hi = static_cast<uint32_t>(std::bit_cast<uint64_t>(ceiling) >> 32);
                        bool fits = true;
                        if (peak_hi > ceil_hi || (peak_hi != 0u && peak_hi < floor_hi)) {
                            fits = false;
                        } else if (peak_hi == floor_hi || peak_hi == ceil_hi) {
                            const Loader check_loader(dplan.load, source, nullptr);
                            fits = check_loader.within(floor, ceiling, dplan.load.rows);
                        }
                        if (!fits) throw Error(SM_ENOTSUP, "the input's magnitudes do not fit single precision; SciPy's FFT is used");
                    }
                    return std::move(buffers[static_cast<size_t>(Slot::result)]);
                }
            }
        }
    }

    const Plan& plan = base_plan;
    const uint64_t point_bytes = (source.wide ? 8 : 4) * (source.complex_points ? 2 : 1);

    // A double result takes the scale's power of two in its exponent, which
    // keeps results exact that single precision could not hold.
    int exponent = 0;
    double factor = scale;
    if (wide) {
        factor = 2.0 * std::frexp(scale, &exponent);
        --exponent;
    }
    const ExactScale exact = program.request.exact ? exact_scale(plan.axes, scale) : ExactScale{};
    const gpu::Binding roots{program.request.exact ? exact_roots(context) : fast_roots(), 0, nullptr};
    const gpu::Binding peaks_binding{dummy_peaks(), 0, nullptr};

    // Rendezvous SLC Ring Staging: inside a single gated command buffer, reuse a
    // <= 48 MiB SLC-resident ring buffer for staging whenever plan.rest never
    // touches Slot::staging (independent row batches & 2D transpose FFTs).
    // Uses runtime sm_gate_signal (1-us coherent(system) flag) to recycle ring
    // slots with zero IOKit wait lag, eliminating 128-512 MiB of dirty staging
    // DRAM writebacks.
    if (gpu::rendezvous_available() && plan.load.outer == 1 && plan.load.overlap == 0 &&
        plan.bands.size() >= 4 && plan.staging_points * 8 >= (uint64_t{64} << 20)) {
        const size_t bands = plan.bands.size();
        const bool rest_uses_staging = std::any_of(plan.rest.begin(), plan.rest.end(), [](const Pass& p) {
            return p.source == Slot::staging || p.target == Slot::staging;
        });
        if (!rest_uses_staging) {
            const Loader probe_loader(plan.load, source, nullptr);
            std::vector<uint64_t> band_base(bands, 0);
            uint64_t max_band_points = 0;
            bool ring_ok = true;
            for (size_t b = 0; b < bands && ring_ok; ++b) {
                if (plan.bands[b].passes.empty()) { ring_ok = false; break; }
                const uint64_t pt_begin = plan.bands[b].begin * plan.load.inner;
                const uint64_t pt_end = plan.bands[b].end * plan.load.inner;
                band_base[b] = probe_loader.staging_offset(pt_begin);
                const uint64_t next_off = (b + 1 < bands) ? probe_loader.staging_offset(pt_end) : plan.staging_points;
                if (next_off <= band_base[b] || (b > 0 && band_base[b] < band_base[b - 1])) {
                    ring_ok = false;
                    break;
                }
                max_band_points = std::max(max_band_points, next_off - band_base[b]);
                for (const Pass& pass : plan.bands[b].passes) {
                    if (pass.split || pass.params.mirror.base != 0u) { ring_ok = false; break; }
                    if (pass.source == Slot::staging && pass.params.in.base < band_base[b]) { ring_ok = false; break; }
                    if (pass.target == Slot::staging && pass.params.out.base < band_base[b]) { ring_ok = false; break; }
                }
            }
            const uint64_t slot_points = (max_band_points + 31u) & ~uint64_t{31u};
            const uint64_t slot_bytes = slot_points * 8;
            if (ring_ok && slot_bytes > 0 && slot_bytes * 2 < plan.staging_points * 8) {
                const size_t ring_slots = std::clamp<size_t>(
                    static_cast<size_t>((uint64_t{48} << 20) / slot_bytes), 2u, std::min<size_t>(4u, bands));
                trace_mark("allocate");
                const Clock::time_point entered = Clock::now();
                BufferPtr ring_buffers[3];
                ring_buffers[static_cast<size_t>(Slot::staging)] = allocate_scratch(context, ring_slots * slot_bytes, Fill::scratch);
                if (plan.scratch_points)
                    ring_buffers[static_cast<size_t>(Slot::scratch)] = allocate_scratch(context, plan.scratch_points * 8, Fill::scratch);
                ring_buffers[static_cast<size_t>(Slot::result)] = array::allocate(context, plan.result_points * (wide ? 16 : 8));
                constexpr uint64_t flag_stride = 128;
                BufferPtr done_flags = allocate_scratch(context, static_cast<uint64_t>(bands) * flag_stride, Fill::unfilled);
                uint8_t* done_host = mutable_data(done_flags.get());
                std::memset(done_host, 0, bands * flag_stride);

                gpu::Binding ring_bindings[3];
                for (size_t i = 0; i < 3; ++i) {
                    if (!ring_buffers[i]) continue;
                    ring_bindings[i] = gpu::bind(ring_buffers[i].get(), context);
                    ring_bindings[i].offset = device_view(ring_buffers[i].get(), context).offset;
                }
                const gpu::Binding done_base = [&] {
                    gpu::Binding b = gpu::bind(done_flags.get(), context);
                    b.offset = device_view(done_flags.get(), context).offset;
                    return b;
                }();
                if (profile) {
                    profile->alloc_in_ns = elapsed_ns(entered);
                    profile->narrowed = source.wide;
                }

                static std::atomic<uint32_t> next_ring_ticket{1};
                uint32_t ring_ticket = next_ring_ticket.fetch_add(1, std::memory_order_relaxed);
                if (!ring_ticket) ring_ticket = next_ring_ticket.fetch_add(1, std::memory_order_relaxed);
                static MTL::ComputePipelineState* const signal_state = gpu::resolve_pipeline("sm_gate_signal");

                const auto encode_ring = [&](gpu::Batch& batch, const std::vector<Pass>& passes,
                                             const std::vector<Pipeline>& pipelines, uint64_t slot_off, uint64_t base_shift) {
                    for (size_t i = 0; i < passes.size(); ++i) {
                        const Pass& pass = passes[i];
                        gpu::Binding src_bind = ring_bindings[static_cast<size_t>(pass.source)];
                        gpu::Binding dst_bind = ring_bindings[static_cast<size_t>(pass.target)];
                        if (pass.source == Slot::staging) src_bind.offset = slot_off;
                        if (pass.target == Slot::staging) dst_bind.offset = slot_off;
                        gpu::Grid grid;
                        std::copy(std::begin(pass.groups), std::end(pass.groups), std::begin(grid.groups));
                        grid.threads[0] = pipelines[i].threads;
                        MSFFTPassParams params = pass.params;
                        if (pass.source == Slot::staging) params.in.base -= static_cast<uint32_t>(base_shift);
                        if (pass.target == Slot::staging) params.out.base -= static_cast<uint32_t>(base_shift);
                        if (pass.exact) {
                            if (exact.axis < 0 ? pass.last : pass.ends == exact.axis) params.scale = exact.factor;
                        } else if (pass.last) {
                            params.scale = static_cast<float>(factor);
                            params.exponent = exponent;
                        }
                        const gpu::IndexedBytes bytes[] = {{2, &params, sizeof(params)}};
                        if (pass.exact || pass.split) {
                            const gpu::IndexedBuffer bound[] = {{0, src_bind}, {1, dst_bind}, {3, roots}};
                            batch.dispatch_indexed(pipelines[i].state, bound, 3, bytes, 1, grid);
                        } else {
                            const gpu::IndexedBuffer bound[] = {{0, src_bind}, {1, dst_bind}, {3, roots}, {4, peaks_binding}};
                            batch.dispatch_indexed(pipelines[i].state, bound, 4, bytes, 1, grid);
                        }
                    }
                };

                gpu::Batch batch(context);
                gpu::Rendezvous meeting(context, batch, static_cast<uint32_t>(bands));
                const auto submit_ring = [&] {
                    for (size_t b = 0; b < bands; ++b) {
                        const size_t slot = b % ring_slots;
                        meeting.encode_gate(static_cast<uint32_t>(b));
                        encode_ring(batch, plan.bands[b].passes, program.bands[b],
                                    ring_bindings[static_cast<size_t>(Slot::staging)].offset + slot * slot_bytes,
                                    band_base[b]);
                        gpu::Binding flag_bind = done_base;
                        flag_bind.offset += static_cast<uint64_t>(b) * flag_stride;
                        const SMGateParams sig{ring_ticket, 0};
                        batch.dispatch(signal_state, &sig, sizeof(sig), &flag_bind, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
                    }
                    encode_ring(batch, plan.rest, program.rest, 0, 0);
                    meeting.encode_done();
                    batch.commit();
                    if (profile) profile->encode_ns = elapsed_ns(entered);
                };

                auto* ring_host = reinterpret_cast<float*>(mutable_data(ring_buffers[static_cast<size_t>(Slot::staging)].get()));
                const unsigned copy_lanes = std::max(2u, parallel::hardware_lanes());
                // Single persistent team across all bands: lane 0 overlaps CB
                // submission with Band 0 copy, and zero fork-join barriers occur
                // between bands while respecting ring_slots completion flags.
                constexpr uint64_t task_bytes = 256 << 10;
                const uint64_t task_pts = std::max<uint64_t>(1, task_bytes / point_bytes);
                struct BandWork {
                    uint64_t pt_begin = 0, pt_end = 0, first_task = 0, task_count = 0;
                };
                std::vector<BandWork> bwork(bands);
                std::vector<std::atomic<uint64_t>> open(bands);
                uint64_t total_tasks = 0;
                for (size_t b = 0; b < bands; ++b) {
                    bwork[b].pt_begin = plan.bands[b].begin * plan.load.inner;
                    bwork[b].pt_end = plan.bands[b].end * plan.load.inner;
                    bwork[b].first_task = total_tasks;
                    const uint64_t cnt = (bwork[b].pt_end - bwork[b].pt_begin + task_pts - 1) / task_pts;
                    bwork[b].task_count = cnt;
                    open[b].store(cnt, std::memory_order_relaxed);
                    total_tasks += cnt;
                }
                std::atomic<uint64_t> next_task{0};
                std::atomic<size_t> unlocked_band{std::min(bands, ring_slots)};
                std::atomic<bool> ring_expired{false};
                struct alignas(128) Peak { float value = 0.0f; };
                std::vector<Peak> peaks(copy_lanes);
                auto ring_body = [&](unsigned lane) {
                    if (lane == 0) submit_ring();
                    float lp = 0.0f;
                    size_t b = 0;
                    for (;;) {
                        if (ring_expired.load(std::memory_order_relaxed)) break;
                        const uint64_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total_tasks) break;
                        while (b + 1 < bands && idx >= bwork[b + 1].first_task) ++b;
                        // Wait until this band's ring slot is free (GPU finished b - ring_slots).
                        if (b >= unlocked_band.load(std::memory_order_acquire)) {
                            const uint64_t wait_start = uptime_ns();
                            uint32_t spins = 0;
                            while (b >= unlocked_band.load(std::memory_order_acquire)) {
                                const size_t cur = unlocked_band.load(std::memory_order_acquire);
                                if (b < cur || ring_expired.load(std::memory_order_relaxed)) break;
                                if (cur >= ring_slots && cur < bands) {
                                    const auto* flag = reinterpret_cast<const volatile uint32_t*>(
                                        done_host + (cur - ring_slots) * flag_stride);
                                    if (*flag == ring_ticket) {
                                        __builtin_arm_dmb(0xF);
                                        size_t expected = cur;
                                        unlocked_band.compare_exchange_strong(expected, cur + 1, std::memory_order_acq_rel);
                                        continue;
                                    }
                                    __builtin_arm_dmb(0xF);
                                    if (*flag == ring_ticket) continue;
                                }
                                for (int p = 0; p < 8; ++p) __builtin_arm_yield();
                                if ((++spins & 1023u) == 0u && uptime_ns() - wait_start > 200'000'000ull) {
                                    ring_expired.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                        if (ring_expired.load(std::memory_order_relaxed)) break;
                        const size_t slot = b % ring_slots;
                        const uint64_t local_idx = idx - bwork[b].first_task;
                        const uint64_t bg = bwork[b].pt_begin + local_idx * task_pts;
                        const uint64_t ed = std::min(bg + task_pts, bwork[b].pt_end);
                        const Loader band_loader(plan.load, source, ring_host + slot * slot_points * 2, band_base[b]);
                        lp = band_loader.copy(bg, ed, lp);
                        if (open[b].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            meeting.open(static_cast<uint32_t>(b));
                        }
                    }
                    peaks[lane].value = lp;
                };
                parallel::run_lanes(copy_lanes, ring_body);
                float peak = 0.0f;
                for (const Peak& each : peaks) {
                    if (!(each.value <= peak)) peak = std::isnan(peak) ? peak : each.value;
                }
                trace_mark("loaded");
                const Clock::time_point loaded = Clock::now();
                if (profile) profile->copy_in_ns = elapsed_ns(entered);
                if (!ring_expired.load(std::memory_order_relaxed)) {
                    if (source.wide) {
                        const bool doubtful = peak == 0.0f || peak == static_cast<float>(floor) || peak == static_cast<float>(ceiling);
                        const bool fits = doubtful ? probe_loader.within(floor, ceiling, plan.load.rows)
                                                   : peak >= static_cast<float>(floor) && peak <= static_cast<float>(ceiling);
                        if (!fits) throw Error(SM_ENOTSUP, "the input's magnitudes do not fit single precision; SciPy's FFT is used");
                    }
                    const bool complete = meeting.finish();
                    if (profile) profile->wait_overhead_ns = elapsed_ns(loaded);
                    if (complete) return std::move(ring_buffers[static_cast<size_t>(Slot::result)]);
                } else {
                    meeting.open_all();
                    (void)meeting.finish();
                }
            }
        }
    }

    trace_mark("allocate");
    const Clock::time_point entered = Clock::now();
    BufferPtr buffers[3];
    buffers[static_cast<size_t>(Slot::staging)] = allocate_scratch(context, plan.staging_points * 8, Fill::scratch);
    if (plan.scratch_points) buffers[static_cast<size_t>(Slot::scratch)] = allocate_scratch(context, plan.scratch_points * 8, Fill::scratch);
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

    const auto encode = [&](gpu::Batch& batch, const std::vector<Pass>& passes, const std::vector<Pipeline>& pipelines) {
        for (size_t i = 0; i < passes.size(); ++i) {
            const Pass& pass = passes[i];
            gpu::Grid grid;
            std::copy(std::begin(pass.groups), std::end(pass.groups), std::begin(grid.groups));
            grid.threads[0] = pipelines[i].threads;
            MSFFTPassParams params = pass.params;
            if (pass.exact) {
                if (exact.axis < 0 ? pass.last : pass.ends == exact.axis) params.scale = exact.factor;
            } else if (pass.last) {
                params.scale = static_cast<float>(factor);
                params.exponent = exponent;
            }
            const gpu::IndexedBytes bytes[] = {{2, &params, sizeof(params)}};
            if (pass.exact || pass.split) {
                const gpu::IndexedBuffer bound[] = {{0, bindings[static_cast<size_t>(pass.source)]},
                                                    {1, bindings[static_cast<size_t>(pass.target)]},
                                                    {3, roots}};
                batch.dispatch_indexed(pipelines[i].state, bound, 3, bytes, 1, grid);
            } else {
                const gpu::IndexedBuffer bound[] = {{0, bindings[static_cast<size_t>(pass.source)]},
                                                    {1, bindings[static_cast<size_t>(pass.target)]},
                                                    {3, roots},
                                                    {4, peaks_binding}};
                batch.dispatch_indexed(pipelines[i].state, bound, 4, bytes, 1, grid);
            }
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

    // Pipelined command buffers + MTLSharedEvent completion signal on the final CB
    // (fallback when Rendezvous gates are disabled, e.g. under validation or wait mode).
    {
        gpu::doorbell();
        const size_t bands = plan.bands.size();
        const bool has_band_work = std::any_of(plan.bands.begin(), plan.bands.end(),
                                               [](const Band& b) { return !b.passes.empty(); });
        const uint64_t total_load_bytes = plan.load.rows * source.used * (source.wide ? 8 : 4);
        const uint64_t piece_bytes =
            bands > 0 ? (plan.bands[0].end - plan.bands[0].begin) * plan.load.inner * point_bytes : 0;
        const bool fragmented = plan.load.outer > 1 && piece_bytes < (uint64_t{32} << 10);
        size_t chunks = 1u;
        if (has_band_work && bands > 1 && total_load_bytes >= (uint64_t{16} << 20) && !fragmented) {
            if (plan.load.outer == 1 && plan.staging_points * 8 >= (uint64_t{256} << 20)) {
                constexpr uint64_t slc_chunk_bytes = uint64_t{32} << 20;
                const uint64_t desired = (plan.staging_points * 8 + slc_chunk_bytes - 1) / slc_chunk_bytes;
                chunks = std::min<size_t>(bands, std::max<size_t>(2u, static_cast<size_t>(desired)));
            } else {
                chunks = std::min<size_t>(bands, total_load_bytes < (uint64_t{64} << 20) ? 2u : 5u);
            }
        }

        std::vector<const sm_buffer*> bound;
        for (size_t i = 0; i < 3; ++i) {
            if (buffers[i]) bound.push_back(buffers[i].get());
        }
        std::sort(bound.begin(), bound.end());
        bound.erase(std::unique(bound.begin(), bound.end()), bound.end());

        StreamQueue& sq = stream_queue();
        EventLease lease(sq);
        const uint64_t done_ticket = ++lease.slot.counter;

        struct ChunkBatch {
            StreamCommandGuard guard;
            uint64_t submitted_ns = 0;
            uint64_t encode_ns = 0;
            uint64_t dispatches = 0;
        };
        PreparedGpuBatch prepared;
        bool prepared_ready = false;
        std::vector<std::unique_ptr<ChunkBatch>> submitted;
        submitted.reserve(chunks);

        const auto encode_into = [&](MTL::ComputeCommandEncoder* enc, const std::vector<Pass>& passes,
                                     const std::vector<Pipeline>& pipelines, uint64_t& disp) {
            for (size_t i = 0; i < passes.size(); ++i) {
                const Pass& pass = passes[i];
                const gpu::Binding& src_bind = bindings[static_cast<size_t>(pass.source)];
                const gpu::Binding& dst_bind = bindings[static_cast<size_t>(pass.target)];
                MSFFTPassParams params = pass.params;
                if (pass.exact) {
                    if (exact.axis < 0 ? pass.last : pass.ends == exact.axis) params.scale = exact.factor;
                } else if (pass.last) {
                    params.scale = static_cast<float>(factor);
                    params.exponent = exponent;
                }
                enc->setComputePipelineState(pipelines[i].state);
                enc->setBuffer(src_bind.buffer, static_cast<NS::UInteger>(src_bind.offset), 0);
                enc->setBuffer(dst_bind.buffer, static_cast<NS::UInteger>(dst_bind.offset), 1);
                enc->setBytes(&params, sizeof(params), 2);
                enc->setBuffer(roots.buffer, static_cast<NS::UInteger>(roots.offset), 3);
                if (!pass.exact && !pass.split)
                    enc->setBuffer(peaks_binding.buffer, static_cast<NS::UInteger>(peaks_binding.offset), 4);
                enc->dispatchThreadgroups(
                    MTL::Size(pass.groups[0], pass.groups[1], pass.groups[2]),
                    MTL::Size(pipelines[i].threads, 1, 1));
                ++disp;
            }
        };

        std::mutex order;
        std::vector<char> loaded(bands, 0);
        size_t leading = 0, sent = 0;
        const auto commit_chunk = [&](size_t from_band, size_t to_band, bool is_final) {
            auto cb = std::make_unique<ChunkBatch>();
            cb->guard.event = lease.slot.event;
            AutoreleasePool pool;
            const uint64_t t_enc = uptime_ns();
            cb->guard.cmd = sq.queue->commandBuffer();
            if (!cb->guard.cmd) throw Error(SM_EBACKEND, "Metal FFT command buffer creation failed");
            cb->guard.cmd->retain();
            const bool is_first = !prepared_ready;
            if (is_first) {
                prepared = prepare_gpu_batch(context, bound, {});
                cb->guard.rollback = &prepared;
                for (const auto& w : prepared.waits)
                    cb->guard.cmd->encodeWait(static_cast<MTL::Event*>(w.event), w.value);
                if (!prepared.fills.empty()) {
                    MTL::BlitCommandEncoder* blit = cb->guard.cmd->blitCommandEncoder();
                    if (!blit) throw Error(SM_EBACKEND, "Metal blit encoder creation failed");
                    for (const auto& f : prepared.fills) {
                        blit->fillBuffer(static_cast<MTL::Buffer*>(f.metal_buffer),
                                         NS::Range(static_cast<NS::UInteger>(f.offset), static_cast<NS::UInteger>(f.bytes)),
                                         f.value);
                    }
                    blit->endEncoding();
                }
            }
            MTL::ComputeCommandEncoder* enc = cb->guard.cmd->computeCommandEncoder();
            if (!enc) throw Error(SM_EBACKEND, "Metal compute encoder creation failed");
            for (size_t b = from_band; b < to_band; ++b)
                encode_into(enc, plan.bands[b].passes, program.bands[b], cb->dispatches);
            if (is_final) encode_into(enc, plan.rest, program.rest, cb->dispatches);
            enc->endEncoding();
            if (is_final) cb->guard.cmd->encodeSignalEvent(lease.slot.event, done_ticket);
            if (is_first) {
                cb->guard.rollback = nullptr;
                prepared_ready = true;
            }
            cb->guard.committed = true;
            cb->submitted_ns = uptime_ns();
            cb->guard.cmd->commit();
            cb->encode_ns = cb->submitted_ns - t_enc;
            submitted.push_back(std::move(cb));
        };

        float peak = 0.0f;
        if (chunks == 1) {
            peak = load_linear(loader, plan, point_bytes);
            trace_mark("loaded");
            if (profile) profile->copy_in_ns = elapsed_ns(entered);
            check(peak);
            commit_chunk(0, bands, true);
        } else {
            peak = load_bands(loader, plan, point_bytes, [] {}, [&](uint32_t band) {
                std::lock_guard lock(order);
                loaded[band] = 1;
                while (leading < bands && loaded[leading]) ++leading;
                if (leading > sent && (leading == bands || leading * chunks / bands > sent * chunks / bands)) {
                    const size_t start = sent;
                    sent = leading;
                    commit_chunk(start, sent, sent == bands);
                }
            });
            trace_mark("loaded");
            if (profile) profile->copy_in_ns = elapsed_ns(entered);
            check(peak);
        }
        // Final CB signals done_ticket after all earlier CBs on this serial queue complete.
        auto& last_cb = *submitted.back();
        wait_stream_command(context, last_cb.guard, prepared, last_cb.submitted_ns, done_ticket,
                            last_cb.dispatches, profile, last_cb.encode_ns);
        uint64_t total_dispatches = 0;
        for (size_t i = 0; i + 1 < submitted.size(); ++i) {
            if (metal_validation_active()) {
                AutoreleasePool pool;
                submitted[i]->guard.cmd->waitUntilCompleted();
                if (submitted[i]->guard.cmd->status() != MTL::CommandBufferStatusCompleted)
                    throw Error(SM_EBACKEND, "Metal FFT command buffer failed: " +
                                                 metal_error(submitted[i]->guard.cmd->error()));
            }
            submitted[i]->guard.waited = true;
            total_dispatches += submitted[i]->dispatches;
        }
        if (submitted.size() > 1) record_gpu(context, 0, submitted.size() - 1, total_dispatches, 0);
        return std::move(buffers[static_cast<size_t>(Slot::result)]);
    }
}

void transpose_c128(sm_context* context, const sm_buffer* src, const sm_buffer* dst,
                    uint64_t batch, uint64_t rows, uint64_t cols, int32_t exp_shift) {
    if (!src || !dst || src == dst) throw Error(SM_EINVAL, "invalid transpose buffers");
    if (exp_shift > 0 || exp_shift < -1074) throw Error(SM_EINVAL, "unsupported transpose exponent shift");
    if (!batch || !rows || !cols) return;
    if (batch > 65535u || rows > UINT32_MAX || cols > UINT32_MAX)
        throw Error(SM_ENOTSUP, "transpose dimensions exceed Metal grid limits");
    gpu::Binding src_bind = gpu::bind(src, context);
    src_bind.offset = device_view(src, context).offset;
    gpu::Binding dst_bind = gpu::bind(dst, context);
    dst_bind.offset = device_view(dst, context).offset;
    static MTL::ComputePipelineState* const state = gpu::resolve_pipeline("sm_fft_transpose_c128");
    MSFFTTransposeParams params{};
    params.rows = static_cast<uint32_t>(rows);
    params.cols = static_cast<uint32_t>(cols);
    params.exp_shift = exp_shift;
    const uint64_t gx = (cols + 15u) / 16u;
    const uint64_t gy = (rows + 15u) / 16u;
    if (gx > 65535u || gy > 65535u)
        throw Error(SM_ENOTSUP, "transpose tile grid exceeds Metal limits");
    const gpu::IndexedBuffer bound[] = {{0, src_bind}, {1, dst_bind}};
    const gpu::IndexedBytes bytes[] = {{2, &params, sizeof(params)}};
    gpu::Grid grid;
    grid.groups[0] = gx;
    grid.groups[1] = gy;
    grid.groups[2] = batch;
    grid.threads[0] = 256;

    // Fast 0-gate Rendezvous on the main command queue (~1 us coherent(system) poll,
    // zero secondary-queue cold wake and zero waitUntilCompleted() IOKit lag).
    if (gpu::rendezvous_available()) {
        gpu::Batch batch_cmd(context);
        gpu::Rendezvous meeting(context, batch_cmd, 0);
        batch_cmd.dispatch_indexed(state, bound, 2, bytes, 1, grid);
        meeting.encode_done();
        batch_cmd.commit();
        if (meeting.finish()) return;
    }
    gpu::Batch batch_cmd(context);
    batch_cmd.dispatch_indexed(state, bound, 2, bytes, 1, grid);
    batch_cmd.commit_and_wait();
}
} // namespace sm::detail::fft::stream
