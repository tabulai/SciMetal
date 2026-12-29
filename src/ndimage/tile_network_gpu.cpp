// Selection networks on the GPU: see tile_network_gpu.hpp. The kernels are
// written at run time for the call's footprint, rank and types, compiled on a
// thread of their own, and kept for the life of the process.
#include "tile_network_gpu.hpp"
#include "core/device_io.hpp"
#include "extended_input.hpp"
#include "order_simd.hpp"
#include "tile_network_metal.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace sm::detail::ndimage {
namespace {

using tiles::Params;
using tiles::Store;
using tiles::Value;

struct Kernel {
    enum State { Pending, Ready, Unavailable } state = Pending;
    std::array<uint32_t, 3> tile{}, box{};
    Value value = Value::Float32;
    Store store = Store::Float32;
    std::unique_ptr<tiles::Program> program; // kept only for Float32 lazy exact-kernel compile
    MTL::ComputePipelineState* pipeline = nullptr; // exact for ints, native-float for Float32
    std::atomic<MTL::ComputePipelineState*> exact_pipeline{nullptr};
    std::mutex exact_mutex;

    MTL::ComputePipelineState* get_exact() {
        if (value != Value::Float32) return pipeline;
        if (auto* p = exact_pipeline.load(std::memory_order_acquire)) return p;
        std::lock_guard lock(exact_mutex);
        if (auto* p = exact_pipeline.load(std::memory_order_relaxed)) return p;
        const auto pipelines = gpu::compile_pipelines(tiles::kernel_source(*program, value, store, /*native_float=*/false), {"filter"});
        exact_pipeline.store(pipelines[0], std::memory_order_release);
        return pipelines[0];
    }

    // An input the network must leave to the general kernels has cost part of a call
    // by then. After two in a row only some of the calls try again, each 4th to 16th.
    std::atomic<uint32_t> refusals{0}, skipped{0};
    std::atomic<bool> promised{false}; // to a caller that chose its route by it
    bool worth_trying() {
        const uint32_t row = std::min(refusals.load(std::memory_order_relaxed), 4u);
        return row < 2 || (skipped.fetch_add(1, std::memory_order_relaxed) + 1) % (1u << row) == 0;
    }
};

struct Job {
    tiles::Window window;
    std::array<uint32_t, 3> room{}; // for the tiles
    uint32_t rank = 0;
    Value value = Value::Float32;
    Store store = Store::Float32;
    std::shared_ptr<Kernel> kernel;
};

// Networks are built and compiled one after another on a thread of their own.
class Compiler {
public:
    static Compiler& instance() {
        gpu::require_runtime(); // before this object, so that it is destroyed after it
        static Compiler compiler;
        return compiler;
    }

    // The kernel for a job, or null while (or if) there is none; waits up to
    // `patience` for one that is on its way.
    std::shared_ptr<Kernel> find(const std::string& key, Job&& job, std::chrono::microseconds patience) {
        std::unique_lock lock(mutex_);
        auto entry = entries_.find(key);
        if (entry == entries_.end()) {
            // A program that goes through footprint after footprint stays with
            // the general kernels rather than fill the memory with others.
            if (entries_.size() >= most_kernels || jobs_.size() >= most_waiting) return nullptr;
            entry = entries_.emplace(key, std::make_shared<Kernel>()).first;
            job.kernel = entry->second;
            jobs_.push_back(std::move(job));
            if (!thread_) thread_ = new std::thread([this] { work(); });
            wake_.notify_one();
        }
        const std::shared_ptr<Kernel> kernel = entry->second;
        if (kernel->state == Kernel::Pending)
            done_.wait_for(lock, patience, [&] { return kernel->state != Kernel::Pending; });
        return kernel->state == Kernel::Ready ? kernel : nullptr;
    }

private:
    static constexpr size_t most_kernels = 512, most_waiting = 8;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<Job> jobs_;
    std::unordered_map<std::string, std::shared_ptr<Kernel>> entries_;
    std::thread* thread_ = nullptr;
    bool stop_ = false;
    const pid_t process_ = ::getpid();

    ~Compiler() {
        if (!thread_ || ::getpid() != process_) return; // a forked child has no such thread
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
            wake_.notify_one();
        }
        // Discard queued jobs, but the active compilation still needs both
        // this object's synchronization primitives and the Metal runtime.
        thread_->join();
        delete thread_;
    }

    void work() {
        std::unique_lock lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
            if (stop_) break;
            const Job job = std::move(jobs_.front());
            jobs_.pop_front();
            lock.unlock();
            Kernel::State state = Kernel::Unavailable;
            try {
                if (auto program = tiles::build_for_gpu(job.window, job.rank, job.value == Value::Float32, job.room)) {
                    const bool native_float = job.value == Value::Float32;
                    const auto pipelines = gpu::compile_pipelines(
                        tiles::kernel_source(*program, job.value, job.store, native_float), {"filter"});
                    job.kernel->value = job.value;
                    job.kernel->store = job.store;
                    job.kernel->tile = program->tile;
                    job.kernel->box = program->box;
                    job.kernel->pipeline = pipelines[0];
                    if (native_float) job.kernel->program = std::move(program);
                    state = Kernel::Ready;
                }
            } catch (...) { // the general kernels go on serving this filter
            }
            lock.lock();
            job.kernel->state = state;
            done_.notify_all();
        }
    }
};

// SCIMETAL_RANK_NETWORKS=0 turns the route off; =2 always waits for the
// compilation and takes arrays of any size, for tests and measurements.
int network_setting() {
    static const int setting = [] {
        const char* text = std::getenv("SCIMETAL_RANK_NETWORKS");
        return text && *text ? std::atoi(text) : 1;
    }();
    return setting;
}

std::atomic<uint64_t> served_calls{0};

// Describes the filter as a job; false when no network can serve it.
bool describe(const NetworkFilter& filter, Job& job, ExtendedLayout& layout, std::string& key) {
    const uint32_t ndim = filter.shape.ndim;
    const size_t size = filter.taps.taps.size();
    if (!ndim || ndim > 3 || size < 2 || size > tiles::max_points || filter.taps.has_structure) return false;
    const uint32_t front = 3 - ndim; // axes the array does not have
    layout.mode = filter.mode;
    uint64_t points = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        int64_t low = INT64_MAX, high = INT64_MIN;
        for (const MorphTap& tap : filter.taps.taps) {
            low = std::min(low, tap.coord[d]);
            high = std::max(high, tap.coord[d]);
        }
        const uint64_t extent = static_cast<uint64_t>(high - low) + 1;
        if (extent > tiles::max_points || (points *= extent) > tiles::max_points) return false;
        layout.dims[front + d] = static_cast<int64_t>(filter.shape.dims[d]);
        layout.start[front + d] = low;
        layout.extent[front + d] = static_cast<int64_t>(extent);
        job.window.extent[front + d] = static_cast<uint32_t>(extent);
    }
    std::vector<uint8_t> present(points, 0);
    for (const MorphTap& tap : filter.taps.taps) {
        std::array<uint16_t, 3> at{0, 0, 0};
        for (uint32_t d = 0; d < ndim; ++d) at[front + d] = static_cast<uint16_t>(tap.coord[d] - layout.start[front + d]);
        uint8_t& seen = present[(at[0] * job.window.extent[1] + at[1]) * job.window.extent[2] + at[2]];
        if (seen) return false; // a singleton axis folds its taps onto each other
        seen = 1;
        job.window.taps.push_back(at);
    }
    job.rank = filter.rank;
    if (filter.in_dtype == filter.out_dtype) {
        switch (filter.in_dtype) {
        case SM_BOOL:
        case SM_UINT8: job.value = Value::UInt8; break;
        case SM_INT8: job.value = Value::Int8; break;
        case SM_UINT16: job.value = Value::UInt16; break;
        case SM_INT16: job.value = Value::Int16; break;
        default: break;
        }
    }
    if (job.value != Value::Float32) job.store = Store::Native;
    else if (filter.out_dtype == SM_FLOAT64) job.store = Store::Float64;
    else if (filter.out_dtype == SM_INT32 && array::is_integer(filter.in_dtype)) job.store = Store::Int32;
    else if (filter.out_dtype == SM_UINT32 && array::is_unsigned_int(filter.in_dtype)) job.store = Store::UInt32;
    for (int d = 0; d < 3; ++d) job.room[d] = static_cast<uint32_t>(std::min<int64_t>(layout.dims[d], tiles::longest_tile));
    const uint32_t head[] = {filter.rank, static_cast<uint32_t>(job.value), static_cast<uint32_t>(job.store),
                             job.window.extent[0], job.window.extent[1], job.window.extent[2], job.room[0], job.room[1], job.room[2]};
    key.assign(reinterpret_cast<const char*>(head), sizeof head);
    key.append(present.begin(), present.end());
    return true;
}

bool has_network(const NetworkFilter& filter, Job& job, ExtendedLayout& layout, std::string& key) {
    const int setting = network_setting();
    const uint64_t elements = filter.shape.elements;
    if (setting == 0 || (setting == 1 && elements < (uint64_t{1} << 14)) || std::isnan(filter.cval)) return false;
    // Kernels index with 32 bits, and the margins of a thin array can be many times its size.
    return describe(filter, job, layout, key) && layout.elements() <= INT32_MAX &&
           static_cast<uint64_t>(layout.elements()) <= 4 * elements + (1 << 16);
}

void encode(sm_context* context, gpu::Batch& batch, MTL::ComputePipelineState* pso, const Params& params,
            const sm_buffer* source, const sm_buffer* output, const sm_buffer* mixed) {
    const uint32_t capacity = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup());
    uint32_t wide = 16, high = 16;
    // Threads beyond the last tile would be idle: most of them for the colours of an image.
    if (params.tiles[2] < wide) wide = std::max(params.tiles[2], 1u), high = std::max(256 / wide / 32 * 32, 16u);
    while (wide * high > capacity && high > 1) high /= 2;
    while (wide * high > capacity && wide > 1) wide /= 2;
    gpu::Grid grid;
    grid.threads[0] = wide;
    grid.threads[1] = high;
    grid.groups[0] = (params.tiles[2] + wide - 1) / wide;
    grid.groups[1] = (params.tiles[1] + high - 1) / high;
    grid.groups[2] = params.tiles[0];
    const gpu::Binding buffers[] = {gpu::bind(source, context), gpu::bind(output, context), gpu::bind(mixed, context)};
    batch.dispatch(pso, &params, sizeof params, buffers, 3, grid);
}

// Runs an input that lies in device memory already, such as an earlier result:
// windows inside the array read it in place, and only the outputs near its
// edges need extended copies. False when the values need the general kernels;
// nothing when the array is too small to have an inside.
std::optional<bool> run_in_place(sm_context* context, const NetworkFilter& filter, const sm_array& input,
                                 const BufferPtr& owned, const ExtendedLayout& layout, Kernel& kernel, bool native,
                                 const void* constant, const sm_buffer* output, const sm_buffer* mixed) {
    std::array<int64_t, 3> low{}, high{}; // the outputs whose windows stay inside
    for (int d = 0; d < 3; ++d) {
        low[d] = std::max<int64_t>(0, -layout.start[d]);
        high[d] = layout.dims[d] - std::max<int64_t>(0, layout.start[d] + layout.extent[d] - 1);
        if (high[d] - low[d] < kernel.tile[d]) return std::nullopt;
    }
    std::vector<ExtendedLayout> boxes; // all the others
    for (int d = 0; d < 3; ++d) {
        ExtendedLayout box = layout;
        for (int e = 0; e < 3; ++e) {
            box.first[e] = e < d ? low[e] : 0;
            box.count[e] = e < d ? high[e] - low[e] : layout.dims[e];
        }
        const int64_t tile = kernel.tile[d];
        if (low[d] > 0) {
            box.count[d] = std::max(low[d], tile);
            boxes.push_back(box);
        }
        if (high[d] < layout.dims[d]) {
            box.count[d] = std::max(layout.dims[d] - high[d], tile);
            box.first[d] = layout.dims[d] - box.count[d];
            boxes.push_back(box);
        }
    }
    const auto region = [&](const std::array<int64_t, 3>& first, const std::array<int64_t, 3>& count, int64_t row,
                            int64_t plane, int64_t base) {
        Params params{};
        for (int d = 0; d < 3; ++d) {
            const int64_t tile = kernel.tile[d];
            params.dims[d] = static_cast<uint32_t>(layout.dims[d]);
            params.tiles[d] = static_cast<uint32_t>((count[d] + tile - 1) / tile);
            params.first[d] = static_cast<int32_t>(first[d]);
            params.last[d] = static_cast<int32_t>(first[d] + count[d] - tile);
        }
        params.row = static_cast<int32_t>(row);
        params.plane = static_cast<int32_t>(plane);
        params.base = static_cast<int32_t>(base);
        params.negative_zero = filter.loose ? 0 : 1; // unknown
        return params;
    };

    // Resident GPU inputs are not pre-scanned for -0.0; always use the exact key() kernel
    // for float32 so -0.0 < +0.0 matches CPU/non-resident calls bit-for-bit.
    MTL::ComputePipelineState* const pso = native ? kernel.pipeline : kernel.get_exact();
    std::unique_ptr<gpu::Input> single;
    if (!native) single = std::make_unique<gpu::Input>(context, input, filter.shape, /*raw_bool=*/true);
    BufferPtr edges;
    gpu::Batch inside(context), border(context); // destroyed first: they wait
    if (single) single->encode(inside);
    const int64_t row = layout.dims[2], plane = layout.dims[1] * row;
    encode(context, inside, pso,
           region(low, {high[0] - low[0], high[1] - low[1], high[2] - low[2]}, row, plane,
                  layout.start[0] * plane + layout.start[1] * row + layout.start[2]),
           single ? single->get() : owned.get(), output, mixed);
    inside.commit();
    if (!boxes.empty()) {
        edges = load_boxes(context, input, boxes, native, constant);
        int64_t offset = 0;
        for (const ExtendedLayout& box : boxes) {
            const int64_t box_row = box.length(2), box_plane = box.length(1) * box_row;
            encode(context, border, pso,
                   region(box.first, box.count, box_row, box_plane,
                          offset - box.first[0] * box_plane - box.first[1] * box_row - box.first[2]),
                   edges.get(), output, mixed);
            offset += box.elements();
        }
        border.commit_and_wait();
    }
    inside.wait();
    if (!single) return true;
    return single->refusal([&](const array::ConvertReport& report) -> std::string {
        const char* error = report.filter_input_range_error();
        return error ? error : report.has_nonfinite && !filter.specials ? "not finite" : "";
    }, true).empty();
}

// Fast parallel NEON stnp loader for a contiguous slice [begin, end) of host input -> Metal buffer.
// Tracks exact ConvertReport fields + whether any -0.0 was seen so GPU bands can safely use
// native_float when no -0.0 or nonfinite exists in the band's input range!
struct BandScan {
    double max_finite = 0.0;
    bool has_nonfinite = false;
    bool overflowed = false;
    bool has_neg_zero = false;
};

BandScan load_band_contig(const sm_array& input, void* dst_raw, uint64_t begin, uint64_t end, bool native) {
    BandScan out;
    const uint64_t count = end - begin;
    if (!count) return out;
    if (native) {
        const uint64_t esz = array::dtype_size(input.dtype);
        const auto* src = static_cast<const uint8_t*>(input.data) + begin * esz;
        auto* dst = static_cast<uint8_t*>(dst_raw) + begin * esz;
        const uint64_t bytes = count * esz;
        parallel::parallel_for(bytes, uint64_t{65536}, [&](unsigned, uint64_t b0, uint64_t b1) {
            uint64_t i = b0;
            using L = simd::Lanes<uint8_t>;
            for (; i + 32 <= b1; i += 32) {
                const auto v0 = L::load(src + i);
                const auto v1 = L::load(src + i + 16);
                simd::store_pair<uint8_t, true>(dst + i, v0, v1);
            }
            if (i < b1) std::memcpy(dst + i, src + i, b1 - i);
            simd::stream_fence();
        });
        return out;
    }

    struct alignas(128) LaneScan {
        double max_finite = 0.0;
        bool has_nonfinite = false, overflowed = false, has_neg_zero = false;
    };
    LaneScan lanes[parallel::max_lanes];
    auto* dst = static_cast<float*>(dst_raw);

    if (input.dtype == SM_FLOAT32) {
        const auto* src = static_cast<const float*>(input.data);
        parallel::parallel_for(count, uint64_t{16384}, [&](unsigned lane, uint64_t i0, uint64_t i1) {
            const float* s = src + begin + i0;
            float* d = dst + begin + i0;
            uint64_t n = i1 - i0;
            uint64_t i = 0;
#if defined(__aarch64__)
            const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
            const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
            const uint32x4_t negz_mask = vdupq_n_u32(0x80000000u);
            uint32x4_t vmax_bits = vdupq_n_u32(0u);
            uint32x4_t vnf = vdupq_n_u32(0u);
            uint32x4_t vnz = vdupq_n_u32(0u);
            for (; i + 8 <= n; i += 8) {
                const float32x4_t f0 = vld1q_f32(s + i);
                const float32x4_t f1 = vld1q_f32(s + i + 4);
                simd::store_pair<float, true>(d + i, f0, f1);
                const uint32x4_t u0 = vreinterpretq_u32_f32(f0);
                const uint32x4_t u1 = vreinterpretq_u32_f32(f1);
                const uint32x4_t a0 = vandq_u32(u0, abs_mask);
                const uint32x4_t a1 = vandq_u32(u1, abs_mask);
                const uint32x4_t nf0 = vcgeq_u32(a0, exp_mask);
                const uint32x4_t nf1 = vcgeq_u32(a1, exp_mask);
                vnf = vorrq_u32(vnf, vorrq_u32(nf0, nf1));
                vnz = vorrq_u32(vnz, vorrq_u32(vceqq_u32(u0, negz_mask), vceqq_u32(u1, negz_mask)));
                vmax_bits = vmaxq_u32(vmax_bits, vbicq_u32(a0, nf0));
                vmax_bits = vmaxq_u32(vmax_bits, vbicq_u32(a1, nf1));
            }
            const uint32_t max_b = vmaxvq_u32(vmax_bits);
            double mf = static_cast<double>(std::bit_cast<float>(max_b));
            bool nf = vmaxvq_u32(vnf) != 0;
            bool nz = vmaxvq_u32(vnz) != 0;
#else
            double mf = 0.0;
            bool nf = false, nz = false;
#endif
            for (; i < n; ++i) {
                const float v = s[i];
                d[i] = v;
                const uint32_t u = std::bit_cast<uint32_t>(v);
                const uint32_t a = u & 0x7FFFFFFFu;
                if (a >= 0x7F800000u) nf = true;
                else mf = std::max(mf, static_cast<double>(std::bit_cast<float>(a)));
                if (u == 0x80000000u) nz = true;
            }
            simd::stream_fence();
            lanes[lane].max_finite = std::max(lanes[lane].max_finite, mf);
            lanes[lane].has_nonfinite |= nf;
            lanes[lane].has_neg_zero |= nz;
        });
    } else if (input.dtype == SM_FLOAT64) {
        const auto* src = static_cast<const double*>(input.data);
        constexpr double ovf_lim = 0x1.ffffffp127;
        parallel::parallel_for(count, uint64_t{8192}, [&](unsigned lane, uint64_t i0, uint64_t i1) {
            const double* s = src + begin + i0;
            float* d = dst + begin + i0;
            uint64_t n = i1 - i0;
            uint64_t i = 0;
#if defined(__aarch64__)
            const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
            const uint64x2_t abs_mask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
            const uint64x2_t negz_mask = vdupq_n_u64(0x8000000000000000ULL);
            const float64x2_t vzero = vdupq_n_f64(0.0);
            float64x2_t vmax_f = vzero;
            uint64x2_t vnf = vdupq_n_u64(0ULL);
            uint64x2_t vnz = vdupq_n_u64(0ULL);
            for (; i + 8 <= n; i += 8) {
                const float64x2_t d0 = vld1q_f64(s + i + 0);
                const float64x2_t d1 = vld1q_f64(s + i + 2);
                const float64x2_t d2 = vld1q_f64(s + i + 4);
                const float64x2_t d3 = vld1q_f64(s + i + 6);
                const float32x4_t f0 = vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1));
                const float32x4_t f1 = vcombine_f32(vcvt_f32_f64(d2), vcvt_f32_f64(d3));
                simd::store_pair<float, true>(d + i, f0, f1);
                const uint64x2_t u0 = vreinterpretq_u64_f64(d0), u1 = vreinterpretq_u64_f64(d1);
                const uint64x2_t u2 = vreinterpretq_u64_f64(d2), u3 = vreinterpretq_u64_f64(d3);
                const uint64x2_t a0 = vandq_u64(u0, abs_mask), a1 = vandq_u64(u1, abs_mask);
                const uint64x2_t a2 = vandq_u64(u2, abs_mask), a3 = vandq_u64(u3, abs_mask);
                const uint64x2_t nf0 = vcgeq_u64(a0, exp_mask), nf1 = vcgeq_u64(a1, exp_mask);
                const uint64x2_t nf2 = vcgeq_u64(a2, exp_mask), nf3 = vcgeq_u64(a3, exp_mask);
                vnf = vorrq_u64(vnf, vorrq_u64(vorrq_u64(nf0, nf1), vorrq_u64(nf2, nf3)));
                vnz = vorrq_u64(vnz, vorrq_u64(vorrq_u64(vceqq_u64(u0, negz_mask), vceqq_u64(u1, negz_mask)),
                                               vorrq_u64(vceqq_u64(u2, negz_mask), vceqq_u64(u3, negz_mask))));
                const float64x2_t m0 = vbslq_f64(nf0, vzero, vreinterpretq_f64_u64(a0));
                const float64x2_t m1 = vbslq_f64(nf1, vzero, vreinterpretq_f64_u64(a1));
                const float64x2_t m2 = vbslq_f64(nf2, vzero, vreinterpretq_f64_u64(a2));
                const float64x2_t m3 = vbslq_f64(nf3, vzero, vreinterpretq_f64_u64(a3));
                vmax_f = vmaxq_f64(vmax_f, vmaxq_f64(vmaxq_f64(m0, m1), vmaxq_f64(m2, m3)));
            }
            double mf = std::max(vgetq_lane_f64(vmax_f, 0), vgetq_lane_f64(vmax_f, 1));
            bool nf = (vgetq_lane_u64(vnf, 0) | vgetq_lane_u64(vnf, 1)) != 0;
            bool nz = (vgetq_lane_u64(vnz, 0) | vgetq_lane_u64(vnz, 1)) != 0;
#else
            double mf = 0.0;
            bool nf = false, nz = false;
#endif
            for (; i < n; ++i) {
                const double v = s[i];
                d[i] = static_cast<float>(v);
                const uint64_t u = std::bit_cast<uint64_t>(v);
                const uint64_t a = u & 0x7FFFFFFFFFFFFFFFULL;
                if (a >= 0x7FF0000000000000ULL) nf = true;
                else mf = std::max(mf, std::bit_cast<double>(a));
                if (u == 0x8000000000000000ULL) nz = true;
            }
            simd::stream_fence();
            lanes[lane].max_finite = std::max(lanes[lane].max_finite, mf);
            lanes[lane].has_nonfinite |= nf;
            lanes[lane].has_neg_zero |= nz;
            lanes[lane].overflowed |= (mf >= ovf_lim);
        });
    }
    for (const LaneScan& l : lanes) {
        out.max_finite = std::max(out.max_finite, l.max_finite);
        out.has_nonfinite |= l.has_nonfinite;
        out.overflowed |= l.overflowed;
        out.has_neg_zero |= l.has_neg_zero;
    }
    return out;
}

// Fast banded contiguous in-place execution for non-resident host arrays (f32, f64, native ints):
// avoids row-by-row padded load_extended (~0.6ms overhead!), streams with 16-P-core NEON stnp
// directly into a contiguous Metal buffer, overlaps GPU interior bands at 10%/50%/100%, and
// copies only thin border boxes (<0.5% of the array)!
std::optional<bool> run_banded_in_place(sm_context* context, const NetworkFilter& filter, const sm_array& input,
                                        const ExtendedLayout& layout, Kernel& kernel, bool native,
                                        const void* constant, const sm_buffer* output, const sm_buffer* mixed) {
    if (!native && input.dtype != SM_FLOAT32 && input.dtype != SM_FLOAT64) return std::nullopt;
    std::array<int64_t, 3> low{}, high{};
    for (int d = 0; d < 3; ++d) {
        low[d] = std::max<int64_t>(0, -layout.start[d]);
        high[d] = layout.dims[d] - std::max<int64_t>(0, layout.start[d] + layout.extent[d] - 1);
        if (high[d] - low[d] < kernel.tile[d]) return std::nullopt;
    }
    std::vector<ExtendedLayout> boxes;
    for (int d = 0; d < 3; ++d) {
        ExtendedLayout box = layout;
        for (int e = 0; e < 3; ++e) {
            box.first[e] = e < d ? low[e] : 0;
            box.count[e] = e < d ? high[e] - low[e] : layout.dims[e];
        }
        const int64_t tile = kernel.tile[d];
        if (low[d] > 0) {
            box.count[d] = std::max(low[d], tile);
            boxes.push_back(box);
        }
        if (high[d] < layout.dims[d]) {
            box.count[d] = std::max(layout.dims[d] - high[d], tile);
            box.first[d] = layout.dims[d] - box.count[d];
            boxes.push_back(box);
        }
    }
    const auto region = [&](const std::array<int64_t, 3>& first, const std::array<int64_t, 3>& count, int64_t row,
                            int64_t plane, int64_t base, bool neg_zero) {
        Params params{};
        for (int d = 0; d < 3; ++d) {
            const int64_t tile = kernel.tile[d];
            params.dims[d] = static_cast<uint32_t>(layout.dims[d]);
            params.tiles[d] = static_cast<uint32_t>((count[d] + tile - 1) / tile);
            params.first[d] = static_cast<int32_t>(first[d]);
            params.last[d] = static_cast<int32_t>(first[d] + count[d] - tile);
        }
        params.row = static_cast<int32_t>(row);
        params.plane = static_cast<int32_t>(plane);
        params.base = static_cast<int32_t>(base);
        params.negative_zero = (!filter.loose && neg_zero) ? 1 : 0;
        return params;
    };

    const uint64_t elements = filter.shape.elements;
    const uint64_t elem_bytes = native ? array::dtype_size(input.dtype) : sizeof(float);
    const BufferPtr single = array::allocate(context, elements * elem_bytes);
    void* const single_ptr = mutable_data(single.get());
    const int64_t row = layout.dims[2], plane = layout.dims[1] * row;
    const int64_t in_base = layout.start[0] * plane + layout.start[1] * row + layout.start[2];
    const std::array<int64_t, 3> in_count{high[0] - low[0], high[1] - low[1], high[2] - low[2]};
    const int slow = layout.dims[0] > 1 ? 0 : 1;
    const uint64_t total_slices = static_cast<uint64_t>(layout.dims[slow]);
    const uint64_t slice_elems = static_cast<uint64_t>(slow == 0 ? plane : row);
    const int64_t reach_end = layout.start[slow] + layout.extent[slow] - 1;
    const uint64_t input_bytes = elements * array::dtype_size(input.dtype);
    const double shares_3[] = {0.10, 0.50, 1.00};
    const double shares_2[] = {0.15, 1.00};
    const double* schedule = input_bytes >= (uint64_t{32} << 20) ? shares_3 : shares_2;
    const size_t n_bands = total_slices >= 64 ? (input_bytes >= (uint64_t{32} << 20) ? 3u : 2u) : 1u;

    BandScan total_scan;
    std::vector<std::unique_ptr<gpu::Batch>> batches;
    BufferPtr edges;
    int64_t done_y = low[slow];
    bool abort_bad = false;

    for (size_t b = 0; b < n_bands; ++b) {
        const bool is_last = (b + 1 == n_bands);
        const uint64_t s0 = b == 0 ? 0 : static_cast<uint64_t>(total_slices * schedule[b - 1]);
        const uint64_t s1 = is_last ? total_slices : static_cast<uint64_t>(total_slices * schedule[b]);
        const BandScan bs = load_band_contig(input, single_ptr, s0 * slice_elems, s1 * slice_elems, native);
        total_scan.max_finite = std::max(total_scan.max_finite, bs.max_finite);
        total_scan.has_nonfinite |= bs.has_nonfinite;
        total_scan.overflowed |= bs.overflowed;
        total_scan.has_neg_zero |= bs.has_neg_zero;
        if (!native && (total_scan.overflowed || (total_scan.has_nonfinite && !filter.specials))) {
            abort_bad = true;
            break;
        }

        int64_t ready_y = is_last ? high[slow] : std::min<int64_t>(high[slow], static_cast<int64_t>(s1) - reach_end);
        if (!is_last && ready_y > done_y) {
            const int64_t step = kernel.tile[slow];
            ready_y = done_y + (ready_y - done_y) / step * step;
        }
        if (ready_y > done_y && (is_last || ready_y - done_y >= kernel.tile[slow])) {
            std::array<int64_t, 3> f = low, c = in_count;
            f[slow] = done_y;
            c[slow] = ready_y - done_y;
            if (c[slow] >= kernel.tile[slow]) {
                MTL::ComputePipelineState* const pso =
                    (!native && (total_scan.has_neg_zero || total_scan.has_nonfinite)) ? kernel.get_exact() : kernel.pipeline;
                auto batch = std::make_unique<gpu::Batch>(context);
                encode(context, *batch, pso, region(f, c, row, plane, in_base, total_scan.has_neg_zero), single.get(), output, mixed);
                batch->commit();
                batches.push_back(std::move(batch));
                done_y = ready_y;
            }
        }
    }
    if (!abort_bad && done_y < high[slow]) {
        std::array<int64_t, 3> f = low, c = in_count;
        f[slow] = done_y;
        c[slow] = high[slow] - done_y;
        MTL::ComputePipelineState* const pso =
            (!native && (total_scan.has_neg_zero || total_scan.has_nonfinite)) ? kernel.get_exact() : kernel.pipeline;
        auto batch = std::make_unique<gpu::Batch>(context);
        encode(context, *batch, pso, region(f, c, row, plane, in_base, total_scan.has_neg_zero), single.get(), output, mixed);
        batch->commit();
        batches.push_back(std::move(batch));
    }
    if (!abort_bad && !boxes.empty()) {
        edges = load_boxes(context, input, boxes, native, constant);
        const bool cval_neg0 =
            !native && filter.mode == SM_NDIMAGE_CONSTANT && filter.cval == 0.0f && std::signbit(filter.cval);
        const bool border_neg0 = total_scan.has_neg_zero || cval_neg0;
        const bool border_nf =
            total_scan.has_nonfinite || (!native && filter.mode == SM_NDIMAGE_CONSTANT && !std::isfinite(filter.cval));
        MTL::ComputePipelineState* const pso =
            (!native && (border_neg0 || border_nf)) ? kernel.get_exact() : kernel.pipeline;
        auto border = std::make_unique<gpu::Batch>(context);
        int64_t offset = 0;
        for (const ExtendedLayout& box : boxes) {
            const int64_t box_row = box.length(2), box_plane = box.length(1) * box_row;
            encode(context, *border, pso,
                   region(box.first, box.count, box_row, box_plane,
                          offset - box.first[0] * box_plane - box.first[1] * box_row - box.first[2],
                          border_neg0),
                   edges.get(), output, mixed);
            offset += box.elements();
        }
        border->commit();
        batches.push_back(std::move(border));
    }
    if (!batches.empty()) batches.back()->wait();
    batches.clear();
    if (abort_bad) return false;
    if (!native) {
        array::ConvertReport rep;
        rep.max_finite = total_scan.max_finite;
        rep.has_nonfinite = total_scan.has_nonfinite;
        rep.overflowed = total_scan.overflowed;
        if (rep.filter_input_range_error()) return false;
        if (rep.has_nonfinite && !filter.specials) return false;
    }
    return true;
}

} // namespace

bool gpu_network_ready(const NetworkFilter& filter, std::chrono::microseconds patience) {
    Job job;
    ExtendedLayout layout;
    std::string key;
    if (!has_network(filter, job, layout, key)) return false;
    if (network_setting() == 2) patience = std::chrono::minutes(1);
    const auto kernel = Compiler::instance().find(key, std::move(job), patience);
    if (!kernel || !kernel->worth_trying()) return false;
    kernel->promised.store(true, std::memory_order_relaxed);
    return true;
}

BufferPtr run_gpu_network(sm_context* context, const NetworkFilter& filter, const sm_array& input, bool* refused) {
    trace_mark("enter");
    const int setting = network_setting();
    const uint64_t elements = filter.shape.elements;
    Job job;
    ExtendedLayout layout;
    std::string key;
    if (!has_network(filter, job, layout, key)) return {};
    const Value value = job.value;
    const Store store = job.store;
    // The general kernels need about 0.04 ns for each element and tap. Only a
    // call that takes them longer than a compilation waits for one.
    std::chrono::microseconds patience(elements * filter.taps.taps.size() / 25'000);
    if (patience < std::chrono::milliseconds(50)) patience = {};
    if (setting == 2) patience = std::chrono::minutes(1);
    const auto kernel = Compiler::instance().find(key, std::move(job), patience);
    if (!kernel || !(kernel->promised.exchange(false, std::memory_order_relaxed) || kernel->worth_trying())) return {};
    Params params{};
    for (int d = 0; d < 3; ++d) {
        const uint32_t length = static_cast<uint32_t>(layout.dims[d]), tile = kernel->tile[d];
        if (length < tile) return {};
        params.dims[d] = length;
        params.tiles[d] = (length + tile - 1) / tile;
        params.last[d] = static_cast<int32_t>(length - tile);
    }
    params.row = static_cast<int32_t>(layout.length(2));
    params.plane = static_cast<int32_t>(layout.length(1) * layout.length(2));
    gpu::doorbell();

    const bool native = value != Value::Float32;
    const uint64_t out_width = native ? array::dtype_size(filter.in_dtype) : store == Store::Float64 ? 8 : 4;
    BufferPtr output = array::allocate(context, elements * out_width);
    BufferPtr mixed = array::allocate(context, 16);
    std::memset(mutable_data(mixed.get()), 0, 16);
    trace_mark("allocated");

    int64_t constant = 0; // cval in the type the kernel reads (little-endian)
    if (native) constant = static_cast<int64_t>(filter.cval);
    else std::memcpy(&constant, &filter.cval, sizeof filter.cval);
    const auto finish = [&](bool ordinary) -> BufferPtr {
        if (!ordinary || *reinterpret_cast<const uint32_t*>(read(mixed.get(), context).data)) {
            kernel->refusals.fetch_add(1, std::memory_order_relaxed);
            if (refused) *refused = true;
            return {};
        }
        kernel->refusals.store(0, std::memory_order_relaxed);
        served_calls.fetch_add(1, std::memory_order_relaxed);
        trace_mark("done");
        if (store != Store::Float32 || filter.out_dtype == SM_FLOAT32) return std::move(output);
        BufferPtr typed = array::allocate(context, elements * array::dtype_size(filter.out_dtype));
        array::ndimage_cast_from_float(reinterpret_cast<const float*>(read(output.get(), context).data), filter.out_dtype,
                                       mutable_data(typed.get()), elements, /*dense_safe=*/true);
        return typed;
    };
    if (native || !array::is_int_or_bool(input.dtype)) {
        if (const BufferPtr owned = find_owned(context, input.data, elements * array::dtype_size(input.dtype))) {
            if (const auto ordinary = run_in_place(context, filter, input, owned, layout, *kernel, native, &constant,
                                                   output.get(), mixed.get()))
                return finish(*ordinary);
        } else if (layout.dims[0] > 1 && elements >= (uint64_t{1} << 18)) {
            if (const auto ordinary = run_banded_in_place(context, filter, input, layout, *kernel, native, &constant,
                                                          output.get(), mixed.get()))
                return finish(*ordinary);
        }
    }

    // Tile rows (planes in 3-D) start as soon as their input is there, while
    // the rest is still being loaded.
    const BufferPtr source = array::allocate(context, static_cast<uint64_t>(layout.elements()) * (native ? out_width : 4));
    const int slow = layout.dims[0] > 1 ? 0 : 1;
    const uint32_t tile_rows = params.tiles[slow], tile = kernel->tile[slow], reach = kernel->box[slow];
    const uint32_t bands = elements >= (uint64_t{1} << 22) && tile_rows >= 64 ? 4 : 1;
    const bool try_float = !native;
    auto run_stream = [&](bool use_float, bool allow_specials) -> bool {
        std::vector<std::unique_ptr<gpu::Batch>> batches;
        uint32_t done = 0;
        const auto ready = [&](int64_t loaded, bool negative_zero) {
            uint32_t end = tile_rows;
            if (loaded < layout.length(slow)) {
                end = loaded < reach ? 0 : static_cast<uint32_t>((loaded - reach) / tile + 1) / 16 * 16;
                if (end <= done) return;
            }
            Params band = params;
            band.first[slow] = static_cast<int32_t>(done * tile);
            band.tiles[slow] = end - done;
            band.negative_zero = negative_zero && !filter.loose;
            done = end;
            MTL::ComputePipelineState* const pso =
                (use_float && !negative_zero) ? kernel->pipeline : kernel->get_exact();
            batches.push_back(std::make_unique<gpu::Batch>(context));
            encode(context, *batches.back(), pso, band, source.get(), output.get(), mixed.get());
            batches.back()->commit();
        };
        const bool ok = load_extended(input, layout, native, allow_specials, &constant, source.get(), bands, ready);
        if (ok && !batches.empty()) batches.back()->wait();
        batches.clear();
        return ok;
    };
    bool ordinary = run_stream(try_float, try_float ? false : filter.specials);
    if (!ordinary && try_float && filter.specials) {
        // Rare path: input holds NaN/Inf in specials mode; re-run with exact int-key kernel.
        std::memset(mutable_data(mixed.get()), 0, 16);
        ordinary = run_stream(false, true);
    }
    trace_mark("loaded");
    trace_mark("waited");
    return finish(ordinary);
}

uint64_t network_calls_served() noexcept { return served_calls.load(std::memory_order_relaxed); }

} // namespace sm::detail::ndimage
