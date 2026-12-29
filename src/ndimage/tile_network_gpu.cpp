// Selection networks on the GPU: see tile_network_gpu.hpp. The kernels are
// written at run time for the call's footprint, rank and types, compiled on a
// thread of their own, and kept for the life of the process.
#include "tile_network_gpu.hpp"
#include "core/device_io.hpp"
#include "extended_input.hpp"
#include "filters.hpp"
#include "kernels/sm_kernels.h"
#include "order_simd.hpp"
#include "tile_network_metal.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/storage.hpp"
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

bool network_can_wait_flag() noexcept {
    static const bool ok = []() noexcept {
        const char* val = std::getenv("MTL_SHADER_VALIDATION");
        if (val && *val && std::strcmp(val, "0") != 0) return false;
        const char* dbg = std::getenv("MTL_DEBUG_LAYER");
        if (dbg && *dbg && std::strcmp(dbg, "0") != 0) return false;
        const char* sync = std::getenv("SCIMETAL_GPU_SYNC");
        if (sync && (std::strcmp(sync, "wait") == 0 || std::strcmp(sync, "off") == 0 || std::strcmp(sync, "0") == 0)) return false;
        const char* tr = std::getenv("SCIMETAL_GPU_TRACE");
        if (tr && *tr && std::strcmp(tr, "0") != 0) return false;
        return true;
    }();
    return ok;
}
uint32_t next_network_ticket() noexcept {
    static std::atomic<uint32_t> seq{1};
    uint32_t t = seq.fetch_add(1, std::memory_order_relaxed);
    if (!t) t = seq.fetch_add(1, std::memory_order_relaxed);
    return t;
}
void encode_network_gate(sm_context* context, gpu::Batch& batch, const sm_buffer* flag_buf, uint32_t ticket) {
    static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
    const SMGateParams gp{ticket, 0};
    const gpu::Binding gb = gpu::bind(flag_buf, context);
    batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
}

struct Kernel {
    enum State { Pending, Ready, Unavailable } state = Pending;
    std::array<uint32_t, 3> tile{}, box{};
    std::array<uint32_t, 3> recover_tg{0, 0, 0}; // non-zero when recover uses fixed TG tile (tx, ty, tz)
    Value value = Value::Float32;
    Store store = Store::Float32;
    std::unique_ptr<tiles::Program> program; // kept only for Float32 lazy exact-kernel compile
    MTL::ComputePipelineState* pipeline = nullptr; // exact for ints, native-float for Float32, filter_hi for Float64
    MTL::ComputePipelineState* recover_pipeline = nullptr; // Float64 phase-2 exact lo recovery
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
                const bool wide = job.value == Value::Float32 || job.value == Value::Float64;
                if (auto program = tiles::build_for_gpu(job.window, job.rank, wide, job.room, /*wide64=*/false)) {
                    const bool native_float = job.value == Value::Float32;
                    const bool twophase_f64 =
                        job.value == Value::Float64 && job.window.taps.size() > 9u &&
                        (program->tile[0] * program->tile[1] * program->tile[2] <= 8u);
                    const std::string src =
                        tiles::kernel_source(*program, job.value, job.store, native_float, &job.window, job.rank);
                    const auto pipelines = twophase_f64 ? gpu::compile_pipelines(src, {"filter", "recover"})
                                                        : gpu::compile_pipelines(src, {"filter"});
                    job.kernel->value = job.value;
                    job.kernel->store = job.store;
                    job.kernel->tile = program->tile;
                    job.kernel->box = program->box;
                    if (twophase_f64) {
                        const auto& ext = job.window.extent;
                        if (ext[0] == 1 && ext[1] <= 9 && ext[2] <= 9) job.kernel->recover_tg = {32u, 8u, 1u};
                        else if (ext[0] <= 5 && ext[1] <= 5 && ext[2] <= 5) job.kernel->recover_tg = {8u, 8u, 4u};
                    }
                    job.kernel->pipeline = pipelines[0];
                    job.kernel->recover_pipeline = twophase_f64 ? pipelines[1] : nullptr;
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
    if (filter.exact_strict) {
        if (filter.in_dtype != filter.out_dtype) return false;
        if (filter.in_dtype == SM_FLOAT64) {
            job.value = Value::Float64;
            job.store = Store::Native;
        } else if (filter.in_dtype == SM_FLOAT32) {
            job.value = Value::Float32;
            job.store = Store::Float32;
        } else {
            return false;
        }
    } else {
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
    }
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
    const bool bad_cval = filter.exact_strict
        ? (filter.mode == SM_NDIMAGE_CONSTANT && std::isnan(filter.cval_f64))
        : std::isnan(filter.cval);
    if (setting == 0 || (setting == 1 && elements < (uint64_t{1} << 14)) || bad_cval) return false;
    // Kernels index with 32 bits, and the margins of a thin array can be many times its size.
    return describe(filter, job, layout, key) && layout.elements() <= INT32_MAX &&
           static_cast<uint64_t>(layout.elements()) <= 4 * elements + (1 << 16);
}

void encode(sm_context* context, gpu::Batch& batch, MTL::ComputePipelineState* pso, const Params& params,
            const sm_buffer* source, const sm_buffer* output, const sm_buffer* mixed,
            const Kernel* kernel = nullptr, const sm_buffer* hi_buf = nullptr, const sm_buffer* src_hi = nullptr) {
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
    if (kernel && kernel->recover_pipeline && hi_buf && src_hi) {
        const gpu::Binding b1[] = {gpu::bind(src_hi, context), gpu::bind(hi_buf, context), gpu::bind(mixed, context)};
        batch.dispatch(pso, &params, sizeof params, b1, 3, grid);
        const int32_t ez = std::min<int32_t>(params.first[0] + static_cast<int32_t>(params.tiles[0] * kernel->tile[0]),
                                             params.last[0] + static_cast<int32_t>(kernel->tile[0]));
        const int32_t ey = std::min<int32_t>(params.first[1] + static_cast<int32_t>(params.tiles[1] * kernel->tile[1]),
                                             params.last[1] + static_cast<int32_t>(kernel->tile[1]));
        const int32_t ex = std::min<int32_t>(params.first[2] + static_cast<int32_t>(params.tiles[2] * kernel->tile[2]),
                                             params.last[2] + static_cast<int32_t>(kernel->tile[2]));
        const uint32_t nz = static_cast<uint32_t>(std::max<int32_t>(ez - params.first[0], 0));
        const uint32_t ny = static_cast<uint32_t>(std::max<int32_t>(ey - params.first[1], 0));
        const uint32_t nx = static_cast<uint32_t>(std::max<int32_t>(ex - params.first[2], 0));
        if (nz && ny && nx) {
            gpu::Grid rgrid;
            if (kernel->recover_tg[0] != 0u) {
                rgrid.threads[0] = kernel->recover_tg[0];
                rgrid.threads[1] = kernel->recover_tg[1];
                rgrid.threads[2] = kernel->recover_tg[2];
                rgrid.groups[0] = (nx + rgrid.threads[0] - 1) / rgrid.threads[0];
                rgrid.groups[1] = (ny + rgrid.threads[1] - 1) / rgrid.threads[1];
                rgrid.groups[2] = (nz + rgrid.threads[2] - 1) / rgrid.threads[2];
            } else {
                const uint32_t rcap = static_cast<uint32_t>(kernel->recover_pipeline->maxTotalThreadsPerThreadgroup());
                uint32_t rw = 32, rh = 8;
                if (nx < rw) rw = std::max(nx, 1u), rh = std::max(256u / rw / 32u * 32u, 8u);
                while (rw * rh > rcap && rh > 1) rh /= 2;
                while (rw * rh > rcap && rw > 1) rw /= 2;
                rgrid.threads[0] = rw;
                rgrid.threads[1] = rh;
                rgrid.groups[0] = (nx + rw - 1) / rw;
                rgrid.groups[1] = (ny + rh - 1) / rh;
                rgrid.groups[2] = nz;
            }
            const gpu::Binding b2[] = {gpu::bind(source, context), gpu::bind(src_hi, context),
                                       gpu::bind(hi_buf, context), gpu::bind(output, context), gpu::bind(mixed, context)};
            batch.dispatch(kernel->recover_pipeline, &params, sizeof params, b2, 5, rgrid);
        }
        return;
    }
    const gpu::Binding buffers[] = {gpu::bind(source, context), gpu::bind(output, context), gpu::bind(mixed, context)};
    batch.dispatch(pso, &params, sizeof params, buffers, 3, grid);
}

inline int64_t reach_pos(int64_t pos, int64_t len, uint32_t mode) noexcept {
    return (pos >= 0 && pos < len) ? pos : extend(pos, len, mode);
}

inline uint32_t host_f64_lo(double v) noexcept {
    return static_cast<uint32_t>(std::bit_cast<uint64_t>(v));
}

inline uint32_t host_key64_hi(double v) noexcept {
    const uint32_t hi = static_cast<uint32_t>(std::bit_cast<uint64_t>(v) >> 32);
    return (hi >> 31) ? ~hi : (hi | 0x80000000u);
}

void split_f64_soa_buffer(const double* src, uint32_t* dst_lo, uint32_t* dst_hi, uint64_t n) noexcept {
    parallel::parallel_for(n, uint64_t{32768}, [&](unsigned, uint64_t b, uint64_t e) {
        for (uint64_t i = b; i < e; ++i) {
            dst_lo[i] = host_f64_lo(src[i]);
            dst_hi[i] = host_key64_hi(src[i]);
        }
    });
}

// Runs an input that lies in device memory already, such as an earlier result:
// windows inside the array read it in place, and only the outputs near its
// edges need extended copies. False when the values need the general kernels;
// nothing when the array is too small to have an inside.
std::optional<bool> run_in_place(sm_context* context, const NetworkFilter& filter, const sm_array& input,
                                 const BufferPtr& owned, const ExtendedLayout& layout, Kernel& kernel, bool native,
                                 const void* constant, const sm_buffer* output, const sm_buffer* mixed,
                                 const sm_buffer* hi_buf = nullptr) {
    bool strict_neg_zero = false;
    BufferPtr owned_lo, owned_hi;
    if (filter.exact_strict) {
        const ReadView view = read(owned.get(), context);
        std::atomic<bool> found_nan{false}, found_neg0{false};
        const uint64_t n = filter.shape.elements;
        if (input.dtype == SM_FLOAT64) {
            const auto* p = reinterpret_cast<const double*>(view.data);
            if (kernel.recover_pipeline) {
                owned_lo = allocate_scratch(context, n * sizeof(uint32_t), Fill::scratch);
                owned_hi = allocate_scratch(context, n * sizeof(uint32_t), Fill::scratch);
            }
            uint32_t* const lo_out = owned_lo ? reinterpret_cast<uint32_t*>(mutable_data(owned_lo.get())) : nullptr;
            uint32_t* const hi_out = owned_hi ? reinterpret_cast<uint32_t*>(mutable_data(owned_hi.get())) : nullptr;
            parallel::parallel_for(n, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
                if (found_nan.load(std::memory_order_relaxed)) return;
                if (simd::has_nan(p + b, static_cast<size_t>(e - b))) {
                    found_nan.store(true, std::memory_order_relaxed);
                    return;
                }
                if (!found_neg0.load(std::memory_order_relaxed) &&
                    simd::has_negative_zero(p + b, static_cast<size_t>(e - b)))
                    found_neg0.store(true, std::memory_order_relaxed);
                if (hi_out) {
                    for (uint64_t i = b; i < e; ++i) {
                        lo_out[i] = host_f64_lo(p[i]);
                        hi_out[i] = host_key64_hi(p[i]);
                    }
                }
            });
            strict_neg_zero = found_neg0.load(std::memory_order_relaxed) ||
                              (filter.mode == SM_NDIMAGE_CONSTANT && filter.cval_f64 == 0.0 && std::signbit(filter.cval_f64));
        } else {
            const auto* p = reinterpret_cast<const float*>(view.data);
            parallel::parallel_for(n, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
                if (found_nan.load(std::memory_order_relaxed)) return;
                if (simd::has_nan(p + b, static_cast<size_t>(e - b))) {
                    found_nan.store(true, std::memory_order_relaxed);
                    return;
                }
                if (!found_neg0.load(std::memory_order_relaxed) &&
                    simd::has_negative_zero(p + b, static_cast<size_t>(e - b)))
                    found_neg0.store(true, std::memory_order_relaxed);
            });
            strict_neg_zero = found_neg0.load(std::memory_order_relaxed) ||
                              (filter.mode == SM_NDIMAGE_CONSTANT && filter.cval == 0.0f && std::signbit(filter.cval));
        }
        if (found_nan.load(std::memory_order_relaxed)) return false;
    }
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
        params.negative_zero = filter.exact_strict ? (strict_neg_zero ? 1u : 0u) : (filter.loose ? 0u : 1u);
        return params;
    };

    // Resident GPU inputs are not pre-scanned for -0.0; always use the exact key() kernel
    // for float32 so -0.0 < +0.0 matches CPU/non-resident calls bit-for-bit.
    MTL::ComputePipelineState* const pso = (native && !filter.exact_strict) ? kernel.pipeline : kernel.get_exact();
    std::unique_ptr<gpu::Input> single;
    if (!native && !filter.exact_strict) single = std::make_unique<gpu::Input>(context, input, filter.shape, /*raw_bool=*/true);
    BufferPtr edges, edges_lo, edges_hi;
    const bool use_flag = network_can_wait_flag() && filter.shape.elements >= (uint64_t{1} << 18);
    uint32_t ticket = 0;
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    if (use_flag) {
        ticket = next_network_ticket();
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }
    gpu::Batch inside(context), border(context); // destroyed first: they wait
    if (use_flag) inside.keep_resources();
    if (single) single->encode(inside);
    const int64_t row = layout.dims[2], plane = layout.dims[1] * row;
    encode(context, inside, pso,
           region(low, {high[0] - low[0], high[1] - low[1], high[2] - low[2]}, row, plane,
                  layout.start[0] * plane + layout.start[1] * row + layout.start[2]),
           single ? single->get() : (owned_lo ? owned_lo.get() : owned.get()), output, mixed, &kernel, hi_buf, owned_hi.get());
    if (use_flag && boxes.empty()) encode_network_gate(context, inside, flag_buf.get(), ticket);
    inside.commit();
    if (!boxes.empty()) {
        edges = load_boxes(context, input, boxes, native, constant);
        if (kernel.recover_pipeline && hi_buf) {
            uint64_t edge_elems = 0;
            for (const ExtendedLayout& box : boxes) edge_elems += static_cast<uint64_t>(box.elements());
            edges_lo = allocate_scratch(context, edge_elems * sizeof(uint32_t), Fill::scratch);
            edges_hi = allocate_scratch(context, edge_elems * sizeof(uint32_t), Fill::scratch);
            split_f64_soa_buffer(reinterpret_cast<const double*>(read(edges.get(), context).data),
                                 reinterpret_cast<uint32_t*>(mutable_data(edges_lo.get())),
                                 reinterpret_cast<uint32_t*>(mutable_data(edges_hi.get())), edge_elems);
        }
        if (use_flag) border.keep_resources();
        int64_t offset = 0;
        for (const ExtendedLayout& box : boxes) {
            const int64_t box_row = box.length(2), box_plane = box.length(1) * box_row;
            encode(context, border, pso,
                   region(box.first, box.count, box_row, box_plane,
                          offset - box.first[0] * box_plane - box.first[1] * box_row - box.first[2]),
                   edges_lo ? edges_lo.get() : edges.get(), output, mixed, &kernel, hi_buf, edges_hi.get());
            offset += box.elements();
        }
        if (use_flag) {
            encode_network_gate(context, border, flag_buf.get(), ticket);
            border.commit();
            border.wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            inside.wait_flag(flag_ptr, ticket);
        } else {
            border.commit_and_wait();
            inside.wait();
        }
    } else if (use_flag) {
        inside.wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
        __builtin_arm_dmb(0xF);
#endif
    } else {
        inside.wait();
    }
    if (!single) return true;
    return single->refusal([&](const array::ConvertReport& report) -> std::string {
        const char* error = report.filter_input_range_error();
        return error ? error : report.has_nonfinite && !filter.specials ? "not finite" : "";
    }, true).empty();
}

// Fast single-lane ARM64 ldnp/stnp chunk loader for contiguous host input -> Metal buffer.
struct BandScan {
    double max_finite = 0.0;
    bool has_nonfinite = false;
    bool has_nan = false;
    bool overflowed = false;
    bool has_neg_zero = false;
};

#if defined(__ARM_NEON) && defined(__aarch64__)
inline void ldnp_u32x4x2(const void* from, uint32x4_t& a, uint32x4_t& b) noexcept {
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(a), "=w"(b) : "r"(from), "m"(*static_cast<const uint8_t(*)[32]>(from)));
}
inline void stnp_u32x4x2(void* to, uint32x4_t a, uint32x4_t b) noexcept {
    __asm__("stnp %q1, %q2, [%3]" : "=m"(*static_cast<uint8_t(*)[32]>(to)) : "w"(a), "w"(b), "r"(to));
}
#endif

BandScan load_chunk_contig(const sm_array& input, void* dst_raw, uint64_t begin, uint64_t end,
                           bool native, bool exact_strict, uint32_t* dst_hi = nullptr) {
    BandScan out;
    const uint64_t n = end - begin;
    if (!n) return out;

    if (exact_strict && input.dtype == SM_FLOAT64) {
        const auto* s = static_cast<const double*>(input.data) + begin;
        auto* d = dst_hi ? nullptr : (static_cast<double*>(dst_raw) + begin);
        uint32_t* dl = dst_hi ? (static_cast<uint32_t*>(dst_raw) + begin) : nullptr;
        uint32_t* dh = dst_hi ? (dst_hi + begin) : nullptr;
        uint64_t i = 0;
        bool nan = false, nz = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
        const uint64x2_t abs_mask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
        const uint64x2_t negz_mask = vdupq_n_u64(0x8000000000000000ULL);
        const uint32x4_t sign32 = vdupq_n_u32(0x80000000u);
        uint64x2_t vnan = vdupq_n_u64(0ULL), vnz = vdupq_n_u64(0ULL);
        for (; i + 8 <= n; i += 8) {
            uint32x4_t a0, a1, a2, a3;
            ldnp_u32x4x2(s + i, a0, a1);
            ldnp_u32x4x2(s + i + 4, a2, a3);
            if (dh) {
                const uint32x4_t l0 = vuzp1q_u32(a0, a1), l1 = vuzp1q_u32(a2, a3);
                const uint32x4_t h0 = vuzp2q_u32(a0, a1), h1 = vuzp2q_u32(a2, a3);
                const uint32x4_t neg0 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(h0), 31));
                const uint32x4_t neg1 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(h1), 31));
                const uint32x4_t k0 = vbslq_u32(neg0, vmvnq_u32(h0), vorrq_u32(h0, sign32));
                const uint32x4_t k1 = vbslq_u32(neg1, vmvnq_u32(h1), vorrq_u32(h1, sign32));
                stnp_u32x4x2(dl + i, l0, l1);
                stnp_u32x4x2(dh + i, k0, k1);
            } else {
                stnp_u32x4x2(d + i, a0, a1);
                stnp_u32x4x2(d + i + 4, a2, a3);
            }
            const uint64x2_t u0 = vreinterpretq_u64_u32(a0), u1 = vreinterpretq_u64_u32(a1);
            const uint64x2_t u2 = vreinterpretq_u64_u32(a2), u3 = vreinterpretq_u64_u32(a3);
            vnan = vorrq_u64(vnan, vorrq_u64(
                vorrq_u64(vcgtq_u64(vandq_u64(u0, abs_mask), exp_mask), vcgtq_u64(vandq_u64(u1, abs_mask), exp_mask)),
                vorrq_u64(vcgtq_u64(vandq_u64(u2, abs_mask), exp_mask), vcgtq_u64(vandq_u64(u3, abs_mask), exp_mask))));
            vnz = vorrq_u64(vnz, vorrq_u64(
                vorrq_u64(vceqq_u64(u0, negz_mask), vceqq_u64(u1, negz_mask)),
                vorrq_u64(vceqq_u64(u2, negz_mask), vceqq_u64(u3, negz_mask))));
        }
        nan = (vgetq_lane_u64(vnan, 0) | vgetq_lane_u64(vnan, 1)) != 0;
        nz = (vgetq_lane_u64(vnz, 0) | vgetq_lane_u64(vnz, 1)) != 0;
#endif
        for (; i < n; ++i) {
            const double v = s[i];
            if (dh) {
                dl[i] = host_f64_lo(v);
                dh[i] = host_key64_hi(v);
            } else {
                d[i] = v;
            }
            const uint64_t u = std::bit_cast<uint64_t>(v);
            if ((u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) nan = true;
            if (u == 0x8000000000000000ULL) nz = true;
        }
        simd::stream_fence();
        out.has_nan = nan;
        out.has_neg_zero = nz;
        return out;
    }

    if (exact_strict && input.dtype == SM_FLOAT32) {
        const auto* s = static_cast<const float*>(input.data) + begin;
        auto* d = static_cast<float*>(dst_raw) + begin;
        uint64_t i = 0;
        bool nan = false, nz = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
        const uint32x4_t negz_mask = vdupq_n_u32(0x80000000u);
        uint32x4_t vnan = vdupq_n_u32(0u), vnz = vdupq_n_u32(0u);
        for (; i + 16 <= n; i += 16) {
            uint32x4_t u0, u1, u2, u3;
            ldnp_u32x4x2(s + i, u0, u1);
            ldnp_u32x4x2(s + i + 8, u2, u3);
            stnp_u32x4x2(d + i, u0, u1);
            stnp_u32x4x2(d + i + 8, u2, u3);
            vnan = vorrq_u32(vnan, vorrq_u32(
                vorrq_u32(vcgtq_u32(vandq_u32(u0, abs_mask), exp_mask), vcgtq_u32(vandq_u32(u1, abs_mask), exp_mask)),
                vorrq_u32(vcgtq_u32(vandq_u32(u2, abs_mask), exp_mask), vcgtq_u32(vandq_u32(u3, abs_mask), exp_mask))));
            vnz = vorrq_u32(vnz, vorrq_u32(
                vorrq_u32(vceqq_u32(u0, negz_mask), vceqq_u32(u1, negz_mask)),
                vorrq_u32(vceqq_u32(u2, negz_mask), vceqq_u32(u3, negz_mask))));
        }
        nan = vmaxvq_u32(vnan) != 0;
        nz = vmaxvq_u32(vnz) != 0;
#endif
        for (; i < n; ++i) {
            const float v = s[i];
            d[i] = v;
            const uint32_t u = std::bit_cast<uint32_t>(v);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) nan = true;
            if (u == 0x80000000u) nz = true;
        }
        simd::stream_fence();
        out.has_nan = nan;
        out.has_neg_zero = nz;
        return out;
    }

    if (native) {
        const uint64_t esz = array::dtype_size(input.dtype);
        const auto* src = static_cast<const uint8_t*>(input.data) + begin * esz;
        auto* dst = static_cast<uint8_t*>(dst_raw) + begin * esz;
        const uint64_t bytes = n * esz;
        uint64_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
        for (; i + 64 <= bytes; i += 64) {
            uint32x4_t a0, a1, a2, a3;
            ldnp_u32x4x2(src + i, a0, a1);
            ldnp_u32x4x2(src + i + 32, a2, a3);
            stnp_u32x4x2(dst + i, a0, a1);
            stnp_u32x4x2(dst + i + 32, a2, a3);
        }
#endif
        if (i < bytes) std::memcpy(dst + i, src + i, bytes - i);
        simd::stream_fence();
        return out;
    }

    auto* dst = static_cast<float*>(dst_raw);
    if (input.dtype == SM_FLOAT32) {
        const auto* s = static_cast<const float*>(input.data) + begin;
        float* d = dst + begin;
        uint64_t i = 0;
        double mf = 0.0;
        bool nf = false, nz = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
        const uint32x4_t negz_mask = vdupq_n_u32(0x80000000u);
        uint32x4_t vmax_bits = vdupq_n_u32(0u), vnf = vdupq_n_u32(0u), vnz = vdupq_n_u32(0u);
        for (; i + 16 <= n; i += 16) {
            uint32x4_t u0, u1, u2, u3;
            ldnp_u32x4x2(s + i, u0, u1);
            ldnp_u32x4x2(s + i + 8, u2, u3);
            stnp_u32x4x2(d + i, u0, u1);
            stnp_u32x4x2(d + i + 8, u2, u3);
            const uint32x4_t a0 = vandq_u32(u0, abs_mask), a1 = vandq_u32(u1, abs_mask);
            const uint32x4_t a2 = vandq_u32(u2, abs_mask), a3 = vandq_u32(u3, abs_mask);
            const uint32x4_t nf0 = vcgeq_u32(a0, exp_mask), nf1 = vcgeq_u32(a1, exp_mask);
            const uint32x4_t nf2 = vcgeq_u32(a2, exp_mask), nf3 = vcgeq_u32(a3, exp_mask);
            vnf = vorrq_u32(vnf, vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)));
            vnz = vorrq_u32(vnz, vorrq_u32(vorrq_u32(vceqq_u32(u0, negz_mask), vceqq_u32(u1, negz_mask)),
                                           vorrq_u32(vceqq_u32(u2, negz_mask), vceqq_u32(u3, negz_mask))));
            vmax_bits = vmaxq_u32(vmax_bits, vmaxq_u32(vmaxq_u32(vbicq_u32(a0, nf0), vbicq_u32(a1, nf1)),
                                                       vmaxq_u32(vbicq_u32(a2, nf2), vbicq_u32(a3, nf3))));
        }
        mf = static_cast<double>(std::bit_cast<float>(vmaxvq_u32(vmax_bits)));
        nf = vmaxvq_u32(vnf) != 0;
        nz = vmaxvq_u32(vnz) != 0;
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
        out.max_finite = mf;
        out.has_nonfinite = nf;
        out.has_neg_zero = nz;
    } else if (input.dtype == SM_FLOAT64) {
        const auto* s = static_cast<const double*>(input.data) + begin;
        float* d = dst + begin;
        constexpr double ovf_lim = 0x1.ffffffp127;
        uint64_t i = 0;
        double mf = 0.0;
        bool nf = false, nz = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
        const uint64x2_t abs_mask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
        const uint64x2_t negz_mask = vdupq_n_u64(0x8000000000000000ULL);
        const float64x2_t vzero = vdupq_n_f64(0.0);
        float64x2_t vmax_f = vzero;
        uint64x2_t vnf = vdupq_n_u64(0ULL), vnz = vdupq_n_u64(0ULL);
        for (; i + 8 <= n; i += 8) {
            uint32x4_t r0, r1, r2, r3;
            ldnp_u32x4x2(s + i, r0, r1);
            ldnp_u32x4x2(s + i + 4, r2, r3);
            const float64x2_t d0 = vreinterpretq_f64_u32(r0), d1 = vreinterpretq_f64_u32(r1);
            const float64x2_t d2 = vreinterpretq_f64_u32(r2), d3 = vreinterpretq_f64_u32(r3);
            const float32x4_t f0 = vcvt_high_f32_f64(vcvt_f32_f64(d0), d1);
            const float32x4_t f1 = vcvt_high_f32_f64(vcvt_f32_f64(d2), d3);
            stnp_u32x4x2(d + i, vreinterpretq_u32_f32(f0), vreinterpretq_u32_f32(f1));
            const uint64x2_t u0 = vreinterpretq_u64_u32(r0), u1 = vreinterpretq_u64_u32(r1);
            const uint64x2_t u2 = vreinterpretq_u64_u32(r2), u3 = vreinterpretq_u64_u32(r3);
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
        mf = std::max(vgetq_lane_f64(vmax_f, 0), vgetq_lane_f64(vmax_f, 1));
        nf = (vgetq_lane_u64(vnf, 0) | vgetq_lane_u64(vnf, 1)) != 0;
        nz = (vgetq_lane_u64(vnz, 0) | vgetq_lane_u64(vnz, 1)) != 0;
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
        out.max_finite = mf;
        out.has_nonfinite = nf;
        out.has_neg_zero = nz;
        out.overflowed = (mf >= ovf_lim);
    }
    return out;
}

// Single-team parallel::run_sharing_lanes banded in-place execution for non-resident host arrays
// (f32, f64, native ints, AND exact_strict f32/f64): one thread-pool wakeup, zero per-band barriers,
// ARM64 ldnp/stnp streaming, GPU interior overlap at 10%/50%/100%, thin border boxes only!
std::optional<bool> run_banded_in_place(sm_context* context, const NetworkFilter& filter, const sm_array& input,
                                        const ExtendedLayout& layout, Kernel& kernel, bool native,
                                        const void* constant, const sm_buffer* output, const sm_buffer* mixed,
                                        const sm_buffer* hi_buf = nullptr) {
    if (!native && !filter.exact_strict && input.dtype != SM_FLOAT32 && input.dtype != SM_FLOAT64) return std::nullopt;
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
        params.negative_zero = (!filter.loose && neg_zero) ? 1u : 0u;
        return params;
    };

    const uint64_t elements = filter.shape.elements;
    const uint64_t in_esz = array::dtype_size(input.dtype);
    const bool need_src_hi = filter.exact_strict && kernel.recover_pipeline && hi_buf;
    const uint64_t elem_bytes = need_src_hi ? sizeof(uint32_t) : ((native || filter.exact_strict) ? in_esz : sizeof(float));
    const BufferPtr single = allocate_scratch(context, elements * elem_bytes, Fill::scratch);
    void* const single_ptr = mutable_data(single.get());
    const BufferPtr single_hi = need_src_hi ? allocate_scratch(context, elements * sizeof(uint32_t), Fill::scratch) : BufferPtr{};
    uint32_t* const single_hi_ptr = single_hi ? reinterpret_cast<uint32_t*>(mutable_data(single_hi.get())) : nullptr;
    const int64_t row = layout.dims[2], plane = layout.dims[1] * row;
    const int64_t in_base = layout.start[0] * plane + layout.start[1] * row + layout.start[2];
    const std::array<int64_t, 3> in_count{high[0] - low[0], high[1] - low[1], high[2] - low[2]};
    const int slow = layout.dims[0] > 1 ? 0 : 1;
    const uint64_t total_slices = static_cast<uint64_t>(layout.dims[slow]);
    const uint64_t slice_elems = static_cast<uint64_t>(slow == 0 ? plane : row);
    const int64_t reach_end = layout.start[slow] + layout.extent[slow] - 1;
    const uint64_t input_bytes = elements * in_esz;
    const double shares_3[] = {0.10, 0.50, 1.00};
    const double shares_2[] = {0.15, 1.00};
    const double* schedule = input_bytes >= (uint64_t{32} << 20) ? shares_3 : shares_2;
    const size_t n_bands = total_slices >= 64 ? (input_bytes >= (uint64_t{32} << 20) ? 3u : 2u) : 1u;

    const bool use_flag = network_can_wait_flag() && elements >= (uint64_t{1} << 18);
    uint32_t ticket = 0;
    bool signaled = false;
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    if (use_flag) {
        ticket = next_network_ticket();
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }
    BufferPtr edges, edges_lo, edges_hi;
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after buffers: destroyed first
    int64_t done_y = low[slow];

    struct Chunk {
        size_t band;
        uint64_t begin, end;
    };
    const uint64_t chunk_elems = std::max<uint64_t>(4096, (uint64_t{192} << 10) / in_esz);
    std::vector<Chunk> chunks;
    std::array<uint64_t, 4> band_s1{};
    std::array<std::atomic<uint64_t>, 4> left{};
    for (size_t b = 0; b < n_bands; ++b) {
        const uint64_t s0 = b == 0 ? 0 : static_cast<uint64_t>(total_slices * schedule[b - 1]);
        const uint64_t s1 = (b + 1 == n_bands) ? total_slices : static_cast<uint64_t>(total_slices * schedule[b]);
        band_s1[b] = s1;
        uint64_t e0 = s0 * slice_elems, e1 = s1 * slice_elems;
        uint64_t count = 0;
        for (uint64_t p = e0; p < e1; p += chunk_elems) {
            chunks.push_back({b, p, std::min(e1, p + chunk_elems)});
            ++count;
        }
        left[b].store(count, std::memory_order_relaxed);
    }

    struct alignas(128) LaneScan {
        BandScan s;
    };
    LaneScan lane_scans[parallel::max_lanes];
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> stop{false}, seen_neg0{false}, seen_nf{false};
    std::mutex band_mutex;
    size_t announced = 0;

    const unsigned lanes = parallel::choose_lanes(input_bytes, uint64_t{512} << 10);
    parallel::run_sharing_lanes(lanes, [&](unsigned lane) {
        BandScan mine;
        for (;;) {
            if (stop.load(std::memory_order_relaxed)) break;
            const uint64_t idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (idx >= chunks.size()) break;
            const Chunk& c = chunks[idx];
            const BandScan bs = load_chunk_contig(input, single_ptr, c.begin, c.end, native, filter.exact_strict, single_hi_ptr);
            mine.max_finite = std::max(mine.max_finite, bs.max_finite);
            mine.has_nonfinite |= bs.has_nonfinite;
            mine.has_nan |= bs.has_nan;
            mine.overflowed |= bs.overflowed;
            mine.has_neg_zero |= bs.has_neg_zero;
            if (bs.has_neg_zero) seen_neg0.store(true, std::memory_order_relaxed);
            if (bs.has_nonfinite) seen_nf.store(true, std::memory_order_relaxed);
            if (filter.exact_strict) {
                if (bs.has_nan) stop.store(true, std::memory_order_relaxed);
            } else if (!native && (bs.overflowed || (bs.has_nonfinite && !filter.specials))) {
                stop.store(true, std::memory_order_relaxed);
            }
            if (left[c.band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            std::lock_guard lock(band_mutex);
            size_t complete = announced;
            while (complete < n_bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
            if (complete == announced || stop.load(std::memory_order_acquire)) continue;
            announced = complete;
            const bool is_last = (complete == n_bands);
            const uint64_t s1 = band_s1[complete - 1];
            int64_t ready_y = is_last ? high[slow] : std::min<int64_t>(high[slow], static_cast<int64_t>(s1) - reach_end);
            if (!is_last && ready_y > done_y) {
                const int64_t step = kernel.tile[slow];
                ready_y = done_y + (ready_y - done_y) / step * step;
            }
            if (ready_y > done_y && (is_last || ready_y - done_y >= kernel.tile[slow])) {
                std::array<int64_t, 3> f = low, cnt = in_count;
                f[slow] = done_y;
                cnt[slow] = ready_y - done_y;
                if (cnt[slow] >= kernel.tile[slow]) {
                    const bool nz = seen_neg0.load(std::memory_order_acquire);
                    const bool nf = seen_nf.load(std::memory_order_acquire);
                    MTL::ComputePipelineState* const pso =
                        (filter.exact_strict || (!native && (nz || nf))) ? kernel.get_exact() : kernel.pipeline;
                    auto batch = std::make_unique<gpu::Batch>(context);
                    if (use_flag) batch->keep_resources();
                    encode(context, *batch, pso, region(f, cnt, row, plane, in_base, nz), single.get(), output, mixed, &kernel, hi_buf, single_hi.get());
                    if (use_flag && is_last && ready_y == high[slow] && boxes.empty()) {
                        encode_network_gate(context, *batch, flag_buf.get(), ticket);
                        signaled = true;
                    }
                    batch->commit();
                    batches.push_back(std::move(batch));
                    done_y = ready_y;
                }
            }
        }
        lane_scans[lane].s = mine;
    });

    BandScan total_scan;
    for (unsigned l = 0; l < lanes; ++l) {
        total_scan.max_finite = std::max(total_scan.max_finite, lane_scans[l].s.max_finite);
        total_scan.has_nonfinite |= lane_scans[l].s.has_nonfinite;
        total_scan.has_nan |= lane_scans[l].s.has_nan;
        total_scan.overflowed |= lane_scans[l].s.overflowed;
        total_scan.has_neg_zero |= lane_scans[l].s.has_neg_zero;
    }
    const bool abort_bad = stop.load(std::memory_order_relaxed) ||
                           (filter.exact_strict && total_scan.has_nan);

    if (!abort_bad && done_y < high[slow]) {
        std::array<int64_t, 3> f = low, c = in_count;
        f[slow] = done_y;
        c[slow] = high[slow] - done_y;
        MTL::ComputePipelineState* const pso =
            (filter.exact_strict || (!native && (total_scan.has_neg_zero || total_scan.has_nonfinite)))
                ? kernel.get_exact()
                : kernel.pipeline;
        auto batch = std::make_unique<gpu::Batch>(context);
        if (use_flag) batch->keep_resources();
        encode(context, *batch, pso, region(f, c, row, plane, in_base, total_scan.has_neg_zero), single.get(), output, mixed, &kernel, hi_buf, single_hi.get());
        if (use_flag && boxes.empty()) {
            encode_network_gate(context, *batch, flag_buf.get(), ticket);
            signaled = true;
        }
        batch->commit();
        batches.push_back(std::move(batch));
    }
    if (!abort_bad && !boxes.empty()) {
        edges = load_boxes(context, input, boxes, native, constant);
        if (need_src_hi) {
            uint64_t edge_elems = 0;
            for (const ExtendedLayout& box : boxes) edge_elems += static_cast<uint64_t>(box.elements());
            edges_lo = allocate_scratch(context, edge_elems * sizeof(uint32_t), Fill::scratch);
            edges_hi = allocate_scratch(context, edge_elems * sizeof(uint32_t), Fill::scratch);
            split_f64_soa_buffer(reinterpret_cast<const double*>(read(edges.get(), context).data),
                                 reinterpret_cast<uint32_t*>(mutable_data(edges_lo.get())),
                                 reinterpret_cast<uint32_t*>(mutable_data(edges_hi.get())), edge_elems);
        }
        const bool cval_neg0 = filter.mode == SM_NDIMAGE_CONSTANT &&
                               (filter.exact_strict && input.dtype == SM_FLOAT64
                                    ? (filter.cval_f64 == 0.0 && std::signbit(filter.cval_f64))
                                    : (!native && filter.cval == 0.0f && std::signbit(filter.cval)));
        const bool border_neg0 = total_scan.has_neg_zero || cval_neg0;
        const bool border_nf =
            total_scan.has_nonfinite || (!native && !filter.exact_strict && filter.mode == SM_NDIMAGE_CONSTANT && !std::isfinite(filter.cval));
        MTL::ComputePipelineState* const pso =
            (filter.exact_strict || (!native && (border_neg0 || border_nf))) ? kernel.get_exact() : kernel.pipeline;
        auto border = std::make_unique<gpu::Batch>(context);
        if (use_flag) border->keep_resources();
        int64_t offset = 0;
        for (const ExtendedLayout& box : boxes) {
            const int64_t box_row = box.length(2), box_plane = box.length(1) * box_row;
            encode(context, *border, pso,
                   region(box.first, box.count, box_row, box_plane,
                          offset - box.first[0] * box_plane - box.first[1] * box_row - box.first[2],
                          border_neg0),
                   edges_lo ? edges_lo.get() : edges.get(), output, mixed, &kernel, hi_buf, edges_hi.get());
            offset += box.elements();
        }
        if (use_flag) {
            encode_network_gate(context, *border, flag_buf.get(), ticket);
            signaled = true;
        }
        border->commit();
        batches.push_back(std::move(border));
    }
    if (!batches.empty()) {
        if (signaled) {
            batches.back()->wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            for (size_t i = 0; i + 1 < batches.size(); ++i)
                batches[i]->wait_flag(flag_ptr, ticket);
        } else {
            batches.back()->wait();
        }
    }
    batches.clear();
    if (abort_bad) return false;
    if (!native && !filter.exact_strict) {
        array::ConvertReport rep;
        rep.max_finite = total_scan.max_finite;
        rep.has_nonfinite = total_scan.has_nonfinite;
        rep.overflowed = total_scan.overflowed;
        if (rep.filter_input_range_error()) return false;
        if (rep.has_nonfinite && !filter.specials) return false;
    }
    return true;
}

// Fast padded-row single-team banded stream for 2-D exact_strict (Float64 / Float32):
// layout.length(2) = width + extent[2] - 1 avoids power-of-2 row-stride bank conflicts,
// eliminates load_boxes + extra border command buffer, streams with ARM64 ldnp/stnp +
// inline NEON NaN / -0.0 scan, overlaps 4 GPU bands, and waits with wait_flag!
template<class T>
bool run_stream_strict_2d(sm_context* context, const NetworkFilter& filter, const sm_array& input,
                          const ExtendedLayout& layout, Kernel& kernel, const Params& params, T cval,
                          const sm_buffer* output, const sm_buffer* mixed, const sm_buffer* hi_buf = nullptr) {
    const uint64_t elements = filter.shape.elements;
    const bool need_src_hi = std::is_same_v<T, double> && kernel.recover_pipeline && hi_buf;
    const BufferPtr source =
        allocate_scratch(context, static_cast<uint64_t>(layout.elements()) * (need_src_hi ? sizeof(uint32_t) : sizeof(T)), Fill::scratch);
    T* const dst_base = need_src_hi ? nullptr : reinterpret_cast<T*>(mutable_data(source.get()));
    uint32_t* const lo_base = need_src_hi ? reinterpret_cast<uint32_t*>(mutable_data(source.get())) : nullptr;
    const BufferPtr source_hi =
        need_src_hi ? allocate_scratch(context, static_cast<uint64_t>(layout.elements()) * sizeof(uint32_t), Fill::scratch)
                    : BufferPtr{};
    uint32_t* const hi_base = source_hi ? reinterpret_cast<uint32_t*>(mutable_data(source_hi.get())) : nullptr;
    const uint32_t cval_lo = [&] {
        if constexpr (std::is_same_v<T, double>) return host_f64_lo(cval);
        else return 0u;
    }();
    const uint32_t cval_hi = [&] {
        if constexpr (std::is_same_v<T, double>) return host_key64_hi(cval);
        else return 0u;
    }();
    const T* const src_base = static_cast<const T*>(input.data);
    const int64_t H = layout.dims[1], W = layout.dims[2];
    const int64_t ext_H = layout.length(1), ext_W = layout.length(2);
    const int64_t start_y = layout.start[1], start_x = layout.start[2];
    const uint32_t mode = layout.mode;
    const uint32_t tile_rows = params.tiles[1], tile = kernel.tile[1], reach = kernel.box[1];
    const uint32_t n_bands = elements >= (uint64_t{1} << 22) && tile_rows >= 64 ? 4u : 1u;

    const bool use_flag = network_can_wait_flag() && elements >= (uint64_t{1} << 18);
    uint32_t ticket = 0;
    bool signaled = false;
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    if (use_flag) {
        ticket = next_network_ticket();
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after buffers: destroyed first
    MTL::ComputePipelineState* const pso = kernel.get_exact();

    const bool cval_neg0 = mode == SM_NDIMAGE_CONSTANT && cval == T(0) && std::signbit(cval);
    std::array<int64_t, 8> band_end{};
    std::array<std::atomic<int64_t>, 8> left{};
    struct RowChunk { uint32_t band; int64_t y0, y1; };
    const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t{192} << 10) / (ext_W * static_cast<int64_t>(sizeof(T))));
    std::vector<RowChunk> chunks;
    for (uint32_t b = 0; b < n_bands; ++b) {
        const int64_t r0 = ext_H * static_cast<int64_t>(b) / n_bands;
        const int64_t r1 = ext_H * static_cast<int64_t>(b + 1) / n_bands;
        band_end[b] = r1;
        int64_t cnt = 0;
        for (int64_t r = r0; r < r1; r += rows_per_chunk) {
            chunks.push_back({b, r, std::min(r1, r + rows_per_chunk)});
            ++cnt;
        }
        left[b].store(cnt, std::memory_order_relaxed);
    }

    const int64_t left_pad = std::clamp<int64_t>(-start_x, 0, ext_W);
    const int64_t right_begin = std::clamp<int64_t>(W - start_x, left_pad, ext_W);
    std::vector<int64_t> edge_l(static_cast<size_t>(left_pad));
    for (int64_t i = 0; i < left_pad; ++i) edge_l[static_cast<size_t>(i)] = reach_pos(i + start_x, W, mode);
    std::vector<int64_t> edge_r(static_cast<size_t>(ext_W - right_begin));
    for (int64_t i = right_begin; i < ext_W; ++i) edge_r[static_cast<size_t>(i - right_begin)] = reach_pos(i + start_x, W, mode);

    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> stop{false}, seen_neg0{cval_neg0};
    std::mutex band_mutex;
    uint32_t announced = 0, done_tiles = 0;
    const unsigned lanes = parallel::choose_lanes(static_cast<uint64_t>(layout.elements()) * sizeof(T), uint64_t{512} << 10);

    parallel::run_sharing_lanes(lanes, [&](unsigned) {
        for (;;) {
            if (stop.load(std::memory_order_relaxed)) break;
            const uint64_t idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (idx >= chunks.size()) break;
            const RowChunk& c = chunks[idx];
            bool nan = false, nz = false;
            for (int64_t r = c.y0; r < c.y1; ++r) {
                T* const out = dst_base ? (dst_base + r * ext_W) : nullptr;
                uint32_t* const out_lo = lo_base ? (lo_base + r * ext_W) : nullptr;
                uint32_t* const out_hi = hi_base ? (hi_base + r * ext_W) : nullptr;
                const int64_t sy = reach_pos(r + start_y, H, mode);
                if (sy < 0) {
                    if (out_hi) {
                        std::fill_n(out_lo, ext_W, cval_lo);
                        std::fill_n(out_hi, ext_W, cval_hi);
                    } else {
                        std::fill_n(out, ext_W, cval);
                    }
                    continue;
                }
                const T* const in = src_base + sy * W;
                for (int64_t i = 0; i < left_pad; ++i) {
                    const int64_t sx = edge_l[static_cast<size_t>(i)];
                    const T v = sx < 0 ? cval : in[sx];
                    if (sx >= 0) {
                        if (std::isnan(v)) nan = true;
                        if (v == T(0) && std::signbit(v)) nz = true;
                    }
                    if constexpr (std::is_same_v<T, double>) {
                        if (out_hi) {
                            out_lo[i] = sx < 0 ? cval_lo : host_f64_lo(v);
                            out_hi[i] = sx < 0 ? cval_hi : host_key64_hi(v);
                        } else {
                            out[i] = v;
                        }
                    } else {
                        out[i] = v;
                    }
                }
                const T* const s = in + left_pad + start_x;
                T* const d = out ? (out + left_pad) : nullptr;
                uint32_t* const dl = out_lo ? (out_lo + left_pad) : nullptr;
                uint32_t* const dh = out_hi ? (out_hi + left_pad) : nullptr;
                const int64_t n = right_begin - left_pad;
                int64_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
                if constexpr (std::is_same_v<T, double>) {
                    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
                    const uint64x2_t abs_mask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
                    const uint64x2_t negz_mask = vdupq_n_u64(0x8000000000000000ULL);
                    const uint32x4_t sign32 = vdupq_n_u32(0x80000000u);
                    uint64x2_t vnan = vdupq_n_u64(0ULL), vnz = vdupq_n_u64(0ULL);
                    for (; i + 8 <= n; i += 8) {
                        uint32x4_t a0, a1, a2, a3;
                        ldnp_u32x4x2(s + i, a0, a1);
                        ldnp_u32x4x2(s + i + 4, a2, a3);
                        if (dh) {
                            const uint32x4_t l0 = vuzp1q_u32(a0, a1), l1 = vuzp1q_u32(a2, a3);
                            const uint32x4_t h0 = vuzp2q_u32(a0, a1), h1 = vuzp2q_u32(a2, a3);
                            const uint32x4_t neg0 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(h0), 31));
                            const uint32x4_t neg1 = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(h1), 31));
                            const uint32x4_t k0 = vbslq_u32(neg0, vmvnq_u32(h0), vorrq_u32(h0, sign32));
                            const uint32x4_t k1 = vbslq_u32(neg1, vmvnq_u32(h1), vorrq_u32(h1, sign32));
                            stnp_u32x4x2(dl + i, l0, l1);
                            stnp_u32x4x2(dh + i, k0, k1);
                        } else {
                            stnp_u32x4x2(d + i, a0, a1);
                            stnp_u32x4x2(d + i + 4, a2, a3);
                        }
                        const uint64x2_t u0 = vreinterpretq_u64_u32(a0), u1 = vreinterpretq_u64_u32(a1);
                        const uint64x2_t u2 = vreinterpretq_u64_u32(a2), u3 = vreinterpretq_u64_u32(a3);
                        vnan = vorrq_u64(vnan, vorrq_u64(
                            vorrq_u64(vcgtq_u64(vandq_u64(u0, abs_mask), exp_mask), vcgtq_u64(vandq_u64(u1, abs_mask), exp_mask)),
                            vorrq_u64(vcgtq_u64(vandq_u64(u2, abs_mask), exp_mask), vcgtq_u64(vandq_u64(u3, abs_mask), exp_mask))));
                        vnz = vorrq_u64(vnz, vorrq_u64(
                            vorrq_u64(vceqq_u64(u0, negz_mask), vceqq_u64(u1, negz_mask)),
                            vorrq_u64(vceqq_u64(u2, negz_mask), vceqq_u64(u3, negz_mask))));
                    }
                    if ((vgetq_lane_u64(vnan, 0) | vgetq_lane_u64(vnan, 1)) != 0) nan = true;
                    if ((vgetq_lane_u64(vnz, 0) | vgetq_lane_u64(vnz, 1)) != 0) nz = true;
                } else {
                    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
                    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
                    const uint32x4_t negz_mask = vdupq_n_u32(0x80000000u);
                    uint32x4_t vnan = vdupq_n_u32(0u), vnz = vdupq_n_u32(0u);
                    for (; i + 16 <= n; i += 16) {
                        uint32x4_t u0, u1, u2, u3;
                        ldnp_u32x4x2(s + i, u0, u1);
                        ldnp_u32x4x2(s + i + 8, u2, u3);
                        stnp_u32x4x2(d + i, u0, u1);
                        stnp_u32x4x2(d + i + 8, u2, u3);
                        vnan = vorrq_u32(vnan, vorrq_u32(
                            vorrq_u32(vcgtq_u32(vandq_u32(u0, abs_mask), exp_mask), vcgtq_u32(vandq_u32(u1, abs_mask), exp_mask)),
                            vorrq_u32(vcgtq_u32(vandq_u32(u2, abs_mask), exp_mask), vcgtq_u32(vandq_u32(u3, abs_mask), exp_mask))));
                        vnz = vorrq_u32(vnz, vorrq_u32(
                            vorrq_u32(vceqq_u32(u0, negz_mask), vceqq_u32(u1, negz_mask)),
                            vorrq_u32(vceqq_u32(u2, negz_mask), vceqq_u32(u3, negz_mask))));
                    }
                    if (vmaxvq_u32(vnan) != 0) nan = true;
                    if (vmaxvq_u32(vnz) != 0) nz = true;
                }
#endif
                for (; i < n; ++i) {
                    const T v = s[i];
                    if constexpr (std::is_same_v<T, double>) {
                        if (dh) {
                            dl[i] = host_f64_lo(v);
                            dh[i] = host_key64_hi(v);
                        } else {
                            d[i] = v;
                        }
                    } else {
                        d[i] = v;
                    }
                    if (std::isnan(v)) nan = true;
                    if (v == T(0) && std::signbit(v)) nz = true;
                }
                for (int64_t j = right_begin; j < ext_W; ++j) {
                    const int64_t sx = edge_r[static_cast<size_t>(j - right_begin)];
                    const T v = sx < 0 ? cval : in[sx];
                    if (sx >= 0) {
                        if (std::isnan(v)) nan = true;
                        if (v == T(0) && std::signbit(v)) nz = true;
                    }
                    if constexpr (std::is_same_v<T, double>) {
                        if (out_hi) {
                            out_lo[j] = sx < 0 ? cval_lo : host_f64_lo(v);
                            out_hi[j] = sx < 0 ? cval_hi : host_key64_hi(v);
                        } else {
                            out[j] = v;
                        }
                    } else {
                        out[j] = v;
                    }
                }
            }
            simd::stream_fence();
            if (nz) seen_neg0.store(true, std::memory_order_relaxed);
            if (nan) stop.store(true, std::memory_order_relaxed);
            if (left[c.band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            std::lock_guard lock(band_mutex);
            uint32_t complete = announced;
            while (complete < n_bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
            if (complete == announced || stop.load(std::memory_order_acquire)) continue;
            announced = complete;
            const int64_t loaded = band_end[complete - 1];
            uint32_t end = tile_rows;
            if (loaded < ext_H) {
                end = loaded < reach ? 0u : static_cast<uint32_t>((loaded - reach) / tile + 1) / 16u * 16u;
                if (end <= done_tiles) continue;
            }
            Params band = params;
            band.first[1] = static_cast<int32_t>(done_tiles * tile);
            band.tiles[1] = end - done_tiles;
            band.negative_zero = seen_neg0.load(std::memory_order_acquire) ? 1u : 0u;
            done_tiles = end;
            auto batch = std::make_unique<gpu::Batch>(context);
            if (use_flag) batch->keep_resources();
            encode(context, *batch, pso, band, source.get(), output, mixed, &kernel, hi_buf, source_hi.get());
            if (use_flag && end == tile_rows) {
                encode_network_gate(context, *batch, flag_buf.get(), ticket);
                signaled = true;
            }
            batch->commit();
            batches.push_back(std::move(batch));
        }
    });

    const bool ok = !stop.load(std::memory_order_relaxed);
    if (ok && !batches.empty()) {
        if (signaled) {
            batches.back()->wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            for (size_t i = 0; i + 1 < batches.size(); ++i)
                batches[i]->wait_flag(flag_ptr, ticket);
        } else {
            batches.back()->wait();
        }
    }
    batches.clear();
    return ok;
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
    if ((filter.exact_strict && elements >= (uint64_t{1} << 20)) ||
        elements >= (uint64_t{8} << 20))
        patience = std::max(patience, std::chrono::microseconds(2'000'000));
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
    const bool will_cast = store == Store::Float32 && filter.out_dtype != SM_FLOAT32;
    BufferPtr output = will_cast ? allocate_scratch(context, elements * out_width, Fill::scratch)
                                 : array::allocate(context, elements * out_width);
    const bool f64_conflicts = filter.exact_strict && value == Value::Float64 && kernel->recover_pipeline != nullptr;
    const uint64_t mixed_bytes = f64_conflicts ? (1u + 4096u * 3u) * sizeof(uint32_t) : 16u;
    BufferPtr mixed = allocate_scratch(context, mixed_bytes, Fill::unfilled);
    std::memset(mutable_data(mixed.get()), 0, 16);
    BufferPtr hi_buf = f64_conflicts ? allocate_scratch(context, elements * sizeof(uint32_t), Fill::scratch) : BufferPtr{};
    trace_mark("allocated");

    int64_t constant = 0; // cval in the type the kernel reads (little-endian)
    if (value == Value::Float64) std::memcpy(&constant, &filter.cval_f64, sizeof filter.cval_f64);
    else if (native) constant = static_cast<int64_t>(filter.cval);
    else std::memcpy(&constant, &filter.cval, sizeof filter.cval);
    const auto repair_f64_conflicts = [&](const uint32_t* rec, uint32_t count) -> bool {
        const auto* in_d = static_cast<const double*>(input.data);
        auto* out_d = reinterpret_cast<double*>(mutable_data(output.get()));
        const int64_t D0 = layout.dims[0], D1 = layout.dims[1], D2 = layout.dims[2];
        const int64_t S = D1 * D2;
        const uint32_t ndim = filter.shape.ndim;
        const uint32_t front = 3u - ndim;
        const size_t k = filter.taps.taps.size();
        std::vector<double> buf(k);
        for (uint32_t c = 0; c < count; ++c) {
            const int64_t z = rec[1u + c * 3u + 0u];
            const int64_t y = rec[1u + c * 3u + 1u];
            const int64_t x = rec[1u + c * 3u + 2u];
            if (z >= D0 || y >= D1 || x >= D2) continue;
            bool has_neg0 = false, has_pos0 = false;
            for (size_t t = 0; t < k; ++t) {
                const MorphTap& tap = filter.taps.taps[t];
                const int64_t cz = front == 0 ? reach_pos(z + tap.coord[0], D0, filter.mode) : 0;
                const int64_t cy = front <= 1 ? reach_pos(y + tap.coord[1 - front], D1, filter.mode) : 0;
                const int64_t cx = reach_pos(x + tap.coord[2 - front], D2, filter.mode);
                const double v = (cz < 0 || cy < 0 || cx < 0) ? filter.cval_f64 : in_d[cz * S + cy * D2 + cx];
                if (v == 0.0) {
                    if (std::signbit(v)) has_neg0 = true;
                    else has_pos0 = true;
                }
                buf[t] = v;
            }
            std::nth_element(buf.begin(), buf.begin() + filter.rank, buf.end());
            const double res = buf[filter.rank];
            if (res == 0.0 && has_neg0 && has_pos0) return false;
            out_d[z * S + y * D2 + x] = res;
        }
        return true;
    };
    const auto finish = [&](bool ordinary) -> BufferPtr {
        const uint32_t* const rec = reinterpret_cast<const uint32_t*>(read(mixed.get(), context).data);
        const uint32_t mflag = rec[0];
        bool ok = ordinary;
        if (ok && mflag != 0u) {
            if (f64_conflicts && mflag <= 4096u) ok = repair_f64_conflicts(rec, mflag);
            else ok = false;
        }
        if (!ok) {
            if (!filter.exact_strict) kernel->refusals.fetch_add(1, std::memory_order_relaxed);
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
    if (filter.exact_strict) {
        if (const BufferPtr owned = find_owned(context, input.data, elements * array::dtype_size(input.dtype))) {
            if (const auto ordinary = run_in_place(context, filter, input, owned, layout, *kernel, native, &constant,
                                                   output.get(), mixed.get(), hi_buf.get()))
                return finish(*ordinary);
        }
        if (layout.dims[0] == 1) {
            const bool ordinary = input.dtype == SM_FLOAT64
                ? run_stream_strict_2d<double>(context, filter, input, layout, *kernel, params, filter.cval_f64,
                                               output.get(), mixed.get(), hi_buf.get())
                : run_stream_strict_2d<float>(context, filter, input, layout, *kernel, params, filter.cval,
                                              output.get(), mixed.get(), hi_buf.get());
            return finish(ordinary);
        }
        if (const auto ordinary = run_banded_in_place(context, filter, input, layout, *kernel, native, &constant,
                                                      output.get(), mixed.get(), hi_buf.get()))
            return finish(*ordinary);
        return {};
    }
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
    const BufferPtr source =
        allocate_scratch(context, static_cast<uint64_t>(layout.elements()) * (native ? out_width : 4), Fill::scratch);
    const int slow = layout.dims[0] > 1 ? 0 : 1;
    const uint32_t tile_rows = params.tiles[slow], tile = kernel->tile[slow], reach = kernel->box[slow];
    const uint32_t bands = elements >= (uint64_t{1} << 22) && tile_rows >= 64 ? 4 : 1;
    const bool try_float = !native;
    const bool use_flag = network_can_wait_flag() && elements >= (uint64_t{1} << 18);
    auto run_stream = [&](bool use_float, bool allow_specials) -> bool {
        uint32_t ticket = 0;
        bool signaled = false;
        BufferPtr flag_buf;
        volatile uint32_t* flag_ptr = nullptr;
        if (use_flag) {
            ticket = next_network_ticket();
            flag_buf = allocate_scratch(context, 128, Fill::unfilled);
            flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
            *flag_ptr = 0;
        }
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
            auto batch = std::make_unique<gpu::Batch>(context);
            if (use_flag) batch->keep_resources();
            encode(context, *batch, pso, band, source.get(), output.get(), mixed.get());
            if (use_flag && end == tile_rows) {
                encode_network_gate(context, *batch, flag_buf.get(), ticket);
                signaled = true;
            }
            batch->commit();
            batches.push_back(std::move(batch));
        };
        const bool ok = load_extended(input, layout, native, allow_specials, &constant, source.get(), bands, ready);
        if (ok && !batches.empty()) {
            if (signaled) {
                batches.back()->wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
                __builtin_arm_dmb(0xF);
#endif
                for (size_t i = 0; i + 1 < batches.size(); ++i)
                    batches[i]->wait_flag(flag_ptr, ticket);
            } else {
                batches.back()->wait();
            }
        }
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
