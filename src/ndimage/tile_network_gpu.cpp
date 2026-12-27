// Selection networks on the GPU: see tile_network_gpu.hpp. The kernels are
// written at run time for the call's footprint, rank and types, compiled on a
// thread of their own, and kept for the life of the process.
#include "tile_network_gpu.hpp"
#include "extended_input.hpp"
#include "tile_network_metal.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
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
    MTL::ComputePipelineState* pipeline = nullptr;
};

struct Job {
    tiles::Window window;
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

    // The kernel for a job, or null while (or if) there is none. The first
    // request for a key waits up to `patience` for its compilation.
    std::shared_ptr<const Kernel> find(const std::string& key, Job&& job, std::chrono::microseconds patience) {
        std::unique_lock lock(mutex_);
        std::shared_ptr<Kernel>& entry = entries_[key];
        const bool fresh = !entry;
        if (fresh) {
            entry = std::make_shared<Kernel>();
            job.kernel = entry;
            jobs_.push_back(std::move(job));
            if (!thread_) thread_ = new std::thread([this] { work(); });
            wake_.notify_one();
        }
        const std::shared_ptr<Kernel> kernel = entry;
        if (kernel->state == Kernel::Pending && (fresh || patience > impatient))
            done_.wait_for(lock, patience, [&] { return kernel->state != Kernel::Pending; });
        return kernel->state == Kernel::Ready ? kernel : nullptr;
    }

    static constexpr std::chrono::microseconds impatient{1'000'000};

private:
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<Job> jobs_;
    std::unordered_map<std::string, std::shared_ptr<Kernel>> entries_;
    std::thread* thread_ = nullptr;
    bool stop_ = false, stopped_ = false;
    const pid_t process_ = ::getpid();

    ~Compiler() {
        if (!thread_ || ::getpid() != process_) return; // a forked child has no such thread
        std::unique_lock lock(mutex_);
        stop_ = true;
        wake_.notify_one();
        // At most the compilation under way is left; should it hang, exit anyway.
        const bool finished = done_.wait_for(lock, std::chrono::seconds(2), [&] { return stopped_; });
        lock.unlock();
        if (finished) thread_->join();
        else thread_->detach();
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
            Kernel built;
            built.state = Kernel::Unavailable;
            try {
                if (const auto program = tiles::build_for_gpu(job.window, job.rank, job.value == Value::Float32)) {
                    const auto pipelines = gpu::compile_pipelines(tiles::kernel_source(*program, job.value, job.store), {"filter"});
                    built = {Kernel::Ready, program->tile, program->box, pipelines[0]};
                }
            } catch (...) { // the general kernels go on serving this filter
            }
            lock.lock();
            *job.kernel = built;
            done_.notify_all();
        }
        stopped_ = true;
        done_.notify_all();
    }
};

// SM_RANK_NETWORK=0 turns the route off; =2 always waits for the compilation
// and takes arrays of any size, for tests and measurements.
int network_setting() {
    static const int setting = [] {
        const char* text = std::getenv("SM_RANK_NETWORK");
        return text && *text ? std::atoi(text) : 1;
    }();
    return setting;
}

uint32_t band_setting() {
    static const uint32_t bands = [] { const char* v = std::getenv("SM_BANDS"); return v ? static_cast<uint32_t>(std::atoi(v)) : 4u; }();
    return bands;
}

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
    const uint32_t head[] = {filter.rank, static_cast<uint32_t>(job.value), static_cast<uint32_t>(job.store),
                             job.window.extent[0], job.window.extent[1], job.window.extent[2]};
    key.assign(reinterpret_cast<const char*>(head), sizeof head);
    key.append(present.begin(), present.end());
    return true;
}

} // namespace

BufferPtr run_gpu_network(sm_context* context, const NetworkFilter& filter, const sm_array& input) {
    trace_mark("enter");
    const int setting = network_setting();
    const uint64_t elements = filter.shape.elements;
    if (setting == 0 || (setting == 1 && elements < (uint64_t{1} << 14)) || std::isnan(filter.cval)) return {};
    Job job;
    ExtendedLayout layout;
    std::string key;
    if (!describe(filter, job, layout, key) || layout.elements() > INT32_MAX) return {};
    const Value value = job.value;
    const Store store = job.store;
    // About what the general kernels take: 0.04 ns for each element and tap.
    const std::chrono::microseconds general_time(200 + elements * filter.taps.taps.size() / 25'000);
    const auto kernel = Compiler::instance().find(
        key, std::move(job), setting == 2 ? std::chrono::microseconds(60'000'000) : general_time);
    if (!kernel) return {};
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

    // Tile rows (planes in 3-D) start as soon as their input is there, while
    // the rest is still being loaded.
    const int slow = layout.dims[0] > 1 ? 0 : 1;
    const uint32_t tile_rows = params.tiles[slow], tile = kernel->tile[slow], reach = kernel->box[slow];
    const uint32_t bands = elements >= (uint64_t{1} << 22) && tile_rows >= 64 ? band_setting() : 1;
    std::vector<std::unique_ptr<gpu::Batch>> batches;
    uint32_t done = 0;
    const auto ready = [&](const sm_buffer* source, int64_t loaded) {
        uint32_t end = tile_rows;
        if (loaded < layout.length(slow)) {
            end = loaded < reach ? 0 : static_cast<uint32_t>((loaded - reach) / tile + 1) / 16 * 16;
            if (end <= done) return;
        }
        Params band = params;
        band.first[slow] = static_cast<int32_t>(done * tile);
        band.tiles[slow] = end - done;
        done = end;
        const uint32_t capacity = static_cast<uint32_t>(kernel->pipeline->maxTotalThreadsPerThreadgroup());
        uint32_t wide = 16, high = 16;
        while (wide * high > capacity && high > 1) high /= 2;
        while (wide * high > capacity && wide > 1) wide /= 2;
        gpu::Grid grid;
        grid.threads[0] = wide;
        grid.threads[1] = high;
        grid.groups[0] = (band.tiles[2] + wide - 1) / wide;
        grid.groups[1] = (band.tiles[1] + high - 1) / high;
        grid.groups[2] = band.tiles[0];
        const gpu::Binding buffers[] = {gpu::bind(source, context), gpu::bind(output.get(), context),
                                        gpu::bind(mixed.get(), context)};
        batches.push_back(std::make_unique<gpu::Batch>(context));
        batches.back()->dispatch(kernel->pipeline, &band, sizeof band, buffers, 3, grid);
        batches.back()->commit();
    };
    int64_t constant = 0; // cval in the type the kernel reads (little-endian)
    if (native) constant = static_cast<int64_t>(filter.cval);
    else std::memcpy(&constant, &filter.cval, sizeof filter.cval);
    const ExtendedInput loaded = load_extended(context, input, layout, native, &constant, bands, ready);
    trace_mark("loaded");
    if (loaded.ordinary)
        for (auto& batch : batches) batch->wait();
    trace_mark("waited");
    batches.clear(); // waits
    if (!loaded.ordinary || *reinterpret_cast<const uint32_t*>(read(mixed.get(), context).data)) return {};
    if (store == Store::Float32 && filter.out_dtype != SM_FLOAT32) {
        BufferPtr typed = array::allocate(context, elements * array::dtype_size(filter.out_dtype));
        array::ndimage_cast_from_float(reinterpret_cast<const float*>(read(output.get(), context).data), filter.out_dtype,
                                       mutable_data(typed.get()), elements, /*dense_safe=*/true);
        return typed;
    }
    trace_mark("done");
    return output;
}

} // namespace sm::detail::ndimage
