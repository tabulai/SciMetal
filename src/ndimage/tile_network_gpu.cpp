// Selection networks on the GPU: see tile_network_gpu.hpp. The kernels are
// written at run time for the call's footprint, rank and types, compiled on a
// thread of their own, and kept for the life of the process.
#include "tile_network_gpu.hpp"
#include "core/device_io.hpp"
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

void encode(sm_context* context, gpu::Batch& batch, const Kernel& kernel, const Params& params, const sm_buffer* source,
            const sm_buffer* output, const sm_buffer* mixed) {
    const uint32_t capacity = static_cast<uint32_t>(kernel.pipeline->maxTotalThreadsPerThreadgroup());
    uint32_t wide = 16, high = 16;
    while (wide * high > capacity && high > 1) high /= 2;
    while (wide * high > capacity && wide > 1) wide /= 2;
    gpu::Grid grid;
    grid.threads[0] = wide;
    grid.threads[1] = high;
    grid.groups[0] = (params.tiles[2] + wide - 1) / wide;
    grid.groups[1] = (params.tiles[1] + high - 1) / high;
    grid.groups[2] = params.tiles[0];
    const gpu::Binding buffers[] = {gpu::bind(source, context), gpu::bind(output, context), gpu::bind(mixed, context)};
    batch.dispatch(kernel.pipeline, &params, sizeof params, buffers, 3, grid);
}

// Runs an input that lies in device memory already, such as an earlier result:
// windows inside the array read it in place, and only the outputs near its
// edges need extended copies. False when the values need the general kernels;
// nothing when the array is too small to have an inside.
std::optional<bool> run_in_place(sm_context* context, const NetworkFilter& filter, const sm_array& input,
                                 const BufferPtr& owned, const ExtendedLayout& layout, const Kernel& kernel, bool native,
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
        return params;
    };

    std::unique_ptr<gpu::Input> single;
    if (!native) single = std::make_unique<gpu::Input>(context, input, filter.shape, /*raw_bool=*/true);
    BufferPtr edges;
    gpu::Batch inside(context), border(context); // destroyed first: they wait
    if (single) single->encode(inside);
    const int64_t row = layout.dims[2], plane = layout.dims[1] * row;
    encode(context, inside, kernel,
           region(low, {high[0] - low[0], high[1] - low[1], high[2] - low[2]}, row, plane,
                  layout.start[0] * plane + layout.start[1] * row + layout.start[2]),
           single ? single->get() : owned.get(), output, mixed);
    inside.commit();
    if (!boxes.empty()) {
        edges = load_boxes(context, input, boxes, native, constant);
        int64_t offset = 0;
        for (const ExtendedLayout& box : boxes) {
            const int64_t box_row = box.length(2), box_plane = box.length(1) * box_row;
            encode(context, border, kernel,
                   region(box.first, box.count, box_row, box_plane,
                          offset - box.first[0] * box_plane - box.first[1] * box_row - box.first[2]),
                   edges.get(), output, mixed);
            offset += box.elements();
        }
        border.commit_and_wait();
    }
    inside.wait();
    return !single || single->refusal([](const array::ConvertReport& report) -> std::string {
        const char* error = report.filter_input_range_error();
        return error ? error : report.has_nonfinite ? "not finite" : "";
    }, true).empty();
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

    int64_t constant = 0; // cval in the type the kernel reads (little-endian)
    if (native) constant = static_cast<int64_t>(filter.cval);
    else std::memcpy(&constant, &filter.cval, sizeof filter.cval);
    const auto finish = [&](bool ordinary) -> BufferPtr {
        if (!ordinary || *reinterpret_cast<const uint32_t*>(read(mixed.get(), context).data)) return {};
        if (store != Store::Float32 || filter.out_dtype == SM_FLOAT32) return std::move(output);
        BufferPtr typed = array::allocate(context, elements * array::dtype_size(filter.out_dtype));
        array::ndimage_cast_from_float(reinterpret_cast<const float*>(read(output.get(), context).data), filter.out_dtype,
                                       mutable_data(typed.get()), elements, /*dense_safe=*/true);
        return typed;
    };
    if (native || !array::is_int_or_bool(input.dtype))
        if (const BufferPtr owned = find_owned(context, input.data, elements * array::dtype_size(input.dtype)))
            if (const auto ordinary = run_in_place(context, filter, input, owned, layout, *kernel, native, &constant,
                                                   output.get(), mixed.get()))
                return finish(*ordinary);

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
        batches.push_back(std::make_unique<gpu::Batch>(context));
        encode(context, *batches.back(), *kernel, band, source, output.get(), mixed.get());
        batches.back()->commit();
    };
    const ExtendedInput loaded = load_extended(context, input, layout, native, &constant, bands, ready);
    trace_mark("loaded");
    if (loaded.ordinary)
        for (auto& batch : batches) batch->wait();
    trace_mark("waited");
    batches.clear(); // waits
    return finish(loaded.ordinary);
}

} // namespace sm::detail::ndimage
