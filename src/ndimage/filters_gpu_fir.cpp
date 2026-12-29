// The linear filters in single precision: block FIR kernels on the GPU, the
// vector kernels of filters_cpu_fir.cpp on the performance cores, or both at
// once, each for a part of the rows.
//
// A call becomes a short list of stages, each one dispatch. The GPU works off
// its rows (runs of the array's first axis) in bands while the rest of them is
// still being loaded. Only the filter along the first axis looks beyond a
// band. Later stages stay within it, in temporaries that hold no more than
// that; earlier ones, if the order matters, run on whatever is loaded.
#include "filters_gpu_fir.hpp"
#include "filters_cpu_fir.hpp"
#include "core/device_io.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

namespace sm::detail::ndimage {
using namespace fir;
namespace {
constexpr uint64_t block_rows = 8; // that a thread of the column kernel computes
constexpr uint64_t row_step = 32;  // bands start at multiples of this: whole groups of threads

// Rows a large power of two apart share a few address translation entries, and
// a window reads one sample from each: at 1 MiB apart a pass takes 5 times as
// long. So the GPU's copy of thick rows leaves a gap between them, and their
// thread groups are wide and flat.
constexpr uint64_t thick_row = uint64_t{1} << 16, row_gap = 4096; // elements

MTL::ComputePipelineState* pipeline(const Stage& stage, bool wide) {
    static std::atomic<MTL::ComputePipelineState*> known[2][SM_FIR_FORMS][3][3][2] = {};
    const uint32_t rows = stage.f->inner == 1, f = kind_of(stage.f), g = kind_of(stage.g);
    auto& slot = known[rows][stage.form][f][g][wide];
    if (auto* state = slot.load(std::memory_order_acquire)) return state;
    gpu::Specialization special;
    special.key = "form=" + std::to_string(stage.form) + " kinds=" + std::to_string(f) + std::to_string(g) +
                  " wide=" + std::to_string(wide);
    special.constants = {gpu::Constant::of(0, f), gpu::Constant::of(1, g), gpu::Constant::of(2, stage.form),
                         gpu::Constant::of(3, wide)};
    auto* state = gpu::resolve_pipeline(rows ? "sm_ndimage_fir_rows" : "sm_ndimage_fir_columns", &special);
    slot.store(state, std::memory_order_release);
    return state;
}

// The smallest power of two that covers `extent`, at most `limit` (a power of two).
uint32_t covering(uint64_t extent, uint32_t limit) {
    uint32_t threads = 1;
    while (threads < extent && threads < limit) threads <<= 1;
    return threads;
}
// Groups of 256 threads, 32 x 8 where the grid allows (whole cache lines side by side), 128 x 2 for thick rows.
gpu::Grid grid_for(const uint64_t (&extent)[3], bool thick) {
    constexpr uint32_t threads = 256;
    gpu::Grid grid;
    grid.threads[0] = covering(extent[0], thick ? 128 : 32);
    grid.threads[1] = covering(extent[1], thick ? 2 : 8);
    grid.threads[0] = covering(extent[0], threads / grid.threads[1]);
    grid.threads[1] = covering(extent[1], threads / grid.threads[0]);
    grid.threads[2] = covering(extent[2], threads / (grid.threads[0] * grid.threads[1]));
    for (int axis = 0; axis < 3; ++axis) grid.groups[axis] = (extent[axis] + grid.threads[axis] - 1) / grid.threads[axis];
    return grid;
}

class Runner {
public:
    // Computes the first `limit` rows of the result, in float32 or float64; the
    // buffer has room for all of them if `share`, so that somebody else can add the rest.
    // Reads `source` if there is one, instead of what it is given to load().
    Runner(sm_context* context, const Rows& rows, const Program& program, uint32_t out_dtype, uint64_t limit, bool share,
           const sm_buffer* source = nullptr)
        : context_(context), rows_(rows), program_(program), wide_(out_dtype == SM_FLOAT64), limit_(limit), external_(source) {
        const Pass& along = *program.stages[program.pivot].f;
        if (rows.along(along)) {
            behind_ = along.size - 1 - along.before + SM_FIR_SAMPLE_PADDING;
            if (along.mode == SM_NDIMAGE_WRAP) before_ = along.before;
            // The first rows see the ones that far down again above themselves.
            if (along.mode == SM_NDIMAGE_REFLECT || along.mode == SM_NDIMAGE_MIRROR) mirrored_ = std::min(along.before + 1, rows.count);
        }
        for (const Stage& stage : program.stages) (void)pipeline(stage, wide_ && stage.d == result_slot);
        load_weights();
        source_row_ = rows.elements;
        if (!source) {
            if (wants_gap(program, rows)) source_row_ += row_gap;
            source_ = array::allocate(context, rows.count * source_row_ * sizeof(float));
            source_data_ = reinterpret_cast<float*>(mutable_data(source_.get()));
        }
        result_ = array::allocate(context, (share ? rows.count : roomy(limit)) * rows.elements * (wide_ ? sizeof(double) : sizeof(float)));
        result_data_ = mutable_data(result_.get());
    }

    // Whether the source is better off with a gap between its rows. Only the
    // pass along the rows can step over one.
    static bool wants_gap(const Program& program, const Rows& rows) {
        return rows.along(*program.stages.front().f) && rows.elements >= thick_row && rows.elements % (thick_row / 4) == 0 &&
               std::all_of(program.stages.begin() + 1, program.stages.end(),
                           [](const Stage& stage) { return stage.a != source_slot && stage.b != source_slot; });
    }

    // Whether no stage but one looks at other rows, so that the array can be worked off in bands.
    static bool separable(const Program& program, const Rows& rows) {
        for (size_t i = 0; i < program.stages.size(); ++i) {
            const Pass& pass = *program.stages[i].f;
            if (!rows.within(pass) && !(i == program.pivot && rows.along(pass))) return false;
        }
        return true;
    }

    // Input the runner needs: rows [0, loads()), and the last wraps() rows before any other.
    uint64_t loads() const noexcept { return std::min(rows_.count - wraps(), std::max(limit_ + behind_, mirrored_)); }
    uint64_t wraps() const noexcept { return before_; }
    // Copies elements [first, end) of the input.
    void load(SingleReader& reader, uint64_t first, uint64_t end) const {
        if (source_row_ == rows_.elements) return reader.read(first, source_data_ + first, end - first);
        while (first < end) {
            const uint64_t row = first / rows_.elements, next = std::min(end, (row + 1) * rows_.elements);
            reader.read(first, source_data_ + row * source_row_ + (first - row * rows_.elements), next - first);
            first = next;
        }
    }
    uint8_t* result() const noexcept { return result_data_; }

    void allocate_temporaries(uint64_t band_rows) {
        band_rows_ = std::min(limit_, round_up(band_rows));
        for (size_t i = 0; i < program_.stages.size(); ++i)
            for (const int slot : {program_.stages[i].d, program_.stages[i].e}) {
                if (slot < first_temporary) continue;
                Temporary& temporary = temporaries_[static_cast<size_t>(slot - first_temporary)];
                if (temporary.buffer) continue;
                temporary.whole = i < program_.pivot;
                const uint64_t count = !temporary.whole ? band_rows_ : wraps() ? rows_.count : loads();
                temporary.buffer = array::allocate(context_, roomy(count) * rows_.elements * sizeof(float));
            }
    }

    // Encodes and commits everything that `loaded` rows allow and no earlier call did.
    void advance(uint64_t loaded) {
        const uint64_t end = reach(loaded);
        if (!end) return;
        auto batch = std::make_unique<gpu::Batch>(context_);
        advance(*batch, loaded);
        batch->commit();
        batches_.push_back(std::move(batch));
    }
    // The same within a batch of the caller's.
    void advance(gpu::Batch& batch, uint64_t loaded) {
        const uint64_t end = reach(loaded);
        if (!end) return;
        const auto pivot = program_.stages.begin() + static_cast<std::ptrdiff_t>(program_.pivot);
        for (auto stage = program_.stages.begin(); stage != pivot; ++stage) {
            if (!prepared_ && wraps()) encode(batch, *stage, rows_.count - wraps(), rows_.count);
            encode(batch, *stage, prepared_, loaded);
        }
        prepared_ = loaded;
        for (uint64_t first = done_; first < end; first += band_rows_)
            for (auto stage = pivot; stage != program_.stages.end(); ++stage)
                encode(batch, *stage, first, std::min(end, first + band_rows_));
        done_ = end;
    }
    // Returns the nanoseconds the GPU was at work.
    uint64_t wait() {
        uint64_t busy = 0;
        for (auto& batch : batches_) {
            gpu::Batch::Timing timing;
            batch->wait(&timing);
            busy += timing.gpu_ns;
        }
        return busy;
    }
    void drop() { batches_.clear(); } // waits
    BufferPtr take_result() { return std::move(result_); }
    const sm_buffer* result_buffer() const noexcept { return result_.get(); }

private:
    // The rows that so many loaded ones allow, or 0 if they are no more than are done.
    uint64_t reach(uint64_t loaded) const noexcept {
        const uint64_t end = loaded == loads() ? limit_ : (loaded - std::min(loaded, behind_)) / row_step * row_step;
        return end <= done_ || loaded < mirrored_ ? 0 : end;
    }
    static uint64_t round_up(uint64_t rows) noexcept { return (rows + row_step - 1) / row_step * row_step; }
    // Room for so many rows, as a half, a quarter, ... of the array. The buffer
    // cache would lend a buffer up to 1.5 times too large and clear the rest of
    // it, every time; the division of the rows moves a little with every call.
    uint64_t roomy(uint64_t rows) const noexcept {
        uint64_t room = rows_.count;
        while (room > row_step && (room + 1) / 2 >= rows) room = (room + 1) / 2;
        return room;
    }

    void load_weights() {
        std::vector<const Pass*> filters;
        uint64_t total = 0;
        const auto add = [&](const Pass* pass) {
            if (!pass || std::find(filters.begin(), filters.end(), pass) != filters.end()) return;
            filters.push_back(pass);
            total += pass->size + 2 * SM_FIR_WEIGHT_PADDING;
        };
        for (const Stage& stage : program_.stages) add(stage.f), add(stage.g);
        weights_ = array::allocate(context_, total * sizeof(float));
        float* const all = reinterpret_cast<float*>(mutable_data(weights_.get()));
        std::fill_n(all, total, 0.0f);
        uint64_t at = SM_FIR_WEIGHT_PADDING;
        for (const Pass* pass : filters) {
            for (uint64_t j = 0; j < pass->size; ++j) all[at + j] = weight(*pass, j);
            all[at + pass->size] = sum_start(*pass);
            offsets_.push_back({pass, static_cast<uint32_t>(at)});
            at += pass->size + 2 * SM_FIR_WEIGHT_PADDING;
        }
    }
    uint32_t weights_of(const Pass* pass) const {
        for (const auto& [known, offset] : offsets_)
            if (known == pass) return offset;
        return SM_FIR_WEIGHT_PADDING;
    }

    // Rows [first, end) of one stage.
    void encode(gpu::Batch& batch, const Stage& stage, uint64_t first, uint64_t end) {
        const Pass& f = *stage.f;
        SMNdimageFirParams p{};
        p.length = static_cast<uint32_t>(f.length);
        p.stride = static_cast<uint32_t>(f.inner);
        p.source_stride = stage.a == source_slot && rows_.along(f) ? static_cast<uint32_t>(source_row_) : p.stride;
        p.taps = static_cast<uint32_t>(f.size);
        p.before = static_cast<uint32_t>(f.before);
        p.weights[0] = weights_of(stage.f);
        p.weights[1] = weights_of(stage.g ? stage.g : stage.f);
        p.mode = f.mode;
        p.cval = static_cast<float>(f.cval);
        p.cval2 = static_cast<float>(stage.g ? stage.g->cval : 0.0);
        const bool whole = first == 0 && end == rows_.count;
        // The blocks of lines of this pass that the rows cover.
        const uint64_t first_block = whole ? 0 : first * (f.outer / rows_.count);
        const uint64_t blocks = whole ? f.outer : (end - first) * (f.outer / rows_.count);
        uint64_t extent[3] = {1, 1, 1};
        if (f.inner == 1) {
            constexpr uint64_t block = 4; // outputs per thread of sm_ndimage_fir_rows
            p.width = p.length;
            p.first = static_cast<uint32_t>(first_block);
            p.end = static_cast<uint32_t>(first_block + blocks);
            extent[0] = (f.length + block - 1) / block;
            extent[1] = blocks;
        } else {
            constexpr uint64_t block = 8; // of sm_ndimage_fir_columns
            const bool along = rows_.along(f);
            p.width = p.stride;
            p.first = along ? static_cast<uint32_t>(first) : 0u;
            p.end = along ? static_cast<uint32_t>(end) : p.length;
            p.first_z = along ? 0u : static_cast<uint32_t>(first_block);
            extent[0] = f.inner;
            extent[1] = (p.end - p.first + block - 1) / block;
            extent[2] = along ? 1 : blocks;
        }
        const int slots[4] = {stage.a, stage.b, stage.d, stage.e};
        gpu::Binding bindings[5];
        for (int i = 0; i < 4; ++i) {
            const sm_buffer* buffer = slots[i] != source_slot ? result_.get() : external_ ? external_ : source_.get();
            if (slots[i] >= first_temporary) {
                const Temporary& temporary = temporaries_[static_cast<size_t>(slots[i] - first_temporary)];
                if (!temporary.whole) p.skip[i] = static_cast<uint32_t>(first * rows_.elements);
                buffer = temporary.buffer.get();
            }
            bindings[i] = gpu::bind(buffer, context_);
        }
        bindings[4] = gpu::bind(weights_.get(), context_);
        batch.dispatch(pipeline(stage, wide_ && stage.d == result_slot), &p, sizeof(p), bindings, 5, grid_for(extent, p.source_stride != p.stride));
    }

    sm_context* context_;
    const Rows& rows_;
    const Program& program_;
    const bool wide_;
    const uint64_t limit_;
    const sm_buffer* const external_;
    uint64_t source_row_ = 0; // elements between the rows of the source
    uint64_t behind_ = 0, before_ = 0, mirrored_ = 0; // rows that the ones along the edges of a band need
    uint64_t done_ = 0, prepared_ = 0; // rows through all the stages, and through those before the pivot
    uint64_t band_rows_ = 0;
    BufferPtr weights_, source_, result_;
    float* source_data_ = nullptr;   // both taken before the first commit:
    uint8_t* result_data_ = nullptr; // from then on asking for them waits for the GPU
    struct Temporary {
        BufferPtr buffer;
        bool whole = false; // holds all the rows loaded, not a band
    };
    std::array<Temporary, max_temporaries> temporaries_;
    std::vector<std::pair<const Pass*, uint32_t>> offsets_;
    std::vector<std::unique_ptr<gpu::Batch>> batches_; // after the buffers they bind
};

// Copies the runner's input, the lanes sharing it chunk by chunk, and sends
// off each band of rows as soon as its input is complete.
class Loader {
public:
    static constexpr uint64_t chunk = uint64_t{1} << 17; // elements

    Loader(Runner& runner, const Rows& rows, const std::vector<uint64_t>& ends)
        : runner_(runner), row_(rows.elements), wrapped_((rows.count - runner.wraps()) * rows.elements),
          bands_(ends.size()), left_(ends.size()) {
        uint64_t first = 0;
        if (runner.wraps()) add(0, wrapped_, rows.count * rows.elements);
        for (size_t band = 0; band < ends.size(); ++band) {
            bands_[band] = ends[band];
            add(band, first * row_, ends[band] * row_);
            first = ends[band];
        }
    }
    void work(SingleReader& reader) {
        for (;;) {
            const uint64_t index = next_.fetch_add(1, std::memory_order_relaxed);
            if (index >= chunks_.size()) return;
            const Chunk& c = chunks_[index];
            runner_.load(reader, c.first, c.end);
            if (left_[c.band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            std::lock_guard lock(mutex_);
            size_t complete = sent_;
            while (complete < bands_.size() && left_[complete].load(std::memory_order_acquire) == 0) ++complete;
            if (complete == sent_) continue;
            sent_ = complete;
            runner_.advance(bands_[complete - 1]);
        }
    }

private:
    struct Chunk {
        size_t band;
        uint64_t first, end;
    };
    void add(size_t band, uint64_t first, uint64_t end) {
        for (; first < end; first += chunk) {
            chunks_.push_back({band, first, std::min(end, first + chunk)});
            left_[band].fetch_add(1, std::memory_order_relaxed);
        }
    }

    Runner& runner_;
    const uint64_t row_, wrapped_;
    std::vector<Chunk> chunks_;
    std::vector<uint64_t> bands_;
    std::vector<std::atomic<uint64_t>> left_;
    std::atomic<uint64_t> next_{0};
    std::mutex mutex_;
    size_t sent_ = 0;
};

// How to divide a call's rows. The cores can filter as well as copy, and copying
// a row for the GPU costs them a third to a half of filtering it. The GPU's
// share arrives late, by the time its command takes to start and to report
// back; so the cores work off their own rows meanwhile, and a call that is over
// before the GPU could answer is theirs alone.
//
// Costs are in picoseconds per element, fitted to calls on an M1 Ultra (16
// performance cores, 64 GPU cores).
struct Balance {
    static constexpr double lead_ns = 545e3;   // what the GPU loses over the cores on starting and reporting
    static constexpr double start_ns = 80e3;   // of it, what the GPU is busy with whatever it filters
    static constexpr double round_trip_ns = 350e3; // the same if its input is there from the start
    static constexpr double margin_ns = 170e3; // a division has to gain more than this

    // The GPU's clock follows its load, and other machines have other GPUs:
    // the observed ratio of its time to the nominal one, over the last calls.
    static std::atomic<float>& pace() {
        static std::atomic<float> value{1.3f};
        return value;
    }
    static void observe(double nominal_ns, double busy_ns) {
        if (!(nominal_ns > 0.0) || !(busy_ns > 0.0)) return;
        const float before = pace().load(std::memory_order_relaxed);
        const float now = static_cast<float>(std::clamp(busy_ns / (start_ns + nominal_ns), 0.5, 8.0));
        pace().store(before + (now - before) * 0.25f, std::memory_order_relaxed);
    }
    static double gpu_cost(const Program& program) {
        // Moving the samples takes as long as nine taps.
        const auto of = [](const Pass* filter) { return 12.0 + 0.95 * std::max(9.0, static_cast<double>(filter->size)); };
        double cost = 0.0;
        for (const Stage& stage : program.stages) {
            cost += of(stage.f);
            if (stage.g) cost += of(stage.g);
        }
        return cost;
    }
    // The part of the elements that is best left to the GPU, 0 to 1, and what the call then takes.
    //
    // Fitted to the shares that were best for filters of 3 to 81 taps on 1024^2 to
    // 4096^2 elements, where the two get in each other's way at the memory: a GPU that
    // works beside the cores is slower than one alone, most of all with few taps.
    struct Division { double part, nanoseconds; };
    static Division divide(double elements, double load, double lanes, const Program& program) {
        double gpu = 0.0;
        for (const Stage& stage : program.stages)
            for (const Pass* filter : {stage.f, stage.g})
                if (filter) gpu += 46.0 + 0.46 * std::max(9.0, static_cast<double>(filter->size));
        // Its clock rises with its share, so a leisurely pace is no reason to give it
        // less. Only a GPU that is slower than that gets less.
        gpu *= std::max(1.0, static_cast<double>(pace().load(std::memory_order_relaxed)) / 1.6);
        // Cores that others keep busy leave more to it.
        const double crowding = parallel::Crowding::factor();
        lanes *= 1.1 * crowding;
        load *= crowding;
        const double n = elements * 1e-3; // cost to nanoseconds
        const double part = std::clamp((lanes - lead_ns / n) / (gpu + lanes - load), 0.0, 1.0);
        const double alone = n * lanes, divided = std::max(lead_ns + n * gpu * part, n * (load * part + lanes * (1.0 - part)));
        return divided + margin_ns < alone ? Division{part, divided} : Division{0.0, alone};
    }
    // What the GPU alone takes with an input it reads where it lies. Rows that need
    // not wait for the cores go through at more than twice the pace.
    static double in_place(double elements, uint32_t dtype, double gpu) {
        const double typed = dtype == SM_FLOAT32 ? 0.0 : dtype == SM_FLOAT64 ? 60.0 : 28.0;
        gpu *= 0.35 * static_cast<double>(pace().load(std::memory_order_relaxed));
        return round_trip_ns + elements * 1e-3 * (8.0 + gpu + typed);
    }
};

// Lanes for work that takes one of them `serial_ns`. Waking a lane pays off
// from about 40 us of work. All the cores at once are only worth it for long
// calls: any other thread that needs one then holds up the whole call.
unsigned lanes_for(double serial_ns) {
    const unsigned cores = parallel::hardware_lanes();
    const unsigned most = serial_ns < 6e6 && cores >= 8 ? cores - cores / 8 : cores;
    return static_cast<unsigned>(std::clamp(std::ceil(serial_ns / 40e3), 1.0, static_cast<double>(most)));
}

struct Call {
    sm_context* context;
    const array::Shape& shape;
    const sm_array& input;
    const RangeCheck& check;
    std::string& refusal;
    uint32_t out_dtype;
    bool dense_safe;
    uint32_t* engine; // set: the performance cores may compute, not only copy
};

// All on the GPU, reading the input where it lies.
BufferPtr run_resident(const Call& call, const Program& program, const Rows& rows) {
    sm_context* const context = call.context;
    GpuOperationScope operation(context, true);
    gpu::doorbell();
    const gpu::Input input(context, call.input, call.shape, /*raw_bool=*/true);
    Runner runner(context, rows, program, call.out_dtype, rows.count, /*share=*/true, input.get());
    // Double precision is narrowed band by band, and each filtered while it is
    // still in the GPU's caches.
    const uint64_t elements = call.shape.elements;
    const bool banded = call.input.dtype != SM_FLOAT32 && !runner.wraps() && elements >= (uint64_t{1} << 22);
    const uint64_t bands = banded ? std::min<uint64_t>(8, rows.count / (2 * row_step) + 1) : 1;
    runner.allocate_temporaries(bands > 1 ? rows.count / bands + 2 * row_step : rows.count);
    BufferPtr cast;
    gpu::Batch batch(context);
    for (uint64_t band = 0, begin = 0; band < bands; ++band) {
        // Whole rows, and what conversion can begin at.
        uint64_t end = rows.count * (band + 1) / bands;
        if (band + 1 < bands) end = end / gpu::Input::range_step * gpu::Input::range_step;
        if (end <= begin) continue;
        input.encode(batch, begin * rows.elements, end * rows.elements);
        runner.advance(batch, end == rows.count ? runner.loads() : end);
        begin = end;
    }
    if (!array::is_float(call.out_dtype))
        cast = gpu::encode_store(context, batch, runner.result_buffer(), call.out_dtype, elements, call.dense_safe);
    call.refusal = input.run(batch, call.check);
    if (!call.refusal.empty()) return BufferPtr{};
    operation.complete();
    return cast ? std::move(cast) : runner.take_result();
}

BufferPtr run(const Call& call, const Program& program, const Rows& rows) {
    trace_mark("enter");
    sm_context* const context = call.context;
    const bool typed = array::is_float(call.out_dtype);
    const uint64_t elements = call.shape.elements;
    const bool separable = Runner::separable(program, rows);

    // Volumes are the GPU's alone: along three axes the cores are too slow to be of help.
    std::unique_ptr<LaneFilter> filter;
    uint64_t limit = rows.count; // rows for the GPU
    if (call.engine && program.stages.size() < 3) filter = LaneFilter::make(program, call.input, call.out_dtype, call.dense_safe);
    const double load_cost = call.input.dtype == SM_FLOAT64 ? 48.0 : 31.0; // copying for the GPU
    const unsigned lanes = lanes_for(static_cast<double>(elements) * 16e-3 * (filter ? filter->cost() : load_cost));
    const double slower = 16.0 / static_cast<double>(lanes);
    Balance::Division division{1.0, 0.0};
    if (filter)
        division = Balance::divide(static_cast<double>(elements), load_cost * slower, filter->cost() * slower, program);
    // An earlier result is in the GPU's reach already.
    if (separable && !Runner::wants_gap(program, rows) &&
        (!filter || Balance::in_place(static_cast<double>(elements), call.input.dtype, Balance::gpu_cost(program)) < division.nanoseconds) &&
        find_owned(context, call.input.data, elements * array::dtype_size(call.input.dtype)))
        return run_resident(call, program, rows);
    if (filter) {
        if (division.part < 1.0) {
            const auto blocks = static_cast<uint64_t>(division.part * static_cast<double>(rows.count) / block_rows + 0.5);
            limit = separable ? std::min(rows.count, blocks * block_rows) : 0;
        }
        if (limit && limit < rows.count && !filter->skip(limit * rows.elements)) limit = 0;
        if (limit == rows.count) filter.reset();
    }

    std::vector<SingleReader> readers(lanes, SingleReader(call.input));
    const auto accept = [&] {
        array::ConvertReport report;
        for (const SingleReader& reader : readers) reader.merge_into(report);
        call.refusal = call.check(report);
        return call.refusal.empty();
    };
    if (!limit) {
        BufferPtr result = array::allocate(context, elements * array::dtype_size(call.out_dtype));
        filter->start(context, mutable_data(result.get()), lanes);
        parallel::run_sharing_lanes(lanes, [&](unsigned lane) { filter->work(lane, readers[lane]); });
        trace_mark("filtered");
        if (!accept()) return BufferPtr{};
        if (call.engine) *call.engine = SM_EXECUTION_CPU;
        return result;
    }

    GpuOperationScope operation(context, true);
    gpu::doorbell();
    Runner runner(context, rows, program, call.out_dtype, limit, typed);
    // The kernels store no integers: the cores cast the GPU's rows afterwards.
    BufferPtr cast = typed ? BufferPtr{} : array::allocate(context, elements * array::dtype_size(call.out_dtype));
    uint8_t* const result = typed ? runner.result() : mutable_data(cast.get());
    // Bands keep the GPU busy from early on, but each costs it a pause. The first
    // one is a little shorter when the cores load fewer rows than there are.
    const double nominal_ns = Balance::gpu_cost(program) * static_cast<double>(limit * rows.elements) * 1e-3;
    std::vector<uint64_t> ends;
    if (separable && limit * rows.elements >= (uint64_t{1} << 20)) {
        const uint64_t wanted = limit < rows.count ? std::clamp<uint64_t>(static_cast<uint64_t>(nominal_ns / 700e3), 2, 8)
                                                   : std::min<uint64_t>(1 + elements / 7'000'000, 6);
        const uint64_t bands = std::min(wanted, runner.loads() / (2 * row_step));
        const double early = limit < rows.count ? 0.25 : 0.0;
        for (uint64_t i = 1; i < bands; ++i)
            ends.push_back(static_cast<uint64_t>(static_cast<double>(runner.loads()) * (static_cast<double>(i) - early) /
                                                 (static_cast<double>(bands) - early)));
    }
    uint64_t widest = 0, previous = 0;
    ends.push_back(runner.loads());
    for (uint64_t end : ends) widest = std::max(widest, end - previous), previous = end;
    runner.allocate_temporaries(ends.size() > 1 ? widest + row_step : limit);
    Loader loader(runner, rows, ends);
    if (filter) filter->start(context, result, lanes);
    trace_mark("ready");
    parallel::run_sharing_lanes(lanes, [&](unsigned lane) {
        loader.work(readers[lane]);
        if (filter) filter->work(lane, readers[lane]);
    });
    trace_mark("loaded");
    // The values decide last whether single precision can carry this call. By
    // then the GPU is at work on it: a refused result is dropped.
    if (!accept()) {
        runner.drop();
        return BufferPtr{};
    }
    const uint64_t busy = runner.wait();
    Balance::observe(nominal_ns, static_cast<double>(busy));
    trace_mark("waited");
    operation.complete();
    if (typed) return runner.take_result();
    const BufferPtr floats = runner.take_result();
    const float* const from = reinterpret_cast<const float*>(read(floats.get(), context).data);
    const uint64_t size = array::dtype_size(call.out_dtype);
    parallel::parallel_ranges(limit * rows.elements, uint64_t{1} << 16, 64, [&](unsigned, uint64_t begin, uint64_t end) {
        cast_run(from + begin, call.out_dtype, result + begin * size, end - begin, call.dense_safe);
    });
    return cast;
}
} // namespace

BufferPtr run_gpu_fir(sm_context* context, const Plan& plan, const sm_array& input, const RangeCheck& check,
                      std::string& refusal, bool dense_safe, uint32_t* engine) {
    const Rows rows(plan.shape);
    Program program;
    refusal.clear();
    if (!build(plan, rows, program)) return BufferPtr{};
    return run({context, plan.shape, input, check, refusal, plan.out_dtype ? plan.out_dtype : plan.dtype, dense_safe,
                engine}, program, rows);
}

BufferPtr run_gpu_fir(sm_context* context, const CompositePlan& plan, const sm_array& input, const RangeCheck& check,
                      std::string& refusal, uint32_t* engine) {
    const Rows rows(plan.shape);
    Program program;
    refusal.clear();
    if (!build(plan, rows, program)) return BufferPtr{};
    return run({context, plan.shape, input, check, refusal, plan.out_dtype, /*dense_safe=*/false, engine}, program, rows);
}
} // namespace sm::detail::ndimage
