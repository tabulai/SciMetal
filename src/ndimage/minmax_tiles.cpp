// Host side of the tiled min/max kernels: turns filter plans into stages, and
// runs the stages on the leading rows while the rest of the input still loads.
#include "minmax_tiles.hpp"
#include "minmax_tiles_kernels.h"
#include "core/device_io.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace sm::detail::ndimage {
namespace {
constexpr uint32_t input_slot = 0, result_slot = 1, first_temporary = 2;
constexpr uint32_t simd_lanes = 32;

// A kernel shape: a SIMD group covers `rows` output rows by 32 * `registers`
// columns, of which 32 * registers + 1 - size_x come out.
struct TileShape {
    uint32_t rows, registers;
};
constexpr TileShape tile_shapes[] = {{1, 8}, {1, 16}, {2, 4}, {4, 4}, {6, 2}, {12, 1}, {20, 1}};
constexpr size_t shape_count = std::size(tile_shapes);
enum ShapeIndex : size_t { row8, row16, tile2x4, tile4x4, tile6x2, column12, column20 };

// The longest windows the tiles take: beyond, the van Herk passes, whose cost
// does not grow with the window, are better.
constexpr uint64_t longest_row_window = 384, longest_column_window = 256;
// Windows over both axes up to these sizes run in one dispatch.
constexpr uint64_t longest_fused_row_window = 31, longest_fused_column_window = 40;

// The best shape for a stage's windows (measured on applegpu_g13d, 4096 x 4096:
// more rows per tile read each row fewer times but hold more registers, and
// more columns lose a smaller share to the window).
size_t shape_for(const TileStage& stage) {
    const uint64_t x = stage.size_x, y = stage.size_y;
    if (y == 1) return x <= 96 ? row8 : row16;
    if (y < 6) return tile2x4;
    if (x == 1) return y < 12 ? tile6x2 : y < 20 ? column12 : column20;
    return x <= 17 ? tile6x2 : tile4x4;
}

bool is_minmax(const Pass& pass) {
    return pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM;
}
uint32_t op_of(const Pass& pass) {
    return pass.kind == SM_NDIMAGE_MAXIMUM ? SM_NDIMAGE_TILES_MAX : SM_NDIMAGE_TILES_MIN;
}

// The kernels fold a position beyond the line back once.
bool folds_once(const Pass& pass) {
    const uint64_t reach = std::max(pass.before, pass.size - 1 - pass.before);
    switch (pass.mode) {
    case SM_NDIMAGE_WRAP:
    case SM_NDIMAGE_REFLECT: return reach <= pass.length;
    case SM_NDIMAGE_MIRROR: return pass.length == 1 ? reach == 0 : reach < pass.length;
    default: return true;
    }
}

// Appends the passes of one chain as stages from the input to `destination`,
// the last one storing `combine` with its operands. False if they do not fit.
bool append_chain(TileProgram& program, const std::vector<Pass>& passes, uint32_t combine, uint32_t operand_a,
                  uint32_t operand_b, uint32_t destination) {
    std::vector<TileStage> stages;
    for (size_t i = 0; i < passes.size(); ++i) {
        const Pass& pass = passes[i];
        if (!is_minmax(pass)) return false;
        if (minmax_identity(pass)) continue;
        if (!folds_once(pass)) return false;
        TileStage stage;
        stage.op = op_of(pass);
        stage.cval = pass.cval;
        if (pass.inner == 1) {
            if (pass.size > longest_row_window) return false;
            stage.height = pass.outer;
            stage.width = pass.length;
            stage.size_x = pass.size;
            stage.before_x = pass.before;
            stage.mode_x = pass.mode;
            stages.push_back(stage);
            continue;
        }
        if (pass.size > longest_column_window) return false;
        stage.slices = pass.outer;
        stage.height = pass.length;
        stage.width = pass.inner;
        stage.size_y = pass.size;
        stage.before_y = pass.before;
        stage.mode_y = pass.mode;
        // The next pass along the rows joins if it is the same extremum.
        size_t next = i + 1;
        while (next < passes.size() && is_minmax(passes[next]) && minmax_identity(passes[next])) ++next;
        if (next < passes.size()) {
            const Pass& row = passes[next];
            if (row.inner == 1 && row.length == pass.inner && row.kind == pass.kind && folds_once(row) &&
                row.size <= longest_fused_row_window && pass.size <= longest_fused_column_window &&
                (row.mode != SM_NDIMAGE_CONSTANT || pass.mode != SM_NDIMAGE_CONSTANT || row.cval == pass.cval)) {
                stage.size_x = row.size;
                stage.before_x = row.before;
                stage.mode_x = row.mode;
                if (row.mode == SM_NDIMAGE_CONSTANT) stage.cval = row.cval;
                i = next;
            }
        }
        stages.push_back(stage);
    }
    if (stages.empty()) { // nothing to filter: one window of a single element
        TileStage copy;
        copy.width = program.shape.dims[program.shape.ndim - 1];
        copy.height = program.shape.elements / copy.width;
        stages.push_back(copy);
    }
    uint32_t source = input_slot;
    for (size_t i = 0; i < stages.size(); ++i) {
        const bool last = i + 1 == stages.size();
        stages[i].source = source;
        stages[i].destination = last ? destination : program.buffers++;
        if (last) {
            stages[i].combine = combine;
            stages[i].operand_a = operand_a;
            stages[i].operand_b = operand_b;
        }
        source = stages[i].destination;
        program.stages.push_back(stages[i]);
    }
    return true;
}

bool same_windows(const TileStage& a, const TileStage& b) {
    return a.slices == b.slices && a.height == b.height && a.width == b.width && a.size_x == b.size_x &&
           a.size_y == b.size_y && a.before_x == b.before_x && a.before_y == b.before_y && a.mode_x == b.mode_x &&
           a.mode_y == b.mode_y && (a.cval == b.cval || (a.mode_x != SM_NDIMAGE_CONSTANT && a.mode_y != SM_NDIMAGE_CONSTANT));
}

bool uses_cval(const TileStage& stage) {
    return (stage.size_x > 1 && stage.mode_x == SM_NDIMAGE_CONSTANT) ||
           (stage.size_y > 1 && stage.mode_y == SM_NDIMAGE_CONSTANT);
}

// 8 and 16-bit integers are filtered as they are. The constant then has to be
// one of the type's values; SciPy truncates results, and truncating the
// constant beforehand gives the same extrema.
bool native_range(uint32_t dtype, double& low, double& high) {
    switch (dtype) {
    case SM_BOOL: // stored as bytes, as SciPy reads them
    case SM_UINT8: low = 0; high = UINT8_MAX; return true;
    case SM_INT8: low = INT8_MIN; high = INT8_MAX; return true;
    case SM_UINT16: low = 0; high = UINT16_MAX; return true;
    case SM_INT16: low = INT16_MIN; high = INT16_MAX; return true;
    default: return false;
    }
}

// Picks the element type; false if the tiles would leave most lanes idle on an
// array large enough for that to matter.
bool settle(TileProgram& program) {
    if (program.stages.empty() || program.shape.elements > INT32_MAX) return false;
    double low = 0, high = 0;
    if (program.in_dtype == program.out_dtype && native_range(program.in_dtype, low, high)) {
        program.element = program.in_dtype == SM_BOOL ? uint32_t{SM_UINT8} : program.in_dtype;
        for (const TileStage& stage : program.stages) {
            const double cval = std::trunc(stage.cval);
            if (uses_cval(stage) && !(cval >= low && cval <= high)) program.element = SM_FLOAT32;
        }
    }
    if (program.shape.elements < (uint64_t{1} << 16)) return true;
    for (const TileStage& stage : program.stages) {
        const uint64_t useful = stage.size_x > 1 ? 64 : 32;
        if (stage.width < useful) return false;
    }
    return true;
}
} // namespace

std::optional<TileProgram> plan_minmax_tiles(const Plan& plan) {
    TileProgram program;
    program.shape = plan.shape;
    program.in_dtype = plan.dtype;
    program.out_dtype = plan.out_dtype ? plan.out_dtype : plan.dtype;
    if (!plan.shape.ndim || !append_chain(program, plan.passes, SM_NDIMAGE_TILES_STORE, 0, 0, result_slot) ||
        !settle(program))
        return std::nullopt;
    return program;
}

std::optional<TileProgram> plan_minmax_tiles(const CompositePlan& plan) {
    const bool laplace = plan.combine_op == SM_NDIMAGE_COMBINE_MORPH_LAPLACE;
    if ((!laplace && plan.combine_op != SM_NDIMAGE_COMBINE_SUB) || plan.chains.size() != 2 || !plan.shape.ndim)
        return std::nullopt;
    TileProgram program;
    program.shape = plan.shape;
    program.in_dtype = plan.in_dtype;
    program.out_dtype = plan.out_dtype;
    const auto& first = plan.chains[0];
    const auto& second = plan.chains[1];
    bool fits = false;
    if (!laplace && first.empty()) { // input - chain: white top-hat
        fits = append_chain(program, second, SM_NDIMAGE_TILES_A_MINUS_V, input_slot, 0, result_slot);
    } else if (!laplace && second.empty()) { // chain - input: black top-hat
        fits = append_chain(program, first, SM_NDIMAGE_TILES_V_MINUS_A, input_slot, 0, result_slot);
    } else {
        // The second chain, from its own buffer, joins in the first one's last
        // stage; for the Laplacian, a sum, the other way round.
        const uint32_t held = program.buffers++;
        fits = laplace ? append_chain(program, first, SM_NDIMAGE_TILES_STORE, 0, 0, held) &&
                             append_chain(program, second, SM_NDIMAGE_TILES_LAPLACE, held, input_slot, result_slot)
                       : append_chain(program, second, SM_NDIMAGE_TILES_STORE, 0, 0, held) &&
                             append_chain(program, first, SM_NDIMAGE_TILES_V_MINUS_A, held, 0, result_slot);
        // A maximum and a minimum over the same windows need one stage, not two.
        if (fits && program.stages.size() == 2) {
            const TileStage& a = program.stages[laplace ? 0 : 1];
            const TileStage& b = program.stages[laplace ? 1 : 0];
            if (a.op == SM_NDIMAGE_TILES_MAX && b.op == SM_NDIMAGE_TILES_MIN && same_windows(a, b)) {
                TileStage both = a;
                both.op = SM_NDIMAGE_TILES_BOTH;
                both.combine = laplace ? SM_NDIMAGE_TILES_RANGE_LAPLACE : SM_NDIMAGE_TILES_RANGE;
                both.source = both.operand_a = both.operand_b = input_slot;
                both.destination = result_slot;
                program.stages.assign(1, both);
                program.buffers = first_temporary;
            }
        }
    }
    if (!fits || !settle(program)) return std::nullopt;
    return program;
}

namespace {
const char* element_tag(uint32_t element) {
    switch (element) {
    case SM_UINT8: return "u8";
    case SM_INT8: return "i8";
    case SM_UINT16: return "u16";
    case SM_INT16: return "i16";
    default: return "f32";
    }
}
size_t element_index(uint32_t element) {
    switch (element) {
    case SM_UINT8: return 1;
    case SM_INT8: return 2;
    case SM_UINT16: return 3;
    case SM_INT16: return 4;
    default: return 0;
    }
}

MTL::ComputePipelineState* pipeline(uint32_t element, size_t shape, const TileStage& stage, bool wide) {
    static std::atomic<MTL::ComputePipelineState*> known[5][shape_count][3][6][2][2] = {};
    const bool cval = uses_cval(stage);
    auto& slot = known[element_index(element)][shape][stage.op][stage.combine][wide][cval];
    if (MTL::ComputePipelineState* state = slot.load(std::memory_order_acquire)) return state;
    char kernel[64], key[32];
    std::snprintf(kernel, sizeof kernel, "sm_ndimage_minmax_%s_%ux%u", element_tag(element), tile_shapes[shape].rows,
                  tile_shapes[shape].registers);
    std::snprintf(key, sizeof key, "op%u,combine%u,wide%d,cval%d", stage.op, stage.combine, wide, cval);
    const gpu::Specialization constants{key, {gpu::Constant::of(0, stage.op), gpu::Constant::of(1, stage.combine),
                                              gpu::Constant::of(2, wide), gpu::Constant::of(3, cval)}};
    MTL::ComputePipelineState* state = gpu::resolve_pipeline(kernel, &constants);
    if (state->threadExecutionWidth() != simd_lanes)
        throw Error(SM_EBACKEND, "the tiled min/max kernels need SIMD groups of 32 threads");
    slot.store(state, std::memory_order_release);
    return state;
}

// Part of a stage's output: rows of its only slice, or whole slices.
struct Extent {
    uint64_t first = 0, end = 0;
};

// How far a stage can go when the first `ready` elements of its source (and of
// its operands) are complete.
uint64_t reachable(const TileStage& stage, uint64_t ready) {
    if (stage.slices > 1) return ready / (stage.height * stage.width);
    const uint64_t rows = ready / stage.width;
    if (rows == stage.height) return rows;
    if (stage.size_y == 1) return rows;
    if (stage.mode_y == SM_NDIMAGE_WRAP) return 0; // the first rows need the last ones
    const uint64_t reach = std::max(stage.before_y, stage.size_y - 1 - stage.before_y) + 1;
    return rows > reach ? rows - reach : 0;
}
} // namespace

BufferPtr run_minmax_tiles(sm_context* context, const TileProgram& program, const sm_array& input,
                           const std::function<std::string(const array::ConvertReport&)>& refuse,
                           bool allow_cpu_fallback, std::string& reason) {
    const uint64_t elements = program.shape.elements;
    const bool native = program.element != SM_FLOAT32;
    const bool wide = program.out_dtype == SM_FLOAT64;
    const bool cast = !native && program.out_dtype != SM_FLOAT32 && !wide;

    GpuOperationScope operation(context, true);
    gpu::doorbell();
    std::vector<BufferPtr> buffers(program.buffers);
    std::vector<const sm_buffer*> bound(program.buffers, nullptr);
    std::vector<uint64_t> ready(program.buffers, 0); // leading elements complete
    const uint64_t width = array::dtype_size(program.element);
    for (uint32_t i = result_slot; i < program.buffers; ++i) {
        buffers[i] = array::allocate(context, elements * (i == result_slot && wide ? sizeof(double) : width));
        bound[i] = buffers[i].get();
    }
    trace_mark("buffers");

    std::vector<uint64_t> done(program.stages.size(), 0);
    const auto encode = [&](gpu::Batch& batch, const TileStage& stage, const Extent& part) {
        const size_t shape = shape_for(stage);
        const TileShape tile = tile_shapes[shape];
        MTL::ComputePipelineState* state = pipeline(program.element, shape, stage, wide && stage.destination == result_slot);
        SMNdimageTilesParams params{};
        params.width = static_cast<uint32_t>(stage.width);
        params.height = static_cast<uint32_t>(stage.height);
        params.size_x = static_cast<uint32_t>(stage.size_x);
        params.size_y = static_cast<uint32_t>(stage.size_y);
        params.before_x = static_cast<uint32_t>(stage.before_x);
        params.before_y = static_cast<uint32_t>(stage.before_y);
        params.mode_x = stage.size_x > 1 ? stage.mode_x : uint32_t{SM_NDIMAGE_NEAREST};
        params.mode_y = stage.size_y > 1 ? stage.mode_y : uint32_t{SM_NDIMAGE_NEAREST};
        params.cval = static_cast<float>(stage.cval);
        if (native && uses_cval(stage)) params.integer_cval = static_cast<int32_t>(std::trunc(stage.cval));
        params.out_columns = static_cast<uint32_t>(simd_lanes * tile.registers + 1 - stage.size_x);
        params.groups_high = std::clamp<uint32_t>(
            static_cast<uint32_t>(state->maxTotalThreadsPerThreadgroup()) / simd_lanes, 1, 8);
        gpu::Grid grid;
        grid.threads[0] = simd_lanes * params.groups_high;
        grid.groups[0] = (stage.width + params.out_columns - 1) / params.out_columns;
        const uint64_t high = uint64_t{tile.rows} * params.groups_high;
        if (stage.slices > 1) {
            params.first_slice = static_cast<uint32_t>(part.first);
            params.end_row = params.height;
            grid.groups[1] = (stage.height + high - 1) / high;
            grid.groups[2] = part.end - part.first;
        } else {
            params.first_row = static_cast<uint32_t>(part.first);
            params.end_row = static_cast<uint32_t>(part.end);
            grid.groups[1] = (part.end - part.first + high - 1) / high;
            grid.groups[2] = 1;
        }
        const gpu::Binding bindings[4] = {gpu::bind(bound[stage.source], context), gpu::bind(bound[stage.operand_a], context),
                                          gpu::bind(bound[stage.operand_b], context),
                                          gpu::bind(bound[stage.destination], context)};
        batch.dispatch(state, &params, sizeof params, bindings, 4, grid);
    };
    // Encodes whatever the `loaded` leading input elements allow; false if nothing.
    const auto advance = [&](gpu::Batch& batch, uint64_t loaded) {
        bool any = false;
        ready[input_slot] = loaded;
        for (size_t i = 0; i < program.stages.size(); ++i) {
            const TileStage& stage = program.stages[i];
            const uint64_t unit = stage.slices > 1 ? stage.height * stage.width : stage.width;
            uint64_t end = reachable(stage, ready[stage.source]);
            if (stage.combine != SM_NDIMAGE_TILES_STORE)
                end = std::min({end, ready[stage.operand_a] / unit, ready[stage.operand_b] / unit});
            if (stage.slices == 1 && end < stage.height) end = end / 32 * 32;
            if (end <= done[i]) continue;
            encode(batch, stage, {done[i], end});
            done[i] = end;
            ready[stage.destination] = end * unit;
            any = true;
        }
        return any;
    };

    // Everything runs in bands: each batch takes the rows whose windows have
    // been loaded through all stages. The last band is small, so that little is
    // left to do once the input is complete.
    static const std::vector<double> schedule = [] {
        std::vector<double> parts;
        const char* text = std::getenv("SM_TILE_BANDS");
        for (const char* at = text ? text : "0.3,0.65,0.95"; *at;) {
            char* end = nullptr;
            parts.push_back(std::strtod(at, &end));
            if (end == at) break;
            at = *end ? end + 1 : end;
        }
        return parts;
    }();
    const TileStage& head = program.stages.front();
    const uint64_t head_rows = head.slices > 1 ? head.slices : head.height;
    const bool banded = elements >= (uint64_t{1} << 20) && head_rows >= 32;
    const uint64_t rows = banded ? head_rows : 1;
    const uint32_t bands = banded ? 20 : 1;
    array::ConvertReport report;
    BufferPtr typed, owned;
    std::unique_ptr<gpu::Input> direct;
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after the buffers they bind: destroyed first, waiting
    const auto store = [&](gpu::Batch& batch) {
        if (cast) typed = gpu::encode_store(context, batch, bound[result_slot], program.out_dtype, elements, /*dense_safe=*/false);
    };
    size_t next = 0;
    const auto loaded_rows = [&](const sm_buffer* source, uint64_t loaded) {
        if (loaded < rows && (next == schedule.size() || static_cast<double>(loaded) < schedule[next] * static_cast<double>(rows)))
            return;
        while (next < schedule.size() && static_cast<double>(loaded) >= schedule[next] * static_cast<double>(rows)) ++next;
        bound[input_slot] = source;
        auto batch = std::make_unique<gpu::Batch>(context);
        if (!advance(*batch, loaded * (elements / rows))) return;
        if (loaded == rows) store(*batch);
        batches.push_back(std::move(batch));
        batches.back()->commit();
    };
    // An earlier result is read where it lies, a small integer type that the
    // kernels do not take is expanded by the GPU: no bands, one batch.
    const uint64_t input_bytes = elements * array::dtype_size(input.dtype);
    if (native) owned = find_owned(context, input.data, input_bytes);
    if (!native && (array::is_small_int(input.dtype) || find_owned(context, input.data, input_bytes)))
        direct = std::make_unique<gpu::Input>(context, input, program.shape, /*raw_bool=*/true);
    const char* error = nullptr;
    const auto check = [&](const array::ConvertReport& values) -> std::string {
        error = values.filter_input_range_error();
        return error ? error : refuse(values);
    };
    if (owned || direct) {
        bound[input_slot] = owned ? owned.get() : direct->get();
        batches.push_back(std::make_unique<gpu::Batch>(context));
        gpu::Batch& batch = *batches.back();
        // Band by band, so that a converted band is filtered while it is still
        // in the GPU's caches.
        static const int setting = [] { const char* v = std::getenv("SM_DIRECT_BANDS"); return v ? std::atoi(v) : 8; }();
        const uint64_t parts = direct && elements >= (uint64_t{1} << 22) ? static_cast<uint64_t>(setting) : 1;
        for (uint64_t part = 0, begin = 0; part < parts; ++part) {
            const uint64_t end = part + 1 == parts ? elements : elements * (part + 1) / parts / gpu::Input::range_step * gpu::Input::range_step;
            if (direct) direct->encode(batch, begin, end);
            advance(batch, end);
            begin = end;
        }
        store(batch);
        if (owned) batch.commit();
        else reason = direct->run(batch, check);
    } else if (native) {
        buffers[input_slot] = array::load_native_banded(context, input, program.shape, rows, bands, loaded_rows);
    } else if (banded) {
        buffers[input_slot] = array::load_single_banded(context, input, program.shape, &report, /*raw_bool=*/true, rows, bands, loaded_rows);
    } else {
        buffers[input_slot] = array::load_single(context, input, program.shape, &report, /*raw_bool=*/true);
    }
    trace_mark("loaded");
    if (!native && !direct) reason = check(report);
    if (!reason.empty()) {
        batches.clear(); // waits
        if (!allow_cpu_fallback)
            throw Error(SM_ENOTSUP, error ? reason : "values exceed single-precision range; forced GPU cannot fall back to CPU");
        return BufferPtr{};
    }
    if (batches.empty()) {
        bound[input_slot] = buffers[input_slot].get();
        batches.push_back(std::make_unique<gpu::Batch>(context));
        advance(*batches.back(), elements);
        store(*batches.back());
        batches.back()->commit();
    }
    for (auto& batch : batches) batch->wait();
    trace_mark("waited");
    operation.complete();
    trace_mark("completed");
    batches.clear();
    trace_mark("released");
    return cast ? std::move(typed) : std::move(buffers[result_slot]);
}
} // namespace sm::detail::ndimage
