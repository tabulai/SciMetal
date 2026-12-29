// Host side of the tiled min/max kernels: turns filter plans into stages, and
// runs the stages on the leading rows while the rest of the input still loads.
#include "minmax_tiles.hpp"
#include "minmax_tiles_kernels.h"
#include "order_simd.hpp"
#include "core/device_io.hpp"
#include "kernels/sm_kernels.h"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/storage.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>

namespace sm::detail::ndimage {
namespace {
constexpr uint32_t input_slot = 0, result_slot = 1, first_temporary = 2;
constexpr uint32_t simd_lanes = 32;

bool tiles_can_wait_flag() noexcept {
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
uint32_t next_tiles_ticket() noexcept {
    static std::atomic<uint32_t> seq{1};
    uint32_t t = seq.fetch_add(1, std::memory_order_relaxed);
    if (!t) t = seq.fetch_add(1, std::memory_order_relaxed);
    return t;
}

// A kernel shape: a SIMD group covers `rows` output rows by 32 * `registers`
// columns; all but the row window's margin, (size_x - 1) * stride_x, come out.
struct TileShape {
    uint32_t rows, registers;
    const char *family, *suffix; // parts of the kernel's name
};
enum ShapeIndex : size_t {
    row8, row16, tile2x4, tile3x4, tile4x4, tile4x2, tile7x2, tile12x2, column20, // no taller than the windows
    blocks8, blocks16, blocks8x3,               // share whole blocks of rows, take no NaNs
    chain_line, chain1, chain3, chain5, chain7, // two filters over windows of so many rows
    vhrow_256x4,                                // hierarchical TG row kernel (5.25 KiB, high occupancy)
    shape_count
};
constexpr TileShape tile_shapes[shape_count] = {
    {1, 8, "", ""},         {1, 16, "", ""},        {2, 4, "", ""},         {3, 4, "", ""},         {4, 4, "", ""},
    {4, 2, "", ""},         {7, 2, "", ""},         {12, 2, "", ""},        {20, 1, "", ""},        {8, 1, "blocks_", ""},
    {16, 1, "blocks_", ""}, {8, 3, "blocks_", ""},  {1, 8, "chain_", "_1"}, {4, 4, "chain_", "_1"}, {4, 2, "chain_", "_3"},
    {4, 2, "chain_", "_5"}, {4, 2, "chain_", "_7"}, {256, 4, "vhrow_", ""}};

// The longest windows the tiles take. Rows beyond that would leave too few
// columns of a tile, columns would need more blocks than a threadgroup holds.
constexpr uint64_t longest_row_margin = 383, longest_column_window = 640;
// Windows over both axes up to these sizes run in one dispatch.
constexpr uint64_t longest_fused_margin = 30, longest_fused_column_window = 36;
// The most interleaved channels a row window steps over; wider inner axes are
// columns of their own.
constexpr uint64_t longest_stride = 16;
// Keeps positions, and twice a line's length, within the kernels' 32-bit
// integers, and elements within the range of the reciprocal of stride_x.
constexpr uint64_t longest_line = uint64_t{1} << 29, longest_strided_row = uint64_t{1} << 28;

uint64_t margin_of(uint64_t size, uint64_t stride) { return (size - 1) * stride; }

// A single row, filtered in runs of columns.
bool is_line(const TileStage& stage) { return stage.slices == 1 && stage.height == 1; }
// Two filters in one dispatch.
bool is_chain(const TileStage& stage) { return stage.op >= SM_NDIMAGE_TILES_OPEN; }

// The best shape for a stage's windows (measured on applegpu_g13d, 4096 x 4096).
// More rows per tile read each row fewer times but hold more registers, and more
// columns lose a smaller share to the margin.
ShapeIndex shape_for(const TileStage& stage, bool nans) {
    const uint64_t margin = margin_of(stage.size_x, stage.stride_x), y = stage.size_y;
    if (is_chain(stage)) return is_line(stage) ? chain_line : y == 1 ? chain1 : y == 3 ? chain3 : y == 5 ? chain5 : chain7;
    const bool both = stage.op == SM_NDIMAGE_TILES_BOTH;
    if (!nans && stage.stride_x == 1 && !is_line(stage) && y == 1 && !both &&
        stage.size_x >= 32 && stage.size_x <= 384 && stage.width >= 512)
        return vhrow_256x4;
    if (is_line(stage)) return margin <= 96 ? row8 : row16;
    if (margin > 30) return row16; // y is 1
    if (y == 1) return both && margin <= 20 ? tile7x2 : !both && margin <= 10 ? tile2x4 : tile4x4;
    if (y == 2) return tile2x4;
    if (y == 3) return tile3x4;
    if (y <= 6) return both && margin <= 20 ? tile4x2 : tile4x4;
    if (y < 12 || (both && (margin > 0 || y < 20))) return margin <= (both ? 24 : 16) ? tile7x2 : tile4x4;
    if (margin == 0 && y >= 20) return y <= 36 || both || nans ? column20 : y <= 48 ? blocks8 : blocks16;
    return y <= 24 || nans ? tile12x2 : blocks8x3;
}
// An opening or closing takes one dispatch rather than two for windows up to
// this margin.
uint64_t longest_chain_margin(const TileStage& stage) {
    switch (stage.size_y) {
    case 1: return is_line(stage) ? 30 : 20;
    case 3: return 12;
    case 5: return 8;
    default: return 0; // columns alone
    }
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
bool append_chain(TileProgram& program, std::vector<Pass> passes, uint32_t combine, uint32_t operand_a,
                  uint32_t operand_b, uint32_t destination) {
    for (Pass& pass : passes) pass = shortened(pass);
    std::vector<TileStage> stages;
    for (size_t i = 0; i < passes.size(); ++i) {
        const Pass& pass = passes[i];
        if (!is_minmax(pass)) return false;
        if (minmax_identity(pass)) continue;
        if (!folds_once(pass)) return false;
        if (gpu_minmax_use_vanherk(pass)) {
            if (pass.mode == SM_NDIMAGE_CONSTANT && std::isnan(pass.cval)) return false;
            program.long_windows = true;
        }
        TileStage stage;
        stage.op = op_of(pass);
        stage.cval = pass.cval;
        if (pass.inner <= longest_stride && margin_of(pass.size, pass.inner) <= longest_row_margin) {
            stage.height = pass.outer;
            stage.width = pass.length * pass.inner;
            stage.size_x = pass.size;
            stage.before_x = pass.before;
            stage.stride_x = pass.inner;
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
            if (row.inner <= longest_stride && row.length * row.inner == pass.inner && row.kind == pass.kind &&
                folds_once(row) && margin_of(row.size, row.inner) <= longest_fused_margin &&
                pass.size <= longest_fused_column_window &&
                (row.mode != SM_NDIMAGE_CONSTANT || pass.mode != SM_NDIMAGE_CONSTANT || row.cval == pass.cval)) {
                stage.size_x = row.size;
                stage.before_x = row.before;
                stage.stride_x = row.inner;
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
           a.size_y == b.size_y && a.stride_x == b.stride_x && a.before_x == b.before_x && a.before_y == b.before_y && a.mode_x == b.mode_x &&
           a.mode_y == b.mode_y && (a.cval == b.cval || (a.mode_x != SM_NDIMAGE_CONSTANT && a.mode_y != SM_NDIMAGE_CONSTANT));
}

bool uses_cval(const TileStage& stage) {
    return (stage.size_x > 1 && stage.mode_x == SM_NDIMAGE_CONSTANT) ||
           (stage.size_y > 1 && stage.mode_y == SM_NDIMAGE_CONSTANT);
}

// The one stage for an extremum of the opposite extremum, if the kernels have it.
std::optional<TileStage> chain_of(const TileStage& a, const TileStage& b) {
    if (a.combine != SM_NDIMAGE_TILES_STORE || b.source != a.destination || a.op + b.op != 1) return std::nullopt;
    if (a.slices != b.slices || a.height != b.height || a.width != b.width || a.stride_x != b.stride_x ||
        a.size_x != b.size_x || a.size_y != b.size_y || a.mode_x != b.mode_x || a.mode_y != b.mode_y)
        return std::nullopt;
    if (uses_cval(a) && (a.cval != b.cval || std::isnan(a.cval))) return std::nullopt;
    if (a.size_y != 1 && a.size_y != 3 && a.size_y != 5 && a.size_y != 7) return std::nullopt;
    if (margin_of(a.size_x, a.stride_x) > longest_chain_margin(a)) return std::nullopt;
    TileStage both = b;
    both.op = a.op == SM_NDIMAGE_TILES_MIN ? SM_NDIMAGE_TILES_OPEN : SM_NDIMAGE_TILES_CLOSE;
    both.source = a.source;
    both.before_x = a.before_x;
    both.before_y = a.before_y;
    both.before_x2 = b.before_x;
    both.before_y2 = b.before_y;
    // Tiles lie on the array and hold what positions off it repeat; the first
    // filter's windows around those wrap at most once.
    const TileShape& tile = tile_shapes[shape_for(both, false)];
    const uint64_t after_y2 = b.size_y - 1 - b.before_y, after_x2 = b.size_x - 1 - b.before_x;
    const auto apart = [](uint64_t p, uint64_t q) { return p > q ? p - q : q - p; };
    if (both.height < tile.rows || both.width < simd_lanes * tile.registers || apart(after_y2, b.before_y) >= tile.rows)
        return std::nullopt;
    if (2 * std::max(b.before_x, after_x2) * b.stride_x >= simd_lanes) return std::nullopt;
    if (2 * (a.size_y - 1) >= a.height || 2 * (a.size_x - 1) * a.stride_x >= a.width) return std::nullopt;
    return both;
}

// Integers are filtered as integers: the dtype the buffers then hold and its
// range. The padding constant has to be one of its values; SciPy truncates
// results, and truncating the constant beforehand gives the same extrema.
struct IntegerElement {
    uint32_t dtype = 0;
    double low = 0, high = 0;
};
IntegerElement integer_element(uint32_t dtype) {
    switch (dtype) {
    case SM_BOOL: // stored as bytes, as SciPy reads them
    case SM_UINT8: return {SM_UINT8, 0, UINT8_MAX};
    case SM_INT8: return {SM_INT8, INT8_MIN, INT8_MAX};
    case SM_UINT16: return {SM_UINT16, 0, UINT16_MAX};
    case SM_INT16: return {SM_INT16, INT16_MIN, INT16_MAX};
    case SM_UINT64: // if the values allow it, which loading them tells
    case SM_UINT32: return {SM_UINT32, 0, UINT32_MAX};
    case SM_INT64:
    case SM_INT32: return {SM_INT32, INT32_MIN, INT32_MAX};
    default: return {};
    }
}

// Picks the element type; false if a stage does not fit the kernels' integers or
// would leave most lanes idle on an array large enough for that to matter.
bool settle(TileProgram& program) {
    if (program.stages.empty() || program.shape.elements > INT32_MAX) return false;
    const IntegerElement integer = integer_element(program.in_dtype);
    if (integer.dtype && program.in_dtype == program.out_dtype) {
        program.element = integer.dtype;
        for (const TileStage& stage : program.stages) {
            const double cval = std::trunc(stage.cval);
            if (uses_cval(stage) && !(cval >= integer.low && cval <= integer.high)) program.element = SM_FLOAT32;
        }
    }
    for (const TileStage& stage : program.stages) {
        if (stage.height > longest_line || stage.width / stage.stride_x > longest_line) return false;
        if (stage.stride_x > 1 && stage.width > longest_strided_row) return false;
        const uint64_t useful = stage.size_x > 1 ? 64 : 32;
        if (stage.width < useful && program.shape.elements >= (uint64_t{1} << 16)) return false;
    }
    if (program.stages.size() == 2) program.chain = chain_of(program.stages[0], program.stages[1]);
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
        // A maximum and a minimum over the same windows need one stage, not two,
        // unless the windows are so tall that sharing blocks saves more.
        if (fits && program.stages.size() == 2) {
            const TileStage& a = program.stages[laplace ? 0 : 1];
            const TileStage& b = program.stages[laplace ? 1 : 0];
            if (a.op == SM_NDIMAGE_TILES_MAX && b.op == SM_NDIMAGE_TILES_MIN && same_windows(a, b) && a.size_y <= 96) {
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

bool minmax_tiles_keep_integers(const CompositePlan& plan) noexcept {
    try {
        const auto program = plan_minmax_tiles(plan);
        return program && program->element != SM_FLOAT32;
    } catch (...) { // out of memory
        return false;
    }
}

namespace {
constexpr uint32_t element_dtypes[] = {SM_FLOAT32, SM_UINT8, SM_INT8, SM_UINT16, SM_INT16, SM_UINT32, SM_INT32};
constexpr const char* element_tags[] = {"f32", "u8", "u8", "u16", "u16", "u32", "u32"};
bool is_signed(uint32_t element) { return element == SM_INT8 || element == SM_INT16 || element == SM_INT32; }

// `careful`: a chain at the first or last rows, any other kernel with NaNs in
// its input.
MTL::ComputePipelineState* pipeline(uint32_t element, ShapeIndex shape, const TileStage& stage, bool wide, bool careful) {
    static std::atomic<MTL::ComputePipelineState*> known[std::size(element_dtypes)][shape_count][3][6][2][2][2][2][2] = {};
    const size_t type = static_cast<size_t>(std::find(std::begin(element_dtypes), std::end(element_dtypes), element) -
                                            std::begin(element_dtypes));
    const bool cval = uses_cval(stage), strided = stage.stride_x > 1, chain = is_chain(stage);
    const bool flat = stage.size_y == 1;
    auto& slot = known[type][shape][chain ? stage.op - SM_NDIMAGE_TILES_OPEN : stage.op][stage.combine][wide][cval][strided][careful][flat];
    if (MTL::ComputePipelineState* state = slot.load(std::memory_order_acquire)) return state;
    const TileShape& tile = tile_shapes[shape];
    char kernel[64], key[80];
    std::snprintf(kernel, sizeof kernel, "sm_ndimage_minmax_%s%s_%ux%u%s", tile.family, element_tags[type], tile.rows,
                  tile.registers, tile.suffix);
    std::snprintf(key, sizeof key, "op%u,combine%u,wide%d,cval%d,strided%d,careful%d,flat%d,signed%d,sf32=0", stage.op,
                  stage.combine, wide, cval, strided, careful, flat, is_signed(element));
    const gpu::Specialization constants{
        key, {gpu::Constant::of(0, stage.op), gpu::Constant::of(1, stage.combine), gpu::Constant::of(2, wide),
              gpu::Constant::of(3, cval), gpu::Constant::of(4, strided), gpu::Constant::of(5, chain && careful),
              gpu::Constant::of(6, !chain && careful), gpu::Constant::of(7, flat),
              gpu::Constant::of(8, is_signed(element)), gpu::Constant::of(9, false), gpu::Constant::of(10, false)}};
    MTL::ComputePipelineState* state = gpu::resolve_pipeline(kernel, &constants);
    if (state->threadExecutionWidth() != simd_lanes)
        throw Error(SM_EBACKEND, "the tiled min/max kernels need SIMD groups of 32 threads");
    slot.store(state, std::memory_order_release);
    return state;
}

MTL::ComputePipelineState* strict_pipeline(bool is_f64, ShapeIndex shape, const TileStage& stage, bool careful,
                                           bool neg_zero, bool exact_fp) {
    static std::atomic<MTL::ComputePipelineState*> known[2][shape_count][3][6][2][2][2][2][2][2] = {};
    const bool cval = uses_cval(stage), strided = stage.stride_x > 1, chain = is_chain(stage);
    const bool flat = stage.size_y == 1;
    const bool ex = !is_f64 && exact_fp && stage.combine != SM_NDIMAGE_TILES_STORE;
    auto& slot = known[is_f64 ? 1 : 0][shape][chain ? stage.op - SM_NDIMAGE_TILES_OPEN : stage.op][stage.combine][cval][strided][careful][flat][neg_zero][ex];
    if (MTL::ComputePipelineState* state = slot.load(std::memory_order_acquire)) return state;
    const TileShape& tile = tile_shapes[shape];
    char kernel[64], key[112];
    std::snprintf(kernel, sizeof kernel, "sm_ndimage_minmax_%s%s_%ux%u%s", tile.family, is_f64 ? "f64" : "u32",
                  tile.rows, tile.registers, tile.suffix);
    std::snprintf(key, sizeof key, "strict%d,op%u,combine%u,cval%d,strided%d,careful%d,flat%d,nz%d,ex%d", is_f64 ? 64 : 32,
                  stage.op, stage.combine, cval, strided, careful, flat, neg_zero, ex);
    const gpu::Specialization constants{
        key, {gpu::Constant::of(0, stage.op), gpu::Constant::of(1, stage.combine), gpu::Constant::of(2, false),
              gpu::Constant::of(3, cval), gpu::Constant::of(4, strided), gpu::Constant::of(5, chain && careful),
              gpu::Constant::of(6, false), gpu::Constant::of(7, flat),
              gpu::Constant::of(8, neg_zero), gpu::Constant::of(9, !is_f64), gpu::Constant::of(10, ex)}};
    MTL::ComputePipelineState* state = gpu::resolve_pipeline(kernel, &constants);
    if (state->threadExecutionWidth() != simd_lanes)
        throw Error(SM_EBACKEND, "the tiled min/max kernels need SIMD groups of 32 threads");
    slot.store(state, std::memory_order_release);
    return state;
}

ShapeIndex shape_for_f64(const TileStage& stage) {
    const uint64_t margin = margin_of(stage.size_x, stage.stride_x), y = stage.size_y;
    if (is_chain(stage)) return is_line(stage) ? chain_line : y == 1 ? chain1 : y == 3 ? chain3 : y == 5 ? chain5 : chain7;
    const bool both = stage.op == SM_NDIMAGE_TILES_BOTH;
    if (stage.stride_x == 1 && !is_line(stage) && y == 1 && !both &&
        stage.size_x >= 32 && stage.size_x <= 384 && stage.width >= 512)
        return vhrow_256x4;
    if (is_line(stage)) return margin <= 96 ? row8 : row16;
    if (margin > 30) return row16;
    if (y == 1) return both && margin <= 20 ? tile4x2 : tile2x4;
    if (both) return y >= 4 ? (margin <= 24 ? tile4x2 : tile2x4) : (y == 3 ? tile3x4 : tile2x4);
    if (y == 2) return tile2x4;
    if (y == 3) return tile3x4;
    if (y <= 6) return margin <= 24 ? tile4x2 : tile3x4;
    if (margin == 0 && y >= 20) return y <= 36 ? column20 : y <= 48 ? blocks8 : blocks16;
    if (y <= 24) return tile7x2;
    return blocks8x3;
}

#if defined(__ARM_NEON) && defined(__aarch64__)
inline void tiles_ldnp_u32x4x2(const void* from, uint32x4_t& a, uint32x4_t& b) noexcept {
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(a), "=w"(b) : "r"(from), "m"(*static_cast<const uint8_t(*)[32]>(from)));
}
inline void tiles_stnp_u32x4x2(void* to, uint32x4_t a, uint32x4_t b) noexcept {
    __asm__("stnp %q1, %q2, [%3]" : "=m"(*static_cast<uint8_t(*)[32]>(to)) : "w"(a), "w"(b), "r"(to));
}
#endif

struct StrictScan {
    bool has_nan = false;
    bool has_neg_zero = false;
    bool has_tiny = false; // float32 only: 0 < |x| < 2^-101 (may trigger subnormal FTZ in combine)
};

StrictScan scan_strict_only(const void* data, uint32_t dtype, uint64_t begin, uint64_t end) noexcept {
    StrictScan out;
    const uint64_t n = end - begin;
    if (!n) return out;
    if (dtype == SM_FLOAT64) {
        const auto* s = static_cast<const double*>(data) + begin;
        uint64_t i = 0;
        bool nan = false, nz = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
        const uint64x2_t abs_mask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
        const uint64x2_t negz_mask = vdupq_n_u64(0x8000000000000000ULL);
        uint64x2_t vnan = vdupq_n_u64(0ULL), vnz = vdupq_n_u64(0ULL);
        for (; i + 8 <= n; i += 8) {
            uint32x4_t a0, a1, a2, a3;
            tiles_ldnp_u32x4x2(s + i, a0, a1);
            tiles_ldnp_u32x4x2(s + i + 4, a2, a3);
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
            const uint64_t u = std::bit_cast<uint64_t>(s[i]);
            if ((u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) nan = true;
            if (u == 0x8000000000000000ULL) nz = true;
        }
        out.has_nan = nan;
        out.has_neg_zero = nz;
    } else {
        const auto* s = static_cast<const float*>(data) + begin;
        uint64_t i = 0;
        bool nan = false, nz = false, tiny = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
        const uint32x4_t negz_mask = vdupq_n_u32(0x80000000u);
        const uint32x4_t one = vdupq_n_u32(1u);
        const uint32x4_t tiny_lim = vdupq_n_u32(0x0CFFFFFFu);
        uint32x4_t vnan = vdupq_n_u32(0u), vnz = vdupq_n_u32(0u), vtiny = vdupq_n_u32(0u);
        for (; i + 16 <= n; i += 16) {
            uint32x4_t u0, u1, u2, u3;
            tiles_ldnp_u32x4x2(s + i, u0, u1);
            tiles_ldnp_u32x4x2(s + i + 8, u2, u3);
            const uint32x4_t a0 = vandq_u32(u0, abs_mask), a1 = vandq_u32(u1, abs_mask);
            const uint32x4_t a2 = vandq_u32(u2, abs_mask), a3 = vandq_u32(u3, abs_mask);
            vnan = vorrq_u32(vnan, vorrq_u32(
                vorrq_u32(vcgtq_u32(a0, exp_mask), vcgtq_u32(a1, exp_mask)),
                vorrq_u32(vcgtq_u32(a2, exp_mask), vcgtq_u32(a3, exp_mask))));
            vnz = vorrq_u32(vnz, vorrq_u32(
                vorrq_u32(vceqq_u32(u0, negz_mask), vceqq_u32(u1, negz_mask)),
                vorrq_u32(vceqq_u32(u2, negz_mask), vceqq_u32(u3, negz_mask))));
            vtiny = vorrq_u32(vtiny, vorrq_u32(
                vorrq_u32(vcltq_u32(vsubq_u32(a0, one), tiny_lim), vcltq_u32(vsubq_u32(a1, one), tiny_lim)),
                vorrq_u32(vcltq_u32(vsubq_u32(a2, one), tiny_lim), vcltq_u32(vsubq_u32(a3, one), tiny_lim))));
        }
        nan = vmaxvq_u32(vnan) != 0;
        nz = vmaxvq_u32(vnz) != 0;
        tiny = vmaxvq_u32(vtiny) != 0;
#endif
        for (; i < n; ++i) {
            const uint32_t u = std::bit_cast<uint32_t>(s[i]);
            const uint32_t a = u & 0x7FFFFFFFu;
            if (a > 0x7F800000u) nan = true;
            if (u == 0x80000000u) nz = true;
            if (a - 1u < 0x0CFFFFFFu) tiny = true;
        }
        out.has_nan = nan;
        out.has_neg_zero = nz;
        out.has_tiny = tiny;
    }
    return out;
}

StrictScan stream_strict_chunk(const sm_array& input, void* dst_raw, uint64_t begin, uint64_t end) noexcept {
    StrictScan out;
    const uint64_t n = end - begin;
    if (!n) return out;
    if (input.dtype == SM_FLOAT64) {
        const auto* s = static_cast<const double*>(input.data) + begin;
        auto* d = static_cast<double*>(dst_raw) + begin;
        uint64_t i = 0;
        bool nan = false, nz = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
        const uint64x2_t abs_mask = vdupq_n_u64(0x7FFFFFFFFFFFFFFFULL);
        const uint64x2_t negz_mask = vdupq_n_u64(0x8000000000000000ULL);
        uint64x2_t vnan = vdupq_n_u64(0ULL), vnz = vdupq_n_u64(0ULL);
        for (; i + 8 <= n; i += 8) {
            uint32x4_t a0, a1, a2, a3;
            tiles_ldnp_u32x4x2(s + i, a0, a1);
            tiles_ldnp_u32x4x2(s + i + 4, a2, a3);
            tiles_stnp_u32x4x2(d + i, a0, a1);
            tiles_stnp_u32x4x2(d + i + 4, a2, a3);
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
            d[i] = v;
            const uint64_t u = std::bit_cast<uint64_t>(v);
            if ((u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) nan = true;
            if (u == 0x8000000000000000ULL) nz = true;
        }
        simd::stream_fence();
        out.has_nan = nan;
        out.has_neg_zero = nz;
    } else {
        const auto* s = static_cast<const float*>(input.data) + begin;
        auto* d = static_cast<float*>(dst_raw) + begin;
        uint64_t i = 0;
        bool nan = false, nz = false, tiny = false;
#if defined(__ARM_NEON) && defined(__aarch64__)
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
        const uint32x4_t negz_mask = vdupq_n_u32(0x80000000u);
        const uint32x4_t one = vdupq_n_u32(1u);
        const uint32x4_t tiny_lim = vdupq_n_u32(0x0CFFFFFFu);
        uint32x4_t vnan = vdupq_n_u32(0u), vnz = vdupq_n_u32(0u), vtiny = vdupq_n_u32(0u);
        for (; i + 16 <= n; i += 16) {
            uint32x4_t u0, u1, u2, u3;
            tiles_ldnp_u32x4x2(s + i, u0, u1);
            tiles_ldnp_u32x4x2(s + i + 8, u2, u3);
            tiles_stnp_u32x4x2(d + i, u0, u1);
            tiles_stnp_u32x4x2(d + i + 8, u2, u3);
            const uint32x4_t a0 = vandq_u32(u0, abs_mask), a1 = vandq_u32(u1, abs_mask);
            const uint32x4_t a2 = vandq_u32(u2, abs_mask), a3 = vandq_u32(u3, abs_mask);
            vnan = vorrq_u32(vnan, vorrq_u32(
                vorrq_u32(vcgtq_u32(a0, exp_mask), vcgtq_u32(a1, exp_mask)),
                vorrq_u32(vcgtq_u32(a2, exp_mask), vcgtq_u32(a3, exp_mask))));
            vnz = vorrq_u32(vnz, vorrq_u32(
                vorrq_u32(vceqq_u32(u0, negz_mask), vceqq_u32(u1, negz_mask)),
                vorrq_u32(vceqq_u32(u2, negz_mask), vceqq_u32(u3, negz_mask))));
            vtiny = vorrq_u32(vtiny, vorrq_u32(
                vorrq_u32(vcltq_u32(vsubq_u32(a0, one), tiny_lim), vcltq_u32(vsubq_u32(a1, one), tiny_lim)),
                vorrq_u32(vcltq_u32(vsubq_u32(a2, one), tiny_lim), vcltq_u32(vsubq_u32(a3, one), tiny_lim))));
        }
        nan = vmaxvq_u32(vnan) != 0;
        nz = vmaxvq_u32(vnz) != 0;
        tiny = vmaxvq_u32(vtiny) != 0;
#endif
        for (; i < n; ++i) {
            const float v = s[i];
            d[i] = v;
            const uint32_t u = std::bit_cast<uint32_t>(v);
            const uint32_t a = u & 0x7FFFFFFFu;
            if (a > 0x7F800000u) nan = true;
            if (u == 0x80000000u) nz = true;
            if (a - 1u < 0x0CFFFFFFu) tiny = true;
        }
        simd::stream_fence();
        out.has_nan = nan;
        out.has_neg_zero = nz;
        out.has_tiny = tiny;
    }
    return out;
}

// Hardware ARM64 NEON IEEE-754 float64 combine on unified memory (4x-7x faster than software
// FP64 on Apple GPU, overlapped per-band while the GPU finishes trailing bands!).
void run_cpu_combine_f64(uint32_t op, const double* a, const double* b, const double* c,
                         double* dst, uint64_t begin, uint64_t end) noexcept {
    const uint64_t count = end - begin;
    if (!count) return;
    parallel::parallel_for(count, uint64_t{1} << 15, [&](unsigned, uint64_t lo, uint64_t hi) {
        const uint64_t n = hi - lo;
        const double* pa = a + begin + lo;
        const double* pb = b + begin + lo;
        double* pd = dst + begin + lo;
        uint64_t i = 0;
        if (op == 0u) {
#if defined(__ARM_NEON) && defined(__aarch64__)
            for (; i + 8 <= n; i += 8) {
                const float64x2_t r0 = vsubq_f64(vld1q_f64(pa + i),     vld1q_f64(pb + i));
                const float64x2_t r1 = vsubq_f64(vld1q_f64(pa + i + 2), vld1q_f64(pb + i + 2));
                const float64x2_t r2 = vsubq_f64(vld1q_f64(pa + i + 4), vld1q_f64(pb + i + 4));
                const float64x2_t r3 = vsubq_f64(vld1q_f64(pa + i + 6), vld1q_f64(pb + i + 6));
                vst1q_f64(pd + i, r0);     vst1q_f64(pd + i + 2, r1);
                vst1q_f64(pd + i + 4, r2); vst1q_f64(pd + i + 6, r3);
            }
#endif
            for (; i < n; ++i) pd[i] = pa[i] - pb[i];
        } else {
            const double* pc = c + begin + lo;
#if defined(__ARM_NEON) && defined(__aarch64__)
            for (; i + 8 <= n; i += 8) {
                const float64x2_t c0 = vld1q_f64(pc + i),     c1 = vld1q_f64(pc + i + 2);
                const float64x2_t c2 = vld1q_f64(pc + i + 4), c3 = vld1q_f64(pc + i + 6);
                const float64x2_t r0 = vsubq_f64(vsubq_f64(vaddq_f64(vld1q_f64(pa + i),     vld1q_f64(pb + i)),     c0), c0);
                const float64x2_t r1 = vsubq_f64(vsubq_f64(vaddq_f64(vld1q_f64(pa + i + 2), vld1q_f64(pb + i + 2)), c1), c1);
                const float64x2_t r2 = vsubq_f64(vsubq_f64(vaddq_f64(vld1q_f64(pa + i + 4), vld1q_f64(pb + i + 4)), c2), c2);
                const float64x2_t r3 = vsubq_f64(vsubq_f64(vaddq_f64(vld1q_f64(pa + i + 6), vld1q_f64(pb + i + 6)), c3), c3);
                vst1q_f64(pd + i, r0);     vst1q_f64(pd + i + 2, r1);
                vst1q_f64(pd + i + 4, r2); vst1q_f64(pd + i + 6, r3);
            }
#endif
            for (; i < n; ++i) pd[i] = ((pa[i] + pb[i]) - pc[i]) - pc[i];
        }
    });
}

// When the GPU gets the rows loaded so far, as shares of the input. A command
// buffer takes 0.15 to 0.25 ms to start, so sending a few rows at once hides much
// of that behind the loading, and on large inputs half of the work can be done
// meanwhile. Each further buffer costs the GPU another 35 us. (Measured from
// 1024 x 1024 to 4096 x 4096: the early batch saves 5 to 20 % of the call; five
// buffers instead of three cost 4 % on average and 10 % where the GPU is busiest,
// two early batches cost 4 % on inputs below 48 MB.)
constexpr double early_share[] = {0.05}, streamed_shares[] = {0.10, 0.45, 0.80};
constexpr uint64_t least_banded_bytes = uint64_t{1} << 20, least_streamed_bytes = uint64_t{48} << 20;
constexpr uint32_t loader_bands = 20;

bool contains_nan(const float* values, uint64_t elements) {
    std::atomic<bool> found{false};
    parallel::parallel_for(elements, uint64_t{1} << 16, [&](unsigned, uint64_t begin, uint64_t end) {
        bool any = false;
        for (uint64_t i = begin; i < end; ++i) any |= values[i] != values[i];
        if (any) found.store(true, std::memory_order_relaxed);
    });
    return found.load(std::memory_order_relaxed);
}

// Part of a stage's output, in the steps it progresses by: rows, whole slices if
// it has several, or the elements of a line.
struct Extent {
    uint64_t first = 0, end = 0;
};
uint64_t step_elements(const TileStage& stage) {
    return stage.slices > 1 ? stage.height * stage.width : is_line(stage) ? 1 : stage.width;
}

// How far a stage can go when the first `ready` elements of its source (and of
// its operands) are complete.
uint64_t reachable(const TileStage& stage, uint64_t ready) {
    const bool line = is_line(stage);
    const uint64_t steps = ready / step_elements(stage), all = stage.slices > 1 ? stage.slices : line ? stage.width : stage.height;
    if (steps == all || stage.slices > 1) return steps;
    const uint64_t size = line ? stage.size_x : stage.size_y, before = line ? stage.before_x : stage.before_y;
    if (size > 1) {
        if ((line ? stage.mode_x : stage.mode_y) == SM_NDIMAGE_WRAP) return 0; // the first windows need the end
        const uint64_t before2 = !is_chain(stage) ? 0 : line ? stage.before_x2 : stage.before_y2;
        const uint64_t reach2 = is_chain(stage) ? std::max(before2, size - 1 - before2) : 0;
        const uint64_t reach = (std::max(before, size - 1 - before) + reach2 + 1) * (line ? stage.stride_x : 1);
        if (steps <= reach) return 0;
        const uint64_t end = steps - reach;
        // Threadgroups that share blocks should be complete: their cost hardly
        // depends on how many of the rows are asked for.
        return line ? end / 4096 * 4096 : size > 36 ? end / 128 * 128 : stage.width < 65536 ? end / 32 * 32 : end;
    }
    return line ? steps / 4096 * 4096 : stage.width < 65536 ? steps / 32 * 32 : steps;
}
} // namespace

BufferPtr run_minmax_tiles(sm_context* context, const TileProgram& program, const sm_array& input,
                           const std::function<std::string(const array::ConvertReport&)>& refuse,
                           bool allow_cpu_fallback, bool nans_to_cpu, std::string& reason) {
    const uint64_t elements = program.shape.elements;
    const bool native = program.element != SM_FLOAT32;
    const bool wide = native ? array::dtype_size(program.out_dtype) == 8 : program.out_dtype == SM_FLOAT64;
    const bool cast = !native && program.out_dtype != SM_FLOAT32 && !wide;

    GpuOperationScope operation(context, true);
    gpu::doorbell();
    std::vector<BufferPtr> buffers(program.buffers);
    std::vector<const sm_buffer*> bound(program.buffers, nullptr);
    std::vector<uint64_t> ready(program.buffers, 0); // leading elements complete
    const uint64_t width = array::dtype_size(program.element);
    const auto allocate = [&](uint32_t slot) {
        const uint64_t bytes = elements * (slot == result_slot && wide ? sizeof(double) : width);
        if (slot == result_slot && !cast) buffers[slot] = array::allocate(context, bytes);
        else buffers[slot] = allocate_scratch(context, bytes, Fill::scratch);
        bound[slot] = buffers[slot].get();
    };
    allocate(result_slot);
    bool chained = program.chain.has_value(); // which needs no temporaries
    std::vector<TileStage> stages = chained ? std::vector<TileStage>{*program.chain} : program.stages;
    for (uint32_t i = first_temporary; !chained && i < program.buffers; ++i) allocate(i);
    trace_mark(chained ? "tiles, chained" : "tiles");

    std::vector<uint64_t> done(stages.size(), 0);
    // Whether there may be any in what the next batch reads.
    bool nans = std::any_of(stages.begin(), stages.end(), [](const TileStage& stage) { return uses_cval(stage) && std::isnan(stage.cval); });
    const auto encode = [&](gpu::Batch& batch, const TileStage& stage, const Extent& part, const Extent& rows, bool careful) {
        const ShapeIndex shape = shape_for(stage, nans);
        const TileShape& tile = tile_shapes[shape];
        MTL::ComputePipelineState* state =
            pipeline(program.element, shape, stage, wide && stage.destination == result_slot, careful);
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
        if (native && uses_cval(stage))
            params.integer_cval = static_cast<int32_t>(static_cast<uint32_t>(static_cast<int64_t>(stage.cval)));
        params.before_x2 = static_cast<uint32_t>(stage.before_x2);
        params.before_y2 = static_cast<uint32_t>(stage.before_y2);
        params.out_columns = static_cast<uint32_t>(simd_lanes * tile.registers -
                                                   margin_of(stage.size_x, stage.stride_x) * (is_chain(stage) ? 2 : 1));
        params.stride_x = static_cast<uint32_t>(stage.stride_x);
        params.stride_reciprocal = static_cast<uint32_t>((uint64_t{1} << 32) / stage.stride_x + 1);
        params.pixels = static_cast<uint32_t>(stage.width / stage.stride_x);
        params.first_row = static_cast<uint32_t>(rows.first);
        params.end_row = static_cast<uint32_t>(rows.end);
        params.end_column = params.width;
        gpu::Grid grid;
        if (stage.slices > 1) {
            params.first_slice = static_cast<uint32_t>(part.first);
            grid.groups[2] = part.end - part.first;
        } else if (is_line(stage)) {
            params.first_column = static_cast<uint32_t>(part.first);
            params.end_column = static_cast<uint32_t>(part.end);
        }
        const auto runs = [](uint64_t count, uint64_t run) { return (count + run - 1) / run; };
        if (shape == vhrow_256x4) {
            params.out_columns = static_cast<uint32_t>(1024 - (stage.size_x - 1));
            params.groups_high = 1;
            grid.threads[0] = 256;
            grid.groups[0] = runs(params.end_column - params.first_column, params.out_columns);
            grid.groups[1] = params.end_row - params.first_row;
        } else {
            const uint64_t tiles_high = runs(params.end_row - params.first_row, tile.rows);
            params.groups_high = static_cast<uint32_t>(std::clamp<uint64_t>(
                std::min<uint64_t>(state->maxTotalThreadsPerThreadgroup() / simd_lanes, tiles_high), 1, 8));
            grid.threads[0] = simd_lanes * params.groups_high;
            grid.groups[0] = runs(params.end_column - params.first_column, params.out_columns);
            grid.groups[1] = runs(tiles_high, params.groups_high);
        }
        const gpu::Binding bindings[4] = {gpu::bind(bound[stage.source], context), gpu::bind(bound[stage.operand_a], context),
                                          gpu::bind(bound[stage.operand_b], context),
                                          gpu::bind(bound[stage.destination], context)};
        batch.dispatch(state, &params, sizeof params, bindings, 4, grid);
    };
    const auto encode_part = [&](gpu::Batch& batch, const TileStage& stage, const Extent& part) {
        const Extent rows = stage.slices > 1 || is_line(stage) ? Extent{0, stage.height} : part;
        if (!is_chain(stage)) return encode(batch, stage, part, rows, nans);
        // The kernel for inner rows takes the whole tiles between the edges.
        const uint64_t tile = tile_shapes[shape_for(stage, false)].rows, above = stage.before_y + stage.before_y2;
        const uint64_t below = 2 * (stage.size_y - 1) - above;
        const uint64_t short_of = rows.first < above ? (above - rows.first + tile - 1) / tile * tile : 0;
        const uint64_t first = std::min(rows.first + short_of, rows.end);
        const uint64_t tiles = first + below < stage.height ? (stage.height - below - first) / tile : 0;
        const uint64_t end = std::min(first + tiles * tile, rows.end);
        if (rows.first < first) encode(batch, stage, part, {rows.first, first}, true);
        if (first < end) encode(batch, stage, part, {first, end}, false);
        if (end < rows.end) encode(batch, stage, part, {end, rows.end}, true);
    };
    // A NaN has turned up (or an infinity, which would do no harm). Windows so
    // long that the general kernels will redo everything if it was a NaN need no
    // care. The plain stages go on from where a chain has got to.
    const auto beware = [&] {
        nans |= !program.long_windows;
        if (!chained) return;
        const uint64_t finished = done[0];
        stages = program.stages;
        chained = false;
        const TileStage& second = stages.back();
        const uint64_t reach = second.slices > 1 ? 0
            : is_line(second) ? std::max(second.before_x, second.size_x - 1 - second.before_x) * second.stride_x
                              : std::max(second.before_y, second.size_y - 1 - second.before_y);
        done = {finished - std::min(finished, reach), finished};
        for (uint32_t i = first_temporary; i < program.buffers; ++i) allocate(i);
        trace_mark(finished ? "unchained midway" : "unchained");
    };
    // Encodes whatever the `loaded` leading input elements allow; false if nothing.
    const auto advance = [&](gpu::Batch& batch, uint64_t loaded) {
        bool any = false;
        ready[input_slot] = loaded;
        for (size_t i = 0; i < stages.size(); ++i) {
            const TileStage& stage = stages[i];
            const uint64_t unit = step_elements(stage);
            uint64_t end = reachable(stage, ready[stage.source]);
            if (stage.combine != SM_NDIMAGE_TILES_STORE)
                end = std::min({end, ready[stage.operand_a] / unit, ready[stage.operand_b] / unit});
            if (end <= done[i]) continue;
            encode_part(batch, stage, {done[i], end});
            done[i] = end;
            ready[stage.destination] = end * unit;
            any = true;
        }
        return any;
    };

    // Each batch takes the rows whose windows have been loaded through all stages.
    const TileStage& head = program.stages.front();
    const uint64_t head_rows = elements / step_elements(head);
    const uint64_t input_bytes = elements * array::dtype_size(input.dtype);
    const bool banded = head_rows >= 8 && input_bytes >= least_banded_bytes;
    const std::span<const double> schedule =
        input_bytes >= least_streamed_bytes ? std::span<const double>(streamed_shares) : std::span<const double>(early_share);
    const uint64_t rows = banded ? head_rows : 1;
    const uint32_t bands = banded ? loader_bands : 1;
    array::ConvertReport report;
    BufferPtr typed, owned;
    std::unique_ptr<gpu::Input> direct;
    const bool use_flag = tiles_can_wait_flag() && elements >= (uint64_t{1} << 18);
    uint32_t ticket = 0;
    bool signaled = false;
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    if (use_flag) {
        ticket = next_tiles_ticket();
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }
    std::vector<std::unique_ptr<gpu::Batch>> batches; // after the buffers they bind: destroyed first, waiting
    const auto encode_gate = [&](gpu::Batch& batch) {
        if (!use_flag) return;
        static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
        const SMGateParams gp{ticket, 0};
        const gpu::Binding gb = gpu::bind(flag_buf.get(), context);
        batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
        signaled = true;
    };
    const auto store = [&](gpu::Batch& batch) {
        if (cast) typed = gpu::encode_store(context, batch, bound[result_slot], program.out_dtype, elements, /*dense_safe=*/false);
    };
    size_t next = 0;
    std::atomic<bool> nonfinite_loaded{false};
    const auto loaded_rows = [&](const sm_buffer* source, uint64_t loaded) {
        const double share = static_cast<double>(loaded) / static_cast<double>(rows);
        if (loaded < rows && (next == schedule.size() || share < schedule[next])) return;
        bound[input_slot] = source;
        if (nonfinite_loaded.load(std::memory_order_relaxed)) beware();
        auto batch = std::make_unique<gpu::Batch>(context);
        if (use_flag) batch->keep_resources();
        if (!advance(*batch, loaded * (elements / rows))) return; // too few rows for a window yet
        while (next < schedule.size() && share >= schedule[next]) ++next;
        if (loaded == rows) {
            store(*batch);
            encode_gate(*batch);
        }
        batches.push_back(std::move(batch));
        batches.back()->commit();
    };
    const char* error = nullptr;
    bool nonfinite = false;
    const auto check = [&](const array::ConvertReport& values) -> std::string {
        nonfinite |= values.has_nonfinite;
        error = values.filter_input_range_error();
        return error ? error : refuse(values);
    };
    // An earlier result is read where it lies, and a small integer type that
    // the kernels do not take is expanded by the GPU: no bands, one batch.
    if (native && array::dtype_size(input.dtype) == width) owned = find_owned(context, input.data, input_bytes);
    if (!native && (array::is_small_int(input.dtype) || find_owned(context, input.data, input_bytes)))
        direct = std::make_unique<gpu::Input>(context, input, program.shape, /*raw_bool=*/true);

    if (owned || direct) {
        bound[input_slot] = owned ? owned.get() : direct->get();
        batches.push_back(std::make_unique<gpu::Batch>(context));
        gpu::Batch& batch = *batches.back();
        // Band by band, so that a converted band is filtered while it is still
        // in the GPU's caches.
        const uint64_t parts = direct && elements >= (uint64_t{1} << 22) ? 8 : 1;
        for (uint64_t part = 0, begin = 0; part < parts; ++part) {
            const uint64_t end = part + 1 == parts ? elements : elements * (part + 1) / parts / gpu::Input::range_step * gpu::Input::range_step;
            if (direct) direct->encode(batch, begin, end);
            advance(batch, end);
            begin = end;
        }
        store(batch);
        if (owned) {
            if (use_flag) {
                batch.keep_resources();
                encode_gate(batch);
            }
            batch.commit();
        } else {
            reason = direct->refusal(check, false);
            if (reason.empty()) {
                if (use_flag) {
                    batch.keep_resources();
                    encode_gate(batch);
                }
                batch.commit();
                if (signaled) {
                    batch.wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
                    __builtin_arm_dmb(0xF);
#endif
                } else {
                    batch.wait();
                }
                reason = direct->refusal(check, true);
            }
        }
        if (reason.empty() && nonfinite && !program.long_windows && (chained || !nans)) {
            // Only now is it known what the array holds: once more, minding NaNs.
            signaled = false;
            std::fill(done.begin(), done.end(), 0);
            std::fill(ready.begin(), ready.end(), 0);
            beware();
            batches.push_back(std::make_unique<gpu::Batch>(context));
            advance(*batches.back(), elements);
            store(*batches.back());
            batches.back()->commit();
        }
    } else if (native) {
        const bool narrowed = array::dtype_size(input.dtype) > width;
        array::load_integer_banded(context, input, program.shape, buffers[input_slot], program.element,
                                   narrowed ? &report : nullptr, rows, bands, loaded_rows);
    } else if (banded) {
        array::load_single_banded(context, input, program.shape, buffers[input_slot], &report, /*raw_bool=*/true, rows, bands,
                                  loaded_rows, &nonfinite_loaded);
    } else {
        buffers[input_slot] = array::load_single(context, input, program.shape, &report, /*raw_bool=*/true);
    }
    trace_mark("loaded");
    if (native) reason = error = report.inexact_int ? "integer input exceeds 32 bits" : "";
    else if (!direct) reason = check(report);
    if (!reason.empty()) {
        batches.clear(); // waits
        if (!allow_cpu_fallback)
            throw Error(SM_ENOTSUP, error ? reason : "values exceed single-precision range; forced GPU cannot fall back to CPU");
        return BufferPtr{};
    }
    if ((program.long_windows || nans_to_cpu) && nonfinite) {
        const ReadView loaded = read(direct ? direct->get() : buffers[input_slot].get(), context);
        if (contains_nan(reinterpret_cast<const float*>(loaded.data), elements)) {
            if (nans_to_cpu) reason = "NaNs in the array; re-routed to CPU";
            return BufferPtr{};
        }
    }
    if (batches.empty()) {
        if (!native && report.has_nonfinite) beware();
        bound[input_slot] = buffers[input_slot].get();
        batches.push_back(std::make_unique<gpu::Batch>(context));
        if (use_flag) batches.back()->keep_resources();
        advance(*batches.back(), elements);
        store(*batches.back());
        encode_gate(*batches.back());
        batches.back()->commit();
    }
    if (signaled && !batches.empty()) {
        batches.back()->wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
        __builtin_arm_dmb(0xF);
#endif
        for (size_t i = 0; i + 1 < batches.size(); ++i)
            batches[i]->wait_flag(flag_ptr, ticket);
    } else {
        for (auto& batch : batches) batch->wait();
    }
    trace_mark("waited");
    operation.complete();
    batches.clear();
    trace_mark("released");
    return cast ? std::move(typed) : std::move(buffers[result_slot]);
}

BufferPtr run_minmax_tiles_strict(sm_context* context, const TileProgram& program, const sm_array& input) {
    const bool is_f64 = program.in_dtype == SM_FLOAT64;
    if ((!is_f64 && program.in_dtype != SM_FLOAT32) || program.out_dtype != program.in_dtype) return {};
    if (storage_kind(context) != SM_BUFFER_METAL) return {};
    const uint64_t elements = program.shape.elements;
    if (!elements) return array::allocate(context, 0);

    bool cval_neg_zero = false, cval_tiny = false;
    const auto check_stage_cval = [&](const TileStage& stage) -> bool {
        if (!uses_cval(stage)) return true;
        if (std::isnan(stage.cval)) return false;
        if (is_f64) {
            if (stage.cval == 0.0 && std::signbit(stage.cval)) cval_neg_zero = true;
        } else {
            const float cf = static_cast<float>(stage.cval);
            if (static_cast<double>(cf) != stage.cval) return false;
            if (cf == 0.0f && std::signbit(cf)) cval_neg_zero = true;
            const uint32_t ca = std::bit_cast<uint32_t>(cf) & 0x7FFFFFFFu;
            if (ca - 1u < 0x0CFFFFFFu) cval_tiny = true;
        }
        return true;
    };
    for (const TileStage& s : program.stages) if (!check_stage_cval(s)) return {};
    if (program.chain && !check_stage_cval(*program.chain)) return {};

    GpuOperationScope operation(context, true);
    gpu::doorbell();
    const uint64_t width = is_f64 ? sizeof(double) : sizeof(float);
    const uint64_t input_bytes = elements * width;
    const bool chained = program.chain.has_value();
    std::vector<TileStage> stages = chained ? std::vector<TileStage>{*program.chain} : program.stages;
    uint32_t num_buffers = chained ? first_temporary : program.buffers;

    // For float64, decouple IEEE-754 combine arithmetic from the tile kernels into a dedicated
    // 100%-occupancy streaming kernel (and split BOTH into two zero-spill MAX/MIN stages) so the
    // tile kernels never inline software f64_add/f64_sub or double their 64-bit register footprint!
    struct PostCombineF64 {
        bool active = false;
        uint32_t op = 0; // 0: a - b, 1: ((a + b) - c) - c
        uint32_t a = 0, b = 0, c = 0, dst = result_slot;
    } post_f64;
    if (is_f64 && !stages.empty() && stages.back().combine != SM_NDIMAGE_TILES_STORE) {
        TileStage last = stages.back();
        const uint32_t comb = last.combine;
        if (last.op == SM_NDIMAGE_TILES_BOTH) {
            const uint32_t hi_slot = num_buffers++;
            TileStage hi_stage = last;
            hi_stage.op = SM_NDIMAGE_TILES_MAX;
            hi_stage.combine = SM_NDIMAGE_TILES_STORE;
            hi_stage.operand_a = hi_stage.operand_b = 0;
            hi_stage.destination = hi_slot;
            TileStage lo_stage = last;
            lo_stage.op = SM_NDIMAGE_TILES_MIN;
            lo_stage.combine = SM_NDIMAGE_TILES_STORE;
            lo_stage.operand_a = lo_stage.operand_b = 0;
            lo_stage.destination = last.destination;
            stages.back() = hi_stage;
            stages.push_back(lo_stage);
            post_f64.active = true;
            post_f64.op = (comb == SM_NDIMAGE_TILES_RANGE_LAPLACE) ? 1u : 0u;
            post_f64.a = hi_slot;
            post_f64.b = lo_stage.destination;
            post_f64.c = last.operand_a;
            post_f64.dst = last.destination;
        } else {
            stages.back().combine = SM_NDIMAGE_TILES_STORE;
            stages.back().operand_a = stages.back().operand_b = 0;
            post_f64.active = true;
            post_f64.dst = last.destination;
            if (comb == SM_NDIMAGE_TILES_V_MINUS_A) {
                post_f64.op = 0u; post_f64.a = last.destination; post_f64.b = last.operand_a; post_f64.c = last.destination;
            } else if (comb == SM_NDIMAGE_TILES_A_MINUS_V) {
                post_f64.op = 0u; post_f64.a = last.operand_a; post_f64.b = last.destination; post_f64.c = last.destination;
            } else { // SM_NDIMAGE_TILES_LAPLACE: ((operand_a + v) - operand_b) - operand_b
                post_f64.op = 1u; post_f64.a = last.operand_a; post_f64.b = last.destination; post_f64.c = last.operand_b;
            }
        }
    }

    std::vector<BufferPtr> buffers(num_buffers);
    std::vector<const sm_buffer*> bound(num_buffers, nullptr);
    std::vector<uint64_t> ready(num_buffers, 0);
    const auto allocate = [&](uint32_t slot) {
        if (slot == result_slot) buffers[slot] = array::allocate(context, input_bytes);
        else buffers[slot] = allocate_scratch(context, input_bytes, Fill::scratch);
        bound[slot] = buffers[slot].get();
    };
    allocate(result_slot);
    for (uint32_t i = first_temporary; i < num_buffers; ++i) allocate(i);
    std::vector<uint64_t> done(stages.size(), 0);
    uint64_t combined_done = 0;

    const auto encode = [&](gpu::Batch& batch, const TileStage& stage, const Extent& part, const Extent& rows,
                            bool careful, bool neg_zero, bool exact_fp) {
        const ShapeIndex shape = is_f64 ? shape_for_f64(stage) : shape_for(stage, /*nans=*/false);
        const TileShape& tile = tile_shapes[shape];
        MTL::ComputePipelineState* state = strict_pipeline(is_f64, shape, stage, careful, neg_zero, exact_fp);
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
        const uint64_t cb64 = std::bit_cast<uint64_t>(stage.cval);
        params.cval_f64_lo = static_cast<uint32_t>(cb64);
        params.cval_f64_hi = static_cast<uint32_t>(cb64 >> 32);
        params.before_x2 = static_cast<uint32_t>(stage.before_x2);
        params.before_y2 = static_cast<uint32_t>(stage.before_y2);
        params.out_columns = static_cast<uint32_t>(simd_lanes * tile.registers -
                                                   margin_of(stage.size_x, stage.stride_x) * (is_chain(stage) ? 2 : 1));
        params.stride_x = static_cast<uint32_t>(stage.stride_x);
        params.stride_reciprocal = static_cast<uint32_t>((uint64_t{1} << 32) / stage.stride_x + 1);
        params.pixels = static_cast<uint32_t>(stage.width / stage.stride_x);
        params.first_row = static_cast<uint32_t>(rows.first);
        params.end_row = static_cast<uint32_t>(rows.end);
        params.end_column = params.width;
        gpu::Grid grid;
        if (stage.slices > 1) {
            params.first_slice = static_cast<uint32_t>(part.first);
            grid.groups[2] = part.end - part.first;
        } else if (is_line(stage)) {
            params.first_column = static_cast<uint32_t>(part.first);
            params.end_column = static_cast<uint32_t>(part.end);
        }
        const auto runs = [](uint64_t count, uint64_t run) { return (count + run - 1) / run; };
        if (shape == vhrow_256x4) {
            params.out_columns = static_cast<uint32_t>(1024 - (stage.size_x - 1));
            params.groups_high = 1;
            grid.threads[0] = 256;
            grid.groups[0] = runs(params.end_column - params.first_column, params.out_columns);
            grid.groups[1] = params.end_row - params.first_row;
        } else {
            const uint64_t tiles_high = runs(params.end_row - params.first_row, tile.rows);
            params.groups_high = static_cast<uint32_t>(std::clamp<uint64_t>(
                std::min<uint64_t>(state->maxTotalThreadsPerThreadgroup() / simd_lanes, tiles_high), 1, 8));
            grid.threads[0] = simd_lanes * params.groups_high;
            grid.groups[0] = runs(params.end_column - params.first_column, params.out_columns);
            grid.groups[1] = runs(tiles_high, params.groups_high);
        }
        const gpu::Binding bindings[4] = {gpu::bind(bound[stage.source], context), gpu::bind(bound[stage.operand_a], context),
                                          gpu::bind(bound[stage.operand_b], context),
                                          gpu::bind(bound[stage.destination], context)};
        batch.dispatch(state, &params, sizeof params, bindings, 4, grid);
    };
    const auto encode_part = [&](gpu::Batch& batch, const TileStage& stage, const Extent& part, bool neg_zero, bool exact_fp) {
        const Extent rows = stage.slices > 1 || is_line(stage) ? Extent{0, stage.height} : part;
        if (!is_chain(stage)) return encode(batch, stage, part, rows, /*careful=*/false, neg_zero, exact_fp);
        const uint64_t tile = tile_shapes[shape_for(stage, false)].rows, above = stage.before_y + stage.before_y2;
        const uint64_t below = 2 * (stage.size_y - 1) - above;
        const uint64_t short_of = rows.first < above ? (above - rows.first + tile - 1) / tile * tile : 0;
        const uint64_t first = std::min(rows.first + short_of, rows.end);
        const uint64_t tiles = first + below < stage.height ? (stage.height - below - first) / tile : 0;
        const uint64_t end = std::min(first + tiles * tile, rows.end);
        if (rows.first < first) encode(batch, stage, part, {rows.first, first}, true, neg_zero, exact_fp);
        if (first < end) encode(batch, stage, part, {first, end}, false, neg_zero, exact_fp);
        if (end < rows.end) encode(batch, stage, part, {end, rows.end}, true, neg_zero, exact_fp);
    };
    const auto advance = [&](gpu::Batch& batch, uint64_t loaded, bool neg_zero, bool exact_fp) {
        bool any = false;
        ready[input_slot] = loaded;
        for (size_t i = 0; i < stages.size(); ++i) {
            const TileStage& stage = stages[i];
            const uint64_t unit = step_elements(stage);
            uint64_t end = reachable(stage, ready[stage.source]);
            if (stage.combine != SM_NDIMAGE_TILES_STORE)
                end = std::min({end, ready[stage.operand_a] / unit, ready[stage.operand_b] / unit});
            if (end <= done[i]) continue;
            encode_part(batch, stage, {done[i], end}, neg_zero, exact_fp);
            done[i] = end;
            ready[stage.destination] = end * unit;
            any = true;
        }
        return any;
    };
    const auto post_avail = [&]() -> uint64_t {
        if (!post_f64.active) return 0;
        uint64_t avail = std::min(ready[post_f64.a], ready[post_f64.b]);
        if (post_f64.op == 1u) avail = std::min(avail, ready[post_f64.c]);
        return avail;
    };

    const bool use_flag = tiles_can_wait_flag() && elements >= (uint64_t{1} << 18);
    BufferPtr flag_buf, owned;
    volatile uint32_t* flag_ptr = nullptr;
    if (use_flag) {
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        std::memset(const_cast<uint32_t*>(flag_ptr), 0, 128);
    }
    struct BandBatch {
        std::unique_ptr<gpu::Batch> batch;
        uint64_t avail = 0;
        uint32_t slot = 0;
        uint32_t ticket = 0;
        bool signaled = false;
    };
    std::vector<BandBatch> batches; // after buffers: destroyed first
    uint32_t next_slot = 0;
    const auto encode_gate_slot = [&](gpu::Batch& batch, BandBatch& rec) {
        if (!use_flag || next_slot >= 8u) return;
        static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
        const uint32_t slot = next_slot++;
        const uint32_t ticket = next_tiles_ticket();
        const SMGateParams gp{ticket, 0};
        gpu::Binding gb = gpu::bind(flag_buf.get(), context);
        gb.offset += static_cast<uint64_t>(slot) * 16u;
        batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
        rec.slot = slot;
        rec.ticket = ticket;
        rec.signaled = true;
    };

    owned = find_owned(context, input.data, input_bytes);
    if (owned) {
        const ReadView view = read(owned.get(), context);
        std::atomic<bool> found_nan{false}, found_neg0{cval_neg_zero}, found_tiny{cval_tiny};
        parallel::parallel_for(elements, uint64_t{1} << 16, [&](unsigned, uint64_t b, uint64_t e) {
            if (found_nan.load(std::memory_order_relaxed)) return;
            const StrictScan sc = scan_strict_only(view.data, program.in_dtype, b, e);
            if (sc.has_nan) found_nan.store(true, std::memory_order_relaxed);
            if (sc.has_neg_zero) found_neg0.store(true, std::memory_order_relaxed);
            if (sc.has_tiny) found_tiny.store(true, std::memory_order_relaxed);
        });
        if (found_nan.load(std::memory_order_relaxed)) return {};
        bound[input_slot] = owned.get();
        BandBatch rec;
        rec.batch = std::make_unique<gpu::Batch>(context);
        if (use_flag) rec.batch->keep_resources();
        advance(*rec.batch, elements, found_neg0.load(std::memory_order_relaxed),
                found_tiny.load(std::memory_order_relaxed));
        rec.avail = post_avail();
        encode_gate_slot(*rec.batch, rec);
        rec.batch->commit();
        batches.push_back(std::move(rec));
    } else {
        buffers[input_slot] = allocate_scratch(context, input_bytes, Fill::scratch);
        bound[input_slot] = buffers[input_slot].get();
        void* const dst_ptr = mutable_data(buffers[input_slot].get());

        const TileStage& head = stages.front();
        const uint64_t unit = step_elements(head);
        const uint64_t total_steps = elements / unit;
        const double shares_4[] = {0.10, 0.45, 0.80, 1.00};
        const double shares_2[] = {0.15, 1.00};
        const double* schedule = input_bytes >= (uint64_t{48} << 20) ? shares_4 : shares_2;
        const size_t n_bands = total_steps >= 64 ? (input_bytes >= (uint64_t{48} << 20) ? 4u : 2u) : 1u;

        struct Chunk { size_t band; uint64_t begin, end; };
        const uint64_t chunk_elems = std::max<uint64_t>(4096, (uint64_t{192} << 10) / width);
        std::vector<Chunk> chunks;
        std::array<uint64_t, 4> band_elems{};
        std::array<std::atomic<uint64_t>, 4> left{};
        for (size_t b = 0; b < n_bands; ++b) {
            const uint64_t s0 = b == 0 ? 0 : static_cast<uint64_t>(total_steps * schedule[b - 1]);
            const uint64_t s1 = (b + 1 == n_bands) ? total_steps : static_cast<uint64_t>(total_steps * schedule[b]);
            const uint64_t e0 = s0 * unit, e1 = s1 * unit;
            band_elems[b] = e1;
            uint64_t cnt = 0;
            for (uint64_t p = e0; p < e1; p += chunk_elems) {
                chunks.push_back({b, p, std::min(e1, p + chunk_elems)});
                ++cnt;
            }
            left[b].store(cnt, std::memory_order_relaxed);
        }

        std::atomic<uint64_t> next_chunk{0};
        std::atomic<bool> stop{false}, seen_neg0{cval_neg_zero}, seen_tiny{cval_tiny};
        std::mutex band_mutex;
        size_t announced = 0;
        const unsigned lanes = parallel::choose_lanes(input_bytes, uint64_t{512} << 10);
        parallel::run_sharing_lanes(lanes, [&](unsigned) {
            for (;;) {
                if (stop.load(std::memory_order_relaxed)) break;
                const uint64_t idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (idx >= chunks.size()) break;
                const Chunk& c = chunks[idx];
                const StrictScan sc = stream_strict_chunk(input, dst_ptr, c.begin, c.end);
                if (sc.has_neg_zero) seen_neg0.store(true, std::memory_order_relaxed);
                if (sc.has_tiny) seen_tiny.store(true, std::memory_order_relaxed);
                if (sc.has_nan) stop.store(true, std::memory_order_relaxed);
                if (left[c.band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
                std::lock_guard lock(band_mutex);
                size_t complete = announced;
                while (complete < n_bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
                if (complete == announced || stop.load(std::memory_order_acquire)) continue;
                announced = complete;
                const uint64_t loaded = band_elems[complete - 1];
                const bool nz = seen_neg0.load(std::memory_order_acquire);
                const bool tn = seen_tiny.load(std::memory_order_acquire);
                BandBatch rec;
                rec.batch = std::make_unique<gpu::Batch>(context);
                if (use_flag) rec.batch->keep_resources();
                if (!advance(*rec.batch, loaded, nz, tn)) continue;
                rec.avail = post_avail();
                if (post_f64.active || loaded == elements) encode_gate_slot(*rec.batch, rec);
                rec.batch->commit();
                batches.push_back(std::move(rec));
            }
        });
        if (stop.load(std::memory_order_relaxed)) {
            batches.clear();
            return {};
        }
        if (batches.empty()) {
            BandBatch rec;
            rec.batch = std::make_unique<gpu::Batch>(context);
            if (use_flag) rec.batch->keep_resources();
            advance(*rec.batch, elements, seen_neg0.load(std::memory_order_relaxed),
                    seen_tiny.load(std::memory_order_relaxed));
            rec.avail = post_avail();
            encode_gate_slot(*rec.batch, rec);
            rec.batch->commit();
            batches.push_back(std::move(rec));
        }
    }

    const auto slot_ptr_f64 = [&](uint32_t slot) -> const double* {
        if (slot == input_slot) return static_cast<const double*>(input.data);
        return reinterpret_cast<const double*>(mutable_data(buffers[slot].get()));
    };
    if (post_f64.active) {
        const double* pa = slot_ptr_f64(post_f64.a);
        const double* pb = slot_ptr_f64(post_f64.b);
        const double* pc = post_f64.op == 1u ? slot_ptr_f64(post_f64.c) : nullptr;
        double* pd = reinterpret_cast<double*>(mutable_data(buffers[post_f64.dst].get()));
        for (size_t i = 0; i < batches.size();) {
            auto& rec = batches[i];
            if (rec.signaled) {
                rec.batch->wait_flag(flag_ptr + rec.slot * 4u, rec.ticket);
#if defined(__aarch64__)
                __builtin_arm_dmb(0xF);
#endif
            } else {
                rec.batch->wait();
            }
            uint64_t upto = rec.avail;
            ++i;
            while (i < batches.size() && batches[i].signaled &&
                   *(flag_ptr + batches[i].slot * 4u) == batches[i].ticket) {
                batches[i].batch->wait_flag(flag_ptr + batches[i].slot * 4u, batches[i].ticket);
#if defined(__aarch64__)
                __builtin_arm_dmb(0xF);
#endif
                upto = std::max(upto, batches[i].avail);
                ++i;
            }
            if (upto > combined_done) {
                run_cpu_combine_f64(post_f64.op, pa, pb, pc, pd, combined_done, upto);
                combined_done = upto;
            }
        }
    } else if (!batches.empty() && batches.back().signaled) {
        const auto& last = batches.back();
        last.batch->wait_flag(flag_ptr + last.slot * 4u, last.ticket);
#if defined(__aarch64__)
        __builtin_arm_dmb(0xF);
#endif
        for (size_t i = 0; i + 1 < batches.size(); ++i)
            batches[i].batch->wait_flag(flag_ptr + last.slot * 4u, last.ticket);
    } else {
        for (auto& rec : batches) rec.batch->wait();
    }
    operation.complete();
    batches.clear();
    return std::move(buffers[result_slot]);
}
} // namespace sm::detail::ndimage
