// Planning and encoding of the tiled dense correlation kernels.
#include "dense_tile.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sm::detail::dense_correlate {
namespace {
constexpr uint32_t max_threads = 256;

// Compiling a kernel for one window size takes 60-100 ms the first time a
// machine sees it (the system caches the result), and saves 0.1-1 ms per 4096 x
// 4096 image. So a size gets its own kernel once it has been used this often.
constexpr uint32_t uses_before_own_kernel = 4;

bool wants_own_kernel(uint64_t rows, uint64_t columns) {
    static std::atomic<uint32_t> uses[SM_BLOCK_MAX][SM_BLOCK_MAX];
    if (rows > SM_BLOCK_MAX || columns > SM_BLOCK_MAX) return false;
    std::atomic<uint32_t>& count = uses[rows - 1][columns - 1];
    if (count.load(std::memory_order_relaxed) >= uses_before_own_kernel) return true;
    return count.fetch_add(1, std::memory_order_relaxed) + 1 >= uses_before_own_kernel;
}

MTL::ComputePipelineState* tile_pipeline(bool large, bool sparse, uint32_t source, uint32_t target) {
    const gpu::Specialization specialization{
        std::string(sparse ? "list" : "full") + std::to_string(source) + "," + std::to_string(target),
        {gpu::Constant::of(0, source), gpu::Constant::of(1, target), gpu::Constant::of(2, sparse)}};
    return gpu::resolve_pipeline(large ? "sm_dense_tile_large" : "sm_dense_tile_small", &specialization);
}
MTL::ComputePipelineState* block_pipeline(uint32_t rows, uint32_t columns, uint32_t source, uint32_t target) {
    const gpu::Specialization specialization{
        std::to_string(rows) + "x" + std::to_string(columns) + "," + std::to_string(source) + "," +
            std::to_string(target),
        {gpu::Constant::of(0, source), gpu::Constant::of(1, target), gpu::Constant::of(3, rows),
         gpu::Constant::of(4, columns)}};
    return gpu::resolve_pipeline("sm_dense_block", &specialization);
}

struct Tile {
    uint32_t rows = 0, vectors = 0; // outputs per threadgroup: rows x (4 * vectors)
    uint32_t pitch = 0;             // float4s per tile row
    uint32_t window_rows = 0;       // window rows per chunk
    bool large = false;
};

// The tile that loads the fewest input vectors per output vector, for a window
// of `rows` x `columns` taps and an output of height x width.
Tile choose_tile(uint64_t rows, uint64_t columns, uint64_t height, uint64_t width) {
    Tile best;
    double best_cost = std::numeric_limits<double>::infinity();
    for (const bool large : {false, true}) {
        const uint64_t memory = large ? SM_TILE_LARGE : SM_TILE_SMALL;
        for (uint32_t tile_rows = 1; tile_rows <= 32; tile_rows *= 2) {
            if (tile_rows > 1 && tile_rows / 2 >= height) break;
            for (uint32_t vectors = 1; vectors * tile_rows <= max_threads; vectors *= 2) {
                if (vectors > 1 && uint64_t{4} * (vectors / 2) >= width) break;
                const uint64_t pitch = vectors + (columns + 2) / 4;
                if (pitch * tile_rows > memory) break;
                const uint64_t window_rows = std::min(rows, memory / pitch - tile_rows + 1);
                const uint64_t chunks = (rows + window_rows - 1) / window_rows;
                const double loads = static_cast<double>(pitch * (rows + chunks * (tile_rows - 1)));
                const uint32_t threads = vectors * tile_rows;
                // Half-empty threadgroups cost dispatches; big ones, tile memory.
                const double cost = loads / threads + 32.0 / threads + (large ? 0.1 : 0.0);
                if (cost < best_cost) {
                    best_cost = cost;
                    best = {tile_rows, vectors, static_cast<uint32_t>(pitch), static_cast<uint32_t>(window_rows),
                            large};
                }
            }
        }
    }
    return best;
}
} // namespace

uint32_t tile_target_type(uint32_t dtype) noexcept {
    switch (dtype) {
    case SM_FLOAT32: return SM_TILE_F32;
    case SM_FLOAT64: return SM_TILE_F64;
    case SM_BOOL:
    case SM_UINT8: return SM_TILE_U8;
    case SM_INT8: return SM_TILE_I8;
    case SM_UINT16: return SM_TILE_U16;
    case SM_INT16: return SM_TILE_I16;
    case SM_UINT32: return SM_TILE_U32;
    case SM_INT32: return SM_TILE_I32;
    default: return SM_TILE_TYPES;
    }
}

uint32_t tile_source_type(uint32_t dtype) noexcept {
    switch (dtype) {
    case SM_FLOAT32:
    case SM_BOOL:
    case SM_UINT8:
    case SM_INT8:
    case SM_UINT16:
    case SM_INT16: return tile_target_type(dtype);
    default: return SM_TILE_TYPES;
    }
}

uint32_t join_axes(StencilSpec& spec, TapTable& table) {
    constexpr uint64_t most_channels = 16;
    const uint32_t ndim = spec.in_shape.ndim;
    if (ndim < 3) return 1;
    bool still[SM_MAX_NDIM];
    for (uint32_t d = 0; d < ndim; ++d) still[d] = spec.in_shape.dims[d] == spec.out_shape.dims[d];
    for (const Tap& tap : table.taps)
        for (uint32_t d = 0; d < ndim; ++d) still[d] &= tap.coord[d] == 0;

    uint32_t place[SM_MAX_NDIM], axes = 0; // the new axis of each
    for (uint32_t d = 0; d < ndim; ++d) place[d] = d && still[d] && still[d - 1] ? axes - 1 : axes++;
    uint32_t channels = 1;
    if (axes > 1 && still[ndim - 1]) {
        uint64_t last = 1;
        for (uint32_t d = 0; d < ndim; ++d) last *= place[d] == axes - 1 ? spec.in_shape.dims[d] : 1;
        if (last <= most_channels) {
            channels = static_cast<uint32_t>(last), --axes;
            for (uint32_t d = 0; d < ndim; ++d) place[d] = std::min(place[d], axes - 1);
        }
    }
    if (axes == ndim) return 1;

    const StencilSpec old = spec;
    for (uint32_t d = 0; d < SM_MAX_NDIM; ++d) spec.in_shape.dims[d] = spec.out_shape.dims[d] = 1;
    spec.in_shape.ndim = spec.out_shape.ndim = axes;
    for (uint32_t d = 0; d < ndim; ++d) {
        spec.in_shape.dims[place[d]] *= old.in_shape.dims[d];
        spec.out_shape.dims[place[d]] *= old.out_shape.dims[d];
        if (!still[d]) spec.mode[place[d]] = old.mode[d];
    }
    for (Tap& tap : table.taps) {
        const Tap from = tap;
        std::fill(std::begin(tap.coord), std::end(tap.coord), 0);
        for (uint32_t d = 0; d < ndim; ++d) tap.coord[place[d]] += from.coord[d] * (place[d] == axes - 1 ? channels : 1);
    }
    return channels;
}

TilePlan::TilePlan(sm_context* context, const StencilSpec& spec, const TapTable& table, uint32_t channels, uint32_t source,
                   uint32_t target)
    : context_(context) {
    const uint32_t ndim = spec.in_shape.ndim;
    if (ndim < 1 || ndim > 3 || table.taps.empty() || table.is_complex_weights || !spec.out_shape.elements ||
        array::is_complex(spec.in_dtype) || array::is_complex(spec.out_dtype) || source >= SM_TILE_TYPES ||
        target >= SM_TILE_TYPES)
        return;
    // Leading axes of length one make every array 3-D: planes, rows, columns.
    const uint32_t pad = 3 - ndim;
    int64_t low[3] = {}, high[3] = {};
    for (uint32_t axis = 0; axis < 3; ++axis) {
        const bool real = axis >= pad;
        params_.out_shape[axis] = real ? static_cast<sm_u32>(spec.out_shape.dims[axis - pad]) : 1;
        params_.in_shape[axis] = real ? static_cast<sm_u32>(spec.in_shape.dims[axis - pad]) : 1;
        params_.mode[axis] = real ? spec.mode[axis - pad] : uint32_t{Nearest};
        if (real) low[axis] = high[axis] = table.taps.front().coord[axis - pad];
    }
    const auto position = [&](const Tap& tap, uint32_t axis) { return axis >= pad ? tap.coord[axis - pad] : 0; };
    for (const Tap& tap : table.taps)
        for (uint32_t axis = pad; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], position(tap, axis));
            high[axis] = std::max(high[axis], position(tap, axis));
        }
    uint64_t extent[3];
    for (uint32_t axis = 0; axis < 3; ++axis) extent[axis] = static_cast<uint64_t>(high[axis] - low[axis]) + 1;
    // The taps are the window in row-major order, less any the caller pruned.
    const bool sparse = table.taps.size() != extent[0] * extent[1] * extent[2];
    // Both kernels give the same bits, so it does not matter which call switches.
    if (!sparse && extent[0] == 1 && params_.out_shape[1] >= 4 && wants_own_kernel(extent[1], extent[2])) {
        state_ = block_pipeline(static_cast<uint32_t>(extent[1]), static_cast<uint32_t>(extent[2]), source, target);
        block_ = state_->maxTotalThreadsPerThreadgroup() >= SM_BLOCK_GROUP_X * SM_BLOCK_GROUP_Y;
    }
    Tile tile;
    if (block_) {
        tile.window_rows = SM_BLOCK_MAX; // the whole window is one chunk
    } else {
        tile = choose_tile(extent[1], extent[2], params_.out_shape[1], params_.out_shape[2]);
        state_ = tile.rows ? tile_pipeline(tile.large, sparse, source, target) : nullptr;
        if (state_ && state_->maxTotalThreadsPerThreadgroup() < tile.rows * tile.vectors) state_ = nullptr;
        if (!state_) return; // a window too wide for the tile memory
    }

    std::vector<SMDenseTileChunk> chunks;
    for (size_t i = 0; i < table.taps.size(); ++i) {
        const int64_t plane = position(table.taps[i], 0), row = position(table.taps[i], 1);
        if (chunks.empty() || chunks.back().plane != plane || row - chunks.back().row >= tile.window_rows) {
            SMDenseTileChunk chunk{};
            chunk.plane = static_cast<sm_i32>(plane);
            chunk.row = static_cast<sm_i32>(row);
            chunk.begin = static_cast<sm_u32>(i);
            chunks.push_back(chunk);
        }
        chunks.back().rows = static_cast<sm_u32>(row - chunks.back().row + 1);
    }
    params_.chunks = static_cast<sm_u32>(chunks.size());
    SMDenseTileChunk sentinel{};
    sentinel.begin = static_cast<sm_u32>(table.taps.size());
    chunks.push_back(sentinel);
    chunks_ = array::allocate(context, chunks.size() * sizeof(SMDenseTileChunk));
    std::copy(chunks.begin(), chunks.end(), reinterpret_cast<SMDenseTileChunk*>(mutable_data(chunks_.get())));

    taps_ = array::allocate(context, table.taps.size() * (sparse ? sizeof(SMDenseTileTap) : sizeof(float)));
    if (sparse) {
        auto* list = reinterpret_cast<SMDenseTileTap*>(mutable_data(taps_.get()));
        for (size_t c = 0; c + 1 < chunks.size(); ++c)
            for (uint32_t i = chunks[c].begin; i < chunks[c + 1].begin; ++i) {
                const Tap& tap = table.taps[i];
                const int64_t row = position(tap, 1) - chunks[c].row, column = position(tap, 2) - low[2];
                list[i] = {static_cast<sm_u32>(row * 4 * tile.pitch + column), tap.weight_re_f32};
            }
    } else {
        auto* weights = reinterpret_cast<float*>(mutable_data(taps_.get()));
        for (size_t i = 0; i < table.taps.size(); ++i) weights[i] = table.taps[i].weight_re_f32;
    }

    params_.column = static_cast<sm_i32>(low[2]);
    params_.columns = static_cast<sm_u32>(extent[2]);
    params_.tile_rows = tile.rows;
    params_.tile_vectors = tile.vectors;
    params_.pitch = tile.pitch;
    params_.channels = channels;
    params_.cval = static_cast<float>(spec.cval_real);
    planar_ = ndim == 2;
    const uint32_t leading = ndim == 1 ? 0 : pad;
    low_ = low[leading];
    high_ = high[leading];
    rows_ = params_.out_shape[leading];
    row_step_ = !planar_ ? 1 : block_ ? 4 * SM_BLOCK_GROUP_Y : tile.rows;
}

void TilePlan::encode(gpu::Batch& batch, const sm_buffer* input, const sm_buffer* output, uint64_t begin,
                      uint64_t end) const {
    if (begin >= end) return;
    SMDenseTileParams params = params_;
    gpu::Grid grid;
    grid.threads[0] = block_ ? SM_BLOCK_GROUP_X : params.tile_vectors;
    grid.threads[1] = block_ ? SM_BLOCK_GROUP_Y : params.tile_rows;
    const uint64_t columns = uint64_t{4} * grid.threads[0]; // outputs per threadgroup
    const uint64_t rows = uint64_t{block_ ? 4u : 1u} * grid.threads[1];
    grid.groups[0] = (params.out_shape[2] + columns - 1) / columns;
    if (planar_) {
        params.first_row = static_cast<sm_u32>(begin);
        grid.groups[1] = (end - begin + rows - 1) / rows;
    } else {
        params.first_plane = static_cast<sm_u32>(begin);
        grid.groups[1] = (params.out_shape[1] + rows - 1) / rows;
        grid.groups[2] = end - begin;
    }
    const gpu::Binding bindings[] = {gpu::bind(input, context_), gpu::bind(output, context_),
                                     gpu::bind(chunks_.get(), context_), gpu::bind(taps_.get(), context_)};
    batch.dispatch(state_, &params, sizeof(params), bindings, std::size(bindings), grid);
}
} // namespace sm::detail::dense_correlate
