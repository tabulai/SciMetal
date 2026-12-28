#pragma once
// GPU engine of the rectangular minimum / maximum filters and grey morphology,
// on the tiled kernels of minmax_tiles.metal. filters_gpu.cpp hands it every
// plan it takes and keeps the general kernels for the rest.
#include "filters.hpp"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace sm::detail::ndimage {
// One dispatch: windows of size_y rows by size_x columns, stride_x elements
// apart, over a slices x height x width view of the array.
struct TileStage {
    uint32_t op = 0;      // SM_NDIMAGE_TILES_MIN, _MAX or _BOTH
    uint32_t combine = 0; // what is stored, SM_NDIMAGE_TILES_STORE ...
    uint64_t slices = 1, height = 1, width = 1;
    uint64_t size_x = 1, size_y = 1, before_x = 0, before_y = 0, stride_x = 1;
    uint32_t mode_x = SM_NDIMAGE_NEAREST, mode_y = SM_NDIMAGE_NEAREST;
    double cval = 0.0;
    // Only for op SM_NDIMAGE_TILES_OPEN and _CLOSE: before_x and before_y of the
    // second filter, whose windows have the same sizes.
    uint64_t before_x2 = 0, before_y2 = 0;
    // Buffers: 0 the input, 1 the result, 2 ... temporaries, each written by one stage.
    uint32_t source = 0, operand_a = 0, operand_b = 0, destination = 1;
};
struct TileProgram {
    array::Shape shape;
    uint32_t in_dtype = 0, out_dtype = 0;
    // The dtype the buffers hold: for integers their own, or 32 bits where they
    // have 64 and the values allow it; SM_FLOAT32 for everything else.
    uint32_t element = SM_FLOAT32;
    uint32_t buffers = 2;
    // Some window is so long that the general kernels run it as van Herk passes.
    // Those treat a NaN by its place in their blocks, so inputs with NaNs are
    // left to them.
    bool long_windows = false;
    std::vector<TileStage> stages;
    // An opening or closing with small windows: one stage that does the work of
    // the two in `stages` as long as no NaN turns up in the input.
    std::optional<TileStage> chain;
};

// The stages of a plan made of minimum and maximum passes only, or nothing when
// the general kernels should run it: a very long window, one longer than its
// line, or a large array too narrow along the rows to fill the tiles.
std::optional<TileProgram> plan_minmax_tiles(const Plan&);
std::optional<TileProgram> plan_minmax_tiles(const CompositePlan&);

// The router's work figure (filters.cpp, routing_work) for a plan the tiles
// take, 0 for any other. Their cost hardly depends on the windows or on the
// number of passes, so they pay off much earlier than the general kernels.
uint64_t minmax_tiles_work(const Plan&);
uint64_t minmax_tiles_work(const CompositePlan&);
// Whether integers of this plan stay integers on the GPU (unsigned 32 and
// 64-bit differences must wrap around, which float32 does not).
bool minmax_tiles_keep_integers(const CompositePlan&) noexcept;

// Runs a program; the result has the program's out_dtype. `refuse` looks at what
// loading the input reported and returns why single precision cannot carry the
// call, or nothing: then, as in run_gpu, the call throws SM_ENOTSUP or, with
// allow_cpu_fallback, returns null and the reason. Null without a reason leaves
// the call to the general kernels.
BufferPtr run_minmax_tiles(sm_context*, const TileProgram&, const sm_array& input,
                           const std::function<std::string(const array::ConvertReport&)>& refuse,
                           bool allow_cpu_fallback, std::string& reason);
} // namespace sm::detail::ndimage
