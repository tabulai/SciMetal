#pragma once
// Tiled GPU kernels for real dense correlation (dense_tile.metal): plans the
// threadgroup tile and the tap tables of one call and encodes any band of its
// output rows, so a call can start on the leading rows while the rest of its
// input is still being converted.
#include "dense_correlate.hpp"
#include "dense_tile_kernels.h"
#include "runtime/metal_compute.hpp"

namespace sm::detail::dense_correlate {
// Describes a call on fewer axes, if its window is one sample wide along some: neighbours of that
// kind become one axis, and a short last one, as the colours of an image are, joins the columns.
// Returns how many columns a pixel has then; the taps along them lie that far apart.
uint32_t join_axes(StencilSpec&, TapTable&);

class TilePlan {
public:
    // `source` and `target` are the SM_TILE_* element types of the buffers that
    // encode() will get, `channels` what join_axes() returned. valid() is false
    // where the tiled kernels do not apply (complex values, more than three
    // axes, no taps); the per-pixel kernels do.
    TilePlan(sm_context*, const StencilSpec&, const TapTable&, uint32_t channels, uint32_t source, uint32_t target);
    bool valid() const noexcept { return state_ != nullptr; }

    // Along axis 0, output row r reads the input rows r + first_row_read() to
    // r + last_row_read() (positions outside the array are extended).
    int64_t first_row_read() const noexcept { return low_; }
    int64_t last_row_read() const noexcept { return high_; }
    // Bands start at multiples of this many output rows.
    uint64_t row_step() const noexcept { return row_step_; }
    uint64_t rows() const noexcept { return rows_; }

    // Computes output rows [begin, end) of axis 0; `begin` is a multiple of
    // row_step(), and so is `end` unless it is rows(). The plan must outlive
    // the batch's wait().
    void encode(gpu::Batch&, const sm_buffer* input, const sm_buffer* output, uint64_t begin, uint64_t end) const;

private:
    sm_context* context_;
    MTL::ComputePipelineState* state_ = nullptr;
    SMDenseTileParams params_{};
    BufferPtr chunks_, taps_;
    int64_t low_ = 0, high_ = 0;
    uint64_t rows_ = 0, row_step_ = 1;
    bool planar_ = false; // axis 0 is the kernel's row axis (2-D arrays), not its plane axis
    bool block_ = false;  // sm_dense_block rather than sm_dense_tile
};

// The SM_TILE_* type of a dtype the kernels store, or SM_TILE_TYPES.
uint32_t tile_target_type(uint32_t dtype) noexcept;
// The SM_TILE_* type of a dtype the kernels read as it is in memory, or
// SM_TILE_TYPES for the ones the host converts to float32 first.
uint32_t tile_source_type(uint32_t dtype) noexcept;
} // namespace sm::detail::dense_correlate
