#pragma once
// A device-visible copy of an array together with the samples a window filter
// reads beyond its edges, so that a kernel needs no boundary code at all.
#include "core/array.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace sm::detail::ndimage {

// Up to three axes, slowest first (missing ones have length and extent 1).
// Entry i of an extended axis is position i + start of the array: windows of
// `extent` samples that begin `start` samples from their output lie in one
// piece at the output's own index. A copy may serve a box of outputs only,
// [first, first + count) along each axis: then i counts from the box.
struct ExtendedLayout {
    std::array<int64_t, 3> dims{1, 1, 1};
    std::array<int64_t, 3> start{0, 0, 0};
    std::array<int64_t, 3> extent{1, 1, 1};
    std::array<int64_t, 3> first{0, 0, 0};
    std::array<int64_t, 3> count{0, 0, 0}; // 0: every output
    uint32_t mode = 0;
    int64_t outputs(int axis) const noexcept { return count[axis] ? count[axis] : dims[axis]; }
    int64_t position(int axis) const noexcept { return first[axis] + start[axis]; } // of entry 0
    int64_t length(int axis) const noexcept { return outputs(axis) + extent[axis] - 1; }
    int64_t elements() const noexcept { return length(0) * length(1) * length(2); }
};

// Copies `input` to `target`, layout.elements() entries of float32, or of the
// input's own dtype if `native`; `cval` is the sample of SM_NDIMAGE_CONSTANT in
// the same type. The copy is made in `bands` runs of slices along the slowest
// axis longer than one, and ready(n, negative_zero) is called whenever the first
// n slices are complete, for growing n up to all: one call at a time, from any
// lane, while the others go on copying. `negative_zero` tells whether -0 occurs
// among them (or elsewhere).
//
// False when some value needs a closer look than this loader takes: a NaN, an
// infinity among float64 values, one outside the range float32 holds exactly
// (integers) or at all, or none of normal float32 magnitude. With `specials`, NaNs
// and infinities are taken as they are, and only the finite values looked at. The
// copy then ends early, possibly after some calls of `ready`. The caller owns
// `target` because what those calls started may read it even when one of them throws.
bool load_extended(const sm_array& input, const ExtendedLayout&, bool native, bool specials, const void* cval,
                   sm_buffer* target, uint32_t bands, const std::function<void(int64_t, bool)>& ready);
// The copies for several boxes of outputs, one after another in one buffer.
BufferPtr load_boxes(sm_context*, const sm_array& input, const std::vector<ExtendedLayout>& boxes, bool native,
                     const void* cval);

} // namespace sm::detail::ndimage
