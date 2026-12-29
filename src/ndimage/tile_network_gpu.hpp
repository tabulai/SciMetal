#pragma once
// The GPU route of rank filters and flat dense min/max through selection
// networks (tile_network.hpp) compiled for the call's footprint and rank.
#include "morphology.hpp"

#include <chrono>

namespace sm::detail::ndimage {

struct NetworkFilter {
    const array::Shape& shape;
    const MorphTapTable& taps;
    uint32_t in_dtype, out_dtype;
    uint32_t rank; // 0 for a minimum, taps - 1 for a maximum
    uint32_t mode;
    float cval; // the boundary constant as an input value
    bool loose = false; // a zero may be of either sign where a window holds both
    bool specials = false; // infinities and NaNs are welcome, and NaNs rank above every number
    bool exact_strict = false; // bit-exact strict GPU (Float64 ulong keys / Float32 int keys; NaNs fall back)
    double cval_f64 = 0.0; // exact float64 boundary constant for exact_strict Float64
};

// Runs the filter if its network is compiled; null otherwise, and for inputs
// that need the general kernels: values that are not finite (but for `specials`)
// or leave the range of float32, or zeros of both signs where a zero is the result, whose sign
// depends on the order of comparisons, unless the call is loose. The first call with a new footprint,
// rank and type starts the compilation on another thread; the general kernels
// serve the calls until it is done, unless one would take them so long that
// waiting pays.
BufferPtr run_gpu_network(sm_context*, const NetworkFilter&, const sm_array& input, bool* refused = nullptr);
// Whether run_gpu_network() has a kernel for the filter; waits up to `patience`
// for the compilation, which it starts if need be.
bool gpu_network_ready(const NetworkFilter&, std::chrono::microseconds patience);
// How many calls networks have served in this process, for tests.
uint64_t network_calls_served() noexcept;

} // namespace sm::detail::ndimage
