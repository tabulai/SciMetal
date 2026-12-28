#pragma once
// Chooses the engine and compute precision for one call.
//
// Engines: the CPU engine computes in the input's own precision (so float64
// stays exact there whatever the policy); the GPU engine computes in single
// precision. The policy therefore decides only whether a double-precision
// input may go to the GPU. Under SM_EXECUTION_AUTO a family may let the
// performance cores take over some or all of a GPU decision, in the GPU's
// arithmetic (the linear filters of ndimage do): the call then reports the
// CPU with a single-precision compute dtype.
#include "sm_array.h"

#include <cstdint>

namespace sm::detail::router {
// Per-family crossover for SM_EXECUTION_AUTO: the smallest work size (in the
// family's own unit, e.g. elements x taps for a stencil) worth a GPU round
// trip. Calibrated on applegpu_g13d (M1 Ultra); see probes/README.md.
struct Family {
    const char* name;
    uint64_t gpu_min_work;
};

struct Decision {
    uint32_t engine;         // SM_EXECUTION_CPU or SM_EXECUTION_GPU
    uint32_t compute_dtype;  // sm_dtype the arithmetic runs in
    bool stands_in = false;  // the CPU answers for the GPU, which gets the same call later (ndimage/morphology.cpp)
    bool compiling = false;  // the GPU's best kernel for the call is still being compiled
};

// What a call is expected to take on either engine, in nanoseconds, for the
// families whose crossover is not a matter of one work figure.
struct Times {
    double cpu = 0;
    double gpu = 0;
};
// Close calls stay on the CPU, which computes in the input's own precision.
constexpr double gpu_advantage = 1.1;
// SCIMETAL_SUMS=exact or =single, looked up at every call: the weighted sums of ndimage then take
// that route under SM_EXECUTION_AUTO, whatever the times say. For tests and measurements.
enum class Sums { by_time, exact, single };
Sums sums_setting() noexcept;

// Throws SM_ENOTSUP when a forced GPU route cannot run (see sm_route_options).
Decision decide(sm_context*, const Family&, const sm_route_options&, uint32_t input_dtype, uint64_t work);
Decision decide(sm_context*, const Times&, const sm_route_options&, uint32_t input_dtype);
} // namespace sm::detail::router
