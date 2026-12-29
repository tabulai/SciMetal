#pragma once
// The linear filters on the block FIR kernels (fir_kernels.h).
#include "filters.hpp"

#include <functional>

namespace sm::detail::ndimage {
// Why single precision cannot carry a call, given its input's values, or "".
using RangeCheck = std::function<std::string(const array::ConvertReport&)>;

// Runs the plan and returns the result, in plan.out_dtype; or returns null.
// Then `refusal` holds the check's reason, or is empty when these kernels do
// not cover the plan (a min/max pass, a window longer than its line, chains
// that share nothing), which is found out before any work starts.
BufferPtr run_gpu_fir(sm_context*, const Plan&, const sm_array& input, const RangeCheck&, std::string& refusal,
                      bool dense_safe, uint32_t* engine);
BufferPtr run_gpu_fir(sm_context*, const CompositePlan&, const sm_array& input, const RangeCheck&,
                      std::string& refusal, uint32_t* engine);
} // namespace sm::detail::ndimage
