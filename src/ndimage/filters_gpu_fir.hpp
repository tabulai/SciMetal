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

// Strict bit-exact heterogeneous GPU+CPU linear engines (Engine A verified double-float +
// zero-sync exact FP64 fixup for float32/u8/i8/u16/i16; Engine B branchless exact IEEE-754
// binary64 for float64). Returns null when the plan is outside coverage or not worthwhile,
// letting the caller fall back to run_cpu().
BufferPtr run_strict_linear(sm_context*, const Plan&, const sm_array& input);
BufferPtr run_strict_linear_composite(sm_context*, const CompositePlan&, const sm_array& input);
} // namespace sm::detail::ndimage
