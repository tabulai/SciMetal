#pragma once
// FFT convolution on the GPU in as few passes over memory as possible.
#include "fft_conv.hpp"

namespace sm::detail::signal {
// The result of a planned convolution of `in1` and `in2` (plan.s1 and plan.s2),
// or null if the general engine (run_fft_conv_gpu) has to do it: more than two
// axes, an axis that is only broadcast, one real and one complex input,
// transforms too long for this engine, values that are not finite or whose
// products come near the limits of single precision, or a call this engine is
// not expected to finish sooner. It rounds differently from the general engine,
// so strict precision must not use it.
BufferPtr run_fused_conv_gpu(sm_context* context, const sm_array& in1, const sm_array& in2, const FftConvPlan& plan);
} // namespace sm::detail::signal
