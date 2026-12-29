#pragma once
// FFT convolution along one or two axes in as few passes over memory as
// possible: overlap-save blocks that are transformed, multiplied, transformed
// back and written in one step, and for two axes a single pass over the columns
// that does the same. One engine runs on the GPU, one on the CPU cores.
#include "fft_conv.hpp"

#include <algorithm>
#include <optional>
#include <vector>

namespace sm::detail::signal {
namespace fused {
struct Axis {
    int64_t n1 = 1, n2 = 1;
    int64_t crop = 0, out = 1; // the part of the full result that is kept
    int64_t full() const { return n1 + n2 - 1; }
    // Values of a cyclic convolution whose wrapped part only reaches values that are cut off.
    int64_t single_block() const { return std::max(crop + out, full() - crop); }
};
// in1 * in2 along one or two axes. in1 is the larger input.
struct Problem {
    const sm_array* in1 = nullptr;
    const sm_array* in2 = nullptr;
    array::Shape s1, s2;
    Axis rows, cols;          // rows: the first of two axes
    bool plane = false;
    bool complex = false, wide = false;
    bool reverse2 = false;    // in2 enters reversed and conjugated
    bool reverse_out = false; // the result leaves reversed and conjugated
    int64_t scalars() const { return complex ? 1 : 2; } // values per point of a transform
};
// Null if the engines do not cover it: more than two axes, an axis that is only
// broadcast, one real and one complex input, or more than 2^30 values in a row.
std::optional<Problem> describe(const sm_array& in1, const sm_array& in2, const FftConvPlan& plan);
// Whether single precision holds every value on the way if these are the
// largest magnitudes of the two inputs, all of whose values are finite. 0
// stands for an input of zeros, not of values that single precision loses.
bool in_range(const Problem& problem, double peak1, double peak2);
// Same for double-precision CPU transforms.
bool in_range_double(const Problem& problem, double peak1, double peak2);

int64_t ceil_div(int64_t a, int64_t b);
int64_t floor_div(int64_t a, int64_t b);

// SCIMETAL_FUSED_CONV=cpu or gpu, read once: that engine takes every call it
// can, whatever it expects of the other ones, so that tests reach all plans.
enum class Only { neither, cpu, gpu };
Only only_engine();

// The engines return null if the values are not finite or out of range: their
// products must come nowhere near the limits of single precision. Both round
// differently from the general engine, so strict precision must not use them.
//
// The GPU engine also declines when the general one (run_fft_conv_gpu) with
// transforms of `general_elements` elements is expected to be faster.
// When `allow_hetero` is true, large overlap-save calls co-execute across both
// the GPU and CPU performance cores simultaneously.
BufferPtr run_gpu(sm_context* context, const Problem& problem, uint64_t general_elements, bool allow_hetero = false);
// The CPU engine declines when it expects to take longer than `time_limit` ns.
// Double-precision inputs are transformed in double precision if that costs
// little more, and always with `exact`.
BufferPtr run_cpu(sm_context* context, const Problem& problem, double time_limit, bool exact, uint32_t& compute_dtype);
// Runs a single-precision CPU sub-problem directly into caller-provided output
// storage (used for heterogeneous CPU+GPU co-execution). Populates input range
// reports; returns false if no CPU plan covers the sub-problem.
bool run_cpu_slice(sm_context* context, const Problem& problem, void* out_data, bool stream_out,
                   array::ConvertReport& report1, array::ConvertReport& report2);
// Expected times of a call in ns: on the GPU with the faster of its engines.
double gpu_time(const Problem& problem, uint64_t general_elements);
double cpu_time(const Problem& problem, bool exact);
} // namespace fused
} // namespace sm::detail::signal
