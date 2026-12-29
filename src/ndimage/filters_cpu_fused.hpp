#pragma once
// The fused CPU engine of the linear filters: passes that can share a small
// window of rows run together, a few rows at a time, instead of one after the
// other through whole-array scratch buffers. Results are those of the pass by
// pass engine in filters_cpu.cpp, bit for bit.
#include "filters.hpp"

#include <functional>
#include <vector>

namespace sm::detail::ndimage {
// How a chain's values enter the result, in the result's dtype. The order
// matches filters_cpu.cpp's StoreOp.
enum class Combine : uint32_t { write, add, square, square_add, square_sqrt, square_add_sqrt, sub, xor_op };

// Passes with few elements from one value of a line to the next run along the
// rows of an image that has those lines interleaved, like the channels of a
// picture; the others run down its columns.
constexpr uint64_t most_interleaved = 16;
inline bool across_pass(const Pass& pass) noexcept { return pass.inner <= most_interleaved; }
// Rows with fewer elements are not worth a trip of their own: many at a time
// go through the kernels for columns, transposed.
constexpr uint64_t short_row = 24;
// The place on the axis that position p of the extended axis repeats, or -1 for
// the constant; `spacing` places apart, each value of the pass belongs to a line of its own.
inline int64_t repeated(int64_t p, const Pass& pass, int64_t spacing) noexcept {
    const int64_t length = static_cast<int64_t>(pass.length);
    if (p >= 0 && p < length * spacing) return p;
    const int64_t at = p >= 0 ? p / spacing : (p + 1) / spacing - 1;
    const int64_t from = extend(at, length, pass.mode);
    return from < 0 ? -1 : from * spacing + (p - at * spacing);
}

// The number of trips over the array that correlation passes take; 0 when the
// engine does not cover them.
size_t fused_stages(const array::Shape&, const std::vector<Pass>& passes);
// Runs the passes from `input` (in_dtype) into `output` (out_dtype). `scratch`
// is a second array of the output's size, needed for more than one trip.
void run_fused(const array::Shape&, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
               const void* input, void* output, void* scratch);
// Runs the passes for outer-axis range [first_outer, end_outer) of shape.dims[0],
// writing output[first_outer..end_outer). `scratch` (needed when fused_stages > 1)
// needs room for only (end_outer - first_outer) * (shape.elements / shape.dims[0]) output elements.
void run_fused_range(const array::Shape&, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
                     const void* input, void* output, void* scratch, uint64_t first_outer, uint64_t end_outer);

// Chains of correlation passes over the same input, combined in order with
// `combine`: passes they begin with in common run once, and the last passes of
// several chains in one trip where they read the same rows. scratch(0) and
// scratch(1) are asked for when needed and return arrays of the output's size.
// False, having written nothing, when a pass is not covered.
bool run_fused_composite(const array::Shape&, const std::vector<std::vector<Pass>>& chains,
                         const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype, const void* input,
                         void* output, const std::function<void*(size_t)>& scratch);
bool run_fused_composite_range(const array::Shape&, const std::vector<std::vector<Pass>>& chains,
                               const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype,
                               const void* input, void* output, const std::function<void*(size_t)>& scratch,
                               uint64_t first_outer, uint64_t end_outer);

// The engine of the uniform filters (filters_cpu_uniform.cpp): how many of the
// passes from `first` on it makes in one trip, 0 to 2. run_uniform() makes them.
size_t uniform_trip(const array::Shape&, const std::vector<Pass>& passes, size_t first, uint32_t in_dtype,
                    uint32_t out_dtype);
void run_uniform(const array::Shape&, const std::vector<Pass>& passes, size_t first, uint32_t in_dtype,
                 uint32_t out_dtype, const void* input, void* output);

// filters_cpu.cpp: target[i] = combine(target[i], cast(values[i])) in any dtype.
void store_combined(uint32_t dtype, Combine combine, const double* values, void* target, size_t count);
} // namespace sm::detail::ndimage
