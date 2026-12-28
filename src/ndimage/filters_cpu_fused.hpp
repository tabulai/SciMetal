#pragma once
// The fused CPU engine of the linear filters: passes that can share a small
// window of rows run together, a few rows at a time, instead of one after the
// other through whole-array scratch buffers. Results are those of the pass by
// pass engine in filters_cpu.cpp, bit for bit.
#include "filters.hpp"

#include <vector>

namespace sm::detail::ndimage {
// How a chain's values enter the result, in the result's dtype. The order
// matches filters_cpu.cpp's StoreOp.
enum class Combine : uint32_t { write, add, square, square_add, square_sqrt, square_add_sqrt, sub, xor_op };

// The number of trips over the array that correlation passes take; 0 when the
// engine does not cover them.
size_t fused_stages(const array::Shape&, const std::vector<Pass>& passes);
// Runs the passes from `input` (in_dtype) into `output` (out_dtype). `scratch`
// is a second array of the output's size, needed for more than one trip.
void run_fused(const array::Shape&, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
               const void* input, void* output, void* scratch);

// Several chains over the same input in one trip, combined in order with
// `combine`. False, having written nothing, when they cannot share one.
bool run_fused_chains(const array::Shape&, const std::vector<std::vector<Pass>>& chains,
                      const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype, const void* input,
                      void* output);

// The same for uniform passes (filters_cpu_uniform.cpp).
size_t uniform_stages(const array::Shape&, const std::vector<Pass>& passes);
void run_uniform(const array::Shape&, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
                 const void* input, void* output, void* scratch);

// filters_cpu.cpp: target[i] = combine(target[i], cast(values[i])) in any dtype.
void store_combined(uint32_t dtype, Combine combine, const double* values, void* target, size_t count);
} // namespace sm::detail::ndimage
