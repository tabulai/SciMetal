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

// Runs the passes from `input` (in_dtype) into `output` (out_dtype); `scratch` is
// null or a second array of the output's size, needed when fused_stages() > 1.
// Returns false, having written nothing, when the engine does not cover the plan.
// 0: not covered; otherwise the number of trips over the array.
size_t fused_stages(const array::Shape&, const std::vector<Pass>& passes);
void run_fused(const array::Shape&, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
               const void* input, void* output, void* scratch);

// Several chains over the same input in one trip, combined in order with
// `combine`. False, having written nothing, when they cannot share one.
bool run_fused_chains(const array::Shape&, const std::vector<std::vector<Pass>>& chains,
                      const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype, const void* input,
                      void* output);

// filters_cpu.cpp: target[i] = combine(target[i], cast(values[i])) in any dtype.
void store_combined(uint32_t dtype, Combine combine, const double* values, void* target, size_t count);
} // namespace sm::detail::ndimage
