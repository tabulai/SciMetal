#pragma once
// NumPy broadcasting of C-contiguous arrays.
#include "core/array.hpp"

#include <algorithm>
#include <span>

namespace sm::detail::special {
inline array::Shape broadcast_shape(std::span<const array::Shape> inputs) {
    array::Shape output{};
    for (const auto& shape : inputs)
        output.ndim = std::max(output.ndim, shape.ndim);
    std::fill_n(output.dims, output.ndim, 1);
    for (const auto& shape : inputs) {
        for (uint32_t d = 0; d < shape.ndim; ++d) {
            auto& extent = output.dims[output.ndim - shape.ndim + d];
            auto dim = shape.dims[d];
            if (extent == 1) extent = dim;
            else if (dim != 1 && dim != extent)
                throw Error(SM_EINVAL, "inputs have incompatible shapes");
        }
    }
    output.elements = 1;
    for (uint32_t d = 0; d < output.ndim; ++d) {
        if (sm_checked_mul(output.elements, output.dims[d], &output.elements) != SM_OK)
            throw Error(SM_EOVERFLOW, "broadcast size overflows");
    }
    return output;
}

// How many elements of `input` one step along each axis of `output` skips: 0 where the input repeats.
inline void broadcast_strides(const array::Shape& input, const array::Shape& output, uint64_t (&stride)[SM_MAX_NDIM]) {
    std::fill(std::begin(stride), std::end(stride), 0);
    uint64_t step = 1;
    for (uint32_t d = input.ndim; d-- > 0;) {
        if (input.dims[d] > 1) stride[output.ndim - input.ndim + d] = step;
        step *= input.dims[d];
    }
}
} // namespace sm::detail::special
