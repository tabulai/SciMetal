// A scalar function of three arguments at every element of a broadcast, on
// the performance cores. SciPy evaluates its special functions one element at
// a time on one core; calling its own compiled function here keeps every bit
// of the result.
#include "sm_special.h"

#include "core/array.hpp"
#include "sm/detail/parallel.hpp"
#include "special/broadcast.hpp"

#include <algorithm>
#include <array>
#include <atomic>

using namespace sm::detail;

namespace {
using Shapes = std::array<array::Shape, 3>;

template <class T>
void map(const std::array<const sm_array*, 3>& inputs, const Shapes& shapes, const array::Shape& output,
         sm_special_ternary kernel, T* out) {
    uint64_t stride[3][SM_MAX_NDIM];
    const T* data[3];
    for (uint32_t arg = 0; arg < 3; ++arg) {
        special::broadcast_strides(shapes[arg], output, stride[arg]);
        data[arg] = static_cast<const T*>(inputs[arg]->data);
    }
    const uint32_t inner = output.ndim ? output.ndim - 1 : 0; // runs go along the last axis
    const uint64_t length = output.ndim ? output.dims[inner] : 1, elements = output.elements;
    uint64_t along[3] = {};
    if (output.ndim)
        for (uint32_t arg = 0; arg < 3; ++arg) along[arg] = stride[arg][inner];

    // Elements differ in cost, so lanes take small shares as they go. A share
    // is a whole number of cache lines.
    const unsigned lanes = parallel::choose_lanes(elements, 512);
    const uint64_t share = std::clamp<uint64_t>(elements / (uint64_t{lanes} * 16), 128, 8192) / 32 * 32;
    std::atomic<uint64_t> next{0};
    parallel::run_lanes(lanes, [&](unsigned) {
        for (uint64_t at; (at = next.fetch_add(share, std::memory_order_relaxed)) < elements;) {
            const uint64_t end = std::min(at + share, elements);
            while (at < end) {
                const uint64_t column = at % length, run = std::min(length - column, end - at);
                const T* from[3];
                for (uint32_t arg = 0; arg < 3; ++arg) {
                    uint64_t row = at / length, offset = column * along[arg];
                    for (uint32_t d = inner; d-- > 0; row /= output.dims[d]) offset += row % output.dims[d] * stride[arg][d];
                    from[arg] = data[arg] + offset;
                }
                if (along[0] == 1 && along[1] == 0 && along[2] == 0) {
                    const double b = from[1][0], c = from[2][0];
                    const T* const a = from[0];
                    for (uint64_t i = 0; i < run; ++i)
                        out[at + i] = static_cast<T>(kernel(a[i], b, c, 0));
                } else {
                    for (uint64_t i = 0; i < run; ++i)
                        out[at + i] = static_cast<T>(kernel(from[0][i * along[0]], from[1][i * along[1]],
                                                            from[2][i * along[2]], 0));
                }
                at += run;
            }
        }
    });
}
} // namespace

sm_status sm_special_map_ternary(sm_context* ctx, const sm_array* a, const sm_array* b, const sm_array* c,
                                 sm_special_ternary kernel, sm_array_result* out, sm_route_info* info) {
    return api(ctx, [&] {
        if (!out || !kernel) throw Error(SM_EINVAL, "null output or function");
        array::check_route_info(info);
        const std::array<const sm_array*, 3> inputs{a, b, c};
        Shapes shapes;
        for (size_t arg = 0; arg < inputs.size(); ++arg) {
            shapes[arg] = array::checked_shape(inputs[arg]);
            if (inputs[arg]->dtype != inputs[0]->dtype || (inputs[arg]->dtype != SM_FLOAT32 && inputs[arg]->dtype != SM_FLOAT64))
                throw Error(SM_ENOTSUP, "arguments are float32 or float64 arrays of one dtype");
        }
        const auto shape = special::broadcast_shape(shapes);
        if (!shape.elements) throw Error(SM_ENOTSUP, "empty broadcast");
        uint64_t bytes = 0;
        if (sm_checked_mul(shape.elements, array::dtype_size(a->dtype), &bytes) != SM_OK)
            throw Error(SM_EOVERFLOW, "broadcast size overflows");
        auto result = array::allocate(ctx, bytes);
        if (a->dtype == SM_FLOAT32) map(inputs, shapes, shape, kernel, reinterpret_cast<float*>(mutable_data(result.get())));
        else map(inputs, shapes, shape, kernel, reinterpret_cast<double*>(mutable_data(result.get())));
        array::publish(out, std::move(result), a->dtype, shape);
        array::report(info, SM_EXECUTION_CPU, SM_FLOAT64);
    });
}
