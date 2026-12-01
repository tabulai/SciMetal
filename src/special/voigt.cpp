#include "sm_special.h"
#include "core/array.hpp"
#include "core/router.hpp"
#include "voigt_kernels.h"

#include <algorithm>
#include <array>

#ifdef SM_ENABLE_METAL
#include "runtime/metal_compute.hpp"
#endif

using namespace sm::detail;

namespace {
using Inputs = std::array<const sm_array*, 3>;
using Shapes = std::array<array::Shape, 3>;
static_assert(std::size(SMVoigtParams{}.extent) == SM_MAX_NDIM);

array::Shape broadcast_shape(const Shapes& inputs) {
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
                throw Error(SM_EINVAL, "Voigt inputs have incompatible shapes");
        }
    }
    output.elements = 1;
    for (uint32_t d = 0; d < output.ndim; ++d) {
        if (sm_checked_mul(output.elements, output.dims[d], &output.elements) != SM_OK)
            throw Error(SM_EOVERFLOW, "Voigt broadcast size overflows");
    }
    return output;
}

#ifdef SM_ENABLE_METAL
BufferPtr evaluate(sm_context* ctx, const Inputs& inputs, const Shapes& shapes, const array::Shape& output) {
    SMVoigtParams params{};
    params.ndim = output.ndim;
    params.count = static_cast<uint32_t>(output.elements);
    std::copy_n(output.dims, output.ndim, params.extent);
    std::array<BufferPtr, 3> buffers;
    for (uint32_t arg = 0; arg < inputs.size(); ++arg) {
        const auto& shape = shapes[arg];
        buffers[arg] = array::load_single(ctx, *inputs[arg], shape);
        if (shape.elements == output.elements) {
            params.direct_mask |= 1u << arg;
        } else if (shape.elements > 1) {
            params.strided_mask |= 1u << arg;
            uint32_t stride = 1;
            for (uint32_t d = shape.ndim; d-- > 0;) {
                if (shape.dims[d] > 1)
                    params.stride[arg][output.ndim - shape.ndim + d] = stride;
                stride *= static_cast<uint32_t>(shape.dims[d]);
            }
        }
    }
    auto result = array::allocate(ctx, output.elements * sizeof(float));
    auto flag = array::allocate(ctx, sizeof(uint32_t));
    *reinterpret_cast<uint32_t*>(mutable_data(flag.get())) = 0;
    gpu::Batch batch(ctx);
    batch.dispatch("sm_special_voigt_profile", params,
                   {gpu::bind(buffers[0].get(), ctx), gpu::bind(buffers[1].get(), ctx),
                    gpu::bind(buffers[2].get(), ctx), gpu::bind(result.get(), ctx),
                    gpu::bind(flag.get(), ctx)}, (output.elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS);
    batch.commit_and_wait();
    if (*reinterpret_cast<const uint32_t*>(read(flag.get(), ctx).data))
        throw Error(SM_ENOTSUP, "Voigt arguments require SciPy for range or precision");
    return result;
}
#endif
} // namespace

sm_status sm_special_voigt_profile(sm_context* ctx, const sm_array* x, const sm_array* sigma,
                                   const sm_array* gamma, const sm_route_options* route,
                                   sm_array_result* out, sm_route_info* info) {
    return api(ctx, [&] {
        if (!out) throw Error(SM_EINVAL, "null Voigt output");
        array::check_options(route);
        array::check_route_info(info);
        Inputs inputs{x, sigma, gamma};
        Shapes shapes;
        for (size_t a = 0; a < inputs.size(); ++a) {
            shapes[a] = array::checked_shape(inputs[a]);
            if (inputs[a]->dtype != SM_FLOAT32)
                throw Error(SM_ENOTSUP, "the Metal Voigt kernel needs float32 inputs");
        }
        const auto shape = broadcast_shape(shapes);
        if (!shape.elements || shape.elements > UINT32_MAX)
            throw Error(SM_ENOTSUP, "Voigt output exceeds the supported nonempty Metal grid");
        if (route->precision == SM_PRECISION_STRICT)
            throw Error(SM_ENOTSUP, "strict Voigt evaluation uses SciPy");
        // The Python wrapper handles the measured small-input crossover.
        if (router::decide(ctx, {"special.voigt_profile", 0}, *route, SM_FLOAT32,
                           shape.elements).engine != SM_EXECUTION_GPU)
            throw Error(SM_ENOTSUP, "the native Voigt route requires Metal");
#ifdef SM_ENABLE_METAL
        GpuOperationScope operation(ctx, true);
        auto result = evaluate(ctx, inputs, shapes, shape);
        array::publish(out, std::move(result), SM_FLOAT32, shape);
        array::report(info, SM_EXECUTION_GPU, SM_FLOAT32);
        operation.complete();
#endif
    });
}
