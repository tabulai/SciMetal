#include "sm_special.h"
#include "core/array.hpp"
#include "core/router.hpp"
#include "sm/detail/parallel.hpp"
#include "special/voigt_line.hpp"
#include "voigt_kernels.h"

#include <algorithm>
#include <array>
#include <atomic>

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

// The output as `lines` runs of `length` positions with one pair of widths
// each, when the innermost varying axis belongs to x alone.
struct Lines {
    uint64_t length = 0, count = 0;
    uint32_t outer = 0;                       // axes that enumerate the lines
    uint64_t extent[SM_MAX_NDIM] = {};
    uint64_t stride[3][SM_MAX_NDIM] = {};     // elements, 0 along broadcast axes

    static Lines of(const Shapes& shapes, const array::Shape& output) {
        Lines lines;
        uint64_t stride[3][SM_MAX_NDIM] = {};
        for (uint32_t arg = 0; arg < 3; ++arg) {
            uint64_t step = 1;
            for (uint32_t d = shapes[arg].ndim; d-- > 0;) {
                const uint64_t dim = shapes[arg].dims[d];
                if (dim > 1) stride[arg][output.ndim - shapes[arg].ndim + d] = step;
                step *= dim;
            }
        }
        uint32_t d = output.ndim;
        uint64_t length = 1;
        for (; d > 0; --d) {
            if (output.dims[d - 1] == 1) continue;
            if (stride[1][d - 1] || stride[2][d - 1] || stride[0][d - 1] != length) break;
            length *= output.dims[d - 1];
        }
        lines.length = length;
        lines.count = output.elements / length;
        lines.outer = d;
        std::copy_n(output.dims, d, lines.extent);
        for (uint32_t arg = 0; arg < 3; ++arg) std::copy_n(stride[arg], d, lines.stride[arg]);
        return lines;
    }
    std::array<uint64_t, 3> origin(uint64_t line) const {
        std::array<uint64_t, 3> at{};
        for (uint32_t d = outer; d-- > 0; line /= extent[d])
            for (uint32_t arg = 0; arg < 3; ++arg) at[arg] += line % extent[d] * stride[arg][d];
        return at;
    }
};

// Microseconds on 16 lanes, measured on an M1 Ultra: expanding a pair of widths
// against the round trip of the Metal kernel, which prices every position alike.
bool lines_win(const Lines& lines, uint64_t elements) {
    const double lanes = parallel::hardware_lanes();
    const double cpu = 30 + (8.0 * lines.count + 0.0006 * elements) / std::min<double>(lanes, 1 + elements / 32768.0);
    const double gpu = 400 + 0.00015 * elements;
    return cpu < gpu;
}

BufferPtr evaluate_lines(sm_context* ctx, const Inputs& inputs, const Lines& lines, uint64_t elements) {
    const auto* x = static_cast<const float*>(inputs[0]->data);
    const auto* sigma = static_cast<const float*>(inputs[1]->data);
    const auto* gamma = static_cast<const float*>(inputs[2]->data);
    for (uint64_t line = 0; line < lines.count; ++line) {
        const auto at = lines.origin(line);
        if (!special::VoigtLine::supports(sigma[at[1]], gamma[at[2]]))
            throw Error(SM_ENOTSUP, "Voigt widths require SciPy for range or precision");
    }
    auto result = array::allocate(ctx, elements * sizeof(float));
    auto* out = reinterpret_cast<float*>(mutable_data(result.get()));
    const unsigned lanes = parallel::choose_lanes(elements, 32768);
    std::atomic<bool> supported{true};
    if (lines.count < lanes) { // the lanes share one line at a time
        constexpr uint64_t piece = 1u << 16;
        for (uint64_t line = 0; line < lines.count && supported; ++line) {
            const auto at = lines.origin(line);
            const special::VoigtLine profile(sigma[at[1]], gamma[at[2]]);
            std::atomic<uint64_t> next{0};
            const uint64_t step = std::min(piece, std::max<uint64_t>(lines.length / (4 * lanes), 4096));
            parallel::run_lanes(parallel::choose_lanes(lines.length, 32768), [&](unsigned) {
                for (uint64_t first; supported && (first = next.fetch_add(step)) < lines.length;)
                    if (!profile.evaluate(x + at[0] + first, std::min(step, lines.length - first),
                                          out + line * lines.length + first))
                        supported = false;
            });
        }
    } else {
        std::atomic<uint64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (uint64_t line; supported && (line = next.fetch_add(1)) < lines.count;) {
                const auto at = lines.origin(line);
                const special::VoigtLine profile(sigma[at[1]], gamma[at[2]]);
                if (!profile.evaluate(x + at[0], lines.length, out + line * lines.length)) supported = false;
            }
        });
    }
    if (!supported) throw Error(SM_ENOTSUP, "Voigt positions require SciPy for range or precision");
    return result;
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
        if (route->execution != SM_EXECUTION_GPU) {
            const auto lines = Lines::of(shapes, shape);
            if (route->execution == SM_EXECUTION_CPU ? lines.length > 1 : lines_win(lines, shape.elements)) {
                auto result = evaluate_lines(ctx, inputs, lines, shape.elements);
                array::publish(out, std::move(result), SM_FLOAT32, shape);
                array::report(info, SM_EXECUTION_CPU, SM_FLOAT32);
                return;
            }
        }
        // The Python wrapper handles the measured small-input crossover.
        if (router::decide(ctx, {"special.voigt_profile", 0}, *route, SM_FLOAT32,
                           shape.elements).engine != SM_EXECUTION_GPU)
            throw Error(SM_ENOTSUP, "this Voigt broadcast requires Metal");
#ifdef SM_ENABLE_METAL
        GpuOperationScope operation(ctx, true);
        auto result = evaluate(ctx, inputs, shapes, shape);
        array::publish(out, std::move(result), SM_FLOAT32, shape);
        array::report(info, SM_EXECUTION_GPU, SM_FLOAT32);
        operation.complete();
#endif
    });
}
