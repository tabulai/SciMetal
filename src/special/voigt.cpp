#include "sm_special.h"
#include "core/array.hpp"
#include "core/router.hpp"
#include "sm/detail/parallel.hpp"
#include "special/broadcast.hpp"
#include "special/voigt_line.hpp"
#include "voigt_kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>

#ifdef SM_ENABLE_METAL
#include "runtime/metal_compute.hpp"
#endif

using namespace sm::detail;

namespace {
using Inputs = std::array<const sm_array*, 3>;
using Shapes = std::array<array::Shape, 3>;
static_assert(std::size(SMVoigtParams{}.extent) == SM_MAX_NDIM);

// The output as `lines` runs of `length` positions with one pair of widths
// each, when the innermost varying axis belongs to x alone.
struct Lines {
    uint64_t length = 0, count = 0;
    uint32_t outer = 0;                       // axes that enumerate the lines
    uint64_t extent[SM_MAX_NDIM] = {};
    uint64_t stride[3][SM_MAX_NDIM] = {};     // elements, 0 along broadcast axes

    static Lines of(const Shapes& shapes, const array::Shape& output) {
        Lines lines;
        uint64_t stride[3][SM_MAX_NDIM];
        for (uint32_t arg = 0; arg < 3; ++arg) special::broadcast_strides(shapes[arg], output, stride[arg]);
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
    const bool use_stream = elements * sizeof(float) >= (uint64_t{32} << 20);
    const unsigned lanes = parallel::choose_lanes(elements, 32768);
    std::atomic<bool> supported{true};
    if (lines.count < lanes) { // the lanes share one line at a time via dynamic work-stealing
        const uint64_t share = std::clamp<uint64_t>(lines.length / (uint64_t{lanes} * 4), 4096, 32768) & ~uint64_t{63};
        for (uint64_t line = 0; line < lines.count && supported; ++line) {
            const auto at = lines.origin(line);
            const auto profile = special::VoigtLine::get(sigma[at[1]], gamma[at[2]]);
            const float* const src = x + at[0];
            float* const dst = out + line * lines.length;
            std::atomic<uint64_t> next{0};
            parallel::run_lanes(lanes, [&](unsigned) {
                for (uint64_t begin; supported.load(std::memory_order_relaxed) &&
                                     (begin = next.fetch_add(share, std::memory_order_relaxed)) < lines.length;) {
                    const uint64_t end = std::min(begin + share, lines.length);
                    if (!profile->evaluate(src + begin, end - begin, dst + begin, use_stream))
                        supported.store(false, std::memory_order_relaxed);
                }
            });
        }
    } else {
        std::atomic<uint64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (uint64_t line; supported && (line = next.fetch_add(1, std::memory_order_relaxed)) < lines.count;) {
                const auto at = lines.origin(line);
                const auto profile = special::VoigtLine::get(sigma[at[1]], gamma[at[2]]);
                if (!profile->evaluate(x + at[0], lines.length, out + line * lines.length, use_stream))
                    supported.store(false, std::memory_order_relaxed);
            }
        });
    }
    if (!supported) throw Error(SM_ENOTSUP, "Voigt positions require SciPy for range or precision");
    return result;
}

BufferPtr evaluate_exact_lines(sm_context* ctx, const Inputs& inputs, const Lines& lines, uint64_t elements,
                               sm_special_ternary kernel) {
    const auto* x = static_cast<const float*>(inputs[0]->data);
    const auto* sigma = static_cast<const float*>(inputs[1]->data);
    const auto* gamma = static_cast<const float*>(inputs[2]->data);
    auto result = array::allocate(ctx, elements * sizeof(float));
    auto* out = reinterpret_cast<float*>(mutable_data(result.get()));
    const bool use_stream = elements * sizeof(float) >= (uint64_t{32} << 20);
    const unsigned lanes = parallel::choose_lanes(elements, 16384);
    if (lines.count < lanes) {
        for (uint64_t line = 0; line < lines.count; ++line) {
            const auto at = lines.origin(line);
            const float s = sigma[at[1]], g = gamma[at[2]];
            const float* const src = x + at[0];
            float* const dst = out + line * lines.length;
            if (special::VoigtLineExact::supports(s, g)) {
                const auto profile = special::VoigtLineExact::get(s, g);
                const uint64_t share = std::clamp<uint64_t>(lines.length / (uint64_t{lanes} * 4), 2048, 16384) & ~uint64_t{63};
                std::atomic<uint64_t> next{0};
                parallel::run_lanes(lanes, [&](unsigned) {
                    for (uint64_t begin; (begin = next.fetch_add(share, std::memory_order_relaxed)) < lines.length;) {
                        const uint64_t end = std::min(begin + share, lines.length);
                        profile->evaluate(src + begin, end - begin, dst + begin, kernel, use_stream);
                    }
                });
            } else {
                const double ds = s, dg = g;
                parallel::parallel_ranges(lines.length, 512, 64, [&](unsigned, uint64_t begin, uint64_t end) {
                    for (uint64_t i = begin; i < end; ++i) dst[i] = static_cast<float>(kernel(src[i], ds, dg, 0));
                });
            }
        }
    } else {
        std::atomic<uint64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (uint64_t line; (line = next.fetch_add(1, std::memory_order_relaxed)) < lines.count;) {
                const auto at = lines.origin(line);
                const float s = sigma[at[1]], g = gamma[at[2]];
                const float* const src = x + at[0];
                float* const dst = out + line * lines.length;
                if (special::VoigtLineExact::supports(s, g)) {
                    const auto profile = special::VoigtLineExact::get(s, g);
                    profile->evaluate(src, lines.length, dst, kernel, use_stream);
                } else {
                    const double ds = s, dg = g;
                    for (uint64_t i = 0; i < lines.length; ++i) dst[i] = static_cast<float>(kernel(src[i], ds, dg, 0));
                }
            }
        });
    }
    return result;
}

BufferPtr evaluate_f64_lines(sm_context* ctx, const Inputs& inputs, const Lines& lines, uint64_t elements) {
    const auto* x = static_cast<const double*>(inputs[0]->data);
    const auto* sigma = static_cast<const double*>(inputs[1]->data);
    const auto* gamma = static_cast<const double*>(inputs[2]->data);
    for (uint64_t line = 0; line < lines.count; ++line) {
        const auto at = lines.origin(line);
        if (!special::VoigtLineExact::supports(sigma[at[1]], gamma[at[2]]))
            throw Error(SM_ENOTSUP, "Voigt float64 widths require reference kernel");
    }
    auto result = array::allocate(ctx, elements * sizeof(double));
    auto* out = reinterpret_cast<double*>(mutable_data(result.get()));
    const bool use_stream = elements * sizeof(double) >= (uint64_t{32} << 20);
    const unsigned lanes = parallel::choose_lanes(elements, 16384);
    std::atomic<bool> supported{true};
    if (lines.count < lanes) {
        const uint64_t share = std::clamp<uint64_t>(lines.length / (uint64_t{lanes} * 4), 2048, 16384) & ~uint64_t{63};
        for (uint64_t line = 0; line < lines.count && supported; ++line) {
            const auto at = lines.origin(line);
            const auto profile = special::VoigtLineExact::get(sigma[at[1]], gamma[at[2]]);
            const double* const src = x + at[0];
            double* const dst = out + line * lines.length;
            std::atomic<uint64_t> next{0};
            parallel::run_lanes(lanes, [&](unsigned) {
                for (uint64_t begin; supported.load(std::memory_order_relaxed) &&
                                     (begin = next.fetch_add(share, std::memory_order_relaxed)) < lines.length;) {
                    const uint64_t end = std::min(begin + share, lines.length);
                    if (!profile->evaluate_f64(src + begin, end - begin, dst + begin, use_stream))
                        supported.store(false, std::memory_order_relaxed);
                }
            });
        }
    } else {
        std::atomic<uint64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (uint64_t line; supported && (line = next.fetch_add(1, std::memory_order_relaxed)) < lines.count;) {
                const auto at = lines.origin(line);
                const auto profile = special::VoigtLineExact::get(sigma[at[1]], gamma[at[2]]);
                if (!profile->evaluate_f64(x + at[0], lines.length, out + line * lines.length, use_stream))
                    supported.store(false, std::memory_order_relaxed);
            }
        });
    }
    if (!supported) throw Error(SM_ENOTSUP, "Voigt float64 positions require reference kernel");
    return result;
}

BufferPtr evaluate_exact_f64_symmetric(sm_context* ctx, const Inputs& inputs, const Lines& lines, uint64_t elements,
                                       sm_special_ternary kernel) {
    const auto* x = static_cast<const double*>(inputs[0]->data);
    const auto* sigma = static_cast<const double*>(inputs[1]->data);
    const auto* gamma = static_cast<const double*>(inputs[2]->data);
    auto result = array::allocate(ctx, elements * sizeof(double));
    auto* out = reinterpret_cast<double*>(mutable_data(result.get()));
    const uint64_t len = lines.length;
    const uint64_t half = len / 2;
    const unsigned lanes = parallel::choose_lanes(half, 512);
    const uint64_t share = std::clamp<uint64_t>(half / (uint64_t{lanes} * 16), 128, 4096) & ~uint64_t{31};
    for (uint64_t line = 0; line < lines.count; ++line) {
        const auto at = lines.origin(line);
        const double ds = sigma[at[1]], dg = gamma[at[2]];
        const double* const src = x + at[0];
        double* const dst = out + line * len;
        // Exact bit-level sign symmetry with dynamic work-stealing across non-uniform wofz regions!
        const auto is_neg = [](double a, double b) noexcept {
            return (std::bit_cast<uint64_t>(a) ^ (uint64_t{1} << 63)) == std::bit_cast<uint64_t>(b);
        };
        std::atomic<uint64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (uint64_t begin; (begin = next.fetch_add(share, std::memory_order_relaxed)) < half;) {
                const uint64_t end = std::min(begin + share, half);
                for (uint64_t i = begin; i < end; ++i) {
                    const uint64_t j = len - 1 - i;
                    const double xi = src[i], xj = src[j];
                    const double vi = kernel(xi, ds, dg, 0);
                    dst[i] = vi;
                    dst[j] = is_neg(xi, xj) ? vi : kernel(xj, ds, dg, 0);
                }
            }
        });
        if (len & 1u) dst[half] = kernel(src[half], ds, dg, 0);
    }
    return result;
}

BufferPtr evaluate_exact_f64_neon(sm_context* ctx, const Inputs& inputs, const Lines& lines, uint64_t elements,
                                  sm_special_ternary kernel, sm_special_unary erfcx_fn) {
    const auto* x = static_cast<const double*>(inputs[0]->data);
    const auto* sigma = static_cast<const double*>(inputs[1]->data);
    const auto* gamma = static_cast<const double*>(inputs[2]->data);
    auto result = array::allocate(ctx, elements * sizeof(double));
    auto* out = reinterpret_cast<double*>(mutable_data(result.get()));
    const unsigned lanes = parallel::choose_lanes(elements, 1024);
    if (lines.count < lanes) {
        const uint64_t len = lines.length;
        const uint64_t half = len / 2;
        const bool try_sym = len >= 1024;
        for (uint64_t line = 0; line < lines.count; ++line) {
            const auto at = lines.origin(line);
            const double ds = sigma[at[1]], dg = gamma[at[2]];
            const double* const src = x + at[0];
            double* const dst = out + line * len;
            if (special::VoigtF64Exact::supports(ds, dg, erfcx_fn)) {
                const special::VoigtF64Exact profile(ds, dg, erfcx_fn);
                if (try_sym) {
                    const uint64_t share = std::clamp<uint64_t>(half / (uint64_t{lanes} * 8), 256, 4096) & ~uint64_t{63};
                    std::atomic<uint64_t> next{0};
                    parallel::run_lanes(lanes, [&](unsigned) {
                        for (uint64_t begin; (begin = next.fetch_add(share, std::memory_order_relaxed)) < half;) {
                            profile.evaluate_symmetric(src, len, begin, std::min(begin + share, half), dst, kernel);
                        }
                    });
                    if (len & 1u) dst[half] = kernel(src[half], ds, dg, 0);
                } else {
                    const uint64_t share = std::clamp<uint64_t>(len / (uint64_t{lanes} * 8), 256, 4096) & ~uint64_t{63};
                    std::atomic<uint64_t> next{0};
                    parallel::run_lanes(lanes, [&](unsigned) {
                        for (uint64_t begin; (begin = next.fetch_add(share, std::memory_order_relaxed)) < len;) {
                            const uint64_t end = std::min(begin + share, len);
                            profile.evaluate(src + begin, end - begin, dst + begin, kernel);
                        }
                    });
                }
            } else {
                parallel::parallel_ranges(len, 512, 64, [&](unsigned, uint64_t begin, uint64_t end) {
                    for (uint64_t i = begin; i < end; ++i) dst[i] = kernel(src[i], ds, dg, 0);
                });
            }
        }
    } else {
        std::atomic<uint64_t> next{0};
        parallel::run_lanes(lanes, [&](unsigned) {
            for (uint64_t line; (line = next.fetch_add(1, std::memory_order_relaxed)) < lines.count;) {
                const auto at = lines.origin(line);
                const double ds = sigma[at[1]], dg = gamma[at[2]];
                const double* const src = x + at[0];
                double* const dst = out + line * lines.length;
                if (special::VoigtF64Exact::supports(ds, dg, erfcx_fn)) {
                    const special::VoigtF64Exact profile(ds, dg, erfcx_fn);
                    const uint64_t len = lines.length;
                    if (len >= 1024) {
                        profile.evaluate_symmetric(src, len, 0, len / 2, dst, kernel);
                        if (len & 1u) dst[len / 2] = kernel(src[len / 2], ds, dg, 0);
                    } else {
                        profile.evaluate(src, len, dst, kernel);
                    }
                } else {
                    for (uint64_t i = 0; i < lines.length; ++i) dst[i] = kernel(src[i], ds, dg, 0);
                }
            }
        });
    }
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
            if (inputs[a]->dtype != inputs[0]->dtype || (inputs[a]->dtype != SM_FLOAT32 && inputs[a]->dtype != SM_FLOAT64))
                throw Error(SM_ENOTSUP, "Voigt kernel needs float32 or float64 inputs of one dtype");
        }
        const auto shape = special::broadcast_shape(shapes);
        if (!shape.elements || shape.elements > UINT32_MAX)
            throw Error(SM_ENOTSUP, "Voigt output exceeds the supported nonempty Metal grid");
        if (route->precision == SM_PRECISION_STRICT)
            throw Error(SM_ENOTSUP, "strict Voigt evaluation uses SciPy");
        if (inputs[0]->dtype == SM_FLOAT64) {
            if (route->execution == SM_EXECUTION_GPU || route->precision != SM_PRECISION_FAST)
                throw Error(SM_ENOTSUP, "float64 approximate Voigt runs on CPU in fast precision");
            const auto lines = Lines::of(shapes, shape);
            if (lines.length < 256)
                throw Error(SM_ENOTSUP, "short float64 Voigt lines use exact kernel");
            auto result = evaluate_f64_lines(ctx, inputs, lines, shape.elements);
            array::publish(out, std::move(result), SM_FLOAT64, shape);
            array::report(info, SM_EXECUTION_CPU, SM_FLOAT64);
            return;
        }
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

sm_status sm_special_voigt_exact(sm_context* ctx, const sm_array* x, const sm_array* sigma,
                                 const sm_array* gamma, sm_special_ternary kernel,
                                 sm_array_result* out, sm_route_info* info) {
    if (x && sigma && gamma && kernel && out && x->dtype == sigma->dtype && x->dtype == gamma->dtype &&
        (x->dtype == SM_FLOAT32 || x->dtype == SM_FLOAT64)) {
        try {
            array::check_route_info(info);
            const Inputs inputs{x, sigma, gamma};
            Shapes shapes;
            for (size_t a = 0; a < inputs.size(); ++a) shapes[a] = array::checked_shape(inputs[a]);
            const auto shape = special::broadcast_shape(shapes);
            if (shape.elements > 0 && shape.elements <= UINT32_MAX) {
                const auto lines = Lines::of(shapes, shape);
                if (x->dtype == SM_FLOAT32 && lines.length >= 256) {
                    return api(ctx, [&] {
                        auto result = evaluate_exact_lines(ctx, inputs, lines, shape.elements, kernel);
                        array::publish(out, std::move(result), SM_FLOAT32, shape);
                        array::report(info, SM_EXECUTION_CPU, SM_FLOAT64);
                    });
                }
                if (x->dtype == SM_FLOAT64 && lines.length >= 1024 && lines.count <= 16) {
                    const auto* xd = static_cast<const double*>(x->data);
                    const auto at0 = lines.origin(0);
                    const double* s0 = xd + at0[0];
                    const uint64_t len = lines.length;
                    const auto is_neg = [](double a, double b) noexcept {
                        return (std::bit_cast<uint64_t>(a) ^ (uint64_t{1} << 63)) == std::bit_cast<uint64_t>(b);
                    };
                    int hits = 0;
                    for (uint64_t k = 0; k < 8; ++k) {
                        const uint64_t idx = (len / 16) * k;
                        hits += is_neg(s0[idx], s0[len - 1 - idx]);
                    }
                    if (hits >= 2) {
                        return api(ctx, [&] {
                            auto result = evaluate_exact_f64_symmetric(ctx, inputs, lines, shape.elements, kernel);
                            array::publish(out, std::move(result), SM_FLOAT64, shape);
                            array::report(info, SM_EXECUTION_CPU, SM_FLOAT64);
                        });
                    }
                }
            }
        } catch (...) {
            // Fall through to sm_special_map_ternary for uniform error handling.
        }
    }
    return sm_special_map_ternary(ctx, x, sigma, gamma, kernel, out, info);
}

sm_status sm_special_voigt_exact_f64(sm_context* ctx, const sm_array* x, const sm_array* sigma,
                                     const sm_array* gamma, sm_special_ternary kernel,
                                     sm_special_unary erfcx_fn, sm_array_result* out, sm_route_info* info) {
    if (x && sigma && gamma && kernel && out && x->dtype == SM_FLOAT64 && sigma->dtype == SM_FLOAT64 &&
        gamma->dtype == SM_FLOAT64) {
        try {
            array::check_route_info(info);
            const Inputs inputs{x, sigma, gamma};
            Shapes shapes;
            for (size_t a = 0; a < inputs.size(); ++a) shapes[a] = array::checked_shape(inputs[a]);
            const auto shape = special::broadcast_shape(shapes);
            if (shape.elements > 0 && shape.elements <= UINT32_MAX) {
                const auto lines = Lines::of(shapes, shape);
                if (lines.length >= 64) {
                    return api(ctx, [&] {
                        auto result = evaluate_exact_f64_neon(ctx, inputs, lines, shape.elements, kernel, erfcx_fn);
                        array::publish(out, std::move(result), SM_FLOAT64, shape);
                        array::report(info, SM_EXECUTION_CPU, SM_FLOAT64);
                    });
                }
            }
        } catch (...) {
            // Fall through to sm_special_voigt_exact for uniform error handling.
        }
    }
    return sm_special_voigt_exact(ctx, x, sigma, gamma, kernel, out, info);
}
