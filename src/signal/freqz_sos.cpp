#include "sm_signal.h"
#include "core/array.hpp"
#include "core/router.hpp"
#include "signal/sos_sweep.hpp"
#include <cmath>
#include <cstring>
#if defined(SM_ENABLE_METAL)
#include "runtime/metal_compute.hpp"
#include "signal_kernels.h"
#endif

using namespace sm::detail;

namespace {
#if defined(SM_ENABLE_METAL)
void check_gpu_range(const float* coeff, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const float value = std::abs(coeff[i]);
        if (!std::isfinite(value) || (value != 0 && (value < 0x1p-60f || value > 0x1p60f)))
            throw Error(SM_ENOTSUP, "SOS coefficient outside the GPU's reliable range");
        if (i % 6 == 3 && coeff[i] != 1)
            throw Error(SM_EINVAL, "expected normalized SOS denominator");
    }
}

// The complex64 response at the given phases, or SM_ENOTSUP from the kernel's guards.
BufferPtr gpu_response(sm_context* context, const sm_buffer* sections, uint64_t section_count,
                       const sm_buffer* phase, uint64_t points) {
    auto response = array::allocate(context, points * 2 * sizeof(float));
    auto flag = array::allocate(context, sizeof(uint32_t));
    std::memset(mutable_data(flag.get()), 0, sizeof(uint32_t));
    SMSignalSOSParams params{static_cast<uint32_t>(points), static_cast<uint32_t>(section_count)};
    gpu::Batch batch(context);
    batch.dispatch("sm_signal_sos_response", params, {gpu::bind(sections, context), gpu::bind(phase, context),
                   gpu::bind(response.get(), context), gpu::bind(flag.get(), context)},
                   (points + SM_GPU_THREADS - 1) / SM_GPU_THREADS);
    batch.commit_and_wait();
    if (*reinterpret_cast<const uint32_t*>(mutable_data(flag.get())))
        throw Error(SM_ENOTSUP, "ill-conditioned or out-of-range SOS response uses SciPy");
    return response;
}
#endif

array::Shape checked_sections(const sm_array* sos) {
    const auto sections = array::checked_shape(sos);
    if (sections.ndim != 2 || sections.dims[1] != 6) throw Error(SM_EINVAL, "expected an (N, 6) SOS matrix");
    if (sections.dims[0] == 0 || sections.dims[0] > 128) throw Error(SM_ENOTSUP, "unsupported number of SOS sections");
    return sections;
}

// A cascade whose coefficients keep every intermediate of a section finite, so
// that an overflow anywhere shows up as a non-finite response.
template<class T>
void check_cpu_range(const T* coeff, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i)
        if (!(std::abs(coeff[i]) <= T(0x1p60)) || (i % 6 == 3 && coeff[i] != 1))
            throw Error(SM_ENOTSUP, "SOS coefficient outside the native sweep's range");
}
} // namespace

sm_status sm_signal_freqz_sos(sm_context* context, const sm_array* sos, const sm_array* phase,
                              const sm_route_options* options, sm_array_result* out, sm_route_info* info) {
    return api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null SOS response output");
        array::check_route_info(info);
        array::check_options(options);
        const auto sections = checked_sections(sos);
        const auto points = array::checked_shape(phase);
        if (points.ndim != 1) throw Error(SM_EINVAL, "expected a one-dimensional phase vector");
        if (sos->dtype != SM_FLOAT32 || phase->dtype != SM_COMPLEX64 || points.elements == 0 ||
            points.elements > UINT32_MAX)
            throw Error(SM_ENOTSUP, "unsupported SOS dtype or dimensions");
        if (options->precision == SM_PRECISION_STRICT)
            throw Error(SM_ENOTSUP, "strict SOS response uses SciPy's complex arithmetic");
        if (router::decide(context, {"signal.freqz_sos", 0}, *options, SM_FLOAT32, points.elements).engine
                != SM_EXECUTION_GPU)
            throw Error(SM_ENOTSUP, "SOS response requires a Metal GPU");
#if defined(SM_ENABLE_METAL)
        check_gpu_range(static_cast<const float*>(sos->data), sections.elements);
        GpuOperationScope operation(context, true);
        gpu::doorbell();
        auto sc = array::load_single(context, *sos, sections);
        auto ph = array::load_single(context, *phase, points);
        auto response = gpu_response(context, sc.get(), sections.dims[0], ph.get(), points.elements);
        operation.complete();
        array::publish(out, std::move(response), SM_COMPLEX64, points);
        array::report(info, SM_EXECUTION_GPU, SM_COMPLEX64);
#else
        (void)sections;
#endif
    });
}

sm_status sm_signal_sos_sweep(sm_context* context, const sm_array* sos, const sm_sos_grid* grid,
                              const sm_route_options* options, sm_array_result* frequencies, sm_array_result* response,
                              sm_route_info* info) {
    return api(context, [&] {
        if (!frequencies || !response) throw Error(SM_EINVAL, "null SOS sweep output");
        array::check_route_info(info);
        array::check_options(options);
        const auto sections = checked_sections(sos);
        if (!grid || grid->struct_size < sizeof(sm_sos_grid) || grid->abi_version != SM_SIGNAL_ABI_VERSION ||
            !std::isfinite(grid->step) || !(grid->sample_rate > 0) || !std::isfinite(grid->sample_rate))
            throw Error(SM_EINVAL, "invalid frequency grid");
        if ((sos->dtype != SM_FLOAT32 && sos->dtype != SM_FLOAT64) || grid->points == 0 || grid->points > UINT32_MAX)
            throw Error(SM_ENOTSUP, "unsupported SOS dtype or dimensions");
        const bool single = sos->dtype == SM_FLOAT32;
        // The scale factors stay normal numbers in the sections' precision.
        if (single && !(grid->sample_rate >= 0x1p-60 && grid->sample_rate <= 0x1p60))
            throw Error(SM_ENOTSUP, "unsupported sampling rate");
        if (!single && !(grid->sample_rate >= 0x1p-500 && grid->sample_rate <= 0x1p500))
            throw Error(SM_ENOTSUP, "unsupported sampling rate");
        const signal::SweepGrid sweep{grid->values, grid->step, grid->sample_rate};
        const uint64_t count = grid->points;
        const auto section_count = static_cast<uint32_t>(sections.dims[0]);
        const array::Shape shape{1, {count}, count};
        const uint64_t size = array::dtype_size(sos->dtype);
        const bool on_gpu = single && options->precision != SM_PRECISION_STRICT && options->execution == SM_EXECUTION_GPU;
        if (options->execution == SM_EXECUTION_GPU && !on_gpu)
            throw Error(SM_ENOTSUP, "the Metal response takes float32 sections in fast or refined precision");
        if (on_gpu) {
            router::decide(context, {"signal.freqz_sos", 0}, *options, SM_FLOAT32, count);
#if defined(SM_ENABLE_METAL)
            check_gpu_range(static_cast<const float*>(sos->data), sections.elements);
            GpuOperationScope operation(context, true);
            gpu::doorbell();
            auto sc = array::load_single(context, *sos, sections);
            auto w = array::allocate(context, count * size), phase = array::allocate(context, count * 2 * size);
            if (!signal::sos_phase(sweep, count, reinterpret_cast<float*>(mutable_data(w.get())),
                                   reinterpret_cast<float*>(mutable_data(phase.get()))))
                throw Error(SM_ENOTSUP, "no native frequency grid in this build");
            auto h = gpu_response(context, sc.get(), section_count, phase.get(), count);
            operation.complete();
            array::publish(frequencies, std::move(w), SM_FLOAT32, shape);
            array::publish(response, std::move(h), SM_COMPLEX64, shape);
            array::report(info, SM_EXECUTION_GPU, SM_COMPLEX64);
#endif
            return;
        }
        auto w = array::allocate(context, count * size), h = array::allocate(context, count * 2 * size);
        const auto run = [&]<class T>(const T* coeff) {
            check_cpu_range(coeff, sections.elements);
            return signal::sos_sweep(coeff, section_count, sweep, count, reinterpret_cast<T*>(mutable_data(w.get())),
                                     reinterpret_cast<T*>(mutable_data(h.get())));
        };
        if (!(single ? run(static_cast<const float*>(sos->data)) : run(static_cast<const double*>(sos->data))))
            throw Error(SM_ENOTSUP, "a non-finite SOS response uses SciPy");
        array::publish(frequencies, std::move(w), sos->dtype, shape);
        array::publish(response, std::move(h), single ? SM_COMPLEX64 : SM_COMPLEX128, shape);
        array::report(info, SM_EXECUTION_CPU, single ? SM_COMPLEX64 : SM_COMPLEX128);
    });
}
