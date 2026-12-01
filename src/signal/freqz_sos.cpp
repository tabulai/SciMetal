#include "sm_signal.h"
#include "core/array.hpp"
#include "core/router.hpp"
#include <cmath>
#include <cstring>
#if defined(SM_ENABLE_METAL)
#include "runtime/metal_compute.hpp"
#include "signal_kernels.h"
#endif

using namespace sm::detail;

sm_status sm_signal_freqz_sos(sm_context* context, const sm_array* sos, const sm_array* phase,
                              const sm_route_options* options, sm_array_result* out, sm_route_info* info) {
    return api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null SOS response output");
        array::check_route_info(info);
        array::check_options(options);
        const auto sections = array::checked_shape(sos);
        const auto points = array::checked_shape(phase);
        if (sections.ndim != 2 || sections.dims[1] != 6 || points.ndim != 1)
            throw Error(SM_EINVAL, "expected an (N, 6) SOS matrix and one-dimensional phase vector");
        if (sos->dtype != SM_FLOAT32 || phase->dtype != SM_COMPLEX64 || sections.dims[0] == 0 ||
            sections.dims[0] > 128 || points.elements == 0 || points.elements > UINT32_MAX)
            throw Error(SM_ENOTSUP, "unsupported SOS dtype or dimensions");
        if (options->precision == SM_PRECISION_STRICT)
            throw Error(SM_ENOTSUP, "strict SOS response uses SciPy's complex arithmetic");
        if (router::decide(context, {"signal.freqz_sos", 0}, *options, SM_FLOAT32, points.elements).engine
                != SM_EXECUTION_GPU)
            throw Error(SM_ENOTSUP, "SOS response requires a Metal GPU");
#if defined(SM_ENABLE_METAL)
        const auto* coeff = static_cast<const float*>(sos->data);
        for (uint64_t i = 0; i < sections.elements; ++i) {
            const float value = std::abs(coeff[i]);
            if (!std::isfinite(value) || (value != 0 && (value < 0x1p-60f || value > 0x1p60f)))
                throw Error(SM_ENOTSUP, "SOS coefficient outside the GPU's reliable range");
            if (i % 6 == 3 && coeff[i] != 1)
                throw Error(SM_EINVAL, "expected normalized SOS denominator");
        }
        GpuOperationScope operation(context, true);
        auto sc = array::load_single(context, *sos, sections);
        auto ph = array::load_single(context, *phase, points);
        auto response = array::allocate(context, points.elements * 2 * sizeof(float));
        auto flag = array::allocate(context, sizeof(uint32_t));
        std::memset(mutable_data(flag.get()), 0, sizeof(uint32_t));
        SMSignalSOSParams params{static_cast<uint32_t>(points.elements), static_cast<uint32_t>(sections.dims[0])};
        gpu::Batch batch(context);
        batch.dispatch("sm_signal_sos_response", params, {gpu::bind(sc.get(), context), gpu::bind(ph.get(), context),
                       gpu::bind(response.get(), context), gpu::bind(flag.get(), context)},
                       (points.elements + SM_GPU_THREADS - 1) / SM_GPU_THREADS);
        batch.commit_and_wait();
        if (*reinterpret_cast<const uint32_t*>(mutable_data(flag.get())))
            throw Error(SM_ENOTSUP, "ill-conditioned or out-of-range SOS response uses SciPy");
        operation.complete();
        array::publish(out, std::move(response), SM_COMPLEX64, points);
        array::report(info, SM_EXECUTION_GPU, SM_COMPLEX64);
#endif
    });
}
