// scipy.signal.savgol_filter along contiguous lines.
#include "savgol_lines.hpp"

#include "core/array.hpp"
#include "sm_signal.h"

#include <cfloat>
#include <cmath>
#include <utility>

namespace sm::detail {
namespace {
constexpr uint64_t longest_window = 4096;
// From this much work (elements times tap pairs) AUTO filters in single
// precision when the accuracy guards pass. Below it results keep SciPy's bits.
constexpr uint64_t single_work_f32 = uint64_t{16} << 20;
constexpr uint64_t single_work_f64 = uint64_t{32} << 20;

// Whether weights mirror each other within `slack`, as they are or negated.
ndimage::Symmetry symmetry(const double* w, size_t n, double slack) {
    const auto mirrors = [&](double sign) {
        for (size_t j = 0; j < n / 2; ++j)
            if (!(std::fabs(w[n - 1 - j] - sign * w[j]) <= slack)) return false;
        return true;
    };
    return mirrors(1.0) ? ndimage::Symmetry::even : mirrors(-1.0) ? ndimage::Symmetry::odd : ndimage::Symmetry::none;
}
} // namespace
} // namespace sm::detail

using namespace sm::detail;

sm_status sm_signal_savgol_filter(sm_context* context, const sm_array* in, const sm_savgol_plan* plan,
                                  const sm_route_options* options, sm_array_result* out, sm_route_info* info) {
    return api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null Savitzky-Golay output");
        array::check_route_info(info);
        array::check_options(options);
        const auto shape = array::checked_shape(in);
        if (!plan || plan->struct_size < sizeof(sm_savgol_plan) || plan->abi_version != SM_SIGNAL_ABI_VERSION ||
            !plan->weights || plan->window == 0 || plan->mode > SM_NDIMAGE_CONSTANT || !plan->left != !plan->right)
            throw Error(SM_EINVAL, "invalid Savitzky-Golay plan");
        if ((in->dtype != SM_FLOAT32 && in->dtype != SM_FLOAT64) || shape.ndim == 0 || shape.elements == 0)
            throw Error(SM_ENOTSUP, "unsupported Savitzky-Golay dtype or dimensions");
        const uint64_t length = shape.dims[shape.ndim - 1];
        if (plan->window > longest_window || length < signal::savgol_shortest_line(plan->window))
            throw Error(SM_ENOTSUP, "lines are short relative to the window");
        if (options->execution == SM_EXECUTION_GPU)
            throw Error(SM_ENOTSUP, "the Metal engine filters through the ndimage family");

        signal::SavgolFilter filter;
        filter.window = plan->window;
        filter.weights = plan->weights;
        filter.before = (plan->window - 1) / 2; // scipy.ndimage.convolve1d puts the centre of an even window there
        filter.left = plan->left;
        filter.right = plan->right;
        filter.mode = plan->mode;
        filter.cval = plan->cval;
        const uint64_t size = array::dtype_size(in->dtype);
        auto buffer = array::allocate(context, shape.elements * size);
        const uint64_t lines = shape.elements / length;
        const auto run = [&](auto&& filter_with) {
            return in->dtype == SM_FLOAT32
                       ? filter_with(static_cast<const float*>(in->data), reinterpret_cast<float*>(mutable_data(buffer.get())))
                       : filter_with(static_cast<const double*>(in->data), reinterpret_cast<double*>(mutable_data(buffer.get())));
        };

        double largest = 0.0;
        for (size_t j = 0; j < filter.window; ++j) largest = std::fmax(largest, std::fabs(filter.weights[j]));
        const uint64_t steps = filter.window % 2 ? filter.window / 2 + 1 : filter.window;
        const uint64_t single_work = in->dtype == SM_FLOAT32 ? single_work_f32 : single_work_f64;
        bool single = options->execution == SM_EXECUTION_AUTO && options->precision != SM_PRECISION_STRICT &&
                      shape.elements >= (single_work + steps - 1) / steps;
        if (single) {
            // Differences this small vanish in the rounding of the weights.
            filter.symmetry = symmetry(filter.weights, filter.window, 1e-12 * largest);
            single = run([&](const auto* x, auto* y) { return signal::savgol_single(filter, x, y, lines, length); });
        }
        if (!single) {
            // NI_Correlate1D folds odd windows that mirror to within DBL_EPSILON.
            filter.symmetry = filter.window % 2 ? symmetry(filter.weights, filter.window, DBL_EPSILON) : ndimage::Symmetry::none;
            if (!run([&](const auto* x, auto* y) { return signal::savgol_exact(filter, x, y, lines, length); }))
                throw Error(SM_ENOTSUP, "non-finite edge fits use SciPy");
        }
        array::publish(out, std::move(buffer), in->dtype, shape);
        array::report(info, SM_EXECUTION_CPU, single ? SM_FLOAT32 : SM_FLOAT64);
    });
}
