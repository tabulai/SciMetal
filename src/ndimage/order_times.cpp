#include "order_times.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace sm::detail::ndimage {
namespace {
// Picoseconds per element for the GPU to load an input, by the bytes of its type.
// Those of 8 have to be narrowed, wherever they lie.
double loading(uint32_t dtype, bool resident) {
    switch (array::dtype_size(dtype)) {
    case 1: return resident ? 0 : 4;
    case 2: return resident ? 4 : 14;
    case 4: return resident ? 12 : 42;
    default: return 60;
    }
}
double nanoseconds(double fixed_us, uint64_t elements, double picoseconds) {
    return fixed_us * 1e3 + static_cast<double>(elements) * picoseconds * 1e-3;
}
} // namespace

bool is_resident(sm_context* context, const sm_array& input, const array::Shape& shape) {
    return shape.elements && find_owned(context, input.data, shape.elements * array::dtype_size(input.dtype));
}

router::Times rectangle_times(uint64_t elements, uint32_t dtype, const std::vector<std::vector<Pass>>& chains, bool resident) {
    double cpu = 5, gpu = loading(dtype, resident);
    for (const auto& chain : chains) {
        const bool original = std::all_of(chain.begin(), chain.end(), minmax_identity); // the input itself, as in a top-hat
        if (original) cpu += 12, gpu += 12;
        for (const Pass& pass : chain) {
            if (minmax_identity(pass)) continue;
            const double window = static_cast<double>(pass.size);
            cpu += 4 + (pass.inner == 1 ? 0.045 : 0.175) * window;
            gpu += 4 + 0.19 * std::min(window, 128.0);
        }
    }
    return {nanoseconds(35, elements, cpu * static_cast<double>(array::dtype_size(dtype))), nanoseconds(360, elements, gpu)};
}

namespace {
constexpr double compilation = 400e6; // the longest that a network usually takes

// `estimate(compiled)` gives the times, `ready(patience)` whether the networks are compiled.
SelectionTimes with_networks(auto&& estimate, auto&& ready) {
    const router::Times hoped = estimate(true);
    if (!(hoped.gpu * router::gpu_advantage < hoped.cpu)) return {hoped};
    const double spare = std::clamp(hoped.cpu - hoped.gpu - compilation, 0.0, 60e9);
    if (ready(std::chrono::microseconds(static_cast<int64_t>(spare * 1e-3)))) return {hoped};
    return {estimate(false), true};
}
} // namespace

SelectionTimes footprint_times(sm_context* context, const sm_array& input, const DenseMinMaxPlan& first,
                               const DenseMinMaxPlan* second) {
    const uint32_t dtype = first.in_dtype;
    const double bytes = static_cast<double>(array::dtype_size(dtype)), again = bytes == 8 ? 60 : loading(dtype, true);
    const double load = loading(dtype, is_resident(context, input, first.shape));
    const bool sums = first.taps.has_structure || (second && second->taps.has_structure);
    if (sums && !array::is_float(dtype)) return {{0, 1}}; // the GPU could wrap around elsewhere than the CPU
    return with_networks(
        [&](bool compiled) {
            double cpu = 6, gpu = 0, fixed = 0;
            for (const DenseMinMaxPlan* plan : {&first, second}) {
                if (!plan) continue;
                const double taps = static_cast<double>(plan->taps.taps.size());
                cpu += plan->taps.has_structure ? 2 + 0.9 * taps : 2.1 * std::sqrt(taps);
                gpu += (plan == &first ? load : again) + (plan->taps.has_structure ? 3 * taps : (compiled ? 0.45 : 1.5) * taps);
                fixed += 400;
            }
            return router::Times{nanoseconds(60, first.shape.elements, cpu * bytes), nanoseconds(fixed, first.shape.elements, gpu)};
        },
        [&](std::chrono::microseconds patience) {
            return sums || (gpu_network_ready(first, patience) && (!second || gpu_network_ready(*second, patience)));
        });
}

SelectionTimes rank_times(sm_context* context, const sm_array& input, const RankPlan& plan) {
    const double taps = static_cast<double>(plan.taps.taps.size()), cpu = cpu_rank_time(plan);
    // The kernels take the input in as it arrives, which hides some of the loading.
    const double bytes = static_cast<double>(array::dtype_size(plan.in_dtype));
    const double load = bytes == 8 ? 40 : is_resident(context, input, plan.shape) ? bytes : 13 + 2.2 * bytes;
    return with_networks(
        [&](bool compiled) {
            const int side = compiled ? 0 : gpu_median_side(plan);
            const double kernel = compiled ? 0.9 * taps : side == 3 ? 5 : side == 5 ? 35 : side == 7 ? 130 : 45 * taps;
            return router::Times{cpu, nanoseconds(430, plan.shape.elements, load + kernel)};
        },
        [&](std::chrono::microseconds patience) { return gpu_network_ready(plan, patience); });
}
} // namespace sm::detail::ndimage
