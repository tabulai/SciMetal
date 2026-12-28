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

router::Times rectangle_times(const array::Shape& shape, uint32_t dtype, const std::vector<std::vector<Pass>>& chains, bool resident) {
    int axes = 0;
    for (uint32_t d = 0; d < shape.ndim; ++d) axes += shape.dims[d] >= 8;
    const bool volume = axes > 2; // with planes between neighbours
    double cpu = volume ? 6 : 5, gpu = loading(dtype, resident), overhanging = 0;
    for (const auto& chain : chains) {
        const bool original = std::all_of(chain.begin(), chain.end(), minmax_identity); // the input itself, as in a top-hat
        if (original) cpu += volume ? 24 : 12, gpu += volume ? 8 : 12;
        for (const Pass& given : chain) {
            if (minmax_identity(given)) continue;
            const Pass pass = shortened(given);
            const double window = static_cast<double>(pass.size), most = std::min(window, 128.0);
            cpu += volume ? 7.3 + 0.24 * window : 4 + (pass.inner == 1 ? 0.045 : 0.175) * window;
            gpu += volume ? 8.5 + 0.3 * most : 4 + 0.19 * most;
            // The colours of an image, say, under a window that is wider than there are any.
            if (pass.length < 16 && pass.size > pass.length) overhanging += 2.4 * static_cast<double>(shape.elements / pass.length);
        }
    }
    return {nanoseconds(35, shape.elements, cpu * static_cast<double>(array::dtype_size(dtype))) + overhanging,
            nanoseconds(volume ? 400 : 360, shape.elements, gpu)};
}

namespace {
// What the CPU spends on the ends of the rows, for each row that a window takes samples from:
// next to nothing in most arrays, and nearly all of its time where rows are a few samples long.
// Trailing axes that the window leaves alone are not rows but channels (row_layout.hpp).
double row_ends(const array::Shape& shape, const MorphTapTable& table) {
    if (!shape.elements) return 0;
    uint32_t last = shape.ndim - 1;
    const auto still = [&](uint32_t axis) {
        return std::all_of(table.taps.begin(), table.taps.end(), [&](const MorphTap& tap) { return tap.coord[axis] == 0; });
    };
    while (last > 0 && still(last)) --last;
    if (last == 0) return 0;
    double rows = 1;
    for (size_t k = 1; k < table.taps.size(); ++k)
        rows += !std::equal(table.taps[k].coord, table.taps[k].coord + last, table.taps[k - 1].coord);
    return 2.2 * rows * static_cast<double>(shape.elements / shape.dims[last]);
}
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
            double cpu = 6, gpu = 0, fixed = 0, ends = 0;
            for (const DenseMinMaxPlan* plan : {&first, second}) {
                if (!plan) continue;
                ends += row_ends(plan->shape, plan->taps);
                const double taps = static_cast<double>(plan->taps.taps.size());
                cpu += plan->taps.has_structure ? 2 + 0.9 * taps : 2.1 * std::sqrt(taps);
                gpu += (plan == &first ? load : again) + (plan->taps.has_structure ? 3 * taps : (compiled ? 0.45 : 1.5) * taps);
                fixed += 400;
            }
            return router::Times{nanoseconds(60, first.shape.elements, cpu * bytes) + ends, nanoseconds(fixed, first.shape.elements, gpu)};
        },
        [&](std::chrono::microseconds patience) {
            return sums || (gpu_network_ready(first, patience) && (!second || gpu_network_ready(*second, patience)));
        });
}

SelectionTimes rank_times(sm_context* context, const sm_array& input, const RankPlan& plan) {
    const double taps = static_cast<double>(plan.taps.taps.size()), cpu = cpu_rank_time(plan) + row_ends(plan.shape, plan.taps);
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
