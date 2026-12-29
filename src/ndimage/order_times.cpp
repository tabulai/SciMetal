#include "order_times.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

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

bool seems_to_hold(Special special, const sm_array& input, uint64_t elements) {
    constexpr uint64_t blocks = 64, length = 16;
    if (elements < length) return false;
    const auto look = [&]<class T>(const T* samples) {
        const T most = special == Special::nan ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
        bool ordinary = true;
        for (uint64_t i = 0; i < blocks; ++i) {  // at multiples of the golden ratio, modulo 1
            const double part = static_cast<double>(static_cast<uint32_t>(i * 2654435769u)) * 0x1p-32;
            const T* const at = samples + static_cast<uint64_t>(part * static_cast<double>(elements - length));
            for (uint64_t k = 0; k < length; ++k) ordinary &= std::fabs(at[k]) <= most;
        }
        return !ordinary;
    };
    if (input.dtype == SM_FLOAT32) return look(static_cast<const float*>(input.data));
    return input.dtype == SM_FLOAT64 && look(static_cast<const double*>(input.data));
}

router::Times rectangle_times(const array::Shape& shape, uint32_t dtype, const std::vector<std::vector<Pass>>& chains, bool resident,
                              bool tiles, bool nans) {
    int axes = 0;
    bool difference = false; // from the input itself, as in a top-hat
    for (uint32_t d = 0; d < shape.ndim; ++d) axes += shape.dims[d] >= 8;
    for (const auto& chain : chains) difference |= std::all_of(chain.begin(), chain.end(), minmax_identity);
    const bool volume = axes > 2; // with planes between neighbours
    const bool line = shape.dims[shape.ndim - 1] == shape.elements;
    const double bytes = static_cast<double>(array::dtype_size(dtype));
    double cpu = volume ? 6 : line ? 8.5 : 5, gpu = loading(dtype, resident), rows = 0;
    if (difference) cpu += volume ? 24 : 12, gpu += volume ? 8 : 12;
    for (const auto& chain : chains) {
        double passes = 0;
        for (const Pass& given : chain) {
            if (minmax_identity(given)) continue;
            const Pass pass = shortened(given);
            const double window = static_cast<double>(pass.size), most = std::min(window, 128.0);
            ++passes;
            cpu += volume ? 7.3 + 0.24 * window : 4 + (pass.inner == 1 ? 0.045 : 0.175) * window;
            gpu += volume ? 8.5 + 0.3 * most : 4 + 0.19 * most;
            if (!tiles && gpu_minmax_use_vanherk(pass)) gpu += 1500;
            if (pass.inner != 1 || line) continue;
            // The cores begin every row anew, unless it is short enough for many in one go, such as
            // the colours of a pixel. The GPU's kernels want rows of 64 samples or more.
            if (pass.length > 4)
                rows += (static_cast<double>(pass.length) * bytes < 16 ? 5 : 2.4) * (difference ? 2 : 1) * static_cast<double>(shape.elements / pass.length);
            if (pass.length < 48) gpu += 40 + 9 * window;
        }
        // The cores take NaNs out of the samples of every pass, and put some back into its results.
        if (nans) cpu += passes > 1 ? 8 * passes * passes : 12;
    }
    return {nanoseconds(35, shape.elements, cpu * bytes) + rows, nanoseconds(volume ? 400 : 360, shape.elements, gpu)};
}

namespace {
// What the CPU spends on the ends of the rows, `each` nanoseconds for every row that a window takes
// samples from: next to nothing in most arrays, and nearly all of its time where rows are a few
// samples long. Trailing axes that the window leaves alone are not rows but channels (row_layout.hpp).
double row_ends(const array::Shape& shape, const MorphTapTable& table, double fixed, double each) {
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
    return (fixed + each * rows) * static_cast<double>(shape.elements / shape.dims[last]);
}
int long_axes(const array::Shape& shape) {
    return static_cast<int>(std::count_if(shape.dims, shape.dims + shape.ndim, [](uint64_t length) { return length >= 8; }));
}
// Picoseconds per element for the minimum of so many taps by a network of the GPU's.
double network_extreme(const array::Shape& shape, double taps) {
    const double cost = taps * (0.03 + 0.0013 * taps);
    return (long_axes(shape) > 2 ? 20 + 1.3 * cost : cost) + (shape.dims[shape.ndim - 1] < 16 ? 250 : 0);
}
// Picoseconds per element and tap for the GPU's general kernel, which reads the samples of every
// window one by one. Groups of 32 along a row go the long way round if any of them is near an end.
double general_tap(const array::Shape& shape, const MorphTapTable& table) {
    double inside = 1;
    for (uint32_t axis = 0; axis < shape.ndim && !table.taps.empty(); ++axis) {
        const auto [low, high] = std::minmax_element(table.taps.begin(), table.taps.end(), [&](const MorphTap& a, const MorphTap& b) {
            return a.coord[axis] < b.coord[axis];
        });
        const double span = static_cast<double>(high->coord[axis]) - static_cast<double>(low->coord[axis]);
        if (span == 0) continue;
        inside *= 1 - std::min(1.0, (span + (axis + 1 == shape.ndim ? 31 : 0)) / static_cast<double>(shape.dims[axis]));
    }
    return (long_axes(shape) > 2 ? 9 : 3.2) + 45 * (1 - inside) * (1 - inside);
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

// `compiled`: by networks, or else by the general kernels.
static router::Times footprint_estimate(sm_context* context, const sm_array& input, const DenseMinMaxPlan& first,
                                        const DenseMinMaxPlan* second, bool compiled) {
    const uint32_t dtype = first.in_dtype;
    const double bytes = static_cast<double>(array::dtype_size(dtype)), again = bytes == 8 ? 60 : loading(dtype, true);
    double cpu = 6, gpu = 0, fixed = 0, ends = 0;
    for (const DenseMinMaxPlan* plan : {&first, second}) {
        if (!plan) continue;
        ends += row_ends(plan->shape, plan->taps, 2.5, bytes == 1 ? 1.5 : 0.75);
        const double taps = static_cast<double>(plan->taps.taps.size());
        // Heights are added in double precision.
        cpu += plan->taps.has_structure ? (bytes == 8 ? 2 : 32) + 0.9 * taps : 2.1 * std::sqrt(taps);
        gpu += plan == &first ? loading(dtype, is_resident(context, input, first.shape)) : again;
        gpu += compiled && !plan->taps.has_structure ? network_extreme(plan->shape, taps) : general_tap(plan->shape, plan->taps) * taps;
        fixed += 400;
    }
    return {nanoseconds(60, first.shape.elements, cpu * bytes) + ends, nanoseconds(fixed, first.shape.elements, gpu)};
}

bool cores_beat_general_kernels(sm_context* context, const sm_array& input, const DenseMinMaxPlan& first, const DenseMinMaxPlan* second) {
    const router::Times times = footprint_estimate(context, input, first, second, false);
    return times.cpu < times.gpu * router::gpu_advantage;
}

SelectionTimes footprint_times(sm_context* context, const sm_array& input, const DenseMinMaxPlan& first,
                               const DenseMinMaxPlan* second) {
    const bool sums = first.taps.has_structure || (second && second->taps.has_structure);
    if (sums && !array::is_float(first.in_dtype)) return {{0, 1}}; // the GPU could wrap around elsewhere than the CPU
    return with_networks([&](bool compiled) { return footprint_estimate(context, input, first, second, compiled); },
        [&](std::chrono::microseconds patience) {
            return sums || (gpu_network_ready(first, patience) && (!second || gpu_network_ready(*second, patience)));
        });
}

SelectionTimes rank_times(sm_context* context, const sm_array& input, const RankPlan& plan) {
    const double taps = static_cast<double>(plan.taps.taps.size());
    const bool own = prefers_median_kernel(plan);
    double cpu = cpu_rank_time(plan) + row_ends(plan.shape, plan.taps, 0, 2.2);
    // Both engines select the same samples, whichever has time for it, unless the GPU has to round them first.
    if (!own && (plan.in_dtype == SM_FLOAT32 || array::is_small_int(plan.in_dtype))) cpu *= parallel::Crowding::factor();
    // The kernels take the input in as it arrives, which hides some of the loading.
    const double bytes = static_cast<double>(array::dtype_size(plan.in_dtype));
    const double load = bytes == 8 ? 40 : is_resident(context, input, plan.shape) ? bytes : 13 + 2.2 * bytes;
    const auto estimate = [&](bool compiled) {
        const int side = compiled ? 0 : gpu_median_side(plan);
        const double kernel = compiled ? 0.9 * taps : side == 3 ? 5 : side == 5 ? 35 : side == 7 ? 130 : 45 * taps;
        return router::Times{cpu, nanoseconds(430, plan.shape.elements, load + kernel)};
    };
    if (own) return {estimate(false)};
    return with_networks(estimate, [&](std::chrono::microseconds patience) { return gpu_network_ready(plan, patience); });
}
} // namespace sm::detail::ndimage
