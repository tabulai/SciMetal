#include "linear_times.hpp"

#include <algorithm>
#include <cmath>

namespace sm::detail::ndimage {
namespace {
// Bytes per element.
struct Widths {
    explicit Widths(const LinearPlan& plan)
        : in(static_cast<double>(array::dtype_size(plan.in_dtype))), out(static_cast<double>(array::dtype_size(plan.out_dtype))),
          mean(std::clamp((in + out) / 2, 4.0, 8.0)) {}
    double in, out, mean;
};
// Picoseconds per element, for 16 lanes, in rows of `row` elements.
double exact_cost(const LinearPlan& plan, const Pass& pass, double width, uint64_t row) {
    const double taps = static_cast<double>(pass.size), outgrown = pass.inner >= 16384 ? 20 : 0; // long rows outgrow the caches
    if (pass.kind == SM_NDIMAGE_UNIFORM) {
        // A running sum: every step waits for the one before, so that a single line
        // is the work of one lane, at a nanosecond per element. Many go side by side,
        // columns by 16 to a lane.
        const uint64_t lines = plan.shape.elements / pass.length;
        if (pass.inner == 1)
            return lines >= 64 ? (45 + 140 / static_cast<double>(pass.length)) * (1 + 0.025 * (width - 4))
                               : 1010 / static_cast<double>(std::min<uint64_t>(lines, 16));
        const double lanes = static_cast<double>(std::clamp<uint64_t>(pass.outer * std::max<uint64_t>(pass.inner / 16, 1), 1, 16));
        return (50 + 330 / lanes) * (array::dtype_size(plan.in_dtype) < 4 ? 1.6 : 1) + (width - 4) * (lanes > 1 ? 15 : -20) + outgrown;
    }
    double cost = pass.symmetry == Symmetry::none ? 22 + 2.8 * taps : 22 + 6.3 * std::floor(taps / 2 + 1); // mirrored samples are added first
    if (pass.inner > 1) cost += (width - 4) * 2.5 + outgrown;
    if (row < 48) cost *= (width > 6 ? 1.75 : 1.4) * (row > 16 && row % 16 ? 1.3 : 1); // rows are mostly ends
    return cost;
}

// Filters along the axes of a volume or of an image with its colours, whose
// long strides or short rows cost both engines more.
bool is_volume(const LinearPlan& plan) {
    int axes = 0;
    for (uint32_t d = 0; d < plan.shape.ndim; ++d) axes += plan.shape.dims[d] > 1;
    if (axes <= 2) return false;
    // Two passes along the last two axes filter images, however many there are.
    const uint64_t row = plan.shape.dims[plan.shape.ndim - 1];
    return !std::all_of(plan.chains.begin(), plan.chains.end(), [&](const std::vector<Pass>& chain) {
        return chain.size() == 2 && std::all_of(chain.begin(), chain.end(), [&](const Pass& pass) { return pass.inner == 1 || pass.inner == row; });
    });
}

// Three passes or more along the axes of a volume.
struct Volume {
    explicit Volume(const LinearPlan& plan)
        : elements(static_cast<double>(plan.shape.elements)), first(static_cast<double>(plan.shape.dims[0])),
          row(static_cast<double>(plan.shape.dims[plan.shape.ndim - 1])), chains(static_cast<double>(plan.chains.size())),
          wide((Widths(plan).mean - 4) / 4) {
        for (const auto& chain : plan.chains)
            for (const Pass& pass : chain) passes += 1, taps += static_cast<double>(pass.size);
        many = passes >= 3 && is_volume(plan);
    }
    double elements, first, row, chains;
    double wide; // 0 for single precision to 1 for double
    double passes = 0, taps = 0;
    bool many;
};
double exact_time(const LinearPlan& plan, const Volume& volume) {
    double cost = (volume.chains - 1) * (15.8 + 16.5 * volume.wide);
    for (const auto& chain : plan.chains) {
        for (const Pass& pass : chain) {
            // Short lines are mostly ends.
            const double taps = static_cast<double>(pass.size), length = static_cast<double>(pass.length);
            const double sums = pass.symmetry == Symmetry::none ? taps / 2 : std::floor(taps / 2 + 1);
            cost += pass.kind == SM_NDIMAGE_UNIFORM
                        ? (43.6 + 13.3 * volume.wide) * (1 + 0.7 * std::min(taps / length, 4.0))
                        : (21.9 + 6.1 * sums + 16.2 * volume.wide) * (1 + 2.4 / length) * (volume.row <= 64 ? 1.22 : 1.0);
        }
    }
    return 41e3 + volume.elements * 1e-3 * cost;
}
bool blocks_pay(const Volume& v) {
    if (!v.many) return v.row >= 48; // blocks of short rows are mostly margins
    const bool colours = v.row < 32;
    if (v.chains > 1 && v.passes > v.chains) return !colours && v.first >= 32;
    if (v.chains > 1) return v.elements > 14e6 && v.first >= 64;
    return !colours && v.first >= 64 && ((v.taps >= 27 && v.elements > 12e6) || (v.taps >= 15 && v.elements > 40e6));
}
double single_time(const Volume& v, bool blocks) {
    const double n = v.elements * 1e-3;
    if (blocks)
        return 629e3 + n * (29.7 + 5.5 * v.passes + 0.83 * v.taps + 22.8 * v.wide + 16.8 * (v.chains - 1) + (v.first < 128 ? 12 : 0));
    return 165e3 + 92e3 * v.passes +
           n * (37.4 + 9.4 * v.passes + 1.05 * v.taps + 25.1 * v.wide + 23.2 * (v.chains - 1) + (v.first < 32 ? 11.7 : 0) + (v.row < 32 ? 5.8 : 0));
}
} // namespace

bool blocks_pay(const LinearPlan& plan) { return blocks_pay(Volume(plan)); }

double exact_time(const LinearPlan& plan) {
    const Widths width(plan);
    if (const Volume volume(plan); volume.many) return exact_time(plan, volume);
    if (is_volume(plan)) {
        double cost = 0;
        for (const auto& chain : plan.chains) {
            for (const Pass& pass : chain) {
                const double taps = static_cast<double>(pass.size);
                if (pass.inner >= 65536) cost += 20; // neighbouring planes outgrow the caches
                const double sums = pass.symmetry == Symmetry::none ? taps / 2 : std::floor(taps / 2 + 1);
                cost += pass.kind == SM_NDIMAGE_UNIFORM ? 40 + 4 * (width.mean - 4)
                                                        : 18 + 7.5 * sums + (1.5 + 0.3 * sums) * (width.mean - 4);
            }
        }
        return 60e3 + static_cast<double>(plan.shape.elements) * 1e-3 * cost;
    }
    double cost = 15.0 * static_cast<double>(plan.chains.size() - 1);
    for (const auto& chain : plan.chains)
        for (const Pass& pass : chain) cost += exact_cost(plan, pass, width.mean, plan.shape.dims[plan.shape.ndim - 1]);
    return 25e3 + static_cast<double>(plan.shape.elements) * 1e-3 * std::max(cost, 3.9 * (width.in + width.out));
}

double single_time(const LinearPlan& plan, bool covered, bool resident) {
    if (const Volume volume(plan); volume.many) return single_time(volume, blocks_pay(volume));
    const auto [in, out, wide] = Widths(plan);
    double passes = 0, taps = 0, lanes = 10.0 * static_cast<double>(plan.chains.size()), kernel = 0;
    for (const auto& chain : plan.chains) {
        for (const Pass& pass : chain) {
            const double window = static_cast<double>(pass.size);
            passes += 1;
            taps += window;
            lanes += 16 + 2.1 * window;
            if (pass.inner == 1) lanes += (&pass == chain.data() ? 12e3 : 4e3) / static_cast<double>(pass.length); // the ends of the rows
            kernel += 1.3 * (12 + 0.95 * std::max(window, 9.0));
        }
    }
    const double n = static_cast<double>(plan.shape.elements) * 1e-3; // picoseconds to nanoseconds
    if (!covered) {
        const double load = in == 8 ? 60 : in == 4 ? (resident ? 12 : 42) : resident ? 5 : 20;
        const bool narrow = plan.shape.dims[plan.shape.ndim - 1] < 64;
        return (narrow ? 400e3 : 360e3) + (narrow ? 1.45 : 1) * n * (load + 11 * passes + 0.65 * taps);
    }
    if (is_volume(plan)) return 500e3 + n * (51 + 5.2 * passes + 0.76 * taps + 6.8 * (wide - 4)); // all on the GPU
    // The best division, as filters_gpu_fir.cpp makes it. The GPU starts 0.7 ms late.
    constexpr double late = 700e3;
    lanes += 11 * (wide - 4);
    const double copy = in == 8 ? 48 : 31, part = std::clamp((lanes - late / n) / (kernel + lanes - copy), 0.0, 1.0);
    const double divided = std::min(n * lanes, late + n * kernel * part);
    const double time = 25e3 + std::max(divided, n * std::max(5.0 * (in + out), 40.0)); // at the least the memory traffic
    if (!resident) return time;
    return std::min(time, 350e3 + n * (8 + 0.35 * kernel + (in == 4 ? 0 : in == 8 ? 60 : 28)));
}
} // namespace sm::detail::ndimage
