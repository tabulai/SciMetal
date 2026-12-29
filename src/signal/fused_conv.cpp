// What the two engines of fused_conv.hpp share.
#include "fused_conv.hpp"

#include <cstdlib>
#include <cstring>

namespace sm::detail::signal::fused {

int64_t ceil_div(int64_t a, int64_t b) { return a >= 0 ? (a + b - 1) / b : -(-a / b); }
int64_t floor_div(int64_t a, int64_t b) { return -ceil_div(-a, b); }

Only only_engine() {
    static const Only only = [] {
        const char* value = std::getenv("SCIMETAL_FUSED_CONV");
        if (value && !std::strcmp(value, "cpu")) return Only::cpu;
        return value && !std::strcmp(value, "gpu") ? Only::gpu : Only::neither;
    }();
    return only;
}

std::optional<Problem> describe(const sm_array& in1, const sm_array& in2, const FftConvPlan& plan) {
    Problem p;
    p.complex = array::is_complex(in1.dtype);
    if (p.complex != array::is_complex(in2.dtype)) return {};
    uint32_t axes[2] = {}, count = 0;
    for (uint32_t d = 0; d < plan.ndim; ++d) {
        if (plan.s1.dims[d] == 1 && plan.s2.dims[d] == 1) continue;
        if (!(plan.axis_mask & (1u << d)) || count == 2) return {};
        axes[count++] = d;
    }
    if (!count) return {};
    const auto axis = [&](uint32_t d) {
        return Axis{static_cast<int64_t>(plan.s1.dims[d]), static_cast<int64_t>(plan.s2.dims[d]),
                    static_cast<int64_t>(plan.crop_start[d]), static_cast<int64_t>(plan.out_shape.dims[d])};
    };
    p.in1 = &in1;
    p.in2 = &in2;
    p.s1 = plan.s1;
    p.s2 = plan.s2;
    p.cols = axis(axes[count - 1]);
    if (count == 2) p.rows = axis(axes[0]);
    p.plane = count == 2;
    p.wide = array::is_double(plan.out_dtype);
    p.reverse2 = plan.correlate;
    p.reverse_out = plan.correlate && plan.swapped;
    constexpr int64_t longest = int64_t{1} << 30; // sample indices and distances are 32-bit integers
    for (const Axis* a : {&p.rows, &p.cols})
        if (a->n1 > longest || a->n2 > longest || a->full() > longest) return {};
    // Overlap-save cuts the first input into blocks: let that be the larger one.
    // With r = reversed and conjugated, in1 * r(in2) = r(in2 * r(in1)).
    if (p.s1.elements < p.s2.elements) {
        std::swap(p.in1, p.in2);
        std::swap(p.s1, p.s2);
        for (Axis* a : {&p.rows, &p.cols}) {
            std::swap(a->n1, a->n2);
            if (p.reverse2) a->crop = a->full() - a->crop - a->out;
        }
        if (p.reverse2) p.reverse_out = !p.reverse_out;
    }
    return p;
}

bool in_range(const Problem& p, double peak1, double peak2) {
    const double sum1 = 2.0 * peak1 * static_cast<double>(p.s1.elements), sum2 = 2.0 * peak2 * static_cast<double>(p.s2.elements);
    if (!(sum1 < 0x1p96 && sum2 < 0x1p96)) return false; // also next to zeros, which an infinity would make NaNs
    if (peak1 == 0.0 || peak2 == 0.0) return true;
    const double points = 2.0 * static_cast<double>(p.rows.full()) * static_cast<double>(p.cols.full()) + 8192.0;
    return 2.0 * sum1 * sum2 * points < 0x1p120 && peak1 > 0x1p-60 && peak2 > 0x1p-60 && peak1 * peak2 > 0x1p-80;
}

bool in_range_double(const Problem& p, double peak1, double peak2) {
    const double sum1 = 2.0 * peak1 * static_cast<double>(p.s1.elements), sum2 = 2.0 * peak2 * static_cast<double>(p.s2.elements);
    if (!(sum1 < 0x1p900 && sum2 < 0x1p900)) return false;
    if (peak1 == 0.0 || peak2 == 0.0) return true;
    const double points = 2.0 * static_cast<double>(p.rows.full()) * static_cast<double>(p.cols.full()) + 8192.0;
    return 2.0 * sum1 * sum2 * points < 0x1p1000 && peak1 > 0x1p-450 && peak2 > 0x1p-450 && peak1 * peak2 > 0x1p-900;
}

} // namespace sm::detail::signal::fused
