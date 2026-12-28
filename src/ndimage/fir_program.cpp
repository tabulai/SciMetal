#include "fir_program.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sm::detail::ndimage::fir {
namespace {
bool covers(const Pass& pass) noexcept {
    return (pass.kind == SM_NDIMAGE_CORRELATE || pass.kind == SM_NDIMAGE_UNIFORM) && pass.size <= pass.length;
}

// Whether passes may trade places. A constant other than zero extends every
// pass's input as it is, not filtered. Weights of both signs cancel, and what
// was cancelled first decides between 0.0 and -0.0. And with extreme gains the
// order can decide whether an intermediate result fits float32.
bool commutes(const Pass& pass) noexcept {
    if (pass.mode == SM_NDIMAGE_CONSTANT && !(pass.cval == 0.0)) return false;
    if (pass.kind == SM_NDIMAGE_UNIFORM) return true;
    double gain = 0.0;
    for (uint64_t j = 0; j < pass.size; ++j) {
        if (!(pass.weights[j] >= 0.0)) return false;
        gain += pass.weights[j];
    }
    return gain >= 0x1p-10 && gain <= 0x1p10;
}

bool same_window(const Pass& x, const Pass& y) noexcept {
    return x.size == y.size && x.before == y.before && x.mode == y.mode && x.length == y.length &&
           x.inner == y.inner && x.outer == y.outer && std::memcmp(&x.cval, &y.cval, sizeof(double)) == 0;
}
bool same_filter(const Pass& x, const Pass& y) noexcept {
    return same_window(x, y) && x.kind == y.kind && x.symmetry == y.symmetry &&
           (x.kind != SM_NDIMAGE_CORRELATE || std::memcmp(x.weights, y.weights, x.size * sizeof(double)) == 0);
}
} // namespace

Rows::Rows(const array::Shape& shape) : elements(shape.elements) {
    for (uint32_t axis = 0; axis + 1 < shape.ndim; ++axis)
        if (shape.dims[axis] > 1) {
            if (elements == shape.dims[axis]) break; // one element per row: a single line
            count = shape.dims[axis];
            elements /= count;
            break;
        }
}

uint32_t kind_of(const Pass* pass) noexcept {
    if (!pass || pass->symmetry == Symmetry::none) return SM_NDIMAGE_SYMMETRY_NONE;
    return pass->symmetry == Symmetry::even ? SM_NDIMAGE_SYMMETRY_EVEN : SM_NDIMAGE_SYMMETRY_ODD;
}

bool build(const Plan& plan, const Rows& rows, Program& program) {
    if (!std::all_of(plan.passes.begin(), plan.passes.end(), covers)) return false;
    std::vector<const Pass*> order;
    for (const Pass& pass : plan.passes) order.push_back(&pass);
    if (std::all_of(plan.passes.begin(), plan.passes.end(), commutes))
        std::stable_partition(order.begin(), order.end(), [&](const Pass* pass) { return rows.along(*pass); });
    const auto along = std::find_if(order.begin(), order.end(), [&](const Pass* pass) { return rows.along(*pass); });
    program.pivot = along == order.end() ? 0 : static_cast<size_t>(along - order.begin());
    for (size_t i = 0; i < order.size(); ++i) {
        Stage stage;
        stage.f = order[i];
        if (i > 0) stage.a = stage.b = program.stages[i - 1].d;
        if (i + 1 < order.size()) stage.d = stage.e = first_temporary + static_cast<int>(i % 2 + (i < program.pivot ? 2 : 0));
        program.stages.push_back(stage);
    }
    return true;
}

// Two shapes of composite share work between their chains:
//   one pass per chain, summed (laplace): each stage adds its filter of the
//     source to the sum so far;
//   chain k applies D along axis k and G along every other axis (Gaussian
//     Laplace and gradient magnitude): G * f and D * f travel together.
bool build(const CompositePlan& plan, const Rows& rows, Program& program) {
    const size_t count = plan.chains.size();
    const bool norm = plan.combine_op == SM_NDIMAGE_COMBINE_SQRT_SUM_SQ;
    if (!norm && plan.combine_op != SM_NDIMAGE_COMBINE_SUM) return false;
    for (const auto& chain : plan.chains) {
        if (chain.empty() || !std::all_of(chain.begin(), chain.end(), covers)) return false;
    }
    auto& stages = program.stages;
    constexpr int t0 = first_temporary, t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3;

    if (!norm && std::all_of(plan.chains.begin(), plan.chains.end(), [](const auto& chain) { return chain.size() == 1; })) {
        std::vector<const Pass*> order;
        for (const auto& chain : plan.chains) order.push_back(&chain.front());
        std::stable_partition(order.begin(), order.end(), [&](const Pass* pass) { return rows.along(*pass); });
        for (size_t i = 0; i < count; ++i) {
            Stage stage;
            stage.form = i ? SM_FIR_FORM_ADD : SM_FIR_FORM_ONE;
            stage.f = order[i];
            if (i) stage.b = stages[i - 1].d;
            if (i + 1 < count) stage.d = stage.e = t0 + static_cast<int>(i % 2);
            stages.push_back(stage);
        }
        return true;
    }

    if (count != 2 && count != 3) return false;
    const Pass* smooth[3] = {};
    const Pass* derive[3] = {};
    for (const auto& chain : plan.chains)
        if (chain.size() != count) return false;
    for (size_t axis = 0; axis < count; ++axis) {
        derive[axis] = &plan.chains[axis][axis];
        smooth[axis] = &plan.chains[(axis + 1) % count][axis];
        for (size_t k = 0; k < count; ++k)
            if (k != axis && !same_filter(*smooth[axis], plan.chains[k][axis])) return false;
        if (!same_window(*smooth[axis], *derive[axis])) return false;
        if (smooth[axis]->symmetry == Symmetry::none || derive[axis]->symmetry == Symmetry::none) return false;
    }
    // In 3-D the last filter runs over a sum of two chains, whose extension is
    // then twice the constant: only zero is its own double.
    if (count == 3 && !norm && smooth[2]->mode == SM_NDIMAGE_CONSTANT && !(smooth[2]->cval == 0.0)) return false;
    const uint32_t last = norm ? SM_FIR_FORM_NORM : SM_FIR_FORM_MERGE;
    stages.push_back({SM_FIR_FORM_SPLIT, smooth[0], derive[0], source_slot, source_slot, t0, t1}); // G f, D f
    if (count == 2) {
        stages.push_back({last, smooth[1], derive[1], t1, t0, result_slot, result_slot});
    } else if (!norm) {
        stages.push_back({SM_FIR_FORM_MERGE, smooth[1], derive[1], t1, t0, t2, t2}); // G D f + D G f
        stages.push_back({SM_FIR_FORM_ONE, smooth[1], nullptr, t0, t0, t1, t1});     // G G f
        stages.push_back({last, smooth[2], derive[2], t2, t1, result_slot, result_slot});
    } else {
        stages.push_back({SM_FIR_FORM_SPLIT, smooth[1], derive[1], t0, t0, t2, t3}); // G G f, D G f
        stages.push_back({SM_FIR_FORM_ONE, smooth[1], nullptr, t1, t1, t0, t0});     // G D f
        stages.push_back({SM_FIR_FORM_SQUARES, smooth[2], smooth[2], t0, t3, t1, t1});
        stages.push_back({SM_FIR_FORM_ROOT, derive[2], nullptr, t2, t1, result_slot, result_slot});
    }
    return true;
}
} // namespace sm::detail::ndimage::fir
