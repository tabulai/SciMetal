#pragma once
// The linear filters as a short list of stages, each one pass over the array
// (or two at once), for the single-precision engines: the GPU kernels of
// fir.metal and the lanes of filters_cpu_fir.cpp. Both sum the taps in SciPy's
// order with fused multiply-adds, so a program means the same numbers on either.
#include "filters.hpp"
#include "fir_kernels.h"

#include <vector>

namespace sm::detail::ndimage::fir {
constexpr int source_slot = 0, result_slot = 1, first_temporary = 2;
constexpr uint32_t max_temporaries = 4;

struct Stage {
    uint32_t form = SM_FIR_FORM_ONE;
    const Pass* f = nullptr;
    const Pass* g = nullptr;                                                // the second filter, if the form has one
    int a = source_slot, b = source_slot, d = result_slot, e = result_slot; // buffer slots
};

// The array as `count` equal rows: runs of its first axis longer than 1.
struct Rows {
    uint64_t count = 1, elements = 0; // elements: per row
    explicit Rows(const array::Shape& shape);
    bool along(const Pass& pass) const noexcept {
        return count > 1 && pass.outer == 1 && pass.length == count && pass.inner == elements;
    }
    bool within(const Pass& pass) const noexcept { return !along(pass) && pass.outer % count == 0; }
};

struct Program {
    std::vector<Stage> stages;
    // The stage that filters along the rows' own axis, the only one to look at
    // other rows (0 if there is none). Stages before it form a plain chain, and
    // no later one writes to their temporaries.
    size_t pivot = 0;
};

// False when the stages cannot express the plan: a min/max pass, a window
// longer than its line, chains that share nothing. The pass along the rows'
// own axis comes first whenever the order does not matter.
bool build(const Plan&, const Rows&, Program&);
bool build(const CompositePlan&, const Rows&, Program&);

uint32_t kind_of(const Pass* pass) noexcept; // SM_NDIMAGE_SYMMETRY_*
inline float weight(const Pass& pass, uint64_t tap) noexcept {
    return static_cast<float>(pass.kind == SM_NDIMAGE_UNIFORM ? 1.0 / static_cast<double>(pass.size) : pass.weights[tap]);
}
// What a sum starts from, kept behind the filter's weights. SciPy's uniform
// filters add to a 0.0 and never return -0.0; a correlation begins with its
// first product, which adding -0.0 leaves as it is.
inline float sum_start(const Pass& pass) noexcept { return pass.kind == SM_NDIMAGE_UNIFORM ? 0.0f : -0.0f; }
} // namespace sm::detail::ndimage::fir
