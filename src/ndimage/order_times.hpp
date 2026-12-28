#pragma once
// What the filters that only compare samples take on either engine, for the
// router: minima and maxima, ranks, and grey morphology.
//
// The CPU engines pass the array through the caches once, whatever the number
// of filters in a call, so their time goes by the bytes and grows slowly with
// the windows. The GPU's is a fixed 0.35 to 0.45 ms, the kernel, and the loading
// of the input, which is most of it unless the array lies in device memory
// already. Fitted to arrays of 256^2 to 8192^2 and 64^3 to 300^3 on an M1 Ultra (16
// performance cores, 64-core GPU), where most calls take within a quarter of this.
#include "core/router.hpp"
#include "filters.hpp"
#include "morphology.hpp"

namespace sm::detail::ndimage {
// `resident`: the input lies in device memory (see find_owned).
bool is_resident(sm_context*, const sm_array& input, const array::Shape&);

// Whether one of some samples from all over a floating-point array is a NaN, or a NaN or an infinity.
enum class Special { nan, nonfinite };
bool seems_to_hold(Special, const sm_array& input, uint64_t elements);

// Rectangular windows on minmax_simd.cpp and minmax_tiles.cpp, or the general kernels unless `tiles`.
// `nans`: the array holds a good few.
router::Times rectangle_times(const array::Shape&, uint32_t dtype, const std::vector<std::vector<Pass>>& chains, bool resident,
                              bool tiles, bool nans);
// Any footprint, on dense_simd.cpp, or rank_simd.cpp, and the selection networks of the
// GPU. Those are compiled for the calls they win, which the general kernels rarely do:
// a call waits only if the CPU would take longer than that. `second`: of a composite.
struct SelectionTimes : router::Times {
    bool compiling = false; // the GPU takes such calls as soon as the networks are compiled, but not yet
};
SelectionTimes footprint_times(sm_context*, const sm_array& input, const DenseMinMaxPlan&, const DenseMinMaxPlan* second = nullptr);
// Whether the cores are quicker with it than the GPU's general kernels, which take NaNs as they do.
bool cores_beat_general_kernels(sm_context*, const sm_array& input, const DenseMinMaxPlan&, const DenseMinMaxPlan* second = nullptr);
SelectionTimes rank_times(sm_context*, const sm_array& input, const RankPlan&);
} // namespace sm::detail::ndimage
