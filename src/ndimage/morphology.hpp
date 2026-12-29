#pragma once
// Dense N-D min/max (morphology) and rank/median/percentile filters.
#include "sm_ndimage.h"
#include "core/array.hpp"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace sm::detail::ndimage {

struct MorphTap {
    int64_t coord[SM_MAX_NDIM] = {};
    int64_t linear_offset = 0;
    double struct_offset_f64 = 0.0;
    float struct_offset_f32 = 0.0f;
};

struct MorphTapTable {
    std::vector<MorphTap> taps;
    int64_t interior_lo[SM_MAX_NDIM] = {};
    int64_t interior_hi[SM_MAX_NDIM] = {};
    bool has_interior = false;
    bool all_interior = false;
    bool has_structure = false;
    bool structure_overflow_f32 = false;
    bool structure_non_integral = false;
    double structure_max_abs = 0.0;
};

struct DenseMinMaxPlan {
    array::Shape shape;
    uint32_t in_dtype = 0;
    uint32_t out_dtype = 0;
    bool is_max = false;
    uint32_t mode = 0;
    double cval = 0.0;
    uint32_t fshape[SM_MAX_NDIM] = {};
    int64_t start[SM_MAX_NDIM] = {};
    MorphTapTable taps;
};

struct RankPlan {
    array::Shape shape;
    uint32_t in_dtype = 0;
    uint32_t out_dtype = 0;
    uint32_t rank = 0;
    uint32_t mode = 0;
    double cval = 0.0;
    uint32_t fshape[SM_MAX_NDIM] = {};
    int64_t origins[SM_MAX_NDIM] = {};
    int64_t start[SM_MAX_NDIM] = {};
    bool all_true_footprint = false;
    MorphTapTable taps;
};

// CPU engines (threaded across P-cores, bit-identical to SciPy 1.18.1 arm64). In `loose` calls a zero
// may be of either sign where the window holds both, which SciPy decides by the order of the taps,
// and to the rank filters a NaN is above every number, which SciPy's selection knows no place for.
BufferPtr run_cpu_dense_minmax(sm_context*, const DenseMinMaxPlan&, const void* input, bool loose = false);
BufferPtr run_cpu_rank(sm_context*, const RankPlan&, const void* input, bool loose = false);

// The vectorized rank engine (rank_simd.cpp), and the one for long windows along one axis
// (rank_sliding.cpp). They return false for windows they leave to another.
bool run_cpu_rank_network(const RankPlan&, const void* input, void* output, bool loose);
bool cpu_ranks_by_network(const RankPlan&);
bool run_cpu_rank_sliding(const RankPlan&, const void* input, void* output, bool loose);
// Roughly what a call takes, in nanoseconds: of the network's program, or about that of the scalar
// engine where there is none.
double cpu_rank_time(const RankPlan&);

// Vectorized dense min/max engine (dense_simd.cpp). Returns false for footprints it leaves to the scalar one.
bool run_cpu_dense_rows(const DenseMinMaxPlan&, const void* input, void* output, bool loose);
bool cpu_filters_dense_rows(const DenseMinMaxPlan&);

// Morphology made of two dense filters of the input's dtype. chain: second(first(x)), an opening or
// closing. gradient: first(x) - second(x). laplace: ((first(x) + second(x)) - x) - x. white_tophat:
// x - second(first(x)). black_tophat: second(first(x)) - x. Of bool arrays, top-hats are exclusive-ors.
enum class DenseComposite : uint32_t { chain = 1, gradient, laplace, white_tophat, black_tophat };

// The same in one sweep over the array. Returns false for calls it leaves to separate filters.
bool run_cpu_dense_composite(const DenseMinMaxPlan& first, const DenseMinMaxPlan& second, DenseComposite,
                             const void* input, void* output, bool loose);
// Combines filtered arrays: a = first(x), b = second(x) or second(first(x)). `output` is separate memory.
void combine_dense(uint32_t dtype, DenseComposite, const void* a, const void* b, const void* input, void* output,
                   uint64_t elements);

// Converts n results to the output dtype like SciPy's dense filters, at element `at` of `output`.
void store_dense_row(uint32_t out_dtype, void* output, uint64_t at, const double* values, size_t n) noexcept;

// GPU engines (Metal single precision, one command buffer per call).
bool gpu_supports_dense_minmax(const DenseMinMaxPlan&) noexcept;
bool gpu_supports_rank(const RankPlan&) noexcept;

// 3, 5 or 7 for the square medians that have kernels of their own, otherwise 0.
inline int gpu_median_side(const RankPlan& plan) noexcept {
    const uint32_t side = plan.fshape[0];
    const bool square = plan.shape.ndim == 2 && plan.all_true_footprint && plan.fshape[1] == side;
    return square && (side == 3 || side == 5 || side == 7) && plan.rank == side * side / 2 ? static_cast<int>(side) : 0;
}
// Whether that kernel is as quick as a network, as it is on rows of a few samples. It has no place for NaNs.
inline bool prefers_median_kernel(const RankPlan& plan) noexcept {
    return plan.shape.dims[plan.shape.ndim - 1] < 16 && gpu_median_side(plan);
}

// `finite_only`: arrays with NaNs or infinities are for the CPU, too, unless a network takes them.
// `network_only`: no other kernel is to run.
struct GpuMorphOptions {
    bool allow_cpu_fallback, loose = false, finite_only = false, network_only = false;
};
BufferPtr run_gpu_dense_minmax(sm_context*, const DenseMinMaxPlan&, const sm_array& input,
                               const GpuMorphOptions&, std::string& overflow_reason);
BufferPtr run_gpu_rank(sm_context*, const RankPlan&, const sm_array& input,
                       const GpuMorphOptions&, std::string& overflow_reason);
// Bit-exact strict Metal GPU selection networks (Float64 ulong keys / Float32 int keys).
BufferPtr run_gpu_dense_minmax_strict(sm_context*, const DenseMinMaxPlan&, const sm_array& input);
BufferPtr run_gpu_rank_strict(sm_context*, const RankPlan&, const sm_array& input);
// Whether they have a kernel compiled for the footprint and rank; `patience`: see tile_network_gpu.hpp.
bool gpu_network_ready(const DenseMinMaxPlan&, std::chrono::microseconds patience);
bool gpu_network_ready(const RankPlan&, std::chrono::microseconds patience);

} // namespace sm::detail::ndimage
