// scipy.ndimage dense min/max morphology and rank/median/percentile filters:
// argument validation, routing, and C ABI entrypoints.
#include "morphology.hpp"
#include "order_simd.hpp"
#include "order_times.hpp"
#include "morphology_kernels.h"
#if defined(SM_ENABLE_METAL)
#include "minmax_tiles.hpp"
#endif
#include "core/router.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

// Calls from these sizes on are the GPU's by the rules that chose engines before their times were
// known. They stay `loose` on either engine, as it is: see run_cpu_rank. Smaller ones match SciPy's.
constexpr router::Family loose_minmax_family{"ndimage.minmax_filter", uint64_t{10} << 20};
constexpr router::Family loose_rank_family{"ndimage.rank_filter", uint64_t{1} << 18};

bool is_loose(sm_context* context, const router::Family& family, const sm_route_options& route, uint32_t dtype, uint64_t work) {
    return route.execution == SM_EXECUTION_AUTO && array::is_float(dtype) &&
           router::decide(context, family, route, dtype, work).engine == SM_EXECUTION_GPU;
}

// Whether a floating-point array holds a NaN, or a -0.0 if `zeros` count.
bool holds_special(const sm_array& input, uint64_t elements, bool zeros) {
    std::atomic<bool> found{false};
    const auto look = [&]<class T>(const T* samples) {
        parallel::parallel_for(elements, uint64_t{1} << 16, [&](unsigned, uint64_t begin, uint64_t end) {
            if (found.load(std::memory_order_relaxed)) return;
            const size_t n = static_cast<size_t>(end - begin);
            if (simd::has_nan(samples + begin, n) || (zeros && simd::has_negative_zero(samples + begin, n))) found.store(true, std::memory_order_relaxed);
        });
    };
    if (input.dtype == SM_FLOAT32) look(static_cast<const float*>(input.data));
    if (input.dtype == SM_FLOAT64) look(static_cast<const double*>(input.data));
    return found.load();
}

constexpr uint64_t gpu_max_morph_work = uint64_t{1} << 37;
constexpr double float32_overflow_threshold = 0x1.ffffffp127;

uint32_t resolve_morph_out_dtype(uint32_t in_dtype, uint32_t requested) {
    if (requested == 0) return in_dtype;
    (void)array::dtype_size(requested);
    if (!array::is_real(requested))
        throw Error(SM_ENOTSUP, "ndimage morphology/rank filters require a real output dtype");
    return requested;
}

MorphTapTable build_morph_taps(const array::Shape& shape, const uint32_t fshape[SM_MAX_NDIM],
                               const int64_t start[SM_MAX_NDIM], const uint8_t* footprint,
                               const double* structure, uint32_t mode, bool& all_true_out) {
    const uint32_t ndim = shape.ndim;
    uint64_t in_strides[SM_MAX_NDIM] = {};
    in_strides[ndim - 1] = 1;
    for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d) {
        in_strides[d] = in_strides[d + 1] * shape.dims[d + 1];
    }

    uint64_t total_f = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        if (sm_checked_mul(total_f, fshape[d], &total_f) != SM_OK)
            throw Error(SM_EOVERFLOW, "footprint element count overflows");
    }

    MorphTapTable table;
    table.has_structure = (structure != nullptr);
    int64_t min_off[SM_MAX_NDIM];
    int64_t max_off[SM_MAX_NDIM];
    for (uint32_t d = 0; d < ndim; ++d) {
        min_off[d] = INT64_MAX;
        max_off[d] = INT64_MIN;
    }

    uint32_t fcoord[SM_MAX_NDIM] = {};
    bool all_true = true;
    for (uint64_t idx = 0; idx < total_f; ++idx) {
        const bool active = footprint ? (footprint[idx] != 0) : true;
        if (!active) {
            all_true = false;
        } else {
            MorphTap tap;
            int64_t lin = 0;
            for (uint32_t d = 0; d < ndim; ++d) {
                // Every nonconstant extension maps a singleton axis to its sole sample.
                // Fold it into the tap offset so thin images retain an interior fast path.
                const int64_t off = (shape.dims[d] == 1 && mode != SM_NDIMAGE_CONSTANT)
                                        ? 0 : static_cast<int64_t>(fcoord[d]) + start[d];
                tap.coord[d] = off;
                lin += off * static_cast<int64_t>(in_strides[d]);
                if (off < min_off[d]) min_off[d] = off;
                if (off > max_off[d]) max_off[d] = off;
            }
            tap.linear_offset = lin;
            if (structure) {
                const double sv = structure[idx];
                tap.struct_offset_f64 = sv;
                tap.struct_offset_f32 = static_cast<float>(sv);
                if (!std::isfinite(sv) || std::fabs(sv) >= float32_overflow_threshold) {
                    table.structure_overflow_f32 = true;
                } else {
                    table.structure_max_abs = std::max(table.structure_max_abs, std::fabs(sv));
                    if (std::trunc(sv) != sv) table.structure_non_integral = true;
                }
            }
            table.taps.push_back(tap);
        }
        for (int32_t d = static_cast<int32_t>(ndim) - 1; d >= 0; --d) {
            if (++fcoord[d] < fshape[d]) break;
            fcoord[d] = 0;
        }
    }
    if (table.taps.empty()) throw Error(SM_EINVAL, "all-zero footprint is not supported");
    all_true_out = all_true;

    table.has_interior = true;
    table.all_interior = true;
    for (uint32_t d = 0; d < ndim; ++d) {
        const int64_t dim = static_cast<int64_t>(shape.dims[d]);
        const int64_t lo = std::max<int64_t>(0, -min_off[d]);
        const int64_t hi = std::min<int64_t>(dim, dim - max_off[d]);
        table.interior_lo[d] = lo;
        table.interior_hi[d] = hi;
        if (lo >= hi) table.has_interior = false;
        if (lo != 0 || hi != dim) table.all_interior = false;
    }
    return table;
}

bool taps_fit_gpu(const array::Shape& shape, const MorphTapTable& taps) noexcept {
    if (shape.elements > INT32_MAX) return false;
    if (taps.taps.size() > SM_NDIMAGE_MORPH_MAX_TAPS) return false;
    for (uint32_t d = 0; d < shape.ndim; ++d) {
        if (shape.dims[d] > INT32_MAX) return false;
    }
    for (const MorphTap& tap : taps.taps) {
        if (tap.linear_offset < INT32_MIN || tap.linear_offset > INT32_MAX) return false;
        for (uint32_t d = 0; d < shape.ndim; ++d) {
            if (tap.coord[d] < INT32_MIN || tap.coord[d] > INT32_MAX) return false;
        }
    }
    return true;
}

#if defined(SM_ENABLE_METAL)
constexpr uint64_t strict_rect_gpu_min_elements = uint64_t{8} << 20;

std::vector<Pass> build_rect_passes(const array::Shape& shape, const sm_ndimage_minmax_options& opt) {
    if (opt.struct_size != sizeof(sm_ndimage_minmax_options) || opt.abi_version != SM_NDIMAGE_ABI_VERSION)
        throw Error(SM_EINVAL, "minmax filter options size or ABI version mismatch");
    if (opt.reserved0 || opt.reserved[0] || opt.reserved[1])
        throw Error(SM_EINVAL, "minmax filter options reserved fields must be zero");
    if (opt.mode > SM_NDIMAGE_CONSTANT) throw Error(SM_EINVAL, "unknown boundary mode");
    std::vector<Pass> passes;
    passes.reserve(shape.ndim);
    for (uint32_t d = 0; d < shape.ndim; ++d) {
        if (opt.fshape[d] < 1 || opt.fshape[d] > SM_NDIMAGE_MAX_WINDOW)
            throw Error(SM_EINVAL, "footprint extent must be 1 to 2^30");
        const int64_t sz = static_cast<int64_t>(opt.fshape[d]);
        if (opt.origins[d] < -(sz / 2) || opt.origins[d] > (sz - 1) / 2)
            throw Error(SM_EINVAL, "filter origin must satisfy -(size / 2) <= origin <= (size - 1) / 2");
        if (sz <= 1) continue;
        Pass pass;
        pass.kind = opt.is_max ? SM_NDIMAGE_MAXIMUM : SM_NDIMAGE_MINIMUM;
        pass.mode = opt.mode;
        pass.cval = opt.cval;
        pass.size = opt.fshape[d];
        pass.length = shape.dims[d];
        pass.outer = pass.inner = 1;
        for (uint32_t a = 0; a < d; ++a) pass.outer *= shape.dims[a];
        for (uint32_t a = d + 1; a < shape.ndim; ++a) pass.inner *= shape.dims[a];
        pass.before = static_cast<uint64_t>(sz / 2 + opt.origins[d]);
        pass.after = static_cast<uint64_t>(sz - sz / 2 - 1 - opt.origins[d]);
        passes.push_back(pass);
    }
    return passes;
}
#endif

// Validates an array and the options of a dense min/max filter over it.
DenseMinMaxPlan make_dense_minmax_plan(const sm_array* input, const sm_ndimage_minmax_options* minmax_options) {
    if (!minmax_options) throw Error(SM_EINVAL, "null minmax filter options");
    if (minmax_options->struct_size != sizeof(sm_ndimage_minmax_options) ||
        minmax_options->abi_version != SM_NDIMAGE_ABI_VERSION)
        throw Error(SM_EINVAL, "minmax filter options size or ABI version mismatch");
    if (minmax_options->reserved0 || minmax_options->reserved[0] || minmax_options->reserved[1])
        throw Error(SM_EINVAL, "minmax filter options reserved fields must be zero");
    if (minmax_options->mode > SM_NDIMAGE_CONSTANT) throw Error(SM_EINVAL, "unknown boundary mode");
    if (minmax_options->structure &&
        reinterpret_cast<uintptr_t>(minmax_options->structure) % alignof(double) != 0)
        throw Error(SM_EINVAL, "morphology structure is not aligned for double");

    const array::Shape shape = array::checked_shape(input);
    if (!array::is_real(input->dtype))
        throw Error(SM_ENOTSUP, "ndimage morphology filters take real arrays");
    if (shape.elements && reinterpret_cast<uintptr_t>(input->data) % array::dtype_size(input->dtype))
        throw Error(SM_EINVAL, "array data is not aligned to its element size");
    const uint32_t out_dtype = resolve_morph_out_dtype(input->dtype, minmax_options->out_dtype);
    uint64_t out_bytes = 0;
    if (sm_checked_mul(shape.elements, array::dtype_size(out_dtype), &out_bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "output array byte size overflows");

    DenseMinMaxPlan plan;
    plan.shape = shape;
    plan.in_dtype = input->dtype;
    plan.out_dtype = out_dtype;
    plan.is_max = (minmax_options->is_max != 0);
    plan.mode = minmax_options->mode;
    plan.cval = minmax_options->cval;
    for (uint32_t d = 0; d < shape.ndim; ++d) {
        if (minmax_options->fshape[d] < 1 || minmax_options->fshape[d] > SM_NDIMAGE_MAX_WINDOW)
            throw Error(SM_EINVAL, "footprint extent must be 1 to 2^30");
        const int64_t sz = static_cast<int64_t>(minmax_options->fshape[d]);
        if (minmax_options->origins[d] < -(sz / 2) || minmax_options->origins[d] > (sz - 1) / 2)
            throw Error(SM_EINVAL, "filter origin must satisfy -(size / 2) <= origin <= (size - 1) / 2");
        plan.fshape[d] = minmax_options->fshape[d];
        plan.start[d] = -(sz / 2) - minmax_options->origins[d];
    }
    bool all_true = false;
    plan.taps = build_morph_taps(shape, plan.fshape, plan.start, minmax_options->footprint,
                                 minmax_options->structure, plan.mode, all_true);
    return plan;
}

} // namespace

bool gpu_supports_dense_minmax(const DenseMinMaxPlan& plan) noexcept {
    if (!taps_fit_gpu(plan.shape, plan.taps)) return false;
    uint64_t work = 0;
    if (sm_checked_mul(plan.shape.elements, plan.taps.taps.size(), &work) != SM_OK) return false;
    return work <= gpu_max_morph_work;
}

bool gpu_supports_rank(const RankPlan& plan) noexcept {
    if (!taps_fit_gpu(plan.shape, plan.taps)) return false;
    const size_t k = plan.taps.taps.size();
    if (k < 3 || plan.rank == 0 || plan.rank + 1 >= k) return false;
    const uint32_t s = std::min<uint32_t>(plan.rank, static_cast<uint32_t>(k) - 1u - plan.rank) + 2u;
    if (s > SM_NDIMAGE_RANK_MEDIUM_MAX_S) return false;
    uint64_t work = 0;
    if (sm_checked_mul(plan.shape.elements, static_cast<uint64_t>(k) * s, &work) != SM_OK) return false;
    return work <= gpu_max_morph_work;
}

static uint64_t routing_work(const array::Shape& shape, const MorphTapTable& taps) {
    uint64_t work = 0;
    return sm_checked_mul(shape.elements, taps.taps.size(), &work) == SM_OK ? work : UINT64_MAX;
}

// The engine for a call by what `times` expects of both, if there is a choice: floating-point
// arrays that are too small to be `loose` keep their digits, and SciPy's results, on the CPU.
// It is to answer in single precision (see stand_in) while the GPU, which gets such calls from
// then on, is not ready yet: the same call has to give the same bits every time.
static router::Decision decide(sm_context* context, const sm_route_options& route, uint32_t dtype, bool loose, auto&& times) {
#if defined(SM_ENABLE_METAL)
    if (route.execution == SM_EXECUTION_AUTO && (loose || !array::is_float(dtype))) {
        const SelectionTimes expected = times();
        router::Decision decision = router::decide(context, expected, route, dtype);
        decision.compiling = expected.compiling;
        if (expected.compiling && decision.engine == SM_EXECUTION_CPU && array::is_float(dtype) && storage_kind(context) == SM_BUFFER_METAL)
            decision.compute_dtype = SM_FLOAT32, decision.stands_in = true;
        return decision;
    }
#else
    (void)times, (void)loose;
#endif
    return router::decide(context, router::Times{}, route, dtype);
}

#if defined(SM_ENABLE_METAL)
// Whether zeros of both signs may meet in a window, of which engines pick either, or some number is so small
// that the GPU's general kernels take it for a zero. Doubles count as single precision takes them.
template<class T> static bool has_both_zeros(const T* samples, uint64_t elements, uint32_t mode, double cval) {
    using Bits = std::conditional_t<sizeof(T) == 8, uint64_t, uint32_t>;
    constexpr Bits sign = Bits{1} << (8 * sizeof(T) - 1), most = sizeof(T) == 8 ? std::bit_cast<Bits>(T(0x1p-150)) : 0;
    constexpr Bits subnormals = std::bit_cast<Bits>(T(0x1p-126)) - most - 1;
    std::atomic<uint32_t> seen{mode != SM_NDIMAGE_CONSTANT || static_cast<float>(cval) != 0 ? 0u : std::signbit(cval) ? 2u : 1u};
    parallel::parallel_for(elements, uint64_t{1} << 16, [&](unsigned, uint64_t begin, uint64_t end) {
        constexpr uint64_t block = 1 << 14;
        for (uint64_t i = begin; i < end && seen.load(std::memory_order_relaxed) != 3; i += block) {
            Bits plus = 0, minus = 0, tiny = 0;
            for (uint64_t k = i; k < std::min(i + block, end); ++k) {
                const Bits bits = std::bit_cast<Bits>(samples[k]);
                plus |= bits <= most, minus |= Bits(bits - sign) <= most;
                tiny |= Bits((bits & ~sign) - most - 1) < subnormals;
            }
            if (plus | minus | tiny) seen.fetch_or(tiny ? 3 : uint32_t(plus) | uint32_t(minus) << 1, std::memory_order_relaxed);
        }
    });
    return seen.load() == 3;
}

// Whether the general kernels, which serve until the network for a call is compiled, may give other bits than it will.
static bool signs_may_change(const router::Decision& decision, const sm_array& input, uint64_t elements, uint32_t mode, double cval) {
    if (!decision.compiling || decision.engine != SM_EXECUTION_GPU) return false;
    return input.dtype == SM_FLOAT32   ? has_both_zeros(static_cast<const float*>(input.data), elements, mode, cval)
           : input.dtype == SM_FLOAT64 ? has_both_zeros(static_cast<const double*>(input.data), elements, mode, cval)
                                       : false;
}

// What the GPU will give for a call, by `run(plan, samples)` of a CPU engine. Null for
// arrays that the GPU may treat in another way: it orders NaNs (unless `specials`: these
// are the calls whose networks take them), and unless the call is loose zeros of both
// signs, differently, and declines samples that do not fit float32.
template<class Plan> static BufferPtr stand_in(sm_context* context, Plan plan, const sm_array& input, bool loose, bool specials, bool& nonfinite, auto&& run) {
    array::ConvertReport report;
    const BufferPtr samples = array::load_single(context, input, plan.shape, &report);
    nonfinite = report.has_nonfinite;
    if (report.filter_input_range_error() ||
        (!specials && (nonfinite || (plan.mode == SM_NDIMAGE_CONSTANT && !std::isfinite(static_cast<float>(plan.cval))))))
        return nullptr;
    const void* const values = mutable_data(samples.get());
    if (!loose && has_both_zeros(static_cast<const float*>(values), plan.shape.elements, plan.mode, plan.cval)) return nullptr;
    plan.in_dtype = SM_FLOAT32;
    return run(plan, values);
}

// Runs a call in single precision if that has been decided: by `by_gpu()`, or `by_cpu(nonfinite)`, which
// stands in for it, also if `signs_may_change`. Null if the CPU is to take the array as it is, as all with NaNs or infinities if
// `finite_only`: its engines are quicker with them than the GPU's general kernels. Whether they are taken
// here or turned down later must not show in the results.
static BufferPtr run_in_single(const sm_array& input, uint64_t elements, const router::Decision& decision, bool finite_only,
                               bool signs_may_change, uint32_t& engine, auto&& by_gpu, auto&& by_cpu) {
    engine = SM_EXECUTION_CPU;
    if (decision.engine == SM_EXECUTION_CPU && !decision.stands_in) return nullptr;
    if (finite_only && seems_to_hold(Special::nonfinite, input, elements)) return nullptr;
    if (decision.stands_in || signs_may_change) {
        bool nonfinite = false;
        if (BufferPtr result = by_cpu(nonfinite)) return result;
        if (nonfinite && finite_only) return nullptr;
    }
    BufferPtr result = by_gpu();
    if (result) engine = SM_EXECUTION_GPU;
    return result;
}
#endif

#if defined(SM_ENABLE_METAL)
// The same for a rank filter. NaNs rank above every number in loose calls, on the CPU engine and in
// the GPU's networks, but not in its general kernels: until there is a network the CPU takes the array.
static BufferPtr run_rank_in_single(sm_context* context, const RankPlan& plan, const sm_array& input, const router::Decision& decision,
                                    bool allow_fallback, bool loose, uint32_t& engine, std::string& reason) {
    engine = SM_EXECUTION_CPU;
    if (decision.engine == SM_EXECUTION_CPU && !decision.stands_in) return nullptr;
    const bool specials = loose && array::is_float(plan.out_dtype) && cpu_ranks_by_network(plan);
    const auto by_cpu = [&] {
        bool nonfinite = false;
        return stand_in(context, plan, input, loose, specials, nonfinite, [&](const RankPlan& single, const void* samples) {
            return run_cpu_rank(context, single, samples, loose);
        });
    };
    const bool own_kernel = prefers_median_kernel(plan);
    const bool doubtful = specials && ((plan.mode == SM_NDIMAGE_CONSTANT && std::isnan(plan.cval)) ||
                                       ((decision.compiling || own_kernel) && seems_to_hold(Special::nonfinite, input, plan.shape.elements)));
    BufferPtr result;
    if (!doubtful) {
        if (decision.stands_in || signs_may_change(decision, input, plan.shape.elements, plan.mode, plan.cval))
            if ((result = by_cpu())) return result;
        result = run_gpu_rank(context, plan, input, {allow_fallback, loose, specials}, reason);
    }
    // The kernels for medians of short rows leave NaNs to the networks.
    if (!result && specials && own_kernel && gpu_network_ready(plan, std::chrono::microseconds(0)))
        result = run_gpu_rank(context, plan, input, {allow_fallback, loose, specials, /*network_only=*/true}, reason);
    if (result) engine = SM_EXECUTION_GPU;
    else if (specials) result = by_cpu();
    return result;
}
#endif

// Runs a footprint filter as decided; the GPU may turn an array down, and tells why.
static BufferPtr run_dense_minmax(sm_context* context, const DenseMinMaxPlan& plan, const sm_array& input, const router::Decision& decision,
                                  bool allow_fallback, bool loose, uint32_t& engine, uint32_t& compute_dtype, std::string& reason) {
#if defined(SM_ENABLE_METAL)
    const bool finite_only = loose && cpu_filters_dense_rows(plan) && cores_beat_general_kernels(context, input, plan);
    BufferPtr result = run_in_single(input, plan.shape.elements, decision, finite_only,
        signs_may_change(decision, input, plan.shape.elements, plan.mode, plan.cval), engine,
        [&] { return run_gpu_dense_minmax(context, plan, input, {allow_fallback, loose, finite_only}, reason); },
        [&](bool& nonfinite) {
            return stand_in(context, plan, input, loose, /*specials=*/false, nonfinite, [&](const DenseMinMaxPlan& single, const void* samples) {
                return run_cpu_dense_minmax(context, single, samples, loose);
            });
        });
    if (result) {
        compute_dtype = SM_FLOAT32;
        return result;
    }
#else
    (void)allow_fallback, (void)reason;
    if (decision.engine == SM_EXECUTION_GPU) throw Error(SM_ENOTSUP, "GPU execution needs a Metal build");
#endif
    engine = SM_EXECUTION_CPU;
    compute_dtype = input.dtype;
    return run_cpu_dense_minmax(context, plan, input.data, loose);
}

} // namespace sm::detail::ndimage

using sm::detail::Error;

sm_status sm_ndimage_minmax_filter(sm_context* context, const sm_array* input,
                                   const sm_ndimage_minmax_options* minmax_options,
                                   const sm_route_options* options,
                                   sm_array_result* out, sm_route_info* info) {
    namespace array = sm::detail::array;
    namespace ndimage = sm::detail::ndimage;
    namespace router = sm::detail::router;
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(options);
#if defined(SM_ENABLE_METAL)
        if (minmax_options && !minmax_options->footprint && !minmax_options->structure &&
            options->precision == SM_PRECISION_STRICT && options->execution == SM_EXECUTION_AUTO &&
            input && (input->dtype == SM_FLOAT64 || input->dtype == SM_FLOAT32) &&
            (minmax_options->out_dtype == 0 || minmax_options->out_dtype == input->dtype)) {
            const array::Shape shape = array::checked_shape(input);
            if (shape.elements >= ndimage::strict_rect_gpu_min_elements && shape.ndim >= 1 && shape.ndim <= 3 &&
                reinterpret_cast<uintptr_t>(input->data) % array::dtype_size(input->dtype) == 0) {
                ndimage::Plan rect_plan;
                rect_plan.shape = shape;
                rect_plan.dtype = input->dtype;
                rect_plan.out_dtype = input->dtype;
                rect_plan.passes = ndimage::build_rect_passes(shape, *minmax_options);
                if (const auto tiles = ndimage::plan_minmax_tiles(rect_plan)) {
                    if (sm::detail::BufferPtr res = ndimage::run_minmax_tiles_strict(context, *tiles, *input)) {
                        array::publish(out, std::move(res), input->dtype, shape);
                        array::report(info, SM_EXECUTION_GPU, input->dtype, "");
                        return;
                    }
                }
                sm::detail::BufferPtr cpu_res = ndimage::run_cpu(context, rect_plan, input->data, /*like_gpu=*/false);
                array::publish(out, std::move(cpu_res), input->dtype, shape);
                array::report(info, SM_EXECUTION_CPU, SM_FLOAT64, "");
                return;
            }
        }
#endif
        const ndimage::DenseMinMaxPlan plan = ndimage::make_dense_minmax_plan(input, minmax_options);
        const array::Shape& shape = plan.shape;
        const uint32_t out_dtype = plan.out_dtype;

        sm_route_options route = *options;
        if (!ndimage::gpu_supports_dense_minmax(plan)) {
            if (route.execution == SM_EXECUTION_GPU)
                throw Error(SM_ENOTSUP, "the array or footprint is too large for the GPU engine");
            route.execution = SM_EXECUTION_CPU;
        }
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_AUTO)
            route.execution = SM_EXECUTION_CPU;
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_GPU &&
            out_dtype != SM_FLOAT32)
            throw Error(SM_ENOTSUP, "strict precision keeps non-float32 outputs on the CPU");

        const bool loose = ndimage::is_loose(context, ndimage::loose_minmax_family, route, input->dtype, ndimage::routing_work(shape, plan.taps));
        const router::Decision decision =
            ndimage::decide(context, route, input->dtype, loose, [&] { return ndimage::footprint_times(context, *input, plan); });

        sm::detail::BufferPtr result;
        uint32_t engine = SM_EXECUTION_CPU, compute_dtype = input->dtype;
        std::string reason;
        if (!shape.elements) {
            result = array::allocate(context, 0);
        } else {
#if defined(SM_ENABLE_METAL)
            if (options->precision == SM_PRECISION_STRICT && options->execution == SM_EXECUTION_AUTO) {
                result = ndimage::run_gpu_dense_minmax_strict(context, plan, *input);
                if (result) {
                    engine = SM_EXECUTION_GPU;
                    compute_dtype = input->dtype;
                }
            }
#endif
            if (!result)
                result = ndimage::run_dense_minmax(context, plan, *input, decision, options->execution == SM_EXECUTION_AUTO, loose, engine, compute_dtype, reason);
        }
        array::publish(out, std::move(result), out_dtype, shape);
        array::report(info, engine, compute_dtype, reason.c_str());
    });
}

sm_status sm_ndimage_dense_composite_filter(sm_context* context, const sm_array* input,
                                            const sm_ndimage_minmax_options* first_options,
                                            const sm_ndimage_minmax_options* second_options, uint32_t op_code,
                                            const sm_route_options* options, sm_array_result* out, sm_route_info* info) {
    namespace array = sm::detail::array;
    namespace ndimage = sm::detail::ndimage;
    namespace router = sm::detail::router;
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(options);
#if defined(SM_ENABLE_METAL)
        if (first_options && second_options &&
            !first_options->footprint && !first_options->structure &&
            !second_options->footprint && !second_options->structure &&
            options->precision == SM_PRECISION_STRICT && options->execution == SM_EXECUTION_AUTO &&
            input && (input->dtype == SM_FLOAT64 || input->dtype == SM_FLOAT32) &&
            (first_options->out_dtype == 0 || first_options->out_dtype == input->dtype) &&
            (second_options->out_dtype == 0 || second_options->out_dtype == input->dtype)) {
            if (op_code < SM_NDIMAGE_DENSE_CHAIN || op_code > SM_NDIMAGE_DENSE_BLACK_TOPHAT)
                throw Error(SM_EINVAL, "unknown dense composite operation");
            const array::Shape shape = array::checked_shape(input);
            if (shape.elements >= ndimage::strict_rect_gpu_min_elements && shape.ndim >= 1 && shape.ndim <= 3 &&
                reinterpret_cast<uintptr_t>(input->data) % array::dtype_size(input->dtype) == 0) {
                std::vector<ndimage::Pass> p1 = ndimage::build_rect_passes(shape, *first_options);
                std::vector<ndimage::Pass> p2 = ndimage::build_rect_passes(shape, *second_options);
                std::optional<ndimage::TileProgram> tiles;
                const auto op = static_cast<ndimage::DenseComposite>(op_code);
                ndimage::Plan rect_plan;
                ndimage::CompositePlan cplan;
                if (op == ndimage::DenseComposite::chain) {
                    rect_plan.shape = shape;
                    rect_plan.dtype = input->dtype;
                    rect_plan.out_dtype = input->dtype;
                    rect_plan.passes = std::move(p1);
                    rect_plan.passes.insert(rect_plan.passes.end(), p2.begin(), p2.end());
                    tiles = ndimage::plan_minmax_tiles(rect_plan);
                } else {
                    cplan.shape = shape;
                    cplan.in_dtype = input->dtype;
                    cplan.out_dtype = input->dtype;
                    if (op == ndimage::DenseComposite::gradient) {
                        cplan.combine_op = SM_NDIMAGE_COMBINE_SUB;
                        cplan.chains = {std::move(p1), std::move(p2)};
                    } else if (op == ndimage::DenseComposite::laplace) {
                        cplan.combine_op = SM_NDIMAGE_COMBINE_MORPH_LAPLACE;
                        cplan.chains = {std::move(p1), std::move(p2)};
                    } else {
                        cplan.combine_op = SM_NDIMAGE_COMBINE_SUB;
                        std::vector<ndimage::Pass> ch = std::move(p1);
                        ch.insert(ch.end(), p2.begin(), p2.end());
                        if (op == ndimage::DenseComposite::white_tophat) cplan.chains = {{}, std::move(ch)};
                        else cplan.chains = {std::move(ch), {}};
                    }
                    tiles = ndimage::plan_minmax_tiles(cplan);
                }
                if (tiles) {
                    if (sm::detail::BufferPtr res = ndimage::run_minmax_tiles_strict(context, *tiles, *input)) {
                        array::publish(out, std::move(res), input->dtype, shape);
                        array::report(info, SM_EXECUTION_GPU, input->dtype, "");
                        return;
                    }
                }
                sm::detail::BufferPtr cpu_res = op == ndimage::DenseComposite::chain
                    ? ndimage::run_cpu(context, rect_plan, input->data, /*like_gpu=*/false)
                    : ndimage::run_cpu_composite(context, cplan, input->data, /*like_gpu=*/false);
                array::publish(out, std::move(cpu_res), input->dtype, shape);
                array::report(info, SM_EXECUTION_CPU, SM_FLOAT64, "");
                return;
            }
        }
#endif
        const ndimage::DenseMinMaxPlan first = ndimage::make_dense_minmax_plan(input, first_options);
        const ndimage::DenseMinMaxPlan second = ndimage::make_dense_minmax_plan(input, second_options);
        if (op_code < SM_NDIMAGE_DENSE_CHAIN || op_code > SM_NDIMAGE_DENSE_BLACK_TOPHAT)
            throw Error(SM_EINVAL, "unknown dense composite operation");
        const auto op = static_cast<ndimage::DenseComposite>(op_code);
        const array::Shape& shape = first.shape;
        const uint32_t dtype = input->dtype;
        if (first.out_dtype != dtype || second.out_dtype != dtype)
            throw Error(SM_ENOTSUP, "dense composites keep the input's dtype");
        if (dtype == SM_BOOL && (op == ndimage::DenseComposite::gradient || op == ndimage::DenseComposite::laplace))
            throw Error(SM_ENOTSUP, "boolean gradients and Laplacians are not defined");

        sm_route_options route = *options;
        if (!ndimage::gpu_supports_dense_minmax(first) || !ndimage::gpu_supports_dense_minmax(second)) {
            if (route.execution == SM_EXECUTION_GPU)
                throw Error(SM_ENOTSUP, "the array or footprint is too large for the GPU engine");
            route.execution = SM_EXECUTION_CPU;
        }
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_AUTO)
            route.execution = SM_EXECUTION_CPU;
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_GPU && dtype != SM_FLOAT32)
            throw Error(SM_ENOTSUP, "strict precision keeps non-float32 outputs on the CPU");
        const bool loose = ndimage::is_loose(context, ndimage::loose_minmax_family, route, dtype,
                                             std::min(ndimage::routing_work(shape, first.taps), ndimage::routing_work(shape, second.taps)));
        const router::Decision decision =
            ndimage::decide(context, route, dtype, loose, [&] { return ndimage::footprint_times(context, *input, first, &second); });
        const uint64_t bytes = shape.elements * array::dtype_size(dtype);
        const bool chained = op != ndimage::DenseComposite::gradient && op != ndimage::DenseComposite::laplace;

        sm::detail::BufferPtr a, b, result;
        uint32_t engine = shape.elements ? decision.engine : uint32_t{SM_EXECUTION_CPU}, compute_dtype = dtype;
        std::string reason;
        if (!shape.elements) {
            result = array::allocate(context, 0);
        } else if (decision.engine == SM_EXECUTION_GPU || decision.stands_in) {
#if defined(SM_ENABLE_METAL)
            const ndimage::GpuMorphOptions gpu{options->execution == SM_EXECUTION_AUTO, loose,
                                               loose && ndimage::cpu_filters_dense_rows(first) && ndimage::cpu_filters_dense_rows(second) &&
                                                   ndimage::cores_beat_general_kernels(context, *input, first, &second)};
            // b = second(x), or second(first(x)), by an engine that makes one filter of the two at a time.
            const auto both = [&](auto&& filtered) {
                sm_array next = *input;
                a = filtered(first, next);
                if (a && chained) next.data = sm::detail::mutable_data(a.get());
                return a ? filtered(second, next) : nullptr;
            };
            b = ndimage::run_in_single(*input, shape.elements, decision, gpu.finite_only,
                ndimage::signs_may_change(decision, *input, shape.elements, first.mode, first.cval), engine,
                [&] {
                    return both([&](const ndimage::DenseMinMaxPlan& plan, const sm_array& x) {
                        return ndimage::run_gpu_dense_minmax(context, plan, x, gpu, reason);
                    });
                },
                [&](bool& nonfinite) {
                    return both([&](const ndimage::DenseMinMaxPlan& plan, const sm_array& x) {
                        return ndimage::stand_in(context, plan, x, loose, /*specials=*/false, nonfinite, [&](const ndimage::DenseMinMaxPlan& single, const void* samples) {
                            return ndimage::run_cpu_dense_minmax(context, single, samples, loose);
                        });
                    });
                });
            if (b) compute_dtype = SM_FLOAT32;
#else
            throw Error(SM_ENOTSUP, "GPU execution needs a Metal build");
#endif
        }
        if (!result && !b) {
            result = array::allocate(context, bytes);
            if (!ndimage::run_cpu_dense_composite(first, second, op, input->data, sm::detail::mutable_data(result.get()), loose)) {
                result.reset();
                a = ndimage::run_cpu_dense_minmax(context, first, input->data, loose);
                b = ndimage::run_cpu_dense_minmax(context, second, chained ? sm::detail::mutable_data(a.get()) : input->data, loose);
            }
        }
        if (!result && op == ndimage::DenseComposite::chain) {
            result = std::move(b);
        } else if (!result) {
            result = array::allocate(context, bytes);
            ndimage::combine_dense(dtype, op, sm::detail::mutable_data(a.get()), sm::detail::mutable_data(b.get()), input->data,
                                   sm::detail::mutable_data(result.get()), shape.elements);
        }
        array::publish(out, std::move(result), dtype, shape);
        array::report(info, engine, compute_dtype, reason.c_str());
    });
}

sm_status sm_ndimage_rank_filter(sm_context* context, const sm_array* input,
                                 const sm_ndimage_rank_options* rank_options,
                                 const sm_route_options* options,
                                 sm_array_result* out, sm_route_info* info) {
    namespace array = sm::detail::array;
    namespace ndimage = sm::detail::ndimage;
    namespace router = sm::detail::router;
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(options);
        if (!rank_options) throw Error(SM_EINVAL, "null rank filter options");
        if (rank_options->struct_size != sizeof(sm_ndimage_rank_options) ||
            rank_options->abi_version != SM_NDIMAGE_ABI_VERSION)
            throw Error(SM_EINVAL, "rank filter options size or ABI version mismatch");
        if (rank_options->reserved0 || rank_options->reserved[0] || rank_options->reserved[1])
            throw Error(SM_EINVAL, "rank filter options reserved fields must be zero");
        if (rank_options->mode > SM_NDIMAGE_CONSTANT) throw Error(SM_EINVAL, "unknown boundary mode");

        const array::Shape shape = array::checked_shape(input);
        if (!array::is_real(input->dtype))
            throw Error(SM_ENOTSUP, "ndimage rank filters take real arrays");
        if (shape.elements && reinterpret_cast<uintptr_t>(input->data) % array::dtype_size(input->dtype))
            throw Error(SM_EINVAL, "array data is not aligned to its element size");
        const uint32_t out_dtype = ndimage::resolve_morph_out_dtype(input->dtype, rank_options->out_dtype);
        uint64_t out_bytes = 0;
        if (sm_checked_mul(shape.elements, array::dtype_size(out_dtype), &out_bytes) != SM_OK)
            throw Error(SM_EOVERFLOW, "output array byte size overflows");

        ndimage::RankPlan plan;
        plan.shape = shape;
        plan.in_dtype = input->dtype;
        plan.out_dtype = out_dtype;
        plan.rank = rank_options->rank;
        plan.mode = rank_options->mode;
        plan.cval = rank_options->cval;
        for (uint32_t d = 0; d < shape.ndim; ++d) {
            if (rank_options->fshape[d] < 1 || rank_options->fshape[d] > SM_NDIMAGE_MAX_WINDOW)
                throw Error(SM_EINVAL, "footprint extent must be 1 to 2^30");
            const int64_t sz = static_cast<int64_t>(rank_options->fshape[d]);
            if (rank_options->origins[d] < -(sz / 2) || rank_options->origins[d] > (sz - 1) / 2)
                throw Error(SM_EINVAL, "filter origin must satisfy -(size / 2) <= origin <= (size - 1) / 2");
            plan.fshape[d] = rank_options->fshape[d];
            plan.origins[d] = rank_options->origins[d];
            plan.start[d] = -(sz / 2) - rank_options->origins[d];
        }
        plan.taps = ndimage::build_morph_taps(shape, plan.fshape, plan.start, rank_options->footprint,
                                              nullptr, plan.mode, plan.all_true_footprint);
        const size_t k = plan.taps.taps.size();
        if (plan.rank >= k) throw Error(SM_EINVAL, "rank not within filter footprint size");

        // Delegate extreme ranks (0 or k-1, including k==1) to dense min/max.
        if (plan.rank == 0 || plan.rank + 1 == k) {
            ndimage::DenseMinMaxPlan mm;
            mm.shape = shape;
            mm.in_dtype = input->dtype;
            mm.out_dtype = out_dtype;
            mm.is_max = (plan.rank > 0);
            mm.mode = plan.mode;
            mm.cval = plan.cval;
            for (uint32_t d = 0; d < shape.ndim; ++d) {
                mm.fshape[d] = plan.fshape[d];
                mm.start[d] = plan.start[d];
            }
            mm.taps = std::move(plan.taps);

            sm_route_options route = *options;
            if (!ndimage::gpu_supports_dense_minmax(mm)) {
                if (route.execution == SM_EXECUTION_GPU)
                    throw Error(SM_ENOTSUP, "the array or footprint is too large for the GPU engine");
                route.execution = SM_EXECUTION_CPU;
            }
            if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_AUTO)
                route.execution = SM_EXECUTION_CPU;
            if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_GPU &&
                out_dtype != SM_FLOAT32)
                throw Error(SM_ENOTSUP, "strict precision keeps non-float32 outputs on the CPU");

            const bool loose = ndimage::is_loose(context, ndimage::loose_minmax_family, route, input->dtype, ndimage::routing_work(shape, mm.taps));
            const router::Decision decision =
                ndimage::decide(context, route, input->dtype, loose, [&] { return ndimage::footprint_times(context, *input, mm); });

            sm::detail::BufferPtr result;
            uint32_t engine = SM_EXECUTION_CPU, compute_dtype = input->dtype;
            std::string reason;
            if (!shape.elements) {
                result = array::allocate(context, 0);
            } else {
#if defined(SM_ENABLE_METAL)
                if (options->precision == SM_PRECISION_STRICT && options->execution == SM_EXECUTION_AUTO) {
                    result = ndimage::run_gpu_dense_minmax_strict(context, mm, *input);
                    if (result) {
                        engine = SM_EXECUTION_GPU;
                        compute_dtype = input->dtype;
                    }
                }
#endif
                if (!result)
                    result = ndimage::run_dense_minmax(context, mm, *input, decision, options->execution == SM_EXECUTION_AUTO, loose, engine, compute_dtype, reason);
            }
            array::publish(out, std::move(result), out_dtype, shape);
            array::report(info, engine, compute_dtype, reason.c_str());
            return;
        }

        sm_route_options route = *options;
        if (route.execution != SM_EXECUTION_CPU && !ndimage::gpu_supports_rank(plan)) {
            if (route.execution == SM_EXECUTION_GPU)
                throw Error(SM_ENOTSUP, "the array or rank window exceeds GPU rank filter limits");
            route.execution = SM_EXECUTION_CPU;
        }
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_AUTO)
            route.execution = SM_EXECUTION_CPU;
        if (route.precision == SM_PRECISION_STRICT && route.execution == SM_EXECUTION_GPU &&
            out_dtype != SM_FLOAT32)
            throw Error(SM_ENOTSUP, "strict precision keeps non-float32 outputs on the CPU");

        const bool loose = ndimage::is_loose(context, ndimage::loose_rank_family, route, input->dtype, ndimage::routing_work(shape, plan.taps));
        const router::Decision decision =
            ndimage::decide(context, route, input->dtype, loose, [&] { return ndimage::rank_times(context, *input, plan); });
        if (!loose && shape.ndim == 1 && out_dtype == input->dtype &&
            ((array::is_float(out_dtype) && plan.mode == SM_NDIMAGE_CONSTANT && std::isnan(plan.cval)) ||
             ndimage::holds_special(*input, shape.elements, route.precision == SM_PRECISION_STRICT)))
            throw Error(SM_ENOTSUP, "SciPy has an algorithm of its own for 1-D arrays, with its own order of NaNs and zeros of both signs");

        sm::detail::BufferPtr result;
        uint32_t engine = SM_EXECUTION_CPU, compute_dtype = SM_FLOAT64;
        std::string reason;
        if (!shape.elements) {
            result = array::allocate(context, 0);
        } else {
#if defined(SM_ENABLE_METAL)
            if (options->precision == SM_PRECISION_STRICT && options->execution == SM_EXECUTION_AUTO) {
                result = ndimage::run_gpu_rank_strict(context, plan, *input);
                if (result) {
                    engine = SM_EXECUTION_GPU;
                    compute_dtype = input->dtype;
                }
            } else {
                result = ndimage::run_rank_in_single(context, plan, *input, decision, options->execution == SM_EXECUTION_AUTO, loose, engine, reason);
                if (result) compute_dtype = SM_FLOAT32;
            }
#else
            if (decision.engine == SM_EXECUTION_GPU) throw Error(SM_ENOTSUP, "GPU execution needs a Metal build");
#endif
            if (!result) result = ndimage::run_cpu_rank(context, plan, input->data, loose);
        }
        array::publish(out, std::move(result), out_dtype, shape);
        array::report(info, engine, compute_dtype, reason.c_str());
    });
}
