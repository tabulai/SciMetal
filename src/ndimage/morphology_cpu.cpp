// CPU engines for dense N-D min/max morphology and rank/median/percentile filters.
// Threaded across Apple Silicon P-cores; bit-identical to SciPy 1.18.1 arm64.
#include "morphology.hpp"
#include "filters.hpp"
#include "order_simd.hpp"
#include "rank_select.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace sm::detail::ndimage {
namespace {

struct BoolTag {};

// Reproduces SciPy's `(_type)_cval` cast in CASE_MIN_OR_MAX_POINT and CASE_RANK_POINT on arm64.
// Note: npy_bool in SciPy's C code is unsigned char (uint8_t), not C++ bool.
template<class InT>
inline typename std::conditional_t<std::is_same_v<InT, BoolTag>, uint8_t, InT> cast_cval_to_in(double cval) noexcept {
    if constexpr (std::is_same_v<InT, BoolTag>) {
        return array::cast_double_ndimage<uint8_t>(cval, /*dense_safe=*/false);
    } else {
        return array::cast_double_ndimage<InT>(cval, /*dense_safe=*/false);
    }
}

// Reproduces SciPy's CASE_FILTER_OUT_SAFE (bool/unsigned) and CASE_FILTER_OUT (signed/float).
inline void store_dense_output(uint32_t out_dtype, void* dst, uint64_t idx, double val) noexcept {
    switch (out_dtype) {
    case SM_FLOAT64: static_cast<double*>(dst)[idx] = val; break;
    case SM_FLOAT32: static_cast<float*>(dst)[idx] = static_cast<float>(val); break;
    case SM_BOOL:
    case SM_UINT8:
        static_cast<uint8_t*>(dst)[idx] = array::cast_double_ndimage<uint8_t>(val, /*dense_safe=*/true);
        break;
    case SM_UINT16:
        static_cast<uint16_t*>(dst)[idx] = array::cast_double_ndimage<uint16_t>(val, /*dense_safe=*/true);
        break;
    case SM_UINT32:
        static_cast<uint32_t*>(dst)[idx] = array::cast_double_ndimage<uint32_t>(val, /*dense_safe=*/true);
        break;
    case SM_UINT64:
        static_cast<uint64_t*>(dst)[idx] = array::cast_double_ndimage<uint64_t>(val, /*dense_safe=*/true);
        break;
    case SM_INT8:
        static_cast<int8_t*>(dst)[idx] = array::cast_double_ndimage<int8_t>(val, /*dense_safe=*/false);
        break;
    case SM_INT16:
        static_cast<int16_t*>(dst)[idx] = array::cast_double_ndimage<int16_t>(val, /*dense_safe=*/false);
        break;
    case SM_INT32:
        static_cast<int32_t*>(dst)[idx] = array::cast_double_ndimage<int32_t>(val, /*dense_safe=*/false);
        break;
    case SM_INT64:
        static_cast<int64_t*>(dst)[idx] = array::cast_double_ndimage<int64_t>(val, /*dense_safe=*/false);
        break;
    default: break;
    }
}

// Exact modular addition matching C `_tmp += (_type)_ss[_ii]` in NI_MinOrMaxFilter.
template<class InT>
inline typename std::conditional_t<std::is_same_v<InT, BoolTag>, uint8_t, InT>
add_struct_in_type(typename std::conditional_t<std::is_same_v<InT, BoolTag>, uint8_t, InT> a,
                   typename std::conditional_t<std::is_same_v<InT, BoolTag>, uint8_t, InT> b) noexcept {
    if constexpr (std::is_same_v<InT, BoolTag>) {
        return static_cast<uint8_t>(a + b);
    } else if constexpr (std::is_floating_point_v<InT>) {
        return a + b;
    } else {
        using U = std::make_unsigned_t<InT>;
        return static_cast<InT>(static_cast<U>(static_cast<U>(a) + static_cast<U>(b)));
    }
}

template<class InT, bool IsMax, bool HasStruct>
void dense_minmax_typed(const DenseMinMaxPlan& plan, const void* input_raw, void* output_raw) {
    using MemT = std::conditional_t<std::is_same_v<InT, BoolTag>, uint8_t, InT>;
    const MemT* src = static_cast<const MemT*>(input_raw);
    const uint32_t ndim = plan.shape.ndim;
    const uint64_t last_len = plan.shape.dims[ndim - 1];
    const size_t num_taps = plan.taps.taps.size();
    const MorphTap* taps = plan.taps.taps.data();

    uint64_t strides[SM_MAX_NDIM] = {};
    strides[ndim - 1] = 1;
    for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d) {
        strides[d] = strides[d + 1] * plan.shape.dims[d + 1];
    }

    const MemT cval_t = cast_cval_to_in<InT>(plan.cval);
    std::vector<MemT> ss_t;
    double ss0_f64 = 0.0;
    if constexpr (HasStruct) {
        ss_t.resize(num_taps);
        ss0_f64 = taps[0].struct_offset_f64;
        for (size_t k = 0; k < num_taps; ++k) {
            ss_t[k] = cast_cval_to_in<InT>(taps[k].struct_offset_f64);
        }
    }

    const int64_t x_lo = plan.taps.has_interior ? plan.taps.interior_lo[ndim - 1] : static_cast<int64_t>(last_len);
    const int64_t x_hi = plan.taps.has_interior ? plan.taps.interior_hi[ndim - 1] : 0;
    // Partition pixels, allowing several lanes to share a long row on a thin image.
    const uint64_t grain = std::max<uint64_t>(1, (uint64_t{1} << 14) / num_taps);

    parallel::parallel_for(plan.shape.elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
        int64_t coord[SM_MAX_NDIM] = {};
        for (uint64_t row = begin / last_len; row <= (end - 1) / last_len; ++row) {
            uint64_t rem = row;
            for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d) {
                coord[d] = static_cast<int64_t>(rem % plan.shape.dims[d]);
                rem /= plan.shape.dims[d];
            }
            bool outer_interior = plan.taps.has_interior;
            if (outer_interior) {
                for (uint32_t d = 0; d + 1 < ndim; ++d) {
                    if (coord[d] < plan.taps.interior_lo[d] || coord[d] >= plan.taps.interior_hi[d]) {
                        outer_interior = false;
                        break;
                    }
                }
            }

            const uint64_t row_base = row * last_len;
            const auto eval_boundary = [&](int64_t x) -> double {
                coord[ndim - 1] = x;
                auto load_tap = [&](size_t t) -> MemT {
                    uint64_t idx = 0;
                    for (uint32_t d = 0; d < ndim; ++d) {
                        const int64_t pos = coord[d] + taps[t].coord[d];
                        const int64_t dim = static_cast<int64_t>(plan.shape.dims[d]);
                        const int64_t q = (pos >= 0 && pos < dim) ? pos : extend(pos, dim, plan.mode);
                        if (q < 0) return cval_t;
                        idx += static_cast<uint64_t>(q) * strides[d];
                    }
                    return src[idx];
                };
                double res = static_cast<double>(load_tap(0));
                if constexpr (HasStruct) res += ss0_f64;
                for (size_t t = 1; t < num_taps; ++t) {
                    MemT tmp = load_tap(t);
                    if constexpr (HasStruct) tmp = add_struct_in_type<InT>(tmp, ss_t[t]);
                    const double td = static_cast<double>(tmp);
                    if constexpr (IsMax) {
                        if (td > res) res = td;
                    } else {
                        if (td < res) res = td;
                    }
                }
                return res;
            };

            int64_t x = static_cast<int64_t>(std::max(begin, row_base) - row_base);
            const int64_t end_x = static_cast<int64_t>(std::min(last_len, end - row_base));
            const int64_t head_end = outer_interior ? std::min(end_x, x_lo) : end_x;
            for (; x < head_end; ++x) {
                store_dense_output(plan.out_dtype, output_raw, row_base + static_cast<uint64_t>(x), eval_boundary(x));
            }
            const int64_t off0 = taps[0].linear_offset;
            for (; x < std::min(end_x, x_hi); ++x) {
                const int64_t base = static_cast<int64_t>(row_base) + x;
                double res = static_cast<double>(src[base + off0]);
                if constexpr (HasStruct) res += ss0_f64;
                for (size_t t = 1; t < num_taps; ++t) {
                    MemT tmp = src[base + taps[t].linear_offset];
                    if constexpr (HasStruct) tmp = add_struct_in_type<InT>(tmp, ss_t[t]);
                    const double td = static_cast<double>(tmp);
                    if constexpr (IsMax) {
                        if (td > res) res = td;
                    } else {
                        if (td < res) res = td;
                    }
                }
                store_dense_output(plan.out_dtype, output_raw, static_cast<uint64_t>(base), res);
            }
            for (; x < end_x; ++x) {
                store_dense_output(plan.out_dtype, output_raw, row_base + static_cast<uint64_t>(x), eval_boundary(x));
            }
        }
    });
}

template<class InT>
void dispatch_dense_minmax_in(const DenseMinMaxPlan& plan, const void* input_raw, void* output_raw) {
    if (plan.is_max) {
        if (plan.taps.has_structure) dense_minmax_typed<InT, true, true>(plan, input_raw, output_raw);
        else dense_minmax_typed<InT, true, false>(plan, input_raw, output_raw);
    } else {
        if (plan.taps.has_structure) dense_minmax_typed<InT, false, true>(plan, input_raw, output_raw);
        else dense_minmax_typed<InT, false, false>(plan, input_raw, output_raw);
    }
}

template<class InT>
void rank_typed(const RankPlan& plan, const void* input_raw, void* output_raw, bool loose) {
    using MemT = std::conditional_t<std::is_same_v<InT, BoolTag>, uint8_t, InT>;
    const MemT* src = static_cast<const MemT*>(input_raw);
    const uint32_t ndim = plan.shape.ndim;
    const uint64_t last_len = plan.shape.dims[ndim - 1];
    const size_t num_taps = plan.taps.taps.size();
    const MorphTap* taps = plan.taps.taps.data();
    const size_t rank = plan.rank;
    const bool is_float_in = std::is_floating_point_v<InT>;

    uint64_t strides[SM_MAX_NDIM] = {};
    strides[ndim - 1] = 1;
    for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d) {
        strides[d] = strides[d + 1] * plan.shape.dims[d + 1];
    }

    const double cval_d = static_cast<double>(cast_cval_to_in<InT>(plan.cval));
    const int64_t x_lo = plan.taps.has_interior ? plan.taps.interior_lo[ndim - 1] : static_cast<int64_t>(last_len);
    const int64_t x_hi = plan.taps.has_interior ? plan.taps.interior_hi[ndim - 1] : 0;
    const uint64_t grain = std::max<uint64_t>(1, (uint64_t{1} << 13) / num_taps);

    parallel::parallel_for(plan.shape.elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
        std::vector<double> buf(num_taps);
        int64_t coord[SM_MAX_NDIM] = {};

        auto select_buf = [&](bool special) -> double {
            const Order order = !special ? Order::any : loose ? Order::nans_last : Order::scipy;
            // SciPy CASE_RANK_POINT casts selected double back to input's _type before CASE_FILTER_OUT[_SAFE].
            return static_cast<double>(cast_cval_to_in<InT>(select_rank(buf.data(), num_taps, rank, order)));
        };

        for (uint64_t row = begin / last_len; row <= (end - 1) / last_len; ++row) {
            uint64_t rem = row;
            for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d) {
                coord[d] = static_cast<int64_t>(rem % plan.shape.dims[d]);
                rem /= plan.shape.dims[d];
            }
            bool outer_interior = plan.taps.has_interior;
            if (outer_interior) {
                for (uint32_t d = 0; d + 1 < ndim; ++d) {
                    if (coord[d] < plan.taps.interior_lo[d] || coord[d] >= plan.taps.interior_hi[d]) {
                        outer_interior = false;
                        break;
                    }
                }
            }
            const uint64_t row_base = row * last_len;
            const auto eval_boundary = [&](int64_t x) -> double {
                coord[ndim - 1] = x;
                bool special = false;
                for (size_t t = 0; t < num_taps; ++t) {
                    uint64_t idx = 0;
                    bool in_bounds = true;
                    for (uint32_t d = 0; d < ndim; ++d) {
                        const int64_t pos = coord[d] + taps[t].coord[d];
                        const int64_t dim = static_cast<int64_t>(plan.shape.dims[d]);
                        const int64_t q = (pos >= 0 && pos < dim) ? pos : extend(pos, dim, plan.mode);
                        if (q < 0) {
                            in_bounds = false;
                            break;
                        }
                        idx += static_cast<uint64_t>(q) * strides[d];
                    }
                    const double v = in_bounds ? static_cast<double>(src[idx]) : cval_d;
                    if (is_float_in && (std::isnan(v) || (v == 0 && std::signbit(v)))) special = true;
                    buf[t] = v;
                }
                return select_buf(special);
            };

            int64_t x = static_cast<int64_t>(std::max(begin, row_base) - row_base);
            const int64_t end_x = static_cast<int64_t>(std::min(last_len, end - row_base));
            const int64_t head_end = outer_interior ? std::min(end_x, x_lo) : end_x;
            for (; x < head_end; ++x) {
                store_dense_output(plan.out_dtype, output_raw, row_base + static_cast<uint64_t>(x), eval_boundary(x));
            }
            for (; x < std::min(end_x, x_hi); ++x) {
                const int64_t base = static_cast<int64_t>(row_base) + x;
                bool special = false;
                for (size_t t = 0; t < num_taps; ++t) {
                    const double v = static_cast<double>(src[base + taps[t].linear_offset]);
                    if (is_float_in && (std::isnan(v) || (v == 0 && std::signbit(v)))) special = true;
                    buf[t] = v;
                }
                store_dense_output(plan.out_dtype, output_raw, static_cast<uint64_t>(base), select_buf(special));
            }
            for (; x < end_x; ++x) {
                store_dense_output(plan.out_dtype, output_raw, row_base + static_cast<uint64_t>(x), eval_boundary(x));
            }
        }
    });
}

} // namespace

void store_dense_row(uint32_t out_dtype, void* output, uint64_t at, const double* values, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) store_dense_output(out_dtype, output, at + i, values[i]);
}

// Direct zero-copy NEON kernels for common 2-D flat disk footprints (5x5 disk: 13 taps,
// 7x7 disk: 29 taps). Streams directly from input to output with zero scratch buffers and
// fused nonzero/NaN verification; any row touching a zero or NaN falls back to SciPy's exact tap order.
enum class DiskKind { none, disk5, disk7 };

DiskKind match_2d_flat_disk(const DenseMinMaxPlan& plan, int64_t& cy_out, int64_t& cx_out) noexcept {
    if (plan.shape.ndim != 2 || plan.taps.has_structure || plan.in_dtype != plan.out_dtype) return DiskKind::none;
    if (plan.in_dtype == SM_INT64 || plan.in_dtype == SM_UINT64) return DiskKind::none;
    const size_t nt = plan.taps.taps.size();
    if (nt != 13 && nt != 29) return DiskKind::none;
    int64_t min_y = INT64_MAX, max_y = INT64_MIN, min_x = INT64_MAX, max_x = INT64_MIN;
    for (const MorphTap& t : plan.taps.taps) {
        min_y = std::min(min_y, t.coord[0]);
        max_y = std::max(max_y, t.coord[0]);
        min_x = std::min(min_x, t.coord[1]);
        max_x = std::max(max_x, t.coord[1]);
    }
    const int64_t rad = (nt == 13) ? 2 : 3;
    if (max_y - min_y != 2 * rad || max_x - min_x != 2 * rad) return DiskKind::none;
    const int64_t cy = min_y + rad, cx = min_x + rad;
    uint64_t mask = 0;
    const int64_t r2 = rad * rad;
    for (const MorphTap& t : plan.taps.taps) {
        const int64_t dy = t.coord[0] - cy, dx = t.coord[1] - cx;
        if (dy * dy + dx * dx > r2) return DiskKind::none;
        const uint32_t bit = static_cast<uint32_t>((dy + rad) * (2 * rad + 1) + (dx + rad));
        if (mask & (uint64_t{1} << bit)) return DiskKind::none;
        mask |= (uint64_t{1} << bit);
    }
    cy_out = cy;
    cx_out = cx;
    return nt == 13 ? DiskKind::disk5 : DiskKind::disk7;
}

template<class T, bool IsMax, DiskKind Kind>
bool run_cpu_flat_disk(const DenseMinMaxPlan& plan, const void* input_raw, void* output_raw,
                       int64_t cy, int64_t cx, bool loose) {
    using L = simd::Lanes<T>;
    using V = typename L::V;
    constexpr size_t W = L::count;
    constexpr int64_t rad = (Kind == DiskKind::disk5) ? 2 : 3;
    const int64_t H = static_cast<int64_t>(plan.shape.dims[0]);
    const int64_t Wd = static_cast<int64_t>(plan.shape.dims[1]);
    const int64_t y_lo = std::max<int64_t>(0, rad - cy);
    const int64_t y_hi = std::min<int64_t>(H, H - rad - cy);
    const int64_t x_lo = std::max<int64_t>(0, rad - cx);
    const int64_t x_hi = std::min<int64_t>(Wd, Wd - rad - cx);
    // Vector body needs prev/next vectors in bounds: cx + x - W >= 0 and cx + x + 2*W <= Wd.
    const int64_t x_vlo = std::max<int64_t>(x_lo, static_cast<int64_t>(W) - cx);
    const int64_t x_vhi = std::min<int64_t>(x_hi, Wd - static_cast<int64_t>(W) - cx);
    if (y_hi <= y_lo || x_vhi - x_vlo < static_cast<int64_t>(4 * W)) return false;

    const T* const src = static_cast<const T*>(input_raw);
    T* const dst = static_cast<T*>(output_raw);
    const T cval_t = array::cast_double_ndimage<T>(plan.cval, false);
    const size_t nt = plan.taps.taps.size();
    const MorphTap* const taps = plan.taps.taps.data();
    auto best = [](V a, V b) __attribute__((always_inline)) noexcept -> V {
        if constexpr (IsMax) return L::max(a, b);
        else return L::min(a, b);
    };

    const bool stream_out = plan.shape.elements * sizeof(T) >= (uint64_t{12} << 20) && input_raw != output_raw;
    const unsigned lanes = parallel::choose_lanes(plan.shape.elements, (uint64_t{65536}) / sizeof(T));
    parallel::parallel_for(static_cast<uint64_t>(H), std::max<uint64_t>(1, static_cast<uint64_t>(H) / (lanes * 4 + 1)),
                           [&](unsigned, uint64_t y0, uint64_t y1) {
        auto eval_exact_interior = [&](int64_t y, int64_t x) __attribute__((always_inline)) noexcept -> T {
            const int64_t base = y * Wd + x;
            T acc = src[base + taps[0].linear_offset];
            for (size_t t = 1; t < nt; ++t) {
                const T v = src[base + taps[t].linear_offset];
                if constexpr (IsMax) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            return acc;
        };
        auto eval_exact_boundary = [&](int64_t y, int64_t x) __attribute__((always_inline)) noexcept -> T {
            auto load_t = [&](size_t t) __attribute__((always_inline)) noexcept -> T {
                const int64_t py = y + taps[t].coord[0];
                const int64_t px = x + taps[t].coord[1];
                const int64_t qy = (py >= 0 && py < H) ? py : extend(py, H, plan.mode);
                if (qy < 0) return cval_t;
                const int64_t qx = (px >= 0 && px < Wd) ? px : extend(px, Wd, plan.mode);
                if (qx < 0) return cval_t;
                return src[qy * Wd + qx];
            };
            T acc = load_t(0);
            for (size_t t = 1; t < nt; ++t) {
                const T v = load_t(t);
                if constexpr (IsMax) { if (v > acc) acc = v; }
                else { if (v < acc) acc = v; }
            }
            return acc;
        };

        // Process 2 rows at once for disk5 inside [y_lo, y_hi) in L1-hot horizontal strips!
        int64_t y = static_cast<int64_t>(y0);
        const int64_t y_end = static_cast<int64_t>(y1);
        for (; y < y_end && y < y_lo; ++y) {
            T* const out = dst + y * Wd;
            for (int64_t x = 0; x < Wd; ++x) out[x] = eval_exact_boundary(y, x);
        }
        if constexpr (Kind == DiskKind::disk5) {
            const int64_t v_end = x_vlo + ((x_vhi - x_vlo) / static_cast<int64_t>(W)) * static_cast<int64_t>(W);
            const int64_t y_pair_end = std::min(y_end, y_hi);
            for (; y + 1 < y_pair_end; y += 2) {
                const int64_t yr = y;
                const int64_t yc = yr + cy;
                const T* const r0 = src + (yc - 2) * Wd + cx;
                const T* const r1 = src + (yc - 1) * Wd + cx;
                const T* const r2 = src + (yc + 0) * Wd + cx;
                const T* const r3 = src + (yc + 1) * Wd + cx;
                const T* const r4 = src + (yc + 2) * Wd + cx;
                const T* const r5 = src + (yc + 3) * Wd + cx;
                T* const outA = dst + yr * Wd;
                T* const outB = dst + (yr + 1) * Wd;
                for (int64_t x = 0; x < x_vlo; ++x) {
                    outA[x] = (x < x_lo) ? eval_exact_boundary(yr, x) : eval_exact_interior(yr, x);
                    outB[x] = (x < x_lo) ? eval_exact_boundary(yr + 1, x) : eval_exact_interior(yr + 1, x);
                }
                simd::NonzeroTracker<T> trA, trB;
                V r2_p = L::load(r2 + x_vlo - W), r3_p = L::load(r3 + x_vlo - W);
                V m23_p = best(r2_p, r3_p);
                V cA_p = best(L::load(r1 + x_vlo - W), m23_p);
                V cB_p = best(m23_p, L::load(r4 + x_vlo - W));
                V r2_c = L::load(r2 + x_vlo), r3_c = L::load(r3 + x_vlo);
                V m23_c = best(r2_c, r3_c);
                V r1_c = L::load(r1 + x_vlo), r4_c = L::load(r4 + x_vlo);
                V cA_c = best(r1_c, m23_c);
                V cB_c = best(m23_c, r4_c);
                int64_t x = x_vlo;
                for (; x + static_cast<int64_t>(2 * W) <= v_end; x += static_cast<int64_t>(2 * W)) {
                    const V r2_n = L::load(r2 + x + W), r3_n = L::load(r3 + x + W);
                    const V r1_n = L::load(r1 + x + W), r4_n = L::load(r4 + x + W);
                    const V m23_n = best(r2_n, r3_n);
                    const V cA_n = best(r1_n, m23_n), cB_n = best(m23_n, r4_n);
                    const V vA0 = best(L::load(r0 + x), r4_c);
                    const V vB0 = best(r1_c, L::load(r5 + x));
                    const V cA3_0 = best(cA_c, best(L::template ext<W - 1>(cA_p, cA_c), L::template ext<1>(cA_c, cA_n)));
                    const V cB3_0 = best(cB_c, best(L::template ext<W - 1>(cB_p, cB_c), L::template ext<1>(cB_c, cB_n)));
                    V eA0, eB0;
                    if constexpr (W == 2) { eA0 = best(r2_p, r2_n); eB0 = best(r3_p, r3_n); }
                    else {
                        eA0 = best(L::template ext<W - 2>(r2_p, r2_c), L::template ext<2>(r2_c, r2_n));
                        eB0 = best(L::template ext<W - 2>(r3_p, r3_c), L::template ext<2>(r3_c, r3_n));
                    }
                    const V ansA0 = best(best(vA0, cA3_0), eA0);
                    const V ansB0 = best(best(vB0, cB3_0), eB0);

                    const V r2_n2 = L::load(r2 + x + 2 * W), r3_n2 = L::load(r3 + x + 2 * W);
                    const V r1_n2 = L::load(r1 + x + 2 * W), r4_n2 = L::load(r4 + x + 2 * W);
                    const V m23_n2 = best(r2_n2, r3_n2);
                    const V cA_n2 = best(r1_n2, m23_n2), cB_n2 = best(m23_n2, r4_n2);
                    const V vA1 = best(L::load(r0 + x + W), r4_n);
                    const V vB1 = best(r1_n, L::load(r5 + x + W));
                    const V cA3_1 = best(cA_n, best(L::template ext<W - 1>(cA_c, cA_n), L::template ext<1>(cA_n, cA_n2)));
                    const V cB3_1 = best(cB_n, best(L::template ext<W - 1>(cB_c, cB_n), L::template ext<1>(cB_n, cB_n2)));
                    V eA1, eB1;
                    if constexpr (W == 2) { eA1 = best(r2_c, r2_n2); eB1 = best(r3_c, r3_n2); }
                    else {
                        eA1 = best(L::template ext<W - 2>(r2_c, r2_n), L::template ext<2>(r2_n, r2_n2));
                        eB1 = best(L::template ext<W - 2>(r3_c, r3_n), L::template ext<2>(r3_n, r3_n2));
                    }
                    const V ansA1 = best(best(vA1, cA3_1), eA1);
                    const V ansB1 = best(best(vB1, cB3_1), eB1);

                    if (stream_out) {
                        simd::store_pair<T, true>(outA + x, ansA0, ansA1);
                        simd::store_pair<T, true>(outB + x, ansB0, ansB1);
                    } else {
                        L::store(outA + x, ansA0); L::store(outA + x + W, ansA1);
                        L::store(outB + x, ansB0); L::store(outB + x + W, ansB1);
                    }
                    trA.update2(ansA0, ansA1); trB.update2(ansB0, ansB1);
                    r2_p = r2_n; r2_c = r2_n2; r3_p = r3_n; r3_c = r3_n2;
                    cA_p = cA_n; cA_c = cA_n2; cB_p = cB_n; cB_c = cB_n2;
                    r1_c = r1_n2; r4_c = r4_n2;
                }
                for (; x < v_end; x += static_cast<int64_t>(W)) {
                    const V r2_n = L::load(r2 + x + W), r3_n = L::load(r3 + x + W);
                    const V r1_n = L::load(r1 + x + W), r4_n = L::load(r4 + x + W);
                    const V m23_n = best(r2_n, r3_n);
                    const V cA_n = best(r1_n, m23_n), cB_n = best(m23_n, r4_n);
                    const V vA = best(L::load(r0 + x), r4_c);
                    const V vB = best(r1_c, L::load(r5 + x));
                    const V cA3 = best(cA_c, best(L::template ext<W - 1>(cA_p, cA_c), L::template ext<1>(cA_c, cA_n)));
                    const V cB3 = best(cB_c, best(L::template ext<W - 1>(cB_p, cB_c), L::template ext<1>(cB_c, cB_n)));
                    V eA, eB;
                    if constexpr (W == 2) { eA = best(r2_p, r2_n); eB = best(r3_p, r3_n); }
                    else {
                        eA = best(L::template ext<W - 2>(r2_p, r2_c), L::template ext<2>(r2_c, r2_n));
                        eB = best(L::template ext<W - 2>(r3_p, r3_c), L::template ext<2>(r3_c, r3_n));
                    }
                    const V ansA = best(best(vA, cA3), eA);
                    const V ansB = best(best(vB, cB3), eB);
                    L::store(outA + x, ansA); L::store(outB + x, ansB);
                    trA.update(ansA); trB.update(ansB);
                    r2_p = r2_c; r2_c = r2_n; r3_p = r3_c; r3_c = r3_n;
                    cA_p = cA_c; cA_c = cA_n; cB_p = cB_c; cB_c = cB_n;
                    r1_c = r1_n; r4_c = r4_n;
                }
                if constexpr (std::is_floating_point_v<T>) {
                    if (!trA.all_nonzero()) {
                        bool has_neg0 = false;
                        if (!loose) for (int64_t dy = -2; dy <= 2 && !has_neg0; ++dy) has_neg0 = simd::has_negative_zero(src + (yc + dy) * Wd, static_cast<size_t>(Wd));
                        for (int64_t rx = x_vlo; rx < v_end; ++rx) {
                            const T v = outA[rx];
                            if (v != v || (has_neg0 && v == T(0))) outA[rx] = eval_exact_interior(yr, rx);
                        }
                    }
                    if (!trB.all_nonzero()) {
                        bool has_neg0 = false;
                        if (!loose) for (int64_t dy = -1; dy <= 3 && !has_neg0; ++dy) has_neg0 = simd::has_negative_zero(src + (yc + dy) * Wd, static_cast<size_t>(Wd));
                        for (int64_t rx = x_vlo; rx < v_end; ++rx) {
                            const T v = outB[rx];
                            if (v != v || (has_neg0 && v == T(0))) outB[rx] = eval_exact_interior(yr + 1, rx);
                        }
                    }
                }
                for (int64_t x = v_end; x < Wd; ++x) {
                    outA[x] = (x < x_hi) ? eval_exact_interior(yr, x) : eval_exact_boundary(yr, x);
                    outB[x] = (x < x_hi) ? eval_exact_interior(yr + 1, x) : eval_exact_boundary(yr + 1, x);
                }
            }
        }
        for (; y < y_end; ++y) {
            T* const out = dst + y * Wd;
            if (y < y_lo || y >= y_hi) {
                for (int64_t x = 0; x < Wd; ++x) out[x] = eval_exact_boundary(y, x);
                continue;
            }
            for (int64_t x = 0; x < x_vlo; ++x) out[x] = (x < x_lo) ? eval_exact_boundary(y, x) : eval_exact_interior(y, x);
            const int64_t yc = y + cy;
            const int64_t v_end = x_vlo + ((x_vhi - x_vlo) / static_cast<int64_t>(W)) * static_cast<int64_t>(W);
            simd::NonzeroTracker<T> tracker;

            if constexpr (Kind == DiskKind::disk5) {
                const T* const rm2 = src + (yc - 2) * Wd + cx;
                const T* const rm1 = src + (yc - 1) * Wd + cx;
                const T* const r0  = src + yc * Wd + cx;
                const T* const rp1 = src + (yc + 1) * Wd + cx;
                const T* const rp2 = src + (yc + 2) * Wd + cx;

                V r0_prev = L::load(r0 + x_vlo - W);
                V c_prev  = best(best(L::load(rm1 + x_vlo - W), L::load(rp1 + x_vlo - W)), r0_prev);
                V r0_cur  = L::load(r0 + x_vlo);
                V c_cur   = best(best(L::load(rm1 + x_vlo), L::load(rp1 + x_vlo)), r0_cur);

                for (int64_t x = x_vlo; x < v_end; x += static_cast<int64_t>(W)) {
                    const V r0_next = L::load(r0 + x + W);
                    const V c_next  = best(best(L::load(rm1 + x + W), L::load(rp1 + x + W)), r0_next);
                    const V v_out   = best(L::load(rm2 + x), L::load(rp2 + x));
                    const V c_L1    = L::template ext<W - 1>(c_prev, c_cur);
                    const V c_R1    = L::template ext<1>(c_cur, c_next);
                    const V c_3     = best(c_cur, best(c_L1, c_R1));
                    V r0_L2, r0_R2;
                    if constexpr (W == 2) {
                        r0_L2 = r0_prev;
                        r0_R2 = r0_next;
                    } else {
                        r0_L2 = L::template ext<W - 2>(r0_prev, r0_cur);
                        r0_R2 = L::template ext<2>(r0_cur, r0_next);
                    }
                    const V ans = best(best(v_out, c_3), best(r0_L2, r0_R2));
                    tracker.update(ans);
                    L::store(out + x, ans);
                    r0_prev = r0_cur;
                    r0_cur  = r0_next;
                    c_prev  = c_cur;
                    c_cur   = c_next;
                }
            } else {
                // 7x7 disk: row +-3: [0], row +-2,+-1: [-2..2], row 0: [-3..3].
                const T* const rm3 = src + (yc - 3) * Wd + cx;
                const T* const rm2 = src + (yc - 2) * Wd + cx;
                const T* const rm1 = src + (yc - 1) * Wd + cx;
                const T* const r0  = src + yc * Wd + cx;
                const T* const rp1 = src + (yc + 1) * Wd + cx;
                const T* const rp2 = src + (yc + 2) * Wd + cx;
                const T* const rp3 = src + (yc + 3) * Wd + cx;
                auto load_mid5 = [&](int64_t x, V r0v) __attribute__((always_inline)) noexcept -> V {
                    const V a = best(L::load(rm2 + x), L::load(rp2 + x));
                    const V b = best(L::load(rm1 + x), L::load(rp1 + x));
                    return best(best(a, b), r0v);
                };
                if constexpr (W == 2) {
                    // For W==2, offset +-3 reaches x-4..x+4 (prev2, prev, cur, next, next2).
                    V r0_p2 = (x_vlo >= 4 - cx) ? L::load(r0 + x_vlo - 4) : L::load(r0 + x_vlo - 2);
                    V r0_p1 = L::load(r0 + x_vlo - 2);
                    V r0_c  = L::load(r0 + x_vlo);
                    V r0_n1 = L::load(r0 + x_vlo + 2);
                    V m_p1  = load_mid5(x_vlo - 2, r0_p1);
                    V m_c   = load_mid5(x_vlo, r0_c);
                    for (int64_t x = x_vlo; x < v_end; x += 2) {
                        const V m_n1 = load_mid5(x + 2, r0_n1);
                        const V v3   = best(L::load(rm3 + x), L::load(rp3 + x));
                        const V m_L1 = L::template ext<1>(m_p1, m_c);
                        const V m_R1 = L::template ext<1>(m_c, m_n1);
                        const V m_5  = best(best(m_c, best(m_L1, m_R1)), best(m_p1, m_n1));
                        const V r0_n2 = (x + 4 + cx + 2 <= Wd) ? L::load(r0 + x + 4) : r0_n1;
                        const V e_L3 = L::template ext<1>(r0_p2, r0_p1);
                        const V e_R3 = L::template ext<1>(r0_n1, r0_n2);
                        const V ans  = best(best(v3, m_5), best(e_L3, e_R3));
                        if (x >= x_vlo + 2 && x + 4 <= v_end) {
                            tracker.update(ans);
                            L::store(out + x, ans);
                        } else {
                            for (int64_t k = 0; k < 2; ++k) out[x + k] = eval_exact_interior(y, x + k);
                        }
                        r0_p2 = r0_p1; r0_p1 = r0_c; r0_c = r0_n1; r0_n1 = r0_n2;
                        m_p1 = m_c; m_c = m_n1;
                    }
                } else {
                    V r0_p1 = L::load(r0 + x_vlo - W);
                    V r0_c  = L::load(r0 + x_vlo);
                    V m_p1  = load_mid5(x_vlo - W, r0_p1);
                    V m_c   = load_mid5(x_vlo, r0_c);
                    for (int64_t x = x_vlo; x < v_end; x += static_cast<int64_t>(W)) {
                        const V r0_n1 = L::load(r0 + x + W);
                        const V m_n1  = load_mid5(x + W, r0_n1);
                        const V v3    = best(L::load(rm3 + x), L::load(rp3 + x));
                        const V m_L1  = L::template ext<W - 1>(m_p1, m_c);
                        const V m_R1  = L::template ext<1>(m_c, m_n1);
                        const V m_L2  = L::template ext<W - 2>(m_p1, m_c);
                        const V m_R2  = L::template ext<2>(m_c, m_n1);
                        const V m_5   = best(best(m_c, best(m_L1, m_R1)), best(m_L2, m_R2));
                        const V e_L3  = L::template ext<W - 3>(r0_p1, r0_c);
                        const V e_R3  = L::template ext<3>(r0_c, r0_n1);
                        const V ans   = best(best(v3, m_5), best(e_L3, e_R3));
                        tracker.update(ans);
                        L::store(out + x, ans);
                        r0_p1 = r0_c; r0_c = r0_n1;
                        m_p1  = m_c;  m_c  = m_n1;
                    }
                }
            }

            if constexpr (std::is_floating_point_v<T>) {
                if (!tracker.all_nonzero()) {
                    // Repair only NaN outputs (or zero outputs when !loose and -0.0 exists in source rows).
                    bool has_neg0 = false;
                    if (!loose) {
                        for (int64_t dy = -rad; dy <= rad && !has_neg0; ++dy)
                            has_neg0 = simd::has_negative_zero(src + (yc + dy) * Wd, static_cast<size_t>(Wd));
                    }
                    for (int64_t x = x_vlo; x < v_end; ++x) {
                        const T v = out[x];
                        if (v != v || (has_neg0 && v == T(0))) out[x] = eval_exact_interior(y, x);
                    }
                }
            }
            for (int64_t x = v_end; x < Wd; ++x) out[x] = (x < x_hi) ? eval_exact_interior(y, x) : eval_exact_boundary(y, x);
        }
        if (stream_out) simd::stream_fence();
    });
    return true;
}

bool try_cpu_flat_disk(const DenseMinMaxPlan& plan, const void* input, void* output, bool loose) {
    int64_t cy = 0, cx = 0;
    const DiskKind kind = match_2d_flat_disk(plan, cy, cx);
    if (kind == DiskKind::none) return false;
    // On medium float64 disks, reusing row extrema beats evaluating the
    // full 29-tap disk at each pixel, even with the direct kernel's NEON loads.
    if (kind == DiskKind::disk7 && plan.in_dtype == SM_FLOAT64 &&
        plan.shape.elements < (uint64_t{4} << 20) && cpu_filters_dense_rows(plan))
        return false;
    auto dispatch_t = [&]<class T>() -> bool {
        if (plan.is_max) {
            return kind == DiskKind::disk5 ? run_cpu_flat_disk<T, true, DiskKind::disk5>(plan, input, output, cy, cx, loose)
                                           : run_cpu_flat_disk<T, true, DiskKind::disk7>(plan, input, output, cy, cx, loose);
        }
        return kind == DiskKind::disk5 ? run_cpu_flat_disk<T, false, DiskKind::disk5>(plan, input, output, cy, cx, loose)
                                       : run_cpu_flat_disk<T, false, DiskKind::disk7>(plan, input, output, cy, cx, loose);
    };
    switch (plan.in_dtype) {
    case SM_FLOAT64: return dispatch_t.template operator()<double>();
    case SM_FLOAT32: return dispatch_t.template operator()<float>();
    case SM_BOOL:
    case SM_UINT8: return dispatch_t.template operator()<uint8_t>();
    case SM_INT8: return dispatch_t.template operator()<int8_t>();
    case SM_UINT16: return dispatch_t.template operator()<uint16_t>();
    case SM_INT16: return dispatch_t.template operator()<int16_t>();
    case SM_UINT32: return dispatch_t.template operator()<uint32_t>();
    case SM_INT32: return dispatch_t.template operator()<int32_t>();
    default: return false;
    }
}

BufferPtr run_cpu_dense_minmax(sm_context* context, const DenseMinMaxPlan& plan, const void* input, bool loose) {
    uint64_t bytes = 0;
    if (sm_checked_mul(plan.shape.elements, array::dtype_size(plan.out_dtype), &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "output array byte size overflows");
    BufferPtr result = array::allocate(context, bytes);
    if (!plan.shape.elements) return result;
    void* out_ptr = mutable_data(result.get());
    if (try_cpu_flat_disk(plan, input, out_ptr, loose)) return result;
    if (run_cpu_dense_rows(plan, input, out_ptr, loose)) return result;
    switch (plan.in_dtype) {
    case SM_FLOAT64: dispatch_dense_minmax_in<double>(plan, input, out_ptr); break;
    case SM_FLOAT32: dispatch_dense_minmax_in<float>(plan, input, out_ptr); break;
    case SM_BOOL: dispatch_dense_minmax_in<BoolTag>(plan, input, out_ptr); break;
    case SM_UINT8: dispatch_dense_minmax_in<uint8_t>(plan, input, out_ptr); break;
    case SM_UINT16: dispatch_dense_minmax_in<uint16_t>(plan, input, out_ptr); break;
    case SM_UINT32: dispatch_dense_minmax_in<uint32_t>(plan, input, out_ptr); break;
    case SM_UINT64: dispatch_dense_minmax_in<uint64_t>(plan, input, out_ptr); break;
    case SM_INT8: dispatch_dense_minmax_in<int8_t>(plan, input, out_ptr); break;
    case SM_INT16: dispatch_dense_minmax_in<int16_t>(plan, input, out_ptr); break;
    case SM_INT32: dispatch_dense_minmax_in<int32_t>(plan, input, out_ptr); break;
    case SM_INT64: dispatch_dense_minmax_in<int64_t>(plan, input, out_ptr); break;
    default: throw Error(SM_EINVAL, "unsupported input dtype");
    }
    return result;
}

BufferPtr run_cpu_rank(sm_context* context, const RankPlan& plan, const void* input, bool loose) {
    uint64_t bytes = 0;
    if (sm_checked_mul(plan.shape.elements, array::dtype_size(plan.out_dtype), &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "output array byte size overflows");
    BufferPtr result = array::allocate(context, bytes);
    if (!plan.shape.elements) return result;
    void* out_ptr = mutable_data(result.get());
    if (run_cpu_rank_sliding(plan, input, out_ptr, loose)) return result;
    if (run_cpu_rank_network(plan, input, out_ptr, loose)) return result;
    switch (plan.in_dtype) {
    case SM_FLOAT64: rank_typed<double>(plan, input, out_ptr, loose); break;
    case SM_FLOAT32: rank_typed<float>(plan, input, out_ptr, loose); break;
    case SM_BOOL: rank_typed<BoolTag>(plan, input, out_ptr, loose); break;
    case SM_UINT8: rank_typed<uint8_t>(plan, input, out_ptr, loose); break;
    case SM_UINT16: rank_typed<uint16_t>(plan, input, out_ptr, loose); break;
    case SM_UINT32: rank_typed<uint32_t>(plan, input, out_ptr, loose); break;
    case SM_UINT64: rank_typed<uint64_t>(plan, input, out_ptr, loose); break;
    case SM_INT8: rank_typed<int8_t>(plan, input, out_ptr, loose); break;
    case SM_INT16: rank_typed<int16_t>(plan, input, out_ptr, loose); break;
    case SM_INT32: rank_typed<int32_t>(plan, input, out_ptr, loose); break;
    case SM_INT64: rank_typed<int64_t>(plan, input, out_ptr, loose); break;
    default: throw Error(SM_EINVAL, "unsupported input dtype");
    }
    return result;
}

} // namespace sm::detail::ndimage
