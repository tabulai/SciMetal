#pragma once
// What the engines for rank filters share: the type they compare samples in,
// and the selection that reproduces SciPy's bit for bit, one window at a time.
#include "core/array.hpp"
#include "order_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sm::detail::ndimage {

// The type in which samples are compared: unsigned integers after flipping the
// sign bit, and double for 64-bit integers, as SciPy compares them.
template<class In> struct Samples {
    using T = std::conditional_t<sizeof(In) == 8, double,
              std::conditional_t<std::is_floating_point_v<In>, In, std::make_unsigned_t<std::conditional_t<std::is_integral_v<In>, In, int>>>>;
    static SM_SIMD_INLINE T load(In x) noexcept {
        if constexpr (std::is_signed_v<In> && std::is_integral_v<In> && sizeof(In) < 8)
            return static_cast<T>(static_cast<T>(x) ^ (T{1} << (8 * sizeof(In) - 1)));
        else return static_cast<T>(x);
    }
    static SM_SIMD_INLINE In value(T x) noexcept {
        if constexpr (std::is_same_v<In, T>) return x;
        else if constexpr (sizeof(In) == 8) return array::cast_double_ndimage<In>(x);
        else return static_cast<In>(static_cast<T>(x ^ (T{1} << (8 * sizeof(In) - 1))));
    }
};

// The scalar selections below meet NaNs and zeros of either sign in SciPy's
// order. `buffer` holds the window in footprint order and is reordered.

// Exact replica of SciPy's NI_Select (ni_filters.c lines 675-708) for NaN-safe bit-identity.
inline double scipy_ni_select(double* buffer, int64_t min_i, int64_t max_i, int64_t rank) noexcept {
    while (min_i != max_i) {
        const double x = buffer[min_i];
        int64_t ii = min_i - 1;
        int64_t jj = max_i + 1;
        for (;;) {
            do {
                --jj;
            } while (buffer[jj] > x);
            do {
                ++ii;
            } while (buffer[ii] < x);
            if (ii < jj) {
                const double t = buffer[ii];
                buffer[ii] = buffer[jj];
                buffer[jj] = t;
            } else {
                break;
            }
        }
        const int64_t left_count = jj - min_i + 1;
        if (rank < left_count) {
            max_i = jj;
        } else {
            min_i = jj + 1;
            rank -= left_count;
        }
    }
    return buffer[min_i];
}

// Optimal 19-comparator median-of-9 for finite doubles (bit-exact order statistic).
inline double median9_finite(double* b) noexcept {
    auto cas = [](double& a, double& c) noexcept {
        if (c < a) {
            const double t = a;
            a = c;
            c = t;
        }
    };
    cas(b[0], b[1]); cas(b[1], b[2]); cas(b[0], b[1]);
    cas(b[3], b[4]); cas(b[4], b[5]); cas(b[3], b[4]);
    cas(b[6], b[7]); cas(b[7], b[8]); cas(b[6], b[7]);
    const double max_min = std::max(std::max(b[0], b[3]), b[6]);
    const double min_max = std::min(std::min(b[2], b[5]), b[8]);
    cas(b[1], b[4]); cas(b[4], b[7]); cas(b[1], b[4]);
    const double med_mid = b[4];
    double f[3] = {max_min, med_mid, min_max};
    cas(f[0], f[1]); cas(f[1], f[2]); cas(f[0], f[1]);
    return f[1];
}

// The order of NaNs and zeros of both signs, if the window holds any: it shows in the result.
enum class Order {
    any,       // it holds none
    scipy,     // as SciPy's selection happens to meet them
    nans_last  // as numpy.sort has it; zeros in any order
};
inline double select_rank(double* buffer, size_t count, size_t rank, Order order) {
    if (order == Order::scipy)
        return scipy_ni_select(buffer, 0, static_cast<int64_t>(count) - 1, static_cast<int64_t>(rank));
    if (order == Order::nans_last) {
        double* const numbers = std::partition(buffer, buffer + count, [](double x) { return x == x; });
        if (rank >= static_cast<size_t>(numbers - buffer)) return buffer[rank];
        std::nth_element(buffer, buffer + rank, numbers);
        return buffer[rank];
    }
    if (count == 9 && rank == 4) return median9_finite(buffer);
    std::nth_element(buffer, buffer + rank, buffer + count);
    return buffer[rank];
}

} // namespace sm::detail::ndimage
