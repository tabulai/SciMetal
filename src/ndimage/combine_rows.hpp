#pragma once
// What SciPy's morphology does with two filtered arrays and the input,
// element by element in the array's own type. Integers wrap around.
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sm::detail::ndimage {

// none: a. subtract: a - b. laplace: ((a + b) - x) - x. exclusive_or: of two bool arrays.
enum class Combine : uint8_t { none, subtract, laplace, exclusive_or };

template<class T>
void combine_row(Combine combine, const T* __restrict a, const T* __restrict b, const T* __restrict x, T* __restrict out, size_t n) {
    if (combine == Combine::exclusive_or) {
        for (size_t i = 0; i < n; ++i) out[i] = static_cast<T>((a[i] != 0) ^ (b[i] != 0));
        return;
    }
    if constexpr (std::is_floating_point_v<T>) {
        if (combine == Combine::laplace) for (size_t i = 0; i < n; ++i) out[i] = ((a[i] + b[i]) - x[i]) - x[i];
        else for (size_t i = 0; i < n; ++i) out[i] = a[i] - b[i];
    } else {
        using Bits = std::make_unsigned_t<T>;
        using U = std::conditional_t<(sizeof(T) < sizeof(unsigned)), unsigned, Bits>;
        const auto as = [](T v) { return static_cast<U>(static_cast<Bits>(v)); };
        const auto back = [](U v) { return static_cast<T>(static_cast<Bits>(v)); };
        if (combine == Combine::laplace) for (size_t i = 0; i < n; ++i) out[i] = back(as(a[i]) + as(b[i]) - as(x[i]) - as(x[i]));
        else for (size_t i = 0; i < n; ++i) out[i] = back(as(a[i]) - as(b[i]));
    }
}

} // namespace sm::detail::ndimage
