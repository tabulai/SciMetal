#pragma once
// Reference transforms in double precision with scipy.fft's semantics, for the
// tests of the GPU engines.
#include "sm_fft.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "test failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

using Complex = std::complex<double>;

inline Complex unit(int64_t k, int64_t n, bool inverse) {
    k %= n;
    if (k < 0) k += n;
    const double angle = (inverse ? 2.0 : -2.0) * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n);
    return {std::cos(angle), std::sin(angle)};
}

inline void radix2(std::vector<Complex>& x, bool inverse) {
    const size_t n = x.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    for (size_t length = 2; length <= n; length <<= 1) {
        std::vector<Complex> roots(length / 2);
        for (size_t k = 0; k < length / 2; ++k) roots[k] = unit(static_cast<int64_t>(k), static_cast<int64_t>(length), inverse);
        for (size_t start = 0; start < n; start += length) {
            for (size_t k = 0; k < length / 2; ++k) {
                const Complex a = x[start + k], b = x[start + k + length / 2] * roots[k];
                x[start + k] = a + b;
                x[start + k + length / 2] = a - b;
            }
        }
    }
}

// Unnormalised DFT with exp(-/+ 2 pi i jk/n): direct for short inputs, radix 2
// for powers of two, Bluestein's algorithm over radix 2 otherwise.
inline std::vector<Complex> dft(const std::vector<Complex>& x, bool inverse) {
    const int64_t n = static_cast<int64_t>(x.size());
    if (std::has_single_bit(x.size())) {
        std::vector<Complex> y = x;
        radix2(y, inverse);
        return y;
    }
    if (n <= 256) {
        std::vector<Complex> y(x.size());
        for (int64_t k = 0; k < n; ++k) {
            Complex sum = 0;
            for (int64_t j = 0; j < n; ++j) sum += x[static_cast<size_t>(j)] * unit(j * k, n, inverse);
            y[static_cast<size_t>(k)] = sum;
        }
        return y;
    }
    // x[j] w^(jk) = c[k] (x[j] c[j]) conj(c[k - j]) with c[m] = exp(-/+ i pi m^2 / n).
    const size_t m = std::bit_ceil(static_cast<size_t>(2 * n - 1));
    std::vector<Complex> chirp(x.size()), a(m, Complex(0)), b(m, Complex(0));
    for (int64_t j = 0; j < n; ++j) chirp[static_cast<size_t>(j)] = unit(j * j, 2 * n, inverse);
    for (int64_t j = 0; j < n; ++j) {
        a[static_cast<size_t>(j)] = x[static_cast<size_t>(j)] * chirp[static_cast<size_t>(j)];
        b[static_cast<size_t>(j)] = std::conj(chirp[static_cast<size_t>(j)]);
        if (j) b[m - static_cast<size_t>(j)] = b[static_cast<size_t>(j)];
    }
    radix2(a, false);
    radix2(b, false);
    for (size_t i = 0; i < m; ++i) a[i] *= b[i];
    radix2(a, true);
    std::vector<Complex> y(x.size());
    for (int64_t k = 0; k < n; ++k)
        y[static_cast<size_t>(k)] = chirp[static_cast<size_t>(k)] * a[static_cast<size_t>(k)] / static_cast<double>(m);
    return y;
}

// --- Arrays -------------------------------------------------------------------
struct Tensor {
    std::vector<uint64_t> shape;
    std::vector<Complex> data;  // real arrays keep zero imaginary parts
    uint64_t size() const {
        uint64_t total = 1;
        for (const uint64_t extent : shape) total *= extent;
        return total;
    }
};

inline uint64_t random_state = 0x9E3779B97F4A7C15ull;
inline double uniform() {  // xorshift64*, in [-1, 1)
    random_state ^= random_state >> 12;
    random_state ^= random_state << 25;
    random_state ^= random_state >> 27;
    return static_cast<double>((random_state * 0x2545F4914F6CDD1Dull) >> 11) / 4503599627370496.0 - 1.0;
}

// Values are rounded to single precision so that both precisions transform
// exactly the same numbers.
inline Tensor random_tensor(std::vector<uint64_t> shape, bool complex) {
    Tensor tensor;
    tensor.shape = std::move(shape);
    tensor.data.resize(tensor.size());
    for (Complex& value : tensor.data)
        value = {static_cast<float>(uniform()), complex ? static_cast<float>(uniform()) : 0.0f};
    return tensor;
}

// Applies f to every 1-D line of `tensor` along `axis`, which may change length.
template<class Function> Tensor along(const Tensor& tensor, size_t axis, uint64_t new_length, Function&& f) {
    Tensor result;
    result.shape = tensor.shape;
    result.shape[axis] = new_length;
    result.data.resize(result.size());
    uint64_t inner = 1;
    for (size_t i = axis + 1; i < tensor.shape.size(); ++i) inner *= tensor.shape[i];
    const uint64_t length = tensor.shape[axis], outer = tensor.size() / (length * inner);
    std::vector<Complex> line(length);
    for (uint64_t o = 0; o < outer; ++o) {
        for (uint64_t i = 0; i < inner; ++i) {
            for (uint64_t k = 0; k < length; ++k) line[k] = tensor.data[(o * length + k) * inner + i];
            const std::vector<Complex> out = f(line);
            CHECK(out.size() == new_length);
            for (uint64_t k = 0; k < new_length; ++k) result.data[(o * new_length + k) * inner + i] = out[k];
        }
    }
    return result;
}

inline std::vector<Complex> resized(std::vector<Complex> line, uint64_t length) {
    line.resize(length, Complex(0));
    return line;
}

// scipy.fft's semantics for one call, in double precision.
inline Tensor reference(const Tensor& input, uint32_t kind, uint32_t norm, const std::vector<uint32_t>& axes, uint64_t n) {
    const size_t last = input.shape.size() - 1;
    const bool inverse = kind == SM_FFT_INVERSE || kind == SM_FFT_C2R;
    const bool has_last = std::find(axes.begin(), axes.end(), static_cast<uint32_t>(last)) != axes.end();
    if (!n) n = kind == SM_FFT_C2R ? 2 * (input.shape[last] - 1) : input.shape[last];
    Tensor work = input;
    double total = 1.0;
    const auto inner_axes = [&] {
        for (const uint32_t axis : axes) {
            if (axis == last) continue;
            total *= static_cast<double>(work.shape[axis]);
            work = along(work, axis, work.shape[axis], [&](const std::vector<Complex>& line) { return dft(line, inverse); });
        }
    };
    if (inverse) inner_axes();
    if (has_last) {
        total *= static_cast<double>(n);
        if (kind == SM_FFT_C2R) {
            work = along(work, last, n, [&](const std::vector<Complex>& line) {
                // The Hermitian spectrum of the first n/2 + 1 points; imaginary
                // parts SciPy ignores (x[0], and x[n/2] for even n) are dropped.
                const std::vector<Complex> half = resized(line, n / 2 + 1);
                std::vector<Complex> full(n);
                for (uint64_t k = 0; k <= n / 2; ++k) full[k] = half[k];
                full[0] = full[0].real();
                if (n % 2 == 0) full[n / 2] = full[n / 2].real();
                for (uint64_t k = 1; k < n - n / 2; ++k) full[n - k] = std::conj(half[k]);
                std::vector<Complex> out = dft(full, true);
                for (Complex& value : out) value = value.real();
                return out;
            });
        } else if (kind == SM_FFT_R2C) {
            work = along(work, last, n / 2 + 1, [&](const std::vector<Complex>& line) {
                return resized(dft(resized(line, n), false), n / 2 + 1);
            });
        } else {
            work = along(work, last, n, [&](const std::vector<Complex>& line) { return dft(resized(line, n), inverse); });
        }
    }
    if (!inverse) inner_axes();
    const double scale = norm == SM_FFT_NORM_ORTHO ? 1.0 / std::sqrt(total)
                         : (norm == SM_FFT_NORM_FORWARD) != inverse ? 1.0 / total : 1.0;
    for (Complex& value : work.data) value *= scale;
    return work;
}

inline bool is_complex(uint32_t dtype) { return dtype == SM_COMPLEX64 || dtype == SM_COMPLEX128; }
inline bool is_double(uint32_t dtype) { return dtype == SM_FLOAT64 || dtype == SM_COMPLEX128; }

inline std::vector<uint8_t> pack(const Tensor& tensor, uint32_t dtype) {
    const size_t scalars = tensor.data.size() * (is_complex(dtype) ? 2 : 1);
    std::vector<uint8_t> bytes(scalars * (is_double(dtype) ? 8 : 4));
    for (size_t i = 0; i < tensor.data.size(); ++i) {
        const double parts[2] = {tensor.data[i].real(), tensor.data[i].imag()};
        for (size_t part = 0; part < (is_complex(dtype) ? 2u : 1u); ++part) {
            const size_t index = i * (is_complex(dtype) ? 2 : 1) + part;
            if (is_double(dtype)) std::memcpy(bytes.data() + index * 8, &parts[part], 8);
            else {
                const float value = static_cast<float>(parts[part]);
                std::memcpy(bytes.data() + index * 4, &value, 4);
            }
        }
    }
    return bytes;
}

inline double relative_error(const Tensor& got, const Tensor& expected) {
    CHECK(got.shape == expected.shape);
    long double difference = 0, norm = 0;
    for (size_t i = 0; i < got.data.size(); ++i) {
        difference += std::norm(got.data[i] - expected.data[i]);
        norm += std::norm(expected.data[i]);
    }
    return static_cast<double>(std::sqrt(difference / std::max<long double>(norm, 1e-300L)));
}
