#include "savgol_lines.hpp"

#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <type_traits>
#include <vector>

namespace sm::detail::signal {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using ndimage::Symmetry;
#define SM_UNROLL _Pragma("clang loop unroll(full)")

inline void to_double(const float* in, double* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(in + i);
        vst1q_f64(out + i, vcvt_f64_f32(vget_low_f32(v)));
        vst1q_f64(out + i + 2, vcvt_high_f64_f32(v));
    }
    for (; i < n; ++i) out[i] = in[i];
}
inline void put(double* out, float64x2_t a, float64x2_t b) {
    vst1q_f64(out, a);
    vst1q_f64(out + 2, b);
}
inline void put(float* out, float64x2_t a, float64x2_t b) { vst1q_f32(out, vcvt_high_f32_f64(vcvt_f32_f64(a), b)); }
inline void put(float* out, float32x4_t v) { vst1q_f32(out, v); }
inline void put(double* out, float32x4_t v) {
    vst1q_f64(out, vcvt_f64_f32(vget_low_f32(v)));
    vst1q_f64(out + 2, vcvt_high_f64_f32(v));
}

// ---- double precision --------------------------------------------------------
// Sixteen outputs at a time; x points at the first sample of the first one's
// window. The order and the fused steps are those of correlate_row in
// ndimage/filters_cpu.cpp, which explains them.
constexpr size_t exact_block = 16;

template<Symmetry S>
inline void exact_sums(const double* x, const double* w, size_t taps, float64x2_t (&sum)[8]) {
    if constexpr (S == Symmetry::none) {
        SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vmulq_n_f64(vld1q_f64(x + taps - 1 + 2 * i), w[taps - 1]);
        for (size_t j = 0; j + 1 < taps; ++j) {
            const float64x2_t wj = vdupq_n_f64(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vfmaq_f64(sum[i], vld1q_f64(x + j + 2 * i), wj);
        }
    } else {
        const size_t half = taps / 2, unfused = half >= 10 ? half & ~size_t{7} : 0;
        const auto fold = [&](size_t k, size_t i) __attribute__((always_inline)) {
            const float64x2_t a = vld1q_f64(x + k + 2 * i), b = vld1q_f64(x + taps - 1 - k + 2 * i);
            return S == Symmetry::even ? vaddq_f64(a, b) : vsubq_f64(a, b);
        };
        SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vmulq_n_f64(vld1q_f64(x + half + 2 * i), w[half]);
        size_t k = 0;
        for (; k < unfused; ++k) {
            const float64x2_t wk = vdupq_n_f64(w[k]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vaddq_f64(sum[i], vmulq_f64(fold(k, i), wk));
        }
        for (; k < half; ++k) {
            const float64x2_t wk = vdupq_n_f64(w[k]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vfmaq_f64(sum[i], fold(k, i), wk);
        }
    }
}

template<Symmetry S, class T>
void exact_run(const double* x, const double* w, size_t taps, T* out, size_t n) { // n >= exact_block
    for (size_t at = 0;;) {
        float64x2_t sum[8];
        exact_sums<S>(x + at, w, taps, sum);
        SM_UNROLL for (size_t i = 0; i < 4; ++i) put(out + at + 4 * i, sum[2 * i], sum[2 * i + 1]);
        if (at + exact_block == n) return;
        at = std::min(at + exact_block, n - exact_block); // the last block may overlap its predecessor
    }
}

struct Exact {
    using Sample = double;
    static constexpr size_t block = exact_block;
    const SavgolFilter& filter;
    explicit Exact(const SavgolFilter& f) : filter(f) {}
    template<class T>
    static const double* samples(const T* in, size_t n, std::vector<double>& buffer) {
        if constexpr (std::is_same_v<T, double>) return in;
        buffer.resize(std::max(buffer.size(), n));
        to_double(reinterpret_cast<const float*>(in), buffer.data(), n);
        return buffer.data();
    }
    template<class T>
    void run(const double* x, size_t, T* out, size_t n) {
        const auto w = filter.weights;
        if (filter.symmetry == Symmetry::even) exact_run<Symmetry::even>(x, w, filter.window, out, n);
        else if (filter.symmetry == Symmetry::odd) exact_run<Symmetry::odd>(x, w, filter.window, out, n);
        else exact_run<Symmetry::none>(x, w, filter.window, out, n);
    }
};

// ---- single precision --------------------------------------------------------
// Thirty-two outputs at a time from sums or differences of the samples on both
// sides. The samples of tap k + 4 are those of tap k one vector further on, so
// two taps share one pass over the samples.
constexpr size_t single_block = 32;

template<bool Odd, class T>
inline float32x4_t single_outputs(const float* x, const float* w, size_t taps, T* out, float32x4_t peak) {
    const auto fold = [](float32x4_t a, float32x4_t b) __attribute__((always_inline)) {
        return Odd ? vsubq_f32(a, b) : vaddq_f32(a, b);
    };
    // Two partial sums, each from the outermost taps inwards, so that most
    // additions round values well below the result; the centre comes last.
    const size_t half = taps / 2;
    float32x4_t sum[8], other[8];
    SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = other[i] = vdupq_n_f32(0.0f);
    size_t k = 0;
    for (; k + 8 <= half; k += 8) {
        for (size_t m = 0; m < 4; ++m) {
            const float *a = x + k + m, *b = x + taps - 1 - k - m;
            const float32x4_t far = vdupq_n_f32(w[k + m]), near = vdupq_n_f32(w[k + m + 4]);
            float32x4_t below = vld1q_f32(a), above = vld1q_f32(b - 4);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) {
                const float32x4_t next_below = vld1q_f32(a + 4 * (i + 1)), next_above = vld1q_f32(b + 4 * i);
                sum[i] = vfmaq_f32(sum[i], fold(below, next_above), far);
                other[i] = vfmaq_f32(other[i], fold(next_below, above), near);
                below = next_below;
                above = next_above;
            }
        }
    }
    for (; k < half; ++k) {
        const float *a = x + k, *b = x + taps - 1 - k;
        const float32x4_t wk = vdupq_n_f32(w[k]);
        SM_UNROLL for (size_t i = 0; i < 8; ++i)
            sum[i] = vfmaq_f32(sum[i], fold(vld1q_f32(a + 4 * i), vld1q_f32(b + 4 * i)), wk);
    }
    if (taps % 2) {
        SM_UNROLL for (size_t i = 0; i < 8; ++i) other[i] = vfmaq_n_f32(other[i], vld1q_f32(x + half + 4 * i), w[half]);
    }
    SM_UNROLL for (size_t i = 0; i < 8; ++i) sum[i] = vaddq_f32(sum[i], other[i]);
    SM_UNROLL for (size_t i = 0; i < 8; ++i) {
        put(out + 4 * i, sum[i]);
        peak = vmaxq_f32(peak, vabsq_f32(sum[i]));
    }
    return peak;
}

template<bool Odd, class T>
float single_run(const float* x, const float* w, size_t taps, T* out, size_t n) { // n >= single_block
    float32x4_t peak = vdupq_n_f32(0.0f); // NaN once an output is NaN
    for (size_t at = 0;;) {
        peak = single_outputs<Odd>(x + at, w, taps, out + at, peak);
        if (at + single_block == n) return vmaxvq_f32(peak);
        at = std::min(at + single_block, n - single_block);
    }
}

float largest(const float* x, size_t n) {
    float32x4_t peak[4] = {};
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
        SM_UNROLL for (size_t j = 0; j < 4; ++j) peak[j] = vmaxq_f32(peak[j], vabsq_f32(vld1q_f32(x + i + 4 * j)));
    float result = vmaxvq_f32(vmaxq_f32(vmaxq_f32(peak[0], peak[1]), vmaxq_f32(peak[2], peak[3])));
    for (; i < n; ++i) result = std::max(std::fabs(x[i]), result);
    return result;
}

struct Single {
    using Sample = float;
    static constexpr size_t block = single_block;
    const SavgolFilter& filter;
    std::vector<float> weights;
    float input_peak = 0.0f, output_peak = 0.0f;
    bool finite = true;
    explicit Single(const SavgolFilter& f) : filter(f), weights(f.weights, f.weights + f.window) {}
    template<class T>
    static const float* samples(const T* in, size_t n, std::vector<float>& buffer) {
        if constexpr (std::is_same_v<T, float>) return in;
        buffer.resize(std::max(buffer.size(), n));
        for (size_t i = 0; i < n; ++i) buffer[i] = static_cast<float>(in[i]);
        return buffer.data();
    }
    template<class T>
    void run(const float* x, size_t samples, T* out, size_t n) {
        input_peak = std::max(input_peak, largest(x, samples));
        const float peak = filter.symmetry == Symmetry::odd
                               ? single_run<true>(x, weights.data(), filter.window, out, n)
                               : single_run<false>(x, weights.data(), filter.window, out, n);
        if (peak <= FLT_MAX) output_peak = std::max(output_peak, peak);
        else finite = false;
    }
};

// ---- lines -------------------------------------------------------------------
// The outputs of one end of a line from its `window` samples there. False if
// one is not finite, or if SciPy's fit in the precision of the samples could
// overflow on the way to them.
template<class T>
bool fitted_end(const double* map, size_t half, size_t window, const T* x, T* out) {
    constexpr T limit = std::is_same_v<T, float> ? 0x1p100f : static_cast<T>(0x1p1000);
    bool finite = true;
    for (size_t j = 0; j < window; ++j) finite &= std::fabs(x[j]) <= limit;
    for (size_t r = 0; r < half; ++r) {
        const double* const w = map + r * window;
        float64x2_t sum[4] = {};
        size_t j = 0;
        for (; j + 8 <= window; j += 8) {
            float64x2_t v[4];
            if constexpr (std::is_same_v<T, double>) {
                SM_UNROLL for (size_t i = 0; i < 4; ++i) v[i] = vld1q_f64(x + j + 2 * i);
            } else {
                const float32x4_t lo = vld1q_f32(x + j), hi = vld1q_f32(x + j + 4);
                v[0] = vcvt_f64_f32(vget_low_f32(lo)), v[1] = vcvt_high_f64_f32(lo);
                v[2] = vcvt_f64_f32(vget_low_f32(hi)), v[3] = vcvt_high_f64_f32(hi);
            }
            SM_UNROLL for (size_t i = 0; i < 4; ++i) sum[i] = vfmaq_f64(sum[i], v[i], vld1q_f64(w + j + 2 * i));
        }
        double total = vaddvq_f64(vaddq_f64(vaddq_f64(sum[0], sum[1]), vaddq_f64(sum[2], sum[3])));
        for (; j < window; ++j) total = std::fma(static_cast<double>(x[j]), w[j], total);
        out[r] = static_cast<T>(total);
        finite &= std::isfinite(out[r]);
    }
    return finite;
}

template<class Engine, class T, class Finish>
bool filter_lines(const SavgolFilter& filter, const T* in, T* out, uint64_t lines, uint64_t length, Finish&& finish) {
    using Sample = typename Engine::Sample;
    constexpr uint64_t longest_run = 8192;  // outputs, whose samples fit in the first-level cache
    const size_t window = filter.window, half = window / 2;
    const bool fitted = filter.left != nullptr;
    const uint64_t head = fitted ? half : filter.before, tail = fitted ? half : window - 1 - filter.before;
    const uint64_t inner = length - head - tail, runs = (inner + longest_run - 1) / longest_run;
    const uint64_t items = lines * runs, claim = std::max<uint64_t>(1, 32768 * runs / length);
    std::atomic<uint64_t> next{0};
    std::atomic<bool> good{true};
    const unsigned lanes = static_cast<unsigned>(std::min<uint64_t>(
        parallel::choose_lanes(lines * length * (half + 1), uint64_t{1} << 18), (items + claim - 1) / claim));
    parallel::run_lanes(lanes, [&](unsigned) {
        Engine engine(filter);
        std::vector<Sample> buffer, ends;
        std::vector<T> result;
        bool finite = true;
        for (uint64_t first; (first = next.fetch_add(claim)) < items && good.load(std::memory_order_relaxed);) {
            for (uint64_t item = first; item < std::min(items, first + claim); ++item) {
                const uint64_t line = item / runs, run = item % runs;
                const T* const x = in + line * length;
                T* const y = out + line * length;
                const uint64_t begin = head + inner * run / runs, end = head + inner * (run + 1) / runs;
                const size_t n = end - begin, reach = n + window - 1;
                engine.run(Engine::samples(x + begin - filter.before, reach, buffer), reach, y + begin, n);
                if (fitted) {
                    if (run == 0) finite &= fitted_end(filter.left, half, window, x, y);
                    if (run + 1 == runs) finite &= fitted_end(filter.right, half, window, x + length - window, y + length - half);
                    continue;
                }
                // Whole blocks over the extended line; the surplus is dropped.
                const auto extended = [&](uint64_t from, size_t outputs) {
                    ends.resize(outputs + window - 1);
                    result.resize(outputs);
                    for (size_t t = 0; t < ends.size(); ++t) {
                        int64_t at = static_cast<int64_t>(from + t) - static_cast<int64_t>(filter.before);
                        if (at < 0 || at >= static_cast<int64_t>(length))
                            at = ndimage::extend(at, static_cast<int64_t>(length), filter.mode);
                        ends[t] = static_cast<Sample>(at < 0 ? filter.cval : static_cast<double>(x[at]));
                    }
                    engine.run(ends.data(), ends.size(), result.data(), outputs);
                };
                if (run == 0 && head) {
                    extended(0, std::max<size_t>(head, Engine::block));
                    std::copy_n(result.data(), head, y);
                }
                if (run + 1 == runs && tail) {
                    const size_t outputs = std::max<size_t>(tail, Engine::block);
                    extended(length - outputs, outputs);
                    std::copy_n(result.data() + outputs - tail, tail, y + length - tail);
                }
            }
            if (!finite) good.store(false, std::memory_order_relaxed);
        }
        finish(engine);
    });
    return good.load();
}
} // namespace

template<class T>
bool savgol_exact(const SavgolFilter& filter, const T* in, T* out, uint64_t lines, uint64_t length) {
    return filter_lines<Exact>(filter, in, out, lines, length, [](const Exact&) {});
}

template<class T>
bool savgol_single(const SavgolFilter& filter, const T* in, T* out, uint64_t lines, uint64_t length) {
    // The rounding errors stay below 3.1e-7 of the largest result, no more than
    // on the Metal engine, under these conditions (tried on noise, waves,
    // offsets, steps and spikes): folded taps, no window beyond 255, weights
    // that do not cancel each other on a constant signal unless the folding
    // removes it first, and results of at least 1/16 of their products.
    if (filter.symmetry == Symmetry::none || filter.window > 255) return false;
    double gain = 0.0, sum = 0.0;
    for (size_t j = 0; j < filter.window; ++j) {
        gain += std::fabs(filter.weights[j]);
        sum += filter.weights[j];
    }
    if (!(gain >= 0x1p-40 && gain <= 0x1p40)) return false;
    if (filter.symmetry == Symmetry::even && std::fabs(sum) < gain / 4) return false;
    std::atomic<float> input_peak{0.0f}, output_peak{0.0f};
    std::atomic<bool> finite{true};
    const auto raise = [](std::atomic<float>& peak, float value) {
        for (float seen = peak.load(); seen < value && !peak.compare_exchange_weak(seen, value);) {}
    };
    if (!filter_lines<Single>(filter, in, out, lines, length, [&](const Single& engine) {
            raise(input_peak, engine.input_peak);
            raise(output_peak, engine.output_peak);
            if (!engine.finite) finite.store(false);
        }))
        return false;
    const float x = input_peak.load(), y = output_peak.load();
    return finite.load() && x >= 0x1p-80f && x <= 0x1p80f && y >= gain * x / 16;
}
#else
template<class T>
bool savgol_exact(const SavgolFilter&, const T*, T*, uint64_t, uint64_t) { return false; }
template<class T>
bool savgol_single(const SavgolFilter&, const T*, T*, uint64_t, uint64_t) { return false; }
#endif
template bool savgol_exact(const SavgolFilter&, const float*, float*, uint64_t, uint64_t);
template bool savgol_exact(const SavgolFilter&, const double*, double*, uint64_t, uint64_t);
template bool savgol_single(const SavgolFilter&, const float*, float*, uint64_t, uint64_t);
template bool savgol_single(const SavgolFilter&, const double*, double*, uint64_t, uint64_t);
} // namespace sm::detail::signal
