// Direct 1-D correlation on the CPU, blocked for registers: the accumulators
// of 16 vectors of consecutive outputs stay in registers over all taps, so a
// fused multiply-add costs one load and nothing else.
#include "fir_cpu.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::signal {
namespace {

inline float fused(float x, float w, float sum) noexcept { return __builtin_fmaf(x, w, sum); }
inline double fused(double x, double w, double sum) noexcept { return __builtin_fma(x, w, sum); }

#if defined(__ARM_NEON)
template <class T> struct Neon;
template <> struct Neon<float> {
    using Vector = float32x4_t;
    static constexpr int64_t width = 4;
    static Vector load(const float* p) noexcept { return vld1q_f32(p); }
    static void store(float* p, Vector v) noexcept { vst1q_f32(p, v); }
    static Vector zero() noexcept { return vdupq_n_f32(0.0f); }
    template <int Lane> static Vector fused(Vector sum, Vector x, Vector w) noexcept { return vfmaq_laneq_f32(sum, x, w, Lane); }
    static Vector fused_scalar(Vector sum, Vector x, float w) noexcept { return vfmaq_n_f32(sum, x, w); }
};
template <> struct Neon<double> {
    using Vector = float64x2_t;
    static constexpr int64_t width = 2;
    static Vector load(const double* p) noexcept { return vld1q_f64(p); }
    static void store(double* p, Vector v) noexcept { vst1q_f64(p, v); }
    static Vector zero() noexcept { return vdupq_n_f64(0.0); }
    template <int Lane> static Vector fused(Vector sum, Vector x, Vector w) noexcept { return vfmaq_laneq_f64(sum, x, w, Lane); }
    static Vector fused_scalar(Vector sum, Vector x, double w) noexcept { return vfmaq_n_f64(sum, x, w); }
};

// Taps [0, last) of Blocks * width consecutive outputs, whose samples for
// these taps all exist; x is the first output's sample for tap 0. Goes on from
// the sums in `out` if some taps came before.
template <class T, int64_t Blocks>
inline void add_taps(const T* __restrict x, const T* __restrict w, int64_t last, bool started, T* __restrict out) noexcept {
    using N = Neon<T>;
    typename N::Vector sum[Blocks];
#pragma clang loop unroll(full)
    for (int64_t b = 0; b < Blocks; ++b) sum[b] = started ? N::load(out + b * N::width) : N::zero();
    int64_t k = 0;
    const auto tap = [&]<int Lane>(typename N::Vector weights, const T* at) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
        for (int64_t b = 0; b < Blocks; ++b) sum[b] = N::template fused<Lane>(sum[b], N::load(at + b * N::width), weights);
    };
    for (; k + N::width <= last; k += N::width) {
        const typename N::Vector weights = N::load(w + k);
        tap.template operator()<0>(weights, x + k);
        tap.template operator()<1>(weights, x + k + 1);
        if constexpr (N::width == 4) {
            tap.template operator()<2>(weights, x + k + 2);
            tap.template operator()<3>(weights, x + k + 3);
        }
    }
    for (; k < last; ++k) {
#pragma clang loop unroll(full)
        for (int64_t b = 0; b < Blocks; ++b) sum[b] = N::fused_scalar(sum[b], N::load(x + k + b * N::width), w[k]);
    }
#pragma clang loop unroll(full)
    for (int64_t b = 0; b < Blocks; ++b) N::store(out + b * N::width, sum[b]);
}

// The same for one tap and a contiguous span of outputs.
template <class T> inline void add_tap(const T* x, T weight, int64_t end, T* out) noexcept {
    using N = Neon<T>;
    int64_t begin = 0;
    for (; begin + N::width <= end; begin += N::width)
        N::store(out + begin, N::fused_scalar(N::load(out + begin), N::load(x + begin), weight));
    for (; begin < end; ++begin) out[begin] = fused(x[begin], weight, out[begin]);
}
#endif

template <class T>
void scalar_outputs(const Fir& fir, const T* x, const T* w, T* out, int64_t begin, int64_t end) noexcept {
    for (int64_t c = begin; c < end; ++c) {
        const int64_t first = std::max<int64_t>(0, -(c + fir.start)), last = std::min(fir.taps, fir.input - (c + fir.start));
        T sum = 0;
        for (int64_t k = first; k < last; ++k) sum = fused(x[c + fir.start + k], w[k], sum);
        out[c] = sum;
    }
}

#if defined(__ARM_NEON)
// Outputs from c on in blocks, as many as fit before `end`; returns the first one left. Near the
// ends of the input each output of a block misses one tap less or more than the one before: these
// taps come one at a time, before and after the taps that all outputs of the block have.
template <class T, int64_t Blocks>
inline int64_t blocked_outputs(const Fir& fir, const T* x, const T* w, T* out, int64_t c, int64_t end) noexcept {
    constexpr int64_t size = Blocks * Neon<T>::width;
    for (; c + size <= end; c += size) {
        const int64_t at = c + fir.start; // the first output's sample for tap 0
        const int64_t first = std::max<int64_t>(0, -at), last = std::min(fir.taps, fir.input - at - (size - 1));
        if (first == 0 && last == fir.taps) {
            add_taps<T, Blocks>(x + at, w, last, false, out + c);
            continue;
        }
        if (first >= last) {
            scalar_outputs(fir, x, w, out, c, c + size);
            continue;
        }
        const int64_t earliest = std::max<int64_t>(0, first - (size - 1)), latest = std::min(fir.taps, fir.input - at);
        std::fill(out + c, out + c + size, T{0});
        // At the left edge, shift the output rather than forming a pointer
        // before x. The first common tap starts at the first in-bounds sample.
        for (int64_t k = earliest; k < first; ++k) {
            const int64_t skip = -(at + k);
            add_tap(x, w[k], size - skip, out + c + skip);
        }
        add_taps<T, Blocks>(x + (at + first), w + first, last - first, true, out + c);
        for (int64_t k = last; k < latest; ++k) add_tap(x + (at + k), w[k], fir.input - at - k, out + c);
    }
    return c;
}
#endif

} // namespace

template <class T>
void run_fir(const Fir& fir, const T* x, const T* w, T* out) {
    // One more lane shortens the work W to W / lanes but costs a wake-up: W / lanes + wake * lanes is
    // least at sqrt(W / wake). Times in ns on an M1 Ultra.
    constexpr double product = sizeof(T) == 8 ? 0.067 : 0.033, wake = 4300;
    const double work = static_cast<double>(fir.outputs) * static_cast<double>(std::max<int64_t>(fir.taps, 8)) * product;
    const auto lanes = static_cast<unsigned>(std::clamp<double>(std::round(std::sqrt(work / wake)), 1, parallel::hardware_lanes()));
    // Pieces small enough to even out the lanes, large enough to hide the ends of the blocks.
    const int64_t piece = std::max<int64_t>(64 * static_cast<int64_t>(16 / sizeof(T)),
                                            (fir.outputs / (int64_t{lanes} * 8) + 255) / 256 * 256);
    const int64_t pieces = (fir.outputs + piece - 1) / piece;
    std::atomic<int64_t> next{0};
    parallel::run_lanes(std::min<unsigned>(lanes, static_cast<unsigned>(std::min<int64_t>(pieces, parallel::max_lanes))), [&](unsigned) {
        for (;;) {
            const int64_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= pieces) return;
            const int64_t end = std::min((index + 1) * piece, fir.outputs);
            int64_t c = index * piece;
#if defined(__ARM_NEON)
            c = blocked_outputs<T, 16>(fir, x, w, out, c, end);
            c = blocked_outputs<T, 4>(fir, x, w, out, c, end);
            c = blocked_outputs<T, 1>(fir, x, w, out, c, end);
#endif
            scalar_outputs(fir, x, w, out, c, end);
        }
    });
}
template void run_fir<float>(const Fir&, const float*, const float*, float*);
template void run_fir<double>(const Fir&, const double*, const double*, double*);

} // namespace sm::detail::signal
