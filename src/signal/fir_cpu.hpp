#pragma once
// Direct 1-D correlation of real arrays on the CPU.
#include <cstdint>

namespace sm::detail::signal {
struct Fir {
    int64_t input = 0;   // samples of x
    int64_t taps = 0;    // weights w
    int64_t start = 0;   // out[c] = sum over k of w[k] x[c + start + k], over the samples that exist
    int64_t outputs = 0;
};
// Every output is a chain of fused multiply-adds from +0 in the order of k,
// exactly as in dense_correlate::run_cpu with StencilSpec::omit_oob, so the
// results of the two are the same bits. T is float or double.
template <class T>
void run_fir(const Fir& fir, const T* x, const T* w, T* out);
} // namespace sm::detail::signal
