#pragma once
// What the linear filters take on either route, for the router: in double
// precision on the cores, bit for bit what SciPy computes (filters_cpu*.cpp),
// or in single precision, for which the cores and the GPU share the array
// (filters_gpu_fir.cpp) or the GPU has it alone.
//
// Both pass the array through the caches once for a plane or less, and most of
// the time is memory traffic: single precision pays with many taps, not with
// large arrays as such. Fitted to arrays of 512^2 to 8192^2, volumes of 128^3 to
// 384^3 and lines of 2^20 and 2^24 samples on an M1 Ultra (16 performance cores,
// 64-core GPU), where most calls take within a quarter of this. The figures are
// constants: the same call has to take the same route every time.
#include "core/router.hpp"
#include "filters.hpp"

namespace sm::detail::ndimage {
struct LinearPlan {
    const array::Shape& shape;
    uint32_t in_dtype, out_dtype;
    const std::vector<std::vector<Pass>>& chains;
};
double exact_time(const LinearPlan&);
// `covered`: the cores have single-precision kernels for the plan (fir::lanes_cover).
// `resident`: the input lies in device memory (see find_owned).
double single_time(const LinearPlan&, bool covered, bool resident);
// Whether the block kernels of filters_gpu_fir.cpp beat the general ones on the GPU. They do on images;
// on volumes they make up for the memory they jump about in with many taps, or by sharing passes.
bool blocks_pay(const LinearPlan&);
constexpr double worth_of_digits = 36e3; // nanoseconds that are not worth losing some of them for
} // namespace sm::detail::ndimage
