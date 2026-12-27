#ifndef SM_SPECIAL_H
#define SM_SPECIAL_H
#include "sm_array.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Voigt profiles of broadcast-compatible, C-contiguous float32 arrays.
 * A scalar is expressed as a one-element array. Fast and refined use a
 * float32 approximation for finite |x| <= 1e8, with each width either zero
 * or in [1e-8, 1e8]. Lines, along which only x varies, are interpolated on the
 * CPU from a table made for their widths; SM_EXECUTION_AUTO chooses between
 * that and the Metal kernel, which takes any broadcast shape. The kernel
 * leaves subnormal inputs and Gaussian tails near underflow to the reference
 * implementation. Unsupported calls, including strict precision and
 * SM_EXECUTION_CPU for anything but lines, return SM_ENOTSUP without
 * publishing outputs.
 * Inputs, route options and optional info use SM_ARRAY_ABI_VERSION. */
sm_status sm_special_voigt_profile(sm_context* context, const sm_array* x,
                                   const sm_array* sigma, const sm_array* gamma,
                                   const sm_route_options* route, sm_array_result* out,
                                   sm_route_info* info);

#ifdef __cplusplus
}
#endif
#endif
