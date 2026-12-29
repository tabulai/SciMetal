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

/* A scalar function of three arguments, as scipy.special.cython_special
 * exports them; the last parameter is always 0. */
typedef double (*sm_special_ternary)(double a, double b, double c, int reserved);

/* A scalar function of one double argument (e.g. cython_special erfcx). */
typedef double (*sm_special_unary)(double a, int reserved);

/* The function at every element of the broadcast of three C-contiguous arrays
 * of one dtype, float32 or float64, rounded to that dtype. It is called from
 * several threads at once and must neither throw nor touch shared state. */
sm_status sm_special_map_ternary(sm_context* context, const sm_array* a, const sm_array* b,
                                 const sm_array* c, sm_special_ternary function,
                                 sm_array_result* out, sm_route_info* info);

/* Bit-exact Voigt profile matching SciPy's scalar `function` (same bytes as
 * sm_special_map_ternary), using verified double-precision line interpolation
 * for float32 lines and calling `function` directly whenever rounding to
 * float32 is within the error bound or for float64 / general broadcasts. */
sm_status sm_special_voigt_exact(sm_context* context, const sm_array* x, const sm_array* sigma,
                                 const sm_array* gamma, sm_special_ternary function,
                                 sm_array_result* out, sm_route_info* info);

/* Bit-exact float64 Voigt profile matching SciPy's Faddeeva::w algorithm in
 * NEON float64x2_t for lines of fixed (sigma, gamma), using `erfcx_fn` once
 * per line and delegating boundary/exceptional elements to `function`. */
sm_status sm_special_voigt_exact_f64(sm_context* context, const sm_array* x, const sm_array* sigma,
                                     const sm_array* gamma, sm_special_ternary function,
                                     sm_special_unary erfcx_fn, sm_array_result* out,
                                     sm_route_info* info);

#ifdef __cplusplus
}
#endif
#endif
