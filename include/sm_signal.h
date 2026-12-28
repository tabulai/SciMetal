#ifndef SM_SIGNAL_H
#define SM_SIGNAL_H
#include "sm_array.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Signal convolution and correlation, ABI version 1.
 *
 * Supports N-D convolution and cross-correlation (convolve, correlate,
 * fftconvolve, oaconvolve, convolve2d, correlate2d, choose_conv_method) on
 * C-contiguous real and complex float arrays (SM_FLOAT32, SM_FLOAT64,
 * SM_COMPLEX64, SM_COMPLEX128) of rank 1..SM_MAX_NDIM.
 *
 * Engines and error bounds:
 * - Direct CPU: computes in input precision when both inputs are single
 *   precision (float32/complex64) and in double precision otherwise. Its
 *   dense tap order can round differently from SciPy's convolve2d. See
 *   sm_signal_convolve_scipy_fir for the verified arm64 accumulation order.
 * - Direct GPU: computes in single precision (float32/complex64). For finite
 *   inputs and weights, error is bounded by <= u * M * max|in1, fill| * max|in2|
 *   (u = 2^-24, M = kernel elements), with subnormals below ~1.2e-38 flushed
 *   to zero. Double-precision inputs/weights/fillvalues that overflow single
 *   precision or whose gain exceeds single-precision range are re-routed to the
 *   CPU engine under SM_EXECUTION_AUTO (recording the reason in sm_route_info)
 *   or return SM_ENOTSUP under SM_EXECUTION_GPU.
 * - FFT / Overlap-Add GPU: single precision. In one command buffer
 *   per call, pads/chunks inputs, runs forward FFTs, multiplies spectra, runs
 *   inverse FFT, and overlap-adds / crops / widens to the promoted output
 *   dtype. Error is O(u * max|output|) (typically ~1e-6 * max|output| or
 *   ~1e-6 * ||in1||_2 * ||in2||_2); entries much smaller than max|output| can
 *   be dominated by u * max|output|. Outside strict precision, finite inputs
 *   that are both real or both complex, along one or two axes, take fused
 *   kernels with fewer passes over memory and a smaller error.
 * - FFT CPU: takes such calls under SM_EXECUTION_AUTO without strict precision
 *   if it expects to finish before the GPU, and reports SM_EXECUTION_CPU. Calls
 *   below the GPU crossover are computed in input precision, others in input
 *   or single precision (see compute_dtype).
 * - Double-precision FFT calls under SM_PRECISION_STRICT, any FFT call under
 *   SM_EXECUTION_CPU, builds without Metal, calls below the GPU crossover that
 *   the CPU engine does not take, or double-precision inputs whose magnitudes fall outside
 *   [2^-100, 2^96] or whose product peak1 * peak2 * overlap_elems > 2^124
 *   return SM_ENOTSUP so callers fall through to SciPy (threaded via
 *   scipy.fft.set_workers).
 */
#define SM_SIGNAL_ABI_VERSION 1u

/* Bit flags set in sm_route_info::reserved[0] by sm_signal_convolve. */
#define SM_SIGNAL_ROUTE_FFT       1ull
#define SM_SIGNAL_ROUTE_NONFINITE 2ull

typedef enum sm_signal_mode {
    SM_SIGNAL_FULL = 0,
    SM_SIGNAL_SAME = 1,
    SM_SIGNAL_VALID = 2
} sm_signal_mode;

typedef enum sm_signal_method {
    SM_SIGNAL_METHOD_AUTO = 0,
    SM_SIGNAL_METHOD_DIRECT = 1,
    SM_SIGNAL_METHOD_FFT = 2
} sm_signal_method;

typedef enum sm_signal_boundary {
    SM_SIGNAL_BOUNDARY_FILL = 0, /* zero or fillvalue padding (constant) */
    SM_SIGNAL_BOUNDARY_WRAP = 1, /* circular wrap */
    SM_SIGNAL_BOUNDARY_SYMM = 2  /* symmetric reflection (SciPy REFLECT: dcba|abcd|dcba) */
} sm_signal_boundary;

typedef enum sm_signal_same_center {
    SM_SIGNAL_CENTER_ND = 0,      /* N-D convolve/correlate & convolve2d: start = -(k / 2) */
    SM_SIGNAL_CENTER_2D_CORR = 1  /* correlate2d: start = -((k - 1) / 2) */
} sm_signal_same_center;

typedef struct sm_signal_conv_options {
    uint32_t struct_size;
    uint32_t abi_version;      /* SM_SIGNAL_ABI_VERSION */
    uint32_t mode;             /* sm_signal_mode */
    uint32_t method;           /* sm_signal_method */
    uint32_t correlate;        /* 0: convolution, nonzero: cross-correlation */
    uint32_t boundary;         /* sm_signal_boundary (FFT requires FILL with fillvalue = 0) */
    uint32_t center;           /* sm_signal_same_center */
    uint32_t host_threads;     /* SciPy worker count if caller fell through (0 counts as 1) */
    double fillvalue_real;     /* constant boundary fill value (real part) */
    double fillvalue_imag;     /* constant boundary fill value (imag part) */
    uint64_t reserved[2];
} sm_signal_conv_options;

typedef struct sm_signal_fftconv_options {
    uint32_t struct_size;
    uint32_t abi_version;      /* SM_SIGNAL_ABI_VERSION */
    uint32_t mode;             /* sm_signal_mode */
    uint32_t correlate;        /* 0: convolution, nonzero: cross-correlation */
    uint32_t overlap_add;      /* 0: single FFT (fftconvolve), nonzero: overlap-add (oaconvolve) */
    uint32_t axis_count;       /* 0 means all axes (0..ndim-1); >0 lists distinct axes */
    uint32_t axes[SM_MAX_NDIM];
    uint32_t host_threads;     /* 0 counts as 1 */
    uint32_t reserved0;
    uint64_t reserved[2];
} sm_signal_fftconv_options;

sm_status sm_signal_convolve(sm_context* context, const sm_array* in1, const sm_array* in2,
                             const sm_signal_conv_options* options, const sm_route_options* route_options,
                             sm_array_result* out, sm_route_info* info);

/* Direct 2-D convolution or correlation with the accumulation order from the official
 * SciPy 1.18.1 macOS arm64 _sigtools builds. The inputs may have any real
 * dtypes that NumPy promotes to SM_FLOAT32 or SM_FLOAT64, which is the dtype of
 * the arithmetic and of the result. Use strict precision, CPU or AUTO execution,
 * and SM_SIGNAL_CENTER_2D_CORR for the 2-D modes. The caller verifies the
 * reference build. Nondefault FPCR or nonfinite output returns SM_ENOTSUP so the
 * caller can delegate to SciPy. */
sm_status sm_signal_convolve_scipy_fir(sm_context* context, const sm_array* in1, const sm_array* in2,
                                       const sm_signal_conv_options* options, const sm_route_options* route_options,
                                       sm_array_result* out, sm_route_info* info);

sm_status sm_signal_fftconvolve(sm_context* context, const sm_array* in1, const sm_array* in2,
                                const sm_signal_fftconv_options* options, const sm_route_options* route_options,
                                sm_array_result* out, sm_route_info* info);

/* Single-precision response of normalized real second-order sections.
 * sos: float32 (1..128, 6); phase: complex64 vector exp(-i * omega).
 * Returns complex64. Unstable denominators, cancellation, overflow and
 * underflow decline with SM_ENOTSUP so callers can evaluate with SciPy.
 * GPU only, fast/refined policies. Uses the existing array ABI. */
sm_status sm_signal_freqz_sos(sm_context* context, const sm_array* sos, const sm_array* phase,
                              const sm_route_options* options, sm_array_result* out, sm_route_info* info);

/* The frequencies of a response sweep: `points` values in the dtype of the
 * sections, in the caller's units of `sample_rate`, or, when `values` is null,
 * the even grid i * step in radians. */
typedef struct sm_sos_grid {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t points;
    const void* values;
    double step;
    double sample_rate;
    uint64_t reserved[2];
} sm_sos_grid;

/* scipy.signal.freqz_sos for float32 or float64 sections (1..128, 6): the
 * reported frequencies (same dtype) and the complex response (complex64 or
 * complex128). The CPU engine performs NumPy's own sequence of rounded
 * operations, so its results equal SciPy's on the NumPy builds it was written
 * against (2.x arm64 wheels); callers compare a sample before relying on it.
 * SM_EXECUTION_GPU selects the single-precision kernel of sm_signal_freqz_sos
 * with its guards. Non-finite responses decline with SM_ENOTSUP. */
sm_status sm_signal_sos_sweep(sm_context* context, const sm_array* sos, const sm_sos_grid* grid,
                              const sm_route_options* options, sm_array_result* frequencies,
                              sm_array_result* response, sm_route_info* info);

/* A Savitzky-Golay filter: out[i] is the sum of weights[j] * x[i - (window - 1)
 * / 2 + j]. left and right, both or neither, give the first and last window / 2
 * outputs of a line as linear maps of its first and last `window` samples: rows
 * of `window` weights. Without them `mode` (an sm_ndimage_mode) and `cval`
 * extend the line. */
typedef struct sm_savgol_plan {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t window;
    const double* weights;
    const double* left;
    const double* right;
    uint32_t mode;
    uint32_t reserved0;
    double cval;
    uint64_t reserved[2];
} sm_savgol_plan;

/* Filters a float32 or float64 array along its last axis on the CPU. Results
 * away from fitted ends carry the bits of scipy.ndimage.convolve1d, except that
 * SM_EXECUTION_AUTO computes large inputs in single precision, unless their
 * values make that inaccurate; the route info reports it as the compute dtype.
 * SM_ENOTSUP for short lines, non-finite fitted ends and SM_EXECUTION_GPU. */
sm_status sm_signal_savgol_filter(sm_context* context, const sm_array* in, const sm_savgol_plan* plan,
                                  const sm_route_options* options, sm_array_result* out, sm_route_info* info);

sm_status sm_signal_choose_conv_method(sm_context* context, uint32_t dtype1, uint32_t ndim1, const uint64_t* shape1,
                                       uint32_t dtype2, uint32_t ndim2, const uint64_t* shape2, uint32_t mode,
                                       uint32_t host_threads, const sm_route_options* route_options,
                                       uint32_t* out_method);

#ifdef __cplusplus
}
#endif
#endif
