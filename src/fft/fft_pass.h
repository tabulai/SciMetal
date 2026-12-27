// fft_pass.h - the kernel <-> host contract for the streamed FFT engine's own
// passes (fft_pass.metal, stream_plan.cpp, stream_engine.cpp).
//
// Rules as in src/kernels/sm_kernels.h: fixed-width fields, every struct a
// multiple of 8 bytes, change kernels and host together.
#ifndef SM_FFT_PASS_H
#define SM_FFT_PASS_H

#include "../kernels/sm_kernels.h"

// sm_fft_pass_<elements>: transforms one factor S <= 4096 of a length for W
// columns per threadgroup, S * W <= <elements> float2 of threadgroup memory.
//
// Everything about the data's layout is affine. Threadgroup (x, y, z) reads
// point s of column (a, b), a < A, b < B, A * B = W, from element
//
//   in.base + x in.x + y in.y + (z mod Z) in.z + (z div Z) in.w + a in.a + b in.b + s in_step
//
// and writes frequency k of that column to the element that `out` and out_step
// give in the same way, after multiplying it by exp(-2 pi i k m / period),
// where m, from the form `point`, numbers the points still to be transformed.
// A column whose x limit_x + a is not below `limit` lies past the end of the
// data: it is neither read nor written. The planner states every plan in these
// terms, so batches, axes, transposes, paddings and partial blocks need no
// kernel of their own. All arithmetic is modulo 2^32, so strides may be
// negative.
//
// Real transforms of 2 H samples run on H complex points, z[m] = x[2m] +
// i x[2m+1]. An inverse forms the points as it loads them (SM_FFT_IN_HERMITIAN):
// point K = m + s key_step needs the spectrum's elements K and H - K, and the
// form `mirror`, less s in_step, locates the latter. A forward transform
// splits its H frequencies into the H + 1 of the samples, which takes
// frequencies k and H - k together: a pass over whole rows (S = H) does it as
// it stores them (SM_FFT_PASS_HALF); for longer rows sm_fft_split is a pass of
// its own.
//
// Function constants: 0..3 the radices S is made of (the first, up to two
// between, the last; 1 where unused), 4 A, 5 B, 6 threads per threadgroup,
// 7 what is loaded (SM_FFT_IN_*), 8 how it is stored (SM_FFT_OUT_*), 9 flags
// (SM_FFT_PASS_*).
// Bindings: 0 source, 1 destination, 2 the parameters.
//
// sm_fft_split: X[0..H] of rows of 2 H real samples from their H packed
// frequencies in natural order. Threadgroup (x, y, z) handles elements k and
// H - k of a row for the SM_FFT_SPLIT_GROUP values of k from x
// SM_FFT_SPLIT_GROUP; a row starts at the element the forms give for y and z.
// The packed frequencies may lie `limit` elements further apart after every
// limit_x of them; without such gaps a row may be split in place. Uses in, out,
// scale, exponent, half_points and split_z; function constants 8 and 9.
struct MSFFTForm {
    sm_u32 base, x, y, z, w, a, b;
};
struct MSFFTPassParams {
    MSFFTForm in, out, point, mirror;
    sm_u32 in_step, out_step, key_step;
    sm_u32 period;
    sm_u32 limit_x, limit;
    sm_u32 split_z;         // Z above, at least 1
    sm_u32 half_points;     // H, where a real transform is formed or split
    float scale;            // multiplies what is stored ...
    sm_i32 exponent;        // ... times 2^exponent (double-precision stores only)
};

#define SM_FFT_IN_COMPLEX 0u     // float2 points
#define SM_FFT_IN_HERMITIAN 1u   // a real signal's spectrum, formed into packed samples

#define SM_FFT_OUT_C64 0u        // float2
#define SM_FFT_OUT_C128 1u       // double2 bit patterns

#define SM_FFT_PASS_CONJ_IN 1u   // conjugate what is loaded
#define SM_FFT_PASS_CONJ_OUT 2u  // conjugate what is stored
#define SM_FFT_PASS_TWIDDLE 4u   // apply the twiddle factors
#define SM_FFT_PASS_SCALE 8u     // apply the scale
#define SM_FFT_PASS_LIMIT 16u    // some columns lie past the end of the data
#define SM_FFT_PASS_ROWS 32u     // a column's points are contiguous in the source
#define SM_FFT_PASS_IN_B 64u     // neighbouring elements of the source differ in b, not a
#define SM_FFT_PASS_HALF 128u    // split a packed real transform

#define SM_FFT_SPLIT_THREADS 256u
#define SM_FFT_SPLIT_GROUP 1024u

#ifndef __METAL_VERSION__
static_assert(sizeof(MSFFTForm) == 28 && sizeof(MSFFTPassParams) == 152,
              "kernel parameter layouts changed: update fft_pass.h and kernels together");
#endif

#endif // SM_FFT_PASS_H
