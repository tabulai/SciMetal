// fft_pass.h - the kernel <-> host contract for the streamed FFT engine's own
// passes (fft_pass.metal, fft_exact.metal, stream_plan.cpp, stream_engine.cpp).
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
//
// Exact passes. sm_fft_exact_<elements> has the layout of sm_fft_pass and the
// arithmetic of the older engine (fft_kernels.h) to the last bit. One pass
// makes any run of that engine's radix stages, of one or several of its
// passes. Function constants 0..3 are the register groups that share the
// stages (SM_FFT_GROUP): the first, up to two between, the last. Constant 10
// is how many points of the first older pass were transformed before this
// one, and the form `prior` the frequency they have come to. Where an older
// pass ends (SM_FFT_CUT_*), the points take its twiddle factors, whose
// exponents count `after` points for every step of the points still to be
// transformed in this pass; `period` is the product of constant 10, this pass'
// points and `after`.
//
// sm_fft_exact_roots fills the table of roots of unity that binding 3 holds.
// A root for a power of two depends on the quotient k / p alone, so the table
// has the bits that every pass would compute: entry p + k is get_twiddle(k, p),
// and entry 2 SM_FFT_ROOTS + p + k sm_fft_twiddle(k, p), for p up to
// SM_FFT_ROOTS. Reading them takes half the time of computing them.
//
// Real transforms follow the older engine too. Rows of up to a pass' points
// are transformed two at a time, pair_in and pair_out elements apart, as the
// real and the imaginary part of one (SM_FFT_*_PAIR). A longer row of `2
// half_points` samples runs as a complex one: its first pass reads sample or
// frequency K = point + s key_step of the row that `in` locates
// (SM_FFT_IN_REAL, SM_FFT_IN_SPECTRUM), and its last stores frequency or
// sample K = mirror + k out_step, of the frequencies the first half only
// (SM_FFT_OUT_HALF, SM_FFT_OUT_REAL). Gaps may follow every key_step elements
// of the source: samples K and K + key_step are in_step floats apart; a gap
// between frequencies is in_gap elements long, after one that repeats the
// first of the next run.
struct MSFFTForm {
    sm_u32 base, x, y, z, w, a, b;
};
struct MSFFTPassParams {
    MSFFTForm in, out, point, mirror, prior;
    sm_u32 in_step, out_step, key_step;
    sm_u32 period;
    sm_u32 limit_x, limit;
    sm_u32 split_z;         // Z above, at least 1
    sm_u32 half_points;     // H, where a real transform is formed or split
    float scale;            // multiplies what is stored ...
    sm_i32 exponent;        // ... times 2^exponent (double-precision stores only)
    // Exact passes only.
    sm_u32 after;
    sm_i32 length;          // what SM_FFT_PASS_DIVIDE and the real stores divide by
    sm_u32 pair_in, pair_out;
    sm_u32 in_gap;
    sm_u32 zero;            // 0, which the compiler must not know
    sm_u32 reserved;
};

#define SM_FFT_IN_COMPLEX 0u     // float2 points
#define SM_FFT_IN_HERMITIAN 1u   // a real signal's spectrum, formed into packed samples
#define SM_FFT_IN_REAL 2u        // exact passes: float samples of a long row
#define SM_FFT_IN_SPECTRUM 3u    // ... half the spectrum of one
#define SM_FFT_IN_REAL_PAIR 4u   // ... two rows of float samples
#define SM_FFT_IN_SPECTRUM_PAIR 5u // ... half the spectra of two rows
#define SM_FFT_IN_C128 6u        // direct wide input: double2 bit patterns -> float2 + peak tracking
#define SM_FFT_IN_F64 7u         // direct wide input: double real samples -> float2(x, 0) + peak tracking
#define SM_FFT_IN_F32 8u         // direct input: float real samples -> float2(x, 0)
#define SM_FFT_IN_HERMITIAN_C128 9u // direct wide input: double2 Hermitian spectrum -> packed float2 + peak tracking

#define SM_FFT_OUT_C64 0u        // float2
#define SM_FFT_OUT_C128 1u       // double2 bit patterns
#define SM_FFT_OUT_REAL 2u       // exact passes: float samples of a long row
#define SM_FFT_OUT_HALF 3u       // ... half the spectrum of one
#define SM_FFT_OUT_REAL_PAIR 4u  // ... two rows of float samples
#define SM_FFT_OUT_SPECTRUM_PAIR 5u // ... half the spectra of two rows

#define SM_FFT_PASS_CONJ_IN 1u   // conjugate what is loaded
#define SM_FFT_PASS_CONJ_OUT 2u  // conjugate what is stored
#define SM_FFT_PASS_TWIDDLE 4u   // apply the twiddle factors
#define SM_FFT_PASS_SCALE 8u     // apply the scale
#define SM_FFT_PASS_LIMIT 16u    // some columns lie past the end of the data
#define SM_FFT_PASS_ROWS 32u     // a column's points are contiguous in the source
#define SM_FFT_PASS_IN_B 64u     // neighbouring elements of the source differ in b, not a
#define SM_FFT_PASS_HALF 128u    // split a packed real transform
#define SM_FFT_PASS_DIVIDE 256u  // exact passes: divide by the length

// A register group: the radices of one or two stages (the second is 1 if there
// is one), and what twiddle factors follow each, if an older pass ends there.
#define SM_FFT_GROUP(first, second, cut_first, cut_second) \
    ((first) | (second) << 4 | (cut_first) << 8 | (cut_second) << 11)
#define SM_FFT_GROUP_POINTS(g) (((g) & 15u) * ((g) >> 4 & 15u))
#define SM_FFT_CUT_FIRST(g) ((g) >> 8 & 7u)
#define SM_FFT_CUT_SECOND(g) ((g) >> 11 & 7u)
#define SM_FFT_CUT_STRIDED 1u    // a pass of sm_fft_strided: sm_fft_twiddle
#define SM_FFT_CUT_FOUR_STEP 2u  // MLX's first four-step pass: get_twiddle
#define SM_FFT_CUT_TABLE 4u      // ... either from the table: periods up to SM_FFT_ROOTS
#define SM_FFT_ROOTS 65536u

#define SM_FFT_SPLIT_THREADS 256u
#define SM_FFT_SPLIT_GROUP 1024u

struct MSFFTTransposeParams {
    sm_u32 rows;
    sm_u32 cols;
    sm_i32 exp_shift; // exact binary64 multiply by 2^exp_shift (0 = bit-exact copy)
    sm_u32 reserved1;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(MSFFTForm) == 28 && sizeof(MSFFTPassParams) == 208 && sizeof(MSFFTTransposeParams) == 16,
              "kernel parameter layouts changed: update fft_pass.h and kernels together");
#endif

#endif // SM_FFT_PASS_H
