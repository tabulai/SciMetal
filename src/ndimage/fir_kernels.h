// fir_kernels.h - kernel <-> host contract for the block FIR kernels of the linear filters.
// Follows the rules in ../kernels/sm_kernels.h; change kernels and host together.
#ifndef SM_NDIMAGE_FIR_KERNELS_H
#define SM_NDIMAGE_FIR_KERNELS_H

#include "ndimage_kernels.h"

// sm_ndimage_fir_{columns,rows}*: one 1-D correlation pass of a float32 array
// (or two at once), `block` consecutive outputs along the axis per thread. A
// thread keeps the samples its outputs share in registers, so a pass costs
// little more than copying the array. Taps are summed in SciPy's order, with
// fused multiply-adds; the result does not depend on which kernel ran.
//
// columns: outputs of one thread are `stride` elements apart. Grid: x = element
//          within one step of the axis, y = block of positions, z = outer block.
// rows:    lines are contiguous. Grid: x = block of positions, y = line.
//
// A window is no longer than the line (host-checked).
//
// Function constants:
//   0 SM_NDIMAGE_SYMMETRY_* of the first filter
//   1 SM_NDIMAGE_SYMMETRY_* of the second filter
//   2 SM_FIR_FORM_*
//   3 SM_FIR_TYPE_* of the destination buffer
//   4 SM_FIR_TYPE_* of the primary source buffer `a`
// Bindings: 1 source, 2 second source, 3 destination, 4 second destination,
// 5 weights. Unused slots repeat a used one.
#define SM_FIR_FORM_ONE 0u     // d = F(a)
#define SM_FIR_FORM_ADD 1u     // d = F(a) + b
#define SM_FIR_FORM_SPLIT 2u   // d = F(a), e = G(a)
#define SM_FIR_FORM_MERGE 3u   // d = F(a) + G(b)
#define SM_FIR_FORM_NORM 4u    // d = sqrt(F(a)^2 + G(b)^2)
#define SM_FIR_FORM_SQUARES 5u // d = F(a)^2 + G(b)^2
#define SM_FIR_FORM_ROOT 6u    // d = sqrt(F(a)^2 + b)
#define SM_FIR_FORMS 7u
// Two filters have the same length and origin and are even or odd.

#define SM_FIR_TYPE_F32 0u
#define SM_FIR_TYPE_F64 1u
#define SM_FIR_TYPE_U8  2u
#define SM_FIR_TYPE_I8  3u
#define SM_FIR_TYPE_U16 4u
#define SM_FIR_TYPE_I16 5u
#define SM_FIR_TYPE_U32 6u
#define SM_FIR_TYPE_I32 7u
#define SM_FIR_TYPES    8u

// Weights a kernel may load but not use, before and after each filter's own.
// The first one after them is not a weight but what the sums start from: 0.0 or -0.0.
#define SM_FIR_WEIGHT_PADDING 4u
// Samples a kernel may load but not use on either side of a window.
#define SM_FIR_SAMPLE_PADDING 3u

struct SMNdimageFirParams {
    sm_u32 length;    // positions along the axis
    sm_u32 stride;    // elements between consecutive positions (rows: 1)
    sm_u32 width;     // columns: elements within one step; rows: length
    sm_u32 first;     // columns: first position; rows: first line
    sm_u32 end;       // columns: end of the positions; rows: end of the lines
    sm_u32 first_z;   // columns: first outer block
    sm_u32 taps;
    sm_u32 before;
    sm_u32 weights[2]; // offsets into the weights buffer
    sm_u32 mode;
    float cval;       // of the first source
    float cval2;      // of the second source
    sm_u32 skip[4];   // elements of the array before the first one that a, b, d and e hold
    sm_u32 source_stride; // columns: elements between consecutive positions of a
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMNdimageFirParams) == 72, "SMNdimageFirParams layout changed: update fir_kernels.h and fir.metal together");
#endif

// Parameters for fused single-pass 2-D GPU kernels (sm_ndimage_fir_2d*).
// Fuses a vertical pass (`y`) and a horizontal pass (`x`) through threadgroup
// memory, eliminating the intermediate DRAM round-trip.
// Function constants:
//   0 SM_NDIMAGE_SYMMETRY_* of vertical filter 1 (down)
//   1 SM_NDIMAGE_SYMMETRY_* of vertical filter 2 (down2, for dual)
//   2 SM_FIR_FORM_* (ONE, ADD, MERGE, NORM)
//   3 SM_FIR_TYPE_* of destination buffer
//   4 SM_FIR_TYPE_* of source buffer
//   5 SM_NDIMAGE_SYMMETRY_* of horizontal filter 1 (across)
//   6 SM_NDIMAGE_SYMMETRY_* of horizontal filter 2 (across2, for dual)
// Bindings: 1 source, 2 destination, 3 weights.
#define SM_FIR_2D_MAX_TAPS 33u
#define SM_FIR_2D_ADD_MAX_TAPS 9u

struct SMNdimageFir2DParams {
    sm_u32 width;         // columns (across length)
    sm_u32 height;        // rows (down length)
    sm_u32 source_stride; // elements between consecutive rows of source
    sm_u32 first_y;       // first output row
    sm_u32 end_y;         // end output row
    sm_u32 first_z;       // first outer plane
    sm_u32 taps_y;
    sm_u32 before_y;
    sm_u32 mode_y;
    sm_u32 taps_x;
    sm_u32 before_x;
    sm_u32 mode_x;
    sm_u32 weights_y[2];  // offsets into weights buffer (down, down2)
    sm_u32 weights_x[2];  // offsets into weights buffer (across, across2)
    sm_u32 skip_a;        // elements before source buffer start
    sm_u32 skip_d;        // elements before destination buffer start
    float cval_y;
    float cval_x;
    float cval_x2;
    sm_u32 pad;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMNdimageFir2DParams) == 88, "SMNdimageFir2DParams layout changed: update fir_kernels.h and fir.metal together");
#endif

// Strict bit-exact Metal kernels:
//   - Engine A (f32/u8/i8/u16/i16): verified double-float (DF) + zero-sync exact FP64 GPU fixup
//   - Engine B (f64): branchless exact IEEE-754 binary64 (uint2)
#define SM_FIR_STRICT_MAX_FIXUPS 262144u
#define SM_FIR_STRICT_MAX_SLOTS  8u

struct SMNdimageFirDFWeight {
    float hi;
    float lo;
};

struct SMNdimageFirW64 {
    sm_u32 lo;
    sm_u32 hi;
    sm_u32 mh;
    sm_u32 ml;
    sm_i32 exp;
    sm_u32 sign;
};

struct SMNdimageFixupHeader {
    sm_u32 count;
    sm_u32 overflow;
    sm_u32 pad0;
    sm_u32 pad1;
};

struct SMNdimageFirStrictParams {
    sm_u32 length;        // axis length
    sm_u32 stride;        // elements between consecutive positions along axis (1 for rows)
    sm_u32 width;         // columns: inner; rows: length
    sm_u32 first;         // columns: first pos; rows: first line
    sm_u32 end;           // columns: end pos; rows: end line
    sm_u32 first_z;       // columns: first outer block
    sm_u32 taps;          // window length
    sm_u32 before;        // origin offset
    sm_u32 mode;          // boundary mode (0..4)
    sm_u32 w_off[2];      // weight offsets (in DF / W64 elements)
    sm_u32 pass_slot;     // fixup slot index (0..7)
    sm_u32 skip[4];       // element offsets for a, b, d, e
    float cval_hi;
    float cval_lo;
    float cval2_hi;
    float cval2_lo;
    float norm[2];
    float slack_coeff[2];
    float slack_floor;
    float cval_mag;
    sm_u32 max_fixups;
    sm_u32 source_stride; // columns: stride of input a (may include gap for thick planes); else == stride
    sm_u32 cval_bits[4];  // exact IEEE-754 uint2 bits of cval (0,1) and cval2 (2,3)
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMNdimageFirDFWeight) == 8, "SMNdimageFirDFWeight size mismatch");
static_assert(sizeof(SMNdimageFirW64) == 24, "SMNdimageFirW64 size mismatch");
static_assert(sizeof(SMNdimageFixupHeader) == 16, "SMNdimageFixupHeader size mismatch");
static_assert(sizeof(SMNdimageFirStrictParams) == 128, "SMNdimageFirStrictParams size mismatch");
#endif

#endif // SM_NDIMAGE_FIR_KERNELS_H
